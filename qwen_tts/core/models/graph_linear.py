# SPDX-License-Identifier: Apache-2.0

import ctypes
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F


_gradient_destinations = ContextVar("graph_gradient_destinations", default={})

_CUBLAS_OP_N = 0
_CUBLAS_OP_T = 1
_CUBLAS_POINTER_MODE_DEVICE = 1
_CUBLAS_GEMM_DEFAULT = -1
_CUBLAS_COMPUTE_32F = 68
_CUDA_R_16BF = 14


@lru_cache(maxsize=1)
def _cublas():
    library = ctypes.CDLL("libcublas.so.12")
    integer = ctypes.c_int
    pointer = ctypes.c_void_p
    library.cublasGetPointerMode_v2.argtypes = (pointer, ctypes.POINTER(integer))
    library.cublasSetPointerMode_v2.argtypes = (pointer, integer)
    library.cublasGemmEx.argtypes = (
        pointer, integer, integer, integer, integer, integer, pointer,
        pointer, integer, integer, pointer, integer, integer, pointer,
        pointer, integer, integer, integer, integer,
    )
    return library


def _check_cublas(status, operation):
    if status:
        raise RuntimeError(f"{operation} returned cuBLAS status {status}")


def _weight_gradient(input_rows, output_gradient, destination, alpha, beta):
    library = _cublas()
    rows, inputs = input_rows.shape
    outputs = output_gradient.shape[1]
    with torch.cuda.device(input_rows.device):
        handle = torch.cuda.current_blas_handle()
        mode = ctypes.c_int()
        _check_cublas(library.cublasGetPointerMode_v2(handle, ctypes.byref(mode)), "cublasGetPointerMode")
        _check_cublas(library.cublasSetPointerMode_v2(handle, _CUBLAS_POINTER_MODE_DEVICE), "cublasSetPointerMode")
        try:
            # cuBLAS sees the transposed (column-major) interpretation of each row-major tensor.
            _check_cublas(
                library.cublasGemmEx(
                    handle, _CUBLAS_OP_N, _CUBLAS_OP_T, inputs, outputs, rows,
                    alpha.data_ptr(),
                    input_rows.data_ptr(), _CUDA_R_16BF, inputs,
                    output_gradient.data_ptr(), _CUDA_R_16BF, outputs,
                    beta.data_ptr(),
                    destination.data_ptr(), _CUDA_R_16BF, inputs,
                    _CUBLAS_COMPUTE_32F, _CUBLAS_GEMM_DEFAULT,
                ),
                "cublasGemmEx",
            )
        finally:
            _check_cublas(library.cublasSetPointerMode_v2(handle, mode.value), "cublasSetPointerMode")


@contextmanager
def graph_gradient_destinations(workspace):
    destinations = {}
    if workspace.direct_linear_gradients or workspace.direct_norm_gradients:
        destinations = {
            id(parameter): (buffer, getattr(workspace, "gemm_alpha", None), workspace.flags[index])
            for index, (parameter, buffer) in enumerate(zip(workspace.parameters, workspace.gradients))
            if (parameter.ndim == 2 and workspace.direct_linear_gradients)
            or (parameter.ndim == 1 and workspace.direct_norm_gradients)
        }
    token = _gradient_destinations.set(destinations)
    try:
        yield
    finally:
        _gradient_destinations.reset(token)


def gradient_destination(parameter):
    return _gradient_destinations.get().get(id(parameter))


class _AccumulatingLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, destination, alpha, beta):
        ctx.save_for_backward(inputs, weight)
        ctx.gradient = (destination, alpha, beta)
        return F.linear(inputs, weight)

    @staticmethod
    def backward(ctx, grad):
        inputs, weight = ctx.saved_tensors
        destination, alpha, beta = ctx.gradient
        input_rows = inputs.view(-1, weight.shape[1])
        output_gradient = grad.contiguous().view(-1, weight.shape[0])
        input_gradient = (output_gradient @ weight).view_as(inputs)
        _weight_gradient(input_rows, output_gradient, destination, alpha, beta)
        return input_gradient, destination, None, None, None


class GraphLinear(nn.Linear):
    def forward(self, inputs):
        destination = gradient_destination(self.weight)
        if (
            destination is not None and self.bias is None and inputs.is_contiguous()
            and inputs.dtype == self.weight.dtype == torch.bfloat16
        ):
            return _AccumulatingLinear.apply(inputs, self.weight, *destination)
        return super().forward(inputs)
