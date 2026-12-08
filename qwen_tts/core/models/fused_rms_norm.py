# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from .graph_linear import gradient_destination
from .norm_weight_gradient import reduce_norm_weight


@triton.jit(do_not_specialize=["rows"])
def _normalize(x, weight, output, rstd, rows, eps: tl.constexpr, cols: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0) * tile + tl.arange(0, tile)
    col = tl.arange(0, cols)
    offset = row[:, None] * cols + col[None, :]
    valid = row < rows
    values = tl.load(x + offset, valid[:, None], other=0).to(tl.float32)
    scale = tl.load(weight + col).to(tl.float32)
    inverse_std = tl.rsqrt(tl.sum(values * values, axis=1) / cols + eps)
    # The training model rounds the normalized activation before its weight multiply.
    normalized = (values * inverse_std[:, None]).to(tl.bfloat16).to(tl.float32)
    tl.store(output + offset, normalized * scale[None, :], valid[:, None])
    tl.store(rstd + row, inverse_std, valid)


@triton.jit(do_not_specialize=["rows"])
def _normalize_backward(x, weight, rstd, dy, dx, dw, rows, cols: tl.constexpr, tile: tl.constexpr):
    block = tl.program_id(0)
    row = block * tile + tl.arange(0, tile)
    col = tl.arange(0, cols)
    offset = row[:, None] * cols + col[None, :]
    valid = row < rows
    values = tl.load(x + offset, valid[:, None], other=0).to(tl.float32)
    upstream = tl.load(dy + offset, valid[:, None], other=0).to(tl.float32)
    scale = tl.load(weight + col).to(tl.float32)
    inverse_std = tl.load(rstd + row, valid, other=0)

    d_normalized = (upstream * scale[None, :]).to(tl.bfloat16).to(tl.float32)
    d_inverse_std = tl.sum(d_normalized * values, axis=1)
    inverse_std_cubed = (inverse_std * inverse_std) * inverse_std
    d_variance = (-0.5 * (d_inverse_std * inverse_std_cubed)) / cols
    d_values = d_normalized * inverse_std[:, None] + (2.0 * values) * d_variance[:, None]
    tl.store(dx + offset, d_values, valid[:, None])

    normalized = (values * inverse_std[:, None]).to(tl.bfloat16).to(tl.float32)
    d_scale = (upstream * normalized).to(tl.bfloat16).to(tl.float32)
    tl.store(dw + block * cols + col, tl.sum(d_scale, axis=0))


class FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        cols = x.shape[-1]
        rows = x.numel() // cols
        tile = 16 if cols == 128 else 4
        output = torch.empty_like(x)
        rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
        with torch.cuda.device(x.device):
            _normalize[(triton.cdiv(rows, tile),)](
                x, weight, output, rstd, rows, eps, cols, tile, enable_fp_fusion=False,
            )
        ctx.save_for_backward(x, weight, rstd)
        ctx.gradient = gradient_destination(weight)
        return output

    @staticmethod
    def backward(ctx, grad):
        x, weight, rstd = ctx.saved_tensors
        cols = x.shape[-1]
        rows = x.numel() // cols
        tile = 16 if cols == 128 else 4
        blocks = triton.cdiv(rows, tile)
        dx = torch.empty_like(x)
        partial_dw = torch.empty((blocks, cols), dtype=torch.float32, device=x.device)
        with torch.cuda.device(x.device):
            _normalize_backward[(blocks,)](
                x, weight, rstd, grad.contiguous(), dx, partial_dw, rows, cols, tile, enable_fp_fusion=False,
            )
        if ctx.gradient is None:
            dw = partial_dw.sum(dim=0).to(weight.dtype)
        else:
            dw, _ = reduce_norm_weight(partial_dw, ctx.gradient)
        return dx, dw, None
