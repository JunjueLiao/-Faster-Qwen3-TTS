# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn import functional as F


@torch.no_grad()
def pack_projection_weights(projections):
    weights = tuple(projection.weight for projection in projections)
    if not weights:
        return None
    first = weights[0]
    if not first.is_cuda or first.dtype != torch.bfloat16 or first.ndim != 2:
        return None
    if any(
        projection.bias is not None or weight.device != first.device or weight.dtype != first.dtype
        or weight.ndim != 2 or weight.shape[1] != first.shape[1] or not weight.is_contiguous()
        for projection, weight in zip(projections, weights)
    ):
        return None

    sizes = tuple(weight.shape[0] for weight in weights)
    packed = torch.cat(weights, dim=0)
    # Keep the original Parameter objects and state-dict entries as disjoint views.
    for weight, segment in zip(weights, packed.split(sizes, dim=0)):
        weight.set_(segment)
    return sizes


def pack_qkv_weights(attention):
    projections = (attention.q_proj, attention.k_proj, attention.v_proj)
    attention._sft_packed_qkv = pack_projection_weights(projections)


class _PackedWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *weights):
        ctx.sizes = tuple(weight.shape[0] for weight in weights)
        width = weights[0].shape[1]
        return weights[0].as_strided((sum(ctx.sizes), width), (width, 1))

    @staticmethod
    def backward(ctx, grad):
        return grad.split(ctx.sizes, dim=0)


def packed_projection_weight(projections, sizes):
    if not sizes or len(projections) != len(sizes):
        return None
    weights = tuple(projection.weight for projection in projections)
    first = weights[0]
    if first.ndim != 2 or not first.is_contiguous():
        return None
    storage = first.untyped_storage().data_ptr()
    width = first.shape[1]
    offset = first.storage_offset()
    for weight, size in zip(weights, sizes):
        if (
            weight.shape != (size, width) or weight.dtype != first.dtype or not weight.is_contiguous()
            or weight.untyped_storage().data_ptr() != storage or weight.storage_offset() != offset
        ):
            return None
        offset += size * width
    return _PackedWeight.apply(*weights)


def packed_qkv_projection(attention, hidden_states):
    projections = (attention.q_proj, attention.k_proj, attention.v_proj)
    sizes = attention._sft_packed_qkv
    weights = packed_projection_weight(projections, sizes)
    return F.linear(hidden_states, weights).split(sizes, dim=-1) if weights is not None else None
