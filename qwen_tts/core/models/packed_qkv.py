# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn import functional as F


@torch.no_grad()
def pack_qkv_weights(attention):
    projections = (attention.q_proj, attention.k_proj, attention.v_proj)
    weights = tuple(projection.weight for projection in projections)
    first = weights[0]
    if not first.is_cuda or first.dtype != torch.bfloat16:
        return
    if any(
        projection.bias is not None or weight.device != first.device or weight.dtype != first.dtype
        or weight.ndim != 2 or weight.shape[1] != first.shape[1] or not weight.is_contiguous()
        for projection, weight in zip(projections, weights)
    ):
        return

    sizes = tuple(weight.shape[0] for weight in weights)
    packed = torch.cat(weights, dim=0)
    # Keep the original Parameter objects and state-dict entries as disjoint views.
    for weight, segment in zip(weights, packed.split(sizes, dim=0)):
        weight.set_(segment)
    attention._sft_packed_qkv = sizes


class _PackedWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        ctx.sizes = (q.shape[0], k.shape[0], v.shape[0])
        width = q.shape[1]
        return q.as_strided((sum(ctx.sizes), width), (width, 1))

    @staticmethod
    def backward(ctx, grad):
        return grad.split(ctx.sizes, dim=0)


def packed_qkv_projection(attention, hidden_states):
    q, k, v = attention.q_proj.weight, attention.k_proj.weight, attention.v_proj.weight
    sizes = attention._sft_packed_qkv
    storage = q.untyped_storage().data_ptr()
    width = q.shape[1]
    q_offset = q.storage_offset()
    if (
        k.untyped_storage().data_ptr() != storage or v.untyped_storage().data_ptr() != storage
        or k.storage_offset() != q_offset + sizes[0] * width
        or v.storage_offset() != q_offset + (sizes[0] + sizes[1]) * width
    ):
        return None
    return F.linear(hidden_states, _PackedWeight.apply(q, k, v)).split(sizes, dim=-1)
