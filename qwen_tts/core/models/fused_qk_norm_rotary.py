# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from .graph_linear import gradient_destination
from .norm_weight_gradient import reduce_norm_weight


@triton.jit
def _bf16(value):
    return value.to(tl.bfloat16).to(tl.float32)


@triton.jit(do_not_specialize=["tokens", "length", "query_blocks"])
def _norm_rotate(
    query, key, query_weight, key_weight, cos, sin, rstd,
    out_query, out_key, grad_query, grad_key, partial_dw,
    tokens, length, query_blocks, query_heads: tl.constexpr, key_heads: tl.constexpr,
    stride: tl.constexpr, eps: tl.constexpr, shared_freq: tl.constexpr, backward: tl.constexpr,
    tile: tl.constexpr,
):
    block = tl.program_id(0)
    is_query = block < query_blocks
    local_block = tl.where(is_query, block, block - query_blocks)
    row = local_block * tile + tl.arange(0, tile)
    token = tl.where(is_query, row // query_heads, row // key_heads)
    head = tl.where(is_query, row % query_heads, row % key_heads)
    feature = tl.arange(0, 128)
    partner = feature ^ 64
    valid = token < tokens
    input_offset = (token * stride + head * 128)[:, None] + feature[None, :]
    output_offset = row[:, None] * 128 + feature[None, :]
    stat_offset = tl.where(is_query, row, row + tokens * query_heads)
    freq_token = token % length if shared_freq else token
    freq_offset = freq_token[:, None] * 128

    values = tl.load(tl.where(is_query, query, key) + input_offset, valid[:, None], other=0).to(tl.float32)
    scale = tl.load(tl.where(is_query, query_weight, key_weight) + feature).to(tl.float32)
    cosine = tl.load(cos + freq_offset + feature[None, :], valid[:, None], other=0).to(tl.float32)
    output = tl.where(is_query, out_query, out_key)
    if backward:
        gradients = tl.where(is_query, grad_query, grad_key)
        direct = tl.load(gradients + output_offset, valid[:, None], other=0).to(tl.float32)
        rotated = tl.load(
            gradients + output_offset + (partner - feature)[None, :], valid[:, None], other=0,
        ).to(tl.float32)
        sine = tl.load(sin + freq_offset + partner[None, :], valid[:, None], other=0).to(tl.float32)
        rotated = tl.where(feature[None, :] >= 64, -rotated, rotated)
        upstream = _bf16(_bf16(direct * cosine) + _bf16(rotated * sine))

        inverse_std = tl.load(rstd + stat_offset, valid, other=0)
        d_normalized = _bf16(upstream * scale[None, :])
        d_inverse_std = tl.sum(d_normalized * values, axis=1)
        inverse_std_cubed = (inverse_std * inverse_std) * inverse_std
        d_variance = (-0.5 * (d_inverse_std * inverse_std_cubed)) / 128
        d_values = d_normalized * inverse_std[:, None] + (2.0 * values) * d_variance[:, None]
        tl.store(output + output_offset, d_values, valid[:, None])

        normalized = _bf16(values * inverse_std[:, None])
        d_scale = _bf16(upstream * normalized)
        tl.store(partial_dw + block * 128 + feature, tl.sum(d_scale, axis=0))
    else:
        inverse_std = tl.rsqrt(tl.sum(values * values, axis=1) / 128 + eps)
        scaled = _bf16(_bf16(values * inverse_std[:, None]) * scale[None, :])
        partner_values = tl.load(
            tl.where(is_query, query, key) + input_offset + (partner - feature)[None, :],
            valid[:, None], other=0,
        ).to(tl.float32)
        partner_scale = tl.load(tl.where(is_query, query_weight, key_weight) + partner).to(tl.float32)
        rotated = _bf16(_bf16(partner_values * inverse_std[:, None]) * partner_scale[None, :])
        rotated = tl.where(feature[None, :] < 64, -rotated, rotated)
        sine = tl.load(sin + freq_offset + feature[None, :], valid[:, None], other=0).to(tl.float32)
        tl.store(output + output_offset, _bf16(scaled * cosine) + _bf16(rotated * sine), valid[:, None])
        tl.store(rstd + stat_offset, inverse_std, valid)


def _shape(query, key):
    batch, length, dim = query.shape
    return batch * length, length, dim // 128, key.shape[-1] // 128


def _launch(query, key, q_weight, k_weight, cos, sin, rstd, out_query, out_key, eps, grad=None, partial=None):
    tokens, length, q_heads, k_heads = _shape(query, key)
    tile = 16
    q_blocks = triton.cdiv(tokens * q_heads, tile)
    k_blocks = triton.cdiv(tokens * k_heads, tile)
    with torch.cuda.device(query.device):
        _norm_rotate[(q_blocks + k_blocks,)](
            query, key, q_weight, k_weight, cos, sin, rstd, out_query, out_key,
            *(grad if grad is not None else (None, None)), partial, tokens, length, q_blocks,
            q_heads, k_heads, query.stride(1), eps, cos.shape[0] == 1, grad is not None, tile,
            enable_fp_fusion=False,
        )


class FusedQKNormRotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, q_weight, k_weight, cos, sin, eps):
        tokens, _, q_heads, k_heads = _shape(query, key)
        rstd = torch.empty(tokens * (q_heads + k_heads), dtype=torch.float32, device=query.device)
        out_query = query.new_empty((*query.shape[:2], q_heads, 128))
        out_key = key.new_empty((*key.shape[:2], k_heads, 128))
        _launch(query, key, q_weight, k_weight, cos, sin, rstd, out_query, out_key, eps)
        ctx.save_for_backward(query, key, q_weight, k_weight, cos, sin, rstd)
        ctx.eps = eps
        ctx.gradients = (gradient_destination(q_weight), gradient_destination(k_weight))
        return out_query, out_key

    @staticmethod
    def backward(ctx, grad_query, grad_key):
        query, key, q_weight, k_weight, cos, sin, rstd = ctx.saved_tensors
        tokens, _, q_heads, k_heads = _shape(query, key)
        q_blocks = triton.cdiv(tokens * q_heads, 16)
        k_blocks = triton.cdiv(tokens * k_heads, 16)
        d_query = query.new_empty(query.shape)
        d_key = key.new_empty(key.shape)
        partial = torch.empty((q_blocks + k_blocks, 128), dtype=torch.float32, device=query.device)
        _launch(
            query, key, q_weight, k_weight, cos, sin, rstd, d_query, d_key, ctx.eps,
            grad=(grad_query.contiguous(), grad_key.contiguous()), partial=partial,
        )
        q_destination, k_destination = ctx.gradients
        if q_destination is not None and k_destination is not None:
            d_q_weight, d_k_weight = reduce_norm_weight(partial, q_destination, k_destination, q_blocks)
        else:
            d_q_weight = partial[:q_blocks].sum(dim=0).to(q_weight.dtype)
            d_k_weight = partial[q_blocks:].sum(dim=0).to(k_weight.dtype)
        return d_query, d_key, d_q_weight, d_k_weight, None, None, None
