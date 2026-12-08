# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["tokens", "length"])
def _rotate(q, k, cos, sin, out_q, out_k, tokens, length, q_heads: tl.constexpr, k_heads: tl.constexpr,
            width: tl.constexpr, tile: tl.constexpr, shared_freq: tl.constexpr, backward: tl.constexpr):
    index = tl.program_id(0) * tile + tl.arange(0, tile)
    token = index // ((q_heads + k_heads) * width)
    head = index // width % (q_heads + k_heads)
    col = index % width
    pair = col ^ (width // 2)
    valid = token < tokens
    is_query = head < q_heads

    q_offset = (token * q_heads + head) * width + col
    k_offset = (token * k_heads + head - q_heads) * width + col
    source = tl.where(is_query, q + q_offset, k + k_offset)
    output = tl.where(is_query, out_q + q_offset, out_k + k_offset)
    value = tl.load(source, valid, other=0).to(tl.float32)
    rotated = tl.load(source + pair - col, valid, other=0).to(tl.float32)
    if backward:
        # Transpose of the forward transform uses its partner's sine coefficient.
        sin_col = pair
        rotated = tl.where(col >= width // 2, -rotated, rotated)
    else:
        sin_col = col
        rotated = tl.where(col < width // 2, -rotated, rotated)
    frequency_token = token % length if shared_freq else token
    cosine = tl.load(cos + frequency_token * width + col, valid, other=0).to(tl.float32)
    sine = tl.load(sin + frequency_token * width + sin_col, valid, other=0).to(tl.float32)
    direct = (value * cosine).to(tl.bfloat16).to(tl.float32)
    cross = (rotated * sine).to(tl.bfloat16).to(tl.float32)
    tl.store(output, direct + cross, valid)


def _launch(q, k, cos, sin, backward):
    batch, length, q_heads, width = q.shape
    k_heads = k.shape[2]
    tokens = batch * length
    out_q, out_k = torch.empty_like(q), torch.empty_like(k)
    tile = 512
    with torch.cuda.device(q.device):
        _rotate[(triton.cdiv(tokens * (q_heads + k_heads) * width, tile),)](
            q, k, cos, sin, out_q, out_k, tokens, length, q_heads, k_heads, width, tile, cos.shape[0] == 1, backward,
            enable_fp_fusion=False,
        )
    return out_q, out_k


class FusedRotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _launch(q, k, cos, sin, backward=False)

    @staticmethod
    def backward(ctx, grad_q, grad_k):
        cos, sin = ctx.saved_tensors
        dq, dk = _launch(grad_q.contiguous(), grad_k.contiguous(), cos, sin, backward=True)
        return dq, dk, None, None
