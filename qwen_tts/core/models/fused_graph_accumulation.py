# SPDX-License-Identifier: Apache-2.0

import os

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["size", "parameter_index"])
def _store_gradient(dst, src, flags, size, parameter_index, tile: tl.constexpr):
    indices = tl.program_id(0) * tile + tl.arange(0, tile)
    valid = indices < size
    gradient = tl.load(src + indices, valid, other=0)
    if tl.load(flags + parameter_index) != 0:
        previous = tl.load(dst + indices, valid, other=0)
        gradient = (previous.to(tl.float32) + gradient.to(tl.float32)).to(tl.bfloat16)
    tl.store(dst + indices, gradient, valid)


@triton.jit(do_not_specialize=["pairs", "parameter_index"])
def _store_packed_gradient(dst, src, flags, pairs, parameter_index, tile: tl.constexpr):
    dst = dst.to(tl.pointer_type(tl.uint32))
    src = src.to(tl.pointer_type(tl.uint32))
    indices = tl.program_id(0) * tile + tl.arange(0, tile)
    valid = indices < pairs
    gradient = tl.load(src + indices, valid, other=0)
    if tl.load(flags + parameter_index) != 0:
        previous = tl.load(dst + indices, valid, other=0)
        # Ampere implements packed BF16 addition as FMA with a multiplier of one.
        gradient = tl.inline_asm_elementwise(
            "{ .reg .b32 one; mov.b32 one, 0x3f803f80; fma.rn.bf16x2 $0, $1, one, $2; }",
            constraints="=r,r,r", args=[previous, gradient], dtype=tl.uint32, is_pure=True, pack=1,
        )
    tl.store(dst + indices, gradient, valid)


def store_gradient(buffer, gradient, flags, parameter_index):
    gradient = gradient.contiguous()
    size = gradient.numel()
    if (
        os.getenv("QWEN_TTS_PACKED_GRAPH_GRADIENTS") == "1"
        and size % 2 == 0 and buffer.data_ptr() % 4 == 0 and gradient.data_ptr() % 4 == 0
        and torch.cuda.get_device_capability(buffer.device)[0] >= 8
    ):
        pairs = size // 2
        tile = 1024
        _store_packed_gradient[(triton.cdiv(pairs, tile),)](
            buffer, gradient, flags, pairs, parameter_index, tile,
        )
        return buffer
    tile = 4096
    _store_gradient[(triton.cdiv(size, tile),)](buffer, gradient, flags, size, parameter_index, tile)
    return buffer
