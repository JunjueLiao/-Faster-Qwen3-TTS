# SPDX-License-Identifier: Apache-2.0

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


def store_gradient(buffer, gradient, flags, parameter_index):
    gradient = gradient.contiguous()
    size = gradient.numel()
    tile = 4096
    _store_gradient[(triton.cdiv(size, tile),)](buffer, gradient, flags, size, parameter_index, tile)
    return buffer
