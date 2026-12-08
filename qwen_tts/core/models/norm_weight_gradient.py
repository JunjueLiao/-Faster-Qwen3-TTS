# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["first_rows", "second_rows"])
def _reduce_norm_weight(
    partial, first, second, first_flag, second_flag,
    first_rows, second_rows, cols: tl.constexpr, row_tile: tl.constexpr,
    col_tile: tl.constexpr, paired: tl.constexpr,
):
    column = tl.program_id(0) * col_tile + tl.arange(0, col_tile)
    row = tl.arange(0, row_tile)
    if paired:
        is_first = tl.program_id(1) == 0
        start = tl.where(is_first, 0, first_rows)
        rows = tl.where(is_first, first_rows, second_rows)
        output = tl.where(is_first, first, second)
        flag = tl.where(is_first, first_flag, second_flag)
    else:
        start, rows, output, flag = 0, first_rows, first, first_flag
    values = tl.load(
        partial + (start + row[:, None]) * cols + column[None, :],
        (row[:, None] < rows) & (column[None, :] < cols),
        other=0,
    )
    # Match the BF16 store that normally precedes gradient accumulation.
    reduced = tl.sum(values, axis=0).to(tl.bfloat16)
    if tl.load(flag) != 0:
        previous = tl.load(output + column, column < cols, other=0).to(tl.float32)
        reduced = (reduced.to(tl.float32) + previous).to(tl.bfloat16)
    tl.store(output + column, reduced, column < cols)


def reduce_norm_weight(partial, destination, other=None, split=None):
    first, _, first_flag = destination
    second, _, second_flag = destination if other is None else other
    rows, cols = partial.shape
    first_rows = rows if split is None else split
    second_rows = rows - first_rows
    col_tile = 4 if cols == 128 else 8
    with torch.cuda.device(partial.device):
        _reduce_norm_weight[(triton.cdiv(cols, col_tile), 1 if other is None else 2)](
            partial, first, second, first_flag, second_flag, first_rows, second_rows,
            cols, triton.next_power_of_2(max(first_rows, second_rows)), col_tile, other is not None,
        )
    return first, second
