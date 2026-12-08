# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from torch.nn import functional as F


class _LookupWithRowGradients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, ids, rows, inverse):
        ctx.save_for_backward(weight, rows, inverse)
        return F.embedding(ids, weight)

    @staticmethod
    def backward(ctx, grad):
        weight, rows, inverse = ctx.saved_tensors
        compact = torch.ops.aten.embedding_dense_backward(
            grad.contiguous(), inverse, rows.numel(), -1, False,
        )
        previous = weight.grad
        accumulate = (
            torch.autograd._is_checkpoint_valid()
            and not torch.is_grad_enabled()
            and not weight._backward_hooks and not weight._post_accumulate_grad_hooks
            and (previous is None or previous.layout == torch.strided)
        )
        if accumulate and previous is not None:
            updated_rows = previous.index_select(0, rows) + compact
            previous.index_copy_(0, rows, updated_rows)
            return None, None, None, None

        dense = torch.zeros_like(weight)
        dense.index_copy_(0, rows, compact)
        if accumulate:
            weight.grad = dense
            return None, None, None, None
        return dense, None, None, None


class SFTTextEmbedding(nn.Embedding):
    def forward(self, input, row_map=None):
        if (
            row_map is not None and self.training and torch.is_grad_enabled() and self.weight.requires_grad
            and self.weight.is_cuda and self.weight.dtype == torch.bfloat16 and self.padding_idx is None
            and self.max_norm is None and not self.scale_grad_by_freq and not self.sparse
        ):
            return _LookupWithRowGradients.apply(self.weight, input, *row_map)
        return super().forward(input)
