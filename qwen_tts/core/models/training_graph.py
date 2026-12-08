# SPDX-License-Identifier: Apache-2.0

import torch


class _CopyGraphGradients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, graph, *inputs):
        ctx.graph = graph
        ctx.set_materialize_grads(False)
        outputs = tuple(t.view_as(t) for t in inputs)
        ctx.mark_non_differentiable(*(out for t, out in zip(inputs, outputs) if not t.requires_grad))
        return outputs

    @staticmethod
    def backward(ctx, *grads):
        # The graph returns fixed buffers. Autograd may otherwise install one
        # directly as a parameter gradient and overwrite it on the next replay.
        copies = tuple(torch.empty_like(grad) if grad is not None else None for grad in grads)
        destinations = [copy for copy in copies if copy is not None]
        sources = [grad for grad in grads if grad is not None]
        if destinations:
            torch._foreach_copy_(destinations, sources)
        ctx.graph.busy = False
        return (None, *copies)


class TrainingGraph:
    """Capture one training shape, with a forward/backward pair in flight."""

    def __init__(self, function, static_inputs, parameters):
        self.addresses = tuple(parameter.data_ptr() for parameter in parameters)
        self.input_signature = self.signature(static_inputs)
        self.busy = False
        with torch.cuda.device(static_inputs[0].device):
            self.callable = torch.cuda.make_graphed_callables(
                function, (*static_inputs, *parameters), num_warmup_iters=1,
            )

    @staticmethod
    def signature(inputs):
        return tuple((t.shape, t.dtype, t.device, t.requires_grad) for t in inputs)

    def replay(self, inputs, parameters):
        if (
            self.busy or self.input_signature != self.signature(inputs)
            or self.addresses != tuple(parameter.data_ptr() for parameter in parameters)
        ):
            return None
        self.busy = True
        return self.callable(*_CopyGraphGradients.apply(self, *inputs, *parameters))
