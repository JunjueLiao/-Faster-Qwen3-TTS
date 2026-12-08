# SPDX-License-Identifier: Apache-2.0

import os
from contextlib import contextmanager

import torch


def graph_capacities(variable):
    value = os.getenv(variable, "0")
    if not value or value == "0":
        return ()
    capacities = tuple(sorted({int(capacity) for capacity in value.split(",")}))
    if capacities[0] <= 0:
        raise ValueError(f"{variable} must contain positive capacities, or 0 to disable capture")
    return capacities


class GraphWorkspace:
    """Allow mutually exclusive graph shapes to reuse weight-gradient storage."""

    def __init__(self, parameters):
        with torch.cuda.device(parameters[0].device):
            self.pool = torch.cuda.graph_pool_handle()
            self.stream = torch.cuda.current_stream()
            self.gradients = tuple(torch.empty_like(parameter) for parameter in parameters)
        self.busy = False

    @contextmanager
    def redirect_gradients(self, parameters):
        def into(buffer):
            def save(gradient):
                return buffer.copy_(gradient)
            return save

        handles = [
            parameter.register_hook(into(buffer)) for parameter, buffer in zip(parameters, self.gradients)
        ]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()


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

    def __init__(self, function, static_inputs, parameters, workspace=None):
        self.addresses = tuple(parameter.data_ptr() for parameter in parameters)
        self.input_signature = self.signature(static_inputs)
        self.busy = False
        self.workspace = workspace
        with torch.cuda.device(static_inputs[0].device):
            if workspace is None:
                self.callable = torch.cuda.make_graphed_callables(
                    function, (*static_inputs, *parameters), num_warmup_iters=1,
                )
            else:
                with workspace.redirect_gradients(parameters):
                    self.callable = torch.cuda.make_graphed_callables(
                        function, (*static_inputs, *parameters), num_warmup_iters=1, pool=workspace.pool,
                    )

    @staticmethod
    def signature(inputs):
        return tuple((t.shape, t.dtype, t.device, t.requires_grad) for t in inputs)

    def replay(self, inputs, parameters):
        owner = self
        if self.workspace is not None:
            owner = self.workspace
            if torch.cuda.current_stream(inputs[0].device) != owner.stream:
                return None
        if (
            owner.busy or self.input_signature != self.signature(inputs)
            or self.addresses != tuple(parameter.data_ptr() for parameter in parameters)
        ):
            return None
        owner.busy = True
        return self.callable(*_CopyGraphGradients.apply(owner, *inputs, *parameters))
