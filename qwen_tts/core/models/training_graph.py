# SPDX-License-Identifier: Apache-2.0

import os
from contextlib import contextmanager

import torch

from .graph_linear import graph_gradient_destinations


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
        self.parameters = parameters
        self.accumulate = (
            os.getenv("QWEN_TTS_ACCUMULATE_IN_GRAPHS") == "1"
            and all(p.dtype == torch.bfloat16 and p.is_contiguous() for p in parameters)
        )
        self.direct_linear_gradients = self.accumulate and os.getenv("QWEN_TTS_DIRECT_LINEAR_GRADIENTS") == "1"
        self.direct_norm_gradients = self.accumulate and os.getenv("QWEN_TTS_DIRECT_NORM_GRADIENTS") == "1"
        with torch.cuda.device(parameters[0].device):
            self.pool = torch.cuda.graph_pool_handle()
            self.stream = torch.cuda.current_stream()
            self.gradients = tuple(torch.empty_like(parameter) for parameter in parameters)
            flags_dtype = torch.float32 if self.direct_linear_gradients else torch.uint8
            self.flags = torch.zeros(len(parameters), dtype=flags_dtype, device=parameters[0].device) if self.accumulate else None
            if self.direct_linear_gradients:
                self.gemm_alpha = torch.ones((), dtype=torch.float32, device=parameters[0].device)
        self.busy = False
        self.accumulation_active = False

    @contextmanager
    def redirect_gradients(self, parameters):
        if self.accumulate:
            from .fused_graph_accumulation import store_gradient

        def into(buffer, index):
            def save(gradient):
                if self.accumulate:
                    if (
                        (self.direct_linear_gradients or self.direct_norm_gradients)
                        and gradient.data_ptr() == buffer.data_ptr()
                    ):
                        return gradient
                    return store_gradient(buffer, gradient, self.flags, index)
                return buffer.copy_(gradient)
            return save

        handles = [
            parameter.register_hook(into(buffer, index))
            for index, (parameter, buffer) in enumerate(zip(parameters, self.gradients))
        ]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def prepare_backward(self):
        previous = [parameter.grad for parameter in self.parameters]
        self.accumulation_active = torch.autograd._is_checkpoint_valid() and not any(
            p._backward_hooks or p._post_accumulate_grad_hooks
            or (g is not None and g.layout != torch.strided)
            for p, g in zip(self.parameters, previous)
        )
        if not self.accumulation_active:
            # A gradient query must leave any earlier accumulated gradients alone.
            for parameter, gradient, buffer in zip(self.parameters, previous, self.gradients):
                if gradient is not None and gradient.layout == torch.strided and gradient.data_ptr() == buffer.data_ptr():
                    parameter.grad = gradient.clone()
            self.flags.zero_()
            return

        existing = [gradient is not None for gradient in previous]
        buffers, sources = [], []
        for gradient, buffer in zip(previous, self.gradients):
            if gradient is not None and gradient.data_ptr() != buffer.data_ptr():
                buffers.append(buffer)
                sources.append(gradient)
        if buffers:
            torch._foreach_copy_(buffers, sources)
        if all(existing):
            self.flags.fill_(1)
        elif any(existing):
            flags = torch.tensor(existing, dtype=self.flags.dtype, pin_memory=True)
            self.flags.copy_(flags, non_blocking=True)
        else:
            self.flags.zero_()


class _PrepareGraphGradients(torch.autograd.Function):
    @staticmethod
    def forward(ctx, workspace, *outputs):
        ctx.workspace = workspace
        return outputs

    @staticmethod
    def backward(ctx, *grads):
        ctx.workspace.prepare_backward()
        return None, *grads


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
        graph = ctx.graph
        parameter_slots = ()
        if getattr(graph, "accumulation_active", False):
            count = len(graph.parameters)
            input_grads, parameter_grads = grads[:-count], grads[-count:]
            for parameter, gradient in zip(graph.parameters, parameter_grads):
                if gradient is not None:
                    parameter.grad = gradient
            parameter_slots = (None,) * count
            graph.accumulation_active = False
            grads = input_grads

        # Other gradients must be independent of the buffers used on replay.
        copies = tuple(torch.empty_like(grad) if grad is not None else None for grad in grads)
        destinations = [copy for copy in copies if copy is not None]
        sources = [grad for grad in grads if grad is not None]
        if destinations:
            torch._foreach_copy_(destinations, sources)
        graph.busy = False
        return (None, *copies, *parameter_slots)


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
                with workspace.redirect_gradients(parameters), graph_gradient_destinations(workspace):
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
        output = self.callable(*_CopyGraphGradients.apply(owner, *inputs, *parameters))
        if self.workspace is not None and self.workspace.accumulate:
            if isinstance(output, torch.Tensor):
                return _PrepareGraphGradients.apply(owner, output)[0]
            return _PrepareGraphGradients.apply(owner, *output)
        return output
