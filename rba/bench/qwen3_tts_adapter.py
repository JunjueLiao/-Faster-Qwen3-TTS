"""numerics adapter for Qwen3-TTS-12Hz-1.7B-Base SFT (finetuning/sft_12hz.py).

build() runs everything in the tree's finetuning/sft_12hz.py train() before `for epoch in range(num_epochs):`
verbatim, through an AST-extracted `_bench_setup()` that returns train()'s locals (so the candidate's own setup
code and modules run: model loading, TTSDataset, DataLoader, AdamW, accelerator.prepare). step() runs ONE optimizer
step = `gradient_accumulation_steps` (4) executions of the verbatim body of
`for step, batch in enumerate(train_dataloader):`, fed fixed batches.

Gate 0 of the bench requires the `if __name__ == "__main__":` block and all of train() outside the per-step loop
body (argument parsing, setup, the per-epoch checkpoint block) to equal the reference AST.

Data order: the DataLoader is built with shuffle=True and no generator, so the bench pins the sampler's generator
to the case seed (same permutation for reference and every candidate, independent of RNG draws elsewhere).

Deterministic mode (`numerics record --deterministic`):
  - FLASH_ATTENTION_DETERMINISTIC=1 (transformers 4.57.3's flash-attention wrapper honours it), and
    flash_attn.* entry points wrapped to force `deterministic=True` for direct calls;
  - torch.use_deterministic_algorithms(True, warn_only=False) (strict).
"""
import ast
import gc
import hashlib
import importlib
import math
import os
import sys
from pathlib import Path

import torch

from numerics.adapter import Adapter, Objects

from bench import recipe

WRAPPER_PREFIXES = ('module.', '_orig_mod.', '_checkpoint_wrapped_module.')
FLASH_FUNCS = (
    'flash_attn_varlen_func',
    'flash_attn_func',
    'flash_attn_qkvpacked_func',
    'flash_attn_kvpacked_func',
    'flash_attn_varlen_qkvpacked_func',
    'flash_attn_varlen_kvpacked_func',
)


def strip(name: str) -> str:
    for p in WRAPPER_PREFIXES:
        name = name.replace(p, '')
    return name


def force_deterministic_flash_attn():
    os.environ['FLASH_ATTENTION_DETERMINISTIC'] = '1'
    for name in ('flash_attn', 'flash_attn.flash_attn_interface', 'flash_attn_interface'):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        for fn in FLASH_FUNCS:
            f = getattr(mod, fn, None)
            if f is None or getattr(f, '_bench_deterministic', False):
                continue

            def wrapped(*args, _f=f, **kwargs):
                kwargs['deterministic'] = True
                return _f(*args, **kwargs)

            wrapped._bench_deterministic = True
            setattr(mod, fn, wrapped)


def _digest_batch(batch) -> str:
    h = hashlib.sha256()
    items = batch.items() if isinstance(batch, dict) else [('tensor', batch)]
    for k, v in sorted(items, key=lambda kv: str(kv[0])):
        h.update(str(k).encode())
        if isinstance(v, torch.Tensor):
            h.update(str(v.dtype).encode() + str(tuple(v.shape)).encode())
            h.update(v.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()[:16]


class CyclingFeed:
    """Walks the tree's own DataLoader epoch after epoch and remembers a digest of every micro-batch it hands out."""

    def __init__(self, dataloader):
        self.dl = dataloader
        self.it = None
        self.epoch = 0
        self.step_in_epoch = 0
        self.digests = []

    def next_batch(self):
        if self.it is None:
            self.it = iter(self.dl)
        try:
            batch = next(self.it)
        except StopIteration:
            self.epoch += 1
            self.step_in_epoch = 0
            self.it = iter(self.dl)
            batch = next(self.it)
        step_idx = self.step_in_epoch
        self.step_in_epoch += 1
        self.digests.append(_digest_batch(batch))
        return self.epoch, step_idx, batch


def split_train_ast(entry: Path):
    """train() of finetuning/sft_12hz.py -> (setup code returning train()'s locals, verbatim per-microstep body)."""
    src = entry.read_text()
    tree = ast.parse(src, filename=str(entry))
    train_fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'train'), None)
    if train_fn is None:
        raise RuntimeError(f'no train() function in {entry}')
    globals_stmts = [s for s in train_fn.body if isinstance(s, ast.Global)]
    epoch_idx = next(
        (i for i, s in enumerate(train_fn.body) if isinstance(s, ast.For) and isinstance(s.target, ast.Name)
         and s.target.id == 'epoch'),
        None,
    )
    if epoch_idx is None:
        raise RuntimeError(f'no `for epoch in ...` loop in train() of {entry}')
    epoch_for = train_fn.body[epoch_idx]
    if not epoch_for.body or not isinstance(epoch_for.body[0], ast.For):
        raise RuntimeError(f'expected `for step, batch in enumerate(train_dataloader):` first in the epoch loop of {entry}')
    step_for = epoch_for.body[0]

    setup_body = list(train_fn.body[:epoch_idx])
    setup_body.append(ast.Return(value=ast.Call(func=ast.Name(id='locals', ctx=ast.Load()), args=[], keywords=[])))
    setup_fn = ast.FunctionDef(
        name='_bench_setup',
        args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=setup_body,
        decorator_list=[],
    )
    setup_mod = ast.Module(body=[setup_fn], type_ignores=[])
    ast.fix_missing_locations(setup_mod)
    step_mod = ast.Module(body=list(globals_stmts) + list(step_for.body), type_ignores=[])
    ast.fix_missing_locations(step_mod)
    return compile(setup_mod, filename=str(entry), mode='exec'), compile(step_mod, filename=str(entry), mode='exec')


def _unwrap(obj):
    """accelerate's wrappers -> the object that owns the parameters / the optimizer state."""
    seen = set()
    while id(obj) not in seen:
        seen.add(id(obj))
        inner = None
        if isinstance(obj, torch.optim.Optimizer) or type(obj).__name__ == 'AcceleratedOptimizer':
            inner = getattr(obj, 'optimizer', None)
            if inner is not None and isinstance(inner, torch.optim.Optimizer):
                obj = inner
                continue
        if isinstance(obj, torch.nn.Module):
            for attr in ('module', '_orig_mod'):
                inner = getattr(obj, attr, None)
                if isinstance(inner, torch.nn.Module):
                    obj = inner
                    break
        else:
            break
    return obj


def _set_attn_impl(module, impl: str):
    for m in module.modules():
        cfg = getattr(m, 'config', None)
        if cfg is not None and hasattr(cfg, '_attn_implementation'):
            cfg._attn_implementation = impl


class Qwen3TTSAdapter(Adapter):
    name = 'qwen3_tts_sft_12hz'

    def __init__(self, repo, model_path, train_jsonl, scratch, variant=None):
        self.repo = Path(repo).resolve()
        self.model_path = str(model_path)
        self.train_jsonl = str(train_jsonl)
        self.scratch = Path(scratch)
        if variant not in (None, 'eager_attn', 'sdpa_math', 'tf32_off'):
            raise ValueError(f'unknown variant {variant!r}')
        self.variant = variant
        self.case = {}
        self._ns = None
        self._step_code = None
        self._handles = []
        self._patched = []
        self._feed = None
        self._groups = {}
        self._invariants = {}

    def configure(self, case):
        self.case = dict(case)

    def _release(self):
        for h in self._handles:
            h.remove()
        self._handles = []
        for obj, name, orig in self._patched:
            try:
                setattr(obj, name, orig)
            except Exception:
                pass
        self._patched = []
        self._ns = None
        self._feed = None
        self._groups = {}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ build
    def build(self, seed, golden=False):
        if golden:
            raise SystemExit('Qwen3-TTS-1.7B trains in bf16 without fp32 master weights; no fp64 golden record')
        if torch.are_deterministic_algorithms_enabled():
            force_deterministic_flash_attn()
            torch.use_deterministic_algorithms(True, warn_only=False)
        self._release()
        losses_only = bool(self.case.get('losses_only'))

        os.chdir(self.repo)
        for p in (str(self.repo / 'finetuning'), str(self.repo)):
            if p in sys.path:
                sys.path.remove(p)
            sys.path.insert(0, p)
        for mod_name in list(sys.modules):
            if mod_name in ('sft_12hz', 'dataset') or mod_name == 'qwen_tts' or mod_name.startswith('qwen_tts.'):
                del sys.modules[mod_name]

        entry = self.repo / recipe.ENTRY
        mod = importlib.import_module('sft_12hz')
        if Path(mod.__file__).resolve() != entry.resolve():
            raise RuntimeError(f'sft_12hz imported from {mod.__file__}, not {entry}')
        qwen_mod = importlib.import_module('qwen_tts')
        if not str(Path(qwen_mod.__file__).resolve()).startswith(str(self.repo)):
            raise RuntimeError(f'qwen_tts imported from {qwen_mod.__file__}, not under {self.repo}')

        setup_code, self._step_code = split_train_ast(entry)
        case_scratch = self.scratch / f'{self.case.get("name", "case")}_s{seed}'
        case_scratch.mkdir(parents=True, exist_ok=True)
        ns = vars(mod)
        exec(setup_code, ns)
        saved_argv = sys.argv
        sys.argv = [str(entry), *recipe.argv(case_scratch, self.model_path, self.train_jsonl)]
        try:
            setup_locals = ns['_bench_setup']()
        finally:
            sys.argv = saved_argv
            ns.pop('_bench_setup', None)
        ns.update(setup_locals)
        self._ns = ns
        self.accelerator = ns['accelerator']
        self.model = ns['model']
        self.optimizer = ns['optimizer']
        self.train_dataloader = ns['train_dataloader']
        self.args = ns['args']
        self._unwrapped_model = _unwrap(self.model)
        self._unwrapped_opt = _unwrap(self.optimizer)

        if self.variant == 'eager_attn':
            _set_attn_impl(self._unwrapped_model, 'eager')
        elif self.variant == 'sdpa_math':
            _set_attn_impl(self._unwrapped_model, 'sdpa')
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        elif self.variant == 'tf32_off':
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        # Fixed data order: the sampler draws from its own generator, seeded with the case seed.
        sampler = getattr(self.train_dataloader, 'sampler', None)
        if hasattr(sampler, 'generator') and sampler.generator is None:
            sampler.generator = torch.Generator().manual_seed(int(seed))
        self._feed = CyclingFeed(self.train_dataloader)

        # Observers (same arguments, same return values): the per-micro-step losses and the pre-clip grad norm.
        self._micro_talker_losses = []
        self._micro_sub_losses = []
        self._micro_total_losses = []
        self._last_grad_norm = None

        def talker_hook(_m, _inp, out):
            loss = getattr(out, 'loss', None)
            if isinstance(loss, torch.Tensor):
                self._micro_talker_losses.append(loss.detach().clone())

        self._handles.append(self._unwrapped_model.talker.register_forward_hook(talker_hook))

        cp = self._unwrapped_model.talker.code_predictor
        orig_fwd_ft = cp.forward_finetune

        def wrapped_fwd_ft(*a, **kw):
            out = orig_fwd_ft(*a, **kw)
            loss = getattr(out, 'loss', None)
            if isinstance(loss, torch.Tensor):
                self._micro_sub_losses.append(loss.detach().clone())
            return out

        cp.forward_finetune = wrapped_fwd_ft
        self._patched.append((cp, 'forward_finetune', orig_fwd_ft))

        orig_backward = self.accelerator.backward

        def wrapped_backward(loss, *a, **kw):
            if isinstance(loss, torch.Tensor):
                self._micro_total_losses.append(loss.detach().clone())
            return orig_backward(loss, *a, **kw)

        self.accelerator.backward = wrapped_backward
        self._patched.append((self.accelerator, 'backward', orig_backward))

        orig_clip = self.accelerator.clip_grad_norm_

        def wrapped_clip(parameters, max_norm, *a, **kw):
            norm = orig_clip(parameters, max_norm, *a, **kw)
            if norm is not None:
                self._last_grad_norm = torch.as_tensor(norm).detach().clone()
            return norm

        self.accelerator.clip_grad_norm_ = wrapped_clip
        self._patched.append((self.accelerator, 'clip_grad_norm_', orig_clip))

        # Initial weights of the trained groups, for the update-size statistics (trajectories).
        device = self._unwrapped_model.talker.codec_head.weight.device if losses_only else 'cpu'
        self._groups = {
            'talker': ([p for p in self._unwrapped_model.talker.parameters()],
                       [p.detach().to(device).clone() for p in self._unwrapped_model.talker.parameters()]),
            'code_predictor': ([p for p in cp.parameters()],
                               [p.detach().to(device).clone() for p in cp.parameters()]),
        }
        self._total_steps = int(self.case.get('steps', 1))

    def objects(self):
        return Objects(
            models={'model': self._unwrapped_model},
            optimizers={'opt': self._unwrapped_opt},
            sync={'model': 'replicated'},
            capture_outputs=('model.talker', 'model.talker.code_predictor.model'),
            count_forwards=False,
        )

    # ------------------------------------------------------------------ steps
    def phases(self):
        return ['sft']

    def set_phase(self, phase, step):
        if phase != 'sft':
            raise RuntimeError(f'unknown phase {phase!r}')

    def batch(self, step, rank):
        return None                      # the tree's own DataLoader hands out the pinned batches; CyclingFeed digests them

    def _update_stats(self, prefix, params, init, out, full=True):
        """Layout-invariant statistics of theta - theta0 over a parameter group (float32 on the parameter's device):
        l2 (||theta - theta0||), and with full: mean |delta| over non-zero initial weights with |theta0| < 2^-11
        (small_w, where bf16 ULP <= 2^-19 << lr=2e-5) and |theta0| < 2^-14 (small_w_fine, ULP <= 2^-22)."""
        dev = params[0].device
        z = lambda: torch.zeros((), dtype=torch.float64, device=dev)  # noqa: E731
        sq = z()
        s11, n11, s14, n14 = z(), z(), z(), z()
        with torch.no_grad():
            for p, p0 in zip(params, init):
                th0 = p0.to(device=p.device, dtype=torch.float32)
                d = p.detach().float() - th0
                sq += d.double().pow(2).sum()
                if full:
                    a0 = th0.abs()
                    ad = d.abs()
                    m11 = (a0 > 0) & (a0 < (2.0 ** -11))
                    if m11.any():
                        s11 += ad[m11].double().sum()
                        n11 += m11.double().sum()
                    m14 = (a0 > 0) & (a0 < (2.0 ** -14))
                    if m14.any():
                        s14 += ad[m14].double().sum()
                        n14 += m14.double().sum()
        out[f'{prefix}/l2'] = torch.sqrt(sq)
        if full:
            out[f'{prefix}/small_w'] = s11 / n11.clamp(min=1)
            out[f'{prefix}/small_w_fine'] = s14 / n14.clamp(min=1)

    def step(self, step, batch):
        ga = int(self.accelerator.gradient_accumulation_steps)
        if ga != recipe.GRAD_ACCUM:
            raise RuntimeError(f'gradient_accumulation_steps={ga}, expected {recipe.GRAD_ACCUM}')
        before_digests = len(self._feed.digests)
        self._micro_talker_losses.clear()
        self._micro_sub_losses.clear()
        self._micro_total_losses.clear()
        self._last_grad_norm = None

        for _ in range(ga):
            epoch, step_in_epoch, mbatch = self._feed.next_batch()
            self._ns['epoch'] = epoch
            self._ns['step'] = step_in_epoch
            self._ns['batch'] = mbatch
            exec(self._step_code, self._ns)

        if len(self._micro_total_losses) != ga:
            raise RuntimeError(f'expected {ga} backward calls per optimizer step, saw {len(self._micro_total_losses)}')
        if len(self._micro_talker_losses) != ga:
            raise RuntimeError(f'expected {ga} talker forward calls per optimizer step, saw {len(self._micro_talker_losses)}')
        if len(self._micro_sub_losses) != ga:
            raise RuntimeError(f'expected {ga} code_predictor forward_finetune calls, saw {len(self._micro_sub_losses)}')
        if self._last_grad_norm is None:
            raise RuntimeError('the optimizer step did not clip gradients: no sync_gradients step in this optimizer step')

        losses = {
            'total': torch.stack([x.double() for x in self._micro_total_losses]).mean(),
            'talker': torch.stack([x.double() for x in self._micro_talker_losses]).mean(),
            'sub_talker': torch.stack([x.double() for x in self._micro_sub_losses]).mean(),
            'grad_norm': self._last_grad_norm.double(),
        }
        for i, x in enumerate(self._micro_total_losses):
            losses[f'm{i}_total'] = x.double()
        # update statistics after every optimizer step: the L2 drift always; the small-weight means (more kernels)
        # in trajectories, on the first 8 optimizer steps, where the statistical gate's endpoints read them
        full = bool(self.case.get('losses_only')) and step < 8
        for name, (params, init) in self._groups.items():
            self._update_stats(f'update/{name}', params, init, losses, full=full)

        self._invariants = {
            'grad_accum': ga,
            'micro_steps': ga,
            'batch_size': int(self.args.batch_size),
            'weight_decay': float(self._unwrapped_opt.param_groups[0]['weight_decay']),
            'data/batches': ','.join(self._feed.digests[before_digests:]),
            'args': ' '.join(
                sorted(
                    f'{k}={v}' for k, v in vars(self.args).items()
                    if k not in ('output_model_path', 'init_model_path', 'train_jsonl')
                )
            ),
        }
        return losses

    def invariants(self):
        return dict(self._invariants)

    def canonical(self, kind, name, tensor):
        return {strip(name): tensor}

    def save_state(self, path):
        raise NotImplementedError('cases start from the frozen pretrained checkpoint')

    def load_state(self, path):
        raise NotImplementedError('cases start from the frozen pretrained checkpoint')
