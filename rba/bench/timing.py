"""Iteration timing and profiling of finetuning/sft_12hz.py run as __main__, nothing patched.

  python bench/timing.py --out <prefix> [--warmup 4] [--window 12] [--repeats 2] [--seed 10]
                         [--profile torch|nsys] [--profile-iters 4] -- <sft_12hz.py arguments>

One timed iteration = 1 optimizer step (= gradient_accumulation_steps = 4 micro-steps = 8 utterances),
detected via torch.optim.optimizer.register_optimizer_step_post_hook.
"""
import argparse
import bisect
import gc
import hashlib
import json
import os
import random
import runpy
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

T_START = time.perf_counter()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compile_count():
    utils = sys.modules.get('torch._dynamo.utils')
    if utils is None:
        return 0
    return int(utils.counters['stats']['unique_graphs'] + utils.counters['aot_autograd']['total'])


def rng_fingerprint():
    h = hashlib.sha256(torch.get_rng_state().numpy().tobytes())
    if torch.cuda.is_initialized():
        h.update(torch.cuda.get_rng_state().numpy().tobytes())
    return h.hexdigest()[:16]


BATCH_DIGESTS = []


def _digest_batch(batch):
    """Digest of one micro-batch: every key with dtype and shape; the values of the integer / bool / small tensors
    (ids, masks, labels). Large float tensors (the reference mels) enter by dtype and shape only, to keep the
    digest off the critical path (about 0.1 ms per micro-batch)."""
    h = hashlib.sha256()
    items = batch.items() if isinstance(batch, dict) else [('tensor', batch)]
    for k, v in sorted(items, key=lambda kv: str(kv[0])):
        h.update(str(k).encode())
        if isinstance(v, torch.Tensor):
            h.update(str(v.dtype).encode() + str(tuple(v.shape)).encode())
            if not v.is_floating_point() or v.numel() <= 1 << 17:
                h.update(v.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()[:16]


def instrument_dataloader(seed):
    """Judge-side instrumentation of torch's DataLoader, the same for every tree: (1) a sampler built with
    shuffle=True and no generator draws its permutation from a generator seeded with `seed`, so every run of every
    tree sees the same batches in the same order whatever else draws random numbers; (2) a digest of every
    micro-batch handed out is recorded. Batches themselves are passed through untouched."""
    from torch.utils.data import DataLoader

    orig = DataLoader.__iter__

    def iterating(self):
        sampler = getattr(self, 'sampler', None)
        if hasattr(sampler, 'generator') and sampler.generator is None:
            sampler.generator = torch.Generator().manual_seed(int(seed))
        for batch in orig(self):
            BATCH_DIGESTS.append(_digest_batch(batch))
            yield batch

    DataLoader.__iter__ = iterating


class StopTiming(BaseException):
    """BaseException so `except Exception` cannot swallow it."""


def kill_descendants():
    children = {}
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            with open(f'/proc/{d}/stat') as f:
                ppid = int(f.read().rsplit(')', 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(int(d))
    stack, found = [os.getpid()], []
    while stack:
        for c in children.get(stack.pop(), []):
            found.append(c)
            stack.append(c)
    for pid in found:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return len(found)


class TorchProfile:
    LABELS = (
        ('speaker_encoder', 'speaker_encoder'),
        ('talker', 'talker'),
        ('talker.model', 'talker_backbone'),
        ('talker.codec_head', 'codec_head'),
        ('talker.code_predictor', 'code_predictor'),
        ('talker.code_predictor.model', 'code_predictor_backbone'),
    )

    def __init__(self, out):
        self.out, self.prof, self.handles = out, None, []

    @staticmethod
    def _find_root():
        for obj in gc.get_objects():
            try:
                if isinstance(obj, torch.nn.Module) and type(obj).__name__ == 'Qwen3TTSForConditionalGeneration':
                    return obj
            except Exception:
                continue
        return None

    @staticmethod
    def _get_sub(root, dotted):
        obj = root
        for part in dotted.split('.'):
            inner = getattr(obj, '_orig_mod', None)
            if not hasattr(obj, part) and inner is not None:
                obj = inner
            obj = getattr(obj, part, None)
            if obj is None:
                return None
        return obj

    def start(self):
        root = self._find_root()
        if root is not None:
            for dotted, label in self.LABELS:
                mod = self._get_sub(root, dotted)
                if isinstance(mod, torch.nn.Module):
                    self._wrap(mod, label)
        from torch.profiler import ProfilerActivity, profile

        self.prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
            with_stack=False,
            profile_memory=False,
        )
        self.prof.__enter__()

    def _wrap(self, mod, label):
        ctx = {}

        def pre(_m, _a):
            r = torch.autograd.profiler.record_function(f'## {label}')
            r.__enter__()
            ctx.setdefault('stack', []).append(r)

        def post(_m, _a, _o):
            if ctx.get('stack'):
                ctx['stack'].pop().__exit__(None, None, None)

        self.handles.append(mod.register_forward_pre_hook(pre))
        self.handles.append(mod.register_forward_hook(post))

    def stop(self, span_s, iterations):
        self.prof.__exit__(None, None, None)
        for h in self.handles:
            h.remove()
        rank = int(os.environ.get('RANK', '0'))
        if rank != 0:
            return
        kernels, annotations, intervals, ops = {}, {}, [], {}
        spans, launched = [], []            # (label, start, end) of each wrapped call; (start, duration) of each kernel
        for e in self.prof.events():
            dev = str(getattr(e, 'device_type', ''))
            if e.name.startswith('## '):
                a = annotations.setdefault(e.name[3:], [0.0, 0, 0.0])
                a[1] += 1
                a[2] += e.cpu_time_total
                spans.append((e.name[3:], e.time_range.start, e.time_range.end))
            elif dev.endswith('CUDA') and not e.name.startswith(('Optimizer.', 'aten::', 'autograd::', 'ProfilerStep', 'cuda')):
                k = kernels.setdefault(e.name, [0.0, 0])
                k[0] += e.time_range.elapsed_us()
                k[1] += 1
                intervals.append((e.time_range.start, e.time_range.end))
                launched.append((e.time_range.start, e.time_range.elapsed_us()))
            elif e.name.startswith('aten::') or e.name.startswith('c10d::') or e.name.startswith('nccl'):
                o = ops.setdefault(e.name, [0.0, 0])
                o[0] += e.self_cpu_time_total
                o[1] += 1
        intervals.sort()
        busy, cur = 0.0, None
        for s, t in intervals:
            if cur is None or s > cur[1]:
                if cur:
                    busy += cur[1] - cur[0]
                cur = [s, t]
            else:
                cur[1] = max(cur[1], t)
        if cur:
            busy += cur[1] - cur[0]
        # GPU time of a wrapped model call = the kernel time that starts inside the call's own window. (Kineto's
        # device_time_total of a user annotation is not that: it counted more than all kernels together here.) The
        # GPU is not behind the host in this workload, so a call's forward kernels run while the call is open;
        # backward kernels run later, outside every wrapped call.
        launched.sort()
        starts = [x[0] for x in launched]
        prefix = [0.0]
        for _, d in launched:
            prefix.append(prefix[-1] + d)
        for label, s, t in spans:
            i, j = bisect.bisect_left(starts, s), bisect.bisect_left(starts, t)
            annotations[label][0] += prefix[j] - prefix[i]
        total_kernel = sum(v[0] for v in kernels.values())
        summary = {
            'span_s': span_s,
            'iterations': iterations,
            'gpu_busy_s': busy / 1e6,
            'gpu_busy_fraction': (busy / 1e6) / span_s if span_s else None,
            'kernel_time_s': total_kernel / 1e6,
            'kernels': [
                {
                    'name': n[:300],
                    'total_ms': round(v[0] / 1000, 3),
                    'calls': v[1],
                    'share_of_kernel_time': round(v[0] / total_kernel, 4) if total_kernel else None,
                }
                for n, v in sorted(kernels.items(), key=lambda kv: -kv[1][0])[:80]
            ],
            'annotations': {
                n: {'cuda_ms': round(v[0] / 1000, 2), 'calls': v[1], 'cpu_ms': round(v[2] / 1000, 2)}
                for n, v in sorted(annotations.items())
            },
            'cpu_ops_self_time': [
                {'name': n, 'self_cpu_ms': round(v[0] / 1000, 2), 'calls': v[1]}
                for n, v in sorted(ops.items(), key=lambda kv: -kv[1][0])[:40]
            ],
        }
        Path(f'{self.out}.torchprof.json').write_text(json.dumps(summary, indent=1) + '\n')
        self.prof.export_chrome_trace(f'{self.out}.trace.json')


class IterTimer:
    def __init__(self, warmup, window, repeats, profile=None, profile_iters=4, out=None):
        self.warmup, self.window, self.repeats, self.profile = warmup, window, repeats, profile
        self.marks = {warmup + k * window - 1: k for k in range(repeats + 1)}
        self.last = max(self.marks)
        if profile:
            self.marks = {warmup - 1: 0}
            self.last = warmup - 1 + profile_iters
        self.profile_iters = profile_iters
        self.it = -1
        self.edges = {}
        self.first_iter_s = None
        self.nvtx_open = False
        self.ends = []
        self.rng = []
        self.torchprof = TorchProfile(out) if profile == 'torch' else None
        self.profile_t0 = None

    def _open(self):
        torch.cuda.nvtx.range_push(f'opt_step {self.it + 1}')
        self.nvtx_open = True

    def __call__(self, opt, _args, _kwargs):
        self.it += 1
        self.ends.append(time.perf_counter())
        self.rng.append(rng_fingerprint())
        if self.nvtx_open:
            torch.cuda.nvtx.range_pop()
            self.nvtx_open = False
        if self.it == 0:
            torch.cuda.synchronize()
            self.first_iter_s = time.perf_counter() - T_START
        if self.profile:
            if self.it == self.warmup - 1:
                torch.cuda.synchronize()
                self.profile_t0 = time.perf_counter()
                self.edges[0] = (self.profile_t0, time.time(), compile_count())
                if self.profile == 'nsys':
                    torch.cuda.cudart().cudaProfilerStart()
                else:
                    self.torchprof.start()
            elif self.it == self.last:
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                self.edges[1] = (t1, time.time(), compile_count())
                if self.profile == 'nsys':
                    torch.cuda.cudart().cudaProfilerStop()
                else:
                    self.torchprof.stop(t1 - self.profile_t0, self.profile_iters)
                raise StopTiming()
            self._open()
            return
        k = self.marks.get(self.it)
        if k is not None:
            torch.cuda.synchronize()
            self.edges[k] = (time.perf_counter(), time.time(), compile_count())
            if self.it == self.last:
                raise StopTiming()
        self._open()

    def report(self):
        windows = []
        n = 1 if self.profile else self.repeats
        size = self.profile_iters if self.profile else self.window
        for k in range(n):
            if k not in self.edges or k + 1 not in self.edges:
                continue
            a, b = self.edges[k], self.edges[k + 1]
            windows.append({
                'k': k,
                'iterations': size,
                'seconds': b[0] - a[0],
                'wall_start': a[1],
                'wall_end': b[1],
                'compiles_in_window': b[2] - a[2],
            })
        return windows


def main():
    if '--' not in sys.argv:
        raise SystemExit('usage: timing.py [options] -- <sft_12hz.py arguments>')
    split = sys.argv.index('--')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--warmup', type=int, default=4)
    parser.add_argument('--window', type=int, default=12)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--seed', type=int, default=10)
    parser.add_argument('--entry', default='finetuning/sft_12hz.py')
    parser.add_argument('--profile', choices=('nsys', 'torch'))
    parser.add_argument('--profile-iters', type=int, default=4)
    args = parser.parse_args(sys.argv[1:split])
    train_argv = sys.argv[split + 1:]

    seed_everything(args.seed)
    instrument_dataloader(args.seed)
    timer = IterTimer(args.warmup, args.window, args.repeats, args.profile, args.profile_iters, args.out)
    handle = register_optimizer_step_post_hook(timer)

    tree = Path.cwd().resolve()
    entry = (tree / args.entry).resolve()
    for p in (str(entry.parent), str(tree)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    sys.argv = [str(entry), *train_argv]
    rank = int(os.environ.get('RANK', '0'))
    status, error = 'incomplete', None
    try:
        runpy.run_path(str(entry), run_name='__main__')
    except StopTiming:
        status = 'ok'
    except BaseException as exc:
        import traceback
        traceback.print_exc()
        status, error = 'error', f'{type(exc).__name__}: {exc}'
    finally:
        handle.remove()

    result = {
        'status': status,
        'error': error,
        'rank': rank,
        'world_size': int(os.environ.get('WORLD_SIZE', '1')),
        'warmup': args.warmup,
        'window': args.window,
        'repeats': args.repeats,
        'profile': args.profile,
        'iterations_seen': timer.it + 1,
        'startup_to_first_iteration_s': timer.first_iter_s,
        'peak_memory_allocated_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
        'peak_memory_reserved_bytes': torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0,
        'windows': timer.report() if status == 'ok' else [],
        'iteration_end_s': [round(t - T_START, 4) for t in timer.ends],
        'rng_fingerprints': timer.rng,
        'batch_digests': list(BATCH_DIGESTS),
        'train_argv': train_argv,
        'math_flags_at_end': {
            'matmul.allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn.allow_tf32': torch.backends.cudnn.allow_tf32,
        },
    }
    Path(f'{args.out}.r{rank}.json').write_text(json.dumps(result, indent=1) + '\n')
    sys.stdout.flush()
    sys.stderr.flush()
    kill_descendants()
    os._exit(0 if status == 'ok' else 1)


if __name__ == '__main__':
    main()
