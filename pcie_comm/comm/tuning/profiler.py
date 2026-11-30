"""Unified collective correctness verification, screening, and CUDA Graph timing."""

from __future__ import annotations

import math
import time
from typing import Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

import torch
import torch.distributed as dist

from .envelope import Tactic

TUNE_WARMUP = 10
TUNE_REPEAT = 50
TUNE_RANK_ROUNDS = 3
TUNE_SURVIVORS = 36
TUNE_TIER_KEEP = 4


class CollectiveTuningAdapter(Protocol):
    """Collective-specific hooks consumed by the unified 1D payload tuner."""

    @property
    def collective_name(self) -> str: ...

    @property
    def cache_stem(self) -> str: ...

    @property
    def group(self) -> Optional[dist.ProcessGroup]: ...

    @property
    def rank(self) -> int: ...

    @property
    def world_size(self) -> int: ...

    @property
    def device(self) -> torch.device: ...

    @property
    def default_dtype(self) -> torch.dtype: ...

    @property
    def max_numel(self) -> int: ...

    @property
    def base_divisor_bytes(self) -> int: ...

    def elem_size_for(self, dtype: torch.dtype) -> int: ...

    def max_divisor_bytes(self, dtype: torch.dtype) -> int: ...

    def workspace_signature(self, dtype: torch.dtype) -> Tuple: ...

    def workspace_cover_prefix(self) -> Tuple: ...

    def characteristic_bytes(self, inp: torch.Tensor) -> int: ...

    def shape_to_bytes(self, batch: int, hidden: int, dtype: torch.dtype) -> int: ...

    def divisor_bytes(self, tactic: Tactic, elem_size: int) -> int: ...

    def seed_tactic(self, payload_bytes: int, dtype: torch.dtype) -> Optional[Tactic]: ...

    def candidate_tactics(self, payload_bytes: int, dtype: torch.dtype) -> Tuple[Tactic, ...]: ...

    def is_launchable(self, tactic: Tactic, payload_bytes: int, dtype: torch.dtype) -> bool: ...

    def tactic_to_config(self, tactic: Tactic): ...

    def config_to_tactic(self, config) -> Tactic: ...

    def make_buffers(
        self, payload_bytes: int, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]: ...

    def check_correct(
        self,
        out: torch.Tensor,
        reference: torch.Tensor,
        absolute_sum: Optional[torch.Tensor],
    ) -> bool: ...

    def launch(self, inp: torch.Tensor, out: torch.Tensor, tactic: Tactic) -> None: ...

    def rebind_stream(self) -> None: ...

    def joint_check(self, local: dict, what: str) -> None: ...


def _dist_active(group) -> bool:
    if group is not None or dist.is_initialized():
        return True
    return getattr(dist.all_reduce, "__module__", "") != "torch.distributed.distributed_c10d"


def _group_device(group, default_device: torch.device) -> torch.device:
    if group is not None and dist.is_initialized():
        try:
            if dist.get_backend(group) == "gloo":
                return torch.device("cpu")
        except Exception:
            pass
    return default_device


def _barrier(group) -> None:
    if _dist_active(group):
        dist.barrier(group=group)


def _round_order(n: int, round_index: int) -> Iterable[int]:
    """Alternate forward/backward across rounds so no candidate stays behind a plane switch."""
    return reversed(range(n)) if round_index % 2 else range(n)


def reduce_verdict(wrong: torch.Tensor, group) -> torch.Tensor:
    """Group-wide logical OR over per-candidate failure flags."""
    if _dist_active(group):
        dist.all_reduce(wrong, op=dist.ReduceOp.MAX, group=group)
    return wrong


def reduce_timings(times: torch.Tensor, group) -> torch.Tensor:
    """Group-wide MAX so every rank sees the slowest rank's cost and identical ordering."""
    if _dist_active(group):
        dist.all_reduce(times, op=dist.ReduceOp.MAX, group=group)
    return times


def select_survivors(
    tactics: Sequence[Tactic],
    wrong: Sequence[int],
    scores_ns: Sequence[int],
    divisors: Mapping[Tactic, int],
    *,
    max_survivors: int = TUNE_SURVIVORS,
    per_tier_keep: int = TUNE_TIER_KEEP,
    extra_keep: Sequence[Tactic] = (),
) -> List[Tactic]:
    """Select a fixed-cardinality, group-identical survivor list stratified by divisor."""
    valid = [
        (scores_ns[i], tactics[i])
        for i in range(1, len(tactics))
        if not wrong[i]
    ]
    valid.sort(key=lambda item: (item[0], item[1]))
    valid_set = {t for _, t in valid}

    chosen: List[Tactic] = [tactics[0]]
    seen = {tactics[0]}

    for tactic in extra_keep:
        if tactic in valid_set and tactic not in seen:
            chosen.append(tactic)
            seen.add(tactic)

    tier_counts: Dict[int, int] = {}
    for _, tactic in valid:
        div = divisors[tactic]
        if tier_counts.get(div, 0) < per_tier_keep and tactic not in seen:
            chosen.append(tactic)
            seen.add(tactic)
            tier_counts[div] = tier_counts.get(div, 0) + 1

    limit = max_survivors + 1
    # CE and codec now share the SM alignment tier. Give each transport's
    # best eager result a graph timing before filling slots with grid variants.
    variants = {t[0] for t in chosen}
    for _, tactic in valid:
        if len(chosen) >= limit:
            break
        if tactic[0] not in variants:
            chosen.append(tactic)
            seen.add(tactic)
            variants.add(tactic[0])

    for _, tactic in valid:
        if len(chosen) >= limit:
            break
        if tactic not in seen:
            chosen.append(tactic)
            seen.add(tactic)

    return chosen


def _time_tactic_ns(
    adapter: CollectiveTuningAdapter,
    inp: torch.Tensor,
    out: torch.Tensor,
    tactic: Tactic,
    warmup: int,
    repeat: int,
    reduction_group,
    profile_stream: Optional[torch.cuda.Stream],
    use_cuda_graph: bool = True,
) -> int:
    if inp.device.type != "cuda":
        for _ in range(warmup):
            adapter.launch(inp, out, tactic)
        t0 = time.perf_counter_ns()
        for _ in range(repeat):
            adapter.launch(inp, out, tactic)
        local_ns = max(1, (time.perf_counter_ns() - t0) // repeat)
        buf = torch.tensor([local_ns], dtype=torch.int64)
        reduce_timings(buf, reduction_group)
        return int(buf.item())

    assert profile_stream is not None
    with torch.cuda.stream(profile_stream):
        for _ in range(warmup):
            adapter.launch(inp, out, tactic)
        profile_stream.synchronize()
        _barrier(adapter.group)

        if use_cuda_graph:
            graph_batch = math.gcd(repeat, min(repeat, 10))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=profile_stream):
                for _ in range(graph_batch):
                    adapter.launch(inp, out, tactic)
            graph.replay()
            profile_stream.synchronize()
            _barrier(adapter.group)

            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            start_evt.record(profile_stream)
            for _ in range(repeat // graph_batch):
                graph.replay()
            end_evt.record(profile_stream)
            end_evt.synchronize()
            local_ns = max(1, int(round(start_evt.elapsed_time(end_evt) * 1_000_000 / repeat)))
        else:
            # A CUDA collective barrier may enqueue work on the current stream.
            # Keep it outside the samples and match the eager benchmark's upper median.
            profile_stream.synchronize()
            samples_ns = []
            for _ in range(repeat):
                start_ns = time.perf_counter_ns()
                adapter.launch(inp, out, tactic)
                profile_stream.synchronize()
                samples_ns.append(time.perf_counter_ns() - start_ns)
            samples_ns.sort()
            local_ns = max(1, samples_ns[len(samples_ns) // 2])

    red_dev = _group_device(reduction_group, inp.device)
    buf = torch.tensor([local_ns], dtype=torch.int64, device=red_dev)
    reduce_timings(buf, reduction_group)
    return int(buf.item())


def profile_payload(
    adapter: CollectiveTuningAdapter,
    payload_bytes: int,
    dtype: torch.dtype,
    *,
    warmup: int = TUNE_WARMUP,
    repeat: int = TUNE_REPEAT,
    tune_group=None,
    use_cuda_graph: bool = True,
    contenders: Optional[Sequence[Tactic]] = None,
    extra_keep: Sequence[Tactic] = (),
) -> Dict[Tactic, int]:
    """Verify and profile candidates at one ``payload_bytes``, returning ``{tactic: ns}``."""
    # Same input -> reference check -> reject group-wide failures -> screen -> time finalists.
    # Compression depends on the data, so verification and timing share the input.
    # Rank candidates by the slowest rank's time so every rank selects the same protocol.
    seed = adapter.seed_tactic(payload_bytes, dtype)
    if seed is None:
        return {}

    elem_size = adapter.elem_size_for(dtype)
    if contenders is None:
        raw_cands = adapter.candidate_tactics(payload_bytes, dtype)
        tactics = [seed] + [t for t in raw_cands if t != seed]
        rounds = TUNE_RANK_ROUNDS
    else:
        valid_contenders = [
            t for t in contenders if adapter.is_launchable(t, payload_bytes, dtype)
        ]
        tactics = [seed] + [t for t in valid_contenders if t != seed]
        rounds = 1

    inp, out, ref, abs_sum = adapter.make_buffers(payload_bytes, dtype)
    reduction_group = tune_group if tune_group is not None else adapter.group
    is_cuda = inp.device.type == "cuda"
    profile_stream = torch.cuda.Stream(device=inp.device) if is_cuda else None

    wrong = torch.zeros(len(tactics), dtype=torch.int32, device=inp.device)
    starts = (
        [[torch.cuda.Event(enable_timing=True) for _ in tactics] for _ in range(rounds)]
        if is_cuda
        else None
    )
    ends = (
        [[torch.cuda.Event(enable_timing=True) for _ in tactics] for _ in range(rounds)]
        if is_cuda
        else None
    )
    cpu_times_ns = [[0] * len(tactics) for _ in range(rounds)]

    if profile_stream is not None:
        profile_stream.wait_stream(torch.cuda.current_stream(inp.device))
    _barrier(adapter.group)
    ctx = torch.cuda.stream(profile_stream) if profile_stream is not None else _null_ctx()
    with ctx:
        # One untimed launch per distinct variant loads its module before screening.
        seen_variants = set()
        for tactic in tactics:
            if tactic[0] not in seen_variants:
                seen_variants.add(tactic[0])
                try:
                    adapter.launch(inp, out, tactic)
                except Exception:
                    pass

        if is_cuda:
            profile_stream.synchronize()
        _barrier(adapter.group)

        for r in range(rounds):
            for i in _round_order(len(tactics), r):
                tactic = tactics[i]
                out.fill_(float("nan"))
                failed = 0
                try:
                    if is_cuda:
                        starts[r][i].record(profile_stream)
                        adapter.launch(inp, out, tactic)
                        ends[r][i].record(profile_stream)
                    else:
                        t0 = time.perf_counter_ns()
                        adapter.launch(inp, out, tactic)
                        cpu_times_ns[r][i] = max(1, time.perf_counter_ns() - t0)
                    if r == 0:
                        failed = int(not adapter.check_correct(out, ref, abs_sum))
                except Exception:
                    failed = 1
                if r == 0:
                    wrong[i] = failed

        if is_cuda:
            profile_stream.synchronize()

    reduce_verdict(wrong, adapter.group)
    verdict = wrong.tolist()
    if verdict[0]:
        raise RuntimeError(
            f"{adapter.collective_name} seed tactic {seed} failed correctness "
            f"at {payload_bytes} bytes ({dtype})"
        )

    divisors = {t: adapter.divisor_bytes(t, elem_size) for t in tactics}
    if contenders is None:
        if is_cuda:
            raw_screen = [
                max(
                    1,
                    int(
                        round(
                            min(starts[r][i].elapsed_time(ends[r][i]) for r in range(rounds))
                            * 1_000_000.0
                        )
                    ),
                )
                for i in range(len(tactics))
            ]
        else:
            raw_screen = [min(cpu_times_ns[r][i] for r in range(rounds)) for i in range(len(tactics))]
        red_dev = _group_device(reduction_group, inp.device)
        screen_tensor = torch.tensor(raw_screen, dtype=torch.int64, device=red_dev)
        reduce_timings(screen_tensor, reduction_group)
        survivors = select_survivors(
            tactics,
            verdict,
            screen_tensor.tolist(),
            divisors,
            extra_keep=extra_keep,
        )
    else:
        survivors = [t for t, bad in zip(tactics, verdict) if not bad]

    timings: Dict[Tactic, int] = {}
    for tactic in survivors:
        timings[tactic] = _time_tactic_ns(
            adapter,
            inp,
            out,
            tactic,
            warmup,
            repeat,
            reduction_group,
            profile_stream,
            use_cuda_graph,
        )
    return timings


class _null_ctx:
    def __enter__(self):
        return None

    def __exit__(self, *exc_info):
        return None
