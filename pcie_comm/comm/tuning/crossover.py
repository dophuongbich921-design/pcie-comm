"""Coarse anchor generation and adaptive secant/bisection crossover search."""

from __future__ import annotations

from collections import deque
import math
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .envelope import CompiledEnvelope, Tactic, compile_envelope

MAX_BISECT_DEPTH = 3
MAX_REFINEMENT_POINTS = 16


def align_down(value: int, divisor: int) -> int:
    return (value // divisor) * divisor


def align_up(value: int, divisor: int) -> int:
    return ((value + divisor - 1) // divisor) * divisor


def generate_coarse_anchors(
    min_bytes: int,
    max_bytes: int,
    base_divisor: int,
    *,
    max_divisor: int = 0,
    extra_bytes: Sequence[int] = (),
) -> Tuple[int, ...]:
    """Generate 4x-spaced aligned payload anchors across ``[min_bytes, max_bytes]``.

    Stepping powers of four from ``base_divisor`` produces power-of-two byte
    sizes, so every interior anchor ``>= max_divisor`` is automatically aligned
    to ``max_divisor`` (allowing high-piece codecs and multi-block CE rings to
    compete on the same anchor tensor). When ``max_bytes`` is not aligned to
    ``max_divisor``, the highest ``max_divisor``-aligned point below it is
    included alongside ``max_bytes``.
    """
    if base_divisor <= 0:
        raise ValueError(f"base_divisor must be positive, got {base_divisor}")
    lo = align_up(max(base_divisor, min_bytes), base_divisor)
    hi = align_down(max_bytes, base_divisor)
    if lo > hi:
        return ()

    anchors = {lo, hi}
    cur = base_divisor
    while cur < hi:
        if cur >= lo:
            anchors.add(cur)
        cur *= 4

    if max_divisor > base_divisor and hi >= max_divisor:
        top_aligned = align_down(hi, max_divisor)
        if lo <= top_aligned <= hi:
            anchors.add(top_aligned)

    for b in extra_bytes:
        aligned = align_down(int(b), base_divisor)
        if lo <= aligned <= hi:
            anchors.add(aligned)

    return tuple(sorted(anchors))


def point_pareto_tactics(
    latencies_ns: Mapping[Tactic, int],
    divisors: Mapping[Tactic, int],
) -> Tuple[Tactic, ...]:
    """Return Alignment-Pareto optimal tactics at one measured payload size."""
    ordered = sorted(latencies_ns.items(), key=lambda kv: (kv[1], divisors[kv[0]], kv[0]))
    kept: List[Tactic] = []
    for tactic, _ in ordered:
        div = divisors[tactic]
        if any(div % divisors[prev] == 0 for prev in kept):
            continue
        kept.append(tactic)
    return tuple(kept)


def _snap_interior(target: int, s_left: int, s_right: int, step: int) -> Optional[int]:
    """Snap ``target`` to the closest multiple of ``step`` strictly inside ``(s_left, s_right)``."""
    first = (s_left // step + 1) * step
    last = ((s_right - 1) // step) * step
    if first > last:
        return None
    clamped = min(max(target, first), last)
    down = align_down(clamped, step)
    up = align_up(clamped, step)
    candidates = [c for c in (down, up) if first <= c <= last]
    if not candidates:
        return first
    return min(candidates, key=lambda c: (abs(c - target), c))


def _predict_probe(
    c_left: Tactic,
    c_right: Tactic,
    s_left: int,
    s_right: int,
    step: int,
    measurements: Mapping[int, Mapping[Tactic, int]],
) -> Optional[int]:
    """Predict the crossover byte size via secant root, falling back to geometric mean."""
    left_map = measurements[s_left]
    right_map = measurements[s_right]
    if c_left in left_map and c_right in left_map and c_left in right_map and c_right in right_map:
        d_left = left_map[c_left] - left_map[c_right]
        d_right = right_map[c_left] - right_map[c_right]
        if d_left < 0 < d_right:
            span = s_right - s_left
            secant = s_left + (-d_left * span) // (d_right - d_left)
            margin = span // 6
            raw = min(max(secant, s_left + margin), s_right - margin)
            return _snap_interior(raw, s_left, s_right, step)
    geo = math.isqrt(s_left * s_right)
    return _snap_interior(geo, s_left, s_right, step)


def search_envelope(
    *,
    min_bytes: int,
    max_bytes: int,
    base_divisor: int,
    max_divisor: int,
    divisor_fn: Callable[[Tactic], int],
    measure_fn: Callable[[int, Optional[Sequence[Tactic]], Sequence[Tactic]], Dict[Tactic, int]],
    extra_bytes: Sequence[int] = (),
    max_bisect_depth: int = MAX_BISECT_DEPTH,
    max_refinements: int = MAX_REFINEMENT_POINTS,
) -> CompiledEnvelope:
    """Run coarse anchor sweep, adaptive crossover bisection, and envelope compilation."""
    # Small payload: A wins ---- crossover probe ---- large payload: B wins
    # Compare the alignment-qualified candidates at both ends. Measure the probe at
    # a size divisible by both contenders' divisors. A plain midpoint can exclude
    # one contender and give a misleading crossover.
    anchors = generate_coarse_anchors(
        min_bytes,
        max_bytes,
        base_divisor,
        max_divisor=max_divisor,
        extra_bytes=extra_bytes,
    )
    if not anchors:
        raise ValueError("no admissible payload size fits the requested byte range")

    measurements: Dict[int, Dict[Tactic, int]] = {}
    divisors: Dict[Tactic, int] = {}
    prev_pareto: Tuple[Tactic, ...] = ()

    for anchor in anchors:
        res = measure_fn(anchor, None, prev_pareto)
        if not res:
            continue
        measurements[anchor] = dict(res)
        for tactic in res:
            divisors[tactic] = divisor_fn(tactic)
        prev_pareto = point_pareto_tactics(res, divisors)

    measured_anchors = sorted(measurements)
    if not measured_anchors:
        raise ValueError("no requested tuning payload is supported by this workspace")

    queue = deque((a, b, 0) for a, b in zip(measured_anchors, measured_anchors[1:]))
    refinements = 0

    while queue and refinements < max_refinements:
        s_left, s_right, depth = queue.popleft()
        if depth >= max_bisect_depth or s_right * 4 <= s_left * 5:
            continue

        p_left = point_pareto_tactics(measurements[s_left], divisors)
        p_right = point_pareto_tactics(measurements[s_right], divisors)
        if not p_left or not p_right or p_left == p_right:
            continue

        # Prefer refining the fastest-tier crossover; fall back to the universal
        # base_divisor tier if high-alignment candidates have no interior multiple.
        probe: Optional[int] = None
        c_left, c_right = p_left[0], p_right[0]
        if c_left != c_right:
            step = math.lcm(divisors[c_left], divisors[c_right])
            probe = _predict_probe(c_left, c_right, s_left, s_right, step, measurements)

        if (probe is None or probe in measurements) and p_left[-1] != p_right[-1]:
            c_left, c_right = p_left[-1], p_right[-1]
            step = math.lcm(divisors[c_left], divisors[c_right])
            probe = _predict_probe(c_left, c_right, s_left, s_right, step, measurements)

        if probe is None or probe in measurements:
            continue

        contenders = sorted(
            t for t in (set(p_left) | set(p_right)) if probe % divisors[t] == 0
        )
        if len(contenders) < 2:
            continue

        mid_res = measure_fn(probe, contenders, ())
        refinements += 1
        if not mid_res:
            continue
        measurements[probe] = dict(mid_res)
        for tactic in mid_res:
            divisors[tactic] = divisor_fn(tactic)

        if c_left in mid_res and c_right in mid_res:
            t_l, t_r = mid_res[c_left], mid_res[c_right]
            best = min(t_l, t_r)
            if abs(t_l - t_r) <= max(300, best * 15 // 1000):
                continue

        queue.append((s_left, probe, depth + 1))
        queue.append((probe, s_right, depth + 1))

    return compile_envelope(
        measurements,
        divisors,
        min_bytes=measured_anchors[0],
        max_bytes=max(max_bytes, measured_anchors[-1]),
        base_divisor=base_divisor,
        anchor_count=len(measured_anchors),
        refinement_count=refinements,
    )
