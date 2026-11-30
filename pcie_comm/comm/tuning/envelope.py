"""Piecewise Hockney (alpha-beta) lower-envelope model for 1D payload tuning.

All latencies are integer nanoseconds (``int64``) and all slopes are integer
femtoseconds per byte (``1e-15 s/B``), so curve fitting, crossover splitting,
Alignment-Pareto pruning, and runtime lookup are 100% deterministic across
ranks with zero floating-point ambiguity.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

Tactic = Tuple[int, int, int]

_FS_PER_NS = 1_000_000


def _div_round(num: int, den: int) -> int:
    """Round ``num / den`` to nearest integer using pure integer arithmetic."""
    if num >= 0:
        return (num + den // 2) // den
    return -((-num + den // 2) // den)


@dataclass(frozen=True)
class AlphaBetaSegment:
    """Linear latency segment ``T(S) = alpha_ns + (beta_fs_per_byte * S) // 1e6``."""

    start_bytes: int
    end_bytes: int
    alpha_ns: int
    beta_fs_per_byte: int

    @classmethod
    def from_points(cls, s0: int, t0_ns: int, s1: int, t1_ns: int) -> AlphaBetaSegment:
        if s1 <= s0:
            return cls(s0, s0, int(t0_ns), 0)
        beta = _div_round((int(t1_ns) - int(t0_ns)) * _FS_PER_NS, s1 - s0)
        alpha = int(t0_ns) - (beta * s0) // _FS_PER_NS
        return cls(s0, s1, alpha, beta)

    def predict_ns(self, payload_bytes: int) -> int:
        return self.alpha_ns + (self.beta_fs_per_byte * payload_bytes) // _FS_PER_NS


@dataclass(frozen=True)
class EnvelopeChoice:
    """One Alignment-Pareto optimal configuration on a byte interval."""

    tactic: Tactic
    divisor_bytes: int
    alpha_ns: int
    beta_fs_per_byte: int

    def predict_ns(self, payload_bytes: int) -> int:
        return self.alpha_ns + (self.beta_fs_per_byte * payload_bytes) // _FS_PER_NS

    @property
    def effective_gbps(self) -> Optional[float]:
        if self.beta_fs_per_byte <= 0:
            return None
        return round(_FS_PER_NS / self.beta_fs_per_byte, 2)

    def to_dict(self) -> dict:
        payload = {
            "tactic": list(self.tactic),
            "divisor_bytes": self.divisor_bytes,
            "alpha_ns": self.alpha_ns,
            "beta_fs_per_byte": self.beta_fs_per_byte,
        }
        gbps = self.effective_gbps
        if gbps is not None:
            payload["effective_gbps"] = gbps
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping) -> EnvelopeChoice:
        tactic = tuple(int(v) for v in raw["tactic"])
        if len(tactic) != 3:
            raise ValueError(f"expected 3-int tactic, got {tactic!r}")
        return cls(
            tactic=tactic,
            divisor_bytes=int(raw["divisor_bytes"]),
            alpha_ns=int(raw["alpha_ns"]),
            beta_fs_per_byte=int(raw["beta_fs_per_byte"]),
        )


@dataclass(frozen=True)
class EnvelopeInterval:
    """Contiguous payload range ``[min_bytes, max_bytes]`` with invariant Pareto order."""

    min_bytes: int
    max_bytes: int
    pareto_tiers: Tuple[EnvelopeChoice, ...]

    def to_dict(self) -> dict:
        return {
            "min_bytes": self.min_bytes,
            "max_bytes": self.max_bytes,
            "pareto_tiers": [tier.to_dict() for tier in self.pareto_tiers],
        }

    @classmethod
    def from_dict(cls, raw: Mapping) -> EnvelopeInterval:
        tiers = tuple(EnvelopeChoice.from_dict(item) for item in raw["pareto_tiers"])
        if not tiers:
            raise ValueError("envelope interval must contain at least one choice")
        return cls(
            min_bytes=int(raw["min_bytes"]),
            max_bytes=int(raw["max_bytes"]),
            pareto_tiers=tiers,
        )


@dataclass(frozen=True)
class CompiledEnvelope:
    """Compiled piecewise lower envelope for O(log M) runtime tactic selection."""

    base_divisor_bytes: int
    min_bytes: int
    max_bytes: int
    intervals: Tuple[EnvelopeInterval, ...]
    anchor_count: int = 0
    refinement_count: int = 0

    @property
    def upper_bounds(self) -> Tuple[int, ...]:
        return tuple(iv.max_bytes for iv in self.intervals)

    def select(
        self,
        payload_bytes: int,
        is_launchable: Optional[Callable[[Tactic], bool]] = None,
    ) -> Optional[Tactic]:
        """Return the fastest launchable tactic for ``payload_bytes``."""
        # Payload bytes -> binary search for interval -> first aligned, launchable choice.
        # An interval can retain a slower candidate for sizes that miss the fastest
        # candidate's alignment requirement.
        if not self.intervals or payload_bytes <= 0:
            return None
        bounds = [iv.max_bytes for iv in self.intervals]
        idx = bisect.bisect_left(bounds, payload_bytes)
        if idx >= len(self.intervals):
            idx = len(self.intervals) - 1
        for choice in self.intervals[idx].pareto_tiers:
            if payload_bytes % choice.divisor_bytes != 0:
                continue
            if is_launchable is None or is_launchable(choice.tactic):
                return choice.tactic
        return None

    def to_dict(self) -> dict:
        return {
            "base_divisor_bytes": self.base_divisor_bytes,
            "min_bytes": self.min_bytes,
            "max_bytes": self.max_bytes,
            "anchor_count": self.anchor_count,
            "refinement_count": self.refinement_count,
            "intervals": [iv.to_dict() for iv in self.intervals],
        }

    @classmethod
    def from_dict(cls, raw: Mapping) -> CompiledEnvelope:
        intervals = tuple(EnvelopeInterval.from_dict(item) for item in raw["intervals"])
        if not intervals:
            raise ValueError("compiled envelope must contain at least one interval")
        return cls(
            base_divisor_bytes=int(raw["base_divisor_bytes"]),
            min_bytes=int(raw["min_bytes"]),
            max_bytes=int(raw["max_bytes"]),
            intervals=intervals,
            anchor_count=int(raw.get("anchor_count", 0)),
            refinement_count=int(raw.get("refinement_count", 0)),
        )


def pareto_prune(choices: Sequence[EnvelopeChoice], payload_bytes: int) -> Tuple[EnvelopeChoice, ...]:
    """Keep Alignment-Pareto optimal choices at ``payload_bytes``, fastest first.

    A choice ``B`` is pruned if an already-kept faster choice ``A`` has
    ``B.divisor_bytes % A.divisor_bytes == 0``, since every payload divisible
    by ``B`` is also divisible by ``A``.
    """
    ordered = sorted(
        choices,
        key=lambda c: (c.predict_ns(payload_bytes), c.divisor_bytes, c.tactic),
    )
    kept: List[EnvelopeChoice] = []
    for candidate in ordered:
        if any(candidate.divisor_bytes % prev.divisor_bytes == 0 for prev in kept):
            continue
        kept.append(candidate)
    return tuple(kept)


class _Trajectory:
    """Continuous piecewise-linear latency trajectory for one candidate tactic."""

    def __init__(self, tactic: Tactic, divisor_bytes: int, segments: Sequence[AlphaBetaSegment]):
        self.tactic = tactic
        self.divisor_bytes = divisor_bytes
        self.segments = tuple(segments)
        self.domain_min = self.segments[0].start_bytes
        self.domain_max = self.segments[-1].end_bytes
        self._ends = [seg.end_bytes for seg in self.segments]

    def segment_at(self, payload_bytes: int) -> Optional[AlphaBetaSegment]:
        if payload_bytes < self.domain_min or payload_bytes > self.domain_max:
            return None
        idx = bisect.bisect_left(self._ends, payload_bytes)
        if idx >= len(self.segments):
            idx = len(self.segments) - 1
        return self.segments[idx]

    def predict_ns(self, payload_bytes: int) -> int:
        seg = self.segment_at(payload_bytes)
        if seg is None:
            seg = self.segments[0] if payload_bytes < self.domain_min else self.segments[-1]
        return seg.predict_ns(payload_bytes)


def _build_trajectories(
    measurements: Mapping[int, Mapping[Tactic, int]],
    divisors: Mapping[Tactic, int],
    lo: int,
    hi: int,
) -> Dict[Tactic, _Trajectory]:
    sorted_points = sorted(s for s in measurements if s > 0)
    per_tactic: Dict[Tactic, List[Tuple[int, int]]] = {}
    for s in sorted_points:
        for tactic, latency_ns in measurements[s].items():
            div = divisors[tactic]
            if s >= div and s % div == 0:
                per_tactic.setdefault(tactic, []).append((s, int(latency_ns)))

    trajectories: Dict[Tactic, _Trajectory] = {}
    for tactic, pts in sorted(per_tactic.items()):
        div = divisors[tactic]
        aligned_all = [s for s in sorted_points if s >= div and s % div == 0]
        if not aligned_all:
            continue
        dom_lo = max(lo, div) if pts[0][0] == aligned_all[0] else pts[0][0]
        dom_hi = hi if pts[-1][0] == aligned_all[-1] else pts[-1][0]
        dom_lo = max(dom_lo, div)
        if dom_lo > dom_hi:
            continue

        segs: List[AlphaBetaSegment] = []
        if dom_lo < pts[0][0]:
            segs.append(AlphaBetaSegment(dom_lo, pts[0][0], pts[0][1], 0))
        for (s0, t0), (s1, t1) in zip(pts, pts[1:]):
            segs.append(AlphaBetaSegment.from_points(s0, t0, s1, t1))
        if pts[-1][0] < dom_hi:
            tail_beta = max(0, segs[-1].beta_fs_per_byte) if segs else 0
            tail_alpha = pts[-1][1] - (tail_beta * pts[-1][0]) // _FS_PER_NS
            segs.append(AlphaBetaSegment(pts[-1][0], dom_hi, tail_alpha, tail_beta))
        if not segs:
            segs.append(AlphaBetaSegment(dom_lo, dom_hi, pts[0][1], 0))
        trajectories[tactic] = _Trajectory(tactic, div, segs)
    return trajectories


def _first_flip_multiple(
    c1: EnvelopeChoice,
    c2: EnvelopeChoice,
    g0: int,
    g1: int,
    step: int,
) -> Optional[int]:
    """Smallest multiple ``s`` of ``step`` in ``(g0, g1]`` where ``c2`` beats ``c1``."""

    def key(choice: EnvelopeChoice, s: int) -> Tuple[int, int, Tactic]:
        return (choice.predict_ns(s), choice.divisor_bytes, choice.tactic)

    if not (key(c1, g0) < key(c2, g0) and key(c2, g1) < key(c1, g1)):
        return None
    low_k = g0 // step + 1
    high_k = g1 // step
    ans: Optional[int] = None
    while low_k <= high_k:
        mid_k = (low_k + high_k) // 2
        s = mid_k * step
        if key(c2, s) < key(c1, s):
            ans = s
            high_k = mid_k - 1
        else:
            low_k = mid_k + 1
    return ans


def compile_envelope(
    measurements: Mapping[int, Mapping[Tactic, int]],
    divisors: Mapping[Tactic, int],
    *,
    min_bytes: int,
    max_bytes: int,
    base_divisor: int,
    anchor_count: int = 0,
    refinement_count: int = 0,
) -> CompiledEnvelope:
    """Compile sparse/refined latency measurements into a minimal piecewise envelope."""
    if base_divisor <= 0:
        raise ValueError(f"base_divisor must be positive, got {base_divisor}")
    lo = ((max(base_divisor, min_bytes) + base_divisor - 1) // base_divisor) * base_divisor
    hi = (max_bytes // base_divisor) * base_divisor
    if lo > hi or not measurements:
        raise ValueError("measurements do not cover any admissible payload in [min_bytes, max_bytes]")

    trajectories = _build_trajectories(measurements, divisors, lo, hi)
    if not trajectories:
        raise ValueError("no aligned measurements available to compile an envelope")

    if lo == hi:
        choices = [
            EnvelopeChoice(
                tactic=t,
                divisor_bytes=tr.divisor_bytes,
                alpha_ns=tr.predict_ns(lo),
                beta_fs_per_byte=0,
            )
            for t, tr in trajectories.items()
            if tr.domain_min <= lo <= tr.domain_max
        ]
        pruned = pareto_prune(choices, lo)
        return CompiledEnvelope(
            base_divisor_bytes=base_divisor,
            min_bytes=lo,
            max_bytes=hi,
            intervals=(EnvelopeInterval(lo, hi, pruned),),
            anchor_count=anchor_count,
            refinement_count=refinement_count,
        )

    # Regime-start multiples of base_divisor induced by trajectory segment boundaries.
    boundaries = {lo, hi + base_divisor}
    for tr in trajectories.values():
        for seg in tr.segments:
            s_begin = max(lo, ((seg.start_bytes + base_divisor - 1) // base_divisor) * base_divisor)
            s_after = min(hi + base_divisor, (seg.end_bytes // base_divisor) * base_divisor + base_divisor)
            if lo <= s_begin <= hi:
                boundaries.add(s_begin)
            if lo < s_after <= hi + base_divisor:
                boundaries.add(s_after)

    coarse_starts = sorted(boundaries)
    fine_starts = set(coarse_starts)

    # Within each linear span [g0, g1], split at exact pairwise crossover multiples.
    for g0, g1_after in zip(coarse_starts, coarse_starts[1:]):
        g1 = g1_after - base_divisor
        if g0 >= g1:
            continue
        active: List[EnvelopeChoice] = []
        for tactic, tr in trajectories.items():
            seg = tr.segment_at(g0)
            if seg is not None and tr.domain_min <= g0 and g1 <= tr.domain_max:
                active.append(
                    EnvelopeChoice(tactic, tr.divisor_bytes, seg.alpha_ns, seg.beta_fs_per_byte)
                )
        # Keep only candidates that win within their divisor tier at g0, g1, or midpoint
        # or on the lower hull; pairwise flips among active candidates find every split.
        by_div: Dict[int, List[EnvelopeChoice]] = {}
        for c in active:
            by_div.setdefault(c.divisor_bytes, []).append(c)

        hull_candidates: List[EnvelopeChoice] = []
        for div_choices in by_div.values():
            # Lower envelope within a single divisor tier.
            tier_splits = {g0, g1 + base_divisor}
            for i, ca in enumerate(div_choices):
                for cb in div_choices[i + 1 :]:
                    flip = _first_flip_multiple(ca, cb, g0, g1, base_divisor) or _first_flip_multiple(
                        cb, ca, g0, g1, base_divisor
                    )
                    if flip is not None:
                        tier_splits.add(flip)
                        fine_starts.add(flip)
            pts = sorted(tier_splits)
            winners = set()
            for a, b_after in zip(pts, pts[1:]):
                best = min(div_choices, key=lambda c: (c.predict_ns(a), c.divisor_bytes, c.tactic))
                winners.add(best)
            hull_candidates.extend(sorted(winners, key=lambda c: c.tactic))

        # Cross-tier crossovers that can alter Alignment-Pareto pruning order.
        for i, ca in enumerate(hull_candidates):
            for cb in hull_candidates[i + 1 :]:
                flip = _first_flip_multiple(ca, cb, g0, g1, base_divisor) or _first_flip_multiple(
                    cb, ca, g0, g1, base_divisor
                )
                if flip is not None:
                    fine_starts.add(flip)

    all_starts = sorted(fine_starts)
    atomic: List[EnvelopeInterval] = []
    for a, b_after in zip(all_starts, all_starts[1:]):
        b = b_after - base_divisor
        if a > b:
            continue
        mid = ((a + b) // 2 // base_divisor) * base_divisor
        mid = min(max(mid, a), b)
        choices = []
        for tactic, tr in trajectories.items():
            seg = tr.segment_at(mid)
            if seg is not None and tr.domain_min <= a and b <= tr.domain_max:
                choices.append(
                    EnvelopeChoice(tactic, tr.divisor_bytes, seg.alpha_ns, seg.beta_fs_per_byte)
                )
        if not choices:
            continue
        pruned = pareto_prune(choices, mid)
        atomic.append(EnvelopeInterval(a, b, pruned))

    if not atomic:
        raise ValueError("failed to construct any non-empty envelope intervals")

    # Coalesce adjacent intervals with identical Pareto tactic ordering and
    # fit chord alpha-beta parameters across each merged regime.
    merged: List[EnvelopeInterval] = [atomic[0]]
    for cur in atomic[1:]:
        prev = merged[-1]
        prev_tactics = tuple(c.tactic for c in prev.pareto_tiers)
        cur_tactics = tuple(c.tactic for c in cur.pareto_tiers)
        if prev.max_bytes + base_divisor == cur.min_bytes and prev_tactics == cur_tactics:
            new_min, new_max = prev.min_bytes, cur.max_bytes
            refitted = []
            for c in prev.pareto_tiers:
                tr = trajectories[c.tactic]
                seg = AlphaBetaSegment.from_points(
                    new_min,
                    tr.predict_ns(new_min),
                    new_max,
                    tr.predict_ns(new_max),
                )
                refitted.append(
                    EnvelopeChoice(c.tactic, c.divisor_bytes, seg.alpha_ns, seg.beta_fs_per_byte)
                )
            merged[-1] = EnvelopeInterval(new_min, new_max, tuple(refitted))
        else:
            merged.append(cur)

    return CompiledEnvelope(
        base_divisor_bytes=base_divisor,
        min_bytes=lo,
        max_bytes=hi,
        intervals=tuple(merged),
        anchor_count=anchor_count,
        refinement_count=refinement_count,
    )
