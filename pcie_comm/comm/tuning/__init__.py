"""Unified 1D payload lower-envelope autotuning for PCIe IPC collectives."""

from .crossover import (
    MAX_BISECT_DEPTH,
    MAX_REFINEMENT_POINTS,
    align_down,
    align_up,
    generate_coarse_anchors,
    point_pareto_tactics,
    search_envelope,
)
from .envelope import (
    AlphaBetaSegment,
    CompiledEnvelope,
    EnvelopeChoice,
    EnvelopeInterval,
    Tactic,
    compile_envelope,
    pareto_prune,
)
from .profiler import (
    TUNE_RANK_ROUNDS,
    TUNE_REPEAT,
    TUNE_SURVIVORS,
    TUNE_TIER_KEEP,
    TUNE_WARMUP,
    CollectiveTuningAdapter,
    _round_order,
    profile_payload,
    reduce_timings,
    reduce_verdict,
    select_survivors,
)
from .state import ENVELOPE_CACHE_FORMAT_VERSION, EnvelopeTuningState

__all__ = [
    "AlphaBetaSegment",
    "CollectiveTuningAdapter",
    "CompiledEnvelope",
    "ENVELOPE_CACHE_FORMAT_VERSION",
    "EnvelopeChoice",
    "EnvelopeInterval",
    "EnvelopeTuningState",
    "MAX_BISECT_DEPTH",
    "MAX_REFINEMENT_POINTS",
    "TUNE_RANK_ROUNDS",
    "TUNE_REPEAT",
    "TUNE_SURVIVORS",
    "TUNE_TIER_KEEP",
    "TUNE_WARMUP",
    "Tactic",
    "_round_order",
    "align_down",
    "align_up",
    "compile_envelope",
    "generate_coarse_anchors",
    "pareto_prune",
    "point_pareto_tactics",
    "profile_payload",
    "reduce_timings",
    "reduce_verdict",
    "search_envelope",
    "select_survivors",
]
