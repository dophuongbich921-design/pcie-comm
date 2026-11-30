"""Shared persistent state and tuning lifecycle for AR, AG, and RS."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from .crossover import align_up, search_envelope
from .envelope import CompiledEnvelope, Tactic
from .profiler import (
    TUNE_REPEAT,
    TUNE_WARMUP,
    CollectiveTuningAdapter,
    _barrier,
    profile_payload,
)

LARGE_EAGER_BYTES = 64 << 20
_AUTO_CUDAGRAPH_MAX_BATCH = 512
ENVELOPE_CACHE_FORMAT_VERSION = 3
_BYTES_ONLY = object()


@dataclass(frozen=True)
class _BatchEnvelopes:
    cudagraph_max_batch: int
    graph: Optional[CompiledEnvelope]
    eager: Optional[CompiledEnvelope]
    eager_from_bytes: Optional[int] = None

    def for_batch(
        self, batch: Optional[int], payload_bytes: Optional[int]
    ) -> Optional[CompiledEnvelope]:
        if (
            self.eager_from_bytes is not None
            and payload_bytes is not None
            and payload_bytes >= self.eager_from_bytes
        ):
            return self.eager
        if batch is None:
            return self.graph or self.eager
        return self.graph if batch <= self.cudagraph_max_batch else self.eager

    def to_dict(self) -> dict:
        return {
            "cudagraph_max_batch": self.cudagraph_max_batch,
            "eager_from_bytes": self.eager_from_bytes,
            "graph": self.graph.to_dict() if self.graph else None,
            "eager": self.eager.to_dict() if self.eager else None,
        }

    @classmethod
    def from_dict(cls, raw: dict):
        limit = raw["cudagraph_max_batch"]
        if type(limit) is not int or limit < 0 or (raw["graph"] is None and raw["eager"] is None):
            raise ValueError("invalid batch timing policy in tuning cache")
        eager_from_bytes = raw.get("eager_from_bytes")
        if eager_from_bytes is not None and (
            type(eager_from_bytes) is not int or eager_from_bytes < 0
        ):
            raise ValueError("invalid eager byte boundary in tuning cache")
        # Earlier large-only auto fits stored zero after suppressing the graph
        # fit. Explicit eager-only entries have no byte boundary.
        if eager_from_bytes is not None and limit == 0:
            limit = _AUTO_CUDAGRAPH_MAX_BATCH
        return cls(
            limit,
            CompiledEnvelope.from_dict(raw["graph"]) if raw["graph"] is not None else None,
            CompiledEnvelope.from_dict(raw["eager"]) if raw["eager"] is not None else None,
            eager_from_bytes,
        )


def _environment_metadata() -> Dict[str, str]:
    from ...version import __version__ as pcie_comm_version

    gpu = "unknown"
    with suppress(Exception):
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(torch.cuda.current_device())
    return {
        "pcie_comm_version": pcie_comm_version,
        "cuda_version": getattr(torch.version, "cuda", None) or "unknown",
        "gpu": gpu,
    }


def _default_report_batches(hidden: int, max_numel: int) -> Tuple[int, ...]:
    top = max_numel // hidden
    if top < 1:
        return ()
    out = []
    b = 1
    while b < top:
        out.append(b)
        b *= 2 if b < 128 else 4
    out.append(top)
    return tuple(sorted(set(out)))


class EnvelopeTuningState:
    """Unified 1D payload lower-envelope tuning state and persistent cache."""

    def __init__(
        self,
        adapter: CollectiveTuningAdapter,
        *,
        cache_path: str,
        tune_batches: Optional[Sequence[int]] = None,
        warn_untuned: bool = False,
        eager_from_bytes: Optional[int] = None,
    ) -> None:
        self.adapter = adapter
        self._eager_from_bytes = eager_from_bytes
        self._envelopes: Dict[str, CompiledEnvelope | _BatchEnvelopes] = {}
        self._dirty_envelopes: Dict[str, dict] = {}
        self._resolved: Dict[Tuple[int, torch.dtype, Optional[int]], object] = {}
        self.cache_exists = False
        self._warn_untuned = warn_untuned
        self._warned_untuned = False

        error: Optional[str] = None
        batches: Optional[Tuple[int, ...]] = None
        resolved_path = ""
        try:
            if tune_batches is not None:
                batches = tuple(int(b) for b in tune_batches)
                if (
                    not batches
                    or any(b <= 0 for b in batches)
                    or tuple(sorted(set(batches))) != batches
                ):
                    raise ValueError("tune_batches must be unique, positive, and increasing")
            resolved_path = os.fspath(cache_path)
        except (TypeError, ValueError) as exc:
            error = str(exc)

        self.tune_batches = batches
        self.cache_path = resolved_path
        self.adapter.joint_check(
            {
                "error": error,
                "tune_batches": self.tune_batches,
                "tune_cache": self.cache_path,
                "eager_from_bytes": eager_from_bytes,
            },
            "validating tuning arguments",
        )
        self._load()

    def signature_key(self, dtype: Optional[torch.dtype] = None, *, eager: bool = False) -> str:
        target_dtype = dtype or self.adapter.default_dtype
        signature = self.adapter.workspace_signature(target_dtype)
        # The untagged signature is the historical cache of graph measurements.
        return json.dumps((*signature, "eager") if eager else signature, separators=(",", ":"))

    def covers_workspace(self) -> bool:
        """Whether any loaded envelope matches this workspace's hardware/capability prefix."""
        prefix = list(self.adapter.workspace_cover_prefix())
        for raw_key in self._envelopes:
            with suppress(Exception):
                parsed = json.loads(raw_key)
                if isinstance(parsed, list) and parsed[: len(prefix)] == prefix:
                    return True
        return False

    def tuning_envelope(
        self,
        dtype: Optional[torch.dtype] = None,
        *,
        batch: Optional[int] = None,
        payload_bytes: Optional[int] = None,
    ) -> Optional[CompiledEnvelope]:
        """Return the compiled lower envelope for ``dtype``, or ``None`` if untuned."""
        threshold = self._eager_from_bytes
        eager = threshold is not None and (payload_bytes or 0) >= threshold
        entry = self._envelopes.get(self.signature_key(dtype, eager=eager))
        if entry is None and payload_bytes is None and threshold is not None and threshold > 0:
            # A byte-free report on a large-only fit should show its eager envelope.
            entry = self._envelopes.get(self.signature_key(dtype, eager=True))
        return entry.for_batch(batch, payload_bytes) if isinstance(entry, _BatchEnvelopes) else entry

    def _load(self) -> None:
        error: Optional[str] = None
        digest = ""
        exists = os.path.isfile(self.cache_path)
        loaded: Dict[str, CompiledEnvelope | _BatchEnvelopes] = {}
        if exists:
            try:
                raw = Path(self.cache_path).read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    raise ValueError("tuning cache root must be a JSON object")
                if payload.get("format_version") in (2, ENVELOPE_CACHE_FORMAT_VERSION):
                    envelopes = payload.get("envelopes")
                    if not isinstance(envelopes, dict):
                        raise ValueError("tuning cache 'envelopes' must be an object")
                    for key, value in envelopes.items():
                        loaded[str(key)] = (
                            _BatchEnvelopes.from_dict(value)
                            if "cudagraph_max_batch" in value
                            else CompiledEnvelope.from_dict(value)
                        )
                # Older pre-envelope cache formats are ignored cleanly as a soft miss
                # and upgraded atomically on the next tune() run.
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

        self.cache_exists = exists
        self._envelopes = loaded
        self.adapter.joint_check(
            {
                "error": error,
                "cache_exists": exists,
                "cache_digest": digest,
                "covers": self.covers_workspace(),
            },
            "loading the tuning cache",
        )

    def _save(self, cache_path: str) -> None:
        error: Optional[str] = None
        if self.adapter.rank == 0:
            temporary = ""
            try:
                directory = os.path.dirname(cache_path) or "."
                os.makedirs(directory, exist_ok=True)
                envelopes: Dict[str, dict] = {}
                if os.path.isfile(cache_path):
                    with suppress(Exception):
                        existing = json.loads(Path(cache_path).read_bytes())
                        if (
                            isinstance(existing, dict)
                            and existing.get("format_version") in (2, ENVELOPE_CACHE_FORMAT_VERSION)
                            and isinstance(existing.get("envelopes"), dict)
                        ):
                            envelopes.update(existing["envelopes"])
                envelopes.update(self._dirty_envelopes)
                payload = {
                    "format_version": ENVELOPE_CACHE_FORMAT_VERSION,
                    "metadata": _environment_metadata(),
                    "envelopes": dict(sorted(envelopes.items())),
                }
                with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as handle:
                    temporary = handle.name
                    json.dump(payload, handle, indent=2, sort_keys=True)
                    handle.write("\n")
                os.replace(temporary, cache_path)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                if temporary:
                    with suppress(OSError):
                        os.unlink(temporary)

        self.adapter.joint_check({"error": error}, "saving the tuning cache")
        self._dirty_envelopes.clear()
        self.cache_exists = True

    def _maybe_warn_untuned(self) -> None:
        if not self._warn_untuned or self._warned_untuned or self.covers_workspace():
            return
        self._warned_untuned = True
        if self.cache_exists:
            warnings.warn(
                f"{self.adapter.collective_name} loaded {self.cache_path} but found no "
                f"envelope matching this workspace ({self.adapter.world_size} ranks, "
                f"max_numel={self.adapter.max_numel}); falling back to seed configurations. "
                "Call workspace.tune() to fit this workspace.",
                UserWarning,
                stacklevel=4,
            )
        else:
            warnings.warn(
                f"{self.adapter.collective_name} is running seed launch configurations "
                f"({self.cache_path} does not exist). Call workspace.tune() once per "
                "machine to fit crossover points and persist the optimal envelope.",
                UserWarning,
                stacklevel=4,
            )

    def resolve_bytes(self, payload_bytes: int, dtype: torch.dtype, seed_config, *, batch=None):
        cache_key = (payload_bytes, dtype, batch)
        cached = self._resolved.get(cache_key)
        if cached is not None:
            return cached

        envelope = self.tuning_envelope(dtype, batch=batch, payload_bytes=payload_bytes)
        if envelope is None:
            self._maybe_warn_untuned()
            self._resolved[cache_key] = seed_config
            return seed_config

        tactic = envelope.select(
            payload_bytes,
            is_launchable=lambda t: self.adapter.is_launchable(t, payload_bytes, dtype),
        )
        if tactic is None:
            self._resolved[cache_key] = seed_config
            return seed_config

        try:
            config = self.adapter.tactic_to_config(tactic)
        except (TypeError, ValueError):
            config = seed_config
        self._resolved[cache_key] = config
        return config

    def tuned_launch_config(self, inp: torch.Tensor, seed_config, *, batch=None):
        if seed_config is None:
            return None
        payload_bytes = self.adapter.characteristic_bytes(inp)
        return self.resolve_bytes(payload_bytes, inp.dtype, seed_config, batch=batch)

    def clear_runtime_cache(self) -> None:
        self._resolved.clear()

    def tune(
        self,
        hiddens: Optional[Sequence[int]] = None,
        *,
        min_bytes: Optional[int] = None,
        max_bytes: Optional[int] = None,
        dtype: Optional[torch.dtype] = None,
        cache: Optional[str] = None,
        tune_group=None,
        warmup: int = TUNE_WARMUP,
        repeat: int = TUNE_REPEAT,
        cudagraph_max_batch=_BYTES_ONLY,
    ):
        """Fit the 1D payload lower envelope via anchor sweep + crossover bisection.

        When ``hiddens`` is omitted, tunes across ``[min_bytes, max_bytes]``
        (defaulting to the full workspace capacity) and returns
        ``{payload_bytes: config}`` at every measured payload point.
        When ``hiddens`` is given, projects the measured envelopes onto shapes and returns
        ``{(batch, hidden): config}`` for backward compatibility.
        """
        error: Optional[str] = None
        batch_eager_from_bytes = None
        target_dtype = dtype or self.adapter.default_dtype
        hidden_values: Optional[Tuple[int, ...]] = None
        target_path = ""
        lo_req = 0
        hi_req = 0
        extra_points: List[int] = []
        report_pairs: List[Tuple[int, int]] = []

        try:
            elem_size = self.adapter.elem_size_for(target_dtype)
            capacity_bytes = self.adapter.max_numel * elem_size
            target_path = os.fspath(cache or self.cache_path)
            warmup = int(warmup)
            repeat = int(repeat)
            if warmup < 0 or repeat <= 0:
                raise ValueError("warmup must be nonnegative and repeat must be positive")
            if (
                tune_group is not None
                and dist.is_initialized()
                and dist.get_world_size(tune_group) != self.adapter.world_size
            ):
                raise ValueError(
                    f"tune_group spans {dist.get_world_size(tune_group)} ranks "
                    f"but workspace spans {self.adapter.world_size}"
                )

            if hiddens is not None:
                hidden_values = tuple(int(h) for h in hiddens)
                if not hidden_values or any(h <= 0 for h in hidden_values):
                    raise ValueError("hiddens must contain positive integers")
                for h in hidden_values:
                    batches = (
                        self.tune_batches
                        if self.tune_batches is not None
                        else _default_report_batches(h, self.adapter.max_numel)
                    )
                    h_pairs = []
                    for b in batches:
                        s = self.adapter.shape_to_bytes(b, h, target_dtype)
                        if s <= capacity_bytes and self.adapter.seed_tactic(s, target_dtype) is not None:
                            h_pairs.append((b, h))
                            extra_points.append(s)
                    report_pairs.extend(h_pairs)
                if not report_pairs:
                    raise ValueError(
                        f"no admissible shape fits workspace capacity for hiddens {hidden_values}"
                    )
                default_lo = min(extra_points)
                default_hi = max(extra_points) if self.tune_batches is not None else capacity_bytes
            else:
                if self.tune_batches is not None:
                    # Honour explicit constructor tune_batches if user called tune() directly
                    default_lo = self.adapter.base_divisor_bytes
                    default_hi = capacity_bytes
                else:
                    default_lo = self.adapter.base_divisor_bytes
                    default_hi = capacity_bytes

            lo_req = default_lo if min_bytes is None else int(min_bytes)
            hi_req = default_hi if max_bytes is None else int(max_bytes)
            if isinstance(cudagraph_max_batch, str) and cudagraph_max_batch == "auto":
                batch_eager_from_bytes = LARGE_EAGER_BYTES
                cudagraph_max_batch = _AUTO_CUDAGRAPH_MAX_BATCH
            if cudagraph_max_batch is not _BYTES_ONLY and (
                type(cudagraph_max_batch) is not int or cudagraph_max_batch < 0
            ):
                raise ValueError("cudagraph_max_batch must be a nonnegative integer")
            if lo_req <= 0 or hi_req <= 0 or lo_req > hi_req:
                raise ValueError(f"invalid tuning byte range [{lo_req}, {hi_req}]")
            if hi_req > capacity_bytes:
                raise ValueError(
                    f"max_bytes ({hi_req}) exceeds workspace capacity ({capacity_bytes})"
                )
        except (TypeError, ValueError) as exc:
            error = str(exc)

        self.adapter.joint_check(
            {
                "error": error,
                "hiddens": hidden_values,
                "batch_eager_from_bytes": batch_eager_from_bytes,
                "cudagraph_max_batch": None
                if cudagraph_max_batch is _BYTES_ONLY
                else cudagraph_max_batch,
                "dtype": str(target_dtype),
                "min_bytes": lo_req,
                "max_bytes": hi_req,
                "cache": target_path,
                "warmup": warmup,
                "repeat": repeat,
            },
            "starting tuning",
        )

        if self.adapter.device.type == "cuda":
            torch.cuda.synchronize(self.adapter.device)
        self.adapter.rebind_stream()

        elem_size = self.adapter.elem_size_for(target_dtype)
        sampled_winners: Dict[int, object] = {}

        def fit(lo, hi, use_cuda_graph, points):
            def measure(payload_bytes, contenders, extra_keep):
                timings = profile_payload(
                    self.adapter,
                    payload_bytes,
                    target_dtype,
                    warmup=warmup,
                    repeat=repeat,
                    tune_group=tune_group,
                    contenders=contenders,
                    extra_keep=extra_keep,
                    use_cuda_graph=use_cuda_graph,
                )
                if timings:
                    best = min(timings, key=lambda t: (timings[t], t))
                    # The byte-only report uses the graph winner where both modes were measured.
                    sampled_winners.setdefault(payload_bytes, self.adapter.tactic_to_config(best))
                return timings

            return search_envelope(
                min_bytes=lo,
                max_bytes=hi,
                base_divisor=self.adapter.base_divisor_bytes,
                max_divisor=self.adapter.max_divisor_bytes(target_dtype),
                divisor_fn=lambda t: self.adapter.divisor_bytes(t, elem_size),
                measure_fn=measure,
                extra_bytes=points,
            )

        fitted = {}
        try:
            if cudagraph_max_batch is _BYTES_ONLY:
                # Disjoint fits prevent interpolation or finalist pruning across timing modes.
                boundary = self._eager_from_bytes
                graph_hi = hi_req if boundary is None else min(hi_req, boundary - 1)
                align = self.adapter.base_divisor_bytes
                if align_up(lo_req, align) <= graph_hi:
                    fitted[self.signature_key(target_dtype)] = fit(
                        lo_req, graph_hi, True, extra_points
                    )
                if boundary is not None and align_up(max(lo_req, boundary), align) <= hi_req:
                    fitted[self.signature_key(target_dtype, eager=True)] = fit(
                        max(lo_req, boundary), hi_req, False, extra_points
                    )
                if not fitted:
                    raise ValueError("no aligned payload in the requested tuning range")
            else:
                # A payload can represent small or large batches at different hidden widths.
                # Fit overlapping byte ranges independently and keep the boundary out of the fit.
                align = self.adapter.base_divisor_bytes
                graph_hi = (
                    hi_req
                    if hidden_values is None
                    else min(hi_req, cudagraph_max_batch * max(hidden_values) * elem_size)
                )
                eager_lo = max(
                    lo_req, (cudagraph_max_batch + 1) * min(hidden_values or (1,)) * elem_size
                )
                if batch_eager_from_bytes is not None:
                    graph_hi = min(graph_hi, batch_eager_from_bytes - 1)
                    eager_lo = max(lo_req, min(eager_lo, batch_eager_from_bytes))
                graph = eager = None
                if cudagraph_max_batch > 0 and align_up(lo_req, align) <= graph_hi:
                    graph = fit(
                        lo_req,
                        graph_hi,
                        True,
                        [
                            self.adapter.shape_to_bytes(b, h, target_dtype)
                            for b, h in report_pairs
                            if b <= cudagraph_max_batch
                        ],
                    )
                if align_up(eager_lo, align) <= hi_req:
                    eager = fit(
                        eager_lo,
                        hi_req,
                        False,
                        [
                            self.adapter.shape_to_bytes(b, h, target_dtype)
                            for b, h in report_pairs
                            if b > cudagraph_max_batch or (
                                batch_eager_from_bytes is not None
                                and self.adapter.shape_to_bytes(b, h, target_dtype)
                                >= batch_eager_from_bytes
                            )
                        ],
                    )
                if graph is None and eager is None:
                    raise ValueError(
                        "no admissible payload size fits the requested batch and byte ranges"
                    )
                key = self.signature_key(target_dtype)
                if batch_eager_from_bytes is not None:
                    # Retuning only one timing domain must preserve the other
                    # domain's independently measured fit (or its seed fallback).
                    prior = self._envelopes.get(key)
                    if isinstance(prior, _BatchEnvelopes):
                        graph = graph or prior.graph
                        eager = eager or prior.eager
                    elif graph is None:
                        graph = prior  # pre-batch, graph-only cache entry
                fitted[key] = _BatchEnvelopes(
                    cudagraph_max_batch, graph, eager, batch_eager_from_bytes
                )
        finally:
            if self.adapter.device.type == "cuda":
                torch.cuda.synchronize(self.adapter.device)
            self.adapter.rebind_stream()

        self._envelopes.update(fitted)
        self.clear_runtime_cache()

        _barrier(self.adapter.group)
        if self.adapter.device.type == "cuda" and (warmup < TUNE_WARMUP or repeat < TUNE_REPEAT):
            if self.adapter.rank == 0:
                warnings.warn(
                    f"not persisting tuned envelope to {target_path}: measured with "
                    f"warmup={warmup} repeat={repeat}, below defaults ({TUNE_WARMUP}/{TUNE_REPEAT}). "
                    "The envelope remains active in this process.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            for key, envelope in fitted.items():
                self._dirty_envelopes[key] = {
                    "collective": self.adapter.collective_name,
                    "world_size": self.adapter.world_size,
                    "dtype": str(target_dtype),
                    "elem_size": elem_size,
                    **envelope.to_dict(),
                }
            self._save(target_path)
        _barrier(self.adapter.group)

        if hidden_values is not None:
            results = {}
            for b, h in report_pairs:
                s = self.adapter.shape_to_bytes(b, h, target_dtype)
                seed_t = self.adapter.seed_tactic(s, target_dtype)
                assert seed_t is not None
                seed_cfg = self.adapter.tactic_to_config(seed_t)
                results[(b, h)] = self.resolve_bytes(
                    s,
                    target_dtype,
                    seed_cfg,
                    batch=b if cudagraph_max_batch is not _BYTES_ONLY else None,
                )
            return results

        return dict(sorted(sampled_winners.items()))
