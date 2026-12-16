"""Standalone vLLM AllReduce adapter backed by :class:`PcieIpcAllReduceWorkspace`.

This module decouples two token limits that are frequently conflated when
integrating ``pcie-comm`` into vLLM serving engines:

1. **Workspace capacity (``max_tokens`` / preset tiers)**:
   Determines ``max_numel = workspace_max_tokens * hidden_dim`` for the IPC
   slab and which shapes are prepared ahead of time. Widening this above the
   CUDA Graph capture limit (for example to ``8196`` to match
   ``--max-num-batched-tokens 8196``) lets large prefill AllReduce calls hit
   ``pcie-comm`` (such as ``LOSSLESS_CODEC``) instead of falling back to
   PyNCCL.
2. **CUDA Graph / Eager boundary (``cudagraph_max_batch``)**:
   Passed to :meth:`PcieIpcAllReduceWorkspace.tune`. Batches up to this
   threshold (e.g. ``512``, matching ``max_cudagraph_capture_size``) are tuned
   and dispatched with CUDA Graph replay envelopes, whereas larger batches
   (prefill chunks) use Eager envelopes that account for host launch overhead.

Importing this module does not require ``vllm`` or CUDA GPUs.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Iterator, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from ..comm.pcie_ipc_ar import PcieIpcAllReduceWorkspace
from ..comm.runtime.constants import PACK_BYTES
from ..jit.env import get_autotune_dir
from ..version import __version__

logger = logging.getLogger(__name__)

SUPPORTED_WORLD_SIZES: Tuple[int, ...] = (2, 4, 8)
SUPPORTED_DTYPES: Tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16)

DEFAULT_CAPTURE_SIZES: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
DEFAULT_PRESET_TOKEN_TIERS: Tuple[int, ...] = (
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
)

ENV_MAX_TOKENS = "PCIE_COMM_VLLM_MAX_TOKENS"
ENV_MAX_TOKENS_COMPAT = "VLLM_PCIE_MAX_TOKENS"
ENV_CUDAGRAPH_MAX_BATCH = "PCIE_COMM_VLLM_CUDAGRAPH_MAX_BATCH"
ENV_CUDAGRAPH_MAX_BATCH_COMPAT = "VLLM_PCIE_CUDAGRAPH_MAX_BATCH"


def _resolve_device(device: Union[int, str, torch.device]) -> torch.device:
    if type(device) is int:
        return torch.device("cuda", device)
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _require_positive_int(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _require_nonneg_int(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _parse_env_int(names: Sequence[str], *, allow_zero: bool = True) -> Optional[int]:
    for name in names:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        text = raw.strip()
        try:
            parsed = int(text)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
        if parsed < 0 or (not allow_zero and parsed == 0):
            bound = "non-negative" if allow_zero else "positive"
            raise ValueError(f"{name} must be a {bound} integer, got {raw!r}")
        return parsed
    return None


def _parse_env_cudagraph_max_batch(
    names: Sequence[str],
) -> Optional[Union[int, Literal["auto"]]]:
    for name in names:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        text = raw.strip()
        if text.lower() == "auto":
            return "auto"
        try:
            parsed = int(text)
        except ValueError as exc:
            raise ValueError(
                f"{name} must be a non-negative integer or 'auto', got {raw!r}"
            ) from exc
        if parsed < 0:
            raise ValueError(f"{name} must be a non-negative integer or 'auto', got {raw!r}")
        return parsed
    return None


def resolve_workspace_batches(
    capture_sizes: Sequence[int],
    *,
    max_tokens: Optional[int] = None,
    preset_tiers: Sequence[int] = DEFAULT_PRESET_TOKEN_TIERS,
) -> Tuple[int, ...]:
    """Compute sorted prepared token counts from capture sizes, preset tiers, and max_tokens.

    When ``max_tokens`` is omitted, checks ``PCIE_COMM_VLLM_MAX_TOKENS`` (and
    legacy alias ``VLLM_PCIE_MAX_TOKENS``). When ``max_tokens > 0``, includes:

    - all validated ``capture_sizes``,
    - every preset tier ``t <= max_tokens`` from ``preset_tiers``, and
    - the exact value ``max_tokens`` itself (so non-power-of-two limits such as
      ``8196`` are never truncated down to ``8192``).
    """
    validated_capture = [
        _require_positive_int(size, "capture_sizes entry") for size in capture_sizes
    ]
    validated_tiers = [_require_positive_int(tier, "preset_tiers entry") for tier in preset_tiers]

    if max_tokens is None:
        resolved_max = _parse_env_int((ENV_MAX_TOKENS, ENV_MAX_TOKENS_COMPAT), allow_zero=True)
    else:
        resolved_max = _require_nonneg_int(max_tokens, "max_tokens")

    batches = set(validated_capture)
    if resolved_max is not None and resolved_max > 0:
        batches.add(resolved_max)
        batches.update(tier for tier in validated_tiers if tier <= resolved_max)

    if not batches:
        raise ValueError(
            "capture_sizes and max_tokens produced an empty batch schedule; "
            "provide at least one positive capture size or max_tokens"
        )
    return tuple(sorted(batches))


def resolve_cudagraph_max_batch(
    capture_sizes: Sequence[int],
    *,
    cudagraph_max_batch: Optional[Union[int, Literal["auto"]]] = None,
) -> Union[int, Literal["auto"]]:
    """Resolve the CUDA Graph / Eager boundary token threshold.

    Precedence:
    1. Explicit ``cudagraph_max_batch`` argument (non-negative ``int`` or ``"auto"``).
    2. ``PCIE_COMM_VLLM_CUDAGRAPH_MAX_BATCH`` (or ``VLLM_PCIE_CUDAGRAPH_MAX_BATCH``).
    3. ``max(capture_sizes)`` when ``capture_sizes`` is non-empty.
    4. ``"auto"`` (pcie-comm default: graph for batches <= 512 and payloads < 64 MiB).
    """
    validated_capture = [
        _require_positive_int(size, "capture_sizes entry") for size in capture_sizes
    ]

    if cudagraph_max_batch is not None:
        if isinstance(cudagraph_max_batch, str):
            if cudagraph_max_batch == "auto":
                return "auto"
            raise ValueError(
                f"cudagraph_max_batch must be a non-negative int or 'auto', "
                f"got {cudagraph_max_batch!r}"
            )
        return _require_nonneg_int(cudagraph_max_batch, "cudagraph_max_batch")

    env_val = _parse_env_cudagraph_max_batch(
        (ENV_CUDAGRAPH_MAX_BATCH, ENV_CUDAGRAPH_MAX_BATCH_COMPAT)
    )
    if env_val is not None:
        return env_val

    if validated_capture:
        return max(validated_capture)
    return "auto"


@dataclass(frozen=True)
class VllmPcieIpcConfig:
    """Resolved workspace and Graph/Eager split parameters for vLLM integration."""

    hidden_dim: int
    dtype: torch.dtype
    batches: Tuple[int, ...]
    workspace_max_tokens: int
    max_numel: int
    cudagraph_max_batch: Union[int, Literal["auto"]]
    tune_cache: Optional[str]


def build_vllm_config(
    *,
    hidden_dim: int,
    dtype: torch.dtype,
    capture_sizes: Sequence[int] = DEFAULT_CAPTURE_SIZES,
    max_tokens: Optional[int] = None,
    cudagraph_max_batch: Optional[Union[int, Literal["auto"]]] = None,
    preset_tiers: Sequence[int] = DEFAULT_PRESET_TOKEN_TIERS,
    tune_cache: Optional[Union[str, Path]] = None,
    world_size: Optional[int] = None,
) -> VllmPcieIpcConfig:
    """Resolve and validate all workspace sizing and Graph/Eager split settings."""
    hdim = _require_positive_int(hidden_dim, "hidden_dim")
    batches = resolve_workspace_batches(
        capture_sizes,
        max_tokens=max_tokens,
        preset_tiers=preset_tiers,
    )
    graph_limit = resolve_cudagraph_max_batch(
        capture_sizes,
        cudagraph_max_batch=cudagraph_max_batch,
    )
    workspace_max_tokens = batches[-1]
    max_numel = workspace_max_tokens * hdim

    resolved_cache: Optional[str]
    if tune_cache is not None:
        resolved_cache = str(tune_cache)
    elif world_size is not None:
        dtype_tag = str(dtype).replace("torch.", "")
        graph_tag = "auto" if graph_limit == "auto" else f"cg{graph_limit}"
        cache_dir = Path(get_autotune_dir()) / "vllm"
        resolved_cache = str(
            cache_dir
            / f"ar_tp{world_size}_{dtype_tag}_h{hdim}_tok{workspace_max_tokens}_{graph_tag}.json"
        )
    else:
        resolved_cache = None

    return VllmPcieIpcConfig(
        hidden_dim=hdim,
        dtype=dtype,
        batches=batches,
        workspace_max_tokens=workspace_max_tokens,
        max_numel=max_numel,
        cudagraph_max_batch=graph_limit,
        tune_cache=resolved_cache,
    )


class VllmPcieIpcAllReduce:
    """Drop-in PCIe IPC AllReduce communicator adapter for vLLM.

    Follows vLLM's custom AllReduce communicator conventions:
    - ``disabled`` flag when ``world_size`` or ``dtype`` is unsupported;
    - ``should_all_reduce(inp)`` fast eligibility check;
    - ``all_reduce(inp)`` returning the reduced tensor or ``None`` when the
      caller should fall back to default PyNCCL;
    - ``capture()`` context manager compatible with vLLM CUDA Graph capture;
    - zero host sync and zero logging overhead on the hot path.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: Union[int, str, torch.device],
        *,
        hidden_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        capture_sizes: Sequence[int] = DEFAULT_CAPTURE_SIZES,
        max_tokens: Optional[int] = None,
        cudagraph_max_batch: Optional[Union[int, Literal["auto"]]] = None,
        preset_tiers: Sequence[int] = DEFAULT_PRESET_TOKEN_TIERS,
        tune_cache: Optional[Union[str, Path]] = None,
        tune_group: Optional[ProcessGroup] = None,
        enable_codec: Optional[bool] = None,
        auto_tune: bool = True,
        workspace_cls=PcieIpcAllReduceWorkspace,
    ) -> None:
        self.group = group
        self.tune_group = tune_group
        self.device = _resolve_device(device)
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        self.disabled = False
        self.disabled_reason: Optional[str] = None
        self.workspace: Optional[PcieIpcAllReduceWorkspace] = None
        self.config: Optional[VllmPcieIpcConfig] = None
        self.hit_count = 0
        self.fallback_count = 0
        self._in_capture = False

        if self.world_size not in SUPPORTED_WORLD_SIZES:
            self.disabled = True
            self.disabled_reason = (
                f"world_size={self.world_size} not in supported {SUPPORTED_WORLD_SIZES}"
            )
            if self.rank == 0:
                logger.info("pcie-comm vLLM AllReduce disabled: %s", self.disabled_reason)
            return

        if dtype not in SUPPORTED_DTYPES:
            self.disabled = True
            self.disabled_reason = f"dtype={dtype} not in supported {SUPPORTED_DTYPES}"
            if self.rank == 0:
                logger.info("pcie-comm vLLM AllReduce disabled: %s", self.disabled_reason)
            return

        cfg = build_vllm_config(
            hidden_dim=hidden_dim,
            dtype=dtype,
            capture_sizes=capture_sizes,
            max_tokens=max_tokens,
            cudagraph_max_batch=cudagraph_max_batch,
            preset_tiers=preset_tiers,
            tune_cache=tune_cache,
            world_size=self.world_size,
        )
        self.config = cfg

        if cfg.tune_cache is not None:
            Path(cfg.tune_cache).parent.mkdir(parents=True, exist_ok=True)

        workspace = workspace_cls(
            group=group,
            max_numel=cfg.max_numel,
            dtype=cfg.dtype,
            tune_batches=cfg.batches,
            tune_cache=cfg.tune_cache,
            enable_codec=enable_codec,
        )
        self.workspace = workspace
        ws_device = getattr(workspace, "device", None)
        if ws_device is not None:
            self.device = torch.device(ws_device)

        try:
            if self.rank == 0:
                logger.info(
                    "pcie-comm vLLM AllReduce active: version=%s tp=%d dtype=%s hidden=%d "
                    "workspace_max_tokens=%d max_numel=%d cudagraph_max_batch=%s "
                    "prepared_batches=%s tune_cache=%s",
                    __version__,
                    self.world_size,
                    cfg.dtype,
                    cfg.hidden_dim,
                    cfg.workspace_max_tokens,
                    cfg.max_numel,
                    cfg.cudagraph_max_batch,
                    cfg.batches,
                    cfg.tune_cache,
                )

            if auto_tune:
                workspace.tune(
                    [cfg.hidden_dim],
                    dtype=cfg.dtype,
                    tune_group=tune_group,
                    cudagraph_max_batch=cfg.cudagraph_max_batch,
                )

            workspace.prepare([(batch, cfg.hidden_dim) for batch in cfg.batches], dtype=cfg.dtype)
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
        except Exception:
            self.close()
            raise

    def should_all_reduce(self, inp: torch.Tensor) -> bool:
        """Return True when ``inp`` fits the configured workspace and dtype."""
        if self.disabled or self.workspace is None or self.config is None:
            return False
        if inp.dtype != self.config.dtype:
            return False
        if inp.device != self.device:
            return False
        if inp.ndim == 0 or not inp.is_contiguous():
            return False
        numel = inp.numel()
        if numel == 0 or numel > self.config.max_numel:
            return False
        if (numel * inp.element_size()) % PACK_BYTES != 0:
            return False
        if inp.data_ptr() % PACK_BYTES != 0:
            return False
        if inp.ndim >= 2 and inp.shape[-1] != self.config.hidden_dim:
            return False
        return True

    def all_reduce(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Run PCIe IPC AllReduce, or return ``None`` if ``inp`` must fall back."""
        if not self.should_all_reduce(inp):
            self.fallback_count += 1
            return None
        assert self.workspace is not None
        self.hit_count += 1
        return self.workspace.all_reduce(inp, out=out)

    @contextmanager
    def capture(self) -> Iterator[None]:
        """Context manager matching vLLM's custom AllReduce capture protocol."""
        prev = self._in_capture
        self._in_capture = True
        try:
            yield
        finally:
            self._in_capture = prev

    def rebind_stream(self) -> None:
        if self.workspace is not None:
            self.workspace.rebind_stream()

    def close(self) -> None:
        if self.workspace is not None:
            self.workspace.destroy()
            self.workspace = None
        self.disabled = True

    destroy = close

    def __enter__(self) -> "VllmPcieIpcAllReduce":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
