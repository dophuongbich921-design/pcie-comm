"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Launch policy for the PCIe IPC all-gather.

The policy is deliberately a pure, conservative seed. Launch geometry contains
the actual CUDA grid size, not an upper bound that the launcher silently
reduces. Device-specific choices belong in the tuner.
"""

from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from typing import Optional

from .runtime.constants import AG_RS_MAX_BLOCKS, AG_RS_MAX_THREADS, CODEC_MAX_PIECES, PACK_BYTES

# Historical seed heuristics in per-rank input bytes. These are not universal
# measured crossovers; tune() compares every admitted variant on this device.
_SEED_FLAT_TO_RECURSIVE_BYTES = 256 * 1024
_SEED_COPY_ENGINE_BYTES = 512 * 1024


class PcieIpcAllGatherVariant(IntEnum):
    """All-gather kernel selected across the FFI boundary."""

    FLAT_PUSH = 0
    RECURSIVE_DOUBLING = 1
    COPY_ENGINE = 2
    # CE codecs (3–8) use blocks for piece count and threads for decode grid.
    LOSSLESS_RING = 3
    LOSSLESS_RECURSIVE_DOUBLING = 4
    LOSSLESS_RELAY_ONE = 5
    LOSSLESS_RELAY_TWO = 6
    LOSSLESS_ROTATING_RING = 7
    LOSSLESS_ROTATING_RING_3BIT = 8
    ISLAND_PUSH = 9
    LOSSLESS_PUSH = 10


_RELAY_VARIANTS = (
    PcieIpcAllGatherVariant.LOSSLESS_RELAY_ONE, PcieIpcAllGatherVariant.LOSSLESS_RELAY_TWO
)
_ISLAND_VARIANTS = (
    *_RELAY_VARIANTS,
    PcieIpcAllGatherVariant.LOSSLESS_ROTATING_RING,
    PcieIpcAllGatherVariant.LOSSLESS_ROTATING_RING_3BIT,
)
_CODEC_VARIANTS = (
    # TODO: Remove A2 v5/v6 from the tuning candidates. Neither relay was selected at any of the
    # 23 sizes in the L40S TP8 (4+4) benchmark (docs/benchmarks/tp8_tuned_vs_nccl.csv).
    *_ISLAND_VARIANTS,
    PcieIpcAllGatherVariant.LOSSLESS_RING,
    PcieIpcAllGatherVariant.LOSSLESS_RECURSIVE_DOUBLING,
)
_BF16_VARIANTS = (*_CODEC_VARIANTS, PcieIpcAllGatherVariant.LOSSLESS_PUSH)


@dataclass(frozen=True)
class PcieIpcAllGatherLaunchConfig:
    blocks: int
    threads: int
    variant: PcieIpcAllGatherVariant


def _threads_for(num_packs: int) -> int:
    if num_packs <= 1024:
        return 64
    if num_packs <= 4096:
        return 128
    if num_packs <= 16384:
        return 256
    return AG_RS_MAX_THREADS


def _is_launchable(
    world_size: int,
    config: PcieIpcAllGatherLaunchConfig,
    max_blocks: int,
    ordered_4plus4: bool = False,
) -> bool:
    if (
        type(config.blocks) is not int
        or type(config.threads) is not int
        or not isinstance(config.variant, PcieIpcAllGatherVariant)
    ):
        return False
    if config.variant in _ISLAND_VARIANTS and (world_size != 8 or not ordered_4plus4):
        return False
    if config.variant in _CODEC_VARIANTS:
        pieces = config.blocks
        return (
            0 < pieces <= CODEC_MAX_PIECES.get(world_size, 0)
            and pieces & (pieces - 1) == 0
            and 4 <= config.threads <= 2048
        )
    if not 0 < config.blocks <= max_blocks:
        return False
    if not 32 <= config.threads <= AG_RS_MAX_THREADS or config.threads % 32 != 0:
        return False
    if config.variant == PcieIpcAllGatherVariant.COPY_ENGINE:
        return world_size in (2, 4, 8) and config.blocks == 1 and config.threads == 32
    if config.variant == PcieIpcAllGatherVariant.FLAT_PUSH:
        return world_size in (4, 8)
    if config.variant == PcieIpcAllGatherVariant.ISLAND_PUSH:
        return world_size == 8 and ordered_4plus4
    if config.variant == PcieIpcAllGatherVariant.LOSSLESS_PUSH:
        return world_size == 4 or (world_size == 8 and ordered_4plus4)
    return config.variant == PcieIpcAllGatherVariant.RECURSIVE_DOUBLING


@lru_cache(maxsize=None)
def get_pcie_ipc_all_gather_launch_config(
    world_size: int,
    shard_numel: int,
    max_blocks: int = AG_RS_MAX_BLOCKS,
    element_size: int = 2,
    ordered_4plus4: bool = False,
) -> Optional[PcieIpcAllGatherLaunchConfig]:
    """Return a deterministic all-gather launch seed.

    Parameters
    ----------
    world_size : int
        Number of ranks in the collective: 2, 4, or 8.
    shard_numel : int
        Number of input elements on each rank. The input must occupy a
        positive, whole number of 16-byte packs.
    max_blocks : int, optional
        Workspace block capacity and launch-grid limit, from 1 to 64.
    element_size : int, optional
        Bytes per element: 2 for BF16/FP16 or 4 for FP32. Defaults to 2.
    ordered_4plus4 : bool, optional
        Whether topology discovery verified the supported TP8 placement with
        logical ranks 0-3 and 4-7 forming the two four-GPU islands. This favors
        the copy-engine variant; otherwise TP8 uses recursive doubling.

    Returns
    -------
    Optional[PcieIpcAllGatherLaunchConfig]
        Conservative launch configuration, or ``None`` for unsupported inputs.
        This is a seed policy, not a device-specific tuning result.
    """
    if world_size not in (2, 4, 8):
        return None
    if element_size not in (2, 4):
        return None
    payload_bytes = shard_numel * element_size
    if shard_numel <= 0 or payload_bytes % PACK_BYTES != 0:
        return None
    if max_blocks <= 0 or max_blocks > AG_RS_MAX_BLOCKS:
        return None

    if world_size == 8 and ordered_4plus4:
        if payload_bytes >= _SEED_COPY_ENGINE_BYTES:
            return PcieIpcAllGatherLaunchConfig(
                blocks=1,
                threads=32,
                variant=PcieIpcAllGatherVariant.COPY_ENGINE,
            )
        variant = PcieIpcAllGatherVariant.RECURSIVE_DOUBLING
    elif world_size == 4 and payload_bytes < _SEED_FLAT_TO_RECURSIVE_BYTES:
        variant = PcieIpcAllGatherVariant.FLAT_PUSH
    else:
        variant = PcieIpcAllGatherVariant.RECURSIVE_DOUBLING

    num_packs = payload_bytes // PACK_BYTES
    threads = _threads_for(num_packs)
    blocks = min(max_blocks, (num_packs + threads - 1) // threads)
    config = PcieIpcAllGatherLaunchConfig(blocks, threads, variant)
    return config if _is_launchable(world_size, config, max_blocks, ordered_4plus4) else None
