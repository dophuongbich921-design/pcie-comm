"""Framework integrations for standalone pcie-comm workspaces."""

from .vllm import (
    DEFAULT_CAPTURE_SIZES,
    DEFAULT_PRESET_TOKEN_TIERS,
    VllmPcieIpcAllReduce,
    VllmPcieIpcConfig,
    build_vllm_config,
    resolve_cudagraph_max_batch,
    resolve_workspace_batches,
)

__all__ = [
    "DEFAULT_CAPTURE_SIZES",
    "DEFAULT_PRESET_TOKEN_TIERS",
    "VllmPcieIpcAllReduce",
    "VllmPcieIpcConfig",
    "build_vllm_config",
    "resolve_cudagraph_max_batch",
    "resolve_workspace_batches",
]
