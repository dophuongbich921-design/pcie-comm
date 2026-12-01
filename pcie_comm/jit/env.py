import os
from pathlib import Path


def get_cache_dir() -> Path:
    return Path(
        os.environ.get("PCIE_COMM_CACHE_DIR", Path.home() / ".cache" / "pcie_comm")
    ).expanduser()


def get_autotune_dir() -> Path:
    override = os.environ.get("PCIE_COMM_AUTOTUNE_DIR")
    if override:
        return Path(override).expanduser()
    return get_cache_dir() / "autotune"


PCIE_COMM_CACHE_DIR = get_cache_dir()
PCIE_COMM_WORKSPACE_DIR = PCIE_COMM_CACHE_DIR
