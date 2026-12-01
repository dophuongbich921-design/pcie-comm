"""Process-shared resources for single-node CUDA IPC and copy engines.

Construction and destruction are collective. No metadata collectives, host
callbacks or per-call CPU request construction occur in the captured graph.
"""

import functools
import os
from pathlib import Path
import shutil
import tempfile

import torch
import torch.distributed as dist

from ..jit.comm import gen_pcie_ipc_pipeline_module
from .runtime.ipc import create_shared_buffer, free_shared_buffer
from .runtime.lifecycle import joint_check


@functools.cache
def get_pipeline_module():
    return gen_pcie_ipc_pipeline_module().build_and_load()


class PipelineWorkspace:
    _supported_world_sizes = (4,)
    _init_name = "pipeline_init"
    _launch_name = "pipeline_all_reduce"

    def _load_module(self):
        return get_pipeline_module()

    def _workspace_nbytes(self, max_numel):
        return self.module.pipeline_workspace_size(max_numel)

    def __init__(self, group, max_numel):
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self._ipc_ptrs = None
        self._handle = None
        self.module = None
        self._flag_path = None
        self._flag_dir = None
        self.signature = ()
        check = self._check
        try:
            error = None
            try:
                if self.world_size not in self._supported_world_sizes:
                    raise ValueError(f"unsupported PCIe workspace size {self.world_size}")
                self.module = self._load_module()
                nbytes = self._workspace_nbytes(max_numel)
                device_uuid = str(torch.cuda.get_device_properties(self.device).uuid)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                nbytes = 0
                device_uuid = ""
            entries = check(
                dict(
                    error=error,
                    device_uuid=device_uuid,
                ),
                "preparing pipeline",
                False,
            )
            self.signature = ("ce-ipc-v2", tuple(entry["device_uuid"] for entry in entries))
            error = None
            if self.rank == 0:
                try:
                    self._flag_dir = tempfile.mkdtemp(prefix="pcie-comm-flags-")
                    self._flag_path = str(Path(self._flag_dir) / "flags")
                    fd = os.open(self._flag_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                    try:
                        os.ftruncate(fd, self.module.pipeline_flag_bytes(self.world_size))
                    finally:
                        os.close(fd)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            entries = check(dict(error=error, path=self._flag_path), "creating shared flags", False)
            self._flag_path = entries[0]["path"]
            self.staging_bytes = nbytes
            self._ipc_ptrs = create_shared_buffer(nbytes, group=group)
            error = None
            try:
                init = getattr(self.module, self._init_name)
                self._handle = init(
                    self._ipc_ptrs,
                    self.rank,
                    max_numel,
                    self._flag_path,
                )
                torch.cuda.synchronize(self.device)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            check(dict(error=error), "binding pipeline")
        except Exception:
            self.destroy()
            raise

    def _check(self, local, what, identical=True):
        return joint_check(
            self.group,
            self.world_size,
            local,
            what,
            collective_name="PCIe pipeline",
            require_identical=identical,
        )

    def launch(self, inp, out, pieces):
        self._launch_named(self._launch_name, inp, out, pieces)

    def _launch_named(self, name, inp, out, pieces):
        if self._handle is None:
            raise RuntimeError("pipeline workspace has been destroyed")
        launch = getattr(self.module, name)
        launch(self._handle, inp, out, pieces)

    def stats(self):
        return tuple(self.module.pipeline_stats(self._handle))

    def destroy(self):
        # All members enter even after collective init failure. A handle never
        # outlives its imported GPU storage or registered host flag mapping.
        if self._handle is not None:
            torch.cuda.synchronize(self.device)
        # Peers must finish using imported storage before any rank frees it.
        dist.barrier(group=self.group)
        if self._handle is not None:
            self.module.pipeline_dispose(self._handle)
            self._handle = None
        if self._ipc_ptrs is not None:
            free_shared_buffer(self._ipc_ptrs, group=self.group)
            self._ipc_ptrs = None
        dist.barrier(group=self.group)
        if self.rank == 0 and self._flag_dir:
            shutil.rmtree(self._flag_dir)
            self._flag_dir = None

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.destroy()
