"""Process-shared resources for H20 TP4 CE butterfly / H19 TP8 CE+GDR ring.

Construction and destruction are collective. No metadata collectives, host
callbacks or per-call CPU request construction occur in the captured graph.
"""

from dataclasses import dataclass
import functools
import os
from pathlib import Path
import shutil
import tempfile
from typing import Optional, Tuple

import torch
import torch.distributed as dist

from ..jit.comm import gen_pcie_ipc_pipeline_module
from .runtime.ipc import create_shared_buffer, free_shared_buffer
from .runtime.lifecycle import joint_check


@dataclass(frozen=True)
class RdmaRingConfig:
    """Explicit TP8 InfiniBand setup, in logical island order (ranks 0-3/4-7).

    The transport keeps two resident CPU proxies, on ranks 3 and 7. It uses
    ordinary verbs on the CPU; no GPU doorbell mapping or system change is
    required. RoCE and multi-host groups are not implemented.
    """

    devices: Tuple[str, str]
    ports: Tuple[int, int] = (1, 1)
    proxy_cpus: Tuple[int, int] = (-1, -1)

    def validate(self):
        if len(self.devices) != 2 or not all(isinstance(n, str) and n for n in self.devices):
            raise ValueError("rdma.devices must name two InfiniBand devices")
        if len(self.ports) != 2 or any(not isinstance(p, int) or p < 1 for p in self.ports):
            raise ValueError("rdma.ports must contain two positive ports")
        if len(self.proxy_cpus) != 2 or any(
            not isinstance(p, int) or p < -1 for p in self.proxy_cpus
        ):
            raise ValueError("rdma.proxy_cpus must contain two CPU IDs, or -1 for unbound")


@functools.cache
def get_pipeline_module(rdma=False):
    return gen_pcie_ipc_pipeline_module(rdma).build_and_load()


def _rdma_identity(config):
    """Read-only hardware identity; do not reuse a cache for another NIC path."""
    out = []
    for name, port in zip(config.devices, config.ports):
        root = Path("/sys/class/infiniband") / name
        fields = [
            "device/vendor",
            "device/device",
            "device/numa_node",
            f"ports/{port}/rate",
            f"ports/{port}/link_layer",
            f"ports/{port}/state",
        ]
        out.append((name, port, tuple((root / f).read_text().strip() for f in fields)))
    return (tuple(out), tuple(config.proxy_cpus))


def _gpu_numa():
    # Match CUDA-visible UUID to NVML rather than treating a local ordinal as a
    # system GPU index (CUDA_VISIBLE_DEVICES may reorder or hide devices).
    import pynvml

    pynvml.nvmlInit()
    try:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        uuid = str(props.uuid)
        if not uuid.startswith("GPU-"):
            uuid = "GPU-" + uuid
        device = pynvml.nvmlDeviceGetHandleByUUID(uuid.encode())
        bus = pynvml.nvmlDeviceGetPciInfo(device).busId
        if isinstance(bus, bytes):
            bus = bus.decode()
        domain, busnum, function = bus.lower().split(":")
        bus = f"{int(domain,16):04x}:{busnum}:{function}"
        return (int((Path("/sys/bus/pci/devices") / bus / "numa_node").read_text()), bus, uuid)
    finally:
        pynvml.nvmlShutdown()


class PipelineWorkspace:
    _supported_world_sizes = (4, 8)

    def _load_module(self):
        return get_pipeline_module(self.rdma)

    def _workspace_nbytes(self, max_numel):
        return self.module.pipeline_workspace_size(max_numel)

    def __init__(self, group, max_numel, profile, rdma: Optional[RdmaRingConfig] = None):
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self._ipc_ptrs = None
        self._handle = None
        self.module = None
        self._flag_path = None
        self._flag_dir = None
        self.rdma = rdma is not None
        self.signature = ()
        check = self._check
        try:
            error = None
            try:
                if (
                    self.world_size not in self._supported_world_sizes
                    or (self.world_size == 8) != self.rdma
                ):
                    raise ValueError("pipeline needs TP4 CE or explicitly configured TP8 RDMA")
                if self.rdma:
                    rdma.validate()
                    identity = _rdma_identity(rdma)
                    placement = _gpu_numa()
                    numa = placement[0]
                else:
                    identity, numa, placement = (), -1, ()
                self.module = self._load_module()
                nbytes = self._workspace_nbytes(max_numel)
                device_uuid = str(torch.cuda.get_device_properties(self.device).uuid)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                identity, numa, placement, nbytes = (), -1, (), 0
                device_uuid = ""
            entries = check(
                dict(
                    error=error,
                    identity=identity,
                    numa=numa,
                    placement=placement,
                    device_uuid=device_uuid,
                ),
                "preparing pipeline",
                False,
            )
            placements = tuple(entry["placement"] for entry in entries)
            if not self.rdma:
                self.signature = ("ce-ipc-v1", tuple(entry["device_uuid"] for entry in entries))
            if self.rdma:
                identities = [entry["identity"] for entry in entries]
                numas = [entry["numa"] for entry in entries]
                # Verify actual ordered rank placement, not just the profile's
                # broad fabric label. All ranks evaluate the same evidence.
                if len(set(map(repr, identities))) != 1:
                    raise ValueError("ranks see different RDMA hardware")
                if (
                    numas[0] < 0
                    or len(set(numas[:4])) != 1
                    or len(set(numas[4:])) != 1
                    or numas[0] == numas[4]
                ):
                    raise ValueError(
                        "TP8 RDMA requires logical ranks 0-3 and 4-7 on distinct NUMA islands"
                    )
                nic_numas = [int(item[2][2]) for item in identity[0]]
                if nic_numas != [numas[0], numas[4]]:
                    raise ValueError("rdma.devices must follow the two logical GPU islands")
                self.signature = identity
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
                island = self.rank // 4
                name = rdma.devices[island] if self.rdma else ""
                port = rdma.ports[island] if self.rdma else 1
                cpu = rdma.proxy_cpus[island] if self.rdma else -1
                self._handle = self.module.pipeline_init(
                    self._ipc_ptrs,
                    self.rank,
                    max_numel,
                    self._flag_path,
                    self.rdma,
                    name,
                    port,
                    cpu,
                )
                torch.cuda.synchronize(self.device)
                metadata = list(self.module.pipeline_metadata(self._handle))
            except Exception as exc:
                error, metadata = f"{type(exc).__name__}: {exc}", []
            entries = check(dict(error=error, metadata=metadata), "binding pipeline", False)
            if self.rdma:
                self.signature = (
                    identity,
                    placements,
                    tuple(entry["metadata"][-1] for entry in entries),
                )
            error = None
            try:
                peer = (
                    {0: 7, 3: 4, 4: 3, 7: 0}.get(self.rank, self.rank) if self.rdma else self.rank
                )
                self.module.pipeline_connect(self._handle, entries[peer]["metadata"])
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            check(dict(error=error), "connecting pipeline")
            dist.barrier(group=group)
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
        if self._handle is None:
            raise RuntimeError("pipeline workspace has been destroyed")
        self.module.pipeline_all_reduce(self._handle, inp, out, pieces)

    def stats(self):
        return tuple(self.module.pipeline_stats(self._handle))

    def destroy(self):
        # All members enter even after collective init failure. A handle never
        # outlives its imported GPU storage or registered host flag mapping.
        if self._handle is not None:
            torch.cuda.synchronize(self.device)
        # A receiver must not retire its QP/MR while a sender is still draining
        # completions. Local stream completion alone is insufficient here.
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
