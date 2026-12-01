"""Compare compressed TP8 schedules on the same BF16 inputs and ordered 4+4 GPUs."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

try:
    from .bench_collectives import time_callable
except ImportError:
    from bench_collectives import time_callable
from pcie_comm import PcieIpcAllGatherWorkspace, PcieIpcAllReduceWorkspace
from pcie_comm.comm import (
    IpcLaunchConfig,
    IpcVariant,
    PcieIpcAllGatherLaunchConfig,
    PcieIpcAllGatherVariant,
)
from pcie_comm.comm.tuning_data import reduction_matches


def measure(op, args, rank, ctrl):
    ar = op == "ar"
    if ar:
        workspace, launch_config = PcieIpcAllReduceWorkspace, IpcLaunchConfig
        variants = [
            IpcVariant.LOSSLESS_CODEC,
            IpcVariant.LOSSLESS_ISLAND,
            IpcVariant.LOSSLESS_ISLAND_STAGGERED,
        ]
    else:
        workspace, launch_config = PcieIpcAllGatherWorkspace, PcieIpcAllGatherLaunchConfig
        variants = [
            PcieIpcAllGatherVariant.LOSSLESS_RING,
            PcieIpcAllGatherVariant.LOSSLESS_RECURSIVE_DOUBLING,
            PcieIpcAllGatherVariant.LOSSLESS_RELAY_ONE,
            PcieIpcAllGatherVariant.LOSSLESS_RELAY_TWO,
            PcieIpcAllGatherVariant.LOSSLESS_ROTATING_RING,
        ]
    rows = []
    with workspace(ctrl, max(args.mib) * (1 << 19), dtype=torch.bfloat16) as ws:
        if not ws.ordered_4plus4:
            raise ValueError("requires two verified four-GPU islands in logical rank order")
        invoke = ws.all_reduce if ar else ws.all_gather
        for mib in args.mib:
            torch.manual_seed(1234 + rank)
            x = torch.randn((1, mib << 19), device="cuda").bfloat16()
            y = x.new_empty((1 if ar else 8, x.numel()))
            if ar:
                ref = x.float()
                absolute_sum = ref.abs()
                dist.all_reduce(ref)
                dist.all_reduce(absolute_sum)
            else:
                ref = torch.empty_like(y)
                dist.all_gather_into_tensor(ref, x)
            for pieces in args.pieces:
                for grid in args.grids:
                    for variant in variants:
                        cfg = launch_config(pieces, grid, variant)

                        def call():
                            invoke(x, out=y, config=cfg)

                        us = time_callable(
                            call, mode="graph", warmup=3, iters=args.replays, graph_steps=4
                        )
                        valid = (
                            reduction_matches(y, ref, absolute_sum, 8).item()
                            if ar
                            else torch.equal(y.view(torch.int16), ref.view(torch.int16))
                        )
                        failures = torch.tensor(int(not valid))
                        dist.all_reduce(failures, group=ctrl)
                        if failures.item():
                            raise AssertionError((mib, cfg, failures.item()))
                        counts = torch.tensor(ws._codec.compression_mode_counts(pieces=pieces))
                        dist.all_reduce(counts, group=ctrl)
                        row = dict(
                            op=op,
                            mib=mib,
                            variant=variant.name,
                            pieces=pieces,
                            grid=grid,
                            us=round(us, 3),
                            encoded_raw_compact_pooled=counts.tolist(),
                        )
                        rows.append(row)
                        if rank == 0:
                            print(json.dumps(row), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mib", nargs="+", type=int, default=[1, 16, 64])
    parser.add_argument("--pieces", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--grids", nargs="+", type=int, default=[64])
    parser.add_argument("--ops", nargs="+", choices=["ar", "ag"], default=["ar", "ag"])
    parser.add_argument("--replays", type=int, default=11)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if min(args.mib) <= 0 or args.replays <= 0:
        parser.error("sizes and replay count must be positive")
    if any(p not in (1, 2, 4) for p in args.pieces) or not all(4 <= g <= 2048 for g in args.grids):
        parser.error("TP8 requires pieces in {1, 2, 4} and grids in [4, 2048]")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    if dist.get_world_size() != 8:
        raise ValueError("launch with torchrun --nproc-per-node=8")
    ctrl = dist.new_group(backend="gloo")
    rows = [row for op in args.ops for row in measure(op, args, rank, ctrl)]
    if rank == 0 and args.json:
        args.json.write_text(json.dumps(rows, indent=2) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
