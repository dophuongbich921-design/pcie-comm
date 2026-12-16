"""Qualify default TP8 AR/AG tuning against eager NCCL on ordered L40S PCIe islands.

First run with --tune and an unused cache path; repeat in a new process without
--tune. Each run fails if a CUDA graph is captured/replayed, the candidate
is not selected, output validation fails, or single-call latency exceeds NCCL.
"""

import argparse
import json
import os
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

try:
    from . import bench_collectives as bench
except ImportError:
    import bench_collectives as bench

from pcie_comm import PcieIpcAllGatherWorkspace, PcieIpcAllReduceWorkspace
from pcie_comm.comm import IpcVariant, PcieIpcAllGatherVariant
from pcie_comm.comm.tuning_data import reduction_matches


def launch_fields(config):
    codecs = (
        bench.AR_CODEC_VARIANTS
        if isinstance(config.variant, IpcVariant)
        else bench.AG_CODEC_VARIANTS
    )
    if config.variant in codecs:
        return {"pieces": config.blocks, "grid": config.threads}
    return {"blocks": config.blocks, "threads": config.threads}


def qualify(args, rank):
    ar = args.op == "ar"
    size = args.per_rank_mib << 20
    numel = size // 2
    cls = PcieIpcAllReduceWorkspace if ar else PcieIpcAllGatherWorkspace
    # Use the same constructor, normal tuning candidates and implicit dispatch as an application.
    ws = cls(dist.group.WORLD, numel, dtype=torch.bfloat16, tune_cache=str(args.cache))
    try:
        if args.tune:
            ws.tune(min_bytes=size, max_bytes=size)
        torch.manual_seed(1234 + rank)
        x = torch.randn((1, numel), device="cuda", dtype=torch.float32).bfloat16()
        y = x.new_empty((1 if ar else 8, numel))
        buf = torch.empty_like(y)
        cfg = ws.tuned_launch_config(x)
        envelope = (
            ws.tuning_envelope(batch=1, payload_bytes=size)
            if ar
            else ws.tuning_envelope(payload_bytes=size)
        )
        if cfg is None or envelope is None or not envelope.min_bytes <= size <= envelope.max_bytes:
            raise AssertionError(f"no measured envelope covering {size} bytes")
        if envelope.select(size) != (int(cfg.variant), cfg.blocks, cfg.threads):
            raise AssertionError("public dispatch does not match the measured envelope")
        if ar:
            pcie = partial(ws.all_reduce, x, out=y)
            nccl = partial(dist.all_reduce, buf)
            prepare = partial(buf.copy_, x)
            ref = x.float()
            abs_sum = ref.abs()
            dist.all_reduce(ref)
            dist.all_reduce(abs_sum)
            pcie()
            valid = reduction_matches(y, ref, abs_sum, 8).item()
            del ref, abs_sum
        else:
            pcie = partial(ws.all_gather, x, out=y)
            nccl = partial(dist.all_gather_into_tensor, buf, x)
            prepare = None
            pcie()
            nccl()
            valid = torch.equal(y.view(torch.int16), buf.view(torch.int16))

        failed = torch.tensor(int(not valid), device="cuda")
        dist.all_reduce(failed)
        if failed.item():
            raise AssertionError("collective output mismatch")
        cases = [("nccl", nccl), ("pcie", pcie)]
        if not args.tune:
            cases.reverse()
        timings = {
            name: bench.time_callable(
                fn,
                mode="eager",
                warmup=4,
                iters=15,
                graph_steps=1,
                prepare_eager=prepare,
            )
            for name, fn in cases
        }
        row = {
            "op": args.op,
            "mib": args.per_rank_mib,
            "mode": "eager",
            "public_tune_mode": "default",
            "tuned_this_run": args.tune,
            "order": list(timings),
            "expected_variant": args.expect_variant.name,
            "variant": cfg.variant.name,
            "id": int(cfg.variant),
            **launch_fields(cfg),
            "us": timings,
            "modes": bench.encoded_piece_counts(args.op, ws, cfg, x.device),
            "valid": True,
            "matches_envelope": True,
        }
        write_error = [None]
        if rank == 0:
            try:
                args.output.write_text(json.dumps(row, indent=2) + "\n")
                print(json.dumps(row), flush=True)
            except OSError as exc:
                write_error[0] = str(exc)
        dist.broadcast_object_list(write_error, src=0)
        if write_error[0] is not None:
            raise OSError(write_error[0])
        if cfg.variant != args.expect_variant or timings["pcie"] >= timings["nccl"]:
            raise AssertionError(f"eager winner qualification failed: {row}")
    finally:
        ws.destroy()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=("ar", "ag"), required=True)
    parser.add_argument("--per-rank-mib", type=int, default=64)
    parser.add_argument(
        "--expect-variant",
        metavar="NAME",
        help="require LOSSLESS_PUSH or the default 3-bit winner; never forces dispatch",
    )
    parser.add_argument(
        "--tune", action="store_true", help="profile the default workspace's candidates"
    )
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.per_rank_mib < 64:
        parser.error("default eager qualification starts at 64 MiB per rank")
    if not args.tune and not args.cache.is_file():
        parser.error("reload requires an existing cache")
    variants = (
        (IpcVariant.LOSSLESS_ISLAND_3BIT, IpcVariant.LOSSLESS_PUSH)
        if args.op == "ar"
        else (
            PcieIpcAllGatherVariant.LOSSLESS_ROTATING_RING_3BIT,
            PcieIpcAllGatherVariant.LOSSLESS_PUSH,
        )
    )
    names = {variant.name: variant for variant in variants}
    if args.expect_variant is not None and args.expect_variant not in names:
        parser.error(f"--expect-variant for {args.op} must be one of {', '.join(names)}")
    args.expect_variant = names[args.expect_variant] if args.expect_variant else variants[0]
    return args


def main():
    args = parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    error = AssertionError("CUDA graph operation during eager qualification")
    with (
        patch.object(torch.cuda.CUDAGraph, "capture_begin", side_effect=error),
        patch.object(torch.cuda.CUDAGraph, "replay", side_effect=error),
    ):
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
        try:
            if dist.get_world_size() != 8 or dist.get_rank() != rank:
                raise ValueError("expected eight local ranks")
            qualify(args, rank)
            dist.barrier(device_ids=[rank])
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
