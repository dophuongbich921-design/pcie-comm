"""Validate public lossless AllReduce with changing inputs inside CUDA Graph.

Run with torchrun --standalone --nproc-per-node=2/4/8. TP8 also requires
--rdma-devices NIC0 NIC1; --proxy-cpus CPU0 CPU1 is optional. This performs
correctness and lifecycle checks, not a performance benchmark."""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from pcie_comm import LosslessAllReduceWorkspace, RdmaRingConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", type=int, default=1000)
    ap.add_argument("--numel", type=int, default=1 << 19)
    ap.add_argument("--rdma-devices", nargs=2)
    ap.add_argument("--proxy-cpus", nargs=2, type=int, default=[-1, -1])
    ap.add_argument("--grid", type=int, default=None)
    a = ap.parse_args()
    if a.replays <= 0:
        ap.error("--replays must be positive")
    if a.numel <= 0 or a.numel % 16384:
        ap.error("--numel must be a positive multiple of 16384")
    assert os.getuid() != 0
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world in (2, 4, 8)
    if world == 8 and a.rdma_devices is None:
        ap.error("TP8 requires --rdma-devices NIC0 NIC1")
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))

    def gather(x):
        items = [None] * world
        dist.all_gather_object(items, x)
        return items

    def emit(**kw):
        if rank == 0:
            print(json.dumps(kw), flush=True)

    def check(got, expected, context):
        nan = torch.isnan(expected)
        assert torch.equal(torch.isnan(got), nan), ("nan mask", rank, context)
        assert torch.all(
            (got.view(torch.int16) == expected.view(torch.int16)) | nan
        ).item(), (
            "bits",
            rank,
            context,
        )

    emit(
        record="identity",
        module="public-lossless",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        replays=a.replays,
        numel=a.numel,
    )
    checks = 0
    observed = set()
    modes_seen = set()
    n = a.numel
    for cycle in range(2):
        config = (
            RdmaRingConfig(tuple(a.rdma_devices), proxy_cpus=tuple(a.proxy_cpus))
            if world == 8
            else None
        )
        ws = LosslessAllReduceWorkspace(dist.group.WORLD, n, rdma=config)
        rejected = 0
        probe = torch.empty(4096, device="cuda", dtype=torch.bfloat16)
        for thunk in (
            lambda probe=probe: ws.all_reduce(probe, probe),
            lambda probe=probe: ws.all_reduce(probe[:2048], probe[256:2304], pieces=1),
            lambda probe=probe: ws.all_reduce(probe, pieces=3),
            lambda probe=probe: ws.all_reduce(probe, grid=0),
            lambda probe=probe: ws.all_reduce(probe.float()),
            lambda probe=probe: ws.all_reduce(probe.cpu()),
        ):
            try:
                thunk()
            except ValueError:
                rejected += 1
            else:
                raise AssertionError("invalid public call accepted")
        assert rejected == 6
        del probe, thunk
        records = []
        for dtype in (torch.bfloat16, torch.float16):
            for size, pieces in (
                (n, 8 if world == 2 else 2),
                (n // 2, 16 if world == 2 else 4),
            ):
                x = torch.empty(size + 1, device="cuda", dtype=dtype)[1:].view(1, size)
                y = torch.empty(size + 3, device="cuda", dtype=dtype)[3:].view(1, size)
                source_a = torch.empty_like(x)
                source_b = torch.empty_like(x)
                data = []
                for kind in range(6):
                    tensor = torch.empty_like(x)
                    if kind == 0:
                        tensor.normal_()
                    elif kind == 1:
                        tensor.view(torch.int16).random_(-32768, 32768)
                    elif kind == 2:
                        bits = (
                            (
                                torch.arange(size, device="cuda", dtype=torch.int32)
                                * 17
                                + rank * 8191
                            )
                            & 65535
                        ).to(torch.int16)
                        tensor.copy_(bits.view(dtype).view_as(tensor))
                    elif kind == 3:
                        tensor.normal_()
                        tensor.view(-1, 256)[:, 1:] = 0
                    elif kind == 4:
                        tensor.fill_(1)
                        tensor.view(torch.int16).view(-1, 256)[:, 0] = 0x5F80
                    else:
                        tensor.fill_(1)
                        tensor.view(torch.int16).view(-1, 256)[::64, :] = 0x7F80
                    data.append(tensor)
                all_data = gather([t.cpu() for t in data])
                expected = {}
                for mode in range(6):
                    # Rotate six datasets to mix raw and encoded branches across ranks.
                    def tree(shift, all_data=all_data, mode=mode):
                        parts = [
                            all_data[peer][(mode + peer + shift) % 6]
                            for peer in range(world)
                        ]
                        if world == 2:
                            return (parts[0] + parts[1]).to("cuda")
                        if world == 4:
                            return ((parts[0] + parts[2]) + (parts[1] + parts[3])).to(
                                "cuda"
                            )
                        result = torch.empty_like(parts[0])
                        chunk = size // 8
                        for owner in range(8):
                            sl = slice(owner * chunk, (owner + 1) * chunk)
                            value = parts[owner].flatten()[sl].clone()
                            for hop in range(1, 8):
                                value = parts[(owner + hop) % 8].flatten()[sl] + value
                            result.flatten()[sl].copy_(value)
                        return result.to("cuda")

                    first = tree(0)
                    second = tree(2)
                    expected[mode] = (first, second)
                del all_data, tree

                def call(x=x, y=y, pieces=pieces):
                    ws.all_reduce(x, y, pieces=pieces, grid=a.grid)

                source_a.copy_(data[rank % 6])
                source_b.copy_(data[(rank + 2) % 6])
                x.copy_(source_a)
                call()
                torch.cuda.synchronize()
                check(y, expected[0][0], ("eager", cycle, str(dtype), size))
                checks += 1
                first = torch.empty_like(y)
                second = torch.empty_like(y)
                graph = torch.cuda.CUDAGraph()
                dist.barrier()
                with torch.cuda.graph(graph):
                    x.copy_(source_a)
                    call()
                    first.copy_(y)
                    x.copy_(source_b)
                    if rank == cycle:
                        torch.cuda._sleep(100_000)
                    call()
                    second.copy_(y)
                records.append(
                    (
                        source_a,
                        source_b,
                        data,
                        expected,
                        graph,
                        first,
                        second,
                        pieces,
                        x,
                        y,
                        call,
                    )
                )
        torch.cuda.synchronize()
        dist.barrier()
        count = a.replays if cycle == 0 else min(a.replays, 32)
        for iteration in range(count):
            (
                source_a,
                source_b,
                data,
                expected,
                graph,
                first,
                second,
                pieces,
                x,
                y,
                call,
            ) = records[iteration % len(records)]
            mode = (iteration // len(records)) % 6
            source_a.copy_(data[(mode + rank) % 6])
            source_b.copy_(data[(mode + rank + 2) % 6])
            first.fill_(float("nan"))
            second.fill_(float("nan"))
            if iteration % 37 == rank:
                torch.cuda._sleep(300_000)
            graph.replay()
            torch.cuda.synchronize()
            check(first, expected[mode][0], (cycle, iteration, "first"))
            check(second, expected[mode][1], (cycle, iteration, "second"))
            checks += 2
            observed.add(ws.compression_stats(pieces=pieces))
            counts = ws.module.pipeline_codec_modes(ws._handle, pieces)
            modes_seen.update(i for i, count in enumerate(counts) if count)
            if (iteration + 1) % 100 == 0:
                emit(record="stress", cycle=cycle, replays=iteration + 1, status="PASS")
        torch.cuda.synchronize()
        for record in records:
            record[4].reset()
        dist.barrier()
        records.clear()
        del source_a, source_b, data, expected, graph, first, second, x, y, call, record
        ws.destroy()
    seen = gather(sorted(modes_seen))
    if a.replays >= 24 and a.numel >= (1 << 19):
        assert all(item == [0, 1, 2] for item in seen), seen
    emit(
        record="finished",
        wire_modes_by_rank=seen,
        checks_per_rank=checks,
        branch_counts_by_rank=gather(sorted(observed)),
        status="PASS",
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
