"""Validate public lossless AllReduce or AllGather with changing inputs in eager or graph mode.

Run with torchrun --standalone --nproc-per-node=2/4/8."""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from pcie_comm import LosslessAllGatherWorkspace, LosslessAllReduceWorkspace
from pcie_comm.comm.pcie_ipc_lossless import _TunableLosslessAllGatherWorkspace


class _RingGather(_TunableLosslessAllGatherWorkspace):
    _launch_name = "pipeline_all_gather_ring"


_LARGE_EAGER_BYTES = 64 << 20
_REFERENCE_CHUNK = 1 << 18  # 512 KiB of BF16 per rank


def reference(parts, gathering, schedule):
    if gathering:
        return torch.cat(parts)
    if len(parts) == 2:
        return parts[0] + parts[1]
    if len(parts) == 4:
        return (parts[0] + parts[2]) + (parts[1] + parts[3])
    if schedule in ("island", "island_staggered", "island_3bit"):
        left = (parts[0] + parts[2]) + (parts[1] + parts[3])
        right = (parts[4] + parts[6]) + (parts[5] + parts[7])
        return left + right
    pairs = [parts[i] + parts[i ^ 4] for i in range(4)]
    return (pairs[0] + pairs[2]) + (pairs[1] + pairs[3])


def fill_large_input(x, rank, turn, narrow):
    pattern = turn % 4
    base = 1 + rank + turn // 4 % 8
    if pattern == 0:
        x.fill_(base)
        x[:, 1::2] = base * 2
        return "compact", 1
    if pattern == 1:
        x.fill_(base)
        if narrow:
            x[:, 1::2] = base * 512  # nine exponent steps, equal populations
        else:
            for offset in range(5):
                x[:, offset::256] = base * (2**40)
        return "pooled", 2
    if pattern == 2:
        generator = torch.Generator(device=x.device).manual_seed(1234 + 31 * turn + rank)
        x.normal_(generator=generator)
        return "normal", None
    # Vary exponent spread by rank to exercise unlike sender/receiver formats.
    x.fill_(base)
    x[:, 1::2] = base * (2 ** (1, 9, 24)[rank % 3])
    return "mixed", None


def validate_large_eager(a, rank, world, ws, gather, emit):
    """Keep one call's input/output on GPU. Compare every word in bounded CPU chunks."""
    n = a.numel
    ag = a.op != "ar"
    rows = world if ag else 1
    stages = 1 if ag or world == 2 else (4 if a.schedule else 3)
    narrow = a.schedule in ("island_3bit", "rotating_ring_3bit")
    x_storage = torch.empty(n + 8, device="cuda", dtype=torch.bfloat16)
    y_storage = torch.empty(rows * n + 16, device="cuda", dtype=torch.bfloat16)
    invoke = ws.all_gather if ag else ws.all_reduce
    modes_seen = set()
    checked_elements = 0
    for turn in range(a.replays):
        size = n - 8 if turn % 4 == 2 else n
        offset = (1, 0, 3, 1)[turn % 4]
        pieces = (2, 1, 4, 2)[turn % 4]
        x = x_storage[offset : offset + size].view(1, size)
        # Guard both boundaries, including when the output starts unaligned.
        start = (3, 8, 1, 3)[turn % 4]
        end = start + rows * size
        y = y_storage[start:end].view(rows, size)
        y_storage.view(torch.int16).fill_(0x5555)
        pattern, expected_mode = fill_large_input(x, rank, turn, narrow)
        before = hashlib.sha256()
        for chunk in x.flatten().split(_REFERENCE_CHUNK):
            before.update(chunk.view(torch.uint8).cpu().numpy())
        if rank == turn % world:
            torch.cuda._sleep(100_000)
        invoke(x, y, pieces=pieces, grid=a.grid)
        torch.cuda.synchronize()
        counts = ws.compression_mode_counts(pieces=pieces)
        modes_seen.update(i for i, count in enumerate(counts) if count)
        failure = None
        if sum(counts) != pieces * stages or (
            expected_mode is not None and counts[expected_mode] != sum(counts)
        ):
            failure = f"unexpected encode counts {counts} for {pattern}"
        if not (torch.all(y_storage[:start].view(torch.int16) == 0x5555).item()
                and torch.all(y_storage[end:].view(torch.int16) == 0x5555).item()):
            failure = "output guard overwritten"
        after = hashlib.sha256()
        for lo in range(0, size, _REFERENCE_CHUNK):
            hi = min(size, lo + _REFERENCE_CHUNK)
            source = x[0, lo:hi].view(torch.uint8).cpu()
            after.update(source.numpy())
            peer_bytes = [torch.empty_like(source) for _ in range(world)]
            dist.all_gather(peer_bytes, source)  # Gloo, actual input bytes, outside the CUDA path
            parts = [v.view(torch.bfloat16).view(1, -1) for v in peer_bytes]
            expected = reference(parts, ag, a.schedule)
            # All large-path cases are finite; exact BF16 words are required for AR too.
            if not torch.equal(y[:, lo:hi].cpu().view(torch.int16), expected.view(torch.int16)):
                failure = failure or f"output mismatch at shard elements [{lo}, {hi})"
        if before.digest() != after.digest():
            failure = failure or "input mutated by collective"
        errors = gather(failure)
        if any(errors):
            raise AssertionError((turn, size, pattern, errors))
        checked_elements += y.numel()
        emit(record="large_eager_call", turn=turn, numel=size, pieces=pieces, pattern=pattern,
             counts_by_rank=gather(counts), status="PASS")
    emit(record="finished", checks_per_rank=a.replays, output_elements_per_rank=checked_elements,
         reference_chunk_elements=_REFERENCE_CHUNK, wire_modes_by_rank=gather(sorted(modes_seen)),
         status="PASS")


def main(rank=None, world=None, init_method=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--replays", type=int, help="number of iterations; default 4 for large eager, 1000 otherwise")
    ap.add_argument("--execution", choices=("auto", "graph", "eager"), default="auto",
                    help="auto uses direct launches at 64 MiB per rank and above")
    ap.add_argument("--op", choices=("ar", "ag", "ag-ring"), default="ar")
    ap.add_argument("--numel", type=int, default=1 << 19)
    ap.add_argument("--schedule", choices=("island", "island_staggered", "island_3bit", "relay_one", "relay_two", "rotating_ring", "rotating_ring_3bit"))
    ap.add_argument("--fuse-wait", action="store_true")
    ap.add_argument("--grid", type=int, default=None)
    a = ap.parse_args()
    if a.schedule and a.op != ("ar" if a.schedule.startswith("island") else "ag"):
        ap.error("AR island schedules require --op ar; AG schedules require --op ag")
    if a.numel <= 0 or a.numel % 8:
        ap.error("--numel must be a positive multiple of 8")
    eager = a.execution == "eager" or (a.execution == "auto" and a.numel * 2 >= _LARGE_EAGER_BYTES)
    large_eager = eager and a.numel * 2 >= _LARGE_EAGER_BYTES
    if a.replays is None:
        a.replays = 4 if large_eager else 1000
    if a.replays <= 0:
        ap.error("--replays must be positive")
    assert os.getuid() != 0
    rank = int(os.environ["LOCAL_RANK"]) if rank is None else rank
    world = int(os.environ["WORLD_SIZE"]) if world is None else world
    assert world in (2, 4, 8)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world, timeout=timedelta(seconds=180)
    )

    def gather(x):
        items = [None] * world
        dist.all_gather_object(items, x)
        return items

    def emit(**kw):
        if rank == 0:
            print(json.dumps(kw), flush=True)

    def check(got, expected, context):
        if a.op != "ar":
            assert torch.equal(got.view(torch.int16), expected.view(torch.int16)), (rank, context)
            return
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
        operation=a.op,
        execution="eager" if eager else "graph",
        schedule=a.schedule,
        fuse_wait=a.fuse_wait,
        numel=a.numel,
    )
    checks = 0
    observed = set()
    modes_seen = set()
    n = a.numel
    narrow = a.schedule in ("island_3bit", "rotating_ring_3bit")
    gathering = a.op != "ar"
    workspace = {
        "ar": LosslessAllReduceWorkspace,
        "ag": LosslessAllGatherWorkspace,
        "ag-ring": _RingGather,
    }[a.op]
    if large_eager:
        ws = workspace(dist.group.WORLD, n, fuse_wait=a.fuse_wait, schedule=a.schedule)
        try:
            emit(record="allocation", codec_slab_bytes_per_rank=ws.staging_bytes)
            validate_large_eager(a, rank, world, ws, gather, emit)
        finally:
            ws.destroy()
            dist.destroy_process_group()
        return
    for cycle in range(2):
        ws = workspace(dist.group.WORLD, n, fuse_wait=a.fuse_wait, schedule=a.schedule)
        if cycle == 0:
            emit(record="allocation", codec_slab_bytes_per_rank=ws.staging_bytes)
        invoke = ws.all_gather if gathering else ws.all_reduce
        if narrow and eager and cycle == 0 and n >= 2048:
            # Equal populations separated by nine exponent steps overflow every seven-wide
            # narrow window. The 14-wide pooled retry covers both, also after each BF16 sum.
            probe = torch.ones((1, min(n, 4096)), device="cuda", dtype=torch.bfloat16)
            probe[:, 1::2] = 512
            result = invoke(probe, pieces=1, grid=a.grid)
            check(result, probe.repeat(world, 1) if gathering else probe * world, "narrow pooled retry")
            counts = ws.compression_mode_counts(pieces=1)
            assert counts == (0, 0, 1 if gathering else 4), counts
            emit(record="narrow_pooled_retry", counts_by_rank=gather(counts), status="PASS")
            checks += 1
            del probe, result
        rejected = 0
        probe = torch.empty(4096, device="cuda", dtype=torch.bfloat16)
        for thunk in (
            lambda probe=probe: invoke(probe, probe),
            lambda probe=probe: invoke(probe[:2048], probe[256:2304], pieces=1),
            lambda probe=probe: invoke(probe, pieces=3),
            lambda probe=probe: invoke(probe, grid=0),
            lambda probe=probe: invoke(probe.float()),
            lambda probe=probe: invoke(probe.half()),
            lambda probe=probe: invoke(probe.cpu()),
        ):
            try:
                thunk()
            except ValueError:
                rejected += 1
            else:
                raise AssertionError("invalid public call accepted")
        assert rejected == 7
        del probe, thunk
        records = []
        dtype = torch.bfloat16
        for size, pieces in (
            (n, 8 if world == 2 else 2),
            (max(8, (n // 2) // 8 * 8), 16 if world == 2 else 4),
            (max(8, n - 8), 1),
            (n, {2: 64, 4: 16, 8: 4}[world]),
            (8, 16 if world == 4 else 1),
        ):
            # Exercise vector loads/stores and offset views on the same sizes and tails.
            x_offset = 1 if cycle == 0 else 0
            y_offset = 3 if cycle == 0 else 0
            x = torch.empty(size + x_offset, device="cuda", dtype=dtype)[x_offset:].view(1, size)
            rows = world if gathering else 1
            y = torch.empty(rows * size + y_offset, device="cuda", dtype=dtype)[y_offset:].view(rows, size)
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
                    tensor.flatten()[:size // 256 * 256].view(-1, 256)[:, 1:] = 0
                elif kind == 4:
                    tensor.fill_(1)
                    if narrow:
                        tensor.flatten()[1::2] = 512
                    else:
                        tensor.view(torch.int16).flatten()[::256] = 0x5F80
                else:
                    tensor.fill_(1)
                    tensor.view(torch.int16).flatten()[:size // 256 * 256].view(-1, 256)[::64, :] = 0x7F80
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
                    return reference(parts, gathering, a.schedule).to("cuda")

                first = tree(0)
                second = tree(2)
                expected[mode] = (first, second)
            del all_data, tree

            def call(x=x, y=y, pieces=pieces):
                invoke(x, y, pieces=pieces, grid=a.grid)

            source_a.copy_(data[rank % 6])
            source_b.copy_(data[(rank + 2) % 6])
            x.copy_(source_a)
            call()
            torch.cuda.synchronize()
            check(y, expected[0][0], ("eager", cycle, str(dtype), size))
            checks += 1
            first = torch.empty_like(y)
            second = torch.empty_like(y)
            def pair(x=x, y=y, source_a=source_a, source_b=source_b, first=first, second=second,
                     call=call, lag=rank == cycle):
                x.copy_(source_a)
                call()
                first.copy_(y)
                x.copy_(source_b)
                if lag:
                    torch.cuda._sleep(100_000)
                call()
                second.copy_(y)
            graph = None
            invoke_pair = pair
            dist.barrier()
            if not eager:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    pair()
                invoke_pair = graph.replay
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
                    invoke_pair,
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
                invoke_pair,
            ) = records[iteration % len(records)]
            mode = (iteration // len(records)) % 6
            source_a.copy_(data[(mode + rank) % 6])
            source_b.copy_(data[(mode + rank + 2) % 6])
            first.fill_(float("nan"))
            second.fill_(float("nan"))
            if iteration % 37 == rank:
                torch.cuda._sleep(300_000)
            invoke_pair()
            torch.cuda.synchronize()
            check(first, expected[mode][0], (cycle, iteration, "first"))
            check(second, expected[mode][1], (cycle, iteration, "second"))
            checks += 2
            observed.add(ws.compression_stats(pieces=pieces))
            counts = ws.compression_mode_counts(pieces=pieces)
            # Count actual encodes: TP4 forwards both final quarter images.
            stages = 1 if gathering or world == 2 else (4 if a.schedule else 3)
            assert sum(counts) == stages * pieces, (world, pieces, counts)
            modes_seen.update(i for i, count in enumerate(counts) if count)
            if (iteration + 1) % 100 == 0:
                emit(record="stress", cycle=cycle, replays=iteration + 1, status="PASS")
        torch.cuda.synchronize()
        for record in records:
            if record[4] is not None:
                record[4].reset()
        dist.barrier()
        records.clear()
        del source_a, source_b, data, expected, graph, first, second, x, y, call, pair, invoke_pair, record
        ws.destroy()
    seen = gather(sorted(modes_seen))
    if a.replays >= 48 and a.numel >= (1 << 19):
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
