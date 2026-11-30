"""Multi-process pipeline integration checks; run with torchrun on Linux CUDA.

TP4: torchrun --standalone --nproc-per-node 4 tools/validate_ar_pipelines.py --mib 16

Exercises BF16/FP16, depth and shape changes, unaligned contiguous views,
fractional reduction order, Graph lifetime, tuning and persistent cache reload.
"""

import argparse
import faulthandler
import signal
from datetime import timedelta
import json
import hashlib
import pcie_comm
import os
from pathlib import Path
import time
import torch
import torch.distributed as dist
from pcie_comm import PcieIpcAllReduceWorkspace
from pcie_comm.comm import IpcLaunchConfig, IpcVariant
from pcie_comm.comm.pcie_ipc_tuning import candidate_tactics
from pcie_comm.jit.core import cache_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--mib", type=int, default=1)
    parser.add_argument("--cpu-base", type=int)
    parser.add_argument("--cache")
    parser.add_argument("--stress-replays", type=int, default=0)
    parser.add_argument("--expect-cache-miss", action="store_true")
    a = parser.parse_args()
    if a.stress_replays < 0:
        parser.error("--stress-replays must be nonnegative")
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    faulthandler.register(signal.SIGUSR1)

    def progress(message):
        print(json.dumps(dict(record="progress", rank=rank, message=message)), flush=True)

    torch.cuda.set_device(rank)
    if a.cpu_base is not None:
        os.sched_setaffinity(0, set(range(a.cpu_base + 4 * rank, a.cpu_base + 4 * rank + 4)))
    if world != 4:
        parser.error("the CE butterfly requires four ranks")
    dist.init_process_group(
        "nccl", timeout=timedelta(seconds=180), device_id=torch.device("cuda", rank)
    )
    n = a.mib * (1 << 20) // 2
    cache = a.cache or str(
        Path.cwd() / f"artifacts/validation/pipeline/tune-tp{world}-{a.mib}.json"
    )
    if rank == 0:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    ws = PcieIpcAllReduceWorkspace(
        dist.group.WORLD, n, tune_batches=[1], tune_cache=cache
    )
    if a.expect_cache_miss:
        assert not ws._tuned_configs_loaded, "cache from another rank placement was reused"
        if rank == 0:
            print(
                json.dumps(
                    dict(record="cache_mismatch", status="PASS", signature=ws.pipeline_signature)
                ),
                flush=True,
            )
    variant = IpcVariant.COPY_ENGINE_BUTTERFLY
    configs = [IpcLaunchConfig(p, 256, variant) for p in (1, 2)]
    assert ws.pipeline_supported
    candidates = candidate_tactics(
        world,
        numel=n,
        profile=ws.profile,
        memop_supported=ws.memop_supported,
        pipeline_supported=True,
    )
    assert all((int(variant), p, 256) in candidates for p in (1, 2))
    checks = 0

    def check(x, y):
        nonlocal checks
        ref = x.clone()
        dist.all_reduce(ref)
        assert torch.equal(y, ref), (rank, "integer output mismatch")
        checks += 1

    for dtype in (torch.bfloat16, torch.float16):
        x = torch.empty((1, n), dtype=dtype, device="cuda")
        y = torch.empty_like(x)
        for config in configs:
            storage = torch.empty((n + 1,), dtype=dtype, device="cuda")
            offset = storage[1:].view(1, n)
            offset.fill_(rank + 1)
            ws.all_reduce(offset, out=y, config=config)
            check(offset, y)
            output_storage = torch.empty((n + 3,), dtype=dtype, device="cuda")
            offset_output = output_storage[3:].view(1, n)
            ws.all_reduce(offset, out=offset_output, config=config)
            check(offset, offset_output)
            # Every 16-bit pattern, including subnormals, signed zeros, infinities
            # and NaNs. Preserve exact finite/Inf bits and the NaN classification.
            bits = (
                torch.arange(n, device="cuda", dtype=torch.int32) * 17 + rank * 8191
            ) & 65535
            special = bits.to(torch.int16).view(dtype).view(1, n)
            parts = [torch.empty_like(special) for _ in range(world)]
            dist.all_gather(parts, special)
            expected = (parts[0] + parts[2]) + (parts[1] + parts[3])
            ws.all_reduce(special, out=offset_output, config=config)
            nan = torch.isnan(expected)
            assert torch.equal(torch.isnan(offset_output), nan), (
                rank,
                "NaN classification mismatch",
            )
            assert torch.equal(
                offset_output.view(torch.int16)[~nan], expected.view(torch.int16)[~nan]
            ), (rank, "special-value tree bits mismatch")
            checks += 1
            del bits, special, parts, expected, nan
            for seed in range(3):
                x.copy_(torch.randint(-3, 4, x.shape, device="cuda", dtype=torch.int32).to(dtype))
                ws.all_reduce(x, out=y, config=config)
                check(x, y)
            x.uniform_(-1, 1)
            parts = [torch.empty_like(x) for _ in range(world)]
            dist.all_gather(parts, x)
            expected = (parts[0] + parts[2]) + (parts[1] + parts[3])
            ws.all_reduce(x, out=y, config=config)
            assert torch.equal(y, expected), (rank, "fractional reduction order mismatch")
            checks += 1
            del parts, expected
            # Eager -> graph -> other shape and piece depth, exercising shared epochs.
            graphs = []
            for _ in range(2):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    ws.all_reduce(x, out=y, config=config)
                graphs.append(g)
            for seed in range(4):
                x.fill_(rank + seed)
                graphs[seed % 2].replay()
                check(x, y)
            # Preserve graph A's full output while rank0 advances and refills early.
            x.fill_(rank + 1)
            torch.cuda.synchronize()
            dist.barrier()
            graphs[0].replay()
            if rank:
                torch.cuda._sleep(300_000_000)
            saved = y.clone()  # queued consumer must precede the next call's writes
            x.fill_(rank + 11)
            graphs[1].replay()
            torch.cuda.synchronize()
            assert torch.equal(saved, torch.full_like(saved, world * (world + 1) / 2))
            check(x, y)
            checks += 1
            del graphs, g
        # Different aligned shape/depth and old/new variant alternation.
        for m, p in [
            (n // 2, 1),
            (n // 4, 2),
            (n, 2),
            (n // 2, 2),
            (world * 8, 1),
            (world * 16, 2),
        ]:
            z = torch.full((1, m), rank + 1, dtype=dtype, device="cuda")
            c = IpcLaunchConfig(p, 256, variant)
            o = ws.all_reduce(z, config=c)
            check(z, o)
            old = ws.launch_config(z)
            o = ws.all_reduce(z, config=old)
            check(z, o)

    if a.stress_replays:
        stress = []
        for dtype in (torch.bfloat16, torch.float16):
            for config in configs:
                for m in (n, n // 2):
                    sx = torch.empty((m + 1,), dtype=dtype, device="cuda")[1:].view(1, m)
                    sy = torch.empty((m + 3,), dtype=dtype, device="cuda")[3:].view(1, m)
                    sx.fill_(rank + 1)
                    sg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(sg):
                        ws.all_reduce(sx, out=sy, config=config)
                    stress.append((sx, sy, sg))
        for replay in range(a.stress_replays):
            sx, sy, sg = stress[replay % len(stress)]
            sx.copy_(torch.randint(-3, 4, sx.shape, device="cuda", dtype=torch.int32).to(sx.dtype))
            if replay % 31 == rank:
                torch.cuda._sleep(1_000_000)
            sg.replay()
            check(sx, sy)
            if (replay + 1) % 100 == 0 and rank == 0:
                print(
                    json.dumps(dict(record="stress_progress", replays=replay + 1, status="PASS")),
                    flush=True,
                )
        del stress, sx, sy, sg
        if rank == 0:
            print(
                json.dumps(
                    dict(record="stress", replays=a.stress_replays, graphs=8, status="PASS")
                ),
                flush=True,
            )

    stats = ws._pipeline.stats()
    allstats = [None] * world
    dist.all_gather_object(allstats, stats)
    assert all(s[3] == 0 for s in allstats)
    if rank == 0:
        print(
            json.dumps(
                dict(
                    record="validation",
                    world=world,
                    mib=a.mib,
                    checks_per_rank=checks,
                    status="PASS",
                    stats=allstats,
                    profile=ws.profile,
                    package_path=str(Path(pcie_comm.__file__).resolve()),
                    pipeline_sha256=hashlib.sha256(
                        (Path(pcie_comm.__file__).parent / "csrc/pcie_ipc_pipeline.cu").read_bytes()
                    ).hexdigest(),
                    jit=cache_stats(),
                )
            ),
            flush=True,
        )
    if a.tune:
        chosen = ws.tune([n], warmup=10, repeat=50)
        assert Path(cache).exists()
        probe = torch.full((1, n), rank + 1, dtype=torch.bfloat16, device="cuda")
        prepared = ws.prepare([(1, n)])
        chosen_config = prepared[(1, n)]
        assert chosen[(1, n)] == chosen_config
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            result = ws.all_reduce(probe)
        for _ in range(4):
            g.replay()
        check(probe, result)
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        record="tune",
                        world=world,
                        mib=a.mib,
                        config=[
                            int(chosen_config.variant),
                            chosen_config.blocks,
                            chosen_config.threads,
                        ],
                        cache=cache,
                        status="PASS",
                    )
                ),
                flush=True,
            )
        del g, result, probe
    progress("destroy first workspace begin")
    ws.destroy()
    progress("destroy first workspace end")
    assert ws._pipeline is None
    if a.tune:
        ws2 = PcieIpcAllReduceWorkspace(
            dist.group.WORLD, n, tune_batches=[1], tune_cache=cache
        )
        x = torch.full((1, n), rank + 1, dtype=torch.bfloat16, device="cuda")
        config = ws2.tuned_launch_config(x)
        assert config == chosen_config
        check(x, ws2.all_reduce(x))
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        record="reload",
                        world=world,
                        config=[int(config.variant), config.blocks, config.threads],
                        status="PASS",
                    )
                ),
                flush=True,
            )
        progress("destroy second workspace begin")
        ws2.destroy()
        progress("destroy second workspace end")
    progress("destroy process group begin")
    dist.destroy_process_group()
    progress("destroy process group end")
    progress("finished")


if __name__ == "__main__":
    main()
