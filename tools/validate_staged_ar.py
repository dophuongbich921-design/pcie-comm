"""Exercise SM scratch reuse and reduction order with torchrun on four or eight GPUs."""

import argparse
import os

import torch
import torch.distributed as dist

from pcie_comm import PcieIpcAllReduceWorkspace
from pcie_comm.comm import IpcLaunchConfig, IpcVariant


def reference(parts, variant):
    def sequential(values):
        total = values[0]
        for value in values[1:]:
            total = total + value
        return total

    if len(parts) == 4 or variant == IpcVariant.FLAT_STAGED:
        return sequential(parts)
    if variant in (IpcVariant.UNSTAGED, IpcVariant.LOSSLESS_PUSH):
        return sequential(parts[:4]) + sequential(parts[4:])
    a, b, c, d, e, f, g, h = parts
    return ((a + b) + (c + d)) + ((e + f) + (g + h))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if "LOCAL_RANK" not in os.environ:
        parser.error("launch with torchrun --standalone --nproc-per-node=4 or 8")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo")
    world = dist.get_world_size()
    if world not in (4, 8):
        raise ValueError("requires TP4 or TP8")

    # Two raw-ring calls dirty both halves before re-entering a sentinel kernel.
    # Chunk starts fall within CTAs, and the smallest case has empty owners.
    cases = [
        (2, 1048, 4),
        (2, 131096, 16),
        (1, 32792, 8),
        (0, 8, 4),
        (1, 131096, 16),
        (0, 32792, 8),
    ]
    if world == 8:
        cases.extend([(0, 524288, 16), (3, 32792, 4), (0, 524296, 8)])
    else:
        cases.extend([(1, 524288, 16), (1, 524296, 8)])

    for dtype in (torch.bfloat16, torch.float16):
        schedules = cases.copy()
        if dtype == torch.bfloat16:
            schedules.extend([(13, 1048584, 1), (2, 32792, 8), (13, 524288, 12)])
            if world == 8:
                schedules.append((13, 2097152, 4))
        with PcieIpcAllReduceWorkspace(
            dist.group.WORLD,
            max(size for _, size, _ in schedules),
            dtype=dtype,
            max_blocks=16,
            enable_pipeline=False,
            enable_codec=dtype == torch.bfloat16,
        ) as ws:
            launches = []
            for variant, size, blocks in schedules:
                if variant == IpcVariant.LOSSLESS_PUSH and world == 8 and not ws.ordered_4plus4:
                    continue
                x = torch.empty(size, dtype=dtype, device="cuda")
                threads = 1024 if variant == IpcVariant.LOSSLESS_PUSH and blocks == 4 else 128
                config = IpcLaunchConfig(blocks, threads, IpcVariant(variant))
                launches.append((x, torch.empty_like(x), config))

            def enqueue():
                for x, out, config in launches:
                    ws.all_reduce(x, out=out, config=config)

            for epoch in range(17):
                expected = []
                for case, (x, out, config) in enumerate(launches):
                    # Each replay changes both exponents and signs. Include
                    # explicit signed zeros and cancellation within each pack.
                    bits = torch.arange(x.numel(), device="cuda", dtype=torch.int32)
                    parts = []
                    for peer in range(world):
                        raw = (bits * 17 + peer * 8191 + epoch * 103 + case) & 65535
                        value = raw.to(torch.int16).view(dtype)
                        if config.variant == IpcVariant.LOSSLESS_PUSH and epoch % 2:
                            value = ((raw % 255 - 127) / 64.0 + 0.0078125).to(dtype)
                            value[::4096] = -0.0
                        else:
                            value[::8] = 0.0
                            value[1::8] = -0.0
                            value[2::8] = (-1.0) ** peer
                        parts.append(value)
                    x.copy_(parts[rank])
                    out.fill_(float("nan"))
                    expected.append(reference(parts, config.variant))

                if epoch == 0:
                    enqueue()
                else:
                    if epoch == 1:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            enqueue()
                    if epoch % world == rank:
                        torch.cuda._sleep(300_000)
                    graph.replay()
                for (_, out, config), ref in zip(launches, expected):
                    assert torch.equal(torch.isnan(out), torch.isnan(ref)), (rank, epoch, config)
                    mask = ~torch.isnan(ref)
                    if config.variant in (IpcVariant.STAGED_RING, IpcVariant.LOSSLESS_PUSH) or (
                        world == 8 and config.variant == IpcVariant.STAGED
                    ):
                        got_bits = out.view(torch.int16)[mask]
                        expected_bits = ref.view(torch.int16)[mask]
                        assert torch.equal(got_bits, expected_bits), (rank, epoch, config)
                    else:
                        # The asynchronous variants encode positive zero as negative zero.
                        assert torch.equal(out[mask], ref[mask]), (rank, epoch, config)
                        assert torch.signbit(out[::8]).all().item(), (rank, epoch, config)
            graph.reset()
            if rank == 0:
                print(f"TP{world} {dtype}: {17 * len(launches)} checks per rank passed", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
