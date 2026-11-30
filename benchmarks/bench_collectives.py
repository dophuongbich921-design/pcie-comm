#!/usr/bin/env python3
"""One-click benchmark suite comparing pcie-comm vs NCCL (AllReduce / AllGather / ReduceScatter).

Launch with torchrun on a single node with 2, 4, or 8 PCIe-connected NVIDIA GPUs:

    torchrun --standalone --nproc_per_node=4 benchmarks/bench_collectives.py \\
        --ops ar,ag,rs --dtype bf16 --tune --verify \\
        --output-md results.md --output-svg results.svg

The default measures direct eager calls. Pass --mode graph for graph-replay timing.
Repeat with --pcie-first to reverse the order of the two implementations.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from pcie_comm import (
    LosslessAllGatherWorkspace,
    LosslessAllReduceWorkspace,
    PcieIpcAllGatherWorkspace,
    PcieIpcAllReduceWorkspace,
    PcieIpcReduceScatterWorkspace,
)
from pcie_comm.comm.pcie_ipc_ag_policy import _CODEC_VARIANTS as AG_CODEC_VARIANTS
from pcie_comm.comm.pcie_ipc_policy import _CODEC_VARIANTS as AR_CODEC_VARIANTS
from pcie_comm.comm.tuning_data import reduction_matches


DTYPE_MAP: Dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}

OP_LABELS: Dict[str, str] = {
    "ar": "AllReduce",
    "ag": "AllGather",
    "rs": "ReduceScatter",
    "lossless_ag": "LosslessAllGather",
    "lossless_ar": "LosslessAllReduce",
}


def parse_size(text: str) -> int:
    s = text.strip().upper()
    multipliers = {
        "K": 1024,
        "KB": 1024,
        "KIB": 1024,
        "M": 1024**2,
        "MB": 1024**2,
        "MIB": 1024**2,
        "G": 1024**3,
        "GB": 1024**3,
        "GIB": 1024**3,
        "B": 1,
    }
    for suffix, mult in sorted(multipliers.items(), key=lambda kv: -len(kv[0])):
        if s.endswith(suffix):
            return int(float(s[: -len(suffix)]) * mult)
    return int(s)


def format_size(nbytes: int) -> str:
    if nbytes >= 1024**3 and nbytes % (1024**3) == 0:
        return f"{nbytes // (1024**3)} GiB"
    if nbytes >= 1024**2 and nbytes % (1024**2) == 0:
        return f"{nbytes // (1024**2)} MiB"
    if nbytes >= 1024 and nbytes % 1024 == 0:
        return f"{nbytes // 1024} KiB"
    return f"{nbytes} B"


def default_sizes(min_bytes: int, max_bytes: int) -> List[int]:
    sizes: List[int] = []
    cur = min_bytes
    while cur <= max_bytes:
        sizes.append(cur)
        cur *= 2
    if not sizes or sizes[-1] != max_bytes:
        sizes.append(max_bytes)
    return sizes


def make_tensor(
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    distribution: str,
    rank: int,
) -> torch.Tensor:
    if distribution == "pooled":
        if dtype != torch.bfloat16:
            raise ValueError("the pooled distribution requires BF16")
        x = torch.ones(shape, device="cuda", dtype=dtype)
        bits = x.view(torch.int16).flatten()
        # Five exponent outliers exceed compact's four slots but fit the shared pool.
        # A rank-dependent mantissa also makes swapped AllGather shards detectable.
        for offset in range(5):
            bits[offset::256] = 0x5380  # BF16 2**40
        bits[5::256] += rank
        return x
    gen = torch.Generator(device="cuda")
    gen.manual_seed(1234 + rank)
    if distribution == "randn":
        return torch.randn(shape, device="cuda", dtype=torch.float32, generator=gen).to(dtype)
    if distribution == "uniform":
        return torch.rand(shape, device="cuda", dtype=dtype, generator=gen) * 2.0 - 1.0
    if distribution == "zeros":
        return torch.zeros(shape, device="cuda", dtype=dtype)
    raise ValueError(f"Unsupported distribution: {distribution}")


def encoded_piece_counts(op, ws, cfg, device) -> Optional[Dict[str, int]]:
    """Read last-call encode counts outside timing and only for a selected codec path."""
    if op in ("lossless_ar", "lossless_ag"):
        codec, pieces = ws, None
    elif cfg is not None and (
        (op == "ar" and cfg.variant in AR_CODEC_VARIANTS)
        or (op == "ag" and cfg.variant in AG_CODEC_VARIANTS)
    ):
        codec, pieces = ws._codec, cfg.blocks
    else:
        return None
    counts = torch.tensor(codec.compression_mode_counts(pieces=pieces), dtype=torch.int64, device=device)
    dist.all_reduce(counts)
    return dict(zip(("raw", "compact", "pooled"), counts.tolist()))


def busbw_factor(op: str, world_size: int) -> float:
    if op in ("ar", "lossless_ar"):
        return 2.0 * (world_size - 1) / world_size
    return (world_size - 1) / world_size


def time_callable(
    fn,
    *,
    mode: str,
    warmup: int,
    iters: int,
    graph_steps: int,
    prepare_eager: Optional[Callable[[], None]] = None,
) -> float:
    """Return the slowest rank's median. Eager measures one host call to stream completion."""
    if mode == "graph":
        for _ in range(max(2, warmup)):
            fn()
        torch.cuda.synchronize()
        dist.barrier()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(graph_steps):
                fn()
        torch.cuda.synchronize()
        dist.barrier()

        for _ in range(warmup):
            graph.replay()
        torch.cuda.synchronize()
        dist.barrier()

        samples_us: List[float] = []
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            start_ev.record()
            graph.replay()
            end_ev.record()
            end_ev.synchronize()
            samples_us.append(start_ev.elapsed_time(end_ev) * 1000.0 / graph_steps)
        graph.reset()
        del graph
    else:
        stream = torch.cuda.current_stream()
        for _ in range(warmup):
            if prepare_eager is not None:
                prepare_eager()
            fn()
        stream.synchronize()
        dist.barrier()
        stream.synchronize()
        samples_us = []
        for _ in range(iters):
            if prepare_eager is not None:
                prepare_eager()
                stream.synchronize()
            start_ns = perf_counter_ns()
            fn()
            stream.synchronize()
            samples_us.append((perf_counter_ns() - start_ns) / 1000)

    samples_us.sort()
    local_median = samples_us[len(samples_us) // 2]
    t = torch.tensor([local_median], device="cuda", dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def shape_for_size(op: str, payload_bytes: int, elem_size: int, world: int) -> Tuple[int, int]:
    """Return (rows, hidden) per-rank shape matching the requested collective payload."""
    total_elems = payload_bytes // elem_size
    if op in ("ar", "lossless_ar", "ag", "lossless_ag"):
        ranks = world if op in ("ag", "lossless_ag") else 1
        if payload_bytes <= 0 or payload_bytes % (16 * ranks):
            raise ValueError(f"{op} requires a positive multiple of {16 * ranks} payload bytes")
        local = total_elems // ranks
        hidden = 4096 if local % 4096 == 0 else local
        return local // hidden, hidden
    if op == "rs":
        # payload_bytes is full input; each rank outputs total_elems // world
        shard_elems = total_elems // world
        hidden = 4096 if shard_elems >= 4096 else max(256, shard_elems)
        shard_rows = max(1, shard_elems // hidden)
        return (shard_rows * world, hidden)
    raise ValueError(f"Unknown op: {op}")


def run_op_benchmark(
    op: str,
    sizes: Sequence[int],
    dtype: torch.dtype,
    args: argparse.Namespace,
    rank: int,
    world: int,
) -> List[Dict[str, Any]]:
    elem_size = torch.tensor([], dtype=dtype).element_size()
    if op.startswith("lossless_") and dtype != torch.bfloat16:
        if rank == 0:
            print(f"[skip] {OP_LABELS[op]} requires BF16.", flush=True)
        return []
    if op == "ar" and dtype == torch.float32:
        if rank == 0:
            print(f"[skip] {OP_LABELS[op]} only supports bf16/fp16 (got fp32).", flush=True)
        return []

    # The CLI reports full collective bytes; AG/RS tune rank-local shard bytes.
    ranks_per_payload = 1 if op in ("ar", "lossless_ar") else world
    max_numel = max(sizes) // (elem_size * ranks_per_payload)

    cache_path: Optional[str] = None
    if args.tune_cache_dir:
        cache_dir = Path(args.tune_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        # AR stores its batch/graph threshold in the envelope. Keep an eager-only
        # benchmark from reloading a graph-tuned AR envelope for the same shape.
        suffix = "_eager" if op == "ar" and args.mode == "eager" else ""
        cache_path = str(cache_dir / f"{op}_tp{world}_{args.dtype}{suffix}.json")

    if op == "ar":
        ws = PcieIpcAllReduceWorkspace(
            group=dist.group.WORLD,
            max_numel=max_numel,
            dtype=dtype,
            tune_cache=cache_path,
            enable_pipeline=not args.disable_pipeline,
            enable_codec=args.enable_codec,
        )
    elif op == "ag":
        ws = PcieIpcAllGatherWorkspace(
            group=dist.group.WORLD,
            max_numel=max_numel,
            dtype=dtype,
            tune_cache=cache_path,
            enable_codec=args.enable_codec,
            tune_mode=args.mode,
        )
    elif op == "rs":
        ws = PcieIpcReduceScatterWorkspace(
            group=dist.group.WORLD,
            max_numel=max_numel,
            dtype=dtype,
            tune_cache=cache_path,
            tune_mode=args.mode,
        )
    elif op in ("lossless_ar", "lossless_ag"):
        backend = LosslessAllReduceWorkspace if op == "lossless_ar" else LosslessAllGatherWorkspace
        ws = backend(
            group=dist.group.WORLD,
            max_numel=max_numel,
        )
    else:
        raise ValueError(f"Unknown op: {op}")

    rows_out: List[Dict[str, Any]] = []
    try:
        if args.tune and op in ("ar", "ag", "rs"):
            if rank == 0:
                print(f"[{OP_LABELS[op]}] Running 1D envelope autotune...", flush=True)
            mode_options = {}
            if op == "ar":
                mode_options["cudagraph_max_batch"] = 0 if args.mode == "eager" else max_numel
            ws.tune(
                min_bytes=min(sizes) // ranks_per_payload,
                max_bytes=max(sizes) // ranks_per_payload,
                **mode_options,
            )

        for sz in sizes:
            inp_shape = shape_for_size(op, sz, elem_size, world)
            actual_bytes = (
                inp_shape[0] * inp_shape[1] * elem_size * (world if op in ("ag", "lossless_ag") else 1)
            )
            inp = make_tensor(inp_shape, dtype, args.distribution, rank)
            prepare_eager = None

            if op in ("ar", "lossless_ar"):
                out_pcie = torch.empty_like(inp)
                if args.mode == "eager":
                    # torch.distributed.all_reduce updates its input in-place.
                    # Restore the same buffer outside every sample on both paths.
                    saved_input = inp.clone()
                    nccl_buf = inp
                    prepare_eager = lambda: inp.copy_(saved_input)
                else:
                    nccl_buf = inp.clone()
                if op == "ar":
                    ws.prepare([inp_shape])
                    pcie_fn = lambda: ws.all_reduce(inp, out=out_pcie)
                else:
                    # Warm check before capture
                    ws.all_reduce(inp, out_pcie)
                    pcie_fn = lambda: ws.all_reduce(inp, out_pcie)
                nccl_fn = lambda: dist.all_reduce(nccl_buf)
            elif op in ("ag", "lossless_ag"):
                out_shape = (inp_shape[0] * world, inp_shape[1])
                out_pcie = torch.empty(out_shape, device="cuda", dtype=dtype)
                out_nccl = torch.empty(out_shape, device="cuda", dtype=dtype)
                if op == "ag":
                    ws.prepare([inp_shape])
                pcie_fn = lambda: ws.all_gather(inp, out=out_pcie)
                nccl_fn = lambda: dist.all_gather_into_tensor(out_nccl, inp)
            else:  # rs
                shard_shape = (inp_shape[0] // world, inp_shape[1])
                out_pcie = torch.empty(shard_shape, device="cuda", dtype=dtype)
                out_nccl = torch.empty(shard_shape, device="cuda", dtype=dtype)
                ws.prepare([shard_shape])
                pcie_fn = lambda: ws.reduce_scatter(inp, out=out_pcie)
                nccl_fn = lambda: dist.reduce_scatter_tensor(out_nccl, inp)

            if args.verify:
                pcie_fn()
                if op in ("ar", "lossless_ar"):
                    # Different SUM trees round differently near cancellation.
                    ref = inp.to(torch.float32, copy=True)
                    absolute_sum = ref.abs()
                    dist.all_reduce(ref)
                    dist.all_reduce(absolute_sum)
                    assert reduction_matches(out_pcie, ref, absolute_sum, world).item()
                    del ref, absolute_sum
                else:
                    nccl_fn()
                    if op in ("ag", "lossless_ag"):
                        assert torch.equal(out_pcie.view(torch.uint8), out_nccl.view(torch.uint8))
                    else:
                        rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
                        torch.testing.assert_close(out_pcie, out_nccl, rtol=rtol, atol=rtol)

            cases = [("nccl", nccl_fn), ("pcie", pcie_fn)]
            if args.pcie_first:
                cases.reverse()
            timings = {
                name: time_callable(
                    fn,
                    mode=args.mode,
                    warmup=args.warmup,
                    iters=args.iters,
                    graph_steps=args.graph_steps,
                    prepare_eager=prepare_eager,
                )
                for name, fn in cases
            }
            nccl_us, pcie_us = timings["nccl"], timings["pcie"]

            factor = busbw_factor(op, world)
            nccl_algbw = actual_bytes / (nccl_us * 1e-6) / 1e9
            pcie_algbw = actual_bytes / (pcie_us * 1e-6) / 1e9
            nccl_busbw = nccl_algbw * factor
            pcie_busbw = pcie_algbw * factor
            speedup = nccl_us / pcie_us if pcie_us > 0 else 0.0

            variant_str = "lossless"
            cfg = None
            if hasattr(ws, "tuned_launch_config"):
                cfg = ws.tuned_launch_config(inp)
                if cfg is not None:
                    variant_str = f"v{int(cfg.variant)} b{cfg.blocks} t{cfg.threads}"

            rows_out.append(
                {
                    "op": op,
                    "size_bytes": actual_bytes,
                    "size_label": format_size(actual_bytes),
                    "nccl_us": round(nccl_us, 2),
                    "pcie_us": round(pcie_us, 2),
                    "nccl_algbw_gbs": round(nccl_algbw, 2),
                    "pcie_algbw_gbs": round(pcie_algbw, 2),
                    "nccl_busbw_gbs": round(nccl_busbw, 2),
                    "pcie_busbw_gbs": round(pcie_busbw, 2),
                    "speedup": round(speedup, 2),
                    "config": variant_str,
                }
            )
            modes = encoded_piece_counts(op, ws, cfg, inp.device)
            if modes is not None:
                rows_out[-1]["encoded_pieces"] = modes
    finally:
        ws.destroy()

    return rows_out


def format_markdown(results: Dict[str, List[Dict[str, Any]]], meta: Dict[str, Any]) -> str:
    lines = [
        "# pcie-comm vs NCCL Benchmark Report",
        "",
        f"- **GPU**: {meta['world_size']}× {meta['gpu']}",
        f"- **PyTorch / CUDA**: {meta['torch']} / CUDA {meta['cuda']}",
        f"- **Dtype / Mode**: `{meta['dtype']}` / `{meta['mode']}` (distribution=`{meta['distribution']}`)",
        "",
    ]
    for op, rows in results.items():
        if not rows:
            continue
        lines.append(f"## {OP_LABELS[op]} (TP{meta['world_size']})")
        lines.append("")
        lines.append(
            "| Payload | NCCL (µs) | pcie-comm (µs) | Speedup | NCCL algbw (GB/s) | pcie-comm algbw (GB/s) | NCCL busbw (GB/s) | pcie-comm busbw (GB/s) | Config |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for r in rows:
            lines.append(
                f"| {r['size_label']} | {r['nccl_us']:.2f} | {r['pcie_us']:.2f} | "
                f"**{r['speedup']:.2f}×** | {r['nccl_algbw_gbs']:.2f} | {r['pcie_algbw_gbs']:.2f} | "
                f"{r['nccl_busbw_gbs']:.2f} | {r['pcie_busbw_gbs']:.2f} | `{r['config']}` |"
            )
        lines.append("")
    return "\n".join(lines)


def write_svg_plot(results: Dict[str, List[Dict[str, Any]]], meta: Dict[str, Any], path: Path) -> None:
    """Render a zero-dependency SVG latency comparison plot."""
    non_empty = [(op, rows) for op, rows in results.items() if rows]
    if not non_empty:
        return
    panel_w, panel_h = 440, 300
    pad_l, pad_r, pad_t, pad_b = 64, 24, 56, 54
    cols = min(len(non_empty), 2)
    nrows = math.ceil(len(non_empty) / cols)
    W = cols * panel_w + 40
    H = nrows * panel_h + 76

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }',
        ".t { font-size: 15px; font-weight: 700; fill: #0f172a; }",
        ".s { font-size: 11px; fill: #475569; }",
        ".pt { font-size: 13px; font-weight: 700; fill: #1e293b; }",
        ".tk { font-size: 10px; fill: #64748b; }",
        "</style>",
        f'<rect width="{W}" height="{H}" rx="10" fill="#ffffff" stroke="#e2e8f0"/>',
        f'<text x="20" y="28" class="t">pcie-comm vs NCCL Latency ({meta["world_size"]}× {meta["gpu"]}, {meta["dtype"]}, {meta["mode"]})</text>',
        '<line x1="20" y1="44" x2="40" y2="44" stroke="#64748b" stroke-width="2.2" stroke-dasharray="4,3"/>'
        '<text x="46" y="48" class="s">NCCL</text>'
        '<line x1="96" y1="44" x2="116" y2="44" stroke="#10b981" stroke-width="2.5"/>'
        '<text x="122" y="48" class="s">pcie-comm</text>',
    ]

    for idx, (op, rows) in enumerate(non_empty):
        c, r = idx % cols, idx // cols
        ox, oy = 20 + c * panel_w, 60 + r * panel_h
        pw, ph = panel_w - pad_l - pad_r, panel_h - pad_t - pad_b
        xs = [math.log2(x["size_bytes"]) for x in rows]
        ys = [y for x in rows for y in (x["nccl_us"], x["pcie_us"]) if y > 0]
        xmin, xmax = min(xs), max(xs) if max(xs) > min(xs) else min(xs) + 1.0
        ymin, ymax = math.log10(min(ys) * 0.8), math.log10(max(ys) * 1.25)

        def px(val: float) -> float:
            return ox + pad_l + (math.log2(val) - xmin) / (xmax - xmin) * pw

        def py(val: float) -> float:
            return oy + pad_t + (1.0 - (math.log10(max(val, 1e-3)) - ymin) / (ymax - ymin)) * ph

        svg.append(f'<text x="{ox + pad_l + pw / 2:.1f}" y="{oy + 24}" text-anchor="middle" class="pt">{OP_LABELS[op]}</text>')
        svg.append(f'<rect x="{ox + pad_l}" y="{oy + pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')

        nccl_pts = " ".join(f"{px(x['size_bytes']):.1f},{py(x['nccl_us']):.1f}" for x in rows)
        pcie_pts = " ".join(f"{px(x['size_bytes']):.1f},{py(x['pcie_us']):.1f}" for x in rows)
        svg.append(f'<polyline fill="none" stroke="#64748b" stroke-width="2.2" stroke-dasharray="4,3" points="{nccl_pts}"/>')
        svg.append(f'<polyline fill="none" stroke="#10b981" stroke-width="2.5" points="{pcie_pts}"/>')

        for x in rows:
            svg.append(f'<circle cx="{px(x["size_bytes"]):.1f}" cy="{py(x["pcie_us"]):.1f}" r="3" fill="#10b981"/>')
        step = max(1, len(rows) // 4)
        for x in rows[::step]:
            svg.append(f'<text x="{px(x["size_bytes"]):.1f}" y="{oy + pad_t + ph + 16}" text-anchor="middle" class="tk">{x["size_label"]}</text>')

    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark pcie-comm collectives vs NCCL.")
    p.add_argument("--ops", default="ar,ag,rs", help="Comma-separated ops: ar,ag,rs,lossless_ar,lossless_ag")
    p.add_argument("--dtype", choices=tuple(DTYPE_MAP.keys()), default="bf16")
    p.add_argument("--sizes", default=None, help="Comma-separated sizes, e.g. 8K,32K,128K,1M,8M,64M")
    p.add_argument("--min-bytes", default="8K", help="Minimum payload size (default: 8K)")
    p.add_argument("--max-bytes", default="64M", help="Maximum payload size (default: 64M)")
    p.add_argument("--mode", choices=("eager", "graph"), default="eager",
                   help="Default: eager wall-clock latency. Use graph for CUDA Graph replay.")
    p.add_argument("--pcie-first", action="store_true",
                   help="Measure pcie-comm before NCCL at each size (default: NCCL first).")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--graph-steps", type=int, default=4)
    p.add_argument("--distribution", choices=("randn", "uniform", "zeros", "pooled"), default="randn",
                   help="Input pattern; pooled uses five finite exponent outliers per 256 BF16 elements.")
    p.add_argument("--tune", action="store_true", help="Run 1D envelope ws.tune() before timing")
    p.add_argument("--tune-cache-dir", default=None, help="Directory to persist/load tune caches")
    p.add_argument(
        "--enable-codec", action=argparse.BooleanOptionalAction, default=None,
        help="Enable BF16 codec candidates in AllReduce and AllGather",
    )
    p.add_argument("--disable-pipeline", action="store_true", help="Disable TP4 butterfly pipeline candidates")
    p.add_argument("--verify", action="store_true", help="Verify numerical correctness against NCCL before timing")
    p.add_argument("--output-md", type=Path, default=None, help="Write Markdown summary table to file")
    p.add_argument("--output-json", type=Path, default=None, help="Write raw JSON results to file")
    p.add_argument("--output-svg", type=Path, default=None, help="Write SVG latency chart to file")
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.distribution == "pooled" and args.dtype != "bf16":
        parser.error("--distribution pooled requires --dtype bf16")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required to run benchmarks.")

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=15))

    world = dist.get_world_size()
    if world not in (2, 4, 8):
        dist.destroy_process_group()
        raise SystemExit(f"pcie-comm supports world_size in (2, 4, 8), got {world}")

    sizes = (
        [parse_size(s) for s in args.sizes.split(",") if s.strip()]
        if args.sizes
        else default_sizes(parse_size(args.min_bytes), parse_size(args.max_bytes))
    )
    ops = [o.strip().lower() for o in args.ops.split(",") if o.strip()]
    dtype = DTYPE_MAP[args.dtype]

    results: Dict[str, List[Dict[str, Any]]] = {}
    try:
        for op in ops:
            results[op] = run_op_benchmark(op, sizes, dtype, args, rank, world)

        try:
            if rank == 0:
                meta = {
                    "world_size": world,
                    "gpu": torch.cuda.get_device_name(),
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "dtype": args.dtype,
                    "mode": args.mode,
                    "warmup": args.warmup,
                    "iters": args.iters,
                    "graph_steps": args.graph_steps if args.mode == "graph" else None,
                    "order": ["pcie", "nccl"] if args.pcie_first else ["nccl", "pcie"],
                    "timing": (
                        "host perf_counter_ns around one call through current-stream completion"
                        if args.mode == "eager"
                        else "CUDA events around one graph replay divided by calls per graph"
                    ),
                    "distribution": args.distribution,
                }
                md = format_markdown(results, meta)
                print("\n" + md, flush=True)
                if args.output_md:
                    args.output_md.write_text(md, encoding="utf-8")
                if args.output_json:
                    args.output_json.write_text(
                        json.dumps({"meta": meta, "results": results}, indent=2),
                        encoding="utf-8",
                    )
                if args.output_svg:
                    write_svg_plot(results, meta, args.output_svg)
        finally:
            # Also rendezvous on a rank-zero output error before tearing down NCCL.
            dist.barrier(device_ids=[local_rank])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
