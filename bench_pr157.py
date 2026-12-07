"""Compare PR #157 DenseMHAFwdOp with ops-transformer flash_attn on Ascend 950."""

import argparse
import csv
import json
import math
import shutil
import statistics
import struct
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from unittest.mock import patch


CASES = (
    (128, 128), (1024, 1024), (4096, 4096), (7168, 7168),
    (8192, 16384), (32768, 32768), (65536, 65536),
    (4097, 4096), (4097, 256),
)
DIM = 128


def export_kernel_calls(trace, destination, repeat):
    """Decode one named kernel launch per repeat from CANN FFTS AIC records."""
    names_by_hash = {}
    for path in trace.rglob("*hash_dic.slice_*"):
        if path.name.endswith((".done", ".complete")):
            continue
        for line in path.read_text(errors="replace").splitlines():
            key, _, name = line.partition(":")
            if key.lstrip("-").isdigit():
                names_by_hash[int(key) & ((1 << 64) - 1)] = name.strip()

    names_by_task = {}
    for path in trace.rglob("*task_track.slice_*"):
        if path.name.endswith((".done", ".complete")):
            continue
        for record in struct.iter_unpack("<8q", path.read_bytes()):
            name = names_by_hash.get(record[5] & ((1 << 64) - 1))
            if name:
                names_by_task[(record[3] >> 32) & 0xFFFF] = name

    calls = defaultdict(set)
    for path in trace.rglob("ffts_profile*"):
        if path.name.endswith((".done", ".complete")):
            continue
        for record in struct.iter_unpack("<16q", path.read_bytes()):
            if not record[1] or record[2] >= 1 << 31:
                continue
            task = (record[0] >> 32) & 0xFFFF
            name = names_by_task.get(task, "<unknown>")
            if "_tilelang_profiler_cache_flush_kernel" in name:
                continue
            start, end = record[14:16]
            if start <= 0 or end <= start:
                raise ValueError(f"Invalid AIC timestamps for task {task}")
            calls[name].add((start, end, task))

    if len(calls) != 1 or "<unknown>" in calls:
        raise ValueError(f"Expected one named kernel. Counts: {[(k, len(v)) for k, v in calls.items()]}")
    name, intervals = next(iter(calls.items()))
    if len(intervals) != repeat or len({task for _, _, task in intervals}) != repeat:
        raise ValueError(f"Expected {repeat} distinct launches of {name}, got {len(intervals)} AIC intervals")
    ordered = sorted(intervals)
    origin = ordered[0][0]
    durations = []
    with destination.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("sample", "task_id", "start_offset_us", "duration_us", "kernel"))
        for sample, (start, end, task) in enumerate(ordered, 1):
            duration = (end - start) / 1000
            durations.append(duration)
            writer.writerow((sample, task, (start - origin) / 1000, duration, name))
    return durations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--mha-repeat", type=int, default=500)
    parser.add_argument("--ascendc-repeat", type=int, default=5)
    parser.add_argument("--trace-dir", type=Path, help="Save raw traces and per-launch CSV for the 64K case")
    parser.add_argument("--trace-target", choices=("tileops", "ascendc"), default="tileops")
    parser.add_argument("--shape", type=int, nargs=2, action="append", metavar=("Q", "KV"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--baseline", default="cann_ops_transformer",
                        choices=("cann_ops_transformer", "cann_ops_transformer_custom"))
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.mha_repeat < 1:
        parser.error("--mha-repeat must be positive")
    if args.ascendc_repeat < 1:
        parser.error("--ascendc-repeat must be positive")
    shapes = args.shape or CASES
    if any(tuple(shape) not in CASES for shape in shapes):
        parser.error(f"--shape must select a PR manifest case: {CASES}")
    if args.trace_dir is not None:
        if [tuple(shape) for shape in shapes] != [(65536, 65536)]:
            parser.error("--trace-dir requires exactly --shape 65536 65536")
        args.trace_dir.mkdir(parents=True, exist_ok=False)

    import torch
    import torch_npu  # Registers the NPU backend.

    if not torch.npu.is_available():
        parser.exit(1, "An accessible Ascend 950 NPU is required.\n")
    torch.npu.set_device(args.device)
    device = torch.device("npu", args.device)

    import tilelang
    from tilelang.profiler import do_bench
    from tileops.attention import DenseMHAFwdOp

    baseline = import_module(f"{args.baseline}.ops")
    print(json.dumps({
        "device": torch.npu.get_device_name(args.device),
        "torch": torch.__version__, "torch_npu": torch_npu.__version__,
        "tilelang": getattr(tilelang, "__version__", None),
        "baseline": args.baseline, "baseline_module": baseline.__file__,
        "timer": "msprof_detail", "rounds": args.rounds,
        "tileops_warmup_repeat": [30, args.mha_repeat],
        "ascendc_warmup_repeat": [2, args.ascendc_repeat],
    }), flush=True)

    def bench_us(fn, warmup, repeat):
        profile = do_bench(
            fn, _n_warmup=warmup, _n_repeat=repeat, backend="msprof_detail",
            device=device, early_stop_baseline=None,
        )
        value = float(profile.dur_ns) / 1000
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid profiler duration: {value}")
        return value

    def trace_kernel(fn, warmup, repeat, round_index):
        raw_path = args.trace_dir / f"round-{round_index + 1:02d}-raw"
        csv_path = args.trace_dir / f"round-{round_index + 1:02d}.csv"
        remove_tree = shutil.rmtree

        def save_profiler_trace(path, *args, **kwargs):
            directory = Path(path)
            if directory.name.startswith("tilelang_prof_") and any(directory.rglob("ffts_profile*")):
                shutil.copytree(directory, raw_path)
            return remove_tree(path, *args, **kwargs)

        # Preserve the same do_bench session before TileLang deletes its temporary trace.
        with patch.object(shutil, "rmtree", save_profiler_trace):
            value = bench_us(fn, warmup, repeat)
        if not raw_path.is_dir():
            raise RuntimeError("TileLang did not expose a tilelang_prof_ raw trace during cleanup")
        durations = export_kernel_calls(raw_path, csv_path, repeat)
        print(json.dumps({
            "round": round_index + 1, "trace_target": args.trace_target,
            "samples_csv": str(csv_path), "launches": len(durations),
            "csv_mean_us": statistics.mean(durations), "profiler_mean_us": value,
            "mean_us_per_50": [statistics.mean(durations[i:i + 50])
                               for i in range(0, len(durations), 50)],
        }), flush=True)
        return value

    op = DenseMHAFwdOp()
    layout = {"layout_q": "BSND", "layout_kv": "BSND", "layout_out": "BSND"}
    with torch.no_grad():
        for q_len, kv_len in shapes:
            generator = torch.Generator(device="cpu").manual_seed(20260808)
            q, k, v = (
                (torch.randn(length, DIM, generator=generator) * 0.1)
                .to(torch.bfloat16).to(device)
                for length in (q_len, kv_len, kv_len)
            )
            q4, k4, v4 = (x.view(1, x.shape[0], 1, DIM) for x in (q, k, v))
            metadata = baseline.flash_attn_metadata(
                num_heads_q=1, num_heads_kv=1, head_dim=DIM, head_dim_v=DIM,
                batch_size=1, max_seqlen_q=q_len, max_seqlen_kv=kv_len,
                mask_mode=0, win_left=-1, win_right=-1, **layout,
            )

            def tileops_fn():
                return op(q, k, v)

            def ascendc_fn():
                return baseline.flash_attn(
                    q4, k4, v4, metadata=metadata, softmax_scale=DIM**-0.5,
                    mask_mode=0, max_seqlen_q=q_len, max_seqlen_kv=kv_len,
                    return_softmax_lse=False, **layout,
                )

            actual = tileops_fn()
            expected, _ = ascendc_fn()
            torch.npu.synchronize()
            assert actual.dtype == torch.float32
            assert expected.dtype == torch.bfloat16
            torch.testing.assert_close(
                actual, expected[0, :, 0, :].float(), atol=5e-3, rtol=5e-3,
            )

            timings = {"tileops": [], "ascendc": []}
            targets = (("tileops", tileops_fn, 30, args.mha_repeat),
                       ("ascendc", ascendc_fn, 2, args.ascendc_repeat))
            for round_index in range(args.rounds):
                order = targets if round_index % 2 == 0 else reversed(targets)
                for name, fn, warmup, repeat in order:
                    if args.trace_dir is not None and name == args.trace_target:
                        elapsed = trace_kernel(fn, warmup, repeat, round_index)
                    else:
                        elapsed = bench_us(fn, warmup, repeat)
                    timings[name].append(elapsed)

            tileops_us = statistics.median(timings["tileops"])
            ascendc_us = statistics.median(timings["ascendc"])
            print(json.dumps({
                "q_len": q_len, "kv_len": kv_len, "samples_us": timings,
                "tileops_us": tileops_us, "ascendc_us": ascendc_us,
                "speedup_ascendc_over_tileops": ascendc_us / tileops_us,
            }), flush=True)


if __name__ == "__main__":
    main()
