"""Compare tilelang-asc PR #42 MHA with ops-transformer flash_attn on Ascend 950."""

import argparse
import json
import math
import statistics
from importlib import import_module
from pathlib import Path
import sys


CASES = (
    (128, 128), (1024, 1024), (4096, 4096), (7168, 7168),
    (8192, 16384), (32768, 32768), (65536, 65536),
    (4097, 4096), (4097, 256),
)
DIM = 128


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tilelang-asc", type=Path, required=True,
                        help="Path to the tilelang-asc PR #42 checkout")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--shape", type=int, nargs=2, action="append", metavar=("Q", "KV"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--baseline", default="cann_ops_transformer",
                        choices=("cann_ops_transformer", "cann_ops_transformer_custom"))
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.warmup < 0 or args.repeat < 1:
        parser.error("--warmup must be nonnegative and --repeat must be positive")
    checkout = args.tilelang_asc.resolve()
    example_dir = checkout / "examples" / "ascend" / "flash_attention"
    if not (example_dir / "core_mha.py").is_file():
        parser.error("--tilelang-asc must point to a checkout containing PR #42")
    sys.path.insert(0, str(checkout))
    sys.path.insert(0, str(example_dir))
    shapes = args.shape or CASES
    if any(tuple(shape) not in CASES for shape in shapes):
        parser.error(f"--shape must select a PR manifest case: {CASES}")

    import torch
    import torch_npu  # Registers the NPU backend.

    if not torch.npu.is_available():
        parser.exit(1, "An accessible Ascend 950 NPU is required.\n")
    torch.npu.set_device(args.device)
    device = torch.device("npu", args.device)

    import tilelang
    from tilelang.profiler import do_bench
    import example_mha

    baseline = import_module(f"{args.baseline}.ops")
    print(json.dumps({
        "device": torch.npu.get_device_name(args.device),
        "torch": torch.__version__, "torch_npu": torch_npu.__version__,
        "tilelang": getattr(tilelang, "__version__", None),
        "baseline": args.baseline, "baseline_module": baseline.__file__,
        "tilelang_path": tilelang.__file__, "example_path": example_mha.__file__,
        "timer": "msprof_detail", "rounds": args.rounds,
        "pr42_warmup_repeat": [args.warmup, args.repeat], "ascendc_warmup_repeat": [args.warmup, args.repeat],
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

    dynamic_mha = example_mha.compile_mha()
    layout = {"layout_q": "BSND", "layout_kv": "BSND", "layout_out": "BSND"}
    with torch.no_grad():
        for q_len, kv_len in shapes:
            dynamic = q_len % 128 != 0
            mha = dynamic_mha if dynamic else example_mha.compile_mha(q_len, kv_len)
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

            def pr42_fn():
                return mha(q, k, v)

            def ascendc_fn():
                return baseline.flash_attn(
                    q4, k4, v4, metadata=metadata, softmax_scale=DIM**-0.5,
                    mask_mode=0, max_seqlen_q=q_len, max_seqlen_kv=kv_len,
                    return_softmax_lse=False, **layout,
                )

            pr42_fn()
            ascendc_fn()
            torch.npu.synchronize()
            timings = {"pr42": [], "ascendc": []}
            targets = (("pr42", pr42_fn, args.warmup, args.repeat), ("ascendc", ascendc_fn, args.warmup, args.repeat))
            for round_index in range(args.rounds):
                order = targets if round_index % 2 == 0 else reversed(targets)
                for name, fn, warmup, repeat in order:
                    timings[name].append(bench_us(fn, warmup, repeat))

            pr42_us = statistics.median(timings["pr42"])
            ascendc_us = statistics.median(timings["ascendc"])
            print(json.dumps({
                "q_len": q_len, "kv_len": kv_len, "samples_us": timings,
                "mode": "dynamic" if dynamic else "static",
                "pr42_us": pr42_us, "ascendc_us": ascendc_us,
                "speedup_ascendc_over_pr42": ascendc_us / pr42_us,
            }), flush=True)


if __name__ == "__main__":
    main()
