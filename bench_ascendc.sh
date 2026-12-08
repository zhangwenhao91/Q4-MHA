#!/usr/bin/env bash
# Requires an Ascend 950 environment with TileLang, torch_npu, msprof and ops-transformer.
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ref=896bb5f9502c9b73ee95ab626ae28eba057b6b3d
scratch="$(mktemp -d)"
trap 'rm -rf -- "$scratch"' EXIT

if [[ "${MHA_ACCURACY:-0}" != 1 ]]; then
    git init -q "$scratch"
    git -C "$scratch" fetch --depth=1 https://gitcode.com/leonardzzZ/tilelang-op-tests.git "$ref"
    git -C "$scratch" checkout -q --detach FETCH_HEAD
elif [[ "${MHA_IMPL:-q4}" != meniscate-clean && "${MHA_IMPL:-q4}" != pr2-updated ]]; then
    echo 'MHA_ACCURACY=1 requires MHA_IMPL=meniscate-clean or pr2-updated' >&2
    exit 2
fi

if [[ "${MHA_IMPL:-q4}" == pr1 || "${MHA_IMPL:-q4}" == compare ]]; then
    pr1=7bbe1a4137dacf95b2864560a15f3976a6a22328
    git init -q "$scratch/pr1"
    git -C "$scratch/pr1" fetch -q --depth=1 https://github.com/dangyw18/tilelang.git "$pr1"
    git -C "$scratch/pr1" show FETCH_HEAD:examples/ascend/flash_attention/core.py > "$scratch/pr1/core.py"
    printf 'MHA implementation: PR #1 (%s)\n' "$pr1"
fi

fork_url=https://github.com/zhangwenhao91/tilelang-asc.git
fork_core=core
case "${MHA_IMPL:-q4}" in
    original) fork_revision=49a51226eb4068d5c0bf205cee886d2a7dcf0b05 ;;
    fork-balance-only) fork_revision=425840bb08a5bb37bc429862ec1835ce7c364c9e ;;
    fork-balance-kqt) fork_revision=e6043b56143d7f838636c1144bb3f8018976ff12 ;;
    fork-kqt-two-stages) fork_revision=e0dfce5c7ba35ba30b14a046a4a7b409756257ad ;;
    fork-kqt-q-resident) fork_revision=e90929f9dfec1ce1461175de93d9263629affe04 ;;
    fork-kqt-two-buffers) fork_revision=5c34c17cfbe4943a5d410eae05b078a729f033fe ;;
    fork-kqt-2s2b) fork_revision=6f4093881b9e3fcd6f23293333dcf71fb8945af3 ;;
    fork-kqt-unit-flags) fork_revision=dfbac8d952964cf9790d65f58286960ccbb6fb9f ;;
    fork-kqt-static-direct) fork_revision=6c650018d687fd154cc062fd7748629ade7b5036 ;;
    fork-kqt-short-kv) fork_revision=dc252a40ec0bbb5aa215db004da3c60ab1e65170 ;;
    fork-kqt-fixed-slots) fork_revision=36e3fbca5aa115fd1448a78874447d6807dfc8b3 ;;
    meniscate-clean)
        fork_revision=e848d86d1d6ff5431d25c2c1d169963a957511d6
        fork_core=core_mha
        ;;
    pr2-updated)
        fork_revision=0408adcaf610b637b6275b780f5fd694af1a2b0f
        fork_core=core_mha
        ;;
    meniscate|meniscate-no-q-resident|meniscate-three-stages-buffers|meniscate-no-static-direct|meniscate-no-fixed-slots|meniscate-no-unit-flags)
        fork_url=https://github.com/Meniscate/tilelang.git
        fork_revision=691e8e0f6a2d177abe48d34bf75b5119b09b63cc
        ;;
esac
if [[ -n "${fork_revision:-}" ]]; then
    fork_dir="$scratch/fork-mha"
    git init -q "$fork_dir"
    git -C "$fork_dir" fetch -q --depth=1 "$fork_url" "$fork_revision"
    for file in "$fork_core.py" example_mha.py; do
        git -C "$fork_dir" show "FETCH_HEAD:examples/ascend/flash_attention/$file" > "$fork_dir/$file"
    done
    printf "MHA implementation: %s (%s)\n" "$MHA_IMPL" "$fork_revision"
    case "$MHA_IMPL" in
    fork-kqt-q-resident|fork-kqt-two-buffers|fork-kqt-2s2b|fork-kqt-unit-flags|fork-kqt-static-direct|fork-kqt-short-kv|fork-kqt-fixed-slots)
        control_dir="$scratch/fork-mha-control"
        control_revision=e6043b56143d7f838636c1144bb3f8018976ff12
        mkdir -p "$control_dir"
        git -C "$fork_dir" fetch -q --depth=1 "$fork_url" "$control_revision"
        for file in core.py example_mha.py; do
            git -C "$fork_dir" show "FETCH_HEAD:examples/ascend/flash_attention/$file" > "$control_dir/$file"
        done
        printf 'MHA control: %s\n' "$control_revision"
        ;;
    esac
fi

cd "$scratch"
PERF_ASSERT_FASTER="${PERF_ASSERT_FASTER:-0}" PERF_ROUNDS="${PERF_ROUNDS:-3}" MHA_FA_BASELINE=1 \
    python - "$repo_dir" "$@" <<'PY'
import os
import sys
from functools import lru_cache, partial
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = [sys.argv[1], str(Path("mha").resolve())]


@lru_cache(maxsize=2)
def fork_launcher(folder="fork-mha", ablation=None):
    from bench_ablation import load_module, meniscate_ablation_sources

    directory = Path(folder)
    module_name = (ablation or folder).replace("-", "_")
    core_name = "core_mha" if os.getenv("MHA_IMPL") in ("meniscate-clean", "pr2-updated") else "core"
    core_source = (directory / f"{core_name}.py").read_text(encoding="utf-8")
    example_source = (directory / "example_mha.py").read_text(encoding="utf-8")
    if ablation:
        core_source, example_source = meniscate_ablation_sources(ablation, core_source, example_source)
    core = load_module(directory, module_name + "_core", core_source)
    if os.getenv("MHA_IMPL") == "original":
        import tilelang
        import tilelang.ascend.language as T

        def compile_original(q_len, kv_len, *, num_blocks=None):
            q_dim = T.dynamic("q_len") if q_len is None else q_len
            kv_dim = T.dynamic("kv_len") if kv_len is None else kv_len
            program = core.flash_attention_fwd(
                q_dim, kv_dim, out_dtype="float32", num_blocks=num_blocks,
            )
            return tilelang.compile(
                program, out_idx=-1,
                pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
            )

        return compile_original

    with patch.dict(sys.modules, {core_name: core}):
        example = load_module(directory, module_name + "_example", example_source)
    return example.compile_mha


if os.getenv("MHA_ACCURACY") == "1":
    import check_accuracy

    check_accuracy.compile_mha = fork_launcher()
    check_accuracy.main()
    raise SystemExit(0)

import pytest

from example_mha import compile_mha
import test_mha


def build_optimized_kernel(cfg, q_len, kv_len):
    mode = os.getenv("MHA_IMPL", "q4")
    if mode in ("original", "fork-balance-only", "fork-balance-kqt", "meniscate", "meniscate-clean", "pr2-updated"):
        lengths = (None, None) if cfg.get("dynamic") else (q_len, kv_len)
        return fork_launcher()(*lengths, num_blocks=cfg.get("num_blocks"))

    balance_controls = {
        "balance-nz-pv": "balance-only",
        "balance-two-stages": "balance-only",
        "balance-two-buffers": "balance-two-stages",
        "balance-q-resident": "balance-two-stages",
        "balance-score-layout": "balance-two-stages",
        "balance-kqt": "balance-only",
    }
    fork_controls = {
        "fork-kqt-q-resident": "KQt Q-resident",
        "fork-kqt-two-buffers": "KQt 2-buffer",
        "fork-kqt-2s2b": "KQt 2-stage 2-buffer",
        "fork-kqt-unit-flags": "KQt unit flags",
        "fork-kqt-static-direct": "KQt static direct",
        "fork-kqt-short-kv": "KQt short KV direct",
        "fork-kqt-fixed-slots": "KQt fixed slots",
    }
    meniscate_ablation = mode in (
        "meniscate-no-q-resident", "meniscate-three-stages-buffers", "meniscate-no-static-direct",
        "meniscate-no-fixed-slots", "meniscate-no-unit-flags",
    )
    fork_pair = mode == "fork-kqt-two-stages" or mode in fork_controls or meniscate_ablation
    if not fork_pair and mode not in ("q4", "pr1", "compare", "stages", "balance-only", *balance_controls):
        raise ValueError(f"Unknown MHA_IMPL: {mode}")
    dynamic = cfg.get("dynamic")
    lengths = (None, None) if dynamic else (q_len, kv_len)
    num_blocks = cfg.get("num_blocks")
    if mode == "q4":
        return compile_mha(*lengths, num_blocks=num_blocks)

    if mode == "balance-only" or mode in balance_controls:
        from bench_ablation import baseline_source, reference_kernel

        directory = Path("balance-only-source")
        directory.mkdir(exist_ok=True)
        baseline = baseline_source(directory)
        if mode == "balance-only":
            return reference_kernel(mode, directory, *lengths, None, baseline)
        current_name, reference_name = mode, balance_controls[mode]
        current = reference_kernel(current_name, directory, *lengths, None, baseline)
        reference = reference_kernel(reference_name, directory, *lengths, None, baseline)
    elif meniscate_ablation:
        current = fork_launcher(ablation=mode)(*lengths, num_blocks=num_blocks)
        reference = fork_launcher()(*lengths, num_blocks=num_blocks)
        current_name, reference_name = mode, "Meniscate full"
    elif mode in fork_controls:
        current = fork_launcher()(*lengths, num_blocks=num_blocks)
        reference = fork_launcher("fork-mha-control")(*lengths, num_blocks=num_blocks)
        current_name, reference_name = fork_controls[mode], "KQt"
    elif mode == "fork-kqt-two-stages":
        launcher = fork_launcher()
        current = launcher(*lengths, num_blocks=num_blocks)
        reference = launcher(*lengths, num_blocks=num_blocks, num_stages=3)
        current_name, reference_name = "KQt 2-stage", "KQt 3-stage"
    elif mode == "stages":
        reference = compile_mha(*lengths, num_blocks=num_blocks, num_stages=3)
        current_name, reference_name = "2-stage", "3-stage"
    else:
        from pr1.core import build

        reference = build(*lengths, Path("pr1-kernels") / f"q{q_len}-k{kv_len}")
        if mode == "pr1":
            return reference
        current_name, reference_name = "Q4", "PR #1"

    import statistics
    import torch
    from tilelang.profiler import do_bench

    if not fork_pair and mode not in balance_controls:
        current = compile_mha(*lengths, num_blocks=num_blocks)
    measured = False

    def compare(*inputs):
        nonlocal measured
        if not measured:
            candidates = [(current_name, partial(current, *inputs)), (reference_name, partial(reference, *inputs))]
            samples = {name: [] for name, _ in candidates}
            current_output = candidates[0][1]()
            reference_output = candidates[1][1]()
            torch.npu.synchronize()
            if fork_pair or mode in balance_controls:
                torch.testing.assert_close(current_output, reference_output, rtol=0.05, atol=0.05)
                error = (current_output - reference_output).abs().max().item()
                relative = error / max(reference_output.abs().max().item(), 1e-30)
                assert relative < 0.05, f"{mode} control disagreement: rel={relative}"
                print(f"[accuracy] q{q_len}-k{kv_len}: vs {reference_name} rel={relative:.6g}")
            rounds = max(1, int(os.environ["PERF_ROUNDS"]))
            for index in range(rounds):
                for name, run in candidates[::1 if index % 2 == 0 else -1]:
                    elapsed = do_bench(
                        run, backend="msprof", device=torch.device("npu"),
                        _n_warmup=2, _n_repeat=5, early_stop_baseline=None,
                    )
                    samples[name].append(float(elapsed) * 1000)
                    if meniscate_ablation:
                        print(f"[ablation-round] round={index + 1} {name}={samples[name][-1]:.3f} us")
            current_us = statistics.median(samples[current_name])
            reference_us = statistics.median(samples[reference_name])
            if mode == "stages" or fork_pair or mode in balance_controls:
                print(f"[speedup] {current_name} vs {reference_name}: {reference_us / current_us:.4f}x")
            print(f"[paired] q{q_len}-k{kv_len}: {current_name} {current_us:.3f} us | "
                  f"{reference_name} {reference_us:.3f} us | "
                  f"{current_name} / {reference_name} {current_us / reference_us:.4f}x")
            measured = True
        return current(*inputs)

    return compare


class ProfileStages:
    def __init__(self, profile, source_dir):
        self.profile = profile
        self.source_dir = source_dir

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item):
        import torch
        import tilelang
        from tilelang.profiler import do_bench

        compile_kernel = tilelang.compile
        launches = {}

        def capture_compile(program, *args, **kwargs):
            kernel = compile_kernel(program, *args, **kwargs)
            name = str(program.attrs["global_symbol"])
            if self.source_dir is not None:
                target = self.source_dir / f"{item.callspec.id}-{name}.cpp"
                target.write_text(kernel.get_kernel_source(), encoding="utf-8")
                print(f"[source][{name}] {target}")
            if not self.profile:
                return kernel

            def launch(*inputs):
                result = kernel(*inputs)
                launches.setdefault(name, partial(kernel, *inputs))
                return result

            launch.get_kernel_source = kernel.get_kernel_source
            return launch

        with patch.object(tilelang, "compile", capture_compile):
            result = yield
        for name, launch in launches.items():
            elapsed = do_bench(
                launch, backend="msprof", device=torch.device("npu"),
                _n_warmup=2, _n_repeat=5, early_stop_baseline=None,
            )
            print(f"[stage][{name}] {item.name}: {float(elapsed) * 1000:.3f} us")
        return result


class RequireMeasurements:
    def pytest_sessionfinish(self, session, exitstatus):
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if exitstatus == pytest.ExitCode.OK and reporter.stats.get("skipped"):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


test_mha.build_mha_kernel = build_optimized_kernel
short_kv = os.getenv("MHA_IMPL") == "fork-kqt-short-kv"
dynamic_long = os.getenv("MHA_DYNAMIC_LONG") == "1"
if short_kv or dynamic_long:
    from bench_ablation import replace

    test_file = Path("mha/test_mha_baseline.py")
    marker = '@pytest.mark.parametrize("cfg", BASELINE_CASES'
    extra = ""
    if short_kv:
        extra += (
            "BASELINE_CASES.extend([dict(q_len=4097, kv_len=128, dynamic=True), "
            "dict(q_len=4097, kv_len=256, dynamic=True)])\n"
        )
    if dynamic_long:
        extra += (
            "for case in BASELINE_CASES:\n"
            "    if case['q_len'] == case['kv_len'] and case['q_len'] in (32768, 65536):\n"
            "        case['dynamic'] = True\n"
        )
    source = test_file.read_text(encoding="utf-8")
    test_file.write_text(replace(source, marker, extra + "\n" + marker), encoding="utf-8")

plugins = [RequireMeasurements()]
profile = os.getenv("PROFILE_STAGES") == "1"
source_dir = os.getenv("KERNEL_SOURCE_DIR")
if source_dir:
    source_dir = (Path(sys.argv[1]) / source_dir).resolve()
    source_dir.mkdir(parents=True, exist_ok=True)
if profile or source_dir:
    plugins.append(ProfileStages(profile, source_dir))
raise SystemExit(pytest.main(
    ["--noconftest", "-v", "-s", "-rs", "mha/test_mha_baseline.py", *sys.argv[2:]],
    plugins=plugins,
))
PY
