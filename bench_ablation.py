"""Pairwise Ascend MHA ablations. Run on an Ascend NPU with CANN loaded."""

import argparse
import importlib.util
import statistics
import subprocess
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401
from tilelang.profiler import do_bench

from example_mha import compile_mha

ROOT = Path(__file__).resolve().parent
BASE = "49a51226eb4068d5c0bf205cee886d2a7dcf0b05"
SOURCE_DIR = "examples/ascend/flash_attention"
CASES = {
    "baseline": (4096, 4096),
    "score-layout": (7168, 7168),
    "q-resident": (7168, 7168),
    "four-chains": (7168, 7168),
    "scale-after-max": (7168, 7168),
    "compact-nz": (7168, 7168),
    "unit-flags": (7168, 7168),
    "two-stages": (7168, 7168),
    "buffer-versions": (7168, 7168),
    "balanced": (4096, 4096),
    "direct-dispatch": (7168, 7168),
    "fixed-slots": (32768, 32768),
    "two-owner-merge": (32768, 32768),
}


def replace(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError(f"Expected {count} occurrences of {old!r}")
    return source.replace(old, new)


def load_module(directory, name, source):
    path = directory / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: module}):
        spec.loader.exec_module(module)
    return module


def meniscate_ablation_sources(mode, core, example):
    """Revert one scheduling choice on the pinned Meniscate implementation."""
    if mode == "meniscate-no-q-resident":
        core = replace(
            core,
            "        T.copy(K_shared, k_l0a)\n",
            "        T.copy(K_shared, k_l0a)\n        T.copy(Q_shared, q_l0b)\n",
        )
        core = replace(core, "                    if query_lanes:\n                        T.copy(Q_shared, qk_b_l0)\n\n", "")
    elif mode == "meniscate-three-stages-buffers":
        core = replace(core, "    kv_versions = 2 if query_lanes else 3", "    kv_versions = 3")
        example = replace(example, "tiling=FwdTiling(num_stages=2)", "tiling=FwdTiling(num_stages=3)", count=2)
    elif mode == "meniscate-no-fixed-slots":
        core = replace(
            core,
            "    if split_kv:\n"
            "        PARTIAL_SLOTS = T.ceildiv(T.ceildiv(TOTAL_TASKS, NUM_BLOCKS), NUM_KV_BLOCKS) + 1\n",
            "",
        )
        core = replace(core, "                tile_count = PARTIAL_SLOTS",
                       "                tile_count = T.ceildiv(flat_end, NUM_KV_BLOCKS) - first_tile")
        start = core.index("                if not split_kv or kv_begin < kv_end:\n")
        end = core.index("\n    if split_kv:\n", start)
        lines = core[start:end].splitlines(keepends=True)
        core = core[:start] + "".join(line[4:] if line.strip() else line for line in lines[1:]) + core[end:]
    elif mode == "meniscate-no-unit-flags":
        core = replace(core, ", unit_flag_ctrl=3", "", count=4)
    elif mode == "meniscate-no-static-direct":
        example = replace(
            example,
            "        even_static_grid = q_len is not None and q_tiles % cores == 0\n"
            "        launch_cores = cores if split or even_static_grid else None",
            "        launch_cores = cores if split else None",
        )
    else:
        raise ValueError(mode)
    return core, example


def baseline_source(directory):
    subprocess.run(["git", "init", "-q", str(directory)], check=True)
    subprocess.run(
        ["git", "-C", str(directory), "fetch", "-q", "--depth=1",
         "https://github.com/dangyw18/tilelang.git", BASE],
        check=True,
    )
    return subprocess.check_output(
        ["git", "-C", str(directory), "show", f"FETCH_HEAD:{SOURCE_DIR}/core.py"],
        encoding="utf-8",
    )


def variant_source(name, source):
    change = partial(replace, source)
    if name == "q-resident":
        source = change("                    T.copy(Q_shared, qk_b_l0)\n", "")
        source = replace(source, "        kv,\n        K,", "        kv,\n        Q_shared,\n        K,")
        source = replace(source, "        T.copy(K_shared, k_l0a)\n",
                         "        T.copy(K_shared, k_l0a)\n        T.copy(Q_shared, q_l0b)\n")
        return replace(source, "                            kv_begin + kv,\n",
                       "                            kv_begin + kv,\n                            Q_shared,\n")
    if name == "four-chains":
        for old, new, count in (
            ("S.alloc_local((4,), accum_dtype)", "S.alloc_local((1,), accum_dtype)", 2),
            ("T.unroll(4, explicit=True)", "T.unroll(1, explicit=True)", 4),
            ("range(0, BC, 4)", "range(0, BC)", 2),
            ("            maximum01 = S.vmax(maximum[0], maximum[1], mask)\n"
             "            maximum23 = S.vmax(maximum[2], maximum[3], mask)\n", "", 1),
            ("S.vmax(maximum01, maximum23, mask)", "maximum[0]", 1),
            ("            sum01 = S.vadd(sums[0], sums[1], mask)\n"
             "            sum23 = S.vadd(sums[2], sums[3], mask)\n"
             "            block_sum = S.vadd(sum01, sum23, mask)", "            block_sum = sums[0]", 1),
        ):
            source = replace(source, old, new, count)
        return source
    if name == "scale-after-max":
        source = change('score = S.vld(S_ub[j + i, 0], "NORM")',
                        'score = S.vmuls(S.vld(S_ub[j + i, 0], "NORM"), T.float32(scale), mask)')
        return replace(source, "S.vmuls(S.vmax(maximum01, maximum23, mask), T.float32(scale), mask)",
                       "S.vmax(maximum01, maximum23, mask)")
    if name == "unit-flags":
        return change(", unit_flag_ctrl=3", "", 4)
    if name == "buffer-versions":
        for buffer in ("K_shared", "V_shared", "S_ub"):
            source = replace(source, f"{buffer}: 2,", f"{buffer}: 3,")
        return source
    if name == "fixed-slots":
        source = change("    if split_kv:\n        PARTIAL_SLOTS = T.ceildiv(T.ceildiv(TOTAL_TASKS, NUM_BLOCKS), NUM_KV_BLOCKS) + 1\n", "")
        return replace(source, "                tile_count = PARTIAL_SLOTS",
                       "                tile_count = T.ceildiv(flat_end, NUM_KV_BLOCKS) - first_tile")
    if name == "compact-nz":
        start = source.index("                    cast =")
        end = source.index("            sum01", start)
        source = (source[:start] +
                  '                    S.vsts(P_nz_ub[j + i, 0], S.vcvt(probability, dtype, mask), mask, "PK_B32")\n' +
                  source[end:])
        for old, new in (
            ('            packed_mask = S.pset(16, "PAT_VL64")\n', ""),
            ('            probability_ptr = S.make_ubuf_ptr(T.access_ptr(P_nz_ub[0, 0], "w", BC + 1, ROWS), "bfloat16")\n', ""),
            ("            T.annotate_layout({P_nz_ub: make_ascend_compact_nz_layout(P_nz_ub)})\n", ""),
            ("T.alloc_shared((BC + 1, ROWS), dtype)", "T.alloc_shared((BC, ROWS), dtype)"),
            ("V_shared = T.alloc_l1((BC, D), dtype)", "V_shared = T.alloc_l1((D, BC), dtype)"),
            ("pv_a_l0 = T.alloc_l0a((BC, BR), dtype)", "pv_a_l0 = T.alloc_l0a((BR, BC), dtype)"),
            ("pv_b_l0 = T.alloc_l0b((BC, D), dtype)", "pv_b_l0 = T.alloc_l0b((D, BC), dtype)"),
            ("T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared)",
             "T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared, transpose=True)"),
            ("T.copy(P_shared, pv_a_l0)", "T.copy(P_shared, pv_a_l0, transpose=True)"),
            ("pv_acc_l0c, transpose_A=True", "pv_acc_l0c, transpose_B=True"),
        ):
            source = replace(source, old, new)
        return source
    raise ValueError(name)


def balance_only_source(baseline):
    """Add balanced ownership to the original forward-with-LSE kernel."""
    source = replace(baseline, "    return_lse=False,\n", "    return_lse=False,\n    split_kv=False,\n")
    source = replace(source, '        assert isinstance(q_len, int), "Explicit num_blocks requires a static q_len."\n', "")
    source = replace(
        source,
        '        assert NUM_M_TILES % NUM_BLOCKS == 0, "M tiles must divide evenly across cores."',
        '        if not split_kv:\n'
        '            assert isinstance(q_len, int), "Explicit num_blocks requires a static q_len."\n'
        '            assert NUM_M_TILES % NUM_BLOCKS == 0, "M tiles must divide evenly across cores."',
    )
    source = replace(source, "    if not return_lse:", "    if not return_lse and not split_kv:")
    start = source.index("    @T.prim_func\n    def main_with_lse(")
    body = source[start:]
    body = replace(body, "T.Buffer((q_len, D), out_dtype)", "T.Buffer((output_rows, D), out_dtype)")
    body = replace(body, "T.Buffer((q_len,), accum_dtype)", "T.Buffer((output_rows,), accum_dtype)")
    body = replace(
        body,
        "            for local_mt in T.serial(M_TILES_PER_BLOCK):\n"
        "                mt = bx * M_TILES_PER_BLOCK + local_mt",
        "            if split_kv:\n"
        "                flat_begin = bx * total_tasks // NUM_BLOCKS\n"
        "                flat_end = (bx + 1) * total_tasks // NUM_BLOCKS\n"
        "                first_tile = flat_begin // NUM_KV_BLOCKS\n"
        "                tile_count = T.ceildiv(flat_end, NUM_KV_BLOCKS) - first_tile\n"
        "            else:\n"
        "                first_tile = bx * M_TILES_PER_BLOCK\n"
        "                tile_count = M_TILES_PER_BLOCK\n"
        "\n"
        "            for local_mt in T.serial(tile_count):\n"
        "                mt = first_tile + local_mt\n"
        "                if split_kv:\n"
        "                    kv_begin = T.max(flat_begin - mt * NUM_KV_BLOCKS, 0)\n"
        "                    kv_end = T.min(flat_end - mt * NUM_KV_BLOCKS, NUM_KV_BLOCKS)\n"
        "                else:\n"
        "                    kv_begin = 0\n"
        "                    kv_end = NUM_KV_BLOCKS",
    )
    body = replace(body, "                    NUM_KV_BLOCKS,", "                    kv_end - kv_begin,")
    body = replace(body, "                        kv,\n", "                        kv_begin + kv,\n")
    body = replace(
        body, "                store_lse(mt,",
        "                out_tile = mt + bx if split_kv else mt\n                store_lse(out_tile,",
    )
    body = replace(body, "finalize_cast(mt,", "finalize_cast(out_tile,")
    body = replace(body, "finalize_fp32(mt,", "finalize_fp32(out_tile,")
    return (
        source[:start]
        + "    total_tasks = NUM_M_TILES * NUM_KV_BLOCKS\n"
        + "    output_rows = (NUM_M_TILES + NUM_BLOCKS - 1) * BR if split_kv else q_len\n\n"
        + body
    )


def balance_nz_pv_source(source):
    """Preserve the original NZ write and move V to L1 without transposing it."""
    for old, new in (
        ("V_shared = T.alloc_l1((D, BC), dtype)", "V_shared = T.alloc_l1((BC, D), dtype)"),
        ("pv_b_l0 = T.alloc_l0b((D, BC), dtype)", "pv_b_l0 = T.alloc_l0b((BC, D), dtype)"),
        ("V_shared[0:D, 0:BC], transpose=True)", "V_shared[0:BC, 0:D])"),
        ("T.copy(V_shared[0:D, 0:BC], pv_b_l0)", "T.copy(V_shared[0:BC, 0:D], pv_b_l0)"),
        ("pv_acc_l0c, transpose_B=True, clear_accum=True", "pv_acc_l0c, transpose_B=False, clear_accum=True"),
    ):
        source = replace(source, old, new, count=2)
    return source


def balance_score_layout_source(source, optimized):
    """Use the transposed math path with the baseline launch and buffering."""
    start = optimized.index("    @T.macro\n    def kv_query_lanes(")
    end = optimized.index("    @T.macro\n    def init_m_l(", start)
    query_path = replace(optimized[start:end], ", unit_flag_ctrl=3", "", count=4)
    query_path = replace(query_path, "        kv,\n", "        kv,\n        Q_shared,\n")
    query_path = replace(query_path, "        T.copy(K_shared, k_l0a)\n",
                         "        T.copy(K_shared, k_l0a)\n        T.copy(Q_shared, q_l0b)\n")

    start = source.index("    @T.macro\n    def kv_auto(")
    body = source.index("        qk(kv,", start)
    end = source.index("    @T.macro\n    def kv_manual(", body)
    source = (
        source[:start] + query_path + source[start:body]
        + "        kv_query_lanes(\n"
        "            kv, Q_shared, K, V, K_shared, V_shared, P_shared,\n"
        "            qk_a_l0, qk_b_l0, pv_a_l0, pv_b_l0, qk_acc_l0c, pv_acc_l0c,\n"
        "            S_ub, P_nz_ub, O_tmp_ub, O_ub, m_ub, l_ub, alpha_ub,\n"
        "        )\n\n"
        + source[end:]
    )
    for old, new in (
        ("V_shared = T.alloc_l1((D, BC), dtype)", "V_shared = T.alloc_l1((BC, D), dtype)"),
        ("P_shared = T.alloc_l1((BR, BC), dtype)", "P_shared = T.alloc_l1((BC, BR), dtype)"),
        ("qk_a_l0 = T.alloc_l0a((BR, D), dtype)", "qk_a_l0 = T.alloc_l0a((BC, D), dtype)"),
        ("qk_b_l0 = T.alloc_l0b((BC, D), dtype)", "qk_b_l0 = T.alloc_l0b((BR, D), dtype)"),
        ("pv_a_l0 = T.alloc_l0a((BR, BC), dtype)", "pv_a_l0 = T.alloc_l0a((BC, BR), dtype)"),
        ("pv_b_l0 = T.alloc_l0b((D, BC), dtype)", "pv_b_l0 = T.alloc_l0b((BC, D), dtype)"),
        ("qk_acc_l0c = T.alloc_l0c((BR, BC), accum_dtype)", "qk_acc_l0c = T.alloc_l0c((BC, BR), accum_dtype)"),
        ("S_ub = T.alloc_shared((ROWS, BC), accum_dtype)", "S_ub = T.alloc_shared((BC, ROWS), accum_dtype)"),
        ("P_nz_ub = T.alloc_shared((ROWS + 1, BC), dtype)", "P_nz_ub = T.alloc_shared((BC + 1, ROWS), dtype)"),
    ):
        source = replace(source, old, new, count=2)
    return source


def reference_kernel(name, directory, q_len, kv_len, cores, base):
    if name in ("baseline", "score-layout"):
        source = base
        num_blocks = None
        if name == "score-layout":
            # Match the current direct launch, stage count and Q residency.
            num_blocks = min(cores, q_len // 128)
            source = replace(source, "        T.copy(Q_shared[0:BR, 0:D], qk_a_l0)\n        T.copy(K_shared", "        T.copy(K_shared")
            q_copy = "                    T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])\n"
            source = replace(source, q_copy, q_copy + "                    T.copy(Q_shared, qk_a_l0)\n")
            for buffer in ("K_shared", "V_shared", "S_ub"):
                source = replace(source, f"{buffer}: 3,", f"{buffer}: 2,", 2)
        core = load_module(directory, "baseline_core", source)
        tiling = core.FwdTiling(num_stages=2 if name == "score-layout" else 3)
        program = core.flash_attention_fwd(q_len, kv_len, out_dtype="float32", num_blocks=num_blocks, tiling=tiling)
        return tilelang.compile(program, out_idx=-1,
                                pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
    if name == "two-stages":
        return compile_mha(q_len, kv_len, num_stages=3)

    launcher = (ROOT / "example_mha.py").read_text(encoding="utf-8")
    source = (ROOT / "core.py").read_text(encoding="utf-8")
    balanced_baseline = name in (
        "balance-only", "balance-nz-pv", "balance-two-stages", "balance-two-buffers",
        "balance-q-resident", "balance-score-layout", "balance-kqt",
    )
    if balanced_baseline:
        optimized = source
        source = balance_only_source(base)
        if name == "balance-nz-pv":
            source = balance_nz_pv_source(source)
        elif name in ("balance-score-layout", "balance-kqt"):
            source = balance_score_layout_source(source, optimized)
        elif name == "balance-two-buffers":
            for buffer in ("K_shared", "V_shared", "S_ub"):
                source = replace(source, f"{buffer}: 3,", f"{buffer}: 2,", count=2)
        elif name == "balance-q-resident":
            q_copy = "T.copy(Q_shared[0:BR, 0:D], qk_a_l0)"
            source = replace(
                source,
                f"\n        {q_copy}\n        T.copy(K_shared",
                "\n        T.copy(K_shared",
            )
            q_load = "T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])"
            for indent in (" " * 20, " " * 16):
                load = f"\n{indent}{q_load}\n"
                source = replace(source, load, load + f"{indent}{q_copy}\n")
        launcher = replace(launcher, "launch_cores = cores if split or q_tiles >= cores else None",
                           "launch_cores = cores if split else None")
    elif name == "balanced":
        launcher = replace(launcher, "launch_cores = cores if split or q_tiles >= cores else None", "launch_cores = None")
        launcher = replace(launcher, "split = q_tiles > cores and (Q.shape[0] % 128 != 0 or q_tiles % cores != 0)", "split = False")
    elif name == "direct-dispatch":
        launcher = replace(launcher, "split = q_tiles > cores and (Q.shape[0] % 128 != 0 or q_tiles % cores != 0)", "split = True")
    elif name == "two-owner-merge":
        # Match PR #1's fixed two-read strategy. Read the first slot twice
        # for a one-owner tile, so its LSE weighting leaves the output intact.
        start = launcher.index("            if first != last:")
        end = launcher.index("            T.copy(accum, O[", start)
        body = launcher[start:end].splitlines(keepends=True)
        body[1] = "                step = (mt + last) * tile + bx % 2 * rows\n"
        launcher = launcher[:start] + "".join(line[4:] for line in body[1:]) + launcher[end:]
    else:
        source = variant_source(name, source)

    core = load_module(directory, "ablation_core_" + name.replace("-", "_"), source)
    with patch.dict(sys.modules, {"core": core}):
        example = load_module(directory, "ablation_example_" + name.replace("-", "_"), launcher)
    num_stages = 3 if name in ("balance-only", "balance-nz-pv", "balance-kqt") else 2
    return example.compile_mha(q_len, kv_len, num_stages=num_stages)


def bench_us(run):
    return float(do_bench(run, backend="msprof", device=torch.device("npu"),
                          _n_warmup=2, _n_repeat=5, early_stop_baseline=None)) * 1000


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    device = torch.device("npu", torch.npu.current_device())
    cores = torch.npu.get_device_properties(device.index).cube_core_num
    if cores != 28:
        parser.error(f"The default cases isolate the intended paths on 28 AIC, found {cores}")

    with TemporaryDirectory() as scratch:
        directory = Path(scratch)
        base = baseline_source(directory) if {"baseline", "score-layout"}.intersection(args.only) else None
        for name in args.only:
            q_len, kv_len = CASES[name]
            print(f"[ablation] {name} q={q_len} kv={kv_len}", flush=True)
            generator = torch.Generator(device="cpu").manual_seed(20260808)
            inputs = tuple((torch.randn(n, 128, generator=generator) * 0.1).to(torch.bfloat16).to(device)
                           for n in (q_len, kv_len, kv_len))
            current = partial(compile_mha(q_len, kv_len), *inputs)
            control = partial(reference_kernel(name, directory, q_len, kv_len, cores, base), *inputs)
            expected, actual = current(), control()
            torch.npu.synchronize()
            assert actual.shape == expected.shape and actual.dtype == expected.dtype
            relative = (actual - expected).abs().max().item() / max(expected.abs().max().item(), 1e-30)
            assert relative < 0.05, f"{name}: control and current disagree, rel={relative}"
            timings = {"current": [], "control": []}
            pair = (("current", current), ("control", control))
            for r in range(args.rounds):
                for label, run in (pair if r % 2 == 0 else reversed(pair)):
                    timings[label].append(bench_us(run))
            optimized, reference = (statistics.median(timings[label]) for label in ("current", "control"))
            print(f"[result] {name} q={q_len} kv={kv_len} current={optimized:.3f} us "
                  f"control={reference:.3f} us speedup={reference / optimized:.4f}x rel={relative:.6g}", flush=True)


if __name__ == "__main__":
    main()
