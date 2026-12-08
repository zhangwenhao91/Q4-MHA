"""Standalone PR #157 MHA vs AscendC FlashAttention on Ascend 950."""

# Kernel and launcher from yyttt6/TileOPs at 45c80eb49ac775adc40d93107dd36e97f885092d.
# MIT License
#
# Copyright (c) Tile-AI.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE

import argparse
import json
import math
import statistics
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache, partial
from importlib import import_module
from pathlib import Path

import torch
import torch_npu  # Registers the NPU backend before TileLang is loaded.

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout


@dataclass(frozen=True)
class FwdTiling:
    block_q: int = 128
    block_kv: int = 128
    num_stages: int = 2


def flash_attention_fwd(
    q_len,
    kv_len,
    head_dim=128,
    *,
    out_dtype="bfloat16",
    softmax_scale=None,
    num_blocks=None,
    tiling=None,
    split_kv=False,
):
    tiling = tiling or FwdTiling()

    # Expand config into compile-time local scalars so the hygienic T.macro
    # definitions below capture plain values, not dataclass attribute reads.
    BR = tiling.block_q
    BC = tiling.block_kv
    PIPELINE_STAGES = tiling.num_stages
    ROWS = BR // 2
    VL = 64  # Ascend fp32 SIMD lane count
    D = head_dim
    dtype = "bfloat16"
    accum_dtype = "float32"
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)

    # Implementation constraints of the SIMD softmax-packing path. These are
    # real limits of the current kernel, not tunables — validate explicitly
    # rather than advertise flexibility the code does not have.
    assert head_dim == 128, "The SIMD packing path requires head_dim == 128."
    assert BR == BC == 2 * VL
    if isinstance(q_len, int):
        assert q_len > 0
    if isinstance(kv_len, int):
        assert kv_len > 0 and kv_len % BC == 0

    # Ascend copies clamp GM tails and zero-pad partial L1 tiles.
    NUM_M_TILES = (q_len + BR - 1) // BR
    NUM_KV_BLOCKS = kv_len // BC
    if num_blocks is None:
        NUM_BLOCKS = NUM_M_TILES
        M_TILES_PER_BLOCK = 1
    else:
        assert isinstance(q_len, int) or split_kv, "Explicit num_blocks requires a static q_len."
        NUM_BLOCKS = num_blocks
        assert NUM_BLOCKS > 0
        if not split_kv:
            assert NUM_M_TILES % NUM_BLOCKS == 0, "M tiles must divide evenly across cores."
        M_TILES_PER_BLOCK = NUM_M_TILES // NUM_BLOCKS

    is_cast_out = out_dtype != accum_dtype
    assert out_dtype in (accum_dtype, "bfloat16", "float16"), (
        f"out_dtype must be {accum_dtype} (no cast) or a 16-bit type (bfloat16/float16); got {out_dtype!r}."
    )

    assert math.isfinite(scale) and scale > 0
    if split_kv:
        assert num_blocks is not None and not is_cast_out
        if isinstance(q_len, int):
            assert num_blocks <= NUM_M_TILES

    # -- shared T.macros (capture the compile-time locals above) -------------

    @T.macro
    def accumulate_output(O_tmp_ub, O_ub, alpha_ub):
        with T.SimdVF(latency=318):
            rescale_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                alpha = S.vld(alpha_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    prev = S.vld(O_ub[i, c], "NORM")
                    cur = S.vld(O_tmp_ub[i, c], "NORM")
                    updated = S.vadd(S.vmul(alpha, prev, rescale_mask), cur, rescale_mask)
                    S.vsts(O_ub[i, c], updated, rescale_mask, "NORM_B32")

    @T.macro
    def kv_query_lanes(
        kv,
        K,
        V,
        K_shared,
        V_shared,
        P_shared,
        k_l0a,
        q_l0b,
        pv_a_l0,
        pv_b_l0,
        qk_acc_l0c,
        pv_acc_l0c,
        S_ub,
        P_nz_ub,
        O_tmp_ub,
        O_ub,
        m_ub,
        l_ub,
        alpha_ub,
    ):
        T.copy(K[kv * BC : (kv + 1) * BC, 0:D], K_shared)
        T.copy(K_shared, k_l0a)
        T.gemm(k_l0a, q_l0b, qk_acc_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(qk_acc_l0c, S_ub, unit_flag_ctrl=3)

        with T.SimdVF(latency=1000):
            mask = S.pset(32, "PAT_ALL")
            previous_max = S.vld(m_ub[0], "NORM")
            packed_mask = S.pset(16, "PAT_VL64")
            probability_ptr = S.make_ubuf_ptr(
                T.access_ptr(P_nz_ub[0, 0], "w", BC + 1, ROWS), "bfloat16"
            )
            maximum = S.alloc_local((4,), accum_dtype)
            for i in T.unroll(4, explicit=True):
                maximum[i] = S.vdup(-T.infinity(accum_dtype), accum_dtype, mask)
            for j in range(0, BC, 4):
                for i in T.unroll(4, explicit=True):
                    score = S.vld(S_ub[j + i, 0], "NORM")
                    maximum[i] = S.vmax(maximum[i], score, mask)
            maximum01 = S.vmax(maximum[0], maximum[1], mask)
            maximum23 = S.vmax(maximum[2], maximum[3], mask)
            scaled_max = S.vmuls(S.vmax(maximum01, maximum23, mask), T.float32(scale), mask)
            next_max = S.vmax(previous_max, scaled_max, mask)
            alpha = S.vexpdif(previous_max, next_max, mask)
            S.vsts(m_ub[0], next_max, mask, "NORM_B32")
            S.vsts(alpha_ub[0], alpha, mask, "NORM_B32")
            sums = S.alloc_local((4,), accum_dtype)
            for i in T.unroll(4, explicit=True):
                sums[i] = S.vdup(T.float32(0), accum_dtype, mask)
            for j in range(0, BC, 4):
                for i in T.unroll(4, explicit=True):
                    value = S.vmuls(S.vld(S_ub[j + i, 0], "NORM"), T.float32(scale), mask)
                    probability = S.vexpdif(value, next_max, mask)
                    sums[i] = S.vadd(sums[i], probability, mask)
                    cast = S.vcvt(probability, "bfloat16", mask, part=0)
                    packed_bits = S.vpack(T.reinterpret(cast, "uint32x64"), part=0)
                    probability_ptr = S.vsstb(
                        T.reinterpret(packed_bits, "bfloat16x128"),
                        probability_ptr,
                        T.int32(((BC + 1) << 16) | 1),
                        packed_mask,
                        update=True,
                    )
            sum01 = S.vadd(sums[0], sums[1], mask)
            sum23 = S.vadd(sums[2], sums[3], mask)
            block_sum = S.vadd(sum01, sum23, mask)
            denominator = S.alloc_var(accum_dtype)
            denominator = S.vld(l_ub[0], "NORM")
            S.vmadd(denominator, alpha, block_sum, mask)
            S.vsts(l_ub[0], denominator, mask, "NORM_B32")

        T.dual_copy(P_nz_ub[0:BC, 0:ROWS], P_shared)
        T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared)
        T.copy(P_shared, pv_a_l0)
        T.copy(V_shared, pv_b_l0)
        T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_A=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(pv_acc_l0c, O_tmp_ub, unit_flag_ctrl=3)
        accumulate_output(O_tmp_ub, O_ub, alpha_ub)

    @T.macro
    def init_m_l(m_ub, l_ub):
        with T.SimdVF(latency=400):
            init_mask = S.pset(32, "PAT_ALL")
            zero = S.vdup(T.float32(0.0), accum_dtype, init_mask)
            initial_m = S.vdup(-T.infinity(accum_dtype), accum_dtype, init_mask)
            S.vsts(l_ub[0], zero, init_mask, "NORM_B32")
            S.vsts(m_ub[0], initial_m, init_mask, "NORM_B32")

    @T.macro
    def clear_O_ub(O_ub):
        with T.SimdVF(latency=142):
            clear_mask = S.pset(32, "PAT_ALL")
            output_zero = S.vdup(T.float32(0.0), accum_dtype, clear_mask)
            for i in range(ROWS):
                for c in range(0, D, VL):
                    S.vsts(O_ub[i, c], output_zero, clear_mask, "NORM_B32")

    @T.macro
    def finalize_fp32(mt, O, O_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")
        T.dual_copy(O_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    @T.macro
    def finalize_cast(mt, O, O_ub, O_cast_ub, l_ub):
        with T.SimdVF(latency=1780):
            normalize_mask = S.pset(32, "PAT_ALL")
            for i in range(ROWS):
                denominator = S.vld(l_ub[i], "BRC_B32")
                for c in range(0, D, VL):
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")
        with T.SimdVF(latency=193):
            cast_full = S.pset(32, "PAT_ALL")
            for r in range(ROWS):
                for c in range(0, D, VL):
                    ob = S.vcvt(S.vld(O_ub[r, c], "NORM"), out_dtype, cast_full)
                    S.vsts(O_cast_ub[r, c], ob, cast_full, "PK_B32")
        T.dual_copy(O_cast_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])

    @T.macro
    def store_lse(mt, LSE, m_ub, l_ub, lse_ub):
        with T.SimdVF(latency=256):
            lse_mask = S.pset(32, "PAT_ALL")
            lse = S.vadd(S.vln(S.vld(l_ub[0], "NORM"), lse_mask), S.vld(m_ub[0], "NORM"), lse_mask)
            S.vsts(lse_ub[0], lse, lse_mask, "NORM_B32")
        T.dual_copy(lse_ub[0:ROWS], LSE[mt * BR : (mt + 1) * BR])

    TOTAL_TASKS = NUM_M_TILES * NUM_KV_BLOCKS
    PARTIAL_ROWS = (NUM_M_TILES + NUM_BLOCKS - 1) * BR
    if split_kv:
        PARTIAL_SLOTS = T.ceildiv(T.ceildiv(TOTAL_TASKS, NUM_BLOCKS), NUM_KV_BLOCKS) + 1

    @T.macro
    def forward(Q, K, V, O, LSE):
        with T.Kernel(NUM_BLOCKS) as bx:
            Q_shared = T.alloc_l1((BR, D), dtype)
            K_shared = T.alloc_l1((BC, D), dtype)
            V_shared = T.alloc_l1((BC, D), dtype)
            P_shared = T.alloc_l1((BC, BR), dtype)

            qk_a_l0 = T.alloc_l0a((BC, D), dtype)
            qk_b_l0 = T.alloc_l0b((BR, D), dtype)
            pv_a_l0 = T.alloc_l0a((BC, BR), dtype)
            pv_b_l0 = T.alloc_l0b((BC, D), dtype)
            qk_acc_l0c = T.alloc_l0c((BC, BR), accum_dtype)
            pv_acc_l0c = T.alloc_l0c((BR, D), accum_dtype)

            S_ub = T.alloc_shared((BC, ROWS), accum_dtype)
            P_nz_ub = T.alloc_shared((BC + 1, ROWS), dtype)
            T.annotate_layout({P_nz_ub: make_ascend_compact_nz_layout(P_nz_ub)})
            O_tmp_ub = T.alloc_shared((ROWS, D), accum_dtype)
            O_ub = T.alloc_shared((ROWS, D), accum_dtype)
            m_ub = T.alloc_shared((ROWS,), accum_dtype)
            l_ub = T.alloc_shared((ROWS,), accum_dtype)
            alpha_ub = T.alloc_shared((ROWS,), accum_dtype)
            if split_kv:
                lse_ub = T.alloc_shared((ROWS,), accum_dtype)
            T.annotate_buffer_versions(
                {
                    K_shared: 2,
                    V_shared: 2,
                    qk_acc_l0c: 2,
                    pv_acc_l0c: 2,
                    S_ub: 2,
                    P_nz_ub: 2,
                    alpha_ub: 3,
                    O_tmp_ub: 2,
                }
            )

            if split_kv:
                flat_begin = bx * TOTAL_TASKS // NUM_BLOCKS
                flat_end = (bx + 1) * TOTAL_TASKS // NUM_BLOCKS
                first_tile = flat_begin // NUM_KV_BLOCKS
                tile_count = PARTIAL_SLOTS
            else:
                first_tile = bx * M_TILES_PER_BLOCK
                tile_count = M_TILES_PER_BLOCK

            for local_mt in T.serial(tile_count):
                mt = first_tile + local_mt
                if split_kv:
                    kv_begin = T.max(flat_begin - mt * NUM_KV_BLOCKS, 0)
                    kv_end = T.min(flat_end - mt * NUM_KV_BLOCKS, NUM_KV_BLOCKS)
                else:
                    kv_begin = 0
                    kv_end = NUM_KV_BLOCKS
                if not split_kv or kv_begin < kv_end:
                    T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])

                    T.copy(Q_shared, qk_b_l0)

                    init_m_l(m_ub, l_ub)
                    clear_O_ub(O_ub)

                    for kv in T.Pipelined(
                        kv_end - kv_begin,
                        num_stages=PIPELINE_STAGES,
                        annotations={"enable_offset": True},
                    ):
                        kv_query_lanes(
                            kv_begin + kv,
                            K,
                            V,
                            K_shared,
                            V_shared,
                            P_shared,
                            qk_a_l0,
                            qk_b_l0,
                            pv_a_l0,
                            pv_b_l0,
                            qk_acc_l0c,
                            pv_acc_l0c,
                            S_ub,
                            P_nz_ub,
                            O_tmp_ub,
                            O_ub,
                            m_ub,
                            l_ub,
                            alpha_ub,
                        )

                    if split_kv:
                        # The ordered (Q tile, core) segments have distinct slots.
                        slot = mt + bx
                        store_lse(slot, LSE, m_ub, l_ub, lse_ub)
                        finalize_fp32(slot, O, O_ub, l_ub)
                    elif is_cast_out:
                        # Byte reinterpretation only: aliases O_ub, consumes no extra
                        # UB capacity or buffer versions.
                        O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)
                        finalize_cast(mt, O, O_ub, O_cast_ub, l_ub)
                    else:
                        finalize_fp32(mt, O, O_ub, l_ub)

    if split_kv:

        @T.prim_func
        def partial(
            Q: T.Buffer((q_len, D), dtype),
            K: T.Buffer((kv_len, D), dtype),
            V: T.Buffer((kv_len, D), dtype),
            O: T.Buffer((PARTIAL_ROWS, D), accum_dtype),
            LSE: T.Buffer((PARTIAL_ROWS,), accum_dtype),
        ):
            forward(Q, K, V, O, LSE)

        return partial

    @T.prim_func
    def main(
        Q: T.Buffer((q_len, D), dtype),
        K: T.Buffer((kv_len, D), dtype),
        V: T.Buffer((kv_len, D), dtype),
        O: T.Buffer((q_len, D), out_dtype),
    ):
        forward(Q, K, V, O, O)

    return main


def _merge_partials(q_len, kv_len, cores):
    S = T.simd
    rows, dim, tile = 64, 128, 128
    q_tiles = T.ceildiv(q_len, tile)
    kv_tiles = kv_len // tile
    tasks = q_tiles * kv_tiles
    # The binder cannot recover q_len from the padded workspace extent.
    partial_rows = (
        T.dynamic("partial_rows") if not isinstance(q_len, int) else (q_tiles + cores - 1) * tile
    )

    @T.prim_func
    def merge(
        P: T.Buffer((partial_rows, dim), "float32"),
        LSE: T.Buffer((partial_rows,), "float32"),
        K: T.Buffer((kv_len, dim), "bfloat16"),
        O: T.Buffer((q_len, dim), "float32"),
    ):
        with T.Kernel(T.ceildiv(q_len, rows)) as bx:
            accum = T.alloc_shared((rows, dim), "float32")
            part = T.alloc_shared((rows, dim), "float32")
            merged_lse = T.alloc_shared((rows,), "float32")
            part_lse = T.alloc_shared((rows,), "float32")
            mt = bx // 2
            first = ((mt * kv_tiles + 1) * cores - 1) // tasks
            last = ((mt + 1) * kv_tiles * cores - 1) // tasks
            start = (mt + first) * tile + bx % 2 * rows
            T.copy(P[start : start + rows, 0:dim], accum)
            # Each core owns at least one Q tile's worth of KV blocks, so
            # a tile can span at most two consecutive cores.
            if first != last:
                step = start + tile
                T.copy(P[step : step + rows, 0:dim], part)
                T.copy(LSE[start : start + rows], merged_lse)
                T.copy(LSE[step : step + rows], part_lse)
                with T.SimdVF():
                    mask = S.pset(32)
                    a = S.vld(merged_lse[0])
                    b = S.vld(part_lse[0])
                    common = S.vmax(a, b, mask)
                    wa = S.vexpdif(a, common, mask)
                    wb = S.vexpdif(b, common, mask)
                    S.vsts(part_lse[0], S.vdiv(wb, S.vadd(wa, wb, mask), mask), mask)
                    S.mem_bar("VST_VLD")
                    for r in range(rows):
                        weight = S.vld(part_lse[r], "BRC_B32")
                        for c in range(0, dim, rows):
                            previous = S.vld(accum[r, c])
                            delta = S.vsub(S.vld(part[r, c]), previous, mask)
                            S.vsts(
                                accum[r, c],
                                S.vadd(previous, S.vmul(weight, delta, mask), mask),
                                mask,
                            )
            T.copy(accum, O[bx * rows : (bx + 1) * rows, 0:dim])

    return merge


@lru_cache(maxsize=32)
def _compile_mha(q_len, kv_len, num_blocks, *, no_jump_tables=False):
    """Build a launcher with a direct path and a balanced split-KV path."""
    pass_configs = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    if no_jump_tables:
        pass_configs[tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS] = ["-fno-jump-tables"]
    q_dim = T.dynamic("q_len") if q_len is None else q_len
    kv_dim = T.dynamic("kv_len") if kv_len is None else kv_len

    @lru_cache(maxsize=None)
    def compile_path(cores, split):
        program = flash_attention_fwd(
            q_dim,
            kv_dim,
            out_dtype="float32",
            num_blocks=cores,
            tiling=FwdTiling(num_stages=2),
            split_kv=split,
        )
        forward = tilelang.compile(
            program, out_idx=None if split else -1, target="ascend", pass_configs=pass_configs
        )
        merge = (
            tilelang.compile(
                _merge_partials(q_dim, kv_dim, cores), target="ascend", pass_configs=pass_configs
            )
            if split
            else None
        )
        return forward, merge

    def run(Q, K, V):
        if (q_len is not None and Q.shape[0] != q_len) or (
            kv_len is not None and K.shape[0] != kv_len
        ):
            raise ValueError("Input lengths must match the compiled MHA shape")
        if Q.shape[0] < 1 or K.shape[0] < 128 or K.shape[0] % 128:
            raise ValueError(
                "MHA requires a positive Q length and a positive, 128-aligned KV length"
            )
        q_tiles = (Q.shape[0] + 127) // 128
        cores = (
            num_blocks
            if num_blocks is not None
            else torch.npu.get_device_properties(Q.device.index).cube_core_num
        )
        if cores < 1:
            raise ValueError("num_blocks must be positive")
        # One or two KV tiles save less work than the extra merge costs.
        split = q_tiles > cores and q_tiles % cores != 0 and K.shape[0] > 256
        even_static_grid = q_len is not None and q_tiles % cores == 0
        launch_cores = cores if split or even_static_grid else None
        forward, merge = compile_path(launch_cores, split)
        if merge is None:
            return forward(Q, K, V)

        partial_rows = (q_tiles + cores - 1) * 128
        partial = torch.empty((partial_rows, Q.shape[1]), dtype=torch.float32, device=Q.device)
        lse = torch.empty((partial_rows,), dtype=torch.float32, device=Q.device)
        forward(Q, K, V, partial, lse)
        output = torch.empty(Q.shape, dtype=torch.float32, device=Q.device)
        merge(partial, lse, K, output)
        return output

    return run


CASES = (
    (128, 128), (1024, 1024), (4096, 4096), (7168, 7168),
    (8192, 16384), (32768, 32768), (65536, 65536),
    (4097, 4096), (4097, 256),
)
DIM = 128
PR157_REV = "45c80eb49ac775adc40d93107dd36e97f885092d"
PR2_REV = "e63d01087a0eb4c7f5e86a19635485d175bf17ed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--shape", type=int, nargs=2, action="append", metavar=("Q", "KV"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--mha-warmup", type=int, default=30)
    parser.add_argument("--mha-repeat", type=int, default=500)
    parser.add_argument("--no-jump-tables", action="store_true",
                        help="Pass -fno-jump-tables to Bisheng for PR #157")
    parser.add_argument("--timer", choices=("msprof_detail", "msprof"), default="msprof_detail")
    parser.add_argument("--pr2-checkout", type=Path, help="Use the TileLang PR #2 checkout at e63d010")
    parser.add_argument("--baseline", default="cann_ops_transformer",
                        choices=("cann_ops_transformer", "cann_ops_transformer_custom"))
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.mha_warmup < 0 or args.mha_repeat < 1:
        parser.error("MHA warmup must be nonnegative and repeat must be positive")
    if args.no_jump_tables and args.pr2_checkout is not None:
        parser.error("--no-jump-tables is supported only for PR #157")
    shapes = args.shape or CASES
    if any(tuple(shape) not in CASES for shape in shapes):
        parser.error(f"--shape must select a PR manifest case: {CASES}")

    if not torch.npu.is_available():
        parser.exit(1, "An accessible Ascend 950 NPU is required.\n")
    torch.npu.set_device(args.device)
    device = torch.device("npu", args.device)

    from tilelang.profiler import do_bench

    revision = PR157_REV
    compile_kernel = partial(_compile_mha, no_jump_tables=args.no_jump_tables)
    if args.pr2_checkout is not None:
        checkout = args.pr2_checkout.resolve()
        revision = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True,
        ).strip()
        if revision != PR2_REV:
            parser.error(f"--pr2-checkout must be at {PR2_REV}, found {revision}")
        example = checkout / "examples" / "ascend" / "flash_attention"
        changed = subprocess.check_output(
            ["git", "-C", str(checkout), "status", "--porcelain", "--",
             str(example / "core.py"), str(example / "example_mha.py")],
            text=True,
        )
        if changed:
            parser.error("--pr2-checkout has local changes in the MHA sources")
        sys.path.insert(0, str(example))
        try:
            pr2_compile = import_module("example_mha").compile_mha
        finally:
            sys.path.pop(0)

        def compile_kernel(q_len, kv_len, cores):
            return pr2_compile(q_len, kv_len, num_blocks=cores)

    baseline = import_module(f"{args.baseline}.ops")
    cores = torch.npu.get_device_properties(args.device).cube_core_num
    print(json.dumps({
        "device": torch.npu.get_device_name(args.device),
        "torch": torch.__version__, "torch_npu": torch_npu.__version__,
        "tilelang": getattr(tilelang, "__version__", None),
        "baseline": args.baseline, "baseline_module": baseline.__file__,
        "pr_revision": revision, "cube_cores": cores,
        "no_jump_tables": args.no_jump_tables,
        "timer": args.timer, "rounds": args.rounds,
        "mha_warmup_repeat": [args.mha_warmup, args.mha_repeat],
        "ascendc_warmup_repeat": [2, 5],
    }), flush=True)

    def bench_us(fn, warmup, repeat):
        profile = do_bench(
            fn, _n_warmup=warmup, _n_repeat=repeat, backend=args.timer,
            device=device, early_stop_baseline=None,
        )
        value = float(profile.dur_ns) / 1000 if args.timer == "msprof_detail" else float(profile) * 1000
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid profiler duration: {value}")
        return value

    mha_name = "pr157_kernel" if revision == PR157_REV else "pr2_kernel"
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

            lengths = (None, None) if q_len % 128 else (q_len, kv_len)
            kernel = compile_kernel(*lengths, cores)

            def mha_fn():
                return kernel(q, k, v)

            def ascendc_fn():
                return baseline.flash_attn(
                    q4, k4, v4, metadata=metadata, softmax_scale=DIM**-0.5,
                    mask_mode=0, max_seqlen_q=q_len, max_seqlen_kv=kv_len,
                    return_softmax_lse=False, **layout,
                )

            actual = mha_fn()
            expected, _ = ascendc_fn()
            torch.npu.synchronize()
            assert actual.dtype == torch.float32
            assert expected.dtype == torch.bfloat16
            torch.testing.assert_close(
                actual, expected[0, :, 0, :].float(), atol=5e-3, rtol=5e-3,
            )

            timings = {mha_name: [], "ascendc": []}
            targets = ((mha_name, mha_fn, args.mha_warmup, args.mha_repeat),
                       ("ascendc", ascendc_fn, 2, 5))
            for round_index in range(args.rounds):
                order = targets if round_index % 2 == 0 else reversed(targets)
                for name, fn, warmup, repeat in order:
                    timings[name].append(bench_us(fn, warmup, repeat))

            mha_us = statistics.median(timings[mha_name])
            ascendc_us = statistics.median(timings["ascendc"])
            print(json.dumps({
                "q_len": q_len, "kv_len": kv_len, "samples_us": timings,
                f"{mha_name}_us": mha_us, "ascendc_us": ascendc_us,
                f"speedup_ascendc_over_{mha_name}": ascendc_us / mha_us,
            }), flush=True)


if __name__ == "__main__":
    main()
