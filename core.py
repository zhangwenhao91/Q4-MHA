"""Shared FlashAttention forward kernel builder for Ascend NPU (Cube + Vector).

Both MHA and GQA reduce to the same per-tile computation::

    Q:   [q_len, D]
    K/V: [kv_len, D]
    O:   [q_len, D]

MHA uses the query and KV lengths directly. GQA flattens the query groups into
``q_len = S1 * G`` while K/V stay ``[S2, D]``. Group structure only affects how
the caller reshapes Q/O — the row-wise online-softmax attention is identical.

The softmax writes probabilities directly in NZ layout so the second GEMM can
consume them without an intermediate ND-to-NZ conversion. That packing path is
specialized for 128-by-128 score tiles and 128-wide heads.
"""

import math  # 导入数学库以计算和校验缩放系数。
from dataclasses import dataclass  # 导入数据类装饰器。

import tilelang.ascend.language as T  # 导入 Ascend kernel DSL。
from tilelang.layout import make_ascend_compact_nz_layout  # 导入 compact NZ 布局构造器。
from tilelang.ascend.language import simd as S  # 导入 SIMD 指令接口。


@dataclass(frozen=True)  # 配置创建后不可修改。
class FwdTiling:  # 定义前向分块和流水配置。
    block_q: int = 128  # 每个 Q tile 默认包含 128 行。
    block_kv: int = 128  # 每个 KV 块默认包含 128 行。
    num_stages: int = 2  # KV 循环默认使用两阶段流水。


def flash_attention_fwd(  # 定义前向 kernel 的构造入口。
    q_len,  # 接收静态或符号化的 Q 长度。
    kv_len,  # 接收静态或符号化的 KV 长度。
    head_dim=128,  # 默认头维度为 128。
    *,  # 后续参数只能通过关键字传入。
    out_dtype="bfloat16",  # 默认输出 BF16。
    softmax_scale=None,  # 允许覆盖默认 softmax 缩放。
    num_blocks=None,  # 允许指定启动块数。
    tiling=None,  # 允许传入分块和流水配置。
    return_lse=False,  # 控制是否额外输出 LSE。
    split_kv=False,  # 控制是否把同一 Q tile 的 KV 任务拆到多个核。
):  # 结束构造函数参数声明。
    tiling = tiling or FwdTiling()  # 省略 tiling 时使用默认配置。

    # Expand config into compile-time local scalars so the hygienic T.macro
    # definitions below capture plain values, not dataclass attribute reads.
    BR = tiling.block_q  # 读取 Q tile 行数。
    BC = tiling.block_kv  # 读取 KV 块行数。
    PIPELINE_STAGES = tiling.num_stages  # 读取流水阶段数。
    ROWS = BR // 2  # 计算每个 AIV 处理的 Q 行数。
    VL = 64  # 指定 FP32 SIMD lane 数。
    D = head_dim  # 记录特征维度。
    dtype = "bfloat16"  # Q、K、V 和概率用 BF16。
    accum_dtype = "float32"  # 分数与累加状态用 FP32。
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)  # 默认按头维度平方根的倒数缩放。

    # Implementation constraints of the SIMD softmax-packing path. These are
    # real limits of the current kernel, not tunables — validate explicitly
    # rather than advertise flexibility the code does not have.
    assert head_dim == 128, "The SIMD packing path requires head_dim == 128."  # 校验当前打包路径支持的头维度。
    assert BR == BC == 2 * VL  # 要求 Q 和 KV 分块都等于两个 SIMD 向量宽度。
    if isinstance(q_len, int):  # 静态 Q 长度在构造时验证。
        assert q_len > 0 and q_len % BR == 0  # 要求静态 Q 长度为正且按 tile 对齐。
    if isinstance(kv_len, int):  # 静态 KV 长度在构造时验证。
        assert kv_len > 0 and kv_len % BC == 0  # 要求静态 KV 长度为正且按块对齐。

    # Ascend copies clamp GM tails and zero-pad partial L1 tiles.
    NUM_M_TILES = (q_len + BR - 1) // BR  # 向上取整得到 Q tile 数并覆盖动态尾块。
    NUM_KV_BLOCKS = kv_len // BC  # 计算 KV 块数。
    if num_blocks is None:  # 判断是否由调用方指定启动块数。
        NUM_BLOCKS = NUM_M_TILES  # 默认每个 Q tile 对应一个启动块。
        M_TILES_PER_BLOCK = 1  # 默认每个启动块只负责一个 Q tile。
    else:  # 按调用方指定的启动块数分工。
        NUM_BLOCKS = num_blocks  # 读取显式指定的启动块数。
        assert NUM_BLOCKS > 0  # 校验启动块数为正。
        if not split_kv and isinstance(q_len, int):  # 静态 direct 检查完整 tile 能否均分。
            assert NUM_M_TILES % NUM_BLOCKS == 0, "M tiles must divide evenly across cores."  # 要求静态 direct 的 Q tile 数可以整除启动块数。
        M_TILES_PER_BLOCK = NUM_M_TILES // NUM_BLOCKS  # 计算 direct 每块的 Q tile 数。

    is_cast_out = out_dtype != accum_dtype  # 判断最终归一化后是否需要转换类型。
    assert out_dtype in (accum_dtype, "bfloat16", "float16"), (  # 限制输出只能是 FP32、BF16 或 FP16。
        f"out_dtype must be {accum_dtype} (no cast) or a 16-bit type (bfloat16/float16); got {out_dtype!r}."  # 构造输出类型不受支持时的错误信息。
    )  # 结束输出类型检查。

    assert math.isfinite(scale) and scale > 0  # 要求缩放为有限正数以便先求最大值再缩放。
    if split_kv:  # 检查拆分 KV 的调用约束。
        assert num_blocks is not None and not is_cast_out  # 拆分时要求显式核数并使用 FP32 局部输出。

    # -- shared T.macros (capture the compile-time locals above) -------------

    @T.macro  # 声明可展开到设备程序中的宏。
    def accumulate_output(O_tmp_ub, O_ub, alpha_ub):  # 定义当前 PV 贡献与历史输出的更新。
        with T.SimdVF(latency=318):  # 开启 SIMD 累加函数并提供调度延迟提示。
            rescale_mask = S.pset(32, "PAT_ALL")  # 启用全部 FP32 lane。
            for i in range(ROWS):  # 逐个处理当前 AIV 的 query。
                alpha = S.vld(alpha_ub[i], "BRC_B32")  # 将该行的历史重缩放系数广播到所有 lane。
                for c in range(0, D, VL):  # 每次处理一组连续输出特征。
                    prev = S.vld(O_ub[i, c], "NORM")  # 读取历史输出向量。
                    cur = S.vld(O_tmp_ub[i, c], "NORM")  # 读取当前块的 PV 输出向量。
                    updated = S.vadd(S.vmul(alpha, prev, rescale_mask), cur, rescale_mask)  # 用 alpha 重缩放历史输出后加上本块贡献。
                    S.vsts(O_ub[i, c], updated, rescale_mask, "NORM_B32")  # 写回更新后的输出向量。

    @T.macro  # 声明每个 KV 块的计算宏。
    def kv_query_lanes(  # 定义 query-lane 版本的 KV 块计算。
        kv,  # 当前 KV 块在完整序列中的编号。
        K,  # K 输入张量。
        V,  # V 输入张量。
        K_shared,  # K 的 L1 缓冲。
        V_shared,  # V 的 L1 缓冲。
        P_shared,  # 概率的 L1 缓冲。
        k_l0a,  # 分数 GEMM 的 K 操作数缓冲。
        q_l0b,  # 分数 GEMM 的常驻 Q 操作数缓冲。
        pv_a_l0,  # PV GEMM 的概率操作数缓冲。
        pv_b_l0,  # PV GEMM 的 V 操作数缓冲。
        qk_acc_l0c,  # 分数 GEMM 的累加缓冲。
        pv_acc_l0c,  # PV GEMM 的累加缓冲。
        S_ub,  # AIV 的 FP32 分数缓冲。
        P_nz_ub,  # AIV 的 compact NZ 概率缓冲。
        O_tmp_ub,  # 当前块的 PV 输出缓冲。
        O_ub,  # 跨块更新的输出累加缓冲。
        m_ub,  # 每个 query 的在线最大值。
        l_ub,  # 每个 query 的在线分母。
        alpha_ub,  # 每个 query 的历史重缩放系数。
    ):  # 结束 KV 宏参数声明。
        T.copy(K[kv * BC : (kv + 1) * BC, 0:D], K_shared)  # 从 GM 读取本轮 K 到 L1。
        T.copy(K_shared, k_l0a)  # 将 K 从 L1 搬入分数 GEMM 的 L0A。
        T.gemm(k_l0a, q_l0b, qk_acc_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)  # 用 K 和常驻 Q 计算 KQᵀ 并清零本块累加。
        T.dual_copy(qk_acc_l0c, S_ub, unit_flag_ctrl=3)  # 沿 query 轴将分数分发到两个 AIV。

        with T.SimdVF(latency=1000):  # 开启 softmax SIMD 函数并提供调度延迟提示。
            mask = S.pset(32, "PAT_ALL")  # 启用全部 FP32 lane。
            previous_max = S.vld(m_ub[0], "NORM")  # 读取 64 个 query 各自的历史最大值。
            packed_mask = S.pset(16, "PAT_VL64")  # 只启用概率存储所需的 64 个 BF16 lane。
            probability_ptr = S.make_ubuf_ptr(T.access_ptr(P_nz_ub[0, 0], "w", BC + 1, ROWS), "bfloat16")  # 取得概率 UB 的可写指针。
            maximum = S.alloc_local((4,), accum_dtype)  # 分配四条最大值归约链的向量寄存器。
            for i in T.unroll(4, explicit=True):  # 展开四条归约链的初始化。
                maximum[i] = S.vdup(-T.infinity(accum_dtype), accum_dtype, mask)  # 将本链的最大值初始化为负无穷。
            for j in range(0, BC, 4):  # 每组遍历四行 key。
                for i in T.unroll(4, explicit=True):  # 显式展开四次互相独立的更新。
                    score = S.vld(S_ub[j + i, 0], "NORM")  # 读取同一个 key 对 64 个 query 的分数。
                    maximum[i] = S.vmax(maximum[i], score, mask)  # 逐 lane 更新本链最大值。
            maximum01 = S.vmax(maximum[0], maximum[1], mask)  # 合并前两条最大值链。
            maximum23 = S.vmax(maximum[2], maximum[3], mask)  # 合并后两条最大值链。
            scaled_max = S.vmuls(S.vmax(maximum01, maximum23, mask), T.float32(scale), mask)  # 合并四条链后再缩放当前块最大值。
            next_max = S.vmax(previous_max, scaled_max, mask)  # 将块内最大值与历史最大值合并。
            alpha = S.vexpdif(previous_max, next_max, mask)  # 计算历史量切换到新最大值尺度的因子。
            S.vsts(m_ub[0], next_max, mask, "NORM_B32")  # 写回每个 query 的新最大值。
            S.vsts(alpha_ub[0], alpha, mask, "NORM_B32")  # 写回供分母和输出累加共用的 alpha。
            sums = S.alloc_local((4,), accum_dtype)  # 分配四条指数求和链的向量寄存器。
            for i in T.unroll(4, explicit=True):  # 显式展开四条求和链的初始化。
                sums[i] = S.vdup(T.float32(0), accum_dtype, mask)  # 将本链的求和寄存器清零。
            for j in range(0, BC, 4):  # 第二遍每组读取四行 key。
                for i in T.unroll(4, explicit=True):  # 显式展开四次求指数与求和。
                    value = S.vmuls(S.vld(S_ub[j + i, 0], "NORM"), T.float32(scale), mask)  # 读取本行分数并做缩放。
                    probability = S.vexpdif(value, next_max, mask)  # 计算相对新最大值的指数，尚未除以分母。
                    sums[i] = S.vadd(sums[i], probability, mask)  # 用 FP32 将指数加到本链的和。
                    cast = S.vcvt(probability, "bfloat16", mask, part=0)  # 将给 Cube 用的指数转换为 BF16。
                    packed_bits = S.vpack(T.reinterpret(cast, "uint32x64"), part=0)  # 按位重新解释并打包 BF16 结果。
                    probability_ptr = S.vsstb(  # 用分块存储指令直接写 compact NZ。
                        T.reinterpret(packed_bits, "bfloat16x128"),  # 把打包的位模式解释为 BF16 向量。
                        probability_ptr,  # 从当前概率指针开始写。
                        T.int32(BC + 1 << 16 | 1),  # 编码 compact NZ 的分块存储步长。
                        packed_mask,  # 只写入有效 BF16 lane。
                        update=True,  # 写完后返回推进的指针。
                    )  # 结束分块存储指令。
            sum01 = S.vadd(sums[0], sums[1], mask)  # 合并前两条求和链。
            sum23 = S.vadd(sums[2], sums[3], mask)  # 合并后两条求和链。
            block_sum = S.vadd(sum01, sum23, mask)  # 得到当前块的全部指数和。
            denominator = S.alloc_var(accum_dtype)  # 分配可原地更新的分母寄存器。
            denominator = S.vld(l_ub[0], "NORM")  # 加载上一轮在线分母。
            S.vmadd(denominator, alpha, block_sum, mask)  # 用 alpha 重缩放历史分母后加上本块指数和。
            S.vsts(l_ub[0], denominator, mask, "NORM_B32")  # 写回更新后的在线分母。

        T.dual_copy(P_nz_ub[0:BC, 0:ROWS], P_shared)  # 将两个 AIV 的 NZ 概率有效区搬入 L1。
        T.copy(V[kv * BC : (kv + 1) * BC, 0:D], V_shared)  # 从 GM 读取当前 V 块到 L1。
        T.copy(P_shared, pv_a_l0)  # 将概率加载到 PV GEMM 的 L0A。
        T.copy(V_shared, pv_b_l0)  # 将 V 加载到 PV GEMM 的 L0B。
        T.gemm(pv_a_l0, pv_b_l0, pv_acc_l0c, transpose_A=True, clear_accum=True, unit_flag_ctrl=3)  # 把概率视为转置以计算 PᵀV。
        T.dual_copy(pv_acc_l0c, O_tmp_ub, unit_flag_ctrl=3)  # 沿 query 轴将本块 PV 贡献分发给两个 AIV。
        accumulate_output(O_tmp_ub, O_ub, alpha_ub)  # 将本块贡献累加到历史输出。

    @T.macro  # 声明在线 softmax 初始化宏。
    def init_m_l(m_ub, l_ub):  # 定义最大值和分母的初始化操作。
        with T.SimdVF(latency=400):  # 开启 SIMD 初始化函数并提供延迟提示。
            init_mask = S.pset(32, "PAT_ALL")  # 启用全部 FP32 lane。
            zero = S.vdup(T.float32(0.0), accum_dtype, init_mask)  # 构造全零向量。
            initial_m = S.vdup(-T.infinity(accum_dtype), accum_dtype, init_mask)  # 构造全负无穷向量。
            S.vsts(l_ub[0], zero, init_mask, "NORM_B32")  # 将所有在线分母清零。
            S.vsts(m_ub[0], initial_m, init_mask, "NORM_B32")  # 将所有在线最大值初始化为负无穷。

    @T.macro  # 声明输出清零宏。
    def clear_O_ub(O_ub):  # 定义清空输出累加缓冲的操作。
        with T.SimdVF(latency=142):  # 开启 SIMD 清零函数并提供延迟提示。
            clear_mask = S.pset(32, "PAT_ALL")  # 启用全部 FP32 lane。
            output_zero = S.vdup(T.float32(0.0), accum_dtype, clear_mask)  # 构造用于写入的零向量。
            for i in range(ROWS):  # 遍历当前 AIV 负责的 query 行。
                for c in range(0, D, VL):  # 按向量宽度遍历输出特征。
                    S.vsts(O_ub[i, c], output_zero, clear_mask, "NORM_B32")  # 将当前这组输出累加值清零。

    @T.macro  # 声明 FP32 归一化及写回宏。
    def finalize_fp32(mt, O, O_ub, l_ub):  # 定义 FP32 输出的收尾操作。
        with T.SimdVF(latency=1780):  # 开启 SIMD 归一化函数并提供延迟提示。
            normalize_mask = S.pset(32, "PAT_ALL")  # 启用全部 FP32 lane。
            for i in range(ROWS):  # 遍历当前 AIV 负责的 query。
                denominator = S.vld(l_ub[i], "BRC_B32")  # 把本行 softmax 分母广播到所有 lane。
                for c in range(0, D, VL):  # 按向量宽度遍历输出特征。
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)  # 将累加输出除以在线分母。
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")  # 将归一化结果写回 UB。
        T.dual_copy(O_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])  # 把两个 AIV 的结果写到指定的输出 tile。

    @T.macro  # 声明低精度归一化及写回宏。
    def finalize_cast(mt, O, O_ub, O_cast_ub, l_ub):  # 定义 BF16 或 FP16 输出的收尾操作。
        with T.SimdVF(latency=1780):  # 开启 FP32 SIMD 归一化函数并提供延迟提示。
            normalize_mask = S.pset(32, "PAT_ALL")  # 启用全部 FP32 lane。
            for i in range(ROWS):  # 遍历当前 AIV 负责的 query。
                denominator = S.vld(l_ub[i], "BRC_B32")  # 广播本行 softmax 分母。
                for c in range(0, D, VL):  # 按向量宽度遍历输出特征。
                    normalized = S.vdiv(S.vld(O_ub[i, c], "NORM"), denominator, normalize_mask)  # 以 FP32 对输出执行归一化。
                    S.vsts(O_ub[i, c], normalized, normalize_mask, "NORM_B32")  # 写回 FP32 归一化结果供下一步转换。
        with T.SimdVF(latency=193):  # 开启 SIMD 类型转换函数并提供延迟提示。
            cast_full = S.pset(32, "PAT_ALL")  # 启用全部 32 位输入 lane。
            for r in range(ROWS):  # 逐行转换输出。
                for c in range(0, D, VL):  # 按向量宽度遍历输出特征。
                    ob = S.vcvt(S.vld(O_ub[r, c], "NORM"), out_dtype, cast_full)  # 将该组 FP32 值转换为目标 16 位类型。
                    S.vsts(O_cast_ub[r, c], ob, cast_full, "PK_B32")  # 将转换后的值紧凑地存入低精度输出视图。
        T.dual_copy(O_cast_ub[0:ROWS, 0:D], O[mt * BR : (mt + 1) * BR, 0:D])  # 把两个 AIV 的低精度结果写到指定的输出 tile。

    @T.macro  # 声明 LSE 计算及写回宏。
    def store_lse(mt, LSE, m_ub, l_ub, lse_ub):  # 定义如何从在线状态恢复 LSE。
        with T.SimdVF(latency=256):  # 开启 SIMD LSE 函数并提供延迟提示。
            lse_mask = S.pset(32, "PAT_ALL")  # 启用全部 FP32 lane。
            lse = S.vadd(S.vln(S.vld(l_ub[0], "NORM"), lse_mask), S.vld(m_ub[0], "NORM"), lse_mask)  # 逐 query 计算 log(l) 加 m。
            S.vsts(lse_ub[0], lse, lse_mask, "NORM_B32")  # 把每个 query 的 LSE 写入 UB。
        T.dual_copy(lse_ub[0:ROWS], LSE[mt * BR : (mt + 1) * BR])  # 将两个 AIV 的 LSE 写到指定输出 tile。

    TOTAL_TASKS = NUM_M_TILES * NUM_KV_BLOCKS  # 计算展平的 Q tile 与 KV 块组合数。
    PARTIAL_ROWS = (NUM_M_TILES + NUM_BLOCKS - 1) * BR  # 为完整 tile 和可能的核间分界预留局部结果行。
    if split_kv:  # 仅在拆分 KV 时计算槽位上界。
        PARTIAL_SLOTS = T.ceildiv(T.ceildiv(TOTAL_TASKS, NUM_BLOCKS), NUM_KV_BLOCKS) + 1  # 计算每核可能遍历的 Q tile 槽位上界。

    @T.macro  # 声明三个前向入口共用的设备主体。
    def forward(Q, K, V, O, LSE):  # 定义从分配缓冲到写回的计算。
        with T.Kernel(NUM_BLOCKS) as bx:  # 启动 NUM_BLOCKS 个执行块并取得块编号。
            Q_shared = T.alloc_l1((BR, D), dtype)  # 在 L1 暂存一个 Q tile。
            K_shared = T.alloc_l1((BC, D), dtype)  # 在 L1 暂存一个 K 块。
            V_shared = T.alloc_l1((BC, D), dtype)  # 在 L1 暂存一个 V 块。
            P_shared = T.alloc_l1((BC, BR), dtype)  # 在 L1 暂存按 key、query 排列的概率。

            qk_a_l0 = T.alloc_l0a((BC, D), dtype)  # 为 K 操作数分配 L0A。
            qk_b_l0 = T.alloc_l0b((BR, D), dtype)  # 为驻留的 Q 操作数分配 L0B。
            pv_a_l0 = T.alloc_l0a((BC, BR), dtype)  # 为概率操作数分配 L0A。
            pv_b_l0 = T.alloc_l0b((BC, D), dtype)  # 为 V 操作数分配 L0B。
            qk_acc_l0c = T.alloc_l0c((BC, BR), accum_dtype)  # 为分数结果分配 FP32 L0C。
            pv_acc_l0c = T.alloc_l0c((BR, D), accum_dtype)  # 为 PV 结果分配 FP32 L0C。

            S_ub = T.alloc_shared((BC, ROWS), accum_dtype)  # 分配每个 AIV 的 FP32 分数 UB。
            P_nz_ub = T.alloc_shared((BC + 1, ROWS), dtype)  # 分配带一行布局余量的 BF16 概率 UB。
            T.annotate_layout({P_nz_ub: make_ascend_compact_nz_layout(P_nz_ub)})  # 声明概率 UB 使用 compact NZ 布局。
            O_tmp_ub = T.alloc_shared((ROWS, D), accum_dtype)  # 分配当前块的 PV 输出 UB。
            O_ub = T.alloc_shared((ROWS, D), accum_dtype)  # 分配跨块累加的输出 UB。
            m_ub = T.alloc_shared((ROWS,), accum_dtype)  # 保存每个 query 的在线最大值。
            l_ub = T.alloc_shared((ROWS,), accum_dtype)  # 保存每个 query 的在线分母。
            alpha_ub = T.alloc_shared((ROWS,), accum_dtype)  # 保存每个 query 的重缩放系数。
            if split_kv or return_lse:  # 只在 partial 或需要返回 LSE 时分配 LSE UB。
                lse_ub = T.alloc_shared((ROWS,), accum_dtype)  # 分配当前 AIV 负责行的 LSE 缓冲。
            T.annotate_buffer_versions(  # 配置流水轮换使用的缓冲版本。
                {  # 开始缓冲版本映射。
                    K_shared: 2,  # K 的 L1 缓冲使用两版。
                    V_shared: 2,  # V 的 L1 缓冲使用两版。
                    qk_acc_l0c: 2,  # 分数 L0C 使用两版。
                    pv_acc_l0c: 2,  # PV 的 L0C 使用两版。
                    S_ub: 2,  # 分数 UB 使用两版。
                    P_nz_ub: 2,  # 概率 UB 使用两版。
                    alpha_ub: 3,  # 重缩放系数 UB 使用三版。
                    O_tmp_ub: 2,  # 当前 PV 输出 UB 使用两版。
                }  # 结束缓冲版本映射。
            )  # 完成流水缓冲配置。

            if split_kv:  # partial 路径按展平任务划分工作。
                flat_begin = bx * TOTAL_TASKS // NUM_BLOCKS  # 计算本执行块的全局任务起点。
                flat_end = (bx + 1) * TOTAL_TASKS // NUM_BLOCKS  # 计算本执行块的全局任务终点，不含该位置。
                first_tile = flat_begin // NUM_KV_BLOCKS  # 找出起点所在的 Q tile。
                tile_count = PARTIAL_SLOTS  # 使用统一的槽位上界遍历。
            else:  # direct 路径按完整 Q tile 分配任务。
                first_tile = bx * M_TILES_PER_BLOCK  # 计算本块的首个 Q tile。
                tile_count = M_TILES_PER_BLOCK  # 记录本块应处理的完整 Q tile 数。

            for local_mt in T.serial(tile_count):  # 遍历当前执行块可能处理的 Q tile。
                mt = first_tile + local_mt  # 从本地槽位还原原始 Q tile 编号。
                if split_kv:  # 拆分 KV 时只处理本核与当前 tile 相交的区间。
                    kv_begin = T.max(flat_begin - mt * NUM_KV_BLOCKS, 0)  # 计算 tile 内的 KV 开始位置并限制其不小于零。
                    kv_end = T.min(flat_end - mt * NUM_KV_BLOCKS, NUM_KV_BLOCKS)  # 计算 tile 内的 KV 结束位置并限制其不超过总块数。
                else:  # direct 处理完整 KV 区间。
                    kv_begin = 0  # 从第一个 KV 块开始。
                    kv_end = NUM_KV_BLOCKS  # 以 KV 总块数作为不包含的终点。
                if not split_kv or kv_begin < kv_end:  # direct 执行完整区间，partial 跳过空槽。
                    T.copy(Q[mt * BR : (mt + 1) * BR, 0:D], Q_shared[0:BR, 0:D])  # 从 GM 把当前 Q tile 搬入 L1。

                    T.copy(Q_shared, qk_b_l0)  # 将 Q 搬入 L0B 并在 KV 循环中复用。

                    init_m_l(m_ub, l_ub)  # 重置该 tile 的在线最大值和分母。
                    clear_O_ub(O_ub)  # 清空该 tile 的输出累加缓冲。

                    for kv in T.Pipelined(  # 启动当前 KV 区间的软件流水循环。
                        kv_end - kv_begin,  # 迭代次数为实际分配到的 KV 块数。
                        num_stages=PIPELINE_STAGES,  # 传入流水阶段数。
                        annotations={"enable_offset": True},  # 允许流水步骤使用迭代偏移。
                    ):  # 进入流水循环体。
                        kv_query_lanes(  # 调用统一的 query-lane KV 块计算。
                            kv_begin + kv,  # 将本区间的局部迭代号转换成全局 KV 块号。
                            K,  # 传入全局 K 张量。
                            V,  # 传入全局 V 张量。
                            K_shared,  # 传入 K 的 L1 暂存区。
                            V_shared,  # 传入 V 的 L1 暂存区。
                            P_shared,  # 传入概率的 L1 暂存区。
                            qk_a_l0,  # 传入分数 GEMM 的 K 操作数。
                            qk_b_l0,  # 传入常驻 L0B 的 Q 操作数。
                            pv_a_l0,  # 传入 PV 的概率操作数。
                            pv_b_l0,  # 传入 PV 的 V 操作数。
                            qk_acc_l0c,  # 传入分数 GEMM 的累加缓冲。
                            pv_acc_l0c,  # 传入 PV GEMM 的累加缓冲。
                            S_ub,  # 传入分数 UB。
                            P_nz_ub,  # 传入 compact NZ 概率 UB。
                            O_tmp_ub,  # 传入当前块的 PV 输出 UB。
                            O_ub,  # 传入历史输出累加 UB。
                            m_ub,  # 传入在线最大值 UB。
                            l_ub,  # 传入在线分母 UB。
                            alpha_ub,  # 传入重缩放系数 UB。
                        )  # 结束当前 KV 块的计算调用。

                    out_tile = mt + bx if split_kv else mt  # partial 选择 workspace 槽位，direct 选择原始 Q tile。
                    if split_kv or return_lse:  # partial 总是保存 LSE，direct 按调用参数选择。
                        store_lse(out_tile, LSE, m_ub, l_ub, lse_ub)  # 把 LSE 写入对应的槽位或输出 tile。
                    if is_cast_out:  # 判断是否需要转换为 16 位输出。
                        # Byte reinterpretation only: aliases O_ub, consumes no extra
                        # UB capacity or buffer versions.
                        O_cast_ub = T.view(O_ub, (ROWS * 2, D), dtype=out_dtype)  # 为已有输出 UB 创建共享存储的 16 位别名视图。
                        finalize_cast(out_tile, O, O_ub, O_cast_ub, l_ub)  # 归一化、转换并写回低精度结果。
                    else:  # FP32 结果归一化后即可写回。
                        finalize_fp32(out_tile, O, O_ub, l_ub)  # 将归一化后的 FP32 结果写到目标 tile。

    if split_kv:  # 拆分 KV 时构造局部输出 kernel。

        @T.prim_func  # 声明可编译的 partial 函数。
        def partial(  # 定义输出局部结果和 LSE 的入口。
            Q: T.Buffer((q_len, D), dtype),  # 声明 Q 输入。
            K: T.Buffer((kv_len, D), dtype),  # 声明 K 输入。
            V: T.Buffer((kv_len, D), dtype),  # 声明 V 输入。
            O: T.Buffer((PARTIAL_ROWS, D), accum_dtype),  # 声明 FP32 局部输出 workspace。
            LSE: T.Buffer((PARTIAL_ROWS,), accum_dtype),  # 声明每行对应的 LSE workspace。
        ):  # 结束 partial 参数声明。
            forward(Q, K, V, O, LSE)  # 展开共用前向主体。

        return partial  # 返回待编译的 partial 程序。

    if not return_lse:  # 不要求 LSE 时构造仅输出 O 的 direct kernel。

        @T.prim_func  # 声明可编译的 main 函数。
        def main(  # 定义只写 O 的 direct 入口。
            Q: T.Buffer((q_len, D), dtype),  # 声明 Q 输入。
            K: T.Buffer((kv_len, D), dtype),  # 声明 K 输入。
            V: T.Buffer((kv_len, D), dtype),  # 声明 V 输入。
            O: T.Buffer((q_len, D), out_dtype),  # 声明完整 Q 长度的最终输出。
        ):  # 结束 main 参数声明。
            forward(Q, K, V, O, O)  # 展开前向主体，最后一个 O 是未启用 LSE 时的占位。

        return main  # 返回待编译的 direct 程序。

    @T.prim_func  # 声明可编译的带 LSE direct 函数。
    def main_with_lse(  # 定义同时输出 O 和 LSE 的入口。
        Q: T.Buffer((q_len, D), dtype),  # 声明 Q 输入。
        K: T.Buffer((kv_len, D), dtype),  # 声明 K 输入。
        V: T.Buffer((kv_len, D), dtype),  # 声明 V 输入。
        O: T.Buffer((q_len, D), out_dtype),  # 声明完整 Q 长度的最终输出。
        LSE: T.Buffer((q_len,), accum_dtype),  # 声明每个 query 一个 FP32 LSE 值。
    ):  # 结束带 LSE 的入口参数声明。
        forward(Q, K, V, O, LSE)  # 展开共用前向主体并提供真实 LSE 缓冲。

    return main_with_lse  # 返回带 LSE 的 direct 程序。
