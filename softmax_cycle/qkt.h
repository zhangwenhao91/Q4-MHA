#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/nd2nz_copy.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  vector_bool init_mask = asc_create_mask_b32(PAT_ALL);
  auto zero = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), init_mask, MODE_ZEROING);
  auto initial_m = simd_inst::vdup<float>(tl::limits::kFloatNInf, init_mask, MODE_ZEROING);
  simd_inst::vsts_norm(zero, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[57728])), 0, init_mask);
  simd_inst::vsts_norm(initial_m, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[57664])), 0, init_mask);
}

__simd_vf__ inline void main_kernel_simd_vf_1(__ubuf__ uint8_t* buf_dyn_shmem) {
  vector_bool clear_mask = asc_create_mask_b32(PAT_ALL);
  auto output_zero = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), clear_mask, MODE_ZEROING);
  for (int32_t i = 0; i < 64; ++i) {
    for (int32_t _tmp = 0; _tmp < 2; ++_tmp) {
      simd_inst::vsts_norm(output_zero, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + (_tmp * 64)) + 49280)])), 0, clear_mask);
    }
  }
}

__simd_vf__ inline void main_kernel_simd_vf_3(__ubuf__ uint8_t* buf_dyn_shmem, int32_t local_mt_1, int32_t kv_1) {
  vector_bool rescale_mask = asc_create_mask_b32(PAT_ALL);
  for (int32_t i = 0; i < 64; ++i) {
    auto alpha = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((((local_mt_1 * 16) + kv_1) % 3) * 64) + i) + 57472)])), 0);
    for (int32_t _tmp = 0; _tmp < 2; ++_tmp) {
      auto prev = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + (_tmp * 64)) + 49280)])), 0);
      auto cur = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((((kv_1 + 1) & 1) * 8192) + (i * 128)) + (_tmp * 64)) + 24576)])), 0);
      auto updated = simd_inst::vadd(simd_inst::vmul(alpha, prev, rescale_mask, MODE_ZEROING), cur, rescale_mask, MODE_ZEROING);
      simd_inst::vsts_norm(updated, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + (_tmp * 64)) + 49280)])), 0, rescale_mask);
    }
  }
}

__simd_vf__ inline void main_kernel_simd_vf_2(__ubuf__ uint8_t* buf_dyn_shmem, int32_t kv_1, int32_t local_mt_1) {
  __ubuf__ void* dst_nz_ptr = nullptr;
  vector_bool softmax_full = asc_create_mask_b32(PAT_ALL);
  vector_bool softmax_one = asc_create_mask_b32(PAT_VL1);
  vector_bool softmax_b16 = asc_create_mask_b16(PAT_VL128);
  dst_nz_ptr = (&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((kv_1 & 1) * 8320) + 81920)]));
  simd_inst::vsts_norm(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[57664])), 0), (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[57792])), 0, softmax_full);
  for (int32_t _tmp = 0; _tmp < 32; ++_tmp) {
    auto s00 = simd_inst::vmuls(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((((local_mt_1 * 16) + kv_1) % 3) * 8192) + (_tmp * 256))])), 0), float(0x1.6a09e667f3bccp-4f/*8.838835e-02*/), softmax_full, MODE_ZEROING);
    auto s01 = simd_inst::vmuls(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((((local_mt_1 * 16) + kv_1) % 3) * 8192) + (_tmp * 256)) + 64)])), 0), float(0x1.6a09e667f3bccp-4f/*8.838835e-02*/), softmax_full, MODE_ZEROING);
    auto s10 = simd_inst::vmuls(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((((local_mt_1 * 16) + kv_1) % 3) * 8192) + (_tmp * 256)) + 128)])), 0), float(0x1.6a09e667f3bccp-4f/*8.838835e-02*/), softmax_full, MODE_ZEROING);
    auto s11 = simd_inst::vmuls(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((((local_mt_1 * 16) + kv_1) % 3) * 8192) + (_tmp * 256)) + 192)])), 0), float(0x1.6a09e667f3bccp-4f/*8.838835e-02*/), softmax_full, MODE_ZEROING);
    simd_inst::vsts_norm(s00, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((((local_mt_1 * 16) + kv_1) % 3) * 8192) + (_tmp * 256))])), 0, softmax_full);
    simd_inst::vsts_norm(s01, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((((local_mt_1 * 16) + kv_1) % 3) * 8192) + (_tmp * 256)) + 64)])), 0, softmax_full);
    simd_inst::vsts_norm(s10, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((((local_mt_1 * 16) + kv_1) % 3) * 8192) + (_tmp * 256)) + 128)])), 0, softmax_full);
    simd_inst::vsts_norm(s11, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((((local_mt_1 * 16) + kv_1) % 3) * 8192) + (_tmp * 256)) + 192)])), 0, softmax_full);
    auto max0 = simd_inst::vcmax(simd_inst::vmax(s00, s01, softmax_full, MODE_ZEROING), softmax_full, MODE_ZEROING);
    auto max1 = simd_inst::vcmax(simd_inst::vmax(s10, s11, softmax_full, MODE_ZEROING), softmax_full, MODE_ZEROING);
    simd_inst::vsts_1st(max0, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_tmp * 2) + 57664)])), 0, softmax_one);
    simd_inst::vsts_1st(max1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_tmp * 2) + 57665)])), 0, softmax_one);
  }
  simd_inst::mem_bar(VST_VLD);
  auto merged_max = simd_inst::vmax(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[57664])), 0), simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[57792])), 0), softmax_full, MODE_ZEROING);
  simd_inst::vsts_norm(merged_max, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[57664])), 0, softmax_full);
  simd_inst::mem_bar(VST_VLD);
  for (int32_t _tmp_1 = 0; _tmp_1 < 32; ++_tmp_1) {
    auto max0_1 = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_tmp_1 * 2) + 57664)])), 0);
    auto max1_1 = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_tmp_1 * 2) + 57665)])), 0);
    auto v = simd_inst::vld_x2<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((((local_mt_1 * 16) + kv_1) % 3) * 8192) + (_tmp_1 * 256))])), DINTLV_B32);
    auto v_1 = simd_inst::vld_x2<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((((local_mt_1 * 16) + kv_1) % 3) * 8192) + (_tmp_1 * 256)) + 128)])), DINTLV_B32);
    auto e00 = simd_inst::vexpdif(v.v0, max0_1, softmax_full);
    auto e10 = simd_inst::vexpdif(v_1.v0, max1_1, softmax_full);
    auto e01 = simd_inst::vexpdif(v.v1, max0_1, softmax_full);
    auto e11 = simd_inst::vexpdif(v_1.v1, max1_1, softmax_full);
    auto row_sum0 = simd_inst::vcadd(simd_inst::vadd(e00, e01, softmax_full, MODE_ZEROING), softmax_full, MODE_ZEROING);
    auto row_sum1 = simd_inst::vcadd(simd_inst::vadd(e10, e11, softmax_full, MODE_ZEROING), softmax_full, MODE_ZEROING);
    simd_inst::vsts_1st(row_sum0, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_tmp_1 * 2) + 57856)])), 0, softmax_one);
    simd_inst::vsts_1st(row_sum1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_tmp_1 * 2) + 57857)])), 0, softmax_one);
    auto even_bf16_0 = simd_inst::vcvt<bfloat16_t>(e00, softmax_full, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
    auto even_bf16_1 = simd_inst::vcvt<bfloat16_t>(e10, softmax_full, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING);
    auto odd_bf16_0 = simd_inst::vcvt<bfloat16_t>(e01, softmax_full, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
    auto odd_bf16_1 = simd_inst::vcvt<bfloat16_t>(e11, softmax_full, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING);
    auto merged_bits0 = simd_inst::vor((*(vector_u16 *)(&(even_bf16_0))), (*(vector_u16 *)(&(odd_bf16_0))), softmax_b16, MODE_ZEROING);
    auto merged_bits1 = simd_inst::vor((*(vector_u16 *)(&(even_bf16_1))), (*(vector_u16 *)(&(odd_bf16_1))), softmax_b16, MODE_ZEROING);
    dst_nz_ptr = simd_inst::vsstb((*(vector_bf16 *)(&(merged_bits0))), (__ubuf__ bfloat16_t*)dst_nz_ptr, 4259841, softmax_b16, POST_UPDATE);
    dst_nz_ptr = simd_inst::vsstb((*(vector_bf16 *)(&(merged_bits1))), (__ubuf__ bfloat16_t*)dst_nz_ptr, 4259841, softmax_b16, POST_UPDATE);
  }
  simd_inst::mem_bar(VST_VLD);
  auto alpha_reg = simd_inst::vexpdif(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[57792])), 0), simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[57664])), 0), softmax_full);
  simd_inst::vsts_norm(alpha_reg, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((((local_mt_1 * 16) + kv_1) % 3) * 64) + 57472)])), 0, softmax_full);
  auto l_scaled = simd_inst::vmul(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[57728])), 0), alpha_reg, softmax_full, MODE_ZEROING);
  auto l_updated = simd_inst::vadd(l_scaled, simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[57856])), 0), softmax_full, MODE_ZEROING);
  simd_inst::vsts_norm(l_updated, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[57728])), 0, softmax_full);
}

__simd_vf__ inline void main_kernel_simd_vf_4(__ubuf__ uint8_t* buf_dyn_shmem) {
  vector_bool normalize_mask = asc_create_mask_b32(PAT_ALL);
  for (int32_t i = 0; i < 64; ++i) {
    auto denominator = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(i + 57728)])), 0);
    for (int32_t _tmp = 0; _tmp < 2; ++_tmp) {
      auto normalized = simd_inst::vdiv(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + (_tmp * 64)) + 49280)])), 0), denominator, normalize_mask, MODE_ZEROING);
      simd_inst::vsts_norm(normalized, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + (_tmp * 64)) + 49280)])), 0, normalize_mask);
    }
  }
}
