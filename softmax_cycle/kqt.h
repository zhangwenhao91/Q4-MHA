#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/nd2nz_copy.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  vector_bool init_mask = asc_create_mask_b32(PAT_ALL);
  auto zero = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), init_mask, MODE_ZEROING);
  auto initial_m = simd_inst::vdup<float>(tl::limits::kFloatNInf, init_mask, MODE_ZEROING);
  simd_inst::vsts_norm(zero, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[49472])), 0, init_mask);
  simd_inst::vsts_norm(initial_m, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[49408])), 0, init_mask);
}

__simd_vf__ inline void main_kernel_simd_vf_1(__ubuf__ uint8_t* buf_dyn_shmem) {
  vector_bool clear_mask = asc_create_mask_b32(PAT_ALL);
  auto output_zero = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), clear_mask, MODE_ZEROING);
  for (int32_t i = 0; i < 64; ++i) {
    for (int32_t _tmp = 0; _tmp < 2; ++_tmp) {
      simd_inst::vsts_norm(output_zero, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + (_tmp * 64)) + 41024)])), 0, clear_mask);
    }
  }
}

__simd_vf__ inline void main_kernel_simd_vf_3(__ubuf__ uint8_t* buf_dyn_shmem, int32_t local_mt_1, int32_t kv_1) {
  vector_bool rescale_mask = asc_create_mask_b32(PAT_ALL);
  for (int32_t i = 0; i < 64; ++i) {
    auto alpha = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((((local_mt_1 * 16) + kv_1) % 3) * 64) + i) + 49216)])), 0);
    for (int32_t _tmp = 0; _tmp < 2; ++_tmp) {
      auto prev = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + (_tmp * 64)) + 41024)])), 0);
      auto cur = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((((kv_1 + 1) & 1) * 8192) + (i * 128)) + (_tmp * 64)) + 16384)])), 0);
      auto updated = simd_inst::vadd(simd_inst::vmul(alpha, prev, rescale_mask, MODE_ZEROING), cur, rescale_mask, MODE_ZEROING);
      simd_inst::vsts_norm(updated, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + (_tmp * 64)) + 41024)])), 0, rescale_mask);
    }
  }
}

__simd_vf__ inline void main_kernel_simd_vf_2(__ubuf__ uint8_t* buf_dyn_shmem, int32_t kv_1, int32_t local_mt_1) {
  __ubuf__ void* probability_ptr = nullptr;
  vector_f32 maximum[4];
  vector_f32 sums[4];
  vector_f32 denominator;
  vector_bool mask = asc_create_mask_b32(PAT_ALL);
  auto previous_max = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[49408])), 0);
  vector_bool packed_mask = asc_create_mask_b16(PAT_VL64);
  probability_ptr = (&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((kv_1 & 1) * 8256) + 65536)]));
  maximum[0] = simd_inst::vdup<float>(tl::limits::kFloatNInf, mask, MODE_ZEROING);
  maximum[1] = simd_inst::vdup<float>(tl::limits::kFloatNInf, mask, MODE_ZEROING);
  maximum[2] = simd_inst::vdup<float>(tl::limits::kFloatNInf, mask, MODE_ZEROING);
  maximum[3] = simd_inst::vdup<float>(tl::limits::kFloatNInf, mask, MODE_ZEROING);
  for (int32_t _tmp = 0; _tmp < 32; ++_tmp) {
    auto score = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((kv_1 & 1) * 8192) + (_tmp * 256))])), 0);
    maximum[0] = simd_inst::vmax(maximum[0], score, mask, MODE_ZEROING);
    auto score_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((kv_1 & 1) * 8192) + (_tmp * 256)) + 64)])), 0);
    maximum[1] = simd_inst::vmax(maximum[1], score_1, mask, MODE_ZEROING);
    auto score_2 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((kv_1 & 1) * 8192) + (_tmp * 256)) + 128)])), 0);
    maximum[2] = simd_inst::vmax(maximum[2], score_2, mask, MODE_ZEROING);
    auto score_3 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((kv_1 & 1) * 8192) + (_tmp * 256)) + 192)])), 0);
    maximum[3] = simd_inst::vmax(maximum[3], score_3, mask, MODE_ZEROING);
  }
  auto maximum01 = simd_inst::vmax(maximum[0], maximum[1], mask, MODE_ZEROING);
  auto maximum23 = simd_inst::vmax(maximum[2], maximum[3], mask, MODE_ZEROING);
  auto scaled_max = simd_inst::vmuls(simd_inst::vmax(maximum01, maximum23, mask, MODE_ZEROING), float(0x1.6a09e667f3bccp-4f/*8.838835e-02*/), mask, MODE_ZEROING);
  auto next_max = simd_inst::vmax(previous_max, scaled_max, mask, MODE_ZEROING);
  auto alpha = simd_inst::vexpdif(previous_max, next_max, mask);
  simd_inst::vsts_norm(next_max, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[49408])), 0, mask);
  simd_inst::vsts_norm(alpha, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((((local_mt_1 * 16) + kv_1) % 3) * 64) + 49216)])), 0, mask);
  sums[0] = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
  sums[1] = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
  sums[2] = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
  sums[3] = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
  for (int32_t _tmp_1 = 0; _tmp_1 < 32; ++_tmp_1) {
    auto value = simd_inst::vmuls(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((kv_1 & 1) * 8192) + (_tmp_1 * 256))])), 0), float(0x1.6a09e667f3bccp-4f/*8.838835e-02*/), mask, MODE_ZEROING);
    auto probability = simd_inst::vexpdif(value, next_max, mask);
    sums[0] = simd_inst::vadd(sums[0], probability, mask, MODE_ZEROING);
    auto cast = simd_inst::vcvt<bfloat16_t>(probability, mask, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    auto packed_bits = simd_inst::vpack<uint16_t>((*(vector_u32 *)(&(cast))), LOWER);
    probability_ptr = simd_inst::vsstb((*(vector_bf16 *)(&(packed_bits))), (__ubuf__ bfloat16_t*)probability_ptr, 8454145, packed_mask, POST_UPDATE);
    auto value_1 = simd_inst::vmuls(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((kv_1 & 1) * 8192) + (_tmp_1 * 256)) + 64)])), 0), float(0x1.6a09e667f3bccp-4f/*8.838835e-02*/), mask, MODE_ZEROING);
    auto probability_1 = simd_inst::vexpdif(value_1, next_max, mask);
    sums[1] = simd_inst::vadd(sums[1], probability_1, mask, MODE_ZEROING);
    auto cast_1 = simd_inst::vcvt<bfloat16_t>(probability_1, mask, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    auto packed_bits_1 = simd_inst::vpack<uint16_t>((*(vector_u32 *)(&(cast_1))), LOWER);
    probability_ptr = simd_inst::vsstb((*(vector_bf16 *)(&(packed_bits_1))), (__ubuf__ bfloat16_t*)probability_ptr, 8454145, packed_mask, POST_UPDATE);
    auto value_2 = simd_inst::vmuls(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((kv_1 & 1) * 8192) + (_tmp_1 * 256)) + 128)])), 0), float(0x1.6a09e667f3bccp-4f/*8.838835e-02*/), mask, MODE_ZEROING);
    auto probability_2 = simd_inst::vexpdif(value_2, next_max, mask);
    sums[2] = simd_inst::vadd(sums[2], probability_2, mask, MODE_ZEROING);
    auto cast_2 = simd_inst::vcvt<bfloat16_t>(probability_2, mask, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    auto packed_bits_2 = simd_inst::vpack<uint16_t>((*(vector_u32 *)(&(cast_2))), LOWER);
    probability_ptr = simd_inst::vsstb((*(vector_bf16 *)(&(packed_bits_2))), (__ubuf__ bfloat16_t*)probability_ptr, 8454145, packed_mask, POST_UPDATE);
    auto value_3 = simd_inst::vmuls(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((kv_1 & 1) * 8192) + (_tmp_1 * 256)) + 192)])), 0), float(0x1.6a09e667f3bccp-4f/*8.838835e-02*/), mask, MODE_ZEROING);
    auto probability_3 = simd_inst::vexpdif(value_3, next_max, mask);
    sums[3] = simd_inst::vadd(sums[3], probability_3, mask, MODE_ZEROING);
    auto cast_3 = simd_inst::vcvt<bfloat16_t>(probability_3, mask, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
    auto packed_bits_3 = simd_inst::vpack<uint16_t>((*(vector_u32 *)(&(cast_3))), LOWER);
    probability_ptr = simd_inst::vsstb((*(vector_bf16 *)(&(packed_bits_3))), (__ubuf__ bfloat16_t*)probability_ptr, 8454145, packed_mask, POST_UPDATE);
  }
  auto sum01 = simd_inst::vadd(sums[0], sums[1], mask, MODE_ZEROING);
  auto sum23 = simd_inst::vadd(sums[2], sums[3], mask, MODE_ZEROING);
  auto block_sum = simd_inst::vadd(sum01, sum23, mask, MODE_ZEROING);
  denominator = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[49472])), 0);
  simd_inst::vmadd((&(denominator)), alpha, block_sum, mask, MODE_ZEROING);
  simd_inst::vsts_norm(denominator, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[49472])), 0, mask);
}

__simd_vf__ inline void main_kernel_simd_vf_4(__ubuf__ uint8_t* buf_dyn_shmem) {
  vector_bool normalize_mask = asc_create_mask_b32(PAT_ALL);
  for (int32_t i = 0; i < 64; ++i) {
    auto denominator = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(i + 49472)])), 0);
    for (int32_t _tmp = 0; _tmp < 2; ++_tmp) {
      auto normalized = simd_inst::vdiv(simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + (_tmp * 64)) + 41024)])), 0), denominator, normalize_mask, MODE_ZEROING);
      simd_inst::vsts_norm(normalized, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((i * 128) + (_tmp * 64)) + 41024)])), 0, normalize_mask);
    }
  }
}
