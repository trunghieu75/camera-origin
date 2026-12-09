// Pi 5 SDOT GEMM v2: same packed weights, same INT8 codes, same epilogue as
// pi5_int8_dot.cpp / pi5_int8_dot_grouped.cpp, so outputs are bit-identical
// (integer accumulation is exact in any order; float epilogue unchanged:
// float(sum + correction) * multiplier, then + bias, no FMA contraction).
// Changes: (1) activations are converted u8 -> s8 (x ^ 0x80) once per call
// instead of in every 4x4 micro-tile; (2) K is processed in L1-sized blocks
// (kblock), integer partial sums kept in a per-thread scratch tile;
// (3) configurable tile size.  kblock == 0 means the whole K at once.
// Build (Pi): g++ -O3 -march=armv8.2-a+dotprod -fopenmp -ffp-contract=off -shared -fPIC
#include <arm_neon.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

template <bool GROUPED>
static int gemm_v2(const uint8_t* a, const int8_t* packed_b, const int32_t* column_sums, const float* multipliers,
                   const float* bias, float* output, const int32_t* zero_points, int zero_point, int m, int k, int n,
                   int group_rows, int threads, int kblock, int tile_m, int tile_n) {
  if (m <= 0 || k <= 0 || n <= 0 || k % 16 || n % 4 || threads < 1 || threads > 4) return -1;
  if (GROUPED && group_rows != 64) return -1;
  if (!GROUPED && (zero_point < 0 || zero_point > 255)) return -1;
  if (kblock == 0) kblock = k;
  if (kblock % 16 || kblock <= 0 || tile_m % 4 || tile_n % 4 || tile_m <= 0 || tile_n <= 0) return -1;
  if (GROUPED && 64 % tile_m != 0 && tile_m % 64 != 0) return -1;
  // (1) one-time sign flip of the activation codes (u8 - 128 as s8), parallel.
  std::vector<int8_t> as((size_t)m * k);
  {
    const int64_t total = (int64_t)m * k;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int64_t i = 0; i < total; i += 4096) {
      const int64_t e = std::min(total, i + 4096);
      int64_t j = i;
      const uint8x16_t flip = vdupq_n_u8(128);
      for (; j + 16 <= e; j += 16) vst1q_s8(&as[j], vreinterpretq_s8_u8(veorq_u8(vld1q_u8(a + j), flip)));
      for (; j < e; ++j) as[j] = (int8_t)(a[j] ^ 128);
    }
  }
  const int mt = (m + tile_m - 1) / tile_m, nt = (n + tile_n - 1) / tile_n;
  #pragma omp parallel num_threads(threads)
  {
    std::vector<int32_t> acc((size_t)tile_m * tile_n);
    #pragma omp for collapse(2) schedule(static)
    for (int mi = 0; mi < mt; ++mi) for (int ni = 0; ni < nt; ++ni) {
      const int r_begin = mi * tile_m, r_end = std::min(m, r_begin + tile_m);
      const int c_begin = ni * tile_n, c_end = std::min(n, c_begin + tile_n);
      std::memset(acc.data(), 0, sizeof(int32_t) * acc.size());
      for (int k0 = 0; k0 < k; k0 += kblock) {
        const int k1 = std::min(k, k0 + kblock);
        for (int row = r_begin; row < r_end; row += 4) {
          const int rr[4] = {row, std::min(row + 1, m - 1), std::min(row + 2, m - 1), std::min(row + 3, m - 1)};
          const int8_t* a0p = &as[(size_t)rr[0] * k];
          const int8_t* a1p = &as[(size_t)rr[1] * k];
          const int8_t* a2p = &as[(size_t)rr[2] * k];
          const int8_t* a3p = &as[(size_t)rr[3] * k];
          for (int col = c_begin; col < c_end; col += 4) {
            int32x4_t c00 = {}, c01 = {}, c02 = {}, c03 = {};
            int32x4_t c10 = {}, c11 = {}, c12 = {}, c13 = {};
            int32x4_t c20 = {}, c21 = {}, c22 = {}, c23 = {};
            int32x4_t c30 = {}, c31 = {}, c32 = {}, c33 = {};
            const int8_t* bp = packed_b + (int64_t)(col / 4) * k * 4 + (int64_t)k0 * 4;
            for (int p = k0; p < k1; p += 16, bp += 64) {
              const int8x16_t x0 = vld1q_s8(a0p + p), x1 = vld1q_s8(a1p + p), x2 = vld1q_s8(a2p + p), x3 = vld1q_s8(a3p + p);
              const int8x16_t b0 = vld1q_s8(bp), b1 = vld1q_s8(bp + 16), b2 = vld1q_s8(bp + 32), b3 = vld1q_s8(bp + 48);
              c00 = vdotq_s32(c00, x0, b0); c01 = vdotq_s32(c01, x0, b1); c02 = vdotq_s32(c02, x0, b2); c03 = vdotq_s32(c03, x0, b3);
              c10 = vdotq_s32(c10, x1, b0); c11 = vdotq_s32(c11, x1, b1); c12 = vdotq_s32(c12, x1, b2); c13 = vdotq_s32(c13, x1, b3);
              c20 = vdotq_s32(c20, x2, b0); c21 = vdotq_s32(c21, x2, b1); c22 = vdotq_s32(c22, x2, b2); c23 = vdotq_s32(c23, x2, b3);
              c30 = vdotq_s32(c30, x3, b0); c31 = vdotq_s32(c31, x3, b1); c32 = vdotq_s32(c32, x3, b2); c33 = vdotq_s32(c33, x3, b3);
            }
            int32_t* t = &acc[(size_t)(row - r_begin) * tile_n + (col - c_begin)];
            const int32x4_t s0 = {vaddvq_s32(c00), vaddvq_s32(c01), vaddvq_s32(c02), vaddvq_s32(c03)};
            const int32x4_t s1 = {vaddvq_s32(c10), vaddvq_s32(c11), vaddvq_s32(c12), vaddvq_s32(c13)};
            const int32x4_t s2 = {vaddvq_s32(c20), vaddvq_s32(c21), vaddvq_s32(c22), vaddvq_s32(c23)};
            const int32x4_t s3 = {vaddvq_s32(c30), vaddvq_s32(c31), vaddvq_s32(c32), vaddvq_s32(c33)};
            vst1q_s32(t, vaddq_s32(vld1q_s32(t), s0));
            vst1q_s32(t + tile_n, vaddq_s32(vld1q_s32(t + tile_n), s1));
            vst1q_s32(t + 2 * tile_n, vaddq_s32(vld1q_s32(t + 2 * tile_n), s2));
            vst1q_s32(t + 3 * tile_n, vaddq_s32(vld1q_s32(t + 3 * tile_n), s3));
          }
        }
      }
      // epilogue identical to the v1 kernels
      for (int row = r_begin; row < r_end; ++row) {
        const int zp = GROUPED ? zero_points[row / group_rows] : zero_point;
        const float* mult = GROUPED ? multipliers + (int64_t)(row / group_rows) * n : multipliers;
        for (int col = c_begin; col < c_end; col += 4) {
          const int32x4_t correction = vmulq_n_s32(vld1q_s32(column_sums + col), 128 - zp);
          const float32x4_t scale = vld1q_f32(mult + col), offset = vld1q_f32(bias + col);
          const int32x4_t s = vld1q_s32(&acc[(size_t)(row - r_begin) * tile_n + (col - c_begin)]);
          vst1q_f32(output + (int64_t)row * n + col, vaddq_f32(vmulq_f32(vcvtq_f32_s32(vaddq_s32(s, correction)), scale), offset));
        }
      }
    }
  }
  return 0;
}

extern "C" int depthpro_dot_u8s8_v2(const uint8_t* a, const int8_t* packed_b, const int32_t* column_sums,
                                    const float* multipliers, const float* bias, float* output, int m, int k, int n,
                                    int zero_point, int threads, int kblock, int tile_m, int tile_n) {
  return gemm_v2<false>(a, packed_b, column_sums, multipliers, bias, output, nullptr, zero_point, m, k, n, 0, threads,
                        kblock, tile_m, tile_n);
}

extern "C" int depthpro_dot_u8s8_grouped_v2(const uint8_t* a, const int8_t* packed_b, const int32_t* column_sums,
                                            const float* multipliers, const float* bias, float* output,
                                            const int32_t* zero_points, int m, int k, int n, int group_rows,
                                            int threads, int kblock, int tile_m, int tile_n) {
  return gemm_v2<true>(a, packed_b, column_sums, multipliers, bias, output, zero_points, 0, m, k, n, group_rows,
                       threads, kblock, tile_m, tile_n);
}
