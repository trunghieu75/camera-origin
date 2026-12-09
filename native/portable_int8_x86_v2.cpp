// Laptop (x86 AVX2) INT8 GEMM v2 for the Pi integer convention, register-tiled.
//
// Same arithmetic as portable_int8_x86.cpp / portable_int8_x86_grouped.cpp:
//   acc(int32) = sum_k (a_u8 - 128) * w_s8  +  (128 - zero) * sum_k w_s8      (exact integers)
//   out = float(acc) * multiplier + bias                                        (same FP32 epilogue)
// Integer accumulation is exact in any order, so the result is bit-identical as long as the
// epilogue is (EPI_FMA selects a fused epilogue only if the reference DLL was built that way).
//
// Weights are packed once: for each 16-column block and each k pair, 32 bytes
//   [w[c+0][2p], w[c+0][2p+1], ..., w[c+7][2p+1] | w[c+8][2p], ..., w[c+15][2p+1]]
// so one sign-extended half times a broadcast (a[2p], a[2p+1]) pair yields 8 column partial sums.
// Build: g++ -O3 -mavx2 -mfma -ffp-contract=off -shared -o native/portable_int8_x86_v2.dll native/portable_int8_x86_v2.cpp
#include <immintrin.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <thread>
#include <vector>
#include <atomic>

#define EXPORT extern "C" __declspec(dllexport)

static const int NB = 16;     // columns per register block
static const int MR = 6;      // rows per register tile
static const int MC = 96;     // rows per cache block (multiple of MR)
static const int NC = 128;    // columns per cache block (multiple of NB)
static const int KC = 512;    // k per cache block (even)

EXPORT int v2_pack(const int8_t* w, int k, int n, int8_t* packed) {
  if (k <= 0 || n <= 0 || k % 2 || n % NB) return -1;
  const int kp = k / 2;
  for (int cb = 0; cb < n / NB; ++cb)
    for (int p = 0; p < kp; ++p) {
      int8_t* dst = packed + ((int64_t)cb * kp + p) * 32;
      for (int j = 0; j < NB; ++j) {
        const int8_t* row = w + (int64_t)(cb * NB + j) * k + 2 * p;
        dst[2 * j] = row[0]; dst[2 * j + 1] = row[1];
      }
    }
  return 0;
}

// rows x 16 columns, k range [p0, p1) in pairs; accumulate into int32 tile c (ldc = NC)
template <int R>
static inline void micro(const int16_t* a, int lda, const int8_t* bp, int p0, int p1, int32_t* c, int ldc) {
  __m256i acc[R][2];
  for (int r = 0; r < R; ++r) { acc[r][0] = _mm256_loadu_si256((const __m256i*)(c + r * ldc)); acc[r][1] = _mm256_loadu_si256((const __m256i*)(c + r * ldc + 8)); }
  const int8_t* b = bp + (int64_t)p0 * 32;
  for (int p = p0; p < p1; ++p, b += 32) {
    __m256i raw = _mm256_loadu_si256((const __m256i*)b);
    __m256i b0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(raw));
    __m256i b1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(raw, 1));
    for (int r = 0; r < R; ++r) {
      int32_t pair; std::memcpy(&pair, a + (int64_t)r * lda + 2 * p, 4);
      __m256i av = _mm256_set1_epi32(pair);
      acc[r][0] = _mm256_add_epi32(acc[r][0], _mm256_madd_epi16(av, b0));
      acc[r][1] = _mm256_add_epi32(acc[r][1], _mm256_madd_epi16(av, b1));
    }
  }
  for (int r = 0; r < R; ++r) { _mm256_storeu_si256((__m256i*)(c + r * ldc), acc[r][0]); _mm256_storeu_si256((__m256i*)(c + r * ldc + 8), acc[r][1]); }
}

static inline void micro_any(int rows, const int16_t* a, int lda, const int8_t* bp, int p0, int p1, int32_t* c, int ldc) {
  switch (rows) {
    case 6: micro<6>(a, lda, bp, p0, p1, c, ldc); break;
    case 5: micro<5>(a, lda, bp, p0, p1, c, ldc); break;
    case 4: micro<4>(a, lda, bp, p0, p1, c, ldc); break;
    case 3: micro<3>(a, lda, bp, p0, p1, c, ldc); break;
    case 2: micro<2>(a, lda, bp, p0, p1, c, ldc); break;
    default: micro<1>(a, lda, bp, p0, p1, c, ldc); break;
  }
}

// a: m x k uint8 (quint8 raw). Row r belongs to group r / group_rows with its own zero point and
// multiplier row (multipliers: groups x n). Non-grouped call: group_rows = m, one zero, n multipliers.
EXPORT int v2_dot(const uint8_t* a, const int8_t* packed, const int32_t* sums, const float* multipliers,
                  const float* bias, float* out, const int32_t* zero_points,
                  int m, int k, int n, int group_rows, int threads) {
  if (m <= 0 || k <= 0 || n <= 0 || k % 2 || n % NB || group_rows <= 0 || threads < 1 || threads > 64) return -1;
  const int groups = (m + group_rows - 1) / group_rows;
  for (int g = 0; g < groups; ++g) if (zero_points[g] < 0 || zero_points[g] > 255) return -2;
  int16_t* a16 = (int16_t*)std::malloc((size_t)m * k * sizeof(int16_t));
  if (!a16) return -3;
  auto run = [&](auto&& body) {  // body(worker) ; worker 0 runs on the calling thread
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(body, t);
    body(0);
    for (auto& th : pool) th.join();
  };
  run([&](int t) {
  for (int r = t; r < m; r += threads) {
    const uint8_t* src = a + (int64_t)r * k; int16_t* dst = a16 + (int64_t)r * k;
    int q = 0;
    for (; q + 16 <= k; q += 16) {
      __m128i x = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(src + q)), _mm_set1_epi8((char)0x80));
      _mm256_storeu_si256((__m256i*)(dst + q), _mm256_cvtepi8_epi16(x));
    }
    for (; q < k; ++q) dst[q] = (int16_t)((int)src[q] - 128);
  }
  });
  const int kp = k / 2, mt = (m + MC - 1) / MC, nt = n / NC + (n % NC ? 1 : 0);
  std::atomic<int> next(0);
  run([&](int) {
    alignas(32) static thread_local int32_t tile[MC * NC];
    for (int task = next++; task < mt * nt; task = next++) {
      const int mi = task / nt, ni = task % nt;
      const int r0 = mi * MC, rows = std::min(MC, m - r0);
      const int c0 = ni * NC, cols = std::min(NC, n - c0);
      std::memset(tile, 0, sizeof(tile));
      for (int pk = 0; pk < kp; pk += KC / 2) {
        const int pe = std::min(kp, pk + KC / 2);
        for (int cb = 0; cb < cols / NB; ++cb) {
          const int8_t* bp = packed + (int64_t)((c0 / NB) + cb) * kp * 32;
          for (int r = 0; r < rows; r += MR)
            micro_any(std::min(MR, rows - r), a16 + (int64_t)(r0 + r) * k, k, bp, pk, pe, tile + r * NC + cb * NB, NC);
        }
      }
      for (int r = 0; r < rows; ++r) {
        const int row = r0 + r, g = row / group_rows; const int32_t zfix = 128 - zero_points[g];
        const float* mul = multipliers + (int64_t)g * n;
        float* o = out + (int64_t)row * n;
        for (int j = 0; j < cols; ++j) {
          const int c = c0 + j;
          const int32_t acc = tile[r * NC + j] + zfix * sums[c];
#ifdef EPI_FMA
          o[c] = std::fma(float(acc), mul[c], bias[c]);
#else
          const float prod = float(acc) * mul[c];
          o[c] = prod + bias[c];
#endif
        }
      }
    }
  });
  std::free(a16);
  return 0;
}
