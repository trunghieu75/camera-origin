// Experimental Pi 5 (Cortex-A76) attention kernel: softmax(Q K^T * scale) V.
// FP16 storage and FP16 NEON multiply-add (8 lanes); partial sums are merged
// into FP32 every `merge` head dims (Q.K) and every `merge_pv` keys (P.V).
// Row max, exp, row sum and normalisation are FP32. Head dim must be 64.
// A76 has no FHM (FP16->FP32 widening FMA), hence the periodic FP32 merge.
// Build (Pi): g++ -O3 -march=armv8.2-a+fp16 -fopenmp -ffp-contract=off -shared -fPIC
#include <arm_neon.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

static inline float32x4_t exp_ps(float32x4_t x) {  // Cephes-style, rel. err ~1e-7
  x = vmaxq_f32(x, vdupq_n_f32(-87.3f));
  x = vminq_f32(x, vdupq_n_f32(88.3f));
  float32x4_t fx = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
  float32x4_t r = vfmsq_f32(x, fx, vdupq_n_f32(0.693359375f));
  r = vfmsq_f32(r, fx, vdupq_n_f32(-2.12194440e-4f));
  float32x4_t y = vdupq_n_f32(1.9875691500E-4f);
  y = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), y, r);
  y = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), y, r);
  y = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), y, r);
  y = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), y, r);
  y = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), y, r);
  y = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.f)), y, vmulq_f32(r, r));
  int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
  return vmulq_f32(y, vreinterpretq_f32_s32(e));
}

#ifdef PHASE_PROFILE
#include <chrono>
#include <atomic>
static std::atomic<long long> g_phase[6];
static inline long long now_ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
#define PT(x) long long x = now_ns();
#define PADD(i,a,b) g_phase[i] += (b) - (a);
extern "C" void depthpro_attention_f16_phases(long long* out){for(int i=0;i<6;++i){out[i]=g_phase[i].load();g_phase[i]=0;}}
#else
#define PT(x)
#define PADD(i,a,b)
#endif
#ifdef FAST_SOFTMAX
static inline float32x4_t exp2_fast(float32x4_t x) {  // e^x via 2^x, degree-5 poly on [-0.5,0.5]
  x = vmaxq_f32(x, vdupq_n_f32(-87.f));
  float32x4_t t = vmulq_n_f32(x, 1.44269504088896341f);
  float32x4_t fi = vrndnq_f32(t);
  float32x4_t f = vsubq_f32(t, fi);
  float32x4_t p = vdupq_n_f32(1.3333558e-3f);
  p = vfmaq_f32(vdupq_n_f32(9.6181291e-3f), p, f);
  p = vfmaq_f32(vdupq_n_f32(5.5504109e-2f), p, f);
  p = vfmaq_f32(vdupq_n_f32(2.4022651e-1f), p, f);
  p = vfmaq_f32(vdupq_n_f32(6.9314718e-1f), p, f);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, f);
  int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fi), vdupq_n_s32(127)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(e));
}
#endif
#define LANES8(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)

extern "C" int depthpro_attention_f16(const float* q, const float* k, const float* v, float* out,
                                      int bh, int n, int d, float scale, int merge, int merge_pv, int threads) {
  auto ok = [](int m) { return m == 8 || m == 16 || m == 32 || m == 64 || m == 128; };
  if (bh < 1 || n < 1 || d != 64 || threads < 1 || threads > 4 || !ok(merge) || merge > 64 || !ok(merge_pv)) return -1;
  const int np = (n + 15) / 16 * 16;
  #pragma omp parallel num_threads(threads)
  {
    std::vector<float16_t> kt((size_t)64 * np), vv((size_t)np * 64), qh(4 * 64), ph((size_t)4 * np);
    std::vector<float> s((size_t)4 * np), o(4 * 64), rowsum(4);
    #pragma omp for schedule(static)
    for (int job = 0; job < bh; ++job) {
      const float* Q = q + (size_t)job * n * 64;
      const float* K = k + (size_t)job * n * 64;
      const float* V = v + (size_t)job * n * 64;
      float* O = out + (size_t)job * n * 64;
      PT(t_prep0)
      // K^T (head dim major, keys contiguous) and V row-major, FP16, zero padded.
      for (int c = 0; c < 64; ++c)
        for (int j = 0; j < np; ++j) kt[(size_t)c * np + j] = j < n ? (float16_t)K[(size_t)j * 64 + c] : (float16_t)0.f;
      for (int j = 0; j < np; ++j)
        for (int c = 0; c < 64; c += 8) {
          float16x8_t value = vdupq_n_f16(0);
          if (j < n) value = vcombine_f16(vcvt_f16_f32(vld1q_f32(V + (size_t)j * 64 + c)),
                                         vcvt_f16_f32(vld1q_f32(V + (size_t)j * 64 + c + 4)));
          vst1q_f16(&vv[(size_t)j * 64 + c], value);
        }
      PT(t_prep1) PADD(0,t_prep0,t_prep1)
      for (int i0 = 0; i0 < n; i0 += 4) {
        const int rows = std::min(4, n - i0);
        PT(t0)
        for (int r = 0; r < 4; ++r) {
          const int ii = i0 + std::min(r, rows - 1);
          for (int c = 0; c < 64; c += 4)
            vst1_f16(&qh[r * 64 + c], vcvt_f16_f32(vmulq_n_f32(vld1q_f32(Q + (size_t)ii * 64 + c), scale)));
        }
        PT(t1) PADD(1,t0,t1)
        // Scores: 4 query rows x 16 keys per micro-tile.
        for (int j = 0; j < np; j += 16) {
          float32x4_t f[4][4];
          for (int r = 0; r < 4; ++r) for (int x = 0; x < 4; ++x) f[r][x] = vdupq_n_f32(0.f);
          for (int c0 = 0; c0 < 64; c0 += merge) {
            float16x8_t a[4][2];
            for (int r = 0; r < 4; ++r) a[r][0] = a[r][1] = vdupq_n_f16(0);
            for (int c8 = c0; c8 < c0 + merge; c8 += 8) {
              float16x8_t q0 = vld1q_f16(&qh[0 * 64 + c8]), q1 = vld1q_f16(&qh[1 * 64 + c8]);
              float16x8_t q2 = vld1q_f16(&qh[2 * 64 + c8]), q3 = vld1q_f16(&qh[3 * 64 + c8]);
              const float16_t* kp = &kt[(size_t)c8 * np + j];
#define QK(L) { float16x8_t k0 = vld1q_f16(kp + (size_t)(L) * np), k1 = vld1q_f16(kp + (size_t)(L) * np + 8); \
                a[0][0] = vfmaq_laneq_f16(a[0][0], k0, q0, L); a[0][1] = vfmaq_laneq_f16(a[0][1], k1, q0, L); \
                a[1][0] = vfmaq_laneq_f16(a[1][0], k0, q1, L); a[1][1] = vfmaq_laneq_f16(a[1][1], k1, q1, L); \
                a[2][0] = vfmaq_laneq_f16(a[2][0], k0, q2, L); a[2][1] = vfmaq_laneq_f16(a[2][1], k1, q2, L); \
                a[3][0] = vfmaq_laneq_f16(a[3][0], k0, q3, L); a[3][1] = vfmaq_laneq_f16(a[3][1], k1, q3, L); }
              LANES8(QK)
#undef QK
            }
            for (int r = 0; r < 4; ++r) {
              f[r][0] = vaddq_f32(f[r][0], vcvt_f32_f16(vget_low_f16(a[r][0])));
              f[r][1] = vaddq_f32(f[r][1], vcvt_high_f32_f16(a[r][0]));
              f[r][2] = vaddq_f32(f[r][2], vcvt_f32_f16(vget_low_f16(a[r][1])));
              f[r][3] = vaddq_f32(f[r][3], vcvt_high_f32_f16(a[r][1]));
            }
          }
          for (int r = 0; r < 4; ++r) for (int x = 0; x < 4; ++x) vst1q_f32(&s[(size_t)r * np + j + 4 * x], f[r][x]);
        }
        PT(t2) PADD(2,t1,t2)
        // FP32 softmax numerators; FP16 probabilities (<=1) for P.V.
#ifdef FAST_SOFTMAX
        // v4 build: 4x-unrolled 2^x exp (rel. err ~2e-6); padded keys and values
        // below the exp floor contribute exactly 0. Q.K and P.V are unchanged v2.
        for (int r = 0; r < 4; ++r) {
          float* row = &s[(size_t)r * np];
          float32x4_t mx = vld1q_f32(row);
          int jm = 4;
          for (; jm + 4 <= n; jm += 4) mx = vmaxq_f32(mx, vld1q_f32(row + jm));
          float m = vmaxvq_f32(mx);
          if (n < 4) { m = row[0]; jm = 1; }
          for (; jm < n; ++jm) m = std::max(m, row[jm]);
          for (int j = n; j < np; ++j) row[j] = -3.0e38f;
          const float32x4_t mv = vdupq_n_f32(m), floor_v = vdupq_n_f32(-87.f), zero = vdupq_n_f32(0.f);
          float32x4_t s0 = zero, s1 = zero, s2 = zero, s3 = zero;
          float16_t* pr = &ph[(size_t)r * np];
          for (int j = 0; j < np; j += 16) {
            const float32x4_t x0 = vsubq_f32(vld1q_f32(row + j), mv), x1 = vsubq_f32(vld1q_f32(row + j + 4), mv);
            const float32x4_t x2 = vsubq_f32(vld1q_f32(row + j + 8), mv), x3 = vsubq_f32(vld1q_f32(row + j + 12), mv);
            const float32x4_t e0 = vbslq_f32(vcltq_f32(x0, floor_v), zero, exp2_fast(x0));
            const float32x4_t e1 = vbslq_f32(vcltq_f32(x1, floor_v), zero, exp2_fast(x1));
            const float32x4_t e2 = vbslq_f32(vcltq_f32(x2, floor_v), zero, exp2_fast(x2));
            const float32x4_t e3 = vbslq_f32(vcltq_f32(x3, floor_v), zero, exp2_fast(x3));
            s0 = vaddq_f32(s0, e0); s1 = vaddq_f32(s1, e1); s2 = vaddq_f32(s2, e2); s3 = vaddq_f32(s3, e3);
            vst1q_f16(pr + j, vcombine_f16(vcvt_f16_f32(e0), vcvt_f16_f32(e1)));
            vst1q_f16(pr + j + 8, vcombine_f16(vcvt_f16_f32(e2), vcvt_f16_f32(e3)));
          }
          rowsum[r] = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        }
#else
        for (int r = 0; r < 4; ++r) {
          float* row = &s[(size_t)r * np];
          float m = row[0];
          int jm = 0;
          if (n >= 4) {
            float32x4_t mx = vld1q_f32(row);
            for (jm = 4; jm + 4 <= n; jm += 4) mx = vmaxq_f32(mx, vld1q_f32(row + jm));
            m = vmaxvq_f32(mx);
          } else jm = 1;
          for (; jm < n; ++jm) m = std::max(m, row[jm]);
          float32x4_t mv = vdupq_n_f32(m), sum = vdupq_n_f32(0.f);
          int j = 0;
          for (; j + 4 <= n; j += 4) {
            float32x4_t e = exp_ps(vsubq_f32(vld1q_f32(row + j), mv));
            sum = vaddq_f32(sum, e);
            vst1_f16(&ph[(size_t)r * np + j], vcvt_f16_f32(e));
          }
          float tail = 0.f;
          if (j < n) {
            float buffer[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            for (int t = j; t < n; ++t) buffer[t - j] = row[t];
            float32x4_t e = exp_ps(vsubq_f32(vld1q_f32(buffer), mv));
            float values[4];
            vst1q_f32(values, e);
            for (int t = j; t < n; ++t) { tail += values[t - j]; ph[(size_t)r * np + t] = (float16_t)values[t - j]; }
            j = n;
          }
          for (; j < np; ++j) ph[(size_t)r * np + j] = (float16_t)0.f;
          rowsum[r] = vaddvq_f32(sum) + tail;
        }
#endif
        PT(t3) PADD(3,t2,t3)
        // P.V: 4 rows x 32 head dims per pass, FP32 merge every `merge` keys.
#ifdef PV_REG16
        // v5 build: 4 rows x 16 head dims per pass; the FP32 merge accumulators
        // stay in registers. Same FP16 chains and same FP32 addition order as
        // the default path, so results must be bit-identical to it.
        for (int quarter = 0; quarter < 64; quarter += 16) {
          float32x4_t g[4][4];
          for (int r = 0; r < 4; ++r) for (int x = 0; x < 4; ++x) g[r][x] = vdupq_n_f32(0.f);
          for (int j0 = 0; j0 < np; j0 += merge_pv) {
            const int j1 = std::min(np, j0 + merge_pv);
            float16x8_t a00 = vdupq_n_f16(0), a01 = a00, a10 = a00, a11 = a00, a20 = a00, a21 = a00, a30 = a00, a31 = a00;
            for (int j8 = j0; j8 < j1; j8 += 8) {
              const float16x8_t p0 = vld1q_f16(&ph[0 * (size_t)np + j8]), p1 = vld1q_f16(&ph[1 * (size_t)np + j8]);
              const float16x8_t p2 = vld1q_f16(&ph[2 * (size_t)np + j8]), p3 = vld1q_f16(&ph[3 * (size_t)np + j8]);
#define PVR(L) { const float16_t* vp = &vv[(size_t)(j8 + (L)) * 64 + quarter]; \
                 const float16x8_t v0 = vld1q_f16(vp), v1 = vld1q_f16(vp + 8); \
                 a00 = vfmaq_laneq_f16(a00, v0, p0, L); a01 = vfmaq_laneq_f16(a01, v1, p0, L); \
                 a10 = vfmaq_laneq_f16(a10, v0, p1, L); a11 = vfmaq_laneq_f16(a11, v1, p1, L); \
                 a20 = vfmaq_laneq_f16(a20, v0, p2, L); a21 = vfmaq_laneq_f16(a21, v1, p2, L); \
                 a30 = vfmaq_laneq_f16(a30, v0, p3, L); a31 = vfmaq_laneq_f16(a31, v1, p3, L); }
              LANES8(PVR)
#undef PVR
            }
            const float16x8_t acc[4][2] = {{a00, a01}, {a10, a11}, {a20, a21}, {a30, a31}};
            for (int r = 0; r < 4; ++r)
              for (int x = 0; x < 2; ++x) {
                g[r][2 * x] = vaddq_f32(g[r][2 * x], vcvt_f32_f16(vget_low_f16(acc[r][x])));
                g[r][2 * x + 1] = vaddq_f32(g[r][2 * x + 1], vcvt_high_f32_f16(acc[r][x]));
              }
          }
          for (int r = 0; r < 4; ++r)
            for (int x = 0; x < 4; ++x) vst1q_f32(&o[r * 64 + quarter + 4 * x], g[r][x]);
        }
#else
        std::memset(o.data(), 0, sizeof(float) * 4 * 64);
        for (int half = 0; half < 64; half += 32) {
          for (int j0 = 0; j0 < np; j0 += merge_pv) {
            const int j1 = std::min(np, j0 + merge_pv);
            float16x8_t a[4][4];
            for (int r = 0; r < 4; ++r) for (int x = 0; x < 4; ++x) a[r][x] = vdupq_n_f16(0);
            for (int j8 = j0; j8 < j1; j8 += 8) {
              float16x8_t p0 = vld1q_f16(&ph[0 * (size_t)np + j8]), p1 = vld1q_f16(&ph[1 * (size_t)np + j8]);
              float16x8_t p2 = vld1q_f16(&ph[2 * (size_t)np + j8]), p3 = vld1q_f16(&ph[3 * (size_t)np + j8]);
#define PV(L) { const float16_t* vp = &vv[(size_t)(j8 + (L)) * 64 + half]; \
                float16x8_t v0 = vld1q_f16(vp), v1 = vld1q_f16(vp + 8), v2 = vld1q_f16(vp + 16), v3 = vld1q_f16(vp + 24); \
                a[0][0] = vfmaq_laneq_f16(a[0][0], v0, p0, L); a[0][1] = vfmaq_laneq_f16(a[0][1], v1, p0, L); \
                a[0][2] = vfmaq_laneq_f16(a[0][2], v2, p0, L); a[0][3] = vfmaq_laneq_f16(a[0][3], v3, p0, L); \
                a[1][0] = vfmaq_laneq_f16(a[1][0], v0, p1, L); a[1][1] = vfmaq_laneq_f16(a[1][1], v1, p1, L); \
                a[1][2] = vfmaq_laneq_f16(a[1][2], v2, p1, L); a[1][3] = vfmaq_laneq_f16(a[1][3], v3, p1, L); \
                a[2][0] = vfmaq_laneq_f16(a[2][0], v0, p2, L); a[2][1] = vfmaq_laneq_f16(a[2][1], v1, p2, L); \
                a[2][2] = vfmaq_laneq_f16(a[2][2], v2, p2, L); a[2][3] = vfmaq_laneq_f16(a[2][3], v3, p2, L); \
                a[3][0] = vfmaq_laneq_f16(a[3][0], v0, p3, L); a[3][1] = vfmaq_laneq_f16(a[3][1], v1, p3, L); \
                a[3][2] = vfmaq_laneq_f16(a[3][2], v2, p3, L); a[3][3] = vfmaq_laneq_f16(a[3][3], v3, p3, L); }
              LANES8(PV)
#undef PV
            }
            for (int r = 0; r < 4; ++r)
              for (int x = 0; x < 4; ++x) {
                float* dst = &o[r * 64 + half + 8 * x];
                vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), vcvt_f32_f16(vget_low_f16(a[r][x]))));
                vst1q_f32(dst + 4, vaddq_f32(vld1q_f32(dst + 4), vcvt_high_f32_f16(a[r][x])));
              }
          }
        }
#endif
        PT(t4) PADD(4,t3,t4)
        for (int r = 0; r < rows; ++r) {
          const float32x4_t inv = vdupq_n_f32(1.f / rowsum[r]);
          for (int c = 0; c < 64; c += 4)
            vst1q_f32(O + (size_t)(i0 + r) * 64 + c, vmulq_f32(vld1q_f32(&o[r * 64 + c]), inv));
        }
      }
    }
  }
  return 0;
}
