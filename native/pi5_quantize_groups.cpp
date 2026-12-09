// Pi 5: per-tensor (or per-row-group) dynamic activation quantisation, one call
// per Linear.  Replicates PyTorch 2.8 CPU/ARM behaviour used by the existing
// path, so the uint8 codes, scale and zero point must be bit-identical:
//   torch._choose_qparams_per_tensor(x, reduce_range=False)
//     -> quant_utils::ChooseQuantizationParams(min, max, 0, 255)
//   torch.quantize_per_tensor(x, scale, zp, torch.quint8)
//     -> quantize_tensor_arm: inv = 1.f/(float)scale; q = sat_u8(sat_s16(rne(x*inv)) + zp)
// Any non-finite input returns an error so the caller can use the PyTorch path.
// Build (Pi): g++ -O3 -march=armv8.2-a -fopenmp -ffp-contract=off -shared -fPIC
#include <arm_neon.h>
#include <cstdint>
#include <cmath>
#include <algorithm>

static void choose_qparams(float mn, float mx, double* scale_out, int32_t* zp_out) {
  const int32_t qmin = 0, qmax = 255;
  mn = std::min(mn, 0.f);
  mx = std::max(mx, 0.f);
  double scale = (static_cast<double>(mx) - mn) / (qmax - qmin);
  if (float(scale) == 0.0f || std::isinf(1.0f / float(scale))) scale = 0.1;
  constexpr float SMALL_SCALE_THRESHOLD = 6.1e-5f;
  if (scale < SMALL_SCALE_THRESHOLD) {
    float org_scale = scale;
    scale = SMALL_SCALE_THRESHOLD;
    if (mn == 0.0f) {
      mx = SMALL_SCALE_THRESHOLD * (qmax - qmin);
    } else if (mx == 0.0f) {
      mn = -SMALL_SCALE_THRESHOLD * (qmax - qmin);
    } else {
      float amplifier = SMALL_SCALE_THRESHOLD / org_scale;
      mn *= amplifier;
      mx *= amplifier;
    }
  }
  double zero_point_from_min = qmin - mn / static_cast<double>(scale);
  double zero_point_from_max = qmax - mx / static_cast<double>(scale);
  double zero_point_from_min_error = std::abs(qmin) - std::abs(mn / static_cast<double>(scale));
  double zero_point_from_max_error = std::abs(qmax) - std::abs(mx / static_cast<double>(scale));
  double initial_zero_point = zero_point_from_min_error < zero_point_from_max_error ? zero_point_from_min : zero_point_from_max;
  int32_t nudged = 0;
  if (initial_zero_point < qmin) nudged = qmin;
  else if (initial_zero_point > qmax) nudged = qmax;
  else nudged = static_cast<int32_t>(std::nearbyint(initial_zero_point));
  *scale_out = scale;
  *zp_out = nudged;
}

static bool min_max(const float* x, int64_t n, float* mn_out, float* mx_out) {
  float32x4_t mn = vdupq_n_f32(INFINITY), mx = vdupq_n_f32(-INFINITY);
  uint32x4_t bad = vdupq_n_u32(0);
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const float32x4_t v = vld1q_f32(x + i);
    bad = vorrq_u32(bad, vmvnq_u32(vceqq_f32(vsubq_f32(v, v), vdupq_n_f32(0.f))));  // NaN/Inf -> v-v != 0
    mn = vminq_f32(mn, v); mx = vmaxq_f32(mx, v);
  }
  float a = vminvq_f32(mn), b = vmaxvq_f32(mx);
  bool nonfinite = vmaxvq_u32(bad) != 0;
  for (; i < n; ++i) {
    if (!std::isfinite(x[i])) nonfinite = true;
    a = std::min(a, x[i]); b = std::max(b, x[i]);
  }
  *mn_out = a; *mx_out = b;
  return !nonfinite;
}

static void quantize_arm(const float* in, uint8_t* out, int64_t n, float scale, int32_t zero_point) {
  const float inv_scale = 1.0f / scale;
  const float32x4_t vinv = vdupq_n_f32(inv_scale);
  const int16x8_t vzp = vdupq_n_s16((int16_t)(uint16_t)zero_point);
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const int32x4_t r0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(in + i), vinv));
    const int32x4_t r1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(in + i + 4), vinv));
    const int16x8_t packed = vqaddq_s16(vqmovn_high_s32(vqmovn_s32(r0), r1), vzp);
    vst1_u8(out + i, vqmovun_s16(packed));
  }
  for (; i < n; ++i) {
    int32_t r = zero_point + static_cast<int32_t>(std::nearbyint(in[i] * inv_scale));
    r = std::max(r, 0); r = std::min(r, 255);
    out[i] = static_cast<uint8_t>(r);
  }
}

// x: m x k row-major FP32. group_rows == 0 -> one group over all rows.
// Outputs: q (m x k uint8), scales[g] (double, as returned by PyTorch), zps[g].
extern "C" int depthpro_quantize_groups(const float* x, int m, int k, int group_rows, uint8_t* q,
                                        double* scales, int32_t* zps, int threads) {
  if (m <= 0 || k <= 0 || group_rows < 0 || threads < 1 || threads > 4) return -1;
  const int gr = group_rows ? group_rows : m;
  const int groups = (m + gr - 1) / gr;
  int failed = 0;
  if (groups == 1) {  // one tensor: split min/max and quantisation across threads (order-free)
    const int64_t n = (int64_t)m * k, chunk = ((n + threads - 1) / threads + 7) / 8 * 8;
    float mins[4] = {INFINITY, INFINITY, INFINITY, INFINITY}, maxs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int bad[4] = {0, 0, 0, 0};
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int t = 0; t < threads; ++t) {
      const int64_t a = t * chunk, b = std::min(n, a + chunk);
      if (a < b) bad[t] = !min_max(x + a, b - a, &mins[t], &maxs[t]);
    }
    float mn = mins[0], mx = maxs[0];
    for (int t = 0; t < threads; ++t) { if (bad[t]) return -2; mn = std::min(mn, mins[t]); mx = std::max(mx, maxs[t]); }
    choose_qparams(mn, mx, &scales[0], &zps[0]);
    const float s = (float)scales[0];
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int t = 0; t < threads; ++t) {
      const int64_t a = t * chunk, b = std::min(n, a + chunk);
      if (a < b) quantize_arm(x + a, q + a, b - a, s, zps[0]);
    }
    return 0;
  }
  #pragma omp parallel for schedule(static) num_threads(threads) reduction(|:failed)
  for (int g = 0; g < groups; ++g) {
    const int r0 = g * gr, r1 = std::min(m, r0 + gr);
    const int64_t off = (int64_t)r0 * k, n = (int64_t)(r1 - r0) * k;
    float mn, mx;
    if (!min_max(x + off, n, &mn, &mx)) { failed = 1; continue; }
    choose_qparams(mn, mx, &scales[g], &zps[g]);
    quantize_arm(x + off, q + off, n, (float)scales[g], zps[g]);
  }
  return failed ? -2 : 0;
}
