/* Huber scale iterations of FastBatchedGeometry.solve, one row at a time (20/11/2026).
 *
 * Replaces the 30-iteration numpy loop with the same IEEE double operations in the same
 * order (product, subtraction, |.|, division, left-to-right 3-term sums as numpy's
 * add.reduce over a length-3 axis), so the scales are bit-identical.  Build WITHOUT
 * floating-point contraction or fast-math:
 *   laptop: gcc -O2 -ffp-contract=off -fno-fast-math -shared -o native/huber_scale_x86.dll native/huber_scale.c
 *   Pi 5:   gcc -O2 -ffp-contract=off -fno-fast-math -shared -fPIC -o native/huber_scale_pi5.so native/huber_scale.c
 */
#include <math.h>
#include <stdint.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

EXPORT int huber_scale_rows(int64_t n, const double *d, const double *wd, double delta,
                            double *scale, int max_iter)
{
    const double w0 = wd[0], w1 = wd[1], w2 = wd[2];
    for (int64_t i = 0; i < n; ++i) {
        const double d0 = d[3 * i], d1 = d[3 * i + 1], d2 = d[3 * i + 2];
        double sc = scale[i];
        for (int it = 0; it < max_iter; ++it) {
            volatile double p0 = sc * d0, p1 = sc * d1, p2 = sc * d2;
            double a0 = fabs(p0 - w0), a1 = fabs(p1 - w1), a2 = fabs(p2 - w2);
            double g0 = a0 > delta ? delta / a0 : 1.0;
            double g1 = a1 > delta ? delta / a1 : 1.0;
            double g2 = a2 > delta ? delta / a2 : 1.0;
            double s0 = g0 * d0, s1 = g1 * d1, s2 = g2 * d2;
            volatile double n0 = s0 * w0, n1 = s1 * w1, n2 = s2 * w2;
            volatile double e0 = s0 * d0, e1 = s1 * d1, e2 = s2 * d2;
            double num = (n0 + n1) + n2, den = (e0 + e1) + e2;
            double up = num / den;
            double ref = fabs(sc); if (!(ref > 1.0)) ref = (ref != ref) ? ref : 1.0;
            int converged = fabs(up - sc) <= 1e-12 * ref;
            sc = up;
            if (converged) break;
        }
        scale[i] = sc;
    }
    return 0;
}
