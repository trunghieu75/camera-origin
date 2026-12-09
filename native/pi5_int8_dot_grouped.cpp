// All rows keep independent64-row quantization; one SDOT dispatch per FC2.
// Experimental Pi 5 matrix kernel. Compile without floating-point contraction.
// Trained INT8 weights and activation groups stay unchanged.
#include <arm_neon.h>
#include <cstdint>
#include <algorithm>

extern "C" int depthpro_dot_u8s8_grouped(const uint8_t* a,const int8_t* packed_b,
        const int32_t* column_sums,const float* multipliers,const float* bias,
        float* output,const int32_t* zero_points,int m,int k,int n,int group_rows,int threads) {
    if (m<=0 || k<=0 || n<=0 || k%16 || n%4 || threads<1 || threads>4 || group_rows!=64) return -1;
    const int mt=(m+63)/64,nt=(n+63)/64;
    #pragma omp parallel for collapse(2) schedule(static) num_threads(threads)
    for (int mi=0;mi<mt;++mi) for (int ni=0;ni<nt;++ni) {
      for (int row=mi*64;row<std::min(m,(mi+1)*64);row+=4) {
        int rr[4]={row,std::min(row+1,m-1),std::min(row+2,m-1),std::min(row+3,m-1)};
        for (int col=ni*64;col<std::min(n,(ni+1)*64);col+=4) {
          int32x4_t c00={},c01={},c02={},c03={};
          int32x4_t c10={},c11={},c12={},c13={};
          int32x4_t c20={},c21={},c22={},c23={};
          int32x4_t c30={},c31={},c32={},c33={};
          const int8_t* bp=packed_b+(int64_t)(col/4)*k*4;
          const uint8x16_t flip=vdupq_n_u8(128);
          for (int p=0;p<k;p+=16,bp+=64) {
            int8x16_t a0=vreinterpretq_s8_u8(veorq_u8(vld1q_u8(a+(int64_t)rr[0]*k+p),flip));
            int8x16_t a1=vreinterpretq_s8_u8(veorq_u8(vld1q_u8(a+(int64_t)rr[1]*k+p),flip));
            int8x16_t a2=vreinterpretq_s8_u8(veorq_u8(vld1q_u8(a+(int64_t)rr[2]*k+p),flip));
            int8x16_t a3=vreinterpretq_s8_u8(veorq_u8(vld1q_u8(a+(int64_t)rr[3]*k+p),flip));
            int8x16_t b0=vld1q_s8(bp),b1=vld1q_s8(bp+16),b2=vld1q_s8(bp+32),b3=vld1q_s8(bp+48);
            c00=vdotq_s32(c00,a0,b0);c01=vdotq_s32(c01,a0,b1);c02=vdotq_s32(c02,a0,b2);c03=vdotq_s32(c03,a0,b3);
            c10=vdotq_s32(c10,a1,b0);c11=vdotq_s32(c11,a1,b1);c12=vdotq_s32(c12,a1,b2);c13=vdotq_s32(c13,a1,b3);
            c20=vdotq_s32(c20,a2,b0);c21=vdotq_s32(c21,a2,b1);c22=vdotq_s32(c22,a2,b2);c23=vdotq_s32(c23,a2,b3);
            c30=vdotq_s32(c30,a3,b0);c31=vdotq_s32(c31,a3,b1);c32=vdotq_s32(c32,a3,b2);c33=vdotq_s32(c33,a3,b3);
          }
          int32x4_t correction=vmulq_n_s32(vld1q_s32(column_sums+col),128-zero_points[row/group_rows]);
          float32x4_t scale=vld1q_f32(multipliers+(int64_t)(row/group_rows)*n+col),offset=vld1q_f32(bias+col);
          int32x4_t s0={vaddvq_s32(c00),vaddvq_s32(c01),vaddvq_s32(c02),vaddvq_s32(c03)};
          int32x4_t s1={vaddvq_s32(c10),vaddvq_s32(c11),vaddvq_s32(c12),vaddvq_s32(c13)};
          int32x4_t s2={vaddvq_s32(c20),vaddvq_s32(c21),vaddvq_s32(c22),vaddvq_s32(c23)};
          int32x4_t s3={vaddvq_s32(c30),vaddvq_s32(c31),vaddvq_s32(c32),vaddvq_s32(c33)};
          vst1q_f32(output+(int64_t)row*n+col,vaddq_f32(vmulq_f32(vcvtq_f32_s32(vaddq_s32(s0,correction)),scale),offset));
          if(row+1<m) vst1q_f32(output+(int64_t)(row+1)*n+col,vaddq_f32(vmulq_f32(vcvtq_f32_s32(vaddq_s32(s1,correction)),scale),offset));
          if(row+2<m) vst1q_f32(output+(int64_t)(row+2)*n+col,vaddq_f32(vmulq_f32(vcvtq_f32_s32(vaddq_s32(s2,correction)),scale),offset));
          if(row+3<m) vst1q_f32(output+(int64_t)(row+3)*n+col,vaddq_f32(vmulq_f32(vcvtq_f32_s32(vaddq_s32(s3,correction)),scale),offset));
        }
      }
    }
    return 0;
}
