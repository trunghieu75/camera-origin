// Exact same integer kernel, one call for all independently quantized64-row groups.
#include <immintrin.h>
#include <cstdint>
#include <algorithm>
#include <windows.h>
#include <thread>
#include <vector>

static inline int32_t sum8(__m256i x) {
  __m128i v=_mm_add_epi32(_mm256_castsi256_si128(x),_mm256_extracti128_si256(x,1));
  v=_mm_hadd_epi32(v,v); v=_mm_hadd_epi32(v,v);
  return _mm_cvtsi128_si32(v);
}

extern "C" __declspec(dllexport) int portable_dot_grouped(
 const uint8_t* a,const int8_t* b,const int32_t* sums,
 const float* multipliers,const float* bias,float* output,const int32_t* zero_points,
 int m,int k,int n,int group_rows,int threads) {
 if(m<=0 || k%16 || n%4 || threads<1 || threads>4 || group_rows<=0) return -1;
 auto work=[&](int first) {
 const int nt=(n+31)/32;
 for(int task=first;task<((m+31)/32)*nt;task+=threads) {
 const int mi=task/nt,ni=task%nt;
  for(int r=mi*32;r<std::min(m,(mi+1)*32);++r) {
   for(int c=ni*32;c<std::min(n,(ni+1)*32);c+=4) {
    __m256i s[4]={_mm256_setzero_si256(),_mm256_setzero_si256(),_mm256_setzero_si256(),_mm256_setzero_si256()};
    for(int p=0;p<k;p+=16) {
     __m128i aa=_mm_xor_si128(_mm_loadu_si128((const __m128i*)(a+(int64_t)r*k+p)),_mm_set1_epi8((char)128));
     __m256i av=_mm256_cvtepi8_epi16(aa);
     for(int j=0;j<4;++j) {
      __m256i bv=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(b+(int64_t)(c+j)*k+p)));
      s[j]=_mm256_add_epi32(s[j],_mm256_madd_epi16(av,bv));
     }
    }
    for(int j=0;j<4;++j) {
     int32_t acc=sum8(s[j])+(128-zero_points[r/group_rows])*sums[c+j];
     output[(int64_t)r*n+c+j]=float(acc)*multipliers[(int64_t)(r/group_rows)*n+c+j]+bias[c+j];
    }
   }
  }
 }
 };
 std::vector<std::thread> workers;
 for(int i=1;i<threads;++i) workers.emplace_back(work,i);
 work(0);
 for(auto& thread:workers) thread.join();
 return 0;
}
