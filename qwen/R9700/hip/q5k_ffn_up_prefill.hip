#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>
using namespace rocwmma;

constexpr unsigned M=512u, N=17408u, K=5120u, NB=20u, BS=176u;
constexpr unsigned MT=512u, NT=32u, KT=32u;

/* One 1024-thread block covers 512 rows by 32 output columns. Q5_K blocks
   are decoded into a 32x32 FP16 tile, then consumed by rocWMMA. */
extern "C" __global__ __launch_bounds__(1024)
void light_q5k_ffn_up_m512_kernel(float* __restrict__ out,
                                   const _Float16* __restrict__ x,
                                   const unsigned char* __restrict__ raw) {
  const unsigned tid=threadIdx.x, wave=tid>>5;
  const unsigned tile=blockIdx.x, nt=tile%(N/NT), mt=tile/(N/NT);
  const unsigned n0=nt*NT, m0=mt*MT, wm=wave>>1, wn=wave&1u;
  __shared__ _Float16 bls[KT*NT];
  fragment<matrix_a,16,16,16,_Float16,row_major> af[2];
  fragment<matrix_b,16,16,16,_Float16,row_major> bf;
  fragment<accumulator,16,16,16,float> cf[2];
  #pragma unroll
  for(unsigned mf=0;mf<2u;mf++) fill_fragment(cf[mf],0.0f);
  for(unsigned k0=0;k0<K;k0+=KT) {
    const unsigned kk=tid/NT, nn=tid%NT, kval=k0+kk;
    const unsigned kb=kval>>8, qidx=kval&255u;
    const unsigned char* p=raw+((n0+nn)*NB+kb)*BS;
    const unsigned group=qidx>>5, qlane=qidx&31u;
    const unsigned short db=(unsigned short)p[0]|((unsigned short)p[1]<<8);
    const unsigned short mb=(unsigned short)p[2]|((unsigned short)p[3]<<8);
    const float d=(float)__builtin_bit_cast(_Float16,db);
    const float dm=(float)__builtin_bit_cast(_Float16,mb);
    const unsigned g=group&3u;
    const unsigned sc=group<4u ? (p[4u+g]&63u)
                                : ((p[12u+g]&15u)|((p[4u+g]>>6u)<<4u));
    const unsigned mn=group<4u ? (p[8u+g]&63u)
                                : ((p[12u+g]>>4u)|((p[8u+g]>>6u)<<4u));
    unsigned q=(p[48u+(group>>1u)*32u+qlane]>>((group&1u)*4u))&15u;
    q += ((unsigned)((p[16u+qlane]>>group)&1u))<<4u;
    bls[kk*NT+nn]=(_Float16)(d*(float)sc*(float)q-dm*(float)mn);
    __syncthreads();
    #pragma unroll
    for(unsigned ks=0;ks<KT;ks+=16u) {
      load_matrix_sync(bf,bls+ks*NT+wn*16u,NT);
      #pragma unroll
      for(unsigned mf=0;mf<2u;mf++) {
        load_matrix_sync(af[mf],x+(m0+wm*16u+mf*256u)*K+k0+ks,K);
        mma_sync(cf[mf],af[mf],bf,cf[mf]);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for(unsigned mf=0;mf<2u;mf++)
    store_matrix_sync(out+(m0+wm*16u+mf*256u)*N+n0+wn*16u,
                      cf[mf],N,mem_row_major);
}