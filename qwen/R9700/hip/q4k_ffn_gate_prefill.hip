#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>
using namespace rocwmma;
constexpr unsigned M=512u,N=17408u,K=5120u,NB=20u,BS=144u,MT=512u,NT=32u,KT=32u;
extern "C" __global__ __launch_bounds__(1024) void light_q4k_ffn_gate_m512_kernel(float* __restrict__ out,const _Float16* __restrict__ x,const unsigned char* __restrict__ raw){
 const unsigned tid=threadIdx.x,wave=tid>>5,tile=blockIdx.x; const unsigned nt=tile, n0=nt*NT,m0=0u,wm=wave>>1,wn=wave&1u;
 __shared__ _Float16 bls[KT*NT]; fragment<matrix_a,16,16,16,_Float16,row_major> af[2]; fragment<matrix_b,16,16,16,_Float16,row_major> bf; fragment<accumulator,16,16,16,float> cf[2];
 #pragma unroll
 for(unsigned mf=0;mf<2;mf++)fill_fragment(cf[mf],0.0f);
 for(unsigned k0=0;k0<K;k0+=KT){const unsigned kk=tid/NT,nn=tid%NT,kval=k0+kk;const unsigned kb=kval>>8,qidx=kval&255u;const unsigned char*p=raw+((n0+nn)*NB+kb)*BS;const unsigned group=qidx>>5,qlane=qidx&31u;const unsigned short db=(unsigned short)p[0]|((unsigned short)p[1]<<8),mb=(unsigned short)p[2]|((unsigned short)p[3]<<8);const float d=(float)__builtin_bit_cast(_Float16,db),dm=(float)__builtin_bit_cast(_Float16,mb);unsigned sc,mn;const unsigned g=group&3u;if(group<4u){sc=p[4+g]&63u;mn=p[8+g]&63u;}else{sc=(p[12+g]&15u)|((p[4+g]>>6)<<4);mn=(p[12+g]>>4)|((p[8+g]>>6)<<4);}const unsigned q=(p[16+(group>>1)*32u+qlane]>>((group&1u)*4u))&15u;bls[kk*NT+nn]=(_Float16)(d*(float)sc*(float)q-dm*(float)mn);__syncthreads();
  #pragma unroll
  for(unsigned ks=0;ks<KT;ks+=16u){load_matrix_sync(bf,bls+ks*NT+wn*16u,NT);for(unsigned mf=0;mf<2;mf++){load_matrix_sync(af[mf],x+(m0+wm*16u+mf*256u)*K+k0+ks,K);mma_sync(cf[mf],af[mf],bf,cf[mf]);}}__syncthreads();}
 #pragma unroll
 for(unsigned mf=0;mf<2;mf++)store_matrix_sync(out+(m0+wm*16u+mf*256u)*N+n0+wn*16u,cf[mf],N,mem_row_major);
}