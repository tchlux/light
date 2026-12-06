#include <hip/hip_runtime.h>
typedef _Float16 light_h8 __attribute__((ext_vector_type(8)));
typedef float light_f8 __attribute__((ext_vector_type(8)));
extern "C" __global__ __launch_bounds__(512,1) void light_fixed_t13_n10240_k5120_compensated(float*__restrict__ out,const _Float16*__restrict__ x,const unsigned char*__restrict__ raw){
  constexpr unsigned N=10240u,K=5120u; const unsigned tid=threadIdx.x,wave=tid>>5,lane=tid&31u,n0=blockIdx.x*32u,wm=wave>>1,wn=wave&1u;
  const unsigned parity=lane>>4,m=lane&15u,n=lane&15u; __shared__ float sw[2048]; light_f8 c[4]={{0}},r[4]={{0}};
  for(unsigned k0=0;k0<K;k0+=64u){
    #pragma unroll
    for(unsigned load=tid;load<2048u;load+=512u){const unsigned kk=load>>5,nn=load&31u,kval=k0+kk;float wval;const unsigned kb=kval>>8,qidx=kval&255u; const unsigned char*p=raw+((n0+nn)*20u+kb)*176u; const unsigned short db=(unsigned short)p[0]|((unsigned short)p[1]<<8),mb=(unsigned short)p[2]|((unsigned short)p[3]<<8);
        const float d=(float)__builtin_bit_cast(_Float16,db),dm=(float)__builtin_bit_cast(_Float16,mb); const unsigned group=qidx>>5,g=group&3u;
        const unsigned sc=group<4u?(p[4u+g]&63u):((p[12u+g]&15u)|((p[4u+g]>>6)<<4)); const unsigned mn=group<4u?(p[8u+g]&63u):((p[12u+g]>>4)|((p[8u+g]>>6)<<4));
        unsigned q=(p[48u+(group>>1)*32u+(qidx&31u)]>>((group&1u)*4u))&15u; q+=((p[16u+(qidx&31u)]>>group)&1u)*16u; wval=d*(float)sc*(float)q-dm*(float)mn; sw[load]=wval;}__syncthreads();
    #pragma unroll
    for(unsigned ks=0;ks<64u;ks+=16u){light_h8 b,br;
      #pragma unroll
      for(unsigned i=0;i<8u;++i){const unsigned ki=ks+2u*i+parity;const float wf=sw[ki*32u+wn*16u+n];b[i]=(_Float16)wf;br[i]=(_Float16)(wf-(float)b[i]);}
      #pragma unroll
      for(unsigned mb=0;mb<4u;++mb){light_h8 a;
        #pragma unroll
        for(unsigned i=0;i<8u;++i){const unsigned ki=ks+2u*i+parity;a[i]=x[(unsigned long long)((wm+8u*mb)*16u+m)*K+k0+ki];}
        c[mb]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,b,c[mb]);r[mb]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,br,r[mb]);}
    }__syncthreads();}
  #pragma unroll
  for(unsigned mb=0;mb<4u;++mb)for(unsigned i=0;i<8u;++i)out[(unsigned long long)((wm+8u*mb)*16u+2u*i+parity)*N+n0+wn*16u+n]=c[mb][i]+r[mb][i];
}
