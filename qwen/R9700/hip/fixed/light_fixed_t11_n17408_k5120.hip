#include <hip/hip_runtime.h>
typedef _Float16 light_h8 __attribute__((ext_vector_type(8)));
typedef float light_f8 __attribute__((ext_vector_type(8)));
extern "C" __global__ __launch_bounds__(512,1) void light_fixed_t11_n17408_k5120(float*__restrict__ out,const _Float16*__restrict__ x,const unsigned char*__restrict__ raw){
  constexpr unsigned N=17408u,K=5120u; const unsigned tid=threadIdx.x,wave=tid>>5,lane=tid&31u,n0=blockIdx.x*32u,wm=wave>>1,wn=wave&1u;
  const unsigned parity=lane>>4,m=lane&15u,n=lane&15u; __shared__ _Float16 sw[2048]; light_f8 c[4]={{0}};
  for(unsigned k0=0;k0<K;k0+=64u){
    #pragma unroll
    for(unsigned load=tid;load<2048u;load+=512u){const unsigned kk=load>>5,nn=load&31u,kval=k0+kk;float wval;const unsigned kb=kval>>8,qidx=kval&255u; const unsigned char*p=raw+((n0+nn)*20u+kb)*110u; const unsigned g=qidx>>4,bank=qidx>>7,seg=(qidx&127u)>>4,j=seg>>1,part=seg&1u,l=qidx&15u;
        const unsigned z=(p[32u+bank*32u+part*16u+l]>>(2u*j))&3u,bit=1u<<(bank*4u+j); const int q=(int)z-((p[part*16u+l]&bit)?0:4);
        const unsigned lo=g<8u?(p[96u+g]&15u):(p[96u+g-8u]>>4),hi=(p[104u+(g&3u)]>>(2u*(g>>2)))&3u; const int sc=(int)(lo|(hi<<4))-32;
        const unsigned short db=(unsigned short)p[108]|((unsigned short)p[109]<<8); wval=(float)__builtin_bit_cast(_Float16,db)*(float)sc*(float)q; sw[load]=(_Float16)wval;}__syncthreads();
    #pragma unroll
    for(unsigned ks=0;ks<64u;ks+=16u){light_h8 b;
      #pragma unroll
      for(unsigned i=0;i<8u;++i){const unsigned ki=ks+2u*i+parity;b[i]=sw[ki*32u+wn*16u+n];}
      #pragma unroll
      for(unsigned mb=0;mb<4u;++mb){light_h8 a;
        #pragma unroll
        for(unsigned i=0;i<8u;++i){const unsigned ki=ks+2u*i+parity;a[i]=x[(unsigned long long)((wm+8u*mb)*16u+m)*K+k0+ki];}
        c[mb]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,b,c[mb]);}
    }__syncthreads();}
  #pragma unroll
  for(unsigned mb=0;mb<4u;++mb)for(unsigned i=0;i<8u;++i)out[(unsigned long long)((wm+8u*mb)*16u+2u*i+parity)*N+n0+wn*16u+n]=c[mb][i];
}
