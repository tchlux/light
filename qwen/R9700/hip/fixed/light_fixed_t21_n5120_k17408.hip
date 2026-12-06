#include "../iq3s_codebook.inc"
#include <hip/hip_runtime.h>
typedef _Float16 light_h8 __attribute__((ext_vector_type(8)));
typedef float light_f8 __attribute__((ext_vector_type(8)));
extern "C" __global__ __launch_bounds__(512,1) void light_fixed_t21_n5120_k17408(float*__restrict__ out,const _Float16*__restrict__ x,const unsigned char*__restrict__ raw){
  constexpr unsigned N=5120u,K=17408u; const unsigned tid=threadIdx.x,wave=tid>>5,lane=tid&31u,n0=blockIdx.x*32u,wm=wave>>1,wn=wave&1u;
  const unsigned parity=lane>>4,m=lane&15u,n=lane&15u; __shared__ _Float16 sw[2048]; light_f8 c[4]={{0}};
  for(unsigned k0=0;k0<K;k0+=64u){
    #pragma unroll
    for(unsigned load=tid;load<2048u;load+=512u){const unsigned kk=load>>5,nn=load&31u,kval=k0+kk;float wval;const unsigned kb=kval>>8,qidx=kval&255u; const unsigned char*p=raw+((n0+nn)*68u+kb)*110u; const unsigned pair=qidx>>6,half=(qidx>>5)&1u,l=(qidx&31u)>>3,j=qidx&7u; const unsigned char*qs=p+2u+pair*16u+half*8u;
        const unsigned high=(p[66u+pair*2u+half]>>(2u*l+(j>>2)))&1u,index=qs[2u*l+(j>>2)]|(high<<8),packed=light_iq3s_grid[index]; int value=(int)((packed>>(8u*(j&3u)))&255u);
        if((p[74u+pair*8u+half*4u+l]>>j)&1u)value=-value; const unsigned ps=p[106u+pair],nib=half?(ps>>4):(ps&15u); const unsigned short db=(unsigned short)p[0]|((unsigned short)p[1]<<8);
        wval=(float)__builtin_bit_cast(_Float16,db)*(float)(1u+2u*nib)*(float)value; sw[load]=(_Float16)wval;}__syncthreads();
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
