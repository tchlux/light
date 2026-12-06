
  #include <hip/hip_runtime.h>
  #include <rocwmma/rocwmma.hpp>
  using namespace rocwmma;
  
  constexpr unsigned int M=512, N=5120, K=17408, NB=68, BS=176, MT=512,NT=32,KT=32;
  extern "C" __global__ __launch_bounds__(1024) void qpack_wmma_m512_mt512_n5120_k17408_t13_f16(float* __restrict__ out,
      const _Float16* __restrict__ x, const unsigned char* __restrict__ raw) {
    const unsigned int tid=threadIdx.x, wave=tid>>5;
    const unsigned int tile=blockIdx.x, nt=tile%(N/NT), mt=tile/(N/NT);
    const unsigned int n0=nt*NT, m0=mt*MT,wm=wave>>1,wn=wave&1;
    
    __shared__ _Float16 bls[KT*NT];
    fragment<matrix_a,16,16,16,_Float16,row_major> af[2];
    fragment<matrix_b,16,16,16,_Float16,row_major> bf;
    fragment<accumulator,16,16,16,float> cf[2];
    #pragma unroll
    for(unsigned int mf=0;mf<2;mf++) fill_fragment(cf[mf],0.0f);
    for(unsigned int k0=0;k0<K;k0+=KT) {
      /* A fragments load directly from FP16 global/L2. */
      {
        const unsigned int kk=tid/NT,nn=tid%NT,kval=k0+kk;
        const unsigned int kb=kval>>8, qidx=kval&255;
        const unsigned char* p=raw+((n0+nn)*NB+kb)*BS;
        const unsigned int group=qidx>>5, qlane=qidx&31;
        const unsigned short db=(unsigned short)p[0]|((unsigned short)p[1]<<8), mb=(unsigned short)p[2]|((unsigned short)p[3]<<8);
        const float d=(float)__builtin_bit_cast(_Float16,db), dm=(float)__builtin_bit_cast(_Float16,mb); const unsigned int g=group&3;
        const unsigned int sc=group<4?(p[4+g]&63):((p[12+g]&15)|((p[4+g]>>6)<<4));
        const unsigned int mn=group<4?(p[8+g]&63):((p[12+g]>>4)|((p[8+g]>>6)<<4));
        unsigned int q=(p[48+(group>>1)*32+qlane]>>((group&1)*4))&15; q += ((unsigned int)((p[16 + qlane] >> group) & 1)) << 4;
        const float w=d*(float)sc*(float)q-dm*(float)mn;
        bls[kk*NT+nn]=(_Float16)w;
      }
      __syncthreads();
      #pragma unroll
      for(unsigned int ks=0;ks<KT;ks+=16) {
        load_matrix_sync(bf,bls+ks*NT+wn*16,NT);
        #pragma unroll
        for(unsigned int mf=0;mf<2;mf++) {
          load_matrix_sync(af[mf],x+(m0+wm*16+mf*256)*K+k0+ks,K);
          mma_sync(cf[mf],af[mf],bf,cf[mf]);
        }
      }
      __syncthreads();
    }
    #pragma unroll
    for(unsigned int mf=0;mf<2;mf++)
      store_matrix_sync(out+(m0+wm*16+mf*256)*N+n0+wn*16,cf[mf],N,mem_row_major);
  }
