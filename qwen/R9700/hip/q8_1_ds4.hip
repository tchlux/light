#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
struct ds4_block { __half2 ds[4]; int8_t q[128]; };
struct d4_block { float d[4]; int8_t q[128]; };
static_assert(sizeof(ds4_block)==144,"ds4");
static_assert(sizeof(d4_block)==144,"d4");
extern "C" __global__ void light_q8_1_ds4_kernel(unsigned char *out,const float *in,uint32_t m,uint32_t k){uint32_t row=blockIdx.x,kc=blockIdx.y,lane=threadIdx.x,base=kc*512+lane*4,ib=(kc*4+lane/32)*m+row;float4 x=reinterpret_cast<const float4*>(in+row*k)[base/4];float a=fmaxf(fmaxf(fabsf(x.x),fabsf(x.y)),fmaxf(fabsf(x.z),fabsf(x.w))),sum=x.x+x.y+x.z+x.w;for(int o=4;o;o>>=1){a=fmaxf(a,__shfl_xor(a,o,32));sum+=__shfl_xor(sum,o,32);}float inv=a?127.0f/a:0.0f,d=a?1.0f/inv:0.0f;int q0=max(-127,min(127,(int)roundf(x.x*inv))),q1=max(-127,min(127,(int)roundf(x.y*inv))),q2=max(-127,min(127,(int)roundf(x.z*inv))),q3=max(-127,min(127,(int)roundf(x.w*inv)));ds4_block *b=(ds4_block*)out;uint32_t local=lane&31,group=local>>3;if((local&7)==0)b[ib].ds[group]=__halves2half2(__float2half_rn(d),__float2half_rn(sum));int8_t *q=b[ib].q+local*4;q[0]=(int8_t)q0;q[1]=(int8_t)q1;q[2]=(int8_t)q2;q[3]=(int8_t)q3;}
extern "C" __global__ void light_q8_1_d4_kernel(unsigned char *out,const float *in,uint32_t m,uint32_t k){uint32_t row=blockIdx.x,kc=blockIdx.y,lane=threadIdx.x,base=kc*512+lane*4,ib=(kc*4+lane/32)*m+row;float4 x=reinterpret_cast<const float4*>(in+row*k)[base/4];float a=fmaxf(fmaxf(fabsf(x.x),fabsf(x.y)),fmaxf(fabsf(x.z),fabsf(x.w)));for(int o=4;o;o>>=1)a=fmaxf(a,__shfl_xor(a,o,32));float inv=a?127.0f/a:0.0f,d=a?1.0f/inv:0.0f;int q0=max(-127,min(127,(int)roundf(x.x*inv))),q1=max(-127,min(127,(int)roundf(x.y*inv))),q2=max(-127,min(127,(int)roundf(x.z*inv))),q3=max(-127,min(127,(int)roundf(x.w*inv)));d4_block *b=(d4_block*)out;uint32_t local=lane&31,group=local>>3;if((local&7)==0)b[ib].d[group]=d;int8_t *q=b[ib].q+local*4;q[0]=(int8_t)q0;q[1]=(int8_t)q1;q[2]=(int8_t)q2;q[3]=(int8_t)q3;}

