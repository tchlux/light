#include "light_ffn.h"
#include <hip/hip_runtime.h>
#include <stdint.h>
extern "C" __global__ void light_ffn_silu_mul_m512_kernel(uint16_t*,const float*,const float*);
static int valid_range(uintptr_t p,uint64_t n){return p!=0&&n<=(uint64_t)UINTPTR_MAX&&p<=UINTPTR_MAX-(uintptr_t)n;}
static int overlap(uintptr_t a,uint64_t an,uintptr_t b,uint64_t bn){return a<b+(uintptr_t)bn&&b<a+(uintptr_t)an;}
extern "C" light_status light_ffn_silu_mul_m512(uint16_t*out,const float*gate,const float*up,void*stream){
 const uintptr_t po=(uintptr_t)out,pg=(uintptr_t)gate,pu=(uintptr_t)up;
 if(!valid_range(po,LIGHT_FFN_OUT_BYTES)||!valid_range(pg,LIGHT_FFN_IN_BYTES)||!valid_range(pu,LIGHT_FFN_IN_BYTES)) return LIGHT_ERR_ARGUMENT;
 if((po&1u)||(pg&3u)||(pu&3u)) return LIGHT_ERR_SAFETY;
 if(overlap(po,LIGHT_FFN_OUT_BYTES,pg,LIGHT_FFN_IN_BYTES)||overlap(po,LIGHT_FFN_OUT_BYTES,pu,LIGHT_FFN_IN_BYTES)||overlap(pg,LIGHT_FFN_IN_BYTES,pu,LIGHT_FFN_IN_BYTES)) return LIGHT_ERR_ARGUMENT;
 void*args[3]={&out,&gate,&up}; const hipError_t rc=hipLaunchKernel((const void*)light_ffn_silu_mul_m512_kernel,dim3(LIGHT_FFN_BLOCKS),dim3(LIGHT_FFN_THREADS),args,0,(hipStream_t)stream); return rc==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;
}