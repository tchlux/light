#include "light_q5k_ffn_up_prefill.h"
#include <hip/hip_runtime.h>
#include <stdint.h>
extern "C" __global__ void light_q5k_ffn_up_m512_kernel(float*,const _Float16*,const unsigned char*);
static int range_ok(uintptr_t p,uint64_t n){return n<=(uint64_t)UINTPTR_MAX&&p<=UINTPTR_MAX-(uintptr_t)n;}
static int overlap(uintptr_t a,uint64_t an,uintptr_t b,uint64_t bn){
  if(!range_ok(a,an)||!range_ok(b,bn))return 1;
  return a<b+(uintptr_t)bn&&b<a+(uintptr_t)an;
}
extern "C" light_status light_q5k_ffn_up_m512_launch(float*out,const uint16_t*in,const void*weight,void*st){
  if(!out||!in||!weight)return LIGHT_ERR_ARGUMENT;
  const uintptr_t po=(uintptr_t)out,pi=(uintptr_t)in,pw=(uintptr_t)weight;
  if((po&3u)||(pi&1u)||(pw&1u))return LIGHT_ERR_SAFETY;
  if(!range_ok(po,LIGHT_Q5K_FFN_UP_OUTPUT_BYTES)||
     !range_ok(pi,LIGHT_Q5K_FFN_UP_INPUT_BYTES)||
     !range_ok(pw,LIGHT_Q5K_FFN_UP_WEIGHT_BYTES))return LIGHT_ERR_ARGUMENT;
  if(overlap(po,LIGHT_Q5K_FFN_UP_OUTPUT_BYTES,pi,LIGHT_Q5K_FFN_UP_INPUT_BYTES)||
     overlap(po,LIGHT_Q5K_FFN_UP_OUTPUT_BYTES,pw,LIGHT_Q5K_FFN_UP_WEIGHT_BYTES)||
     overlap(pi,LIGHT_Q5K_FFN_UP_INPUT_BYTES,pw,LIGHT_Q5K_FFN_UP_WEIGHT_BYTES))return LIGHT_ERR_ARGUMENT;
  void* args[3]={&out,&in,&weight};
  const hipError_t e=hipLaunchKernel((const void*)light_q5k_ffn_up_m512_kernel,
                                     dim3(544u,1u,1u),dim3(1024u,1u,1u),args,0,(hipStream_t)st);
  return e==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;
}