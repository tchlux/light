#include "light_q4k_ffn_gate_prefill.h"
#include <hip/hip_runtime.h>
#include <stdint.h>
extern "C" __global__ void light_q4k_ffn_gate_m512_kernel(float *,const uint16_t *,const uint8_t *);
static int range_ok(uintptr_t p,uint64_t n){return n<=(uint64_t)UINTPTR_MAX&&p<=UINTPTR_MAX-(uintptr_t)n;}
static int overlap(uintptr_t a,uint64_t an,uintptr_t b,uint64_t bn){if(!range_ok(a,an)||!range_ok(b,bn))return 1;return a<b+(uintptr_t)bn&&b<a+(uintptr_t)an;}
extern "C" light_status light_q4k_ffn_gate_m512_launch(float*out,const uint16_t*in,const void*weight,void*st){
 if(!out||!in||!weight)return LIGHT_ERR_ARGUMENT; const uintptr_t po=(uintptr_t)out,pi=(uintptr_t)in,pw=(uintptr_t)weight; if((po&3u)||(pi&1u))return LIGHT_ERR_SAFETY;
 if(!range_ok(po,LIGHT_Q4K_FFN_GATE_OUTPUT_BYTES)||!range_ok(pi,LIGHT_Q4K_FFN_GATE_INPUT_BYTES)||!range_ok(pw,LIGHT_Q4K_FFN_GATE_WEIGHT_BYTES))return LIGHT_ERR_ARGUMENT;
 if(overlap(po,LIGHT_Q4K_FFN_GATE_OUTPUT_BYTES,pi,LIGHT_Q4K_FFN_GATE_INPUT_BYTES)||overlap(po,LIGHT_Q4K_FFN_GATE_OUTPUT_BYTES,pw,LIGHT_Q4K_FFN_GATE_WEIGHT_BYTES)||overlap(pi,LIGHT_Q4K_FFN_GATE_INPUT_BYTES,pw,LIGHT_Q4K_FFN_GATE_WEIGHT_BYTES))return LIGHT_ERR_ARGUMENT;
 void*args[3]={&out,&in,&weight}; const hipError_t e=hipLaunchKernel((const void*)light_q4k_ffn_gate_m512_kernel,dim3(544u,1u),dim3(1024u),args,0,(hipStream_t)st); return e==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;
}
