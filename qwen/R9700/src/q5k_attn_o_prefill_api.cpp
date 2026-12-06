#include "light_q5k_attn_o_prefill.h"
#include <hip/hip_runtime.h>
#include <stdint.h>
extern "C" __global__ void qpack_wmma_m512_mt512_n5120_k6144_t13_f16(float*,const uint16_t*,const uint8_t*);
static int ov_o(const void*a,uint64_t an,const void*b,uint64_t bn){uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return !a||!b||an>UINTPTR_MAX-x||bn>UINTPTR_MAX-y||x<y+bn&&y<x+an;}
extern "C" light_status light_q5k_attn_o_m512_launch(float*out,const uint16_t*in,const uint8_t*w,void*st){if(ov_o(out,LIGHT_Q5K_ATTN_O_OUTPUT_BYTES,in,LIGHT_Q5K_ATTN_O_INPUT_BYTES)||ov_o(out,LIGHT_Q5K_ATTN_O_OUTPUT_BYTES,w,LIGHT_Q5K_ATTN_O_WEIGHT_BYTES)||ov_o(in,LIGHT_Q5K_ATTN_O_INPUT_BYTES,w,LIGHT_Q5K_ATTN_O_WEIGHT_BYTES))return LIGHT_ERR_ARGUMENT;hipLaunchKernelGGL(qpack_wmma_m512_mt512_n5120_k6144_t13_f16,dim3(160u),dim3(1024u),0,(hipStream_t)st,out,in,w);return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;}