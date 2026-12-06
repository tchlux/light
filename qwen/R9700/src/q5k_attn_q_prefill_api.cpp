#include "light_q5k_attn_q_prefill.h"
#include <hip/hip_runtime.h>
#include <stdint.h>
extern "C" __global__ void qpack_wmma_m512_mt512_n12288_k5120_t13_f16(float *,const uint16_t *,const uint8_t *);
static int overlap(const void*a,uint64_t an,const void*b,uint64_t bn){uintptr_t ap=(uintptr_t)a,bp=(uintptr_t)b;if(ap>UINTPTR_MAX-an||bp>UINTPTR_MAX-bn)return 1;return ap<bp+bn&&bp<ap+an;}
extern "C" light_status light_q5k_attn_q_m512_launch(float*out,const uint16_t*x,const uint8_t*w,void*stream){
 if(!out||!x||!w)return LIGHT_ERR_ARGUMENT;
 if(((uintptr_t)out&3u)||((uintptr_t)x&1u))return LIGHT_ERR_SAFETY;
 if(overlap(out,LIGHT_Q5K_ATTN_Q_OUTPUT_BYTES,x,LIGHT_Q5K_ATTN_Q_INPUT_BYTES)||overlap(out,LIGHT_Q5K_ATTN_Q_OUTPUT_BYTES,w,LIGHT_Q5K_ATTN_Q_WEIGHT_BYTES)||overlap(x,LIGHT_Q5K_ATTN_Q_INPUT_BYTES,w,LIGHT_Q5K_ATTN_Q_WEIGHT_BYTES))return LIGHT_ERR_ARGUMENT;
 hipLaunchKernelGGL(qpack_wmma_m512_mt512_n12288_k5120_t13_f16,dim3(384u,1u,1u),dim3(1024u,1u,1u),0,(hipStream_t)stream,out,x,w);
 return hipGetLastError()==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;
}