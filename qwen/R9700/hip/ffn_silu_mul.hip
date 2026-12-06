#include <hip/hip_runtime.h>
#include <stdint.h>
#include "light_ffn.h"
extern "C" __global__ void light_ffn_silu_mul_m512_kernel(uint16_t *out, const float *gate, const float *up) {
    const uint32_t i=(uint32_t)blockIdx.x*(uint32_t)blockDim.x+(uint32_t)threadIdx.x;
    if(i<LIGHT_FFN_ELEMENTS){ const float g=gate[i]; const float y=(g/(1.0f+expf(-g)))*up[i]; const _Float16 h=(_Float16)y; out[i]=__builtin_bit_cast(uint16_t,h); }
}