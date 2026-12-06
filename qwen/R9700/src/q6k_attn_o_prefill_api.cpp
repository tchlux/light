#include "light_q6k_attn_o_prefill.h"
#include <hip/hip_runtime.h>
#include <stdint.h>
extern "C" __global__ void light_q6k_attn_o_m512_kernel(float*, const uint16_t*, const uint8_t*);
static int valid_range(uintptr_t p, uint64_t n) {
    return n <= (uint64_t)UINTPTR_MAX && p <= UINTPTR_MAX - (uintptr_t)n;
}
static int overlap(uintptr_t a, uint64_t an, uintptr_t b, uint64_t bn) {
    return a < b + (uintptr_t)bn && b < a + (uintptr_t)an;
}
extern "C" light_status light_q6k_attn_o_m512_launch(float *out, const uint16_t *in,
                                                       const void *weight, void *st) {
    if (!out || !in || !weight) return LIGHT_ERR_ARGUMENT;
    const uintptr_t po = (uintptr_t)out, pi = (uintptr_t)in, pw = (uintptr_t)weight;
    if ((po & 3u) || (pi & 1u)) return LIGHT_ERR_SAFETY;
    if (!valid_range(po, LIGHT_Q6K_ATTN_O_OUTPUT_BYTES) ||
        !valid_range(pi, LIGHT_Q6K_ATTN_O_INPUT_BYTES) ||
        !valid_range(pw, LIGHT_Q6K_ATTN_O_WEIGHT_BYTES)) return LIGHT_ERR_ARGUMENT;
    if (overlap(po, LIGHT_Q6K_ATTN_O_OUTPUT_BYTES, pi, LIGHT_Q6K_ATTN_O_INPUT_BYTES) ||
        overlap(po, LIGHT_Q6K_ATTN_O_OUTPUT_BYTES, pw, LIGHT_Q6K_ATTN_O_WEIGHT_BYTES) ||
        overlap(pi, LIGHT_Q6K_ATTN_O_INPUT_BYTES, pw, LIGHT_Q6K_ATTN_O_WEIGHT_BYTES))
        return LIGHT_ERR_ARGUMENT;
    void *args[3] = { &out, &in, &weight };
    hipError_t launch_status = hipLaunchKernel((const void *)light_q6k_attn_o_m512_kernel,
                                             dim3(160u, 512u), dim3(1024u), args, 0,
                                             (hipStream_t)st);
    return launch_status == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}