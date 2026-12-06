#include <hip/hip_runtime.h>
#include <stdint.h>
static __device__ float q6hf(const uint8_t *p) {
    uint16_t h = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return (float)__builtin_bit_cast(_Float16, h);
}
/* GGML block_q6_K: ql[128], qh[64], scales[16], d[2]. */
static __device__ int q6q(const uint8_t *p, uint32_t d) {
    uint32_t half = d >> 7u;
    uint32_t quarter = (d >> 5u) & 3u;
    uint32_t l = d & 31u;
    uint32_t ql = half * 64u + (quarter & 1u) * 32u + l;
    uint32_t qh = 128u + half * 32u + l;
    uint32_t lo = (p[ql] >> (quarter >= 2u ? 4u : 0u)) & 15u;
    uint32_t hi = (p[qh] >> (quarter * 2u)) & 3u;
    return (int)(lo | (hi << 4u)) - 32;
}
extern "C" __global__ __launch_bounds__(1024)
void light_q6k_attn_o_m512_kernel(float *out, const uint16_t *x, const uint8_t *w) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t wave = threadIdx.x >> 5u;
    uint32_t n = blockIdx.x * 32u + wave;
    uint32_t m = blockIdx.y;
    if (n >= 5120u) return;
    float sum = 0.0f;
    for (uint32_t b = 0; b < 24u; ++b) {
        const uint8_t *p = w + ((uint64_t)n * 24u + b) * 210u;
        float dscale = q6hf(p + 208u);
        for (uint32_t j = 0; j < 8u; ++j) {
            uint32_t d = lane + j * 32u;
            int q = q6q(p, d);
            int scale = (int)(int8_t)p[192u + (d >> 4u)];
            float xv = (float)__builtin_bit_cast(_Float16,
                                                  x[(uint64_t)m * 6144u + b * 256u + d]);
            sum += (float)q * (float)scale * dscale * xv;
        }
    }
    for (uint32_t s = 16u; s; s >>= 1u) sum += __shfl_down(sum, s, 32);
    if (!lane) out[(uint64_t)m * 5120u + n] = sum;
}