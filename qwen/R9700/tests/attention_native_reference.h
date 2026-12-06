// Frozen pre-optimization GPU oracle; same per-head FP32 operation order.
static __device__ __forceinline__ float fromh(uint16_t u) {
  return (float)__builtin_bit_cast(_Float16, u);
}
extern "C" __global__ __launch_bounds__(
    32) void attention_six_head_reference(float *out, const float *q,
                                              const float *cache, uint32_t rows,
                                              uint32_t base,
                                              uint32_t capacity) {
  uint32_t z = blockIdx.x, row = z >> 2, kh = z & 3u, lane = threadIdx.x,
           qh0 = kh * 6u, context = base + row + 1u;
  const uint16_t *values = (const uint16_t *)cache;
  float mx[6], den[6], dot[6], acc[6][8];
  for (uint32_t h = 0; h < 6; h++) {
    mx[h] = -3.402823466e38f;
    den[h] = 0;
    for (uint32_t j = 0; j < 8; j++)
      acc[h][j] = 0;
  }
  for (uint32_t n = 0; n < context; n++) {
    float vv[8];
    for (uint32_t h = 0; h < 6; h++)
      dot[h] = 0;
    for (uint32_t j = 0; j < 8; j++) {
      uint32_t d = lane + j * 32u;
      uint64_t ki = ((uint64_t)kh * capacity + n) * 256u + d,
               vi = (((uint64_t)4u + kh) * capacity + n) * 256u + d;
      float kk = fromh(values[ki]);
      vv[j] = fromh(values[vi]);
      for (uint32_t h = 0; h < 6; h++)
        dot[h] += q[((uint64_t)row * 24u + qh0 + h) * 256u + d] * kk;
    }
    for (uint32_t s = 16; s; s >>= 1)
      for (uint32_t h = 0; h < 6; h++)
        dot[h] += __shfl_down(dot[h], s, 32);
    for (uint32_t h = 0; h < 6; h++) {
      float score = __shfl(dot[h], 0, 32) * 0.0625f, nm = fmaxf(mx[h], score),
            aa = expf(mx[h] - nm), ww = expf(score - nm);
      den[h] = den[h] * aa + ww;
      mx[h] = nm;
      for (uint32_t j = 0; j < 8; j++)
        acc[h][j] = acc[h][j] * aa + vv[j] * ww;
    }
  }
  for (uint32_t h = 0; h < 6; h++)
    for (uint32_t j = 0; j < 8; j++) {
      uint32_t d = lane + j * 32u;
      out[((uint64_t)row * 24u + qh0 + h) * 256u + d] = acc[h][j] / den[h];
    }
}
