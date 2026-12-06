// Original short-convolution kernels, retained as a GPU arithmetic oracle.
#include <hip/hip_runtime.h>
#include <stdint.h>
extern "C" __global__ void
reference_conv(float *q, float *k, float *v, float *state,
                              const float *mixed, const float *kernel,
                              uint32_t tokens, int clear, float eps) {
  uint32_t channel = blockIdx.x, lane = threadIdx.x;
  if (channel >= 10240u || lane)
    return;
  if (clear) {
    state[channel * 3u] = 0;
    state[channel * 3u + 1] = 0;
    state[channel * 3u + 2] = 0;
  }
  for (uint32_t t = 0; t < tokens; t++) {
    float x = mixed[(uint64_t)t * 10240u + channel];
    float y = state[channel * 3u] * kernel[channel * 4u] +
              state[channel * 3u + 1] * kernel[channel * 4u + 1] +
              state[channel * 3u + 2] * kernel[channel * 4u + 2] +
              x * kernel[channel * 4u + 3];
    state[channel * 3u] = state[channel * 3u + 1];
    state[channel * 3u + 1] = state[channel * 3u + 2];
    state[channel * 3u + 2] = x;
    y = y / (1.0f + expf(-y));
    if (channel < 2048u)
      q[(uint64_t)t * 2048u + channel] = y;
    else if (channel < 4096u)
      k[(uint64_t)t * 2048u + channel - 2048u] = y;
    else
      v[(uint64_t)t * 6144u + channel - 4096u] = y;
  }
}
extern "C" __global__ void reference_conv_batch(
    float *q, float *k, float *v, float *first_state,
    uint64_t state_stride_floats, const float *mixed, const float *kernel,
    uint32_t rows, float eps) {
  uint32_t channel = blockIdx.x, row = blockIdx.y;
  if (channel >= 10240u || row >= rows || threadIdx.x)
    return;
  float *state = first_state + (uint64_t)row * state_stride_floats;
  float x = mixed[(uint64_t)row * 10240u + channel];
  float y = state[channel * 3u] * kernel[channel * 4u] +
            state[channel * 3u + 1] * kernel[channel * 4u + 1] +
            state[channel * 3u + 2] * kernel[channel * 4u + 2] +
            x * kernel[channel * 4u + 3];
  state[channel * 3u] = state[channel * 3u + 1];
  state[channel * 3u + 1] = state[channel * 3u + 2];
  state[channel * 3u + 2] = x;
  y = y / (1.0f + expf(-y));
  if (channel < 2048u)
    q[(uint64_t)row * 2048u + channel] = y;
  else if (channel < 4096u)
    k[(uint64_t)row * 2048u + channel - 2048u] = y;
  else
    v[(uint64_t)row * 6144u + channel - 4096u] = y;
}
