#include "light_speculative.h"
#include "light_stream.h"
#include <hip/hip_runtime.h>

namespace {
constexpr uint64_t conv_floats = 3ull * 10240u;
constexpr uint64_t matrix_floats = 48ull * 128u * 128u;
constexpr uint64_t layer_floats = conv_floats + matrix_floats;

__global__ __launch_bounds__(512, 1)
void commit_matrix(float *state, const float *journal, uint32_t rows,
                   uint32_t accepted) {
  __shared__ float partial[4u * 128u];
  __shared__ float delta[128u];
  const uint32_t layer = blockIdx.x / 48u, head = blockIdx.x % 48u;
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t part = wave & 3u, value = (wave >> 2) * 32u + lane;
  const uint32_t key_begin = part * 32u;
  float *matrix = state + layer * layer_floats + conv_floats +
                  (uint64_t)head * 128u * 128u;
  const float *keys = journal + (uint64_t)layer * rows * LIGHT_SPEC_FACTOR_WIDTH;
  const float *values = keys + (uint64_t)rows * LIGHT_SPEC_K_WIDTH;
  const float *betas = values + (uint64_t)rows * LIGHT_SPEC_V_WIDTH;
  const float *decays = betas + (uint64_t)rows * LIGHT_SPEC_CONTROL_WIDTH;
  float current[32];
  for (uint32_t j = 0; j < 32u; ++j)
    current[j] = matrix[(key_begin + j) * 128u + value];
  for (uint32_t t = 0; t < accepted; ++t) {
    const float *key = keys + (uint64_t)t * LIGHT_SPEC_K_WIDTH + (head % 16u) * 128u;
    const float decay = decays[t * 48u + head];
    float prediction = 0.0f;
    for (uint32_t j = 0; j < 32u; ++j) {
      current[j] *= decay;
      prediction = fmaf(current[j], key[key_begin + j], prediction);
    }
    partial[part * 128u + value] = prediction;
    __syncthreads();
    if (part == 0u)
      delta[value] = (values[(uint64_t)t * LIGHT_SPEC_V_WIDTH + head * 128u + value] -
          (partial[value] + partial[128u + value] + partial[256u + value] +
           partial[384u + value])) * betas[t * 48u + head];
    __syncthreads();
    for (uint32_t j = 0; j < 32u; ++j)
      current[j] += delta[value] * key[key_begin + j];
    __syncthreads();
  }
  for (uint32_t j = 0; j < 32u; ++j)
    matrix[(key_begin + j) * 128u + value] = current[j];
}

__global__ void commit_conv(float *state, const float *journal, uint32_t rows,
                            uint32_t accepted) {
  const uint32_t channel = blockIdx.x * 256u + threadIdx.x, layer = blockIdx.y;
  if (channel >= LIGHT_SPEC_CONV_WIDTH) return;
  float *history = state + layer * layer_floats + channel * 3u;
  const float *raw = journal + (uint64_t)layer * rows * LIGHT_SPEC_FACTOR_WIDTH +
      (uint64_t)rows * (LIGHT_SPEC_K_WIDTH + LIGHT_SPEC_V_WIDTH + 2u * 48u);
  const float old[3] = {history[0], history[1], history[2]};
  for (uint32_t i = 0; i < 3u; ++i) {
    const int position = (int)accepted + (int)i - 3;
    history[i] = position >= 0 ? raw[(uint64_t)position * LIGHT_SPEC_CONV_WIDTH + channel]
                                : old[position + 3];
  }
}
}

extern "C" light_status light_speculative_commit_state(float *state,
    const float *journal, uint32_t rows, uint32_t accepted, void *stream) {
  if (!state || !journal || !rows || rows > LIGHT_EXECUTOR_VERIFY_MAX_ROWS ||
      accepted > rows) return LIGHT_ERR_ARGUMENT;
  if (!accepted) return LIGHT_OK;
  const auto hs = (hipStream_t)light_stream_resolve(stream);
  hipLaunchKernelGGL(commit_matrix, dim3(48u * 48u), dim3(512u), 0, hs,
                     state, journal, rows, accepted);
  if (hipGetLastError() != hipSuccess) return LIGHT_ERR_IO;
  hipLaunchKernelGGL(commit_conv, dim3(40u, 48u), dim3(256u), 0, hs,
                     state, journal, rows, accepted);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
