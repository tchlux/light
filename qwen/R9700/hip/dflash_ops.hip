#include "light_dflash.h"
#include "light_stream.h"
#include "../vendor/llama.cpp/ggml/src/ggml-cuda/common.cuh"
// Keep Q, softmax weights and the V accumulator in FP32. The KV cache remains
// FP16. FP16 accumulation loses visible accuracy over a full 2048-token window.
#undef FAST_FP16_AVAILABLE
#include "../vendor/llama.cpp/ggml/src/ggml-cuda/fattn-tile.cuh"

namespace {
constexpr uint32_t window = 2048, capacity = 2112;
__global__ void pack_features(float *out, const float *in, uint32_t rows, uint32_t stride) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * 25600u) return;
  const uint32_t row = i / 25600u, column = i % 25600u;
  out[i] = in[((uint64_t)(column / 5120u) * stride + row) * 5120u + column % 5120u];
}
__global__ void rope(float *out, const float *in, uint32_t rows, uint32_t heads, uint32_t base) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * heads * 64u) return;
  const uint32_t column = i % 64u, head_row = i / 64u, row = head_row / heads;
  const float angle = (base + row) * powf(10000000.0f, -(float)column / 64.0f);
  const float c = cosf(angle), s = sinf(angle);
  const float x = in[head_row * 128u + column], y = in[head_row * 128u + column + 64u];
  out[head_row * 128u + column] = x * c - y * s;
  out[head_row * 128u + column + 64u] = y * c + x * s;
}
__global__ void conv(float *out, const float *in, const float *base,
    const float *dynamic, uint32_t rows, uint32_t stage) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * 5120u) return;
  const uint32_t row = i / 5120u, column = i % 5120u, group = column / 16u;
  float sum = 0;
  for (uint32_t tap = 0; tap < 2u; ++tap) {
    const float value = row >= tap ? in[(row - tap) * 5120u + column] : 0.0f;
    const float b = base[(stage * 2u + tap) * 5120u + column];
    const float d = dynamic[row * 1280u + (stage * 2u + tap) * 320u + group];
    sum += b * value;
    sum = fmaf(d, value, sum);
  }
  out[i] = sum;
}
__global__ void store(half *cache, const float *key, const float *value,
    uint32_t rows, uint32_t position) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * 1024u) return;
  const uint32_t row = i / 1024u, channel = i % 1024u;
  const uint32_t offset = ((channel / 128u) * window + (position + row) % window) * 128u + channel % 128u;
  cache[offset] = __float2half(key[i]);
  cache[8u * window * 128u + offset] = __float2half(value[i]);
}
__global__ void linearize(half *out, const half *cache, const float *key,
    const float *value, uint32_t rows, uint32_t position) {
  const uint32_t count = min(position, window), total = count + rows;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total * 1024u) return;
  const uint32_t row = i / 1024u, channel = i % 1024u;
  const uint32_t dst = ((channel / 128u) * capacity + row) * 128u + channel % 128u;
  if (row >= count) {
    const uint32_t src = (row - count) * 1024u + channel;
    out[dst] = __float2half(key[src]);
    out[8u * capacity * 128u + dst] = __float2half(value[src]);
    return;
  }
  const uint32_t src = ((channel / 128u) * window + (position - count + row) % window) * 128u + channel % 128u;
  out[dst] = cache[src];
  out[8u * capacity * 128u + dst] = cache[8u * window * 128u + src];
}
__global__ void mask(half *out, uint32_t rows, uint32_t position) {
  const uint32_t count = min(position, window), total = count + rows;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * total) return;
  const int q = (int)count + (int)(i / total), k = (int)(i % total);
  out[i] = __float2half(abs(q - k) < (int)window ? 0.0f : -INFINITY);
}
cudaStream_t stream() { return (cudaStream_t)light_stream_resolve(nullptr); }
light_status status() { return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO; }
}
extern "C" light_status light_dflash_pack_features(float *out, const float *in, uint32_t rows, uint32_t stride) {
  if (!out || !in || !rows || rows > 64 || stride < rows) return LIGHT_ERR_ARGUMENT;
  pack_features<<<(rows * 25600u + 255u) / 256u, 256, 0, stream()>>>(out, in, rows, stride);
  return status();
}
extern "C" light_status light_dflash_rope(float *out, const float *in,
    uint32_t rows, uint32_t heads, uint32_t position) {
  if (!out || !in || !rows || rows > 64 || (heads != 8 && heads != 32)) return LIGHT_ERR_ARGUMENT;
  rope<<<(rows * heads * 64u + 255u) / 256u, 256, 0, stream()>>>(out, in, rows, heads, position);
  return status();
}
extern "C" light_status light_dflash_conv(float *out, const float *in,
    const float *base, const float *dynamic, uint32_t rows, uint32_t stage) {
  if (!out || !in || out == in || !base || !dynamic || !rows || rows > 64 || stage > 1) return LIGHT_ERR_ARGUMENT;
  conv<<<(rows * 5120u + 255u) / 256u, 256, 0, stream()>>>(out, in, base, dynamic, rows, stage);
  return status();
}
extern "C" light_status light_dflash_store(void *cache, const float *key,
    const float *value, uint32_t rows, uint32_t position) {
  if (!cache || !key || !value || !rows || rows > 64) return LIGHT_ERR_ARGUMENT;
  store<<<(rows * 1024u + 255u) / 256u, 256, 0, stream()>>>((half *)cache, key, value, rows, position);
  return status();
}
extern "C" light_status light_dflash_attention(float *out, float *q,
    const float *key, const float *value, const void *cache, void *linear_cache,
    void *mask_storage, uint32_t rows, uint32_t position) {
  if (!out || !q || !key || !value || !cache || !linear_cache || !mask_storage ||
      !rows || rows > 64) return LIGHT_ERR_ARGUMENT;
  const uint32_t count = position < window ? position : window, total = count + rows;
  linearize<<<(total * 1024u + 255u) / 256u, 256, 0, stream()>>>((half *)linear_cache,
      (const half *)cache, key, value, rows, position);
  mask<<<(rows * total + 255u) / 256u, 256, 0, stream()>>>((half *)mask_storage, rows, position);
  // The one-head tile performs bounds checks for the final KV tile. Multi-head
  // tiles require a padded mask/cache; our logical context can have any length.
  constexpr int ncols1 = 8, ncols2 = 1;
  const int threads = ggml_cuda_fattn_tile_get_nthreads(128, 128, ncols1 * ncols2,
                                                     GGML_CUDA_CC_RDNA4);
  const char *kp = (const char *)linear_cache;
  const char *vp = kp + 8u * capacity * 128u * sizeof(half);
  flash_attn_tile<128, 128, ncols1, ncols2, false>
      <<<dim3((rows + ncols1 - 1) / ncols1, 1, 32 / ncols2), dim3(32, threads / 32), 0, stream()>>>(
      (const char *)q, kp, vp, (const char *)mask_storage, nullptr, nullptr, out, nullptr,
      0.08838834764831844f, 0.f, 0.f, 0.f, 0u, 0.f,
      128, init_fastdiv_values(rows), 32, 1, 32 * 128 * 4, 128 * 4, 0,
      128, (int)total, 8, 1, 128 * 2, capacity * 128 * 2, (int64_t)0,
      128 * 2, capacity * 128 * 2, (int64_t)0,
      (int)total, (int)rows, 1, (int)total * 2, (int)(rows * total) * 2, (int64_t)0);
  return status();
}
