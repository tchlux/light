#include "light.h"
#include "light_runtime.h"
#include "light_stream.h"
#include "light_fattn_lanes.h"
#define LIGHT_FATTN_SPLIT
#include "../vendor/llama.cpp/ggml/src/ggml-cuda/fattn-tile.cuh"

extern "C" __global__ void light_fattn_causal_mask_kernel(
    half *mask, uint32_t rows, uint32_t context, uint32_t base) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t total = (uint64_t)rows * context;
  if (i >= total) return;
  const uint32_t row = (uint32_t)(i / context), pos = (uint32_t)(i % context);
  mask[i] = pos <= base + row ? __float2half(0.0f) : __float2half(-INFINITY);
}

// A reversed one-element row stride describes every causal row using one
// shared run of zeroes followed by masked elements.
static __global__ void causal_mask(half *mask, uint32_t context, uint32_t rows,
                                   int *ends, uint32_t base) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < context + rows) mask[i] = __float2half(i < context ? 0.0f : -INFINITY);
  if (ends && i < rows / 16u) ends[i] = base + (i / 4u + 1u) * 64u;
}

template<bool split = false, bool multi = false, int ncols1 = 16, int ncols2 = 1>
static light_status launch_fattn(
    float *out, half *mask, uint64_t mask_bytes, const float *q,
    const void *cache, uint32_t rows, uint32_t base, uint32_t capacity,
    void *stream_ptr, bool grouped, bool dense = false, const void *prefix = nullptr, uint32_t shared = 0, light_fattn_lanes lanes = {}, uint32_t nlanes = 1) {
  const uint32_t context = base + rows;
  const uint64_t mask_count = (uint64_t(context) + rows + 1u) & ~1ull;
  if (!out || !mask || !q || !cache || !rows || rows > 512u ||
      (rows % 16u) != 0u ||
      !capacity || base < shared || base - shared > capacity || rows > capacity - (base - shared) ||
      mask_bytes < mask_count * sizeof(half) + (grouped ? rows / 16u * sizeof(int) : 0u))
    return LIGHT_ERR_ARGUMENT;
  cudaStream_t stream = (cudaStream_t)light_stream_resolve(stream_ptr);
  int *ends = grouped ? reinterpret_cast<int *>(mask + mask_count) : nullptr;
  if (dense) {
    if (mask_bytes < uint64_t(rows) * context * sizeof(half)) return LIGHT_ERR_ARGUMENT;
    light_fattn_causal_mask_kernel<<<(uint64_t(rows) * context + 255) / 256, 256, 0, stream>>>(mask, rows, context, base);
  } else {
    causal_mask<<<(context + rows + 255u) / 256u, 256u, 0, stream>>>(mask, context, rows, ends, base);
  }
  if (hipGetLastError() != hipSuccess) return LIGHT_ERR_IO;

  constexpr int DKQ = 256, DV = 256;
  constexpr bool softcap = false;
  constexpr int nthreads = 256;
  static_assert(ncols1*ncols2 == 16, "unexpected flash-attention tile");
  static_assert(nthreads % 32 == 0, "invalid flash-attention wave count");
  const uint3 rows_magic = init_fastdiv_values(rows);
  const char *qp = (const char *)q;
  const char *kp = (const char *)cache;
  const char *vp = multi ? kp : kp + (uint64_t)4u * capacity * 256u * sizeof(half);
  const char *mp = (const char *)(mask + (dense ? 0u : rows - 1u));
  const char *sinks = nullptr;
  const int *kv_max = ends;
  float2 *meta = nullptr;
  const float scale = 0.0625f, zero = 0.0f;
  const uint32_t head_log2 = 0;
  const int32_t ne00 = 256, ne02 = 24, ne03 = 1;
  const int32_t nb01 = 24 * 256 * sizeof(float), nb02 = 256 * sizeof(float), nb03 = 0;
  const int32_t ne10 = 256, ne11 = (int32_t)context, ne12 = 4, ne13 = 1;
  const int32_t nb11 = 256 * sizeof(half);
  const int32_t nb12 = (int32_t)((uint64_t)capacity * 256u * sizeof(half));
  const int64_t nb13 = 0, nb23 = 0;
  const int32_t nb21 = nb11, nb22 = nb12;
  const int32_t ne31 = (int32_t)context, ne32 = (int32_t)rows, ne33 = 1;
  const int32_t nb31 = dense ? int32_t(context * sizeof(half)) : -int32_t(sizeof(half));
  const int32_t nb32 = 0;
  const int64_t nb33 = 0;
  dim3 grid((rows + ncols1 - 1u) / ncols1, 1u, 24u * nlanes / ncols2);
  dim3 block(32u, nthreads / 32u);
  flash_attn_tile<DKQ, DV, ncols1, ncols2, softcap, split, multi><<<grid, block, 0, stream>>>(
      qp, kp, vp, mp, sinks, kv_max, out, meta, scale, zero, zero, zero,
      head_log2, zero, ne00, rows_magic, ne02, ne03, nb01, nb02, nb03,
      ne10, ne11, ne12, ne13, nb11, nb12, nb13, nb21, nb22, nb23,
      ne31, ne32, ne33, nb31, nb32, nb33, (const char *)prefix, shared, lanes);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
extern "C" light_status light_fattn_prefill_256_capacity(
    float *out, half *mask, uint64_t bytes, const float *q, const void *cache,
    uint32_t rows, uint32_t base, uint32_t capacity, void *stream) {
  // Sharing K/V between two query heads improves reuse. This template omits
  // the final K/V bounds check, so select it only for complete 32-key blocks.
  static const bool share_heads = [] {
#ifdef _WIN32
    size_t bytes = 0;
    return getenv_s(&bytes, nullptr, 0, "LIGHT_DISABLE_FLASH_GQA") == 0 && bytes <= 1;
#else
    const char *value = std::getenv("LIGHT_DISABLE_FLASH_GQA");
    return !value || !*value;
#endif
  }();
  if (share_heads && rows == 512u && (base + rows) % 32u == 0u)
    return launch_fattn<false, false, 8, 2>(out, mask, bytes, q, cache, rows, base, capacity, stream, false);
  return launch_fattn(out, mask, bytes, q, cache, rows, base, capacity, stream, false);
}
extern "C" light_status light_fattn_prefill_grouped_capacity(
    float *out, half *mask, uint64_t bytes, const float *q, const void *cache,
    uint32_t rows, uint32_t base, uint32_t capacity, void *stream) {
  if (rows % 64u) return LIGHT_ERR_ARGUMENT;
  return launch_fattn(out, mask, bytes, q, cache, rows, base, capacity, stream, true);
}
extern "C" light_status light_fattn_dense_reference(
    float *out, half *mask, uint64_t bytes, const float *q, const void *cache,
    uint32_t rows, uint32_t base, uint32_t capacity, void *stream) {
  return launch_fattn(out, mask, bytes, q, cache, rows, base, capacity, stream, false, true);
}
extern "C" light_status light_fattn_prefill_256(
    float *out, half *mask, uint64_t mask_bytes, const float *q,
    const void *cache, uint32_t rows, uint32_t base, void *stream_ptr) {
  return light_fattn_prefill_256_capacity(
      out, mask, mask_bytes, q, cache, rows, base,
      (uint32_t)LIGHT_RUNTIME_CONTEXT_CAPACITY, stream_ptr);
}

extern "C" light_status light_fattn_split_capacity(
    float *out, half *mask, uint64_t bytes, const float *q, const void *tail,
    uint32_t rows, uint32_t base, uint32_t capacity, void *stream,
    const void *prefix, uint32_t shared, bool grouped) {
  if (!prefix || !shared || shared % 256) return LIGHT_ERR_ARGUMENT;
  return launch_fattn<true>(out, mask, bytes, q, tail, rows, base, capacity,
                            stream, grouped, false, prefix, shared);
}

extern "C" light_status light_fattn_multi_capacity(void *mask, uint64_t bytes,
    light_fattn_lanes lanes, uint32_t count, uint32_t rows) {
  if (count < 2 || count > 3 || rows % 16 || !rows) return LIGHT_ERR_ARGUMENT;
  uint32_t base = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const auto &lane = lanes.lane[i];
    if (lane.shared > lane.base || lane.base - lane.shared + rows > lane.capacity)
      return LIGHT_ERR_ARGUMENT;
    base = std::max(base, lane.base);
  }
  const auto &a = lanes.lane[0];
  // Base and capacity here size the common causal mask. Every wave reads its
  // own logical context, tail stride, prefix and output addresses.
  return launch_fattn<true, true>(a.out, (half *)mask, bytes, a.query, a.cache, rows,
      base, base + rows, nullptr, false, false, nullptr, 0, lanes, count);
}
