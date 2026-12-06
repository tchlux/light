#include "light_model_ops.h"
#include "light_runtime.h"
#include "light_stream.h"
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <cstdlib>
extern "C" __global__ void light_attention_parallel_tile_kernel(float *, const float *,
    const float *, uint32_t, uint32_t, uint32_t, const void *, uint32_t, uint32_t);
extern "C" hipError_t light_attention_shared_heads_launch(float *, const float *, const float *,
    unsigned, unsigned, unsigned, hipStream_t);
static bool parallel_attention_enabled() {
  static const bool enabled=[] {
#ifdef _WIN32
    size_t size=0;
    return getenv_s(&size,nullptr,0,"LIGHT_DISABLE_PARALLEL_ATTENTION")==0 && size <= 1;
#else
    const char *value = std::getenv("LIGHT_DISABLE_PARALLEL_ATTENTION");
    return !value || !*value;
#endif
  }();
  return enabled;
}
static bool parallel_attention(uint32_t context) {
  return parallel_attention_enabled() && context >= 512u && context <= 8192u;
}
extern "C" __global__ void light_rmsnorm_f32_kernel(float *, const float *,
                                                    const float *, uint32_t,
                                                    float);
extern "C" __global__ void light_add_f32_kernel(float *, const float *,
                                                const float *, uint64_t);
extern "C" __global__ void light_silu_mul_f32_kernel(float *, const float *,
                                                     uint64_t);
extern "C" __global__ void light_sigmoid_f32_kernel(float *, uint64_t);
extern "C" __global__ void
light_delta_controls_kernel(float *, float *, const float *, const float *,
                            const float *, const float *, uint32_t);
extern "C" __global__ void
light_delta_conv_split_kernel(float *, float *, float *, float *, const float *,
                              const float *, uint32_t, int, float);
extern "C" __global__ void
light_delta_conv_split_batch_kernel(float *, float *, float *, float *,
                                    uint64_t, const float *, const float *,
                                    uint32_t, float);
extern "C" __global__ void
light_delta_conv_prefill_kernel(float *, float *, float *, const float *,
                                const float *, const float *, uint32_t, int);
extern "C" __global__ void light_delta_conv_state_kernel(float *, const float *,
                                                         uint32_t);
extern "C" __global__ void light_delta_l2_kernel(float *, uint32_t, float);
extern "C" __global__ void light_delta_norm_gate_kernel(float *, const float *,
                                                        const float *,
                                                        const float *, float);
extern "C" __global__ void
light_attn_split_q_gate_kernel(float *, float *, const float *, uint32_t);
extern "C" __global__ void light_mrope_text_kernel(float *, const float *,
                                                   uint32_t, uint32_t, uint32_t,
                                                   float);
extern "C" __global__ void
light_mrope_text_same_position_kernel(float *, const float *, uint32_t,
                                      uint32_t, uint32_t, float);
extern "C" __global__ void
light_mrope_text_positions_kernel(float *, const float *, uint32_t, uint32_t,
                                  const uint32_t *, uint32_t, float);
extern "C" __global__ void light_mrope_visual_kernel(
    float *, const float *, uint32_t, uint32_t, const uint32_t *, float);
extern "C" __global__ void
light_q8kv_store_native_kernel(float *, const float *, const float *, uint32_t,
                               uint32_t, uint32_t);
extern "C" __global__ void
light_attention_native_tile_kernel(float *, const float *, const float *,
                                   uint32_t, uint32_t, uint32_t);
extern "C" __global__ void
light_attention_native_merge_kernel(float *, const float *, uint32_t);
extern "C" __global__ void
light_q8_attention_native_kernel(float *, const float *, const float *,
                                 uint32_t, uint32_t, uint32_t);
extern "C" __global__ void
light_q8_attention_short_kernel(float *, const float *, const float *,
                                uint32_t, uint32_t, uint32_t);
extern "C" __global__ void
light_attention_native_tile_batch_kernel(float *, const float *, const float *,
                                         uint64_t, uint32_t, uint32_t,
                                         uint32_t);
extern "C" __global__ void light_attention_native_tile_descriptor_kernel(
    float *, const float *, const void *, uint32_t, uint32_t, uint32_t);
extern "C" __global__ void
light_q8kv_store_descriptor_kernel(const void *, const float *, const float *,
                                   uint32_t, uint32_t);
extern "C" __global__ void light_prepare_attention_descriptors_kernel(
    void *, const unsigned char *, const uint32_t *, const uint32_t *,
    const uint32_t *, uint32_t, uint32_t, uint32_t);
extern "C" __global__ void
light_attention_native_merge_batch_kernel(float *, const float *, uint32_t,
                                          uint32_t);
extern "C" __global__ void
light_attention_prefill_partition_kernel(float *, const float *, const float *,
                                         uint32_t, uint32_t, uint32_t);
extern "C" __global__ void light_attention_prefill_merge_kernel(float *,
                                                                const float *,
                                                                uint32_t,
                                                                uint32_t);
extern "C" __global__ void
light_attention_prefill_shared_kernel(float *, const float *, const float *,
                                      uint32_t, uint32_t);
extern "C" __global__ void light_attn_gate_f32_kernel(float *, const float *,
                                                      uint64_t);
extern "C" __global__ void light_round_f16_f32_kernel(float *, uint64_t);
extern "C" __global__ void light_cast_f16_kernel(uint16_t *, const float *,
                                                 uint64_t);
extern "C" __global__ void light_cast_f16_pair_kernel(uint16_t *, uint16_t *,
                                                      const float *, uint64_t);
extern "C" __global__ void light_q8_residual_f32_kernel(float *, const float *,
                                                        const unsigned char *,
                                                        uint32_t, uint32_t);
extern "C" __global__ void
light_q8_d4_residual_f32_kernel(float *, const float *, const unsigned char *,
                                uint32_t, uint32_t);
extern "C" __global__ void light_q8_zero_sums_kernel(unsigned char *, uint64_t);
extern "C" __global__ void light_q8_sum_correction_kernel(unsigned char *,
                                                          const float *,
                                                          const unsigned char *,
                                                          uint32_t, uint32_t);
extern "C" __global__ void
light_q8_interleave_rows_kernel(unsigned char *, const unsigned char *,
                                const unsigned char *, uint32_t, uint32_t);
static light_status launch(const void *k, dim3 grid, dim3 block, void **args,
                           void *s) {
  return hipLaunchKernel(k, grid, block, args, 0,
                         (hipStream_t)light_stream_resolve(s)) == hipSuccess
             ? LIGHT_OK
             : LIGHT_ERR_IO;
}
extern "C" light_status light_rmsnorm_f32(float *out, const float *in,
                                          const float *w, uint32_t rows,
                                          uint32_t width, float eps, void *s) {
  uint32_t maxrows = width == 5120u ? 512u : (width == 256u ? 12288u : 24576u);
  if (!out || !in || !w || !rows || rows > maxrows ||
      (width != 5120u && width != 256u && width != 128u) || eps <= 0)
    return LIGHT_ERR_ARGUMENT;
  void *a[] = {&out, &in, &w, &width, &eps};
  return launch((const void *)light_rmsnorm_f32_kernel, dim3(rows), dim3(256),
                a, s);
}
extern "C" light_status light_add_f32(float *out, const float *a,
                                      const float *b, uint64_t n, void *s) {
  if (!out || !a || !b || !n || n > 64ull * 248320ull)
    return LIGHT_ERR_ARGUMENT;
  void *x[] = {&out, &a, &b, &n};
  return launch((const void *)light_add_f32_kernel,
                dim3((uint32_t)((n + 255) / 256)), dim3(256), x, s);
}
extern "C" light_status light_silu_mul_f32(float *g, const float *u, uint64_t n,
                                           void *s) {
  if (!g || !u || !n || n > 512ull * 17408ull)
    return LIGHT_ERR_ARGUMENT;
  void *x[] = {&g, &u, &n};
  return launch((const void *)light_silu_mul_f32_kernel,
                dim3((uint32_t)((n + 255) / 256)), dim3(256), x, s);
}
extern "C" light_status light_sigmoid_f32(float *d, uint64_t n, void *s) {
  if (!d || !n || n > 512ull * 12288ull)
    return LIGHT_ERR_ARGUMENT;
  void *x[] = {&d, &n};
  return launch((const void *)light_sigmoid_f32_kernel,
                dim3((uint32_t)((n + 255) / 256)), dim3(256), x, s);
}
extern "C" light_status light_delta_controls(float *d, float *b, const float *a,
                                             const float *br, const float *aa,
                                             const float *bias, uint32_t rows,
                                             void *s) {
  if (!d || !b || !a || !br || !aa || !bias || !rows || rows > 512u)
    return LIGHT_ERR_ARGUMENT;
  void *x[] = {&d, &b, &a, &br, &aa, &bias, &rows};
  return launch((const void *)light_delta_controls_kernel,
                dim3((rows * 48u + 255u) / 256u), dim3(256), x, s);
}
extern "C" light_status light_delta_conv_split(float *q, float *k, float *v,
                                               float *state, const float *mixed,
                                               const float *kernel,
                                               uint32_t tokens, int clear,
                                               float eps, void *s) {
  return light_delta_conv_split_mode(q,k,v,state,mixed,kernel,tokens,clear,eps,1,s);
}
extern "C" light_status light_delta_conv_split_mode(float *q, float *k, float *v,
                                               float *state, const float *mixed,
                                               const float *kernel,
                                               uint32_t tokens, int clear,
                                               float eps, int write_state, void *s) {
  if (!q || !k || !v || !state || !mixed || !kernel || !tokens ||
      tokens > 512u || eps <= 0)
    return LIGHT_ERR_ARGUMENT;
  light_status z;
  if (tokens >= 3u) {
    void *x[] = {&q, &k, &v, &state, &mixed, &kernel, &tokens, &clear};
    z = launch((const void *)light_delta_conv_prefill_kernel,
               dim3(320u, (tokens + 7u) / 8u), dim3(32u, 8u), x, s);
    if (z != LIGHT_OK)
      return z;
    if (write_state) {
      void *u[] = {&state, &mixed, &tokens};
      z = launch((const void *)light_delta_conv_state_kernel, dim3(40u), dim3(256u), u, s);
    }
  } else {
    void *x[] = {&q, &k, &v, &state, &mixed, &kernel, &tokens, &clear, &eps};
    z = launch((const void *)light_delta_conv_split_kernel, dim3(80u),
               dim3(128u), x, s);
  }
  if (z != LIGHT_OK)
    return z;
  uint32_t vectors = tokens * 16u;
  void *qargs[] = {&q, &vectors, &eps};
  z = launch((const void *)light_delta_l2_kernel, dim3(vectors), dim3(128),
             qargs, s);
  if (z != LIGHT_OK)
    return z;
  void *kargs[] = {&k, &vectors, &eps};
  return launch((const void *)light_delta_l2_kernel, dim3(vectors), dim3(128),
                kargs, s);
}
extern "C" light_status
light_delta_conv_split_batch(float *q, float *k, float *v, float *state,
                             uint64_t stride_bytes, const float *mixed,
                             const float *kernel, uint32_t rows, float eps,
                             void *s) {
  if (!q || !k || !v || !state || !stride_bytes || (stride_bytes & 3u) ||
      !mixed || !kernel || !rows || rows > 8u || eps <= 0)
    return LIGHT_ERR_ARGUMENT;
  uint64_t stride = stride_bytes / 4u;
  void *x[] = {&q, &k, &v, &state, &stride, &mixed, &kernel, &rows, &eps};
  light_status z = launch((const void *)light_delta_conv_split_batch_kernel,
                          dim3(80u, rows), dim3(128u), x, s);
  if (z != LIGHT_OK)
    return z;
  uint32_t vectors = rows * 16u;
  void *qargs[] = {&q, &vectors, &eps};
  z = launch((const void *)light_delta_l2_kernel, dim3(vectors), dim3(128),
             qargs, s);
  if (z != LIGHT_OK)
    return z;
  void *kargs[] = {&k, &vectors, &eps};
  return launch((const void *)light_delta_l2_kernel, dim3(vectors), dim3(128),
                kargs, s);
}
extern "C" light_status light_delta_norm_gate(float *out, const float *in,
                                              const float *z, const float *w,
                                              uint32_t tokens, float eps,
                                              void *s) {
  if (!out || !in || !z || !w || !tokens || tokens > 512u || eps <= 0)
    return LIGHT_ERR_ARGUMENT;
  void *x[] = {&out, &in, &z, &w, &eps};
  return launch((const void *)light_delta_norm_gate_kernel, dim3(tokens * 48u),
                dim3(128), x, s);
}
extern "C" light_status light_attn_split_q_gate(float *q, float *g,
                                                const float *j, uint32_t rows,
                                                void *s) {
  if (!q || !g || !j || !rows || rows > 512u)
    return LIGHT_ERR_ARGUMENT;
  void *x[] = {&q, &g, &j, &rows};
  return launch((const void *)light_attn_split_q_gate_kernel, dim3(24u, rows),
                dim3(256), x, s);
}
extern "C" light_status light_mrope_text(float *out, const float *in,
                                         uint32_t rows, uint32_t heads,
                                         uint32_t base, float rope, void *s) {
  if (!out || !in || !rows || rows > 512u || (heads != 4u && heads != 24u) ||
      base + rows > LIGHT_RUNTIME_KV_ARENA_TOKENS || rope <= 0)
    return LIGHT_ERR_ARGUMENT;
  void *x[] = {&out, &in, &rows, &heads, &base, &rope};
  return launch((const void *)light_mrope_text_kernel, dim3(rows * heads),
                dim3(32), x, s);
}
extern "C" light_status
light_mrope_text_same_position(float *out, const float *in, uint32_t rows,
                               uint32_t heads, uint32_t position, float rope,
                               void *s) {
  if (!out || !in || !rows || rows > 512u || (heads != 4u && heads != 24u) ||
      position >= LIGHT_RUNTIME_KV_ARENA_TOKENS || rope <= 0)
    return LIGHT_ERR_ARGUMENT;
  void *x[] = {&out, &in, &rows, &heads, &position, &rope};
  return launch((const void *)light_mrope_text_same_position_kernel,
                dim3(rows * heads), dim3(32), x, s);
}
extern "C" light_status
light_mrope_text_positions(float *out, const float *in, uint32_t rows,
                           uint32_t heads, const uint32_t *positions,
                           uint32_t active_mask, void *device_positions,
                           uint64_t position_bytes, float rope, void *s) {
  if (!out || !in || !rows || rows > 8u || (heads != 4u && heads != 24u) ||
      !positions || !active_mask || (active_mask >> rows) ||
      !device_positions || position_bytes < rows * sizeof(uint32_t) ||
      rope <= 0)
    return LIGHT_ERR_ARGUMENT;
  for (uint32_t i = 0; i < rows; ++i)
    if ((active_mask & (1u << i)) &&
        positions[i] >= LIGHT_RUNTIME_KV_ARENA_TOKENS)
      return LIGHT_ERR_ARGUMENT;
  hipStream_t stream = (hipStream_t)light_stream_resolve(s);
  if (hipMemcpyAsync(device_positions, positions, rows * sizeof(uint32_t),
                     hipMemcpyHostToDevice, stream) != hipSuccess)
    return LIGHT_ERR_IO;
  void *x[] = {&out,         &in,  &rows, &heads, &device_positions,
               &active_mask, &rope};
  return launch((const void *)light_mrope_text_positions_kernel,
                dim3(rows * heads), dim3(32), x, s);
}
extern "C" light_status light_mrope_text_positions_device(
    float *out, const float *in, uint32_t rows, uint32_t heads,
    const uint32_t *positions, uint32_t active_mask,
    const void *device_positions, float rope, void *s) {
  if (!out || !in || !rows || rows > 8u || (heads != 4u && heads != 24u) ||
      !positions || !active_mask || (active_mask >> rows) ||
      !device_positions || rope <= 0)
    return LIGHT_ERR_ARGUMENT;
  for (uint32_t i = 0; i < rows; ++i)
    if ((active_mask & (1u << i)) &&
        positions[i] >= LIGHT_RUNTIME_KV_ARENA_TOKENS)
      return LIGHT_ERR_ARGUMENT;
  void *device = const_cast<void *>(device_positions);
  void *x[] = {&out, &in, &rows, &heads, &device, &active_mask, &rope};
  return launch((const void *)light_mrope_text_positions_kernel,
                dim3(rows * heads), dim3(32), x, s);
}
extern "C" light_status light_mrope_visual(
    float *out, const float *in, uint32_t rows, uint32_t heads,
    const uint32_t *positions, void *device_positions, uint64_t position_bytes,
    float rope, void *s) {
  if (!out || !in || !rows || rows > 512u ||
      (heads != 4u && heads != 24u) || !positions || !device_positions ||
      position_bytes < (uint64_t)rows * 4u * sizeof(uint32_t) || rope <= 0)
    return LIGHT_ERR_ARGUMENT;
  for (uint32_t i = 0; i < rows * 4u; ++i)
    if (positions[i] >= LIGHT_RUNTIME_KV_ARENA_TOKENS)
      return LIGHT_ERR_ARGUMENT;
  hipStream_t stream = (hipStream_t)light_stream_resolve(s);
  if (hipMemcpyAsync(device_positions, positions,
                     rows * 4u * sizeof(uint32_t), hipMemcpyHostToDevice,
                     stream) != hipSuccess)
    return LIGHT_ERR_IO;
  void *x[] = {&out, &in, &rows, &heads, &device_positions, &rope};
  return launch((const void *)light_mrope_visual_kernel,
                dim3(rows * heads), dim3(32), x, s);
}
extern "C" light_status light_q8kv_store_capacity(float *cache, const float *k,
                                                  const float *v, uint32_t rows,
                                                  uint32_t base,
                                                  uint32_t capacity, void *s) {
  if (!cache || !k || !v || !rows || rows > 512u || !capacity ||
      base + rows > capacity)
    return LIGHT_ERR_ARGUMENT;
  void *x[] = {&cache, &k, &v, &rows, &base, &capacity};
  return launch((const void *)light_q8kv_store_native_kernel,
                dim3(2u * rows * 4u * 8u), dim3(32), x, s);
}
extern "C" light_status light_q8kv_store(float *cache, const float *k,
                                         const float *v, uint32_t rows,
                                         uint32_t base, void *s) {
  return light_q8kv_store_capacity(cache, k, v, rows, base,
                                   (uint32_t)LIGHT_RUNTIME_CONTEXT_CAPACITY, s);
}
extern "C" light_status light_attention_native_tiled_capacity(
    float *out, float *partial, uint64_t partial_bytes, const float *q,
    const float *cache, uint32_t context, uint32_t capacity, void *s) {
  if (!out || !partial || !q || !cache || !context || context > capacity)
    return LIGHT_ERR_ARGUMENT;
  uint32_t tiles = (context + 255u) / 256u;
  uint64_t need = (uint64_t)4u * tiles * 6u * 32u * 10u * 4u;
  if (partial_bytes < need)
    return LIGHT_ERR_NOMEM;
  void *a[] = {&partial, &q, &cache, &context, &tiles, &capacity};
  light_status z;
  if (parallel_attention(context)) {
    const void *desc=nullptr;
    uint32_t mask=1, bias=0;
    void *args[]={&partial,&q,&cache,&capacity,&context,&tiles,&desc,&mask,&bias};
    z=launch((const void *)light_attention_parallel_tile_kernel,dim3(24*tiles),dim3(128),args,s);
  } else {
    z=launch((const void *)light_attention_native_tile_kernel,dim3(8u*tiles),dim3(32),a,s);
  }
  if (z != LIGHT_OK)
    return z;
  void *b[] = {&out, &partial, &tiles};
  return launch((const void *)light_attention_native_merge_kernel, dim3(24u),
                dim3(32), b, s);
}
extern "C" light_status
light_attention_native_tiled(float *out, float *partial, uint64_t partial_bytes,
                             const float *q, const float *cache,
                             uint32_t context, void *s) {
  return light_attention_native_tiled_capacity(
      out, partial, partial_bytes, q, cache, context,
      (uint32_t)LIGHT_RUNTIME_CONTEXT_CAPACITY, s);
}
extern "C" light_status
light_q8_attention_native_capacity(float *out, const float *q,
                                   const float *cache, uint32_t rows,
                                   uint32_t base, uint32_t capacity, void *s) {
  if (!out || !q || !cache || !rows || rows > 512u || !capacity ||
      base > capacity || rows > capacity - base)
    return LIGHT_ERR_ARGUMENT;
  void *x[] = {&out, &q, &cache, &rows, &base, &capacity};
  const bool long_window = rows > 1u && rows <= 16u && parallel_attention_enabled();
  if (base + rows <= 2048u || long_window)
    return launch((const void *)light_q8_attention_short_kernel, dim3(rows * 24u),
                  dim3(128), x, s);
  if (rows >= 96u && parallel_attention_enabled())
    return light_attention_shared_heads_launch(out, q, cache, rows, base, capacity,
        (hipStream_t)light_stream_resolve(s)) == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
  return launch((const void *)light_q8_attention_native_kernel, dim3(rows * 24u),
                dim3(32), x, s);
}
extern "C" light_status light_q8_attention_native(float *out, const float *q,
                                                  const float *cache,
                                                  uint32_t rows, uint32_t base,
                                                  void *s) {
  return light_q8_attention_native_capacity(
      out, q, cache, rows, base, (uint32_t)LIGHT_RUNTIME_CONTEXT_CAPACITY, s);
}
extern "C" light_status
light_attention_native_tiled_batch(float *out, float *partial,
                                   uint64_t partial_bytes, const float *q,
                                   const float *cache, uint64_t stride,
                                   uint32_t rows, uint32_t context, void *s) {
  if (!out || !partial || !q || !cache || !stride || !rows || rows > 8u ||
      !context || context > LIGHT_RUNTIME_CONTEXT_CAPACITY)
    return LIGHT_ERR_ARGUMENT;
  uint32_t tiles = (context + 255u) / 256u,
           capacity = (uint32_t)LIGHT_RUNTIME_CONTEXT_CAPACITY,
           mask = (1u << rows) - 1u;
  uint64_t one = (uint64_t)24u * tiles * 32u * 10u;
  uint64_t need = one * rows * 4u;
  if (partial_bytes < need)
    return LIGHT_ERR_NOMEM;
  void *a[] = {&partial, &q, &cache, &stride, &context, &tiles, &capacity};
  light_status z =
      launch((const void *)light_attention_native_tile_batch_kernel,
             dim3(8u * tiles, rows), dim3(32), a, s);
  if (z != LIGHT_OK)
    return z;
  void *b[] = {&out, &partial, &tiles, &mask};
  return launch((const void *)light_attention_native_merge_batch_kernel,
                dim3(24u, rows), dim3(32), b, s);
}
struct light_attention_row_descriptor_host {
  const float *cache;
  uint32_t capacity;
  uint32_t context;
};
extern "C" light_status light_q8kv_store_batch_descriptors(
    const float *const *caches, const uint32_t *capacities,
    const uint32_t *positions, const float *k, const float *v, uint32_t rows,
    uint32_t active_mask, void *device_descriptors, uint64_t descriptor_bytes,
    void *s) {
  if (!caches || !capacities || !positions || !k || !v || !rows || rows > 8u ||
      !active_mask || (active_mask >> rows) || !device_descriptors ||
      descriptor_bytes < rows * sizeof(light_attention_row_descriptor_host))
    return LIGHT_ERR_ARGUMENT;
  light_attention_row_descriptor_host host[8]{};
  for (uint32_t i = 0; i < rows; ++i) {
    if (!(active_mask & (1u << i)))
      continue;
    if (!caches[i] || !capacities[i] || positions[i] >= capacities[i])
      return LIGHT_ERR_ARGUMENT;
    host[i] = {caches[i], capacities[i], positions[i]};
  }
  hipStream_t stream = (hipStream_t)light_stream_resolve(s);
  if (hipMemcpyAsync(device_descriptors, host, rows * sizeof(host[0]),
                     hipMemcpyHostToDevice, stream) != hipSuccess)
    return LIGHT_ERR_IO;
  void *x[] = {&device_descriptors, &k, &v, &rows, &active_mask};
  return launch((const void *)light_q8kv_store_descriptor_kernel,
                dim3(2u * rows * 4u * 8u), dim3(32), x, s);
}
extern "C" light_status light_q8kv_prepare_and_store_batch(
    void *device_descriptors, const void *arena, const uint32_t *device_bases,
    const uint32_t *device_capacities, const uint32_t *device_contexts,
    const float *k, const float *v, uint32_t rows, uint32_t active_mask,
    uint32_t ordinal, void *s) {
  if (!device_descriptors || !arena || !device_bases || !device_capacities ||
      !device_contexts || !k || !v || !rows || rows > 8u || !active_mask ||
      (active_mask >> rows) || ordinal >= 16u)
    return LIGHT_ERR_ARGUMENT;
  void *arena_mut = const_cast<void *>(arena);
  void *bases = const_cast<uint32_t *>(device_bases);
  void *capacities = const_cast<uint32_t *>(device_capacities);
  void *contexts = const_cast<uint32_t *>(device_contexts);
  void *a[] = {&device_descriptors, &arena_mut, &bases,       &capacities,
               &contexts,           &rows,      &active_mask, &ordinal};
  light_status status =
      launch((const void *)light_prepare_attention_descriptors_kernel, dim3(1u),
             dim3(8u), a, s);
  if (status != LIGHT_OK)
    return status;
  void *b[] = {&device_descriptors, &k, &v, &rows, &active_mask};
  return launch((const void *)light_q8kv_store_descriptor_kernel,
                dim3(2u * rows * 4u * 8u), dim3(32), b, s);
}
extern "C" light_status light_attention_native_tiled_batch_descriptors(
    float *out, float *partial, uint64_t partial_bytes, const float *q,
    const float *const *caches, const uint32_t *capacities,
    const uint32_t *contexts, uint32_t rows, uint32_t active_mask,
    void *device_descriptors, uint64_t descriptor_bytes, void *s) {
  if (!out || !partial || !q || !caches || !capacities || !contexts || !rows ||
      rows > 8u || !active_mask || (active_mask >> rows) ||
      !device_descriptors ||
      descriptor_bytes < rows * sizeof(light_attention_row_descriptor_host))
    return LIGHT_ERR_ARGUMENT;
  light_attention_row_descriptor_host host[8]{};
  uint32_t maximum = 0;
  for (uint32_t i = 0; i < rows; ++i) {
    if (!(active_mask & (1u << i)))
      continue;
    if (!caches[i] || !capacities[i] || !contexts[i] ||
        contexts[i] > capacities[i])
      return LIGHT_ERR_ARGUMENT;
    host[i] = {caches[i], capacities[i], contexts[i]};
    if (contexts[i] > maximum)
      maximum = contexts[i];
  }
  uint32_t tiles = (maximum + 255u) / 256u;
  uint64_t need = (uint64_t)rows * 24u * tiles * 32u * 10u * 4u;
  if (partial_bytes < need)
    return LIGHT_ERR_NOMEM;
  hipStream_t stream = (hipStream_t)light_stream_resolve(s);
  if (hipMemcpyAsync(device_descriptors, host, rows * sizeof(host[0]),
                     hipMemcpyHostToDevice, stream) != hipSuccess)
    return LIGHT_ERR_IO;
  uint32_t context_bias = 0u;
  void *a[] = {&partial, &q,           &device_descriptors,
               &tiles,   &active_mask, &context_bias};
  light_status z =
      launch((const void *)light_attention_native_tile_descriptor_kernel,
             dim3(8u * tiles, rows), dim3(32), a, s);
  if (z != LIGHT_OK)
    return z;
  void *b[] = {&out, &partial, &tiles, &active_mask};
  return launch((const void *)light_attention_native_merge_batch_kernel,
                dim3(24u, rows), dim3(32), b, s);
}
extern "C" light_status light_attention_native_tiled_batch_prepared(
    float *out, float *partial, uint64_t partial_bytes, const float *q,
    const uint32_t *base_contexts, uint32_t rows, uint32_t active_mask,
    const void *device_descriptors, void *s) {
  if (!out || !partial || !q || !base_contexts || !rows || rows > 8u ||
      !active_mask || (active_mask >> rows) || !device_descriptors)
    return LIGHT_ERR_ARGUMENT;
  uint32_t maximum = 0u;
  for (uint32_t i = 0; i < rows; ++i)
    if (active_mask & (1u << i))
      maximum = std::max(maximum, base_contexts[i] + 1u);
  uint32_t tiles = (maximum + 255u) / 256u;
  const uint64_t need = (uint64_t)rows * 24u * tiles * 32u * 10u * 4u;
  if (partial_bytes < need)
    return LIGHT_ERR_NOMEM;
  void *descriptor = const_cast<void *>(device_descriptors);
  uint32_t context_bias = 1u;
  void *a[] = {&partial, &q, &descriptor, &tiles, &active_mask, &context_bias};
  light_status z;
  if (parallel_attention(maximum)) {
    const float *cache=nullptr;
    uint32_t unused=0;
    void *args[]={&partial,&q,&cache,&unused,&unused,(void *)&tiles,&descriptor,&active_mask,&context_bias};
    z=launch((const void *)light_attention_parallel_tile_kernel,dim3(24*tiles,rows),dim3(128),args,s);
  } else {
    z=launch((const void *)light_attention_native_tile_descriptor_kernel,dim3(8u*tiles,rows),dim3(32),a,s);
  }
  if (z != LIGHT_OK)
    return z;
  void *b[] = {&out, &partial, (void *)&tiles, &active_mask};
  return launch((const void *)light_attention_native_merge_batch_kernel,
                dim3(24u, rows), dim3(32), b, s);
}
extern "C" light_status light_attention_prefill_partitioned(
    float *out, float *partial, uint64_t partial_bytes, const float *q,
    const float *cache, uint32_t rows, uint32_t base, void *s) {
  constexpr uint32_t parts = 3u;
  if (!out || !partial || !q || !cache || !rows || rows > 512u ||
      base + rows > LIGHT_RUNTIME_CONTEXT_CAPACITY)
    return LIGHT_ERR_ARGUMENT;
  uint64_t need = (uint64_t)rows * 24u * parts * 32u * 10u * 4u;
  if (partial_bytes < need)
    return LIGHT_ERR_NOMEM;
  void *a[] = {&partial, &q, &cache, &rows, &base, (void *)&parts};
  light_status z =
      launch((const void *)light_attention_prefill_partition_kernel,
             dim3(rows * 8u * parts), dim3(32), a, s);
  if (z != LIGHT_OK)
    return z;
  void *b[] = {&out, &partial, &rows, (void *)&parts};
  return launch((const void *)light_attention_prefill_merge_kernel,
                dim3(rows * 24u), dim3(32), b, s);
}
extern "C" light_status
light_attention_prefill_shared(float *out, const float *q, const float *cache,
                               uint32_t rows, uint32_t base, void *s) {
  if (!out || !q || !cache || !rows || rows > 512u ||
      base + rows > LIGHT_RUNTIME_CONTEXT_CAPACITY)
    return LIGHT_ERR_ARGUMENT;
  void *a[] = {&out, &q, &cache, &rows, &base};
  return launch((const void *)light_attention_prefill_shared_kernel,
                dim3((rows + 7u) / 8u, 4u), dim3(256), a, s);
}
extern "C" light_status light_attn_gate_f32(float *d, const float *g,
                                            uint64_t n, void *s) {
  if (!d || !g || !n || n > 512ull * 6144ull)
    return LIGHT_ERR_ARGUMENT;
  void *x[] = {&d, &g, &n};
  return launch((const void *)light_attn_gate_f32_kernel,
                dim3((uint32_t)((n + 255u) / 256u)), dim3(256), x, s);
}
extern "C" light_status light_round_f16_f32(float *d, uint64_t n, void *s) {
  if (!d || !n || n > 512ull * 17408ull)
    return LIGHT_ERR_ARGUMENT;
  void *x[] = {&d, &n};
  return launch((const void *)light_round_f16_f32_kernel,
                dim3((uint32_t)((n + 255u) / 256u)), dim3(256), x, s);
}
extern "C" light_status light_cast_f16(uint16_t *out, const float *in,
                                       uint64_t n, void *s) {
  if (!out || !in || !n || n > 512ull * 17408ull)
    return LIGHT_ERR_ARGUMENT;
  void *x[] = {&out, &in, &n};
  return launch((const void *)light_cast_f16_kernel,
                dim3((uint32_t)((n + 255u) / 256u)), dim3(256), x, s);
}
extern "C" light_status light_cast_f16_pair(uint16_t *hi, uint16_t *lo,
                                            const float *in, uint64_t n,
                                            void *s) {
  if (!hi || !lo || !in || !n || n > 512ull * 17408ull)
    return LIGHT_ERR_ARGUMENT;
  void *x[] = {&hi, &lo, &in, &n};
  return launch((const void *)light_cast_f16_pair_kernel,
                dim3((uint32_t)((n + 255u) / 256u)), dim3(256), x, s);
}
extern "C" light_status light_q8_residual_f32(float *out, const float *in,
                                              const void *packed, uint32_t m,
                                              uint32_t k, void *s) {
  if (!out || !in || !packed || !m || m > 512u || !k || k > 17408u ||
      (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  uint64_t n = (uint64_t)m * k;
  void *x[] = {&out, &in, (void *)&packed, &m, &k};
  return launch((const void *)light_q8_residual_f32_kernel,
                dim3((uint32_t)((n + 255u) / 256u)), dim3(256), x, s);
}
extern "C" light_status light_q8_d4_residual_f32(float *out, const float *in,
                                                 const void *packed, uint32_t m,
                                                 uint32_t k, void *s) {
  if (!out || !in || !packed || !m || m > 512u || !k || k > 17408u ||
      (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  uint64_t n = (uint64_t)m * k;
  void *x[] = {&out, &in, (void *)&packed, &m, &k};
  return launch((const void *)light_q8_d4_residual_f32_kernel,
                dim3((uint32_t)((n + 255u) / 256u)), dim3(256), x, s);
}
extern "C" light_status light_q8_zero_sums(void *packed, uint32_t m, uint32_t k,
                                           void *s) {
  if (!packed || m != 512u || k != 17408u)
    return LIGHT_ERR_ARGUMENT;
  uint64_t blocks = (uint64_t)m * (k / 128u);
  void *x[] = {&packed, &blocks};
  return launch((const void *)light_q8_zero_sums_kernel,
                dim3((uint32_t)((blocks + 255u) / 256u)), dim3(256), x, s);
}
extern "C" light_status light_q8_sum_correction(void *second, const float *in,
                                                const void *first, uint32_t m,
                                                uint32_t k, void *s) {
  if (!second || !in || !first || !m || m > 512u || !k || k > 17408u ||
      (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  uint64_t n = (uint64_t)m * (k / 128u) * 4u;
  void *x[] = {&second, &in, (void *)&first, &m, &k};
  return launch((const void *)light_q8_sum_correction_kernel,
                dim3((uint32_t)((n + 255u) / 256u)), dim3(256), x, s);
}
extern "C" light_status light_q8_interleave_rows(void *out, const void *first,
                                                 const void *second, uint32_t m,
                                                 uint32_t k, void *s) {
  if (!out || !first || !second || !m || m > 64u || !k || k > 17408u ||
      (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  uint64_t words = (uint64_t)(k / 128u) * m * 2u * 9u;
  void *x[] = {&out, (void *)&first, (void *)&second, &m, &k};
  return launch((const void *)light_q8_interleave_rows_kernel,
                dim3((uint32_t)((words + 255u) / 256u)), dim3(256), x, s);
}


extern "C" __global__ void light_q8_attention_split_kernel(float *, const float *,
    const float *, uint32_t, uint32_t, uint32_t, const float *, uint32_t);
extern "C" __global__ void light_attention_split_tile_kernel(float *, const float *,
    const float *, uint32_t, uint32_t, uint32_t, const float *, uint32_t);
extern "C" light_status light_attention_split_capacity(float *out, float *partial,
    const float *q, const float *tail, uint32_t rows, uint32_t base, uint32_t capacity,
    const float *prefix, uint32_t shared, void *stream) {
  if (!rows || !shared || shared % 256 || base < shared || base - shared + rows > capacity)
    return LIGHT_ERR_ARGUMENT;
  if (rows != 1) {
    void *args[] = {&out, &q, &tail, &rows, &base, &capacity, &prefix, &shared};
    return launch((const void *)light_q8_attention_split_kernel, dim3(rows * 24), dim3(32), args, stream);
  }
  uint32_t context = base + 1, tiles = (context + 255) / 256;
  void *args[] = {&partial, &q, &tail, &context, &tiles, &capacity, &prefix, &shared};
  light_status s = launch((const void *)light_attention_split_tile_kernel, dim3(8 * tiles), dim3(32), args, stream);
  if (s != LIGHT_OK) return s;
  void *merge[] = {&out, &partial, &tiles};
  return launch((const void *)light_attention_native_merge_kernel, dim3(24), dim3(32), merge, stream);
}
