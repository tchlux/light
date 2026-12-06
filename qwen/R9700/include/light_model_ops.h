#ifndef LIGHT_MODEL_OPS_H
#define LIGHT_MODEL_OPS_H
#include "light.h"
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
light_status light_rmsnorm_f32(float *out, const float *in, const float *weight,
                               uint32_t rows, uint32_t width, float epsilon,
                               void *stream);
light_status light_add_f32(float *out, const float *a, const float *b,
                           uint64_t elements, void *stream);
light_status light_silu_mul_f32(float *gate, const float *up, uint64_t elements,
                                void *stream);
light_status light_sigmoid_f32(float *data, uint64_t elements, void *stream);
light_status light_delta_controls(float *decay, float *beta, const float *alpha,
                                  const float *beta_raw, const float *a,
                                  const float *bias, uint32_t rows,
                                  void *stream);
light_status light_delta_conv_split(float *q, float *k, float *v,
                                    float *conv_state, const float *mixed,
                                    const float *kernel, uint32_t tokens,
                                    int clear_state, float epsilon,
                                    void *stream);
light_status light_delta_conv_split_mode(float *q, float *k, float *v,
                                    float *conv_state, const float *mixed,
                                    const float *kernel, uint32_t tokens,
                                    int clear_state, float epsilon,
                                    int write_state, void *stream);
light_status light_delta_conv_split_batch(float *q, float *k, float *v,
                                          float *first_conv_state,
                                          uint64_t state_row_stride_bytes,
                                          const float *mixed,
                                          const float *kernel, uint32_t rows,
                                          float epsilon, void *stream);
light_status light_delta_norm_gate(float *out, const float *input,
                                   const float *z, const float *weight,
                                   uint32_t tokens, float epsilon,
                                   void *stream);
light_status light_attn_split_q_gate(float *q, float *gate, const float *joint,
                                     uint32_t rows, void *stream);
light_status light_mrope_text(float *out, const float *in, uint32_t rows,
                              uint32_t heads, uint32_t base_position,
                              float rope_base, void *stream);
light_status light_mrope_text_same_position(float *out, const float *in,
                                            uint32_t rows, uint32_t heads,
                                            uint32_t position, float rope_base,
                                            void *stream);
light_status light_mrope_text_positions(
    float *out, const float *in, uint32_t rows, uint32_t heads,
    const uint32_t *positions, uint32_t active_mask, void *device_positions,
    uint64_t position_bytes, float rope_base, void *stream);
light_status light_mrope_text_positions_device(float *out, const float *in,
                                               uint32_t rows, uint32_t heads,
                                               const uint32_t *host_positions,
                                               uint32_t active_mask,
                                               const void *device_positions,
                                               float rope_base, void *stream);
light_status light_mrope_visual(float *out, const float *in, uint32_t rows,
                                uint32_t heads, const uint32_t *positions,
                                void *device_positions,
                                uint64_t position_bytes, float rope_base,
                                void *stream);
light_status light_q8kv_store(float *layer_cache, const float *k,
                              const float *v, uint32_t rows,
                              uint32_t base_position, void *stream);
light_status light_q8kv_store_capacity(float *layer_cache, const float *k,
                                       const float *v, uint32_t rows,
                                       uint32_t base_position,
                                       uint32_t capacity, void *stream);
light_status light_q8kv_store_batch_descriptors(
    const float *const *layer_caches, const uint32_t *capacities,
    const uint32_t *base_positions, const float *k, const float *v,
    uint32_t rows, uint32_t active_mask, void *device_descriptors,
    uint64_t descriptor_bytes, void *stream);
light_status light_q8kv_prepare_and_store_batch(
    void *device_descriptors, const void *arena, const uint32_t *device_bases,
    const uint32_t *device_capacities, const uint32_t *device_contexts,
    const float *k, const float *v, uint32_t rows, uint32_t active_mask,
    uint32_t attention_ordinal, void *stream);
light_status light_attention_native_tiled(float *out, float *partial,
                                          uint64_t partial_bytes,
                                          const float *q,
                                          const float *layer_cache,
                                          uint32_t context, void *stream);
light_status light_attention_native_tiled_capacity(
    float *out, float *partial, uint64_t partial_bytes, const float *q,
    const float *layer_cache, uint32_t context, uint32_t capacity,
    void *stream);
light_status light_attention_native_tiled_batch(
    float *out, float *partial, uint64_t partial_bytes, const float *q,
    const float *first_layer_cache, uint64_t cache_row_stride_bytes,
    uint32_t rows, uint32_t context, void *stream);
light_status light_attention_native_tiled_batch_descriptors(
    float *out, float *partial, uint64_t partial_bytes, const float *q,
    const float *const *layer_caches, const uint32_t *capacities,
    const uint32_t *contexts, uint32_t rows, uint32_t active_mask,
    void *device_descriptors, uint64_t descriptor_bytes, void *stream);
light_status light_attention_native_tiled_batch_prepared(
    float *out, float *partial, uint64_t partial_bytes, const float *q,
    const uint32_t *base_contexts, uint32_t rows, uint32_t active_mask,
    const void *device_descriptors, void *stream);
light_status
light_attention_prefill_partitioned(float *out, float *partial,
                                    uint64_t partial_bytes, const float *q,
                                    const float *layer_cache, uint32_t rows,
                                    uint32_t base_context, void *stream);
light_status light_attention_prefill_shared(float *out, const float *q,
                                            const float *layer_cache,
                                            uint32_t rows,
                                            uint32_t base_context,
                                            void *stream);
light_status light_fattn_prefill_256(float *out, void *mask,
                                     uint64_t mask_bytes, const float *q,
                                     const void *layer_cache, uint32_t rows,
                                     uint32_t base_context, void *stream);
light_status
light_fattn_prefill_256_capacity(float *out, void *mask, uint64_t mask_bytes,
                                 const float *q, const void *layer_cache,
                                 uint32_t rows, uint32_t base_context,
                                 uint32_t capacity, void *stream);
light_status light_q8_attention_native(float *out, const float *q,
                                       const float *layer_cache, uint32_t rows,
                                       uint32_t base_context, void *stream);
light_status light_fattn_prefill_grouped_capacity(float *out, void *mask, uint64_t mask_bytes,
                                       const float *q, const void *layer_cache, uint32_t rows,
                                       uint32_t base_context, uint32_t capacity, void *stream);
light_status light_q8_attention_native_capacity(
    float *out, const float *q, const float *layer_cache, uint32_t rows,
    uint32_t base_context, uint32_t capacity, void *stream);
light_status light_attn_gate_f32(float *data, const float *gate,
                                 uint64_t elements, void *stream);
light_status light_round_f16_f32(float *data, uint64_t elements, void *stream);
light_status light_cast_f16(uint16_t *out, const float *input,
                            uint64_t elements, void *stream);
light_status light_cast_f16_pair(uint16_t *high, uint16_t *low,
                                 const float *input, uint64_t elements,
                                 void *stream);
light_status light_q8_residual_f32(float *out, const float *input,
                                   const void *packed, uint32_t m, uint32_t k,
                                   void *stream);
light_status light_q8_d4_residual_f32(float *out, const float *input,
                                      const void *packed, uint32_t m,
                                      uint32_t k, void *stream);
light_status light_q8_zero_sums(void *packed, uint32_t m, uint32_t k,
                                void *stream);
light_status light_q8_sum_correction(void *second, const float *input,
                                     const void *first, uint32_t m, uint32_t k,
                                     void *stream);
light_status light_q8_interleave_rows(void *out, const void *first,
                                      const void *second, uint32_t rows,
                                      uint32_t width, void *stream);
#ifdef __cplusplus
}
#endif
#endif
