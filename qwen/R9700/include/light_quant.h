#ifndef LIGHT_QUANT_H
#define LIGHT_QUANT_H
#include "light.h"
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
light_status light_quant_matmul_padded_tail(float *out, const float *x, const void *w,
    uint32_t type, uint32_t live_rows, uint32_t n, uint32_t k, void *stream);
light_status light_quant_matmul_f32(float *out, const float *input,
                                    const void *weight, uint32_t gguf_type,
                                    uint32_t m, uint32_t n, uint32_t k,
                                    void *stream);
light_status light_iq4nl_q8_matvec_launch(float *out, const void *packed,
                                            const void *weight, uint32_t n,
                                            uint32_t k, void *stream);
light_status light_q8_q8_matvec_launch(float *out, const void *packed,
                                         const void *weight, uint32_t n,
                                         uint32_t k, void *stream);
light_status light_q3k_q8_matvec_launch(float *out, const void *packed,
                                          const void *weight, uint32_t n,
                                          uint32_t k, void *stream);
light_status light_q3k_q8_m512_large_launch(float *out, const void *packed,
                                             const void *weight, uint32_t n,
                                             uint32_t k, void *stream);
light_status light_q4k_q8_m512_launch(float *out, const void *packed,
                                      const void *weight, uint32_t n,
                                      uint32_t k, void *stream);
light_status light_q4k_q8_matvec_launch(float *out, const void *packed,
                                          const void *weight, uint32_t n,
                                          uint32_t k, void *stream);
light_status light_iq4xs_q8_matvec_launch(float *out, const void *packed,
                                            const void *weight, uint32_t n,
                                            uint32_t k, void *stream);
light_status light_q6k_q8_matvec_launch(float *out, const void *packed,
                                          const void *weight, uint32_t n,
                                          uint32_t k, void *stream);
light_status light_q4k_q8_matvec_rows2_launch(float *out, const void *packed,
                                               const void *weight, uint32_t n,
                                               uint32_t k, void *stream);
light_status light_q5k_q8_matvec_rows2_launch(float *out, const void *packed,
                                               const void *weight, uint32_t n,
                                               uint32_t k, void *stream);
light_status light_q6k_q8_matvec_rows2_launch(float *out, const void *packed,
                                               const void *weight, uint32_t n,
                                               uint32_t k, void *stream);
light_status light_iq4xs_q8_matvec_rows2_launch(float *out,
                                                 const void *packed,
                                                 const void *weight, uint32_t n,
                                                 uint32_t k, void *stream);
light_status light_q5k_q8_matvec_launch(float *out, const void *packed,
                                          const void *weight, uint32_t n,
                                          uint32_t k, void *stream);
light_status light_q5k_q8_m512_simple_launch(float *out, const void *packed,
                                             const void *weight, uint32_t n,
                                             uint32_t k, void *stream);
light_status light_q5k_q8_m512_add_launch(float *out, const void *packed,
                                          const void *weight, uint32_t n,
                                          uint32_t k, void *stream);
light_status light_q5k_q8_m512_tiled_launch(float *out, const void *packed,
                                            const void *weight, uint32_t n,
                                            uint32_t k, void *stream);
light_status light_q4k_q8_m512_large_launch(float *out, const void *packed,
                                            const void *weights, uint32_t n,
                                            uint32_t k, void *stream);
light_status light_q8_q8_m512_large_launch(float *out, const void *packed,
                                           const void *weights, uint32_t n,
                                           uint32_t k, void *stream);
light_status light_iq4nl_q8_m512_large_launch(float *out, const void *packed,
                                              const void *weights, uint32_t n,
                                              uint32_t k, void *stream);
light_status light_iq4xs_q8_m512_large_launch(float *out, const void *packed,
                                              const void *weights, uint32_t n,
                                              uint32_t k, void *stream);
light_status light_q6k_q8_m512_large_launch(float *out, const void *packed,
                                            const void *weights, uint32_t n,
                                            uint32_t k, void *stream);
light_status light_quant_gather_f32(float *out, const uint32_t *tokens,
                                    const void *weight, uint32_t gguf_type,
                                    uint32_t m, uint32_t width,
                                    uint32_t vocabulary, void *stream);
light_status light_quant_matmul_m512_f16(float *out, const uint16_t *input,
                                         const void *weight,
                                         uint32_t gguf_type, uint32_t n,
                                         uint32_t k, void *stream);
light_status light_fixed_wmma_m512(float *out,const uint16_t *input,
                                   const void *weight,uint32_t gguf_type,
                                   uint32_t n,uint32_t k,void *stream);
light_status light_fixed_wmma_compensated_m512(
    float *out, const uint16_t *input, const void *weight,
    uint32_t gguf_type, uint32_t n, uint32_t k, void *stream);
light_status light_quant_matmul_m512_f16(float *out, const uint16_t *input,
                                         const void *weight,
                                         uint32_t gguf_type, uint32_t n,
                                         uint32_t k, void *stream);
#ifdef __cplusplus
}
#endif
#endif
