#ifndef LIGHT_Q4K_MMQ_H
#define LIGHT_Q4K_MMQ_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_Q4K_VALUES 256u
#define LIGHT_Q4K_BLOCK_BYTES 144u
#define LIGHT_Q4K_M512 512u
#define LIGHT_Q4K_N5120 5120u
#define LIGHT_Q4K_K17408 17408u
#define LIGHT_Q4K_M512_WEIGHT_BYTES 50135040ull
#define LIGHT_Q4K_M512_PACKED_BYTES 10027008ull
#define LIGHT_Q4K_M512_OUTPUT_BYTES 10485760ull
typedef struct light_q4k_mmq_m512 light_q4k_mmq_m512;
/* Original little-endian GGUF block_q4_K byte layout only. */
light_status light_q4k_matrix_bytes(uint32_t n, uint32_t k, uint64_t *out_bytes);
/* block[144] and out_values[256] must not overlap. No heap allocation. */
light_status light_q4k_block_dequant(const uint8_t block[LIGHT_Q4K_BLOCK_BYTES], float out_values[LIGHT_Q4K_VALUES]);
/* F32 validation dot; no persistent decoded matrix or heap allocation. */
light_status light_q4k_block_dot_f32(const uint8_t block[LIGHT_Q4K_BLOCK_BYTES], const float values[LIGHT_Q4K_VALUES], float *out_dot);
/* Explicit initialization only: loads the pinned gfx1201 M=512 HSACO module. */
light_status light_q4k_mmq_m512_create(light_q4k_mmq_m512 **out_module, const char *hsaco_path);
void light_q4k_mmq_m512_destroy(light_q4k_mmq_m512 *module);
/* Caller-owned device buffers; async launch only, no allocation/copy/synchronization. */
light_status light_q4k_mmq_m512_launch(light_q4k_mmq_m512 *module, float *out, const void *weights, const void *packed, void *stream);
#ifdef __cplusplus
}
#endif
#endif