#ifndef LIGHT_Q4K_FFN_GATE_PREFILL_H
#define LIGHT_Q4K_FFN_GATE_PREFILL_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_Q4K_FFN_GATE_M 512u
#define LIGHT_Q4K_FFN_GATE_N 17408u
#define LIGHT_Q4K_FFN_GATE_K 5120u
#define LIGHT_Q4K_FFN_GATE_BLOCK 256u
#define LIGHT_Q4K_FFN_GATE_BLOCKS_PER_ROW (LIGHT_Q4K_FFN_GATE_K / LIGHT_Q4K_FFN_GATE_BLOCK)
#define LIGHT_Q4K_FFN_GATE_BLOCK_BYTES 144u
#define LIGHT_Q4K_FFN_GATE_INPUT_BYTES (512ull * 5120ull * 2ull)
#define LIGHT_Q4K_FFN_GATE_WEIGHT_BYTES (17408ull * 20ull * 144ull)
#define LIGHT_Q4K_FFN_GATE_OUTPUT_BYTES (512ull * 17408ull * 4ull)
/* Input is FP16 [M][K], GGUF Q4_K weights are [N][K], output is FP32 [M][N].
   The launch is asynchronous and does not allocate, copy, or synchronize. */
light_status light_q4k_ffn_gate_m512_launch(float *output, const uint16_t *input, const void *packed_weight, void *stream);
#ifdef __cplusplus
}
#endif
#endif