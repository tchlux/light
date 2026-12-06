#ifndef LIGHT_Q5K_FFN_UP_PREFILL_H
#define LIGHT_Q5K_FFN_UP_PREFILL_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIGHT_Q5K_FFN_UP_M 512u
#define LIGHT_Q5K_FFN_UP_N 17408u
#define LIGHT_Q5K_FFN_UP_K 5120u
#define LIGHT_Q5K_FFN_UP_BLOCK 256u
#define LIGHT_Q5K_FFN_UP_BLOCKS_PER_ROW (LIGHT_Q5K_FFN_UP_K / LIGHT_Q5K_FFN_UP_BLOCK)
#define LIGHT_Q5K_FFN_UP_BLOCK_BYTES 176u
#define LIGHT_Q5K_FFN_UP_INPUT_BYTES (512ull * 5120ull * 2ull)
#define LIGHT_Q5K_FFN_UP_WEIGHT_BYTES (17408ull * 20ull * 176ull)
#define LIGHT_Q5K_FFN_UP_OUTPUT_BYTES (512ull * 17408ull * 4ull)

/* Input is FP16 [M][K]. GGUF Q5_K weights are [N][K]. Output is FP32 [M][N].
   The operation is asynchronous on the supplied stream and owns no memory. */
light_status light_q5k_ffn_up_m512_launch(float *output, const uint16_t *input,
                                           const void *packed_weight, void *stream);
#ifdef __cplusplus
}
#endif
#endif