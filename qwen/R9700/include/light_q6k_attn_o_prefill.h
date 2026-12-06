#ifndef LIGHT_Q6K_ATTN_O_PREFILL_H
#define LIGHT_Q6K_ATTN_O_PREFILL_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_Q6K_ATTN_O_INPUT_BYTES (512ull*6144ull*2ull)
#define LIGHT_Q6K_ATTN_O_WEIGHT_BYTES (5120ull*24ull*210ull)
#define LIGHT_Q6K_ATTN_O_OUTPUT_BYTES (512ull*5120ull*4ull)
light_status light_q6k_attn_o_m512_launch(float *output, const uint16_t *input,
                                          const void *packed_weight, void *stream);
#ifdef __cplusplus
}
#endif
#endif