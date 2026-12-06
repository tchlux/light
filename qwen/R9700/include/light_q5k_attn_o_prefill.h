#ifndef LIGHT_Q5K_ATTN_O_PREFILL_H
#define LIGHT_Q5K_ATTN_O_PREFILL_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_Q5K_ATTN_O_INPUT_BYTES (512ull*6144ull*2ull)
#define LIGHT_Q5K_ATTN_O_WEIGHT_BYTES (5120ull*24ull*176ull)
#define LIGHT_Q5K_ATTN_O_OUTPUT_BYTES (512ull*5120ull*4ull)
light_status light_q5k_attn_o_m512_launch(float *out,const uint16_t *input,const uint8_t *weights,void *stream);
#ifdef __cplusplus
}
#endif
#endif