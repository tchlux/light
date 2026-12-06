#ifndef LIGHT_Q5K_ATTN_Q_PREFILL_H
#define LIGHT_Q5K_ATTN_Q_PREFILL_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_Q5K_ATTN_Q_M512 512u
#define LIGHT_Q5K_ATTN_Q_N12288 12288u
#define LIGHT_Q5K_ATTN_Q_K5120 5120u
#define LIGHT_Q5K_ATTN_Q_WEIGHT_BYTES 43253760ull
#define LIGHT_Q5K_ATTN_Q_INPUT_BYTES 5242880ull
#define LIGHT_Q5K_ATTN_Q_OUTPUT_BYTES 25165824ull
light_status light_q5k_attn_q_m512_launch(float*out,const uint16_t*x,const uint8_t*w,void*stream);
#ifdef __cplusplus
}
#endif
#endif