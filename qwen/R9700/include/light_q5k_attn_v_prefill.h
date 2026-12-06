#ifndef LIGHT_Q5K_ATTN_V_PREFILL_H
#define LIGHT_Q5K_ATTN_V_PREFILL_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_Q5K_ATTN_V_M512 512u
#define LIGHT_Q5K_ATTN_V_N1024 1024u
#define LIGHT_Q5K_ATTN_V_K5120 5120u
#define LIGHT_Q5K_ATTN_V_WEIGHT_BYTES 3604480ull
#define LIGHT_Q5K_ATTN_V_INPUT_BYTES 5242880ull
#define LIGHT_Q5K_ATTN_V_OUTPUT_BYTES 2097152ull
light_status light_q5k_attn_v_m512_launch(float*out,const uint16_t*x,const uint8_t*w,void*stream);
#ifdef __cplusplus
}
#endif
#endif