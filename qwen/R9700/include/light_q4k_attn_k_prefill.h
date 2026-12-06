#ifndef LIGHT_Q4K_ATTN_K_PREFILL_H
#define LIGHT_Q4K_ATTN_K_PREFILL_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_Q4K_ATTN_K_M512 512u
#define LIGHT_Q4K_ATTN_K_N1024 1024u
#define LIGHT_Q4K_ATTN_K_K5120 5120u
#define LIGHT_Q4K_ATTN_K_WEIGHT_BYTES 2949120ull
#define LIGHT_Q4K_ATTN_K_INPUT_BYTES 5242880ull
#define LIGHT_Q4K_ATTN_K_OUTPUT_BYTES 2097152ull
light_status light_q4k_attn_k_m512_launch(float*out,const uint16_t*x,const uint8_t*w,void*stream);
#ifdef __cplusplus
}
#endif
#endif