#ifndef LIGHT_Q5K_QKV_PREFILL_H
#define LIGHT_Q5K_QKV_PREFILL_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_Q5K_QKV_M512 512u
#define LIGHT_Q5K_QKV_N10240 10240u
#define LIGHT_Q5K_QKV_K5120 5120u
#define LIGHT_Q5K_QKV_WEIGHT_BYTES 36044800ull
#define LIGHT_Q5K_QKV_INPUT_BYTES 5242880ull
#define LIGHT_Q5K_QKV_OUTPUT_BYTES 20971520ull
light_status light_q5k_qkv_m512_launch(float *out,const uint16_t *x,const uint8_t *weights,void *stream);
#ifdef __cplusplus
}
#endif
#endif