#ifndef LIGHT_Q5K_PREFILL_H
#define LIGHT_Q5K_PREFILL_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_Q5K_M512 512u
#define LIGHT_Q5K_N5120 5120u
#define LIGHT_Q5K_K17408 17408u
#define LIGHT_Q5K_WEIGHT_BYTES 61276160ull
#define LIGHT_Q5K_INPUT_BYTES 17825792ull
#define LIGHT_Q5K_OUTPUT_BYTES 10485760ull
light_status light_q5k_prefill_m512_launch(float *out,const uint16_t *x,const uint8_t *weights,void *stream);
#ifdef __cplusplus
}
#endif
#endif