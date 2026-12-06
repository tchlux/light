#ifndef LIGHT_FFN_H
#define LIGHT_FFN_H
#include <stdint.h>
#include "light.h"
#define LIGHT_FFN_ROWS 512u
#define LIGHT_FFN_IN_FEATURES 17408u
#define LIGHT_FFN_ELEMENTS 8912896u
#define LIGHT_FFN_OUT_BYTES 17825792u
#define LIGHT_FFN_IN_BYTES 35651584u
#define LIGHT_FFN_THREADS 256u
#define LIGHT_FFN_BLOCKS 34816u
#ifdef __cplusplus
extern "C" {
#endif
light_status light_ffn_silu_mul_m512(uint16_t *out, const float *gate, const float *up, void *stream);
#ifdef __cplusplus
}
#endif
#endif