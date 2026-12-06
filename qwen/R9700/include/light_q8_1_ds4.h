#ifndef LIGHT_Q8_1_DS4_H
#define LIGHT_Q8_1_DS4_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif
light_status light_q8_1_ds4_pack(void *out, const float *in, uint32_t m, uint32_t k, void *stream);
light_status light_q8_1_d4_pack(void *out, const float *in, uint32_t m, uint32_t k, void *stream);
#ifdef __cplusplus
}
#endif
#endif
