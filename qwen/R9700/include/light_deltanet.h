#ifndef LIGHT_DELTANET_H
#define LIGHT_DELTANET_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_DELTANET_HEADS 48u
#define LIGHT_DELTANET_KEY_GROUPS 16u
#define LIGHT_DELTANET_KEY 128u
#define LIGHT_DELTANET_VALUE 128u
#define LIGHT_DELTANET_MAX_T 512u
#define LIGHT_DELTANET_STATE_BYTES_PER_ROW ((uint64_t)LIGHT_DELTANET_HEADS * LIGHT_DELTANET_KEY * LIGHT_DELTANET_VALUE * sizeof(float))
light_status light_deltanet_scan(float *out, const float *q, const float *k, const float *v, const float *beta, const float *decay, float *state, const uint8_t *initial, uint32_t batch, uint32_t tokens, uint32_t valid_tokens, void *stream);
light_status light_deltanet_scan_grouped(float *out, const float *q, const float *k,
    const float *v, const float *beta, const float *decay, float *state,
    const uint8_t *initial, uint32_t batch, uint32_t tokens,
    uint32_t valid_tokens, void *stream);
light_status light_deltanet_scan_grouped_mode(float *out, const float *q, const float *k,
    const float *v, const float *beta, const float *decay, float *state,
    const uint8_t *initial, uint32_t batch, uint32_t tokens,
    uint32_t valid_tokens, int write_state, void *stream);
light_status light_deltanet_scan_grouped_strided(float *out,const float *q,
    const float *k,const float *v,const float *beta,const float *decay,
    float *first_state,uint64_t state_row_stride_bytes,uint32_t batch,
    void *stream);
light_status light_deltanet_scan_cols(float *out, const float *q, const float *k,
    const float *v, const float *beta, const float *decay, float *state,
    const uint8_t *initial, uint32_t batch, uint32_t tokens,
    uint32_t valid_tokens, void *stream);
#ifdef __cplusplus
}
#endif
#endif
