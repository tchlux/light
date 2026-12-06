#ifndef LIGHT_GPU_TOPK_H
#define LIGHT_GPU_TOPK_H
#include "light.h"
#include <stdint.h>
typedef struct light_topk_entry { double score; uint32_t token; uint32_t padding; } light_topk_entry;
typedef struct light_gpu_topk light_gpu_topk;
#ifdef __cplusplus
extern "C" {
#endif
light_status light_gpu_topk_create(light_gpu_topk **out, uint32_t maximum_rows);
void light_gpu_topk_free(light_gpu_topk *context);
// first_seen is optional host [248320]: UINT32_MAX = absent, 0 = generated,
// i+1 = draft token i. A row applies the penalty if first_seen[token] <= row.
// Output is host [rows,k], sorted by descending processed score, then token ID.
light_status light_gpu_topk_read(light_gpu_topk *context, const float *logits,
    uint32_t rows, uint32_t k, const uint32_t *first_seen, double presence_penalty,
    const light_topk_entry **output);
enum { LIGHT_TOPK_HISTORY_WORDS = (248320 + 31) / 32 };
/* Independent decode rows, each with its own penalty and optional history.
   history_bits is either null or host [rows,LIGHT_TOPK_HISTORY_WORDS].
   Output has stride k. Bit i of invalid_rows reports a nonfinite logit in row i. */
light_status light_gpu_topk_read_batch(light_gpu_topk *context, const float *logits,
    uint32_t rows, uint32_t k, const uint32_t *history_bits, const double *penalties,
    const light_topk_entry **output, uint32_t *invalid_rows);
#ifdef __cplusplus
}
#endif
#endif
