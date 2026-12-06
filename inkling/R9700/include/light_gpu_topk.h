#ifndef LIGHT_GPU_TOPK_H
#define LIGHT_GPU_TOPK_H
#include <stdint.h>
typedef enum light_status {
  LIGHT_OK = 0,
  LIGHT_ERR_ARGUMENT,
  LIGHT_ERR_IO,
  LIGHT_ERR_FORMAT,
  LIGHT_ERR_NOMEM,
  LIGHT_ERR_BUSY,
  LIGHT_ERR_UNSUPPORTED,
  LIGHT_ERR_STATE,
  LIGHT_ERR_SAFETY
} light_status;
typedef struct light_topk_entry {
  double score;
  uint32_t token;
  float raw_score;
} light_topk_entry;
typedef struct light_gpu_topk light_gpu_topk;
#ifdef __cplusplus
extern "C" {
#endif
light_status light_gpu_topk_create(light_gpu_topk **out, uint32_t maximum_rows);
// Full-vocabulary probability of the given token in each contiguous device row.
light_status light_gpu_observed_probs(light_gpu_topk *context, const float *logits,
    uint32_t rows, const int *tokens, double *probabilities);
void light_gpu_topk_free(light_gpu_topk *context);
// first_seen is optional host [200058]: UINT32_MAX = absent, 0 = generated,
// i+1 = draft token i. A row applies the penalty if first_seen[token] <= row.
// Output is host [rows,k], sorted by descending processed score, then token ID.
light_status light_gpu_topk_read(light_gpu_topk *context, const float *logits,
    uint32_t rows, uint32_t k, const uint32_t *first_seen, double presence_penalty,
    const light_topk_entry **output);
enum { LIGHT_TOPK_HISTORY_WORDS = (200058 + 31) / 32 };
/* Independent decode rows, each with its own penalty and optional history.
   history_bits is either null or host [rows,LIGHT_TOPK_HISTORY_WORDS].
   Output has stride k. Bit (i % 32) of invalid_rows reports a nonfinite logit in row i. */
light_status light_gpu_topk_read_batch(light_gpu_topk *context, const float *logits,
    uint32_t rows, uint32_t k, const uint32_t *history_bits, const double *penalties,
    const light_topk_entry **output, uint32_t *invalid_rows);
#ifdef __cplusplus
}
#endif
#endif
