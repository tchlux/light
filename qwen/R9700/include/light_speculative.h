#ifndef LIGHT_SPECULATIVE_H
#define LIGHT_SPECULATIVE_H
#include "light_executor.h"
#ifdef __cplusplus
extern "C" {
#endif

/* The journal stores k, v, beta, decay and raw convolution input per layer. */
#define LIGHT_SPEC_K_WIDTH 2048u
#define LIGHT_SPEC_V_WIDTH 6144u
#define LIGHT_SPEC_CONTROL_WIDTH 48u
#define LIGHT_SPEC_CONV_WIDTH 10240u
#define LIGHT_SPEC_FACTOR_WIDTH 18528u
typedef struct light_speculative light_speculative;
light_status light_speculative_create(light_speculative **out, uint32_t maximum_rows);
void light_speculative_free(light_speculative *context);
/* Caller serializes all model access until commit/abort. Durable recurrent
   state and executor metadata remain unchanged. KV suffix is not yet visible. */
light_status light_speculative_verify(light_speculative *context,
    light_executor *executor, uint32_t sequence, const uint32_t *tokens,
    uint32_t token_count, const light_executor_block_output **output);
/* Two independent transactions with shared projections. Combined rows <= 64;
   the first context must reserve that combined capacity for the shared logits.
   Two 64-row lanes can share projections on the wide single-MMQ path. Each
   lane then writes logits directly to its own 64-row output allocation.
   Each context is committed or aborted independently after verification. */
light_status light_speculative_verify_pair(light_speculative *const contexts[2],
    light_executor *executor, const uint32_t sequences[2],
    const uint32_t *const tokens[2], const uint32_t counts[2],
    const light_executor_block_output *outputs[2]);
light_status light_speculative_verify_group(uint32_t lanes, light_speculative *const contexts[],
    light_executor *executor, const uint32_t sequences[], const uint32_t *const tokens[],
    const uint32_t counts[], const light_executor_block_output *outputs[]);
light_status light_speculative_commit(light_speculative *context, uint32_t input_count);
light_status light_speculative_abort(light_speculative *context);
uint64_t light_speculative_bytes(const light_speculative *context);

/* Internal device primitive, also used by the state-continuation regression. */
light_status light_speculative_commit_state(float *state, const float *journal,
    uint32_t journal_rows, uint32_t accepted_rows, void *stream);
#ifdef __cplusplus
}
#endif
#endif
