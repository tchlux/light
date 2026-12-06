#ifndef LIGHT_EXECUTOR_H
#define LIGHT_EXECUTOR_H
#include "light_native.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum light_executor_profile_group {
  LIGHT_EXEC_PROFILE_EMBED = 0,
  LIGHT_EXEC_PROFILE_NORM,
  LIGHT_EXEC_PROFILE_POSITION,
  LIGHT_EXEC_PROFILE_DELTA_PROJECTION,
  LIGHT_EXEC_PROFILE_DELTA_CONV,
  LIGHT_EXEC_PROFILE_DELTA_CONTROLS,
  LIGHT_EXEC_PROFILE_DELTA_SCAN,
  LIGHT_EXEC_PROFILE_DELTA_NORM_GATE,
  LIGHT_EXEC_PROFILE_ATTN_QKV,
  LIGHT_EXEC_PROFILE_KV_STORE,
  LIGHT_EXEC_PROFILE_ATTENTION,
  LIGHT_EXEC_PROFILE_ATTN_OUTPUT,
  LIGHT_EXEC_PROFILE_FFN_GATE,
  LIGHT_EXEC_PROFILE_FFN_UP,
  LIGHT_EXEC_PROFILE_FFN_ACTIVATION,
  LIGHT_EXEC_PROFILE_FFN_DOWN,
  LIGHT_EXEC_PROFILE_OUTPUT,
  LIGHT_EXEC_PROFILE_RESIDUAL,
  LIGHT_EXEC_PROFILE_OTHER,
  LIGHT_EXEC_PROFILE_GROUP_COUNT
} light_executor_profile_group;
typedef struct light_executor_profile_result {
  double gpu_ms[LIGHT_EXEC_PROFILE_GROUP_COUNT];
  uint64_t kernel_launches[LIGHT_EXEC_PROFILE_GROUP_COUNT];
  double cpu_dispatch_ms;
  double synchronization_ms;
} light_executor_profile_result;
typedef struct light_executor_sequence {
  uint64_t request_id;
  uint32_t kv_base_token;
  uint32_t kv_capacity_tokens;
  uint32_t context_tokens;
  uint32_t recurrent_slot;
    uint32_t active;
  uint32_t position;
  uint32_t shared_base, shared_tokens; /* immutable GPU prefix; capacity includes prefix */
} light_executor_sequence;
typedef struct light_executor {
  light_native_model *model;
  uint32_t batch;
  uint32_t context[8];
  uint32_t position[8];
  uint32_t initialized;
  uint32_t profile_enabled;
    uint32_t active_mask;
  uint64_t prefill_logical_rows;
  uint64_t prefill_physical_rows;
  light_executor_sequence sequence[8];
  light_executor_profile_result profile;
} light_executor;
void light_executor_init(light_executor *executor);
light_status light_executor_bind(light_executor *executor,
                                 light_native_model *model, uint32_t batch);
light_status light_executor_reset(light_executor *executor);
light_status light_executor_bind_sequences(light_executor *executor,
    const light_executor_sequence *sequences, uint32_t sequence_count);
light_status light_executor_clear_sequence_state(
    light_executor *executor, const light_executor_sequence *sequence);
void light_executor_profile_enable(light_executor *executor, int enabled);
void light_executor_profile_reset(light_executor *executor);
light_status light_executor_profile_get(
    const light_executor *executor, light_executor_profile_result *result);
light_status light_executor_delta_block_smoke(light_executor *executor,
    uint32_t layer, const uint32_t *tokens, uint32_t token_count,
    float *host_output, uint64_t host_output_elements);
light_status light_executor_delta_core_smoke(light_executor *executor,
    uint32_t layer, const uint32_t *tokens, uint32_t token_count,
    float *host_output, uint64_t host_output_elements);
light_status light_executor_delta_projection_smoke(light_executor *executor,
    uint32_t layer, const uint32_t *tokens, uint32_t token_count,
    float *host_output, uint64_t host_output_elements);
light_status light_executor_delta_ffn_smoke(light_executor *executor,
    uint32_t layer, const uint32_t *tokens, uint32_t token_count,
    float *host_output, uint64_t host_output_elements);
light_status light_executor_attention_block_smoke(light_executor *executor,
    uint32_t layer, const uint32_t *tokens, uint32_t token_count,
    float *host_output, uint64_t host_output_elements);
light_status light_executor_forward(light_executor *executor,
    const uint32_t *tokens, uint32_t token_count, float *host_logits,
    uint32_t host_logits_count);
light_status light_executor_forward_diagnostic(light_executor *executor,
    const uint32_t *tokens, uint32_t token_count, float *host_logits,
    uint32_t host_logits_count);
light_status light_executor_forward_reference(light_executor *executor,
    const uint32_t *tokens, uint32_t token_count, float *host_logits,
    uint32_t host_logits_count);
light_status light_executor_forward_batch(light_executor *executor,
    const uint32_t *tokens, uint32_t tokens_per_sequence, float *host_logits,
    uint64_t host_logits_count);
/* One decode step for a batch of initialized sequences. The synchronized logits
   [physical width,248320] belong to model scratch until the next executor call. */
light_status light_executor_decode_device(light_executor *executor,
    const uint32_t *tokens, const float **device_logits);
light_status light_executor_forward_mixed(
    light_executor *executor, const uint32_t *tokens,
    const float *embeddings, const uint8_t *embedding_mask,
    const uint32_t *positions, uint32_t token_count,
    uint32_t next_position, float *host_logits, uint32_t host_logits_count);

#define LIGHT_EXECUTOR_VERIFY_MAX_ROWS 64u
/* Thread-local arithmetic override: -1 uses the environment, 0 compensated,
   1 single MMQ. Set only between executor operations. */
void light_executor_set_block_mmq_policy(int single);
#define LIGHT_EXECUTOR_FEATURE_LAYERS 5u
typedef struct light_executor_block_output {
  float *device_logits;   /* [capacity_rows, 248320] */
  float *device_features; /* Optional [5, capacity_rows, 5120], post-block taps. */
  uint32_t capacity_rows;
  /* Rows before this index do not need logits. count skips the output head.
     Features and recurrent state are still produced for every input row. */
  uint32_t first_logit_row;
} light_executor_block_output;
/* Executes all positions causally and advances live state. The caller owns
   transaction recovery. Returns synchronized device outputs, without host copies.
   Feature taps are target layers 5,19,33,47,61; rows are never padded to 512. */
light_status light_executor_forward_block(light_executor *executor,
    uint32_t sequence, const uint32_t *tokens, uint32_t token_count,
    const light_executor_block_output *output);
/* Nonfinal, single-MMQ text prefill. Optional features have shape [5, 256, 5120]. */
int light_executor_can_prefill_256(void);
light_status light_executor_prefill_256(light_executor *executor,
    const uint32_t *tokens, float *device_features);
#ifdef __cplusplus
}
#endif
#endif
