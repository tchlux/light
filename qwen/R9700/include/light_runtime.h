#ifndef LIGHT_RUNTIME_H
#define LIGHT_RUNTIME_H

#include "light.h"
#include "light_model_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LIGHT_RUNTIME_ABI_VERSION 1u
#define LIGHT_RUNTIME_PLAN_EXTERNAL_KV 1u
#define LIGHT_RUNTIME_ALIGNMENT 256ull
#define LIGHT_RUNTIME_PREFILL_ROWS 512ull
#define LIGHT_RUNTIME_HIDDEN 5120ull
#define LIGHT_RUNTIME_FULL_ATTENTION_LAYERS 16ull
#define LIGHT_RUNTIME_DELTANET_LAYERS 48ull
#define LIGHT_RUNTIME_CONTEXT_CAPACITY 16896ull
#define LIGHT_RUNTIME_KV_ARENA_TOKENS 200704ull
#define LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN 65536ull
#define LIGHT_RUNTIME_Q8KV_PREFILL_BYTES (LIGHT_RUNTIME_PREFILL_ROWS * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN)
#define LIGHT_RUNTIME_Q8KV_ROW_BYTES (LIGHT_RUNTIME_CONTEXT_CAPACITY * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN)
#define LIGHT_RUNTIME_Q8KV_BYTES (LIGHT_RUNTIME_KV_ARENA_TOKENS * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN)
#define LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES 156893184ull
#define LIGHT_RUNTIME_DELTA_STATE_BYTES (LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES * LIGHT_MAX_ROWS)
#define LIGHT_RUNTIME_MIN_PROJECTION_BYTES 218103808ull
#define LIGHT_RUNTIME_TAIL_INPUT_OFFSET (128ull * 1024ull * 1024ull)
#define LIGHT_RUNTIME_TAIL_OUTPUT_OFFSET (164ull * 1024ull * 1024ull)
#define LIGHT_RUNTIME_MIN_LOGITS_BYTES 993280ull
#define LIGHT_RUNTIME_MIN_PROFILER_BYTES 65536ull
#define LIGHT_RUNTIME_MAX_ADMISSION_BYTES LIGHT_VRAM_COMMIT_LIMIT

typedef enum light_runtime_region_id {
  LIGHT_RUNTIME_REGION_WEIGHTS = 0,
  LIGHT_RUNTIME_REGION_RESIDUAL_PING,
  LIGHT_RUNTIME_REGION_RESIDUAL_PONG,
  LIGHT_RUNTIME_REGION_NORM_F16,
  LIGHT_RUNTIME_REGION_PROJECTION,
  LIGHT_RUNTIME_REGION_Q8_KV,
  LIGHT_RUNTIME_REGION_RECURRENT,
  LIGHT_RUNTIME_REGION_LOGITS,
  LIGHT_RUNTIME_REGION_PROFILE,
  LIGHT_RUNTIME_REGION_COUNT
} light_runtime_region_id;

typedef struct light_runtime_sizes {
  uint64_t weights_bytes;
  uint64_t projection_bytes;
  uint64_t q8_kv_bytes;
  uint64_t recurrent_bytes;
  uint64_t logits_bytes;
  uint64_t profiler_bytes;
} light_runtime_sizes;

typedef struct light_runtime_region {
  uint64_t offset;
  uint64_t bytes;
  uint64_t alignment;
  void *address;
} light_runtime_region;

typedef struct light_runtime_plan {
  uint32_t abi_version;
  uint32_t reserved; /* LIGHT_RUNTIME_PLAN_* flags; zero is the legacy arena. */
  uint64_t inventory_tensor_count;
  light_model_plan model_plan;
  light_runtime_sizes sizes;
  light_runtime_region region[LIGHT_RUNTIME_REGION_COUNT];
  uint64_t total_bytes;
} light_runtime_plan;

typedef struct light_runtime {
  light_runtime_plan plan;
  void *arena_base;
  uint64_t arena_bytes;
  void *external_kv_base;
  uint64_t external_kv_bytes;
  uint64_t q8_owner_token;
  volatile uint32_t q8_lock;
  uint32_t bound;
  uint32_t reserved;
} light_runtime;

typedef struct light_runtime_row_state_slice {
  uint32_t row;
  uint32_t reserved;
  uint64_t offset;
  uint64_t bytes;
  uint64_t stride;
  void *address;
} light_runtime_row_state_slice;

typedef struct light_runtime_q8kv_bucket {
  uint32_t prefill_rows;
  uint32_t full_attention_layers;
  uint64_t offset;
  uint64_t bytes;
  void *address;
} light_runtime_q8kv_bucket;
typedef struct light_runtime_q8kv_row_slice {
  uint32_t row;
  uint32_t context_capacity;
  uint32_t full_attention_layers;
  uint32_t reserved;
  uint64_t offset;
  uint64_t bytes;
  uint64_t stride;
  void *address;
} light_runtime_q8kv_row_slice;
typedef struct light_runtime_q8kv_sequence {
  uint64_t request_id;
  uint32_t base_token;
  uint32_t context_capacity;
  uint32_t full_attention_layers;
  uint32_t reserved;
  uint64_t offset;
  uint64_t bytes;
  void *address;
} light_runtime_q8kv_sequence;

void light_runtime_sizes_default(light_runtime_sizes *sizes);
void light_runtime_init(light_runtime *runtime);
void light_runtime_reset(light_runtime *runtime);
light_status light_runtime_plan_compile(light_runtime_plan *out,
                                        const light_model_plan *model_plan,
                                        uint64_t inventory_tensor_count,
                                        const light_runtime_sizes *sizes);
/* External KV offsets are relative to the separate KV allocation. total_bytes
   counts only the fixed arena; admission includes both allocations. */
light_status light_runtime_plan_compile_external_kv(light_runtime_plan *out,
    const light_model_plan *model_plan, uint64_t inventory_tensor_count,
    const light_runtime_sizes *sizes);
/* Initialize runtime first. Binding an owned/bound runtime is rejected; use the
   native resize transaction to replace live storage. Rebind all cached KV
   slices after any native resize attempt, including a recovered failure. */
light_status light_runtime_bind_external_kv(light_runtime *runtime,
    const light_runtime_plan *plan, void *arena_base, uint64_t arena_bytes,
    void *kv_base, uint64_t kv_bytes);
uint32_t light_runtime_kv_capacity_tokens(const light_runtime *runtime);
light_status light_runtime_reserve(const light_runtime_plan *plan,
                                   light_runtime_region_id id,
                                   uint64_t *offset,
                                   uint64_t *bytes);
light_status light_runtime_bind(light_runtime *runtime,
                                const light_runtime_plan *plan,
                                void *arena_base,
                                uint64_t arena_bytes);
light_status light_runtime_bind_row_state(const light_runtime *runtime,
                                          uint32_t row,
                                          light_runtime_row_state_slice *slice);
light_status light_runtime_bind_q8kv_prefill(
    const light_runtime *runtime, light_runtime_q8kv_bucket *bucket);
light_status light_runtime_bind_q8kv_row(
    const light_runtime *runtime, uint32_t row,
    light_runtime_q8kv_row_slice *slice);
light_status light_runtime_bind_q8kv_sequence(
    const light_runtime *runtime, uint64_t request_id, uint32_t base_token,
    uint32_t capacity_tokens, light_runtime_q8kv_sequence *sequence);
light_status light_runtime_acquire_q8kv_prefill(
    light_runtime *runtime, uint64_t owner_token,
    light_runtime_q8kv_bucket *bucket);
light_status light_runtime_release_q8kv_prefill(light_runtime *runtime,
                                                uint64_t owner_token);
const light_runtime_region *light_runtime_region_at(const light_runtime *runtime,
                                                    light_runtime_region_id id);

#ifdef __cplusplus
}
#endif

#endif
