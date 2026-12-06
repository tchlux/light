#ifndef LIGHT_CONTEXT_H
#define LIGHT_CONTEXT_H
#include "light.h"
#include "light_runtime.h"
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define LIGHT_CONTEXT_ARENA_TOKENS ((uint32_t)LIGHT_RUNTIME_KV_ARENA_TOKENS)
#define LIGHT_CONTEXT_GRANULARITY 256u
#define LIGHT_CONTEXT_MAX_REQUESTS 1024u
#define LIGHT_CONTEXT_NO_LANE 0xffffffffu

typedef enum light_request_state {
  LIGHT_REQUEST_WAITING = 0,
  LIGHT_REQUEST_ADMITTED,
  LIGHT_REQUEST_PREFILLING,
  LIGHT_REQUEST_DECODING,
  LIGHT_REQUEST_COMPLETED,
  LIGHT_REQUEST_CANCELLED,
  LIGHT_REQUEST_FAILED
} light_request_state;

typedef struct light_request_descriptor {
  uint64_t request_id;
  uint32_t kv_base;
  uint32_t reserved_tokens;
  uint32_t requested_tokens;
  uint32_t context_tokens;
  uint32_t physical_lane;
  uint32_t max_generated_tokens;
  uint32_t generated_tokens;
  uint64_t sampling_state;
  light_request_state state;
} light_request_descriptor;

typedef struct light_context_range {
  uint32_t base, tokens;
} light_context_range;
typedef struct light_context_allocator {
  uint32_t capacity_tokens;
  uint32_t granularity_tokens;
  uint32_t free_count;
  light_context_range free_ranges[LIGHT_CONTEXT_MAX_REQUESTS + 1u];
} light_context_allocator;

typedef struct light_context_limits {
  uint32_t model_tokens;
  uint32_t request_tokens;
} light_context_limits;

typedef struct light_compaction_move {
  uint64_t request_id;
  uint32_t old_base;
  uint32_t new_base;
  uint32_t reserved_tokens;
} light_compaction_move;

typedef light_status (*light_context_move_fn)(void *user, uint32_t destination,
                                              uint32_t source, uint32_t tokens);

void light_context_allocator_init(light_context_allocator *allocator,
                                  uint32_t capacity_tokens,
                                  uint32_t granularity_tokens);
/* Targets are nonzero, 256-aligned, and at most LIGHT_CONTEXT_ARENA_TOKENS.
   Shrink returns BUSY if any removed token is allocated. Errors do not mutate
   the allocator. This changes logical capacity only, not backing storage. */
light_status light_context_resize(light_context_allocator *allocator,
                                  uint32_t capacity_tokens);
light_status light_context_required(const light_context_allocator *allocator,
                                    const light_context_limits *limits,
                                    uint32_t prompt_tokens,
                                    uint32_t max_generated_tokens,
                                    uint32_t *requested_tokens,
                                    uint32_t *reserved_tokens);
light_status light_context_allocate(light_context_allocator *allocator,
                                    uint32_t tokens, uint32_t *base);
light_status light_context_release(light_context_allocator *allocator,
                                   uint32_t base, uint32_t tokens);
uint32_t light_context_free_tokens(const light_context_allocator *allocator);
uint32_t light_context_largest_free(const light_context_allocator *allocator);
light_status light_context_plan_compaction(
    const light_context_allocator *allocator,
    const light_request_descriptor *requests, uint32_t request_count,
    light_compaction_move *moves, uint32_t move_capacity, uint32_t *move_count,
    uint64_t *tokens_moved);
light_status light_context_plan_compaction_for(
    const light_context_allocator *allocator,
    const light_request_descriptor *requests, uint32_t request_count,
    uint32_t required_contiguous_tokens, light_compaction_move *moves,
    uint32_t move_capacity, uint32_t *move_count, uint64_t *tokens_moved);
light_status light_context_apply_compaction(
    light_context_allocator *allocator, light_request_descriptor *requests,
    uint32_t request_count, const light_compaction_move *moves,
    uint32_t move_count, light_context_move_fn move, void *user);

#ifdef __cplusplus
}
#endif
#endif
