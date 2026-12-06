#ifndef LIGHT_SCHEDULER_H
#define LIGHT_SCHEDULER_H
#include "light_context.h"
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct light_scheduler_config {
  uint64_t batching_delay_ns;
  uint32_t max_bypass;
} light_scheduler_config;
typedef struct light_schedule_candidate {
  uint64_t request_id;
  uint64_t ready_ns;
  uint32_t queue_index;
  uint32_t reservation_tokens;
  uint32_t active;
  uint32_t latency_sensitive;
  uint32_t bypass_count;
} light_schedule_candidate;
typedef struct light_decode_plan {
  uint32_t physical_width;
  uint32_t active_count;
  uint32_t active_mask;
  uint32_t candidate_index[LIGHT_MAX_ROWS];
  uint32_t deferred;
} light_decode_plan;

light_status
light_scheduler_decode_plan(const light_scheduler_config *config,
                            const light_schedule_candidate *candidates,
                            uint32_t count, uint64_t now_ns,
                            light_decode_plan *plan);
light_status light_scheduler_admission_pick(
    const light_scheduler_config *config, light_schedule_candidate *queue,
    uint32_t count, uint32_t largest_free_tokens, uint32_t *queue_index);

#ifdef __cplusplus
}
#endif
#endif
