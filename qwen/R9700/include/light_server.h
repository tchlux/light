#ifndef LIGHT_SERVER_H
#define LIGHT_SERVER_H
#include "light_context.h"
#include "light_runtime.h"
#include "light_scheduler.h"
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define LIGHT_SERVER_MAX_QUEUE 1024u
#define LIGHT_SERVER_MAX_REQUESTS (LIGHT_SERVER_MAX_QUEUE + LIGHT_MAX_ROWS)
#define LIGHT_SERVER_METRIC_QUEUE_ENTRIES 16u
#define LIGHT_SERVER_OUTPUT_BLOCK 1024u
typedef struct light_server_config {
  light_context_limits context_limits;
  light_scheduler_config scheduler;
  uint32_t queue_limit;
  /* Zero selects the legacy full arena. Request limits remain policy ceilings;
     each submission is also bounded by the current allocator capacity. */
  uint32_t kv_capacity_tokens;
} light_server_config;
typedef struct light_server_request {
  light_request_descriptor descriptor;
  uint64_t submitted_ns, admitted_ns, prefill_begin_ns, decode_begin_ns,
      terminal_ns;
  uint64_t queued_ns, slice_begin_ns;
  uint32_t prompt_tokens, bypass_count, cancellation_pending, recurrent_slot;
  uint32_t shared_tokens, priority, elastic_output;
} light_server_request;
typedef struct light_server_queue_metric {
  uint64_t request_id;
  uint32_t prompt_tokens, max_generated_tokens, requested_tokens,
      reserved_tokens, bypass_count, cancellation_pending, fits_largest_free, priority;
} light_server_queue_metric;
typedef struct light_server_metrics {
  uint32_t kv_total_tokens, kv_free_tokens, kv_largest_free_tokens;
  uint32_t kv_high_water_tokens;
  uint32_t queue_depth, admitted_count, active_physical_width,
      active_lane_count;
  uint32_t runnable_queue_depth, cancelling_queue_depth, queued_fit_count,
      queued_blocked_count, free_lane_slots, queue_entries_count,
      queue_entries_truncated, admission_head_bypass_exhausted;
  uint64_t queued_prompt_tokens, queued_requested_tokens,
      queued_reserved_tokens;
  light_server_queue_metric queue_entries[LIGHT_SERVER_METRIC_QUEUE_ENTRIES];
  uint64_t prompt_tokens, generated_tokens, compaction_count;
  uint64_t compaction_bytes, compaction_ns, waiting_ns, prefill_ns, decode_ns;
  uint64_t cohort_steps[LIGHT_MAX_ROWS + 1u];
  uint64_t cohort_executor_ns[LIGHT_MAX_ROWS + 1u];
  uint64_t cohort_useful_tokens[LIGHT_MAX_ROWS + 1u];
  uint64_t cohort_physical_tokens[LIGHT_MAX_ROWS + 1u];
  uint32_t request_state_counts[LIGHT_REQUEST_FAILED + 1u];
} light_server_metrics;
typedef struct light_server {
  light_server_config config;
  light_context_allocator allocator;
  uint32_t shared_base, shared_tokens;
  light_server_request requests[LIGHT_SERVER_MAX_REQUESTS];
  uint32_t request_count, accepting, active_width, active_lanes;
  uint64_t next_request_id, compaction_count, compaction_tokens, compaction_ns;
  uint64_t retired_prompt_tokens, retired_generated_tokens;
  uint64_t retired_waiting_ns, retired_prefill_ns, retired_decode_ns;
  uint64_t cohort_steps[LIGHT_MAX_ROWS + 1u];
  uint64_t cohort_executor_ns[LIGHT_MAX_ROWS + 1u];
  uint64_t cohort_useful_tokens[LIGHT_MAX_ROWS + 1u];
  uint64_t cohort_physical_tokens[LIGHT_MAX_ROWS + 1u];
} light_server;

void light_server_config_default(light_server_config *config);
light_status light_server_init(light_server *server,
                               const light_server_config *config);
/* Call with server mutation serialized. Preflight before resizing backing
   storage, then commit while still quiescent. A waiting reservation larger
   than the target returns BUSY; the caller must grow or resolve that request.
   Neither operation changes request descriptors or performs GPU work. */
light_status light_server_can_resize_kv(const light_server *server,
                                       uint32_t capacity_tokens);
light_status light_server_resize_kv(light_server *server,
                                   uint32_t capacity_tokens);
/* End of the highest allocated range, excluding waiting requests and free
   ranges. Includes terminal allocations until they are safely reaped. */
uint32_t light_server_kv_high_water(const light_server *server);
light_status light_server_submit(light_server *server, uint32_t prompt_tokens,
                                 uint32_t max_generated_tokens,
                                 uint64_t sampling_state, uint64_t now_ns,
                                 uint64_t *request_id);
light_status light_server_submit_budget(light_server *server,
                                        uint32_t prompt_tokens,
                                        uint32_t max_generated_tokens,
                                        uint32_t total_context_tokens,
                                        uint64_t sampling_state,
                                        uint64_t now_ns, uint64_t *request_id);
light_status light_server_admit(light_server *server, uint64_t now_ns,
                                uint64_t *request_id);
light_status light_server_submit_elastic(light_server *server, uint32_t prompt_tokens,
                                        uint32_t max_generated_tokens, uint64_t sampling_state,
                                        uint64_t now_ns, uint64_t *request_id);
typedef light_status (*light_kv_relayout_fn)(void *, uint32_t new_base, uint32_t new_stride,
                                            uint32_t old_base, uint32_t old_stride, uint32_t used);
/* Extend by one output block. A saved waiter only changes its admission demand.
   BUSY leaves resident data intact. A move error requires retiring the pool. */
light_status light_server_grow_output(light_server *server, uint64_t id,
                                      light_kv_relayout_fn move, void *user);
uint64_t light_server_growth_victim(const light_server *server);
/* Waiting indices in admission order. Caller supplies LIGHT_SERVER_MAX_REQUESTS slots. */
uint32_t light_server_waiting_order(const light_server *server, uint32_t *indices);
light_status light_server_set_priority(light_server *server, uint64_t request_id,
                                       uint32_t priority);
/* Fill free capacity in rank order first. When nothing fits, plan a pause.
   Continue a multi-owner pause with continuing_id until its waiter is admitted. */
uint64_t light_server_plan_admission(const light_server *server, uint32_t lane_limit,
                                     int allow_pause, int allow_compaction,
                                     uint64_t *victim_id, uint64_t continuing_id);
light_status light_server_admit_request(light_server *server, uint64_t now_ns,
                                        uint64_t request_id);
/* Release a saved decode. Retain original FIFO order. */
light_status light_server_pause_safe(light_server *server, uint64_t request_id,
                                      uint64_t now_ns);
light_status light_server_compact(light_server *server,
                                  light_context_move_fn move, void *user,
                                  uint64_t synchronized_duration_ns);
light_status light_server_compact_for(light_server *server,
                                      uint32_t required_contiguous_tokens,
                                      light_context_move_fn move, void *user,
                                      uint64_t synchronized_duration_ns);
light_status light_server_set_state(light_server *server, uint64_t request_id,
                                    light_request_state state, uint64_t now_ns);
light_status light_server_record_generation(light_server *server,
                                            uint64_t request_id,
                                            uint32_t context_tokens,
                                            uint32_t generated_tokens);
light_status light_server_record_decode_step(light_server *server,
                                             uint32_t physical_width,
                                             uint32_t active_lanes,
                                             uint64_t duration_ns);
light_status light_server_cancel(light_server *server, uint64_t request_id);
light_status light_server_reap_safe(light_server *server, uint64_t request_id,
                                    uint64_t now_ns);
light_status light_server_decode_plan(light_server *server, uint64_t now_ns,
                                      light_decode_plan *plan);
light_status light_server_set_decode_lanes(light_server *server,
                                           const uint64_t *request_ids,
                                           uint32_t active_count,
                                           uint32_t physical_width);
light_status light_server_metrics_get(const light_server *server,
                                      uint64_t now_ns,
                                      light_server_metrics *metrics);
light_status light_server_shutdown(light_server *server, uint64_t now_ns);
const light_server_request *light_server_find(const light_server *server,
                                              uint64_t request_id);

#ifdef __cplusplus
}
#endif
#endif
