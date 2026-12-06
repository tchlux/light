#include "light_scheduler.h"
#include <cstring>

extern "C" light_status
light_scheduler_decode_plan(const light_scheduler_config *config,
                            const light_schedule_candidate *candidates,
                            uint32_t count, uint64_t now,
                            light_decode_plan *plan) {
  if (!config || (!candidates && count) || !plan || !config->batching_delay_ns)
    return LIGHT_ERR_ARGUMENT;
  std::memset(plan, 0, sizeof(*plan));
  for (uint32_t i = 0; i < LIGHT_MAX_ROWS; ++i)
    plan->candidate_index[i] = UINT32_MAX;
  uint32_t eligible[LIGHT_MAX_ROWS], n = 0u;
  uint64_t oldest = UINT64_MAX;
  bool latency = false;
  for (uint32_t i = 0; i < count && n < LIGHT_MAX_ROWS; ++i) {
    if (!candidates[i].active)
      continue;
    eligible[n++] = i;
    if (candidates[i].ready_ns < oldest)
      oldest = candidates[i].ready_ns;
    latency = latency || candidates[i].latency_sensitive != 0u;
  }
  if (!n)
    return LIGHT_OK;
  const bool expired =
      now >= oldest && now - oldest >= config->batching_delay_ns;
  if (n >= 8u)
    plan->physical_width = 8u;
  else if (n >= 4u)
    plan->physical_width = (n == 4u || expired) ? (n <= 4u ? 4u : 8u) : 0u;
  else if (n == 1u)
    plan->physical_width = (latency || expired) ? 1u : 0u;
  else if (n == 2u)
    // The native B2 route shares weight decode across both requests and is
    // now the measured production path. Keep the batching deadline as the
    // admission gate, but do not pad a ready pair to B4.
    plan->physical_width = (latency || expired) ? 2u : 0u;
  else
    plan->physical_width = expired ? 4u : 0u;
  if (!plan->physical_width) {
    plan->deferred = 1u;
    return LIGHT_OK;
  }
  plan->active_count = n < plan->physical_width ? n : plan->physical_width;
  for (uint32_t lane = 0; lane < plan->active_count; ++lane) {
    plan->candidate_index[lane] = eligible[lane];
    plan->active_mask |= 1u << lane;
  }
  return LIGHT_OK;
}

extern "C" light_status
light_scheduler_admission_pick(const light_scheduler_config *config,
                               light_schedule_candidate *queue, uint32_t count,
                               uint32_t largest, uint32_t *picked) {
  if (!config || (!queue && count) || !picked)
    return LIGHT_ERR_ARGUMENT;
  *picked = UINT32_MAX;
  if (!count)
    return LIGHT_OK;
  if (queue[0].reservation_tokens <= largest) {
    *picked = 0u;
    return LIGHT_OK;
  }
  if (queue[0].bypass_count >= config->max_bypass)
    return LIGHT_OK;
  for (uint32_t i = 1u; i < count; ++i)
    if (queue[i].reservation_tokens <= largest) {
      ++queue[0].bypass_count;
      *picked = i;
      return LIGHT_OK;
    }
  return LIGHT_OK;
}
