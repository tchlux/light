#pragma once
#include <stdint.h>
#include "light.h"

// Passed by value to a single HIP dispatch. Each workgroup owns one query
// head of one request. A prefix of zero selects an ordinary contiguous cache.
struct light_fattn_lane {
  float *out;
  const float *query;
  const void *cache, *prefix;
  uint32_t base, capacity, shared;
};
struct light_fattn_lanes { light_fattn_lane lane[3]; };
extern "C" light_status light_fattn_multi_capacity(void *, uint64_t, light_fattn_lanes, uint32_t, uint32_t);
extern "C" light_status light_attention_split_capacity(float *, float *, const float *,
    const float *, uint32_t, uint32_t, uint32_t, const float *, uint32_t, void *);
