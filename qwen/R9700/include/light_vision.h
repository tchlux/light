#ifndef LIGHT_VISION_H
#define LIGHT_VISION_H
#include "light.h"
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { LIGHT_VISION_EMBEDDING_DIM = 5120u };

typedef struct light_vision_limits {
  uint32_t max_width;
  uint32_t max_height;
  uint64_t max_pixels;
  uint32_t min_visual_tokens;
  uint32_t max_visual_tokens;
  uint32_t threads;
} light_vision_limits;

typedef struct light_vision_result {
  float *embeddings;
  uint32_t visual_tokens;
  uint32_t grid_width;
  uint32_t grid_height;
  uint32_t source_width;
  uint32_t source_height;
  uint64_t decode_ns;
  uint64_t preprocess_ns;
  uint64_t encode_ns;
  uint64_t host_bytes;
  uint64_t device_bytes;
  uint32_t cache_hit;
  uint64_t cache_lookup_ns;
} light_vision_result;

typedef struct light_vision_cache_stats {
  uint64_t hits, misses, evictions, resident_bytes, capacity_bytes;
  uint64_t avoided_encode_ns, insert_failures;
} light_vision_cache_stats;

typedef struct light_vision {
  void *internal;
  light_vision_limits limits;
  uint64_t host_bytes;
  uint64_t device_bytes;
  char artifact[512];
  light_vision_cache_stats cache;
  /* Startup executes these graphs before the server selects final KV capacity.
   * This warms known vision paths; it does not seal backend/ROCm allocations.
   * device_bytes is CLIP's partial estimate, not total GPU commitment. */
  uint64_t startup_warmup_ns;
  uint32_t startup_warmup_shapes;
  uint32_t startup_warmup_max_tokens;
} light_vision;

void light_vision_limits_default(light_vision_limits *limits);
void light_vision_init(light_vision *vision);
light_status light_vision_load(light_vision *vision, const char *artifact,
                               const light_vision_limits *limits);
void light_vision_free(light_vision *vision);
light_status light_vision_encode(light_vision *vision, const uint8_t *bytes,
                                 uint64_t byte_count,
                                 light_vision_result *result);
void light_vision_result_free(light_vision_result *result);

#ifdef __cplusplus
}
#endif
#endif
