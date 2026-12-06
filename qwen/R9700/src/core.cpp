#include "light.h"

#include <stdlib.h>
#include <string.h>

struct light_engine {
  light_memory memory;
  light_row rows[LIGHT_MAX_ROWS];
};

static uint64_t light_align_up(uint64_t value, uint64_t alignment) {
  uint64_t mask;
  if (alignment == 0ull || (alignment & (alignment - 1ull)) != 0ull)
    return UINT64_MAX;
  mask = alignment - 1ull;
  if (value > UINT64_MAX - mask) return UINT64_MAX;
  return (value + mask) & ~mask;
}

extern "C" light_status light_engine_create(light_engine **out) {
  light_engine *engine;
  if (!out) return LIGHT_ERR_ARGUMENT;
  *out = 0;
  engine = (light_engine *)calloc(1u, sizeof(*engine));
  if (!engine) return LIGHT_ERR_NOMEM;
  *out = engine;
  return LIGHT_OK;
}

extern "C" void light_engine_destroy(light_engine *engine) {
  free(engine);
}

extern "C" light_status light_memory_reserve(
    light_memory *memory, light_arena_id id, uint64_t bytes,
    uint64_t alignment, uint64_t *offset) {
  int32_t id_value = (int32_t)id;
  light_arena *arena;
  uint64_t start;
  uint64_t end;
  if (!memory || !offset || id_value < 0 ||
      id_value >= (int32_t)LIGHT_ARENA_COUNT || alignment == 0ull ||
      (alignment & (alignment - 1ull)) != 0ull)
    return LIGHT_ERR_ARGUMENT;
  arena = &memory->arena[(uint32_t)id_value];
  start = light_align_up(arena->used, alignment);
  if (start == UINT64_MAX || bytes > UINT64_MAX - start)
    return LIGHT_ERR_NOMEM;
  end = start + bytes;
  if (end > arena->capacity) return LIGHT_ERR_NOMEM;
  arena->used = end;
  if (end > arena->high_water) arena->high_water = end;
  if (end > arena->committed) arena->committed = end;
  *offset = start;
  return LIGHT_OK;
}

extern "C" light_status light_memory_admit(const light_memory *memory,
                                            uint64_t extra_bytes) {
  uint64_t committed;
  if (!memory) return LIGHT_ERR_ARGUMENT;
  if (memory->shared) return LIGHT_ERR_SAFETY;
  committed = memory->dedicated;
  if (committed > LIGHT_VRAM_COMMIT_LIMIT ||
      extra_bytes > LIGHT_VRAM_COMMIT_LIMIT - committed)
    return LIGHT_ERR_NOMEM;
  return LIGHT_OK;
}

extern "C" light_status light_rows_compact(light_row rows[LIGHT_MAX_ROWS],
                                            uint32_t *active_rows) {
  light_row compacted[LIGHT_MAX_ROWS];
  uint32_t i;
  uint32_t output = 0u;
  if (!rows || !active_rows) return LIGHT_ERR_ARGUMENT;
  memset(compacted, 0, sizeof(compacted));
  for (i = 0u; i < LIGHT_MAX_ROWS; ++i)
    if (rows[i].active && !rows[i].cancelled) compacted[output++] = rows[i];
  memcpy(rows, compacted, sizeof(compacted));
  *active_rows = output;
  return LIGHT_OK;
}

extern "C" const char *light_status_string(light_status status) {
  static const char *const names[] = {"ok", "argument", "io", "format",
                                      "nomem", "busy", "unsupported", "state",
                                      "safety"};
  int32_t value = (int32_t)status;
  if (value < 0 || value >= (int32_t)(sizeof(names) / sizeof(names[0])))
    return "unknown";
  return names[(uint32_t)value];
}