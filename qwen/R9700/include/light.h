#ifndef LIGHT_H
#define LIGHT_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_MAX_ROWS 8u
#define LIGHT_ARENA_COUNT 9u
#define LIGHT_PREFIX_PAGE_TOKENS 256u
#define LIGHT_VRAM_COMMIT_LIMIT (30ull * 1024ull * 1024ull * 1024ull)
typedef enum light_status { LIGHT_OK = 0, LIGHT_ERR_ARGUMENT, LIGHT_ERR_IO, LIGHT_ERR_FORMAT, LIGHT_ERR_NOMEM, LIGHT_ERR_BUSY, LIGHT_ERR_UNSUPPORTED, LIGHT_ERR_STATE, LIGHT_ERR_SAFETY } light_status;
typedef enum light_arena_id { LIGHT_ARENA_WEIGHTS, LIGHT_ARENA_PREFIX_KV, LIGHT_ARENA_BRANCH_KV, LIGHT_ARENA_DELTANET, LIGHT_ARENA_PREFILL, LIGHT_ARENA_DECODE, LIGHT_ARENA_Q8_1, LIGHT_ARENA_ATTENTION, LIGHT_ARENA_PROFILE } light_arena_id;
typedef struct light_arena { uint64_t capacity, used, high_water, committed; } light_arena;
typedef struct light_memory { light_arena arena[LIGHT_ARENA_COUNT]; uint64_t dedicated, shared; } light_memory;
typedef struct light_row { uint64_t request_id, prefix_id, prefix_tokens, branch_offset, branch_capacity; uint32_t private_tokens, position, active, cancelled; } light_row;
typedef struct light_engine light_engine;
light_status light_engine_create(light_engine **out);
void light_engine_destroy(light_engine *engine);
light_status light_memory_reserve(light_memory *memory, light_arena_id id, uint64_t bytes, uint64_t alignment, uint64_t *offset);
light_status light_memory_admit(const light_memory *memory, uint64_t extra_bytes);
light_status light_rows_compact(light_row rows[LIGHT_MAX_ROWS], uint32_t *active_rows);
const char *light_status_string(light_status status);
#ifdef __cplusplus
}
#endif
#endif
