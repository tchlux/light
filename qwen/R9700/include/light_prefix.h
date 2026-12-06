#ifndef LIGHT_PREFIX_H
#define LIGHT_PREFIX_H
#include "light.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIGHT_PREFIX_MAX_ENTRIES 64u
typedef struct light_prefix_handle { uint32_t index; uint32_t generation; } light_prefix_handle;
typedef struct light_prefix_entry { uint64_t id, bytes, state_offset, token_offset, last_use; uint32_t token_count, refcount, generation, alive; } light_prefix_entry;
typedef struct light_prefix_cache { light_prefix_entry entries[LIGHT_PREFIX_MAX_ENTRIES]; uint32_t *token_storage; uint64_t token_capacity, token_used, byte_capacity, bytes_used, clock; } light_prefix_cache;
light_status light_prefix_init(light_prefix_cache *cache, uint32_t *token_storage, uint64_t token_capacity, uint64_t byte_capacity);
light_status light_prefix_publish(light_prefix_cache *cache, uint64_t id, const uint32_t *tokens, uint32_t token_count, uint64_t bytes, uint64_t state_offset, light_prefix_handle *handle);
light_status light_prefix_find_longest(light_prefix_cache *cache, const uint32_t *tokens, uint32_t token_count, light_prefix_handle *handle, uint32_t *matched_tokens);
light_status light_prefix_acquire(light_prefix_cache *cache, light_prefix_handle handle);
light_status light_prefix_release(light_prefix_cache *cache, light_prefix_handle handle);
light_status light_prefix_evict_one(light_prefix_cache *cache, light_prefix_handle *handle);
#ifdef __cplusplus
}
#endif
#endif
