#ifndef LIGHT_COMPACTION_H
#define LIGHT_COMPACTION_H
#include "light_context.h"
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct light_gpu_compactor {
  void *kv_arena;
  void *scratch;
  uint64_t scratch_bytes;
  void *stream;
  uint32_t capacity_tokens;
} light_gpu_compactor;
light_status light_gpu_relayout_context(void *user, uint32_t new_base, uint32_t new_stride,
                                        uint32_t old_base, uint32_t old_stride, uint32_t used);
light_status light_gpu_move_context(void *user, uint32_t destination_token,
                                    uint32_t source_token, uint32_t tokens);
#ifdef __cplusplus
}
#endif
#endif
