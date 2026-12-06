#ifndef LIGHT_NATIVE_H
#define LIGHT_NATIVE_H
#include "light_gguf.h"
#include "light_model_plan.h"
#include "light_tokenizer.h"
#include "light_runtime.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct light_native_model {
  light_gguf_inventory inventory;
  light_model_plan plan;
  light_tokenizer tokenizer;
  light_runtime runtime;
  void *device_arena;
  uint64_t device_arena_bytes;
  void *device_kv;
  uint64_t device_kv_bytes;
  uint32_t kv_resize_failed;
  uint32_t kv_capacity_frozen;
  void *host_weights;
  void *host_mapping_base;
  void *host_file_handle;
  void *host_mapping_handle;
  void *device_weights;
  uint64_t weight_bytes;
  double read_ms;
  double upload_ms;
  double upload_gpu_ms;
  uint32_t loaded;
} light_native_model;
void light_native_model_init(light_native_model *model);
void light_native_model_free(light_native_model *model);
light_status light_native_model_load(light_native_model *model, const char *path);
light_status light_native_model_load_with_kv_capacity(light_native_model *model,
    const char *path, uint32_t capacity_tokens);
/* Startup-only, idempotent commit. No HIP call. Once frozen, every resize is
   rejected before device work, including same-capacity requests. Model free /
   reinitialization is the only way to remove the freeze. */
light_status light_native_model_freeze_kv(light_native_model *model);
/* Caller must serialize all model users and stop submissions on every stream.
   preserve_tokens is the highest LIVE RESERVED request end, not context length.
   All live ends must fit the target. Rebind cached KV pointers after ANY attempt.
   Recoverable failure retains old capacity/preserved data (possibly at a new address).
   Bytes beyond preserve_tokens are unused and may be zeroed on either outcome.
   LIGHT_ERR_STATE with kv_resize_failed=1 is fatal: loaded/bound are cleared. */
light_status light_native_model_resize_kv(light_native_model *model,
    uint32_t capacity_tokens, uint32_t preserve_tokens);
const void *light_native_tensor_device(const light_native_model *model,
                                       uint32_t tensor_index);
#ifdef __cplusplus
}
#endif
#endif
