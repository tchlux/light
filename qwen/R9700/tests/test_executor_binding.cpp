#include "light_executor.h"
#include <cassert>
#include <cstring>
static const light_gguf_role kFull[] = {
    LIGHT_GGUF_ROLE_ATTN_NORM, LIGHT_GGUF_ROLE_ATTN_POST_NORM,
    LIGHT_GGUF_ROLE_ATTN_Q, LIGHT_GGUF_ROLE_ATTN_K, LIGHT_GGUF_ROLE_ATTN_V,
    LIGHT_GGUF_ROLE_ATTN_O, LIGHT_GGUF_ROLE_ATTN_Q_NORM,
    LIGHT_GGUF_ROLE_ATTN_K_NORM, LIGHT_GGUF_ROLE_FFN_GATE,
    LIGHT_GGUF_ROLE_FFN_UP, LIGHT_GGUF_ROLE_FFN_DOWN};
static const light_gguf_role kDelta[] = {
    LIGHT_GGUF_ROLE_ATTN_NORM, LIGHT_GGUF_ROLE_ATTN_POST_NORM,
    LIGHT_GGUF_ROLE_ATTN_QKV, LIGHT_GGUF_ROLE_ATTN_GATE,
    LIGHT_GGUF_ROLE_SSM_CONV, LIGHT_GGUF_ROLE_SSM_A,
    LIGHT_GGUF_ROLE_SSM_ALPHA, LIGHT_GGUF_ROLE_SSM_BETA,
    LIGHT_GGUF_ROLE_SSM_DT_BIAS, LIGHT_GGUF_ROLE_SSM_NORM,
    LIGHT_GGUF_ROLE_SSM_OUT, LIGHT_GGUF_ROLE_FFN_GATE,
    LIGHT_GGUF_ROLE_FFN_UP, LIGHT_GGUF_ROLE_FFN_DOWN};
static const light_gguf_role kMtp[] = {
    LIGHT_GGUF_ROLE_MTP_EH_PROJ, LIGHT_GGUF_ROLE_MTP_ENORM,
    LIGHT_GGUF_ROLE_MTP_HNORM, LIGHT_GGUF_ROLE_MTP_SHARED_HEAD_NORM};

static light_model_plan valid_plan(uint64_t *inventory_count) {
  light_model_plan plan;
  uint32_t i;
  uint32_t j;
  int32_t next = 0;
  light_model_plan_reset(&plan);
  plan.transformer_blocks = 64u;
  plan.mtp_blocks = 1u;
  plan.mtp_base.layer = 64u;
  plan.mtp_base.kind = LIGHT_MODEL_BLOCK_FULL_ATTN;
  plan.global_index[LIGHT_GGUF_ROLE_TOKEN_EMBEDDING] = next++;
  plan.global_index[LIGHT_GGUF_ROLE_OUTPUT] = next++;
  plan.global_index[LIGHT_GGUF_ROLE_OUTPUT_NORM] = next++;
  for (j = 0u; j < sizeof(kFull) / sizeof(kFull[0]); ++j)
    plan.mtp_base.tensor_index[(uint32_t)kFull[j]] = next++;
  for (j = 0u; j < sizeof(kMtp) / sizeof(kMtp[0]); ++j)
    plan.mtp_index[(uint32_t)kMtp[j]] = next++;
  for (i = 0u; i < 64u; ++i) {
    plan.block[i].layer = i;
    if (i >= 3u && (i - 3u) % 4u == 0u) {
      plan.block[i].kind = LIGHT_MODEL_BLOCK_FULL_ATTN;
      for (j = 0u; j < sizeof(kFull) / sizeof(kFull[0]); ++j)
        plan.block[i].tensor_index[(uint32_t)kFull[j]] = next++;
    } else {
      plan.block[i].kind = LIGHT_MODEL_BLOCK_DELTANET;
      for (j = 0u; j < sizeof(kDelta) / sizeof(kDelta[0]); ++j)
        plan.block[i].tensor_index[(uint32_t)kDelta[j]] = next++;
    }
  }
  *inventory_count = (uint64_t)next;
  return plan;
}

int main() {
  light_native_model model{};
  model.loaded = 1u;
  light_executor e{};
  assert(light_native_model_freeze_kv(&model) == LIGHT_ERR_STATE);
  assert(!model.kv_capacity_frozen);
  assert(light_executor_bind(&e, &model, 8u) != LIGHT_OK);
  constexpr uint32_t capacity = 65536u;
  model.plan = valid_plan(&model.inventory.tensor_count);
  light_runtime_sizes sizes;
  light_runtime_sizes_default(&sizes);
  sizes.weights_bytes = 1024u * 1024u;
  sizes.q8_kv_bytes = (uint64_t)capacity * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN;
  light_runtime_plan plan{};
  assert(light_runtime_plan_compile_external_kv(&plan, &model.plan,
      model.inventory.tensor_count, &sizes) == LIGHT_OK);
  // Metadata-only test: disjoint aligned symbolic addresses are never used by HIP.
  model.device_arena = (void *)(uintptr_t)0x100000000ull;
  model.device_arena_bytes = plan.total_bytes;
  model.device_kv = (void *)(uintptr_t)0x2000000000ull;
  model.device_kv_bytes = sizes.q8_kv_bytes;
  assert(light_runtime_bind_external_kv(&model.runtime, &plan, model.device_arena,
      model.device_arena_bytes, model.device_kv, model.device_kv_bytes) == LIGHT_OK);
  assert(light_executor_bind(&e, &model, 8u) == LIGHT_OK);
  assert(e.active_mask == 255u && e.sequence[7].recurrent_slot == 7u);
  assert(e.sequence[7].kv_base_token + e.sequence[7].kv_capacity_tokens == capacity);
  light_executor e2{};
  assert(light_executor_bind(&e2, &model, 2u) == LIGHT_OK);
  assert(e2.batch == 2u && e2.active_mask == 3u);
  light_executor_sequence s[8]{};
  s[0] = {100u, 0u, 32768u, 20000u, 3u, 1u};
  s[1] = {101u, 32768u, 256u, 12u, 6u, 1u};
  assert(light_executor_bind_sequences(&e, s, 8u) == LIGHT_OK);
  assert(e.active_mask == 3u && e.context[0] == 20000u && e.context[1] == 12u);
  light_executor_sequence bad[8];
  std::memcpy(bad, s, sizeof(s));
  bad[1].kv_base_token = 32512u;
  assert(light_executor_bind_sequences(&e, bad, 8u) == LIGHT_ERR_ARGUMENT);
  std::memcpy(bad, s, sizeof(s));
  bad[1].recurrent_slot = 3u;
  assert(light_executor_bind_sequences(&e, bad, 8u) == LIGHT_ERR_ARGUMENT);
  std::memcpy(bad, s, sizeof(s));
  bad[0].kv_capacity_tokens = 33025u;
  assert(light_executor_bind_sequences(&e, bad, 8u) == LIGHT_ERR_ARGUMENT);
  std::memcpy(bad, s, sizeof(s));
  bad[1].recurrent_slot = 8u;
  assert(light_executor_bind_sequences(&e, bad, 8u) == LIGHT_ERR_ARGUMENT);
  assert(e.active_mask == 3u && e.sequence[1].recurrent_slot == 6u);
  std::memcpy(bad, s, sizeof(s));
  bad[0].kv_base_token = capacity - 256u;
  bad[0].kv_capacity_tokens = 256u;
  bad[0].context_tokens = 256u;
  bad[1].active = 0u;
  assert(light_executor_bind_sequences(&e, bad, 8u) == LIGHT_OK);
  bad[0].kv_base_token += 256u;
  assert(light_executor_bind_sequences(&e, bad, 8u) == LIGHT_ERR_ARGUMENT);
  // Freeze uses metadata only. Symbolic pointers ensure a resize must reject
  // before any HIP call, even when the requested capacity equals the pool.
  light_runtime_q8kv_bucket owner{};
  assert(light_runtime_acquire_q8kv_prefill(&model.runtime, 99u, &owner) == LIGHT_OK);
  assert(light_native_model_freeze_kv(&model) == LIGHT_ERR_BUSY);
  assert(!model.kv_capacity_frozen);
  assert(light_runtime_release_q8kv_prefill(&model.runtime, 99u) == LIGHT_OK);
  model.runtime.q8_lock = 1u;
  assert(light_native_model_freeze_kv(&model) == LIGHT_ERR_BUSY);
  assert(!model.kv_capacity_frozen);
  model.runtime.q8_lock = 0u;
  assert(light_native_model_freeze_kv(&model) == LIGHT_OK);
  assert(model.kv_capacity_frozen);
  assert(light_native_model_freeze_kv(&model) == LIGHT_OK);
  const auto frozen_runtime = model.runtime;
  assert(light_native_model_resize_kv(&model, capacity, 0u) == LIGHT_ERR_STATE);
  assert(light_native_model_resize_kv(&model, capacity - 256u, 0u) == LIGHT_ERR_STATE);
  assert(light_native_model_resize_kv(&model, capacity + 256u, 0u) == LIGHT_ERR_STATE);
  assert(std::memcmp(&model.runtime, &frozen_runtime, sizeof(frozen_runtime)) == 0);
  assert(model.loaded && model.runtime.bound && !model.kv_resize_failed);
  model.loaded = 0u;
  model.runtime.bound = 0u;
  assert(light_executor_bind(&e, &model, 8u) != LIGHT_OK);
  assert(light_executor_bind_sequences(&e, s, 8u) != LIGHT_OK);
}
