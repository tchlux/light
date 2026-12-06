#include "light_runtime.h"

#include <assert.h>
#include <atomic>
#include <thread>
#include <stdint.h>
#include <string.h>

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h>
static void *aligned_bytes(size_t bytes) { return _aligned_malloc(bytes, 256u); }
static void free_aligned(void *ptr) { _aligned_free(ptr); }
#else
#include <stdlib.h>
static void *aligned_bytes(size_t bytes) {
  void *ptr = 0;
  return posix_memalign(&ptr, 256u, bytes) == 0 ? ptr : 0;
}
static void free_aligned(void *ptr) { free(ptr); }
#endif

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

static void expect_invalid_model(const light_model_plan *model,
                                 uint64_t inventory_count,
                                 const light_runtime_sizes *sizes) {
  light_runtime_plan output;
  assert(light_runtime_plan_compile(&output, model, inventory_count, sizes) != LIGHT_OK);
}

static void assert_unchanged_after_small(light_runtime_plan *plan,
                                         const light_model_plan *model,
                                         uint64_t inventory_count,
                                         const light_runtime_sizes *sizes,
                                         light_runtime_sizes *bad,
                                         light_status expected) {
  light_runtime_plan before = *plan;
  assert(light_runtime_plan_compile(plan, model, inventory_count, bad) == expected);
  assert(memcmp(&before, plan, sizeof(*plan)) == 0);
  *bad = *sizes;
}

int main(void) {
  light_runtime_sizes sizes;
  light_runtime_plan plan;
  light_runtime runtime;
  light_runtime runtime2;
  light_model_plan model;
  uint64_t inventory_count;
  uint64_t offset = 0ull;
  uint64_t bytes = 0ull;
  uint64_t total;
  void *arena;
  uint32_t i;

  model = valid_plan(&inventory_count);
  light_runtime_sizes_default(&sizes);
  assert(sizes.q8_kv_bytes == LIGHT_RUNTIME_Q8KV_BYTES);
  assert(LIGHT_RUNTIME_TAIL_INPUT_OFFSET +
             LIGHT_RUNTIME_PREFILL_ROWS * 17408ull * sizeof(float) <=
         LIGHT_RUNTIME_TAIL_OUTPUT_OFFSET);
  assert(LIGHT_RUNTIME_TAIL_OUTPUT_OFFSET +
             LIGHT_RUNTIME_PREFILL_ROWS * 17408ull * sizeof(float) <=
         LIGHT_RUNTIME_MIN_PROJECTION_BYTES);
  sizes.q8_kv_bytes = LIGHT_RUNTIME_Q8KV_PREFILL_BYTES;
  sizes.weights_bytes = 1024ull * 1024ull;
  {
    // These distinct IDs collide in the last slot and force a probe across
    // the end of the table. The largest signed tensor index is valid here.
    light_model_plan sparse = model;
    constexpr uint64_t count = uint64_t(INT32_MAX) + 1u;
    sparse.global_index[LIGHT_GGUF_ROLE_TOKEN_EMBEDDING] = INT32_MAX;
    sparse.global_index[LIGHT_GGUF_ROLE_OUTPUT] = INT32_MAX - 2048;
    sparse.global_index[LIGHT_GGUF_ROLE_OUTPUT_NORM] = 4095;
    assert(light_runtime_plan_compile(&plan, &sparse, count, &sizes) == LIGHT_OK);
    assert(light_runtime_reserve(&plan, LIGHT_RUNTIME_REGION_LOGITS, &offset, &bytes) == LIGHT_OK);
    plan.model_plan.block[63].tensor_index[LIGHT_GGUF_ROLE_FFN_DOWN] = INT32_MAX - 2048;
    assert(light_runtime_reserve(&plan, LIGHT_RUNTIME_REGION_LOGITS, &offset, &bytes) != LIGHT_OK);
    expect_invalid_model(&sparse, count - 1u, &sizes);
    sparse.block[0].tensor_index[LIGHT_GGUF_ROLE_FFN_UP] = 4095;
    expect_invalid_model(&sparse, count, &sizes);
  }
  assert(light_runtime_plan_compile(&plan, &model, inventory_count, &sizes) == LIGHT_OK);
  assert(plan.inventory_tensor_count == inventory_count);
  assert(plan.sizes.q8_kv_bytes == LIGHT_RUNTIME_Q8KV_PREFILL_BYTES);
  assert(plan.sizes.recurrent_bytes == LIGHT_RUNTIME_DELTA_STATE_BYTES);
  assert(light_runtime_reserve(&plan, LIGHT_RUNTIME_REGION_RESIDUAL_PING,
                               &offset, &bytes) == LIGHT_OK);
  assert(bytes == 512ull * 5120ull * sizeof(float));
  assert(offset % LIGHT_RUNTIME_ALIGNMENT == 0ull);
  total = plan.total_bytes;
  {
    light_runtime_plan external;
    light_runtime separate{};
    assert(light_runtime_plan_compile_external_kv(&external, &model, inventory_count, &sizes) == LIGHT_OK);
    assert(external.reserved == LIGHT_RUNTIME_PLAN_EXTERNAL_KV);
    assert(external.total_bytes + sizes.q8_kv_bytes == total);
    assert(external.region[LIGHT_RUNTIME_REGION_Q8_KV].offset == 0u);
    // Metadata-only binding uses disjoint symbolic addresses, never dereferenced.
    void *fixed = (void *)(uintptr_t)0x100000000ull;
    void *kv = (void *)(uintptr_t)0x2000000000ull;
    assert(light_runtime_bind(&separate, &external, fixed, external.total_bytes) == LIGHT_ERR_ARGUMENT);
    assert(light_runtime_bind_external_kv(&separate, &external, fixed, external.total_bytes,
                                           kv, sizes.q8_kv_bytes) == LIGHT_OK);
    assert(light_runtime_kv_capacity_tokens(&separate) == 512u);
    light_runtime_q8kv_sequence sequence;
    assert(light_runtime_bind_q8kv_sequence(&separate, 1u, 256u, 256u, &sequence) == LIGHT_OK);
    assert(sequence.address == (unsigned char *)kv + 256ull * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN);
    assert(sequence.offset == 256ull * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN);
    const light_runtime_q8kv_sequence original = sequence;
    assert(light_runtime_bind_q8kv_sequence(&separate, 1u, 256u, 512u, &sequence) != LIGHT_OK);
    assert(memcmp(&original, &sequence, sizeof(sequence)) == 0);
    const light_runtime before = separate;
    assert(light_runtime_bind_external_kv(&separate, &external, fixed, external.total_bytes,
                                           kv, sizes.q8_kv_bytes) == LIGHT_ERR_BUSY);
    light_runtime invalid_binding{};
    assert(light_runtime_bind_external_kv(&invalid_binding, &external, fixed, external.total_bytes,
                                           fixed, sizes.q8_kv_bytes) != LIGHT_OK);
    assert(!invalid_binding.bound);
    assert(memcmp(&before, &separate, sizeof(separate)) == 0);
    assert(light_runtime_bind_external_kv(&invalid_binding, &external, fixed, external.total_bytes,
                                           kv, sizes.q8_kv_bytes - 256u) != LIGHT_OK);
    assert(!invalid_binding.bound);
    assert(memcmp(&before, &separate, sizeof(separate)) == 0);
    light_runtime_q8kv_bucket bucket;
    assert(light_runtime_acquire_q8kv_prefill(&separate, 77u, &bucket) == LIGHT_OK);
    assert(bucket.address == kv);
    assert(light_runtime_bind_external_kv(&separate, &external, fixed, external.total_bytes,
                                           kv, sizes.q8_kv_bytes) == LIGHT_ERR_BUSY);
    assert(light_runtime_release_q8kv_prefill(&separate, 77u) == LIGHT_OK);
    light_runtime_row_state_slice recurrent;
    assert(light_runtime_bind_row_state(&separate, 7u, &recurrent) == LIGHT_OK);
    assert(recurrent.address == (unsigned char *)fixed +
        external.region[LIGHT_RUNTIME_REGION_RECURRENT].offset + 7ull * LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES);
    separate.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address = (unsigned char *)kv + 1u;
    assert(light_runtime_kv_capacity_tokens(&separate) == 0u);
  }
  assert(total <= LIGHT_RUNTIME_MAX_ADMISSION_BYTES);
  for (i = 0u; i < LIGHT_RUNTIME_REGION_COUNT; ++i) {
    uint64_t end = plan.region[i].offset + plan.region[i].bytes;
    assert(plan.region[i].bytes != 0ull);
    assert(plan.region[i].offset % LIGHT_RUNTIME_ALIGNMENT == 0ull);
    assert(plan.region[i].alignment == LIGHT_RUNTIME_ALIGNMENT);
    assert(end >= plan.region[i].offset);
    if (i + 1u < LIGHT_RUNTIME_REGION_COUNT)
      assert(end <= plan.region[i + 1u].offset);
  }

  arena = aligned_bytes(256u);
  assert(arena != 0);
  light_runtime_init(&runtime);
  assert(light_runtime_bind(&runtime, &plan, arena, total) == LIGHT_OK);
  assert(light_runtime_bind(&runtime2, &plan, arena, total) == LIGHT_OK);
  for (i = 0u; i < LIGHT_RUNTIME_REGION_COUNT; ++i) {
    assert(runtime.plan.region[i].address == runtime2.plan.region[i].address);
    assert(light_runtime_region_at(&runtime, (light_runtime_region_id)i) != 0);
  }

  for (i = 0u; i < LIGHT_MAX_ROWS; ++i) {
    light_runtime_row_state_slice slice;
    assert(light_runtime_bind_row_state(&runtime, i, &slice) == LIGHT_OK);
    assert(slice.row == i && slice.bytes == LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES);
    assert(slice.stride == LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES);
    assert(slice.address != 0);
    if (i != 0u) {
      light_runtime_row_state_slice prior;
      assert(light_runtime_bind_row_state(&runtime, i - 1u, &prior) == LIGHT_OK);
      assert(slice.offset == prior.offset + prior.bytes);
      assert((uintptr_t)slice.address ==
             (uintptr_t)prior.address + LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES);
      assert(slice.address != prior.address);
    }
  }
  {
    light_runtime_row_state_slice slice = {99u, 0u, 1u, 2u, 3u, (void *)4};
    light_runtime_row_state_slice before = slice;
    assert(light_runtime_bind_row_state(&runtime, LIGHT_MAX_ROWS, &slice) == LIGHT_ERR_ARGUMENT);
    assert(memcmp(&before, &slice, sizeof(slice)) == 0);
  }

  {
    light_runtime_q8kv_bucket bucket;
    light_runtime_q8kv_bucket before;
    assert(light_runtime_bind_q8kv_prefill(&runtime, &bucket) == LIGHT_OK);
    assert(bucket.prefill_rows == 512u && bucket.full_attention_layers == 16u);
    light_runtime_q8kv_sequence sequence{};
    assert(light_runtime_bind_q8kv_sequence(&runtime, 99u, 256u, 32768u,
                                             &sequence) == LIGHT_ERR_STATE);
    assert(light_runtime_bind_q8kv_sequence(&runtime, 99u, 256u, 256u,
                                             &sequence) == LIGHT_OK);
    assert(sequence.request_id == 99u && sequence.base_token == 256u &&
           sequence.context_capacity == 256u &&
           sequence.bytes == 256ull * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN);
    assert(light_runtime_bind_q8kv_sequence(&runtime, 99u, 1u, 256u,
                                             &sequence) == LIGHT_ERR_ARGUMENT);
    assert(bucket.bytes == LIGHT_RUNTIME_Q8KV_PREFILL_BYTES);
    assert(bucket.address == runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address);
    before = bucket;
    assert(light_runtime_acquire_q8kv_prefill(&runtime, 11ull, &bucket) == LIGHT_OK);
    assert(light_runtime_acquire_q8kv_prefill(&runtime, 11ull, &bucket) == LIGHT_OK);
    assert(light_runtime_acquire_q8kv_prefill(&runtime, 22ull, &bucket) == LIGHT_ERR_BUSY);
    assert(memcmp(&before, &bucket, sizeof(bucket)) == 0);
    assert(light_runtime_release_q8kv_prefill(&runtime, 22ull) == LIGHT_ERR_BUSY);
    assert(light_runtime_release_q8kv_prefill(&runtime, 11ull) == LIGHT_OK);
    assert(light_runtime_release_q8kv_prefill(&runtime, 11ull) == LIGHT_ERR_BUSY);
    assert(light_runtime_acquire_q8kv_prefill(&runtime, 22ull, &bucket) == LIGHT_OK);
    assert(light_runtime_release_q8kv_prefill(&runtime, 22ull) == LIGHT_OK);
  }

  {
    light_runtime_sizes bad = sizes;
    bad.weights_bytes = 0ull;
    assert_unchanged_after_small(&plan, &model, inventory_count, &sizes, &bad, LIGHT_ERR_ARGUMENT);
    bad.projection_bytes = LIGHT_RUNTIME_MIN_PROJECTION_BYTES - 1ull;
    assert_unchanged_after_small(&plan, &model, inventory_count, &sizes, &bad, LIGHT_ERR_NOMEM);
    bad.q8_kv_bytes = LIGHT_RUNTIME_Q8KV_PREFILL_BYTES - 1ull;
    assert_unchanged_after_small(&plan, &model, inventory_count, &sizes, &bad, LIGHT_ERR_NOMEM);
    bad.recurrent_bytes = LIGHT_RUNTIME_DELTA_STATE_BYTES - 1ull;
    assert_unchanged_after_small(&plan, &model, inventory_count, &sizes, &bad, LIGHT_ERR_NOMEM);
    bad.weights_bytes = UINT64_MAX;
    assert_unchanged_after_small(&plan, &model, inventory_count, &sizes, &bad, LIGHT_ERR_NOMEM);
  }

  {
    light_model_plan forged = model;
    forged.global_index[LIGHT_GGUF_ROLE_OUTPUT] = -1;
    expect_invalid_model(&forged, inventory_count, &sizes);
    forged = model;
    forged.block[3].tensor_index[(uint32_t)kFull[0]] = -1;
    expect_invalid_model(&forged, inventory_count, &sizes);
    forged = model;
    forged.block[0].tensor_index[(uint32_t)kDelta[0]] = -1;
    expect_invalid_model(&forged, inventory_count, &sizes);
    forged = model;
    forged.mtp_base.tensor_index[(uint32_t)kFull[0]] = -1;
    expect_invalid_model(&forged, inventory_count, &sizes);
    forged = model;
    forged.mtp_index[(uint32_t)kMtp[0]] = -1;
    expect_invalid_model(&forged, inventory_count, &sizes);
    forged = model;
    forged.global_index[LIGHT_GGUF_ROLE_OUTPUT] = (int32_t)inventory_count;
    expect_invalid_model(&forged, inventory_count, &sizes);
    forged = model;
    forged.block[0].tensor_index[(uint32_t)kDelta[0]] = (int32_t)inventory_count;
    expect_invalid_model(&forged, inventory_count, &sizes);
    forged = model;
    forged.mtp_index[(uint32_t)kMtp[0]] = (int32_t)inventory_count;
    expect_invalid_model(&forged, inventory_count, &sizes);
    forged = model;
    forged.block[0].tensor_index[(uint32_t)kDelta[1]] =
        forged.block[0].tensor_index[(uint32_t)kDelta[0]];
    expect_invalid_model(&forged, inventory_count, &sizes);
    forged = model;
    forged.mtp_base.tensor_index[(uint32_t)kFull[1]] =
        forged.mtp_base.tensor_index[(uint32_t)kFull[0]];
    expect_invalid_model(&forged, inventory_count, &sizes);
    forged = model;
    forged.mtp_index[(uint32_t)kMtp[1]] = forged.mtp_index[(uint32_t)kMtp[0]];
    expect_invalid_model(&forged, inventory_count, &sizes);
  }
  {
    light_runtime before = runtime;
    light_runtime_plan forged = plan;
    forged.total_bytes = LIGHT_RUNTIME_MAX_ADMISSION_BYTES + 1ull;
    assert(light_runtime_bind(&runtime, &forged, arena, forged.total_bytes) != LIGHT_OK);
    assert(memcmp(&before, &runtime, sizeof(runtime)) == 0);
    forged = plan;
    forged.region[LIGHT_RUNTIME_REGION_LOGITS].bytes = 0ull;
    assert(light_runtime_bind(&runtime, &forged, arena, total) != LIGHT_OK);
    assert(memcmp(&before, &runtime, sizeof(runtime)) == 0);
    forged = plan;
    forged.sizes.weights_bytes += 1ull;
    assert(light_runtime_bind(&runtime, &forged, arena, total) != LIGHT_OK);
    assert(memcmp(&before, &runtime, sizeof(runtime)) == 0);
    forged = plan;
    forged.region[LIGHT_RUNTIME_REGION_PROFILE].alignment = 128ull;
    assert(light_runtime_bind(&runtime, &forged, arena, total) != LIGHT_OK);
    assert(memcmp(&before, &runtime, sizeof(runtime)) == 0);
    forged = plan;
    forged.region[LIGHT_RUNTIME_REGION_RESIDUAL_PONG].offset =
        forged.region[LIGHT_RUNTIME_REGION_RESIDUAL_PING].offset;
    assert(light_runtime_bind(&runtime, &forged, arena, total) != LIGHT_OK);
    assert(memcmp(&before, &runtime, sizeof(runtime)) == 0);
  }
  {
    light_runtime before = runtime;
    light_runtime_q8kv_bucket bucket = {1u, 2u, 3u, 4u, (void *)5};
    light_runtime_q8kv_bucket bucket_before = bucket;
    runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address = (void *)1;
    assert(light_runtime_bind_q8kv_prefill(&runtime, &bucket) == LIGHT_ERR_STATE);
    assert(memcmp(&bucket_before, &bucket, sizeof(bucket)) == 0);
    runtime = before;
    runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].offset += 1ull;
    assert(light_runtime_region_at(&runtime, LIGHT_RUNTIME_REGION_Q8_KV) == 0);
    runtime = before;
  }
  {
    std::atomic<int> ready(0);
    std::atomic<int> attempted(0);
    std::atomic<int> finish(0);
    light_status result[2] = {LIGHT_ERR_STATE, LIGHT_ERR_STATE};
    std::thread workers[2];
    for (i = 0u; i < 2u; ++i) {
      workers[i] = std::thread([&runtime, &ready, &attempted, &finish,
                                &result, i]() {
        light_runtime_q8kv_bucket bucket;
        uint64_t owner = (uint64_t)i + 101ull;
        ready.fetch_add(1, std::memory_order_release);
        while (ready.load(std::memory_order_acquire) != 2) {}
        result[i] = light_runtime_acquire_q8kv_prefill(&runtime, owner, &bucket);
        attempted.fetch_add(1, std::memory_order_release);
        while (attempted.load(std::memory_order_acquire) != 2 ||
               finish.load(std::memory_order_acquire) == 0) {}
        if (result[i] == LIGHT_OK)
          assert(light_runtime_release_q8kv_prefill(&runtime, owner) == LIGHT_OK);
      });
    }
    while (attempted.load(std::memory_order_acquire) != 2) {}
    finish.store(1, std::memory_order_release);
    workers[0].join();
    workers[1].join();
    assert((result[0] == LIGHT_OK && result[1] == LIGHT_ERR_BUSY) ||
           (result[1] == LIGHT_OK && result[0] == LIGHT_ERR_BUSY));
  }
  light_runtime_reset(&runtime);
  assert(light_runtime_region_at(&runtime, LIGHT_RUNTIME_REGION_WEIGHTS) == 0);
  free_aligned(arena);
  return 0;
}
