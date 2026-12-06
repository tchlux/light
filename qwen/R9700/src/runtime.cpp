#include "light_runtime.h"

#include <limits.h>
#include <stdint.h>
#include <string.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

static const uint64_t kResidualBytes =
    LIGHT_RUNTIME_PREFILL_ROWS * LIGHT_RUNTIME_HIDDEN * 4ull;
static const uint64_t kNormBytes =
    LIGHT_RUNTIME_PREFILL_ROWS * LIGHT_RUNTIME_HIDDEN * 2ull;
static const light_gguf_role kFullRoles[] = {
    LIGHT_GGUF_ROLE_ATTN_NORM, LIGHT_GGUF_ROLE_ATTN_POST_NORM,
    LIGHT_GGUF_ROLE_ATTN_Q, LIGHT_GGUF_ROLE_ATTN_K, LIGHT_GGUF_ROLE_ATTN_V,
    LIGHT_GGUF_ROLE_ATTN_O, LIGHT_GGUF_ROLE_ATTN_Q_NORM,
    LIGHT_GGUF_ROLE_ATTN_K_NORM, LIGHT_GGUF_ROLE_FFN_GATE,
    LIGHT_GGUF_ROLE_FFN_UP, LIGHT_GGUF_ROLE_FFN_DOWN};
static const light_gguf_role kDeltaRoles[] = {
    LIGHT_GGUF_ROLE_ATTN_NORM, LIGHT_GGUF_ROLE_ATTN_POST_NORM,
    LIGHT_GGUF_ROLE_ATTN_QKV, LIGHT_GGUF_ROLE_ATTN_GATE,
    LIGHT_GGUF_ROLE_SSM_CONV, LIGHT_GGUF_ROLE_SSM_A,
    LIGHT_GGUF_ROLE_SSM_ALPHA, LIGHT_GGUF_ROLE_SSM_BETA,
    LIGHT_GGUF_ROLE_SSM_DT_BIAS, LIGHT_GGUF_ROLE_SSM_NORM,
    LIGHT_GGUF_ROLE_SSM_OUT, LIGHT_GGUF_ROLE_FFN_GATE,
    LIGHT_GGUF_ROLE_FFN_UP, LIGHT_GGUF_ROLE_FFN_DOWN};
static const light_gguf_role kMtpRoles[] = {
    LIGHT_GGUF_ROLE_MTP_EH_PROJ, LIGHT_GGUF_ROLE_MTP_ENORM,
    LIGHT_GGUF_ROLE_MTP_HNORM, LIGHT_GGUF_ROLE_MTP_SHARED_HEAD_NORM};
#define LIGHT_RUNTIME_MAX_REQUIRED_REFS 1024u

static int lock_try(volatile uint32_t *lock) {
#if defined(_MSC_VER)
  return _InterlockedCompareExchange((volatile long *)lock, 1l, 0l) == 0l;
#else
  return __sync_bool_compare_and_swap(lock, 0u, 1u);
#endif
}

static void lock_release(volatile uint32_t *lock) {
#if defined(_MSC_VER)
  (void)_InterlockedExchange((volatile long *)lock, 0l);
#else
  __sync_lock_release(lock);
#endif
}

static void lock_wait(volatile uint32_t *lock) {
  while (!lock_try(lock)) {
#if defined(_MSC_VER)
    _mm_pause();
#endif
  }
}
static int is_power_of_two(uint64_t value) {
  return value != 0ull && (value & (value - 1ull)) == 0ull;
}

static light_status add_u64(uint64_t a, uint64_t b, uint64_t *out) {
  if (!out || a > UINT64_MAX - b) return LIGHT_ERR_NOMEM;
  *out = a + b;
  return LIGHT_OK;
}

static light_status mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
  if (!out || (a != 0ull && b > UINT64_MAX / a)) return LIGHT_ERR_NOMEM;
  *out = a * b;
  return LIGHT_OK;
}

static light_status align_u64(uint64_t value, uint64_t alignment, uint64_t *out) {
  uint64_t mask;
  if (!out || !is_power_of_two(alignment)) return LIGHT_ERR_ARGUMENT;
  mask = alignment - 1ull;
  if (value > UINT64_MAX - mask) return LIGHT_ERR_NOMEM;
  *out = (value + mask) & ~mask;
  return LIGHT_OK;
}

static int32_t block_index_for_role(const light_model_block *block,
                                    light_gguf_role role) {
  int32_t value = (int32_t)role;
  uint32_t role_index;
  if (!block || value < 0 || value >= (int32_t)LIGHT_GGUF_ROLE_COUNT) return -1;
  role_index = (uint32_t)value;
  return block->tensor_index[role_index];
}

static int32_t global_index_for_role(const light_model_plan *plan,
                                     light_gguf_role role) {
  int32_t value = (int32_t)role;
  uint32_t role_index;
  if (!plan || value < 0 || value >= (int32_t)LIGHT_GGUF_ROLE_COUNT) return -1;
  role_index = (uint32_t)value;
  return plan->global_index[role_index];
}
struct reference_set {
  static constexpr uint32_t slots = LIGHT_RUNTIME_MAX_REQUIRED_REFS * 2u;
  uint32_t entries[slots]{};
  uint32_t count = 0;

  bool add(int32_t index, uint64_t inventory_count) {
    if (index < 0 || uint64_t(index) >= inventory_count ||
        count >= LIGHT_RUNTIME_MAX_REQUIRED_REFS) return false;
    // Consecutive tensor IDs occupy distinct slots. Store the complete ID
    // plus one so colliding sparse IDs stay distinct and zero marks an empty slot.
    const uint32_t key = uint32_t(index) + 1u;
    uint32_t slot = uint32_t(index) % slots;
    while (entries[slot]) {
      if (entries[slot] == key) return false;
      slot = (slot + 1u) % slots;
    }
    entries[slot] = key;
    ++count;
    return true;
  }
};

static int check_roles(const light_model_block *block,
                       const light_gguf_role *roles, uint32_t role_count,
                       uint64_t inventory_count,
                       reference_set &seen) {
  uint32_t i;
  for (i = 0u; i < role_count; ++i)
    if (!seen.add(block_index_for_role(block, roles[i]), inventory_count))
      return 0;
  return 1;
}

static int check_plan_indices(const light_model_plan *plan,
                              const light_gguf_role *roles, uint32_t role_count,
                              uint64_t inventory_count,
                              reference_set &seen) {
  uint32_t i;
  for (i = 0u; i < role_count; ++i) {
    int32_t role_value = (int32_t)roles[i];
    uint32_t role_index;
    int32_t index;
    if (role_value < 0 || role_value >= (int32_t)LIGHT_GGUF_ROLE_COUNT) return 0;
    role_index = (uint32_t)role_value;
    index = plan->mtp_index[role_index];
    if (!seen.add(index, inventory_count)) return 0;
  }
  return 1;
}
static int role_allowed(const light_gguf_role *roles, uint32_t count,
                        uint32_t role_index) {
  uint32_t i;
  for (i = 0u; i < count; ++i)
    if ((uint32_t)roles[i] == role_index) return 1;
  return 0;
}

static int exact_block_roles(const light_model_block *block,
                             const light_gguf_role *roles, uint32_t count) {
  uint32_t i;
  if (!block) return 0;
  for (i = 0u; i < (uint32_t)LIGHT_GGUF_ROLE_COUNT; ++i)
    if (block->tensor_index[i] >= 0 && !role_allowed(roles, count, i)) return 0;
  return 1;
}

static int exact_global_roles(const light_model_plan *plan) {
  uint32_t i;
  if (!plan) return 0;
  for (i = 0u; i < (uint32_t)LIGHT_GGUF_ROLE_COUNT; ++i) {
    int allowed = i == (uint32_t)LIGHT_GGUF_ROLE_TOKEN_EMBEDDING ||
                  i == (uint32_t)LIGHT_GGUF_ROLE_OUTPUT ||
                  i == (uint32_t)LIGHT_GGUF_ROLE_OUTPUT_NORM;
    if (plan->global_index[i] >= 0 && !allowed) return 0;
  }
  return 1;
}

static int exact_mtp_roles(const light_model_plan *plan) {
  uint32_t i;
  if (!plan) return 0;
  for (i = 0u; i < (uint32_t)LIGHT_GGUF_ROLE_COUNT; ++i)
    if (plan->mtp_index[i] >= 0 &&
        !role_allowed(kMtpRoles,
                      (uint32_t)(sizeof(kMtpRoles) / sizeof(kMtpRoles[0])), i))
      return 0;
  return 1;
}
static int valid_model_plan(const light_model_plan *model_plan,
                            uint64_t inventory_count) {
  reference_set seen;
  uint32_t i;
  if (!model_plan || inventory_count == 0ull ||
      model_plan->transformer_blocks != 64u || model_plan->mtp_blocks != 1u ||
      model_plan->mtp_base.layer != 64u ||
      model_plan->mtp_base.kind != LIGHT_MODEL_BLOCK_FULL_ATTN)
    return 0;
  if (!exact_global_roles(model_plan) || !exact_mtp_roles(model_plan) ||
      !exact_block_roles(&model_plan->mtp_base, kFullRoles,
                         (uint32_t)(sizeof(kFullRoles) / sizeof(kFullRoles[0]))) ||
      !seen.add(global_index_for_role(model_plan, LIGHT_GGUF_ROLE_TOKEN_EMBEDDING), inventory_count) ||
      !seen.add(global_index_for_role(model_plan, LIGHT_GGUF_ROLE_OUTPUT), inventory_count) ||
      !seen.add(global_index_for_role(model_plan, LIGHT_GGUF_ROLE_OUTPUT_NORM), inventory_count) ||
      !check_roles(&model_plan->mtp_base, kFullRoles,
                   (uint32_t)(sizeof(kFullRoles) / sizeof(kFullRoles[0])),
                   inventory_count, seen) ||
      !check_plan_indices(model_plan, kMtpRoles,
                          (uint32_t)(sizeof(kMtpRoles) / sizeof(kMtpRoles[0])),
                          inventory_count, seen))
    return 0;
  for (i = 0u; i < 64u; ++i) {
    light_model_block_kind expected = (i >= 3u && (i - 3u) % 4u == 0u)
                                          ? LIGHT_MODEL_BLOCK_FULL_ATTN
                                          : LIGHT_MODEL_BLOCK_DELTANET;
    const light_gguf_role *roles = expected == LIGHT_MODEL_BLOCK_FULL_ATTN
                                        ? kFullRoles
                                        : kDeltaRoles;
    uint32_t role_count = expected == LIGHT_MODEL_BLOCK_FULL_ATTN
                              ? (uint32_t)(sizeof(kFullRoles) / sizeof(kFullRoles[0]))
                              : (uint32_t)(sizeof(kDeltaRoles) / sizeof(kDeltaRoles[0]));
    if (model_plan->block[i].layer != i || model_plan->block[i].kind != expected ||
        !exact_block_roles(&model_plan->block[i], roles, role_count) ||
        !check_roles(&model_plan->block[i], roles, role_count, inventory_count, seen))
      return 0;
  }
  return 1;
}
static int region_index(light_runtime_region_id id, uint32_t *index) {
  int32_t value = (int32_t)id;
  if (!index || value < 0 || value >= (int32_t)LIGHT_RUNTIME_REGION_COUNT)
    return 0;
  *index = (uint32_t)value;
  return 1;
}
static uint64_t region_expected_bytes(light_runtime_region_id id,
                                      const light_runtime_sizes *sizes) {
  switch (id) {
    case LIGHT_RUNTIME_REGION_WEIGHTS: return sizes->weights_bytes;
    case LIGHT_RUNTIME_REGION_RESIDUAL_PING: return kResidualBytes;
    case LIGHT_RUNTIME_REGION_RESIDUAL_PONG: return kResidualBytes;
    case LIGHT_RUNTIME_REGION_NORM_F16: return kNormBytes;
    case LIGHT_RUNTIME_REGION_PROJECTION: return sizes->projection_bytes;
    case LIGHT_RUNTIME_REGION_Q8_KV: return sizes->q8_kv_bytes;
    case LIGHT_RUNTIME_REGION_RECURRENT: return sizes->recurrent_bytes;
    case LIGHT_RUNTIME_REGION_LOGITS: return sizes->logits_bytes;
    case LIGHT_RUNTIME_REGION_PROFILE: return sizes->profiler_bytes;
    default: return 0ull;
  }
}

static light_status validate_plan(const light_runtime_plan *plan) {
  uint64_t previous_end = 0ull;
  uint32_t id;
  if (!plan || plan->abi_version != LIGHT_RUNTIME_ABI_VERSION ||
      (plan->reserved & ~LIGHT_RUNTIME_PLAN_EXTERNAL_KV) ||
      !valid_model_plan(&plan->model_plan, plan->inventory_tensor_count))
    return LIGHT_ERR_ARGUMENT;
  if (plan->total_bytes > LIGHT_RUNTIME_MAX_ADMISSION_BYTES) return LIGHT_ERR_NOMEM;
  if (plan->sizes.q8_kv_bytes > LIGHT_RUNTIME_Q8KV_BYTES ||
      plan->sizes.q8_kv_bytes % (256ull * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN))
    return LIGHT_ERR_ARGUMENT;
  if ((plan->reserved & LIGHT_RUNTIME_PLAN_EXTERNAL_KV) &&
      plan->sizes.q8_kv_bytes > LIGHT_RUNTIME_MAX_ADMISSION_BYTES - plan->total_bytes)
    return LIGHT_ERR_NOMEM;
  if (plan->sizes.weights_bytes == 0ull) return LIGHT_ERR_ARGUMENT;
  if (plan->sizes.projection_bytes < LIGHT_RUNTIME_MIN_PROJECTION_BYTES ||
      plan->sizes.q8_kv_bytes < LIGHT_RUNTIME_Q8KV_PREFILL_BYTES ||
      plan->sizes.recurrent_bytes < LIGHT_RUNTIME_DELTA_STATE_BYTES ||
      plan->sizes.logits_bytes < LIGHT_RUNTIME_MIN_LOGITS_BYTES ||
      plan->sizes.profiler_bytes < LIGHT_RUNTIME_MIN_PROFILER_BYTES)
    return LIGHT_ERR_NOMEM;
  if (plan->region[0].offset != 0ull) return LIGHT_ERR_ARGUMENT;
  for (id = 0u; id < LIGHT_RUNTIME_REGION_COUNT; ++id) {
    uint64_t expected = region_expected_bytes((light_runtime_region_id)id,
                                               &plan->sizes);
    uint64_t end;
    if (id == LIGHT_RUNTIME_REGION_Q8_KV && (plan->reserved & LIGHT_RUNTIME_PLAN_EXTERNAL_KV)) {
      if (plan->region[id].offset || plan->region[id].bytes != expected ||
          plan->region[id].alignment != LIGHT_RUNTIME_ALIGNMENT) return LIGHT_ERR_ARGUMENT;
      continue;
    }
    if (expected == 0ull || plan->region[id].bytes != expected ||
        plan->region[id].alignment != LIGHT_RUNTIME_ALIGNMENT ||
        (plan->region[id].offset & (LIGHT_RUNTIME_ALIGNMENT - 1ull)) != 0ull ||
        plan->region[id].offset < previous_end ||
        add_u64(plan->region[id].offset, plan->region[id].bytes, &end) != LIGHT_OK)
      return LIGHT_ERR_ARGUMENT;
    previous_end = end;
  }
  return previous_end == plan->total_bytes ? LIGHT_OK : LIGHT_ERR_ARGUMENT;
}

static light_status checked_address(const light_runtime *runtime, uint64_t offset,
                                    uint64_t bytes, void **address) {
  uintptr_t base;
  uintptr_t result;
  uint64_t end;
  if (!runtime || !address || !runtime->arena_base || offset > UINTPTR_MAX ||
      bytes > UINTPTR_MAX || add_u64(offset, bytes, &end) != LIGHT_OK ||
      end > runtime->arena_bytes) return LIGHT_ERR_ARGUMENT;
  base = (uintptr_t)runtime->arena_base;
  if (base > UINTPTR_MAX - (uintptr_t)offset) return LIGHT_ERR_ARGUMENT;
  result = base + (uintptr_t)offset;
  if (result > UINTPTR_MAX - (uintptr_t)bytes) return LIGHT_ERR_ARGUMENT;
  *address = (void *)result;
  return LIGHT_OK;
}
static light_status validate_bound(const light_runtime *runtime) {
  uint32_t id;
  light_status status;
  if (!runtime || !runtime->bound || !runtime->arena_base) return LIGHT_ERR_STATE;
  status = validate_plan(&runtime->plan);
  if (status != LIGHT_OK) return status;
  if (runtime->arena_bytes < runtime->plan.total_bytes) return LIGHT_ERR_NOMEM;
  if (((uintptr_t)runtime->arena_base & (LIGHT_RUNTIME_ALIGNMENT - 1ull)) != 0ull)
    return LIGHT_ERR_ARGUMENT;
  for (id = 0u; id < LIGHT_RUNTIME_REGION_COUNT; ++id) {
    void *address = 0;
    if (id == LIGHT_RUNTIME_REGION_Q8_KV && (runtime->plan.reserved & LIGHT_RUNTIME_PLAN_EXTERNAL_KV)) {
      const light_runtime_region *kv = &runtime->plan.region[id];
      const uintptr_t base = (uintptr_t)kv->address;
      if (kv->address != runtime->external_kv_base || kv->bytes != runtime->external_kv_bytes ||
          !base || (base & (LIGHT_RUNTIME_ALIGNMENT - 1ull)) ||
          kv->bytes > UINTPTR_MAX - base) return LIGHT_ERR_STATE;
      const uintptr_t fixed = (uintptr_t)runtime->arena_base;
      if (fixed > UINTPTR_MAX - runtime->arena_bytes ||
          (base < fixed + runtime->arena_bytes && fixed < base + kv->bytes))
        return LIGHT_ERR_STATE;
      continue;
    }
    status = checked_address(runtime, runtime->plan.region[id].offset,
                             runtime->plan.region[id].bytes, &address);
    if (status != LIGHT_OK || address != runtime->plan.region[id].address)
      return LIGHT_ERR_STATE;
  }
  return LIGHT_OK;
}

extern "C" void light_runtime_sizes_default(light_runtime_sizes *sizes) {
  if (!sizes) return;
  memset(sizes, 0, sizeof(*sizes));
  sizes->projection_bytes = LIGHT_RUNTIME_MIN_PROJECTION_BYTES;
  sizes->q8_kv_bytes = LIGHT_RUNTIME_Q8KV_BYTES;
  sizes->recurrent_bytes = LIGHT_RUNTIME_DELTA_STATE_BYTES;
  sizes->logits_bytes = LIGHT_RUNTIME_MIN_LOGITS_BYTES;
  sizes->profiler_bytes = LIGHT_RUNTIME_MIN_PROFILER_BYTES;
}

extern "C" void light_runtime_init(light_runtime *runtime) {
  if (runtime) memset(runtime, 0, sizeof(*runtime));
}

extern "C" void light_runtime_reset(light_runtime *runtime) {
  if (runtime) memset(runtime, 0, sizeof(*runtime));
}

static light_status compile_plan(
    light_runtime_plan *out, const light_model_plan *model_plan,
    uint64_t inventory_tensor_count, const light_runtime_sizes *sizes, uint32_t flags) {
  light_runtime_plan next;
  uint64_t cursor = 0ull;
  uint64_t end = 0ull;
  uint32_t id;
  if (!out || !sizes || !valid_model_plan(model_plan, inventory_tensor_count))
    return LIGHT_ERR_ARGUMENT;
  if (sizes->weights_bytes == 0ull) return LIGHT_ERR_ARGUMENT;
  if (sizes->projection_bytes < LIGHT_RUNTIME_MIN_PROJECTION_BYTES ||
      sizes->q8_kv_bytes < LIGHT_RUNTIME_Q8KV_PREFILL_BYTES ||
      sizes->recurrent_bytes < LIGHT_RUNTIME_DELTA_STATE_BYTES ||
      sizes->logits_bytes < LIGHT_RUNTIME_MIN_LOGITS_BYTES ||
      sizes->profiler_bytes < LIGHT_RUNTIME_MIN_PROFILER_BYTES)
    return LIGHT_ERR_NOMEM;
  memset(&next, 0, sizeof(next));
  next.abi_version = LIGHT_RUNTIME_ABI_VERSION;
  next.reserved = flags;
  next.inventory_tensor_count = inventory_tensor_count;
  next.model_plan = *model_plan;
  next.sizes = *sizes;
  for (id = 0u; id < LIGHT_RUNTIME_REGION_COUNT; ++id) {
    light_runtime_region *region = &next.region[id];
    light_status status = align_u64(cursor, LIGHT_RUNTIME_ALIGNMENT, &cursor);
    if (status != LIGHT_OK) return status;
    region->offset = cursor;
    region->bytes = region_expected_bytes((light_runtime_region_id)id, sizes);
    region->alignment = LIGHT_RUNTIME_ALIGNMENT;
    if (id == LIGHT_RUNTIME_REGION_Q8_KV && (flags & LIGHT_RUNTIME_PLAN_EXTERNAL_KV)) {
      region->offset = 0;
      continue;
    }
    status = add_u64(cursor, region->bytes, &end);
    if (status != LIGHT_OK) return status;
    cursor = end;
  }
  if (cursor > LIGHT_RUNTIME_MAX_ADMISSION_BYTES) return LIGHT_ERR_NOMEM;
  next.total_bytes = cursor;
  const light_status valid = validate_plan(&next);
  if (valid != LIGHT_OK) return valid;
  *out = next;
  return LIGHT_OK;
}
extern "C" light_status light_runtime_plan_compile(light_runtime_plan *out,
    const light_model_plan *plan, uint64_t count, const light_runtime_sizes *sizes) {
  return compile_plan(out, plan, count, sizes, 0u);
}
extern "C" light_status light_runtime_plan_compile_external_kv(light_runtime_plan *out,
    const light_model_plan *plan, uint64_t count, const light_runtime_sizes *sizes) {
  return compile_plan(out, plan, count, sizes, LIGHT_RUNTIME_PLAN_EXTERNAL_KV);
}

extern "C" light_status light_runtime_reserve(
    const light_runtime_plan *plan, light_runtime_region_id id,
    uint64_t *offset, uint64_t *bytes) {
  light_status status;
  uint32_t region;
  if (!plan || !offset || !bytes || !region_index(id, &region))
    return LIGHT_ERR_ARGUMENT;
  status = validate_plan(plan);
  if (status != LIGHT_OK) return status;
  *offset = plan->region[region].offset;
  *bytes = plan->region[region].bytes;
  return LIGHT_OK;
}
extern "C" light_status light_runtime_bind(
    light_runtime *runtime, const light_runtime_plan *plan, void *arena_base,
    uint64_t arena_bytes) {
  light_runtime next;
  uint32_t id;
  light_status status;
  if (!runtime || !plan || !arena_base) return LIGHT_ERR_ARGUMENT;
  if (plan->reserved & LIGHT_RUNTIME_PLAN_EXTERNAL_KV) return LIGHT_ERR_ARGUMENT;
  status = validate_plan(plan);
  if (status != LIGHT_OK) return status;
  if (arena_bytes < plan->total_bytes) return LIGHT_ERR_NOMEM;
  if (((uintptr_t)arena_base & (LIGHT_RUNTIME_ALIGNMENT - 1ull)) != 0ull)
    return LIGHT_ERR_ARGUMENT;
  memset(&next, 0, sizeof(next));
  next.plan = *plan;
  next.arena_base = arena_base;
  next.arena_bytes = arena_bytes;
  next.bound = 1u;
  for (id = 0u; id < LIGHT_RUNTIME_REGION_COUNT; ++id) {
    status = checked_address(&next, next.plan.region[id].offset,
                             next.plan.region[id].bytes,
                             &next.plan.region[id].address);
    if (status != LIGHT_OK) return status;
  }
  *runtime = next;
  return LIGHT_OK;
}

extern "C" light_status light_runtime_bind_external_kv(light_runtime *runtime,
    const light_runtime_plan *plan, void *arena_base, uint64_t arena_bytes,
    void *kv_base, uint64_t kv_bytes) {
  if (!runtime || !plan || !arena_base || !kv_base ||
      plan->reserved != LIGHT_RUNTIME_PLAN_EXTERNAL_KV || kv_bytes != plan->sizes.q8_kv_bytes)
    return LIGHT_ERR_ARGUMENT;
  if (runtime->bound || runtime->q8_lock || runtime->q8_owner_token) return LIGHT_ERR_BUSY;
  light_status status = validate_plan(plan);
  if (status != LIGHT_OK) return status;
  light_runtime next{};
  next.plan = *plan; next.arena_base = arena_base; next.arena_bytes = arena_bytes; next.bound = 1u;
  next.external_kv_base = kv_base; next.external_kv_bytes = kv_bytes;
  for (uint32_t id = 0; id < LIGHT_RUNTIME_REGION_COUNT; ++id) {
    if (id == LIGHT_RUNTIME_REGION_Q8_KV) { next.plan.region[id].address = kv_base; continue; }
    status = checked_address(&next, next.plan.region[id].offset, next.plan.region[id].bytes,
                             &next.plan.region[id].address);
    if (status != LIGHT_OK) return status;
  }
  status = validate_bound(&next);
  if (status != LIGHT_OK) return status;
  *runtime = next;
  return LIGHT_OK;
}
extern "C" uint32_t light_runtime_kv_capacity_tokens(const light_runtime *runtime) {
  if (validate_bound(runtime) != LIGHT_OK) return 0u;
  return (uint32_t)(runtime->plan.sizes.q8_kv_bytes / LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN);
}
static light_status kv_address(const light_runtime *runtime, uint64_t offset,
                               uint64_t bytes, void **address) {
  const light_runtime_region *kv = &runtime->plan.region[LIGHT_RUNTIME_REGION_Q8_KV];
  if (offset < kv->offset || offset - kv->offset > kv->bytes ||
      bytes > kv->bytes - (offset - kv->offset)) return LIGHT_ERR_STATE;
  *address = (unsigned char *)kv->address + (offset - kv->offset);
  return LIGHT_OK;
}

extern "C" light_status light_runtime_bind_row_state(
    const light_runtime *runtime, uint32_t row,
    light_runtime_row_state_slice *slice) {
  const light_runtime_region *region;
  uint64_t region_end;
  uint64_t row_offset;
  uint64_t offset;
  uint64_t end;
  void *address;
  if (!slice || row >= LIGHT_MAX_ROWS) return LIGHT_ERR_ARGUMENT;
  if (validate_bound(runtime) != LIGHT_OK) return LIGHT_ERR_STATE;
  region = &runtime->plan.region[LIGHT_RUNTIME_REGION_RECURRENT];
  if (mul_u64((uint64_t)row, LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES, &row_offset) != LIGHT_OK ||
      add_u64(row_offset, LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES, &end) != LIGHT_OK ||
      end > region->bytes || add_u64(region->offset, row_offset, &offset) != LIGHT_OK ||
      add_u64(offset, LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES, &end) != LIGHT_OK)
    return LIGHT_ERR_STATE;
  if (add_u64(region->offset, region->bytes, &region_end) != LIGHT_OK ||
      end > region_end ||
      checked_address(runtime, offset, LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES,
                      &address) != LIGHT_OK)
    return LIGHT_ERR_STATE;
  memset(slice, 0, sizeof(*slice));
  slice->row = row;
  slice->offset = offset;
  slice->bytes = LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES;
  slice->stride = LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES;
  slice->address = address;
  return LIGHT_OK;
}

extern "C" light_status light_runtime_bind_q8kv_prefill(
    const light_runtime *runtime, light_runtime_q8kv_bucket *bucket) {
  const light_runtime_region *region;
  uint64_t end;
  uint64_t region_end;
  void *address;
  if (!bucket || validate_bound(runtime) != LIGHT_OK) return LIGHT_ERR_STATE;
  region = &runtime->plan.region[LIGHT_RUNTIME_REGION_Q8_KV];
  if (add_u64(region->offset, LIGHT_RUNTIME_Q8KV_PREFILL_BYTES, &end) != LIGHT_OK ||
      add_u64(region->offset, region->bytes, &region_end) != LIGHT_OK ||
      end > region_end ||
      kv_address(runtime, region->offset, LIGHT_RUNTIME_Q8KV_PREFILL_BYTES,
                      &address) != LIGHT_OK)
    return LIGHT_ERR_STATE;
  memset(bucket, 0, sizeof(*bucket));
  bucket->prefill_rows = (uint32_t)LIGHT_RUNTIME_PREFILL_ROWS;
  bucket->full_attention_layers = (uint32_t)LIGHT_RUNTIME_FULL_ATTENTION_LAYERS;
  bucket->offset = region->offset;
  bucket->bytes = LIGHT_RUNTIME_Q8KV_PREFILL_BYTES;
  bucket->address = address;
  return LIGHT_OK;
}
extern "C" light_status light_runtime_bind_q8kv_row(
    const light_runtime *runtime, uint32_t row,
    light_runtime_q8kv_row_slice *slice) {
  const light_runtime_region *region;
  uint64_t row_offset, offset, end, region_end;
  void *address;
  if (!slice || row >= LIGHT_MAX_ROWS) return LIGHT_ERR_ARGUMENT;
  if (validate_bound(runtime) != LIGHT_OK) return LIGHT_ERR_STATE;
  region = &runtime->plan.region[LIGHT_RUNTIME_REGION_Q8_KV];
  if (mul_u64((uint64_t)row, LIGHT_RUNTIME_Q8KV_ROW_BYTES, &row_offset) != LIGHT_OK ||
      add_u64(region->offset, row_offset, &offset) != LIGHT_OK ||
      add_u64(offset, LIGHT_RUNTIME_Q8KV_ROW_BYTES, &end) != LIGHT_OK ||
      add_u64(region->offset, region->bytes, &region_end) != LIGHT_OK ||
      end > region_end ||
      kv_address(runtime, offset, LIGHT_RUNTIME_Q8KV_ROW_BYTES, &address) != LIGHT_OK)
    return LIGHT_ERR_STATE;
  memset(slice, 0, sizeof(*slice));
  slice->row = row;
  slice->context_capacity = (uint32_t)LIGHT_RUNTIME_CONTEXT_CAPACITY;
  slice->full_attention_layers = (uint32_t)LIGHT_RUNTIME_FULL_ATTENTION_LAYERS;
  slice->offset = offset;
  slice->bytes = LIGHT_RUNTIME_Q8KV_ROW_BYTES;
  slice->stride = LIGHT_RUNTIME_Q8KV_ROW_BYTES;
  slice->address = address;
  return LIGHT_OK;
}
extern "C" light_status light_runtime_bind_q8kv_sequence(
    const light_runtime *runtime, uint64_t request_id, uint32_t base_token,
    uint32_t capacity_tokens, light_runtime_q8kv_sequence *sequence) {
  const light_runtime_region *region;
  uint64_t token_end, byte_offset, bytes, offset, end, region_end;
  void *address;
  if (!sequence || !request_id || !capacity_tokens ||
      (base_token % 256u) || (capacity_tokens % 256u))
    return LIGHT_ERR_ARGUMENT;
  if (validate_bound(runtime) != LIGHT_OK) return LIGHT_ERR_STATE;
  region = &runtime->plan.region[LIGHT_RUNTIME_REGION_Q8_KV];
  if (add_u64(base_token, capacity_tokens, &token_end) != LIGHT_OK ||
      token_end > LIGHT_RUNTIME_KV_ARENA_TOKENS ||
      mul_u64(base_token, LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN, &byte_offset) != LIGHT_OK ||
      mul_u64(capacity_tokens, LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN, &bytes) != LIGHT_OK ||
      add_u64(region->offset, byte_offset, &offset) != LIGHT_OK ||
      add_u64(offset, bytes, &end) != LIGHT_OK ||
      add_u64(region->offset, region->bytes, &region_end) != LIGHT_OK ||
      end > region_end || kv_address(runtime, offset, bytes, &address) != LIGHT_OK)
    return LIGHT_ERR_STATE;
  memset(sequence, 0, sizeof(*sequence));
  sequence->request_id = request_id;
  sequence->base_token = base_token;
  sequence->context_capacity = capacity_tokens;
  sequence->full_attention_layers = (uint32_t)LIGHT_RUNTIME_FULL_ATTENTION_LAYERS;
  sequence->offset = offset; sequence->bytes = bytes; sequence->address = address;
  return LIGHT_OK;
}
extern "C" light_status light_runtime_acquire_q8kv_prefill(
    light_runtime *runtime, uint64_t owner_token,
    light_runtime_q8kv_bucket *bucket) {
  light_runtime_q8kv_bucket next_bucket;
  light_status status;
  if (!runtime || owner_token == 0ull || !bucket) return LIGHT_ERR_ARGUMENT;
  if (validate_bound(runtime) != LIGHT_OK) return LIGHT_ERR_STATE;
  lock_wait(&runtime->q8_lock);
  if (runtime->q8_owner_token != 0ull &&
      runtime->q8_owner_token != owner_token) {
    lock_release(&runtime->q8_lock);
    return LIGHT_ERR_BUSY;
  }
  status = light_runtime_bind_q8kv_prefill(runtime, &next_bucket);
  if (status == LIGHT_OK) {
    runtime->q8_owner_token = owner_token;
    *bucket = next_bucket;
  }
  lock_release(&runtime->q8_lock);
  return status;
}
extern "C" light_status light_runtime_release_q8kv_prefill(
    light_runtime *runtime, uint64_t owner_token) {
  if (!runtime || owner_token == 0ull) return LIGHT_ERR_ARGUMENT;
  if (validate_bound(runtime) != LIGHT_OK) return LIGHT_ERR_STATE;
  lock_wait(&runtime->q8_lock);
  if (runtime->q8_owner_token == 0ull ||
      runtime->q8_owner_token != owner_token) {
    lock_release(&runtime->q8_lock);
    return LIGHT_ERR_BUSY;
  }
  runtime->q8_owner_token = 0ull;
  lock_release(&runtime->q8_lock);
  return LIGHT_OK;
}
extern "C" const light_runtime_region *light_runtime_region_at(
    const light_runtime *runtime, light_runtime_region_id id) {
  uint32_t region;
  if (!runtime || !region_index(id, &region) || validate_bound(runtime) != LIGHT_OK)
    return 0;
  return &runtime->plan.region[region];
}
