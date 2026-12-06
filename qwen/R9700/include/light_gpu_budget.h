#ifndef LIGHT_GPU_BUDGET_H
#define LIGHT_GPU_BUDGET_H

#include "light.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LIGHT_GPU_KV_TOKEN_CEILING 200704ull
#define LIGHT_GPU_KV_TOKEN_GRANULARITY 256ull
#define LIGHT_GPU_KV_HEADROOM_DEFAULT (1024ull * 1024ull * 1024ull)

/* Copy luid and luidDeviceNodeMask from the selected HIP device properties.
 * No adapter ordinal, name, or "first GPU" fallback is permitted. */
typedef struct light_gpu_identity {
    unsigned char luid[8];
    uint32_t node_mask;
    uint32_t valid;
} light_gpu_identity;

/* The native layer supplies the result of hipMemGetInfo on that same device. */
typedef struct light_gpu_hip_memory {
    uint64_t free_bytes;
    uint64_t total_bytes;
    int32_t error;
    uint32_t valid;
} light_gpu_hip_memory;

typedef struct light_gpu_budget {
    uint64_t local_budget_bytes;
    uint64_t local_usage_bytes;
    uint64_t nonlocal_usage_bytes;
    uint64_t dedicated_bytes;
    light_gpu_hip_memory hip;
    uint32_t adapter_matched;
    uint32_t local_valid;
    uint32_t nonlocal_valid;
    uint32_t node_index;
    uint32_t verified_node_count; /* D3D12 count, zero when not queried. */
    uint32_t inferred_node_mask; /* HIP mask was zero; exact adapter proved one node. */
    int32_t query_error; /* HRESULT on Windows; zero only on full success. */
} light_gpu_budget;

/* Always initializes out, including on failure. No HIP calls or device allocation.
 * A zero HIP mask requires D3D12 proof that this exact adapter has one node.
 * Windows: caller links dxgi and d3d12. Other platforms: UNSUPPORTED result. */
light_status light_gpu_budget_query(const light_gpu_identity *identity,
                                   const light_gpu_hip_memory *hip,
                                   light_gpu_budget *out);

typedef struct light_gpu_kv_policy {
    uint64_t minimum_tokens;
    uint64_t maximum_tokens;
    uint64_t token_granularity;
    uint64_t bytes_per_token;
    uint64_t headroom_bytes;
    uint64_t growth_delay_ms;
    uint32_t allow_hip_only; /* Explicit opt-in; decision records degraded mode. */
} light_gpu_kv_policy;

typedef struct light_gpu_kv_input {
    light_gpu_budget budget;
    uint64_t current_tokens; /* Actual applied capacity, zero at startup. */
    uint64_t pending_fixed_bytes; /* Not yet allocated; include vision reserve. */
    uint64_t now_ms; /* Monotonic time; backward jumps restart growth delay. */
} light_gpu_kv_input;

typedef struct light_gpu_kv_state {
    uint64_t growth_candidate_tokens;
    uint64_t growth_since_ms;
    uint64_t last_observation_ms;
} light_gpu_kv_state;

typedef enum light_gpu_kv_action {
    LIGHT_GPU_KV_KEEP = 0,
    LIGHT_GPU_KV_INITIALIZE,
    LIGHT_GPU_KV_SHRINK,
    LIGHT_GPU_KV_GROW,
    LIGHT_GPU_KV_WAIT_GROWTH,
    LIGHT_GPU_KV_MINIMUM_UNAVAILABLE,
    LIGHT_GPU_KV_BUDGET_UNAVAILABLE
} light_gpu_kv_action;

typedef struct light_gpu_kv_decision {
    uint64_t target_tokens;
    uint64_t target_bytes;
    uint64_t affordable_tokens; /* Aligned and capped, before hysteresis. */
    uint64_t available_kv_bytes; /* After fixed reserve and headroom. */
    uint32_t used_hip_only;
    light_gpu_kv_action action;
} light_gpu_kv_decision;

/* Default: floor 65536, ceiling 200704, granularity 256, 65536 bytes/token,
 * headroom 1 GiB, growth delay 30 s, no HIP-only fallback. */
void light_gpu_kv_policy_default(light_gpu_kv_policy *out);

/* Pure replacement plan: old KV must be released before allocating target.
 * Does not authorize live cache replacement or invalidate active requests.
 * Effective process usage is LOCAL + NON_LOCAL; all nonlocal use is charged
 * against the local budget because its attribution is unknown. Existing KV
 * bytes are credited only for this replacement plan. Shared memory is never
 * counted as extra capacity. Query and HIP samples must be from the same device
 * and time interval; take them at an idle allocation boundary.
 * State must initially be zero. Invalid input, unavailable budget, or a floor
 * failure leaves state unchanged and returns a non-OK status. */
light_status light_gpu_kv_plan(const light_gpu_kv_policy *policy,
                              const light_gpu_kv_input *input,
                              light_gpu_kv_state *state,
                              light_gpu_kv_decision *out);

#ifdef __cplusplus
}
#endif
#endif
