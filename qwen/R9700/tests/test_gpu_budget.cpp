#include "light_gpu_budget.h"

#include <assert.h>
#include <stdint.h>
#include <string.h>

namespace {
constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;

light_gpu_kv_input sample(uint64_t current = 0) {
    light_gpu_kv_input in = {};
    in.current_tokens = current;
    in.budget.adapter_matched = 1;
    in.budget.local_valid = 1;
    in.budget.nonlocal_valid = 1;
    in.budget.dedicated_bytes = 32 * GiB;
    in.budget.local_budget_bytes = 30 * GiB;
    in.budget.local_usage_bytes = 16 * GiB;
    in.budget.hip.valid = 1;
    in.budget.hip.total_bytes = 32 * GiB;
    in.budget.hip.free_bytes = 16 * GiB;
    return in;
}

void defaults_and_reserves() {
    light_gpu_kv_policy p = {};
    light_gpu_kv_policy_default(&p);
    assert(p.minimum_tokens == 65536 && p.maximum_tokens == 200704);
    assert(p.token_granularity == 256 && p.bytes_per_token == 65536);
    assert(p.headroom_bytes == GiB && p.growth_delay_ms == 30000);
    assert(!p.allow_hip_only);
    auto in = sample();
    light_gpu_kv_state state = {};
    light_gpu_kv_decision out = {};
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.action == LIGHT_GPU_KV_INITIALIZE);
    assert(out.target_tokens == 200704 && out.target_bytes == 200704ull * 65536);
    in.pending_fixed_bytes = 4 * GiB;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.available_kv_bytes == 9 * GiB && out.target_tokens == 147456);
    in.budget.nonlocal_usage_bytes = 2 * GiB;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.available_kv_bytes == 7 * GiB && out.target_tokens == 114688);
    /* Dedicated capacity bounds a misleading larger OS budget. */
    in.budget.local_budget_bytes = 100 * GiB;
    in.budget.dedicated_bytes = 28 * GiB;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.available_kv_bytes == 5 * GiB);
    /* HIP free is a separate upper bound, not added to the DXGI budget. */
    in.budget.hip.free_bytes = 9 * GiB;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.available_kv_bytes == 4 * GiB && out.target_tokens == p.minimum_tokens);
    --in.budget.hip.free_bytes;
    const auto saved = state;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_ERR_NOMEM);
    assert(out.action == LIGHT_GPU_KV_MINIMUM_UNAVAILABLE);
    assert(out.affordable_tokens == 65280);
    assert(memcmp(&saved, &state, sizeof(state)) == 0);
}

void residency_debt_and_replacement() {
    light_gpu_kv_policy p;
    light_gpu_kv_policy_default(&p);
    auto in = sample(200704);
    in.budget.local_usage_bytes = 31 * GiB;
    in.budget.nonlocal_usage_bytes = 2 * GiB;
    in.budget.hip.free_bytes = GiB;
    light_gpu_kv_state state = {};
    light_gpu_kv_decision out;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.action == LIGHT_GPU_KV_SHRINK);
    assert(out.target_tokens == 135168); /* 12.25 - 1 debt - 2 spill - 1 headroom. */
    in.budget.nonlocal_usage_bytes = 20 * GiB;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_ERR_NOMEM);
    assert(out.available_kv_bytes == 0);
    /* Below-floor quarantine can recover immediately with explicit delay zero. */
    in = sample(512);
    p.growth_delay_ms = 0;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.action == LIGHT_GPU_KV_GROW && out.target_tokens == 200704);
}

void hysteresis() {
    light_gpu_kv_policy p;
    light_gpu_kv_policy_default(&p);
    auto in = sample(65536);
    light_gpu_kv_state state = {};
    light_gpu_kv_decision out;
    in.now_ms = 100;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.action == LIGHT_GPU_KV_WAIT_GROWTH && out.target_tokens == 65536);
    in.now_ms = 30099;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.action == LIGHT_GPU_KV_WAIT_GROWTH);
    in.now_ms = 30100;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.action == LIGHT_GPU_KV_GROW && out.target_tokens == 200704);
    in.current_tokens = out.target_tokens;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.action == LIGHT_GPU_KV_KEEP);
    in.budget.local_usage_bytes = 31 * GiB;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.action == LIGHT_GPU_KV_SHRINK && out.target_tokens == 167936);
    in = sample(65536);
    in.now_ms = 1000;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    in.now_ms = 2000;
    in.budget.local_usage_bytes = 25 * GiB;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(state.growth_since_ms == 2000 && state.growth_candidate_tokens == 131072);
    in.now_ms = 31000;
    in.budget.local_usage_bytes = 16 * GiB;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.action == LIGHT_GPU_KV_WAIT_GROWTH);
    in.now_ms = 32000;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.action == LIGHT_GPU_KV_GROW && out.target_tokens == 131072);
    in.now_ms = 40000;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    in.now_ms = 1;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.action == LIGHT_GPU_KV_WAIT_GROWTH && state.growth_since_ms == 1);
}

void invalid_and_fallback() {
    light_gpu_kv_policy p;
    light_gpu_kv_policy_default(&p);
    auto in = sample();
    light_gpu_kv_state state = {131072, 1, 2};
    const auto saved = state;
    light_gpu_kv_decision out;
    in.budget.adapter_matched = 0;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_ERR_UNSUPPORTED);
    assert(out.action == LIGHT_GPU_KV_BUDGET_UNAVAILABLE);
    assert(memcmp(&saved, &state, sizeof(state)) == 0);
    p.allow_hip_only = 1;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK && out.used_hip_only);
    in.budget.hip.valid = 0;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_ERR_STATE);
    in = sample();
    p.allow_hip_only = 0;
    in.budget.nonlocal_valid = 0;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_ERR_UNSUPPORTED);
    in = sample();
    in.budget.hip.free_bytes = in.budget.hip.total_bytes + 1;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_ERR_STATE);
    in = sample();
    p.minimum_tokens = 98304;
    in.budget.local_budget_bytes = 0; /* A valid zero budget is real pressure. */
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_ERR_NOMEM);
    p.minimum_tokens = 98305;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_ERR_ARGUMENT);
    light_gpu_kv_policy_default(&p);
    p.bytes_per_token = UINT64_MAX;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_ERR_ARGUMENT);
    assert(light_gpu_kv_plan(nullptr, &in, &state, &out) == LIGHT_ERR_ARGUMENT);
    assert(light_gpu_kv_plan(&p, &in, &state, nullptr) == LIGHT_ERR_ARGUMENT);
    light_gpu_budget budget;
    light_gpu_identity identity = {};
    assert(light_gpu_budget_query(&identity, &in.budget.hip, &budget) == LIGHT_ERR_ARGUMENT);
    assert(!budget.adapter_matched && budget.hip.valid);
    identity.valid = 1;
    identity.luid[0] = 1;
    identity.node_mask = 3; /* Ambiguous linked-node identity must not query a GPU. */
    assert(light_gpu_budget_query(&identity, &in.budget.hip, &budget) == LIGHT_ERR_ARGUMENT);
}

void overflow_and_monotonic_pressure() {
    light_gpu_kv_policy p;
    light_gpu_kv_policy_default(&p);
    auto in = sample(65536);
    light_gpu_kv_state state = {};
    light_gpu_kv_decision out;
    in.budget.local_budget_bytes = UINT64_MAX;
    in.budget.dedicated_bytes = UINT64_MAX;
    in.budget.hip.total_bytes = UINT64_MAX;
    in.budget.hip.free_bytes = UINT64_MAX;
    in.budget.local_usage_bytes = UINT64_MAX;
    p.headroom_bytes = 0;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_OK);
    assert(out.available_kv_bytes == 4 * GiB && out.target_tokens == 65536);
    in.budget.nonlocal_usage_bytes = UINT64_MAX;
    in.pending_fixed_bytes = UINT64_MAX;
    assert(light_gpu_kv_plan(&p, &in, &state, &out) == LIGHT_ERR_NOMEM);
    assert(out.available_kv_bytes == 0);
    light_gpu_kv_policy_default(&p);
    uint64_t previous = UINT64_MAX;
    for (uint64_t spill_mib = 0; spill_mib <= 16000; spill_mib += 17) {
        in = sample(65536);
        in.budget.nonlocal_usage_bytes = spill_mib * 1024 * 1024;
        const auto status = light_gpu_kv_plan(&p, &in, &state, &out);
        assert(status == LIGHT_OK || status == LIGHT_ERR_NOMEM);
        assert(out.affordable_tokens <= previous);
        assert(out.affordable_tokens % 256 == 0 && out.affordable_tokens <= 200704);
        previous = out.affordable_tokens;
    }
}
}

int main() {
    defaults_and_reserves();
    residency_debt_and_replacement();
    hysteresis();
    invalid_and_fallback();
    overflow_and_monotonic_pressure();
    return 0;
}
