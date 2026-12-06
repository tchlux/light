#include "light_gpu_budget.h"

#include <cstring>
#include <limits>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <d3d12.h>
#include <mutex>

namespace {
template <typename T> struct ComOwner {
    T *ptr = nullptr;
    ~ComOwner() { if (ptr) ptr->Release(); }
    ComOwner() = default;
    ComOwner(const ComOwner &) = delete;
    ComOwner &operator=(const ComOwner &) = delete;
    void **address() { return reinterpret_cast<void **>(&ptr); }
};

/* Topology is stable for an adapter LUID. Avoid creating a D3D12 device on
 * each pressure poll. Keep only one successful proof, not a live GPU device. */
HRESULT single_node_proof(IDXGIAdapter3 *adapter, const LUID &luid, uint32_t &count) {
    static std::mutex mutex;
    static LUID cached_luid = {};
    static bool cached = false;
    const std::lock_guard<std::mutex> lock(mutex);
    if (cached && std::memcmp(&cached_luid, &luid, sizeof(luid)) == 0) {
        count = 1;
        return S_OK;
    }
    ComOwner<ID3D12Device> device;
    const HRESULT hr = D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0,
                                         __uuidof(ID3D12Device), device.address());
    if (FAILED(hr)) return hr;
    count = device.ptr->GetNodeCount();
    if (count != 1) return E_INVALIDARG;
    cached_luid = luid;
    cached = true;
    return S_OK;
}
}
#endif

light_status light_gpu_budget_query(const light_gpu_identity *identity,
                                   const light_gpu_hip_memory *hip,
                                   light_gpu_budget *out) {
    if (!out) return LIGHT_ERR_ARGUMENT;
    *out = {};
    out->query_error = -1;
    if (hip) out->hip = *hip;
    if (!identity || !hip || !identity->valid) return LIGHT_ERR_ARGUMENT;
    unsigned char luid_bits = 0;
    for (unsigned char byte : identity->luid) luid_bits |= byte;
    const uint32_t mask = identity->node_mask;
    if (!luid_bits || (mask && (mask & (mask - 1u)))) return LIGHT_ERR_ARGUMENT;
    uint32_t node = 0;
    for (uint32_t bits = mask; bits > 1u; bits >>= 1u) ++node;
    out->node_index = node;
#if defined(_WIN32)
    static_assert(sizeof(LUID) == sizeof(identity->luid), "HIP/DXGI LUID size");
    LUID luid = {};
    std::memcpy(&luid, identity->luid, sizeof(luid));
    ComOwner<IDXGIFactory4> factory;
    HRESULT hr = CreateDXGIFactory1(__uuidof(IDXGIFactory4), factory.address());
    out->query_error = static_cast<int32_t>(hr);
    if (FAILED(hr)) return LIGHT_ERR_IO;
    ComOwner<IDXGIAdapter3> adapter;
    hr = factory.ptr->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), adapter.address());
    out->query_error = static_cast<int32_t>(hr);
    if (FAILED(hr)) return LIGHT_ERR_UNSUPPORTED;
    out->adapter_matched = 1;
    DXGI_ADAPTER_DESC1 desc = {};
    hr = adapter.ptr->GetDesc1(&desc);
    out->query_error = static_cast<int32_t>(hr);
    if (FAILED(hr)) return LIGHT_ERR_IO;
    if (std::memcmp(&desc.AdapterLuid, identity->luid, sizeof(luid)) != 0 ||
        (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
        out->adapter_matched = 0;
        out->query_error = static_cast<int32_t>(E_INVALIDARG);
        return LIGHT_ERR_UNSUPPORTED;
    }
    out->dedicated_bytes = static_cast<uint64_t>(desc.DedicatedVideoMemory);
    if (!mask) {
        hr = single_node_proof(adapter.ptr, luid, out->verified_node_count);
        out->query_error = static_cast<int32_t>(hr);
        if (FAILED(hr)) return LIGHT_ERR_UNSUPPORTED;
        out->inferred_node_mask = 1;
    }
    DXGI_QUERY_VIDEO_MEMORY_INFO local = {}, nonlocal = {};
    const HRESULT local_hr = adapter.ptr->QueryVideoMemoryInfo(
        node, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local);
    const HRESULT nonlocal_hr = adapter.ptr->QueryVideoMemoryInfo(
        node, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal);
    if (SUCCEEDED(local_hr)) {
        out->local_valid = 1;
        out->local_budget_bytes = local.Budget;
        out->local_usage_bytes = local.CurrentUsage;
    }
    if (SUCCEEDED(nonlocal_hr)) {
        out->nonlocal_valid = 1;
        out->nonlocal_usage_bytes = nonlocal.CurrentUsage;
    }
    out->query_error = static_cast<int32_t>(FAILED(local_hr) ? local_hr : nonlocal_hr);
    return FAILED(local_hr) || FAILED(nonlocal_hr) ? LIGHT_ERR_IO : LIGHT_OK;
#else
    return LIGHT_ERR_UNSUPPORTED;
#endif
}

namespace {
constexpr uint64_t u64_max = std::numeric_limits<uint64_t>::max();
uint64_t smaller(uint64_t a, uint64_t b) { return a < b ? a : b; }

/* Compute max(0, a + b - each debit) without overflowing intermediate sums. */
uint64_t capacity_after(uint64_t a, uint64_t b, uint64_t usage,
                        uint64_t spill, uint64_t pending, uint64_t headroom) {
    const uint64_t debits[] = {usage, spill, pending, headroom};
    for (uint64_t debit : debits) {
        const uint64_t from_a = smaller(a, debit);
        a -= from_a;
        debit -= from_a;
        b -= smaller(b, debit);
    }
    return b > u64_max - a ? u64_max : a + b;
}

bool valid_policy(const light_gpu_kv_policy &p, uint64_t current) {
    return p.minimum_tokens && p.maximum_tokens >= p.minimum_tokens &&
        p.maximum_tokens <= LIGHT_GPU_KV_TOKEN_CEILING &&
        p.token_granularity == LIGHT_GPU_KV_TOKEN_GRANULARITY &&
        p.minimum_tokens % p.token_granularity == 0 &&
        p.maximum_tokens % p.token_granularity == 0 &&
        current <= LIGHT_GPU_KV_TOKEN_CEILING &&
        current % p.token_granularity == 0 && p.bytes_per_token &&
        p.bytes_per_token <= u64_max / LIGHT_GPU_KV_TOKEN_CEILING &&
        p.allow_hip_only <= 1;
}
}

void light_gpu_kv_policy_default(light_gpu_kv_policy *out) {
    if (!out) return;
    *out = {};
    out->minimum_tokens = 65536;
    out->maximum_tokens = LIGHT_GPU_KV_TOKEN_CEILING;
    out->token_granularity = LIGHT_GPU_KV_TOKEN_GRANULARITY;
    out->bytes_per_token = 65536;
    out->headroom_bytes = LIGHT_GPU_KV_HEADROOM_DEFAULT;
    out->growth_delay_ms = 30000;
}

light_status light_gpu_kv_plan(const light_gpu_kv_policy *policy,
                              const light_gpu_kv_input *input,
                              light_gpu_kv_state *state,
                              light_gpu_kv_decision *out) {
    if (!out) return LIGHT_ERR_ARGUMENT;
    *out = {};
    if (!policy || !input || !state || !valid_policy(*policy, input->current_tokens))
        return LIGHT_ERR_ARGUMENT;
    const auto &p = *policy;
    const auto &in = *input;
    const auto &budget = in.budget;
    const auto &hip = budget.hip;
    out->action = LIGHT_GPU_KV_BUDGET_UNAVAILABLE;
    if (!hip.valid || hip.error || !hip.total_bytes || hip.free_bytes > hip.total_bytes)
        return LIGHT_ERR_STATE;
    const bool dxgi_valid = budget.adapter_matched && budget.local_valid &&
        budget.nonlocal_valid && !budget.query_error && budget.dedicated_bytes;
    if (!dxgi_valid && !p.allow_hip_only) return LIGHT_ERR_UNSUPPORTED;
    out->used_hip_only = dxgi_valid ? 0u : 1u;
    const uint64_t current_bytes = in.current_tokens * p.bytes_per_token;
    uint64_t available = capacity_after(hip.free_bytes, current_bytes, 0, 0,
                                       in.pending_fixed_bytes, p.headroom_bytes);
    /* The replacement cannot be larger than physical capacity after reserves. */
    available = smaller(available, capacity_after(hip.total_bytes, 0, 0, 0,
                                                  in.pending_fixed_bytes, p.headroom_bytes));
    if (dxgi_valid) {
        const uint64_t limit = smaller(budget.local_budget_bytes, budget.dedicated_bytes);
        available = smaller(available, capacity_after(limit, current_bytes,
            budget.local_usage_bytes, budget.nonlocal_usage_bytes,
            in.pending_fixed_bytes, p.headroom_bytes));
    }
    out->available_kv_bytes = available;
    uint64_t affordable = smaller(available / p.bytes_per_token, p.maximum_tokens);
    affordable -= affordable % p.token_granularity;
    out->affordable_tokens = affordable;
    if (affordable < p.minimum_tokens) {
        out->action = LIGHT_GPU_KV_MINIMUM_UNAVAILABLE;
        return LIGHT_ERR_NOMEM;
    }
    auto next = *state;
    out->target_tokens = affordable;
    if (in.current_tokens == 0 || affordable < in.current_tokens) {
        out->action = in.current_tokens ? LIGHT_GPU_KV_SHRINK : LIGHT_GPU_KV_INITIALIZE;
        next = {};
    } else if (affordable == in.current_tokens) {
        out->action = LIGHT_GPU_KV_KEEP;
        next = {};
    } else {
        if (!next.growth_candidate_tokens ||
            next.growth_candidate_tokens <= in.current_tokens ||
            affordable < next.growth_candidate_tokens ||
            in.now_ms < next.last_observation_ms ||
            in.now_ms < next.growth_since_ms) {
            next.growth_candidate_tokens = affordable;
            next.growth_since_ms = in.now_ms;
        }
        if (in.now_ms - next.growth_since_ms >= p.growth_delay_ms) {
            out->target_tokens = next.growth_candidate_tokens;
            out->action = LIGHT_GPU_KV_GROW;
            next = {};
        } else {
            out->target_tokens = in.current_tokens;
            out->action = LIGHT_GPU_KV_WAIT_GROWTH;
        }
    }
    next.last_observation_ms = in.now_ms;
    out->target_bytes = out->target_tokens * p.bytes_per_token;
    *state = next;
    return LIGHT_OK;
}
