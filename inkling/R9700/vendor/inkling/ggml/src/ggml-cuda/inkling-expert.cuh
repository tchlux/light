// RDNA4 skinny expert projections. A subgroup owns one output row. Two
// routes to the same expert share the decoded weight in registers.
#include "vecdotq.cuh"

static __global__ void inkling_route_pairs(const int *ids, int stride, int tokens, int *pairs) {
    // One wave per expert. Preserve repeated IDs if a caller supplies them.
    int token = threadIdx.x;
    unsigned slots = 0;
    if (token < tokens) {
        for (int j = 0; j < 8; ++j)
            slots |= unsigned(ids[token * stride + j] == int(blockIdx.x)) << j;
    }
    while (unsigned matches = unsigned(__ballot(slots != 0))) {
        int slot = 8 * token + __ffs(slots) - 1;
        slots &= slots - 1;
        while (matches) {
            int first = __ffs(matches) - 1;
            matches &= matches - 1;
            int second = matches ? __ffs(matches) - 1 : first;
            matches &= matches - 1;
            int peer = __shfl(slot, second, 32);
            if (token == first) pairs[slot] = second == first ? -1 : peer;
            else if (token == second) pairs[slot] = -2;
        }
    }
}

static __device__ __forceinline__ float inkling_nvfp4_scale(uint8_t d) {
    // Doubled signed E2M1 lookup values. Fold the factor 1/2 into UE4M3.
    unsigned magnitude = d & 127;
    if (magnitude < 8) return float(magnitude) * (1.f / 1024.f);
    return d == 127 ? 0.f : __uint_as_float(((119u + (magnitude >> 3)) << 23) | ((magnitude & 7) << 20));
}

static __device__ __forceinline__ int inkling_subdot(int2 a, int2 b, const block_q8_1 &y, int half_group) {
    const int *q = reinterpret_cast<const int *>(y.qs) + 4 * half_group;
    int s = ggml_cuda_dp4a(a.x, q[0], 0);
    s = ggml_cuda_dp4a(b.x, q[1], s);
    s = ggml_cuda_dp4a(a.y, q[2], s);
    s = ggml_cuda_dp4a(b.y, q[3], s);
    return s;
}

struct inkling_expert_layout {
    int row_stride, expert_stride, act_stride, channels, id_stride, dst_slot, dst_token;
};

template<int K, bool paired>
static __device__ __forceinline__ void inkling_project_rows(const block_nvfp4 *weights, const block_q8_1 *acts,
        const int *ids, int other, const float *scales, float *out, inkling_expert_layout layout) {
    constexpr int subgroup = 8;
    int slot = blockIdx.y;
    if constexpr (!paired) other = slot;
    int expert = ids[(slot >> 3) * layout.id_stride + (slot & 7)];
    int row = blockIdx.x * (128/subgroup) + threadIdx.x / subgroup, lane = threadIdx.x % subgroup;
    const block_nvfp4 *w = weights + expert * layout.expert_stride + row * layout.row_stride;
    const block_q8_1 *x = acts + (layout.channels == 1 ? slot >> 3 : slot) * layout.act_stride;
    const block_q8_1 *y = acts + (layout.channels == 1 ? other >> 3 : other) * layout.act_stride;
    float sum = 0, next = 0;
    for (int g = lane; g < K / 16; g += subgroup) {
        const auto &weight = w[g / 4];
        int sub = g & 3;
        const int *packed = reinterpret_cast<const int *>(weight.qs) + 2 * sub;
        int2 a = get_int_from_table_16(packed[0], kvalues_mxfp4);
        int2 b = get_int_from_table_16(packed[1], kvalues_mxfp4);
        float scale = inkling_nvfp4_scale(weight.d[sub]);
        sum += (scale * __low2float(x[g/2].ds)) * inkling_subdot(a, b, x[g / 2], g & 1);
        if constexpr (paired) next += (scale * __low2float(y[g/2].ds)) * inkling_subdot(a, b, y[g / 2], g & 1);
    }
    sum = warp_reduce_sum<subgroup>(sum);
    if constexpr (paired) next = warp_reduce_sum<subgroup>(next);
    if (!lane) {
        float scale = scales ? scales[expert] : 1.f;
        out[(slot >> 3) * layout.dst_token + (slot & 7) * layout.dst_slot + row] = sum * scale;
        if constexpr (paired)
            out[(other >> 3) * layout.dst_token + (other & 7) * layout.dst_slot + row] = next * scale;
    }
}

template<int K>
static __global__ void inkling_project_pairs(const block_nvfp4 *weights, const block_q8_1 *acts,
        const int *ids, const int *pairs, const float *scales, float *out, inkling_expert_layout layout) {
    int other = pairs[blockIdx.y];
    if (other == -1)
        inkling_project_rows<K,false>(weights, acts, ids, other, scales, out, layout);
    else if (other >= 0)
        inkling_project_rows<K,true>(weights, acts, ids, other, scales, out, layout);
}

bool light_inkling_expert_projection(ggml_backend_cuda_context &ctx, const ggml_tensor *w, const ggml_tensor *x,
        const ggml_tensor *ids, ggml_tensor *dst, const ggml_cuda_mm_fusion_args_host *fusion) {
    static const bool disabled = getenv("LIGHT_INKLING_BASELINE_EXPERTS") != nullptr;
    if (disabled || !ids || w->type != GGML_TYPE_NVFP4 || !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc) ||
        (w->ne[0] != 2304 && w->ne[0] != 1152) || w->ne[1] % 16 || w->ne[2] > 128 ||
        ids->ne[0] != 8 || ids->nb[0] != sizeof(int) || x->ne[2] < 2 || x->ne[2] > 32 ||
        (x->ne[1] != 1 && x->ne[1] != 8) || x->ne[3] != 1 || w->ne[3] != 1 ||
        x->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || w->nb[0] != sizeof(block_nvfp4) ||
        (fusion && (fusion->gate || fusion->gate_scale || fusion->x_bias || fusion->gate_bias || fusion->shared_up)))
        return false;
    if (fusion && fusion->x_scale && (fusion->x_scale->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(fusion->x_scale) || ggml_nelements(fusion->x_scale) != w->ne[2])) return false;
    const int k = w->ne[0], padded = GGML_PAD(k, MATRIX_ROW_PADDING), width = x->ne[2];
    ggml_cuda_pool_alloc<block_q8_1> acts(ctx.pool(), padded / 32 * x->ne[1] * width);
    ggml_cuda_pool_alloc<int> pairs(ctx.pool(), width * 8);
    auto stream = ctx.stream();
    quantize_row_q8_1_cuda((const float *)x->data, acts.get(), k, x->nb[1]/4, x->nb[2]/4, x->nb[3]/4,
                          padded, x->ne[1], width, 1, stream);
    inkling_route_pairs<<<w->ne[2],32,0,stream>>>((const int *)ids->data, ids->nb[1]/4, width, pairs.get());
    const inkling_expert_layout layout{int(w->nb[1]/sizeof(block_nvfp4)), int(w->nb[2]/sizeof(block_nvfp4)),
        padded/32, int(x->ne[1]), int(ids->nb[1]/4), int(dst->nb[1]/4), int(dst->nb[2]/4)};
    const float *scales = fusion && fusion->x_scale ? (const float *)fusion->x_scale->data : nullptr;
    auto kernel = k == 2304 ? inkling_project_pairs<2304> : inkling_project_pairs<1152>;
    kernel<<<dim3(w->ne[1]/16, 8*width),128,0,stream>>>((const block_nvfp4 *)w->data, acts.get(),
            (const int *)ids->data, pairs.get(), scales, (float *)dst->data, layout);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
