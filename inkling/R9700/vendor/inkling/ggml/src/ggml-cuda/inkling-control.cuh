#pragma once
#include "../inkling-loop-control.hpp"
static bool is_inkling_control(const ggml_tensor *op) {
    ggml_custom_op_params params;
    std::memcpy(&params, op->op_params, sizeof(params));
    return params.fun == inkling_control_cpu;
}
static __global__ void inkling_control_f32(const float *gain, const float *forget, const float *input,
                                           const float *message, float *out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        // Match the two separate FP32 multiplies in the unfused graph.
        out[i] =
            __fadd_rn(__fmul_rn(1.0f - tanhf(forget[i]), input[i]), __fmul_rn(tanhf(gain[i]), message[i]));
    }
}
static void inkling_control_launch(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    const int count = static_cast<int>(ggml_nelements(dst));
    inkling_control_f32<<<(count + 255) / 256, 256, 0, ctx.stream()>>>(
        (const float *)dst->src[0]->data, (const float *)dst->src[1]->data, (const float *)dst->src[2]->data,
        (const float *)dst->src[3]->data, (float *)dst->data, count);
}
struct inkling_states {
    const float *p[GGML_MAX_SRC];
};
static __device__ float inkling_wave_sum(float v) {
    for (int i = 16; i; i >>= 1)
        v += __shfl_down(v, i, 32);
    return v;
}
static __global__ void inkling_depth_mix(inkling_states states, int count, const float *query, float *out,
                                         int h, int nq) {
    const int t = blockIdx.x, q = blockIdx.y, i = threadIdx.x, lane = i & 31, wave = i >> 5;
    __shared__ float parts[2][8], score[GGML_MAX_SRC], inv[GGML_MAX_SRC], alpha[GGML_MAX_SRC];
    for (int b = 0; b < count; ++b) {
        const float *x = states.p[b] + t * h;
        float sq = 0, dot = 0;
        for (int k = i; k < h; k += blockDim.x) {
            const float a = x[k];
            sq = fmaf(a, a, sq);
            dot = fmaf(a, query[q * h + k], dot);
        }
        sq = inkling_wave_sum(sq);
        dot = inkling_wave_sum(dot);
        if (!lane) {
            parts[0][wave] = sq;
            parts[1][wave] = dot;
        }
        __syncthreads();
        if (!wave) {
            sq = inkling_wave_sum(lane < 8 ? parts[0][lane] : 0.f);
            dot = inkling_wave_sum(lane < 8 ? parts[1][lane] : 0.f);
            if (!lane) {
                inv[b] = rsqrtf(sq / h + 1.e-6f);
                score[b] = dot * inv[b] * rsqrtf(float(h));
            }
        }
        __syncthreads();
    }
    if (!i) {
        float mx = score[0], denom = 0;
        for (int b = 1; b < count; ++b)
            mx = fmaxf(mx, score[b]);
        for (int b = 0; b < count; ++b) {
            score[b] = expf(score[b] - mx);
            denom += score[b];
        }
        for (int b = 0; b < count; ++b)
            alpha[b] = score[b] / denom * inv[b];
    }
    __syncthreads();
    for (int k = i; k < h; k += blockDim.x) {
        float v = 0;
        for (int b = 0; b < count; ++b)
            v = fmaf(states.p[b][t * h + k], alpha[b], v);
        out[(t * nq + q) * h + k] = v;
    }
}
static __global__ void inkling_shortconv(const float *input, const float *x, const float *w, const float *dyn,
                                         float *out, int count, int channels, int span, int dyn_width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int c = i % channels, token = i / channels, t = span - 3;
    const int offset = (token / t * channels + c) * span + token % t;
    float v = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        v = fmaf(w[4 * c + j], x[offset + j], v);
    if (dyn) {
        const float *d = dyn + token * dyn_width + 4 * (c / (channels / (dyn_width / 4)));
#pragma unroll
        for (int j = 0; j < 4; ++j)
            v = __fadd_rn(v, __fmul_rn(d[j], x[offset + 3 - j]));
    }
    out[i] = (input[i] + v) * (dyn ? 1.f / 3.f : 1.f / sqrtf(5.f));
}
static __global__ void inkling_direct_conv(const float *cur, const float *past, const float *weight,
                                           float *state, const float *dyn, float *out, int n, int channels,
                                           int len, int read_stride, int write_stride, int dw) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int c = i % channels, tok = i / channels, t = tok % len, seq = tok / len;
    const float *p = past + seq * read_stride + 3 * c;
    float taps[4], v = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int at = t + j - 3;
        taps[j] = at < 0 ? p[at + 3] : cur[(seq * len + at) * channels + c];
        v = fmaf(weight[4 * c + j], taps[j], v);
    }
    if (dyn) {
        const float *d = dyn + tok * dw + 4 * (c / (channels / (dw / 4)));
#pragma unroll
        for (int j = 0; j < 4; ++j)
            v = __fadd_rn(v, __fmul_rn(d[j], taps[3 - j]));
    }
    out[i] = (cur[i] + v) * (dyn ? 1.f / 3.f : 1.f / sqrtf(5.f));
    if (t + 1 == len) {
        float *target = state + seq * write_stride + 3 * c;
        target[0] = taps[1];
        target[1] = taps[2];
        target[2] = taps[3];
    }
}
template <int Width>
static __global__ void inkling_clip_rows(const float *x, const float *scale, float *out, int rows,
                                         int scale_rows, float limit) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= rows)
        return;
    float vals[(Width + 31) / 32], sum = 0;
#pragma unroll
    for (int j = 0; j < (Width + 31) / 32; ++j) {
        int k = j * 32 + lane;
        float v = k < Width ? x[row * Width + k] : 0;
        if (scale && k < Width)
            v *= scale[(row % scale_rows) * Width + k];
        vals[j] = v;
        sum = fmaf(v, v, sum);
    }
    sum = inkling_wave_sum(sum);
    float f = __shfl(fminf(1.f, limit / (sqrtf(sum) + 1.e-6f)), 0, 32);
#pragma unroll
    for (int j = 0; j < (Width + 31) / 32; ++j)
        if (j * 32 + lane < Width)
            out[row * Width + j * 32 + lane] = vals[j] * f;
}
// One workgroup writes consecutive key positions for one (query, head).
static __global__ void inkling_mask(const float *table, const int *pos, const half *mask, half *out,
                                    int nk, int nq, int nh, int extent) {
    int k = blockIdx.x*blockDim.x + threadIdx.x;
    if (k >= nk) return;
    int row = blockIdx.y, t = row/(nq*nh)*nq + row%nq, h = row/nq%nh;
    size_t cell = (size_t)t*nk + k;
    float m = __half2float(mask[cell]);
    out[(size_t)row*nk+k] = __float2half(isinf(m) ? m : m + table[(t*nh+h)*extent + pos[cell]]);
}
static __global__ void inkling_relative(const float *table, const float *r, const float *sink, const int *pos,
                                        float *out, int nk, int nq, int nh, int extent) {
    int q = blockIdx.y % nq, h = blockIdx.y / nq % nh, t = blockIdx.y / nq / nh * nq + q;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nk)
        return;
    const int d = pos[t * nk + k];
    float v = 0;
    if (d < extent) {
        const float *w = table + 16 * d, *x = r + 16 * (t * nh + h);
#pragma unroll
        for (int a = 0; a < 16; ++a)
            v = fmaf(w[a], x[a], v);
    }
    out[blockIdx.y * nk + k] = v - sink[t * nh + h];
}
static __global__ void inkling_controller_norm(const float *a, const float *b, float *out, int h) {
    int j = threadIdx.x, row = blockIdx.x, lane = j & 31, wave = j >> 5;
    const float *x = (row & 1 ? b : a) + (row / 2) * h;
    __shared__ float parts[8], inv;
    float sq = 0;
    for (int k = j; k < h; k += blockDim.x)
        sq = fmaf(x[k], x[k], sq);
    sq = inkling_wave_sum(sq);
    if (!lane)
        parts[wave] = sq;
    __syncthreads();
    if (!wave) {
        sq = inkling_wave_sum(lane < 8 ? parts[lane] : 0.f);
        if (!lane)
            inv = rsqrtf(sq / h + 1.e-6f);
    }
    __syncthreads();
    for (int k = j; k < h; k += blockDim.x)
        out[row * h + k] = x[k] * inv;
}
static __global__ void inkling_situ(const float *in, float *out, int n, int w, float beta, float lb) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float *p = in + i / w * (2 * w) + i % w;
    float gate = p[0], up = p[w];
    float a = (beta * tanhf(gate * (1.f / beta))) * (1.f / (1.f + expf(-gate)));
    out[i] = a * (lb * tanhf(up * (1.f / lb)));
}
static __global__ void inkling_expert_sum(const float *in, const float *weights, float *out, int n, int w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int t = i / w, k = i % w;
    float sum = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e)
        sum = __fadd_rn(sum, __fmul_rn(in[(t * 8 + e) * w + k], weights[t * 8 + e]));
    out[i] = sum;
}
static bool inkling_custom_supported(const ggml_tensor *op) {
    ggml_custom_op_params p;
    std::memcpy(&p, op->op_params, sizeof(p));
    return p.fun == inkling_mask_cpu || p.fun == inkling_situ_cpu || p.fun == inkling_expert_sum_cpu || p.fun == inkling_relative_cpu ||
           p.fun == inkling_controller_norm_cpu || p.fun == inkling_clip_cpu ||
           p.fun == inkling_direct_conv_cpu || p.fun == inkling_mix_cpu || p.fun == inkling_conv_cpu ||
           is_inkling_control(op);
}
static void inkling_custom_launch(ggml_backend_cuda_context &ctx, ggml_tensor *op) {
    ggml_custom_op_params p;
    std::memcpy(&p, op->op_params, sizeof(p));
    if (p.fun == inkling_situ_cpu) {
        int n = ggml_nelements(op);
        auto u = (uintptr_t)p.userdata;
        inkling_situ<<<(n + 255) / 256, 256, 0, ctx.stream()>>>(
            (float *)op->src[0]->data, (float *)op->data, n, op->ne[0],
            __builtin_bit_cast(float, (uint32_t)u), __builtin_bit_cast(float, (uint32_t)(u >> 32)));
        return;
    }
    if (p.fun == inkling_expert_sum_cpu) {
        int n = ggml_nelements(op);
        inkling_expert_sum<<<(n + 255) / 256, 256, 0, ctx.stream()>>>(
            (float *)op->src[0]->data, (float *)op->src[1]->data, (float *)op->data, n, op->ne[0]);
        return;
    }
    if (p.fun == inkling_mask_cpu) {
        inkling_mask<<<dim3((op->ne[0]+255)/256,op->ne[1]*op->ne[2]*op->ne[3]),256,0,ctx.stream()>>>(
            (const float *)op->src[0]->data,(const int *)op->src[1]->data,(const half *)op->src[2]->data,
            (half *)op->data,op->ne[0],op->ne[1],op->ne[2],op->src[0]->ne[0]);
        return;
    }
    if (p.fun == inkling_relative_cpu) {
        inkling_relative<<<dim3((op->ne[0] + 63) / 64, op->ne[1] * op->ne[2] * op->ne[3]), 64, 0,
                           ctx.stream()>>>(
            (float *)op->src[0]->data, (float *)op->src[1]->data, (float *)op->src[2]->data,
            (int *)op->src[3]->data, (float *)op->data, op->ne[0], op->ne[1], op->ne[2], op->src[0]->ne[1]);
        return;
    }
    if (p.fun == inkling_controller_norm_cpu) {
        inkling_controller_norm<<<2 * op->ne[1], 256, 0, ctx.stream()>>>(
            (float *)op->src[0]->data, (float *)op->src[1]->data, (float *)op->data, op->ne[0] / 2);
        return;
    }
    if (p.fun == inkling_clip_cpu) {
        auto *s = op->src[1];
        const float *x = (float *)op->src[0]->data, *scale = s ? (float *)s->data : nullptr;
        int rows = ggml_nrows(op), num_scale = s ? ggml_nrows(s) : 1;
        float limit = __builtin_bit_cast(float, (uint32_t)(uintptr_t)p.userdata);
        if (op->ne[0] == 16)
            inkling_clip_rows<16><<<(rows + 7) / 8, 256, 0, ctx.stream()>>>(x, scale, (float *)op->data, rows,
                                                                            num_scale, limit);
        else
            inkling_clip_rows<128><<<(rows + 7) / 8, 256, 0, ctx.stream()>>>(x, scale, (float *)op->data,
                                                                             rows, num_scale, limit);
        return;
    }
    if (p.fun == inkling_direct_conv_cpu) {
        auto *dyn = op->src[4];
        int n = ggml_nelements(op);
        inkling_direct_conv<<<(n + 255) / 256, 256, 0, ctx.stream()>>>(
            (float *)op->src[0]->data, (float *)op->src[1]->data, (float *)op->src[2]->data,
            (float *)op->src[3]->data, dyn ? (float *)dyn->data : nullptr, (float *)op->data, n, op->ne[0],
            op->ne[1] / op->src[1]->ne[2], op->src[1]->nb[2] / 4, op->src[3]->nb[2] / 4,
            dyn ? dyn->ne[0] : 0);
        return;
    }
    if (p.fun == inkling_control_cpu) {
        inkling_control_launch(ctx, op);
        return;
    }
    if (p.fun == inkling_mix_cpu) {
        inkling_states s{};
        int n = 0;
        while (n + 1 < GGML_MAX_SRC && op->src[n + 1]) {
            s.p[n] = (const float *)op->src[n + 1]->data;
            ++n;
        }
        inkling_depth_mix<<<dim3(op->ne[2], op->ne[1]), 256, 0, ctx.stream()>>>(
            s, n, (const float *)op->src[0]->data, (float *)op->data, op->ne[0], op->ne[1]);
        return;
    }
    auto *dyn = op->src[3];
    int n = ggml_nelements(op);
    inkling_shortconv<<<(n + 255) / 256, 256, 0, ctx.stream()>>>(
        (const float *)op->src[0]->data, (const float *)op->src[1]->data, (const float *)op->src[2]->data,
        dyn ? (const float *)dyn->data : nullptr, (float *)op->data, n, op->ne[0], op->src[1]->ne[0],
        dyn ? dyn->ne[0] : 0);
}

#include "../inkling-kv-copy.hpp"
static __global__ void inkling_fork_kernel(inkling_copy_layers layers, inkling_copy_pairs pairs) {
    auto l = layers.v[blockIdx.z];
    auto p = pairs.v[blockIdx.y];
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.cells * l.cell) {
        auto base = (uint4 *)l.base;
        base[(size_t)p.dst * l.stride + i] = base[(size_t)p.src * l.stride + i];
    }
}
extern "C" void inkling_gpu_fork(inkling_copy_layers layers, int nlayer, inkling_copy_pairs pairs, int npair,
                                 int maxvec) {
    if (!maxvec)
        return;
    inkling_fork_kernel<<<dim3((maxvec + 255) / 256, npair, nlayer), 256>>>(layers, pairs);
    CUDA_CHECK(hipGetLastError());
    CUDA_CHECK(hipStreamSynchronize(nullptr));
}
