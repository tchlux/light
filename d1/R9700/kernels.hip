#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace {
using B = uint16_t;
__device__ float fp(B b) { return __uint_as_float(uint32_t(b) << 16); }
__device__ B bf(float f) {
    uint32_t bits = __float_as_uint(f);
    return B((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

__global__ void norm_apply_kernel(const B *x, const float *scale, const B *weight, B *out, int n, int width,
                                  int heads, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int row = i / width, col = i % width;
    const int at = (row / heads) * stride + (row % heads) * width + col;
    out[i] = bf(fp(bf(fp(x[at]) * scale[row])) * fp(weight[col]));
}

__global__ void rotate_kernel(const B *x, const float *cosine, const float *sine, B *out, int pairs, int half,
                              int heads) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs)
        return;
    const int row = i / half, col = i % half, at = row * (2 * half) + col;
    const int pos = row / heads * half + col;
    const float a = fp(x[at]), b = fp(x[at + half]), c = cosine[pos], s = sine[pos];
    out[at] = bf(a * c - b * s);
    out[at + half] = bf(b * c + a * s);
}

__global__ void convolution_kernel(const B *x, const B *w, B *y, int width, int elements, int row_length) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= elements)
        return;
    const int token = id / width, channel = id % width;
    float acc = 0;
    for (int tap = 0; tap < 7; ++tap) {
        int src = token + tap - 6;
        if (token % row_length + tap < 6)
            continue;
        const B *input = x + src * 3 * width + channel;
        const float gated = fp(bf(fp(input[0]) * fp(input[2 * width])));
        acc += gated * fp(w[channel * 7 + tap]);
    }
    y[id] = bf(fp(x[(token * 3 + 1) * width + channel]) * fp(bf(acc)));
}

// Two BF16 weights per three bytes. Sign and mantissa are literal. The
// exponent uses a matrix-specific 16-value window. Sparse exceptions are
// restored before the matrix multiply.
__global__ void unpack_kernel(const uint8_t *packed, B *out, int pairs, int base) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs)
        return;
    const unsigned e = packed[pairs * 2 + i];
    const auto literal = reinterpret_cast<const uint16_t *>(packed)[i];
    const unsigned a = literal & 255, b = literal >> 8;
    const B x = ((a & 128) << 8) | ((base + (e & 15)) << 7) | (a & 127);
    const B y = ((b & 128) << 8) | ((base + (e >> 4)) << 7) | (b & 127);
    reinterpret_cast<uint32_t *>(out)[i] = uint32_t(x) | (uint32_t(y) << 16);
}
__global__ void restore_kernel(const int *indices, const B *values, B *out, int n, int elements) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && static_cast<unsigned>(indices[i]) < static_cast<unsigned>(elements))
        out[indices[i]] = values[i];
}

// One workgroup reads one query/head. The key range enforces causality and
// the 256-token window directly, including at the start of each padded row.
__global__ void window_kernel(const B *q, const B *k, const B *v, B *out, int width, int v_stride) {
    constexpr int dim = 128, heads = 16, kv_heads = 4;
    int token = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    int lane = d % 32, warp = d / 32, count = min(token % width + 1, 256);
    int first = token - count + 1, kv = head / (heads / kv_heads);
    auto query = q + (token * heads + head) * dim;
    __shared__ float scores[256], inverse;
    float qs[4];
    for (int j = 0; j < 4; ++j)
        qs[j] = fp(query[lane + 32 * j]);
    for (int j = warp; j < count; j += 4) {
        auto key = k + ((first + j) * kv_heads + kv) * dim;
        float dot = 0;
        for (int i = 0; i < 4; ++i)
            dot = fmaf(qs[i], fp(key[lane + 32 * i]), dot);
        for (int step = 16; step; step /= 2)
            dot += __shfl_down(dot, step, 32);
        if (!lane) scores[j] = dot * 0.08838834764831845f;
    }
    __syncthreads();
    if (!warp) {
        float high = -INFINITY;
        for (int j = lane; j < count; j += 32) high = fmaxf(high, scores[j]);
        for (int step = 16; step; step /= 2) high = fmaxf(high, __shfl_down(high, step, 32));
        high = __shfl(high, 0, 32);
        float sum = 0;
        for (int j = lane; j < count; j += 32) {
            scores[j] = expf(scores[j] - high);
            sum += scores[j];
        }
        for (int step = 16; step; step /= 2) sum += __shfl_down(sum, step, 32);
        if (!lane) inverse = 1.0f / sum;
    }
    __syncthreads();
    float weighted = 0;
    for (int j = 0; j < count; ++j)
        weighted = fmaf(scores[j], fp(v[(first + j) * v_stride + kv * dim + d]), weighted);
    out[(token * heads + head) * dim + d] = bf(weighted * inverse);
}
} // namespace

extern "C" void causal_window(const void *q, const void *k, const void *v, void *out,
                              int tokens, int width, int v_stride, hipStream_t s) {
    hipLaunchKernelGGL(window_kernel, dim3(tokens, 16), 128, 0, s,
                       (const B *)q, (const B *)k, (const B *)v, (B *)out, width, v_stride);
}

extern "C" void norm_apply(const void *x, const void *scale, const void *w, void *out, int n, int width,
                           int heads, int stride, hipStream_t stream) {
    hipLaunchKernelGGL(norm_apply_kernel, (n + 255) / 256, 256, 0, stream, (const B *)x, (const float *)scale,
                       (const B *)w, (B *)out, n, width, heads, stride);
}

extern "C" void rotary(const void *x, const void *c, const void *s, void *out, int pairs, int half, int heads,
                       hipStream_t stream) {
    hipLaunchKernelGGL(rotate_kernel, (pairs + 255) / 256, 256, 0, stream, (const B *)x, (const float *)c,
                       (const float *)s, (B *)out, pairs, half, heads);
}

extern "C" void conv(const void *x, const void *w, void *y, int rows, int width, int row_length,
                     hipStream_t s) {
    const int n = rows * width;
    hipLaunchKernelGGL(convolution_kernel, (n + 255) / 256, 256, 0, s, (const B *)x, (const B *)w, (B *)y,
                       width, n, row_length);
}
extern "C" void unpack(const void *p, void *y, int pairs, int base, const void *idx, const void *vals,
                       int count, hipStream_t s) {
    hipLaunchKernelGGL(unpack_kernel, (pairs + 255) / 256, 256, 0, s, (const uint8_t *)p, (B *)y, pairs,
                       base);
    if (count)
        hipLaunchKernelGGL(restore_kernel, (count + 255) / 256, 256, 0, s, (const int *)idx, (const B *)vals,
                           (B *)y, count, pairs * 2);
}
