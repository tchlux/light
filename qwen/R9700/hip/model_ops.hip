#include "light_runtime.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
extern "C" __global__ void light_rmsnorm_f32_kernel(float *out, const float *in,
                                                    const float *w,
                                                    uint32_t width, float eps) {
  uint32_t row = blockIdx.x, lane = threadIdx.x;
  __shared__ float s[256];
  float v = 0;
  for (uint32_t i = lane; i < width; i += 256u) {
    float x = in[(uint64_t)row * width + i];
    v = fmaf(x, x, v);
  }
  s[lane] = v;
  __syncthreads();
  for (uint32_t n = 128; n; n >>= 1) {
    if (lane < n)
      s[lane] += s[lane + n];
    __syncthreads();
  }
  float scale = rsqrtf(s[0] / (float)width + eps);
  for (uint32_t i = lane; i < width; i += 256u)
    out[(uint64_t)row * width + i] =
        in[(uint64_t)row * width + i] * scale * w[i];
}
extern "C" __global__ void light_add_f32_kernel(float *out, const float *a,
                                                const float *b, uint64_t n) {
  uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x;
  if (i < n)
    out[i] = a[i] + b[i];
}
extern "C" __global__ void light_silu_mul_f32_kernel(float *g, const float *u,
                                                     uint64_t n) {
  uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x;
  if (i < n) {
    float x = g[i];
    g[i] = (x / (1.0f + expf(-x))) * u[i];
  }
}
extern "C" __global__ void light_sigmoid_f32_kernel(float *x, uint64_t n) {
  uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x;
  if (i < n)
    x[i] = 1.0f / (1.0f + expf(-x[i]));
}
extern "C" __global__ void
light_delta_controls_kernel(float *decay, float *beta, const float *alpha,
                            const float *br, const float *a, const float *bias,
                            uint32_t rows) {
  uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x,
           n = (uint64_t)rows * 48u;
  if (i < n) {
    uint32_t h = i % 48u;
    float x = alpha[i] + bias[h], sp = x > 20.0f ? x : log1pf(expf(x));
    decay[i] = expf(a[h] * sp);
    beta[i] = 1.0f / (1.0f + expf(-br[i]));
  }
}
extern "C" __global__ void
light_delta_conv_split_kernel(float *q, float *k, float *v, float *state,
                              const float *mixed, const float *kernel,
                              uint32_t tokens, int clear, float eps) {
  uint32_t channel = blockIdx.x * 128u + threadIdx.x;
  if (channel >= 10240u)
    return;
  if (clear) {
    state[channel * 3u] = 0;
    state[channel * 3u + 1] = 0;
    state[channel * 3u + 2] = 0;
  }
  for (uint32_t t = 0; t < tokens; t++) {
    float x = mixed[(uint64_t)t * 10240u + channel];
    float y = state[channel * 3u] * kernel[channel * 4u] +
              state[channel * 3u + 1] * kernel[channel * 4u + 1] +
              state[channel * 3u + 2] * kernel[channel * 4u + 2] +
              x * kernel[channel * 4u + 3];
    state[channel * 3u] = state[channel * 3u + 1];
    state[channel * 3u + 1] = state[channel * 3u + 2];
    state[channel * 3u + 2] = x;
    y = y / (1.0f + expf(-y));
    if (channel < 2048u)
      q[(uint64_t)t * 2048u + channel] = y;
    else if (channel < 4096u)
      k[(uint64_t)t * 2048u + channel - 2048u] = y;
    else
      v[(uint64_t)t * 6144u + channel - 4096u] = y;
  }
}
extern "C" __global__ void light_delta_conv_split_batch_kernel(
    float *q, float *k, float *v, float *first_state,
    uint64_t state_stride_floats, const float *mixed, const float *kernel,
    uint32_t rows, float eps) {
  uint32_t channel = blockIdx.x * 128u + threadIdx.x, row = blockIdx.y;
  if (channel >= 10240u || row >= rows)
    return;
  float *state = first_state + (uint64_t)row * state_stride_floats;
  float x = mixed[(uint64_t)row * 10240u + channel];
  float y = state[channel * 3u] * kernel[channel * 4u] +
            state[channel * 3u + 1] * kernel[channel * 4u + 1] +
            state[channel * 3u + 2] * kernel[channel * 4u + 2] +
            x * kernel[channel * 4u + 3];
  state[channel * 3u] = state[channel * 3u + 1];
  state[channel * 3u + 1] = state[channel * 3u + 2];
  state[channel * 3u + 2] = x;
  y = y / (1.0f + expf(-y));
  if (channel < 2048u)
    q[(uint64_t)row * 2048u + channel] = y;
  else if (channel < 4096u)
    k[(uint64_t)row * 2048u + channel - 2048u] = y;
  else
    v[(uint64_t)row * 6144u + channel - 4096u] = y;
}
extern "C" __global__ void light_delta_conv_prefill_kernel(
    float *q, float *k, float *v, const float *state, const float *mixed,
    const float *kernel, uint32_t tokens, int clear) {
  uint32_t channel = blockIdx.x * 32u + threadIdx.x,
           t = blockIdx.y * 8u + threadIdx.y;
  if (channel >= 10240u || t >= tokens)
    return;
  float y = mixed[(uint64_t)t * 10240u + channel] * kernel[channel * 4u + 3];
  for (int j = 0; j < 3; j++) {
    int p = (int)t + j - 3;
    float x = p >= 0 ? mixed[(uint64_t)p * 10240u + channel]
                     : (clear ? 0.0f : state[(uint64_t)channel * 3u + p + 3]);
    y = fmaf(x, kernel[(uint64_t)channel * 4u + j], y);
  }
  y = y / (1.0f + expf(-y));
  if (channel < 2048u)
    q[(uint64_t)t * 2048u + channel] = y;
  else if (channel < 4096u)
    k[(uint64_t)t * 2048u + channel - 2048u] = y;
  else
    v[(uint64_t)t * 6144u + channel - 4096u] = y;
}
extern "C" __global__ void light_delta_conv_state_kernel(float *state,
                                                         const float *mixed,
                                                         uint32_t tokens) {
  uint32_t channel = blockIdx.x * 256u + threadIdx.x;
  if (channel >= 10240u)
    return;
  state[(uint64_t)channel * 3u] =
      mixed[(uint64_t)(tokens - 3u) * 10240u + channel];
  state[(uint64_t)channel * 3u + 1u] =
      mixed[(uint64_t)(tokens - 2u) * 10240u + channel];
  state[(uint64_t)channel * 3u + 2u] =
      mixed[(uint64_t)(tokens - 1u) * 10240u + channel];
}
extern "C" __global__ void light_delta_l2_kernel(float *x, uint32_t vectors,
                                                 float eps) {
  uint32_t row = blockIdx.x, lane = threadIdx.x;
  __shared__ float s[128];
  float v = x[(uint64_t)row * 128u + lane];
  s[lane] = v * v;
  __syncthreads();
  for (uint32_t n = 64; n; n >>= 1) {
    if (lane < n)
      s[lane] += s[lane + n];
    __syncthreads();
  }
  x[(uint64_t)row * 128u + lane] = v * rsqrtf(s[0] + eps);
}
extern "C" __global__ void
light_delta_norm_gate_kernel(float *out, const float *in, const float *z,
                             const float *w, float eps) {
  uint32_t row = blockIdx.x, lane = threadIdx.x;
  __shared__ float s[128];
  float x = in[(uint64_t)row * 128u + lane];
  s[lane] = x * x;
  __syncthreads();
  for (uint32_t n = 64; n; n >>= 1) {
    if (lane < n)
      s[lane] += s[lane + n];
    __syncthreads();
  }
  float g = z[(uint64_t)row * 128u + lane];
  g = g / (1.0f + expf(-g));
  out[(uint64_t)row * 128u + lane] =
      x * rsqrtf(s[0] / 128.0f + eps) * w[lane] * g;
}
extern "C" __global__ void light_attn_split_q_gate_kernel(float *q, float *g,
                                                          const float *j,
                                                          uint32_t rows) {
  uint32_t d = blockIdx.x * 256u + threadIdx.x, row = blockIdx.y;
  if (row < rows && d < 6144u) {
    uint32_t h = d >> 8, x = d & 255u;
    q[(uint64_t)row * 6144u + d] = j[(uint64_t)row * 12288u + h * 512u + x];
    g[(uint64_t)row * 6144u + d] =
        j[(uint64_t)row * 12288u + h * 512u + 256u + x];
  }
}
extern "C" __global__ void
light_mrope_text_kernel(float *out, const float *in, uint32_t rows,
                        uint32_t heads, uint32_t base, float rope_base) {
  uint32_t pair = threadIdx.x, bh = blockIdx.x, row = bh / heads;
  if (row >= rows)
    return;
  uint64_t off = (uint64_t)bh * 256u;
  if (pair < 32u) {
    float theta = (float)(base + row) *
                  powf(rope_base, -2.0f * (float)pair / 64.0f),
          c = cosf(theta), s = sinf(theta), a = in[off + pair],
          b = in[off + pair + 32u];
    out[off + pair] = a * c - b * s;
    out[off + pair + 32u] = a * s + b * c;
  }
  for (uint32_t d = pair + 64u; d < 256u; d += 32u)
    out[off + d] = in[off + d];
}
extern "C" __global__ void
light_mrope_text_same_position_kernel(float *out, const float *in,
                                      uint32_t rows, uint32_t heads,
                                      uint32_t position, float rope_base) {
  uint32_t pair = threadIdx.x, bh = blockIdx.x, row = bh / heads;
  if (row >= rows)
    return;
  uint64_t off = (uint64_t)bh * 256u;
  if (pair < 32u) {
    float theta =
              (float)position * powf(rope_base, -2.0f * (float)pair / 64.0f),
          c = cosf(theta), s = sinf(theta), a = in[off + pair],
          b = in[off + pair + 32u];
    out[off + pair] = a * c - b * s;
    out[off + pair + 32u] = a * s + b * c;
  }
  for (uint32_t d = pair + 64u; d < 256u; d += 32u)
    out[off + d] = in[off + d];
}
extern "C" __global__ void
light_mrope_text_positions_kernel(float *out, const float *in, uint32_t rows,
                                  uint32_t heads, const uint32_t *positions,
                                  uint32_t active_mask, float rope_base) {
  uint32_t pair = threadIdx.x, bh = blockIdx.x, row = bh / heads;
  if (row >= rows || !(active_mask & (1u << row)))
    return;
  uint64_t off = (uint64_t)bh * 256u;
  if (pair < 32u) {
    float theta = (float)positions[row] *
                  powf(rope_base, -2.0f * (float)pair / 64.0f),
          c = cosf(theta), s = sinf(theta), a = in[off + pair],
          b = in[off + pair + 32u];
    out[off + pair] = a * c - b * s;
    out[off + pair + 32u] = a * s + b * c;
  }
  for (uint32_t d = pair + 64u; d < 256u; d += 32u)
    out[off + d] = in[off + d];
}
extern "C" __global__ void
light_mrope_visual_kernel(float *out, const float *in, uint32_t rows,
                          uint32_t heads, const uint32_t *positions,
                          float rope_base) {
  uint32_t pair = threadIdx.x, bh = blockIdx.x, row = bh / heads;
  if (row >= rows)
    return;
  uint64_t off = (uint64_t)bh * 256u;
  if (pair < 32u) {
    uint32_t section = pair < 11u ? 0u : (pair < 22u ? 1u : 2u);
    float theta = (float)positions[(uint64_t)section * rows + row] *
                  powf(rope_base, -2.0f * (float)pair / 64.0f),
          c = cosf(theta), s = sinf(theta), a = in[off + pair],
          b = in[off + pair + 32u];
    out[off + pair] = a * c - b * s;
    out[off + pair + 32u] = a * s + b * c;
  }
  for (uint32_t d = pair + 64u; d < 256u; d += 32u)
    out[off + d] = in[off + d];
}
static __device__ __forceinline__ uint16_t f16bits(float x) {
  return __builtin_bit_cast(uint16_t, (_Float16)x);
}
extern "C" __global__ void
light_q8kv_store_native_kernel(float *cache, const float *k, const float *v,
                               uint32_t rows, uint32_t base,
                               uint32_t capacity) {
  uint32_t z = blockIdx.x, type = z / (rows * 4u * 8u),
           rkh = z % (rows * 4u * 8u), row = rkh / (4u * 8u),
           kh = (rkh / 8u) & 3u, group = rkh & 7u, lane = threadIdx.x;
  if (lane >= 32u)
    return;
  const float *src = type ? v : k;
  uint64_t so = ((uint64_t)row * 4u + kh) * 256u + group * 32u;
  uint16_t *values = (uint16_t *)cache;
  uint32_t pos = base + row;
  uint64_t vi =
      (((uint64_t)type * 4u + kh) * capacity + pos) * 256u + group * 32u + lane;
  values[vi] = f16bits(src[so + lane]);
}
static __device__ __forceinline__ float fromh(uint16_t u) {
  return (float)__builtin_bit_cast(_Float16, u);
}
template<bool split> static __device__ __forceinline__ void light_q8_attention_native_kernel_body(float *out, const float *q,
                                              const float *cache, uint32_t rows,
                                              uint32_t base,
                                              uint32_t capacity, const float *prefix, uint32_t shared) {
  // One wave owns one query head. Keeping Q and the accumulator in registers
  // avoids the six-head serial loop and exposes six times as many waves.
  // Keep the original dot, softmax and value accumulation order per head.
  const uint32_t row = blockIdx.x / 24u, qh = blockIdx.x % 24u,
                 kh = qh / 6u, lane = threadIdx.x,
                 context = base + row + 1u;
  const uint16_t *values = (const uint16_t *)cache;
  float mx = -3.402823466e38f, den = 0.0f, query[8], acc[8];
#pragma unroll
  for (uint32_t j = 0; j < 8; j++) {
    query[j] = q[((uint64_t)row * 24u + qh) * 256u + lane + j * 32u];
    acc[j] = 0.0f;
  }
  for (uint32_t n = 0; n < context; n++) {
    const bool prior = split && n < shared;
    const uint32_t pitch = prior ? shared : capacity, pos = prior ? n : n - shared;
    const uint16_t *source = prior ? (const uint16_t *)prefix : values;
    float vv[8], dot = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 8; j++) {
      uint32_t d = lane + j * 32u;
      uint64_t ki = ((uint64_t)kh * pitch + pos) * 256u + d,
               vi = (((uint64_t)4u + kh) * pitch + pos) * 256u + d;
      float kk = fromh(source[ki]);
      vv[j] = fromh(source[vi]);
      dot += query[j] * kk;
    }
    for (uint32_t s = 16; s; s >>= 1)
      dot += __shfl_down(dot, s, 32);
    const float score = __shfl(dot, 0, 32) * 0.0625f,
                nm = fmaxf(mx, score), aa = expf(mx - nm), ww = expf(score - nm);
    den = den * aa + ww;
    mx = nm;
#pragma unroll
    for (uint32_t j = 0; j < 8; j++)
      acc[j] = fmaf(vv[j], ww, __fmul_rn(acc[j], aa));
  }
#pragma unroll
  for (uint32_t j = 0; j < 8; j++)
    out[((uint64_t)row * 24u + qh) * 256u + lane + j * 32u] = acc[j] / den;
}
extern "C" __global__ __launch_bounds__(32) void light_q8_attention_native_kernel(float *out, const float *q,
                                              const float *cache, uint32_t rows,
                                              uint32_t base,
                                              uint32_t capacity) {
  light_q8_attention_native_kernel_body<false>(
      out, q, cache, rows, base, capacity, nullptr, 0);
}
extern "C" __global__ __launch_bounds__(32) void light_q8_attention_split_kernel(float *out, const float *q,
                                              const float *cache, uint32_t rows,
                                              uint32_t base,
                                              uint32_t capacity, const float *prefix, uint32_t shared) {
  light_q8_attention_native_kernel_body<true>(
      out, q, cache, rows, base, capacity, prefix, shared);
}

// Adjacent query heads share the same physical K/V head (six to one).
// Reuse its loads across two or three independent, ordered FP32 softmaxes.
template<unsigned heads>
__global__ __launch_bounds__(128) void light_attention_shared_heads_kernel(
    float *out, const float *query, const uint16_t *cache, unsigned rows,
    unsigned base, unsigned capacity) {
  constexpr unsigned waves = 4;
  const unsigned group = blockIdx.x * waves + threadIdx.x / 32u;
  const unsigned row = group / (24u / heads), head = group % (24u / heads) * heads;
  if (row >= rows) return;
  const unsigned lane = threadIdx.x % 32u;
  const uint64_t qi = (uint64_t(row) * 24u + head) * 256u + lane;
  const uint16_t *keys = cache + uint64_t(head / 6u) * capacity * 256u + lane;
  const uint16_t *values = keys + uint64_t(4) * capacity * 256u;
  float q[heads][8], acc[heads][8] = {}, maximum[heads], denominator[heads] = {};
#pragma unroll
  for (unsigned h = 0; h < heads; ++h) {
    maximum[h] = -3.402823466e38f;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) q[h][j] = query[qi + h*256u + j*32u];
  }
  for (unsigned pos = 0; pos < base + row + 1u; ++pos) {
    float dot[heads] = {}, value[8];
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
      const float key = fromh(keys[pos*256u + j*32u]);
      value[j] = fromh(values[pos*256u + j*32u]);
#pragma unroll
      for (unsigned h = 0; h < heads; ++h) dot[h] = fmaf(q[h][j], key, dot[h]);
    }
#pragma unroll
    for (unsigned h = 0; h < heads; ++h) {
#pragma unroll
      for (unsigned offset = 16; offset; offset >>= 1)
        dot[h] += __shfl_down(dot[h], offset, 32);
      const float score = __shfl(dot[h], 0, 32) * 0.0625f;
      const float next = fmaxf(maximum[h], score), weight = expf(score - next);
      // Between records the baseline scale is exactly exp(0) = 1.
      if (next == maximum[h]) {
        denominator[h] += weight;
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) acc[h][j] = fmaf(value[j], weight, acc[h][j]);
      } else {
        const float scale = expf(maximum[h] - next);
        denominator[h] = fmaf(denominator[h], scale, weight);
#pragma unroll
        for (unsigned j = 0; j < 8; ++j)
          acc[h][j] = fmaf(value[j], weight, __fmul_rn(acc[h][j], scale));
        maximum[h] = next;
      }
    }
  }
#pragma unroll
  for (unsigned h = 0; h < heads; ++h)
#pragma unroll
    for (unsigned j = 0; j < 8; ++j)
      out[qi + h*256u + j*32u] = acc[h][j] / denominator[h];
}

extern "C" hipError_t light_attention_shared_heads_launch(float *out, const float *q,
    const float *kv, unsigned rows, unsigned base, unsigned capacity, hipStream_t stream) {
  const auto *cache = reinterpret_cast<const uint16_t *>(kv);
  if (rows < 192u)
    light_attention_shared_heads_kernel<2><<<rows * 3u, 128, 0, stream>>>(out, q, cache, rows, base, capacity);
  else
    light_attention_shared_heads_kernel<3><<<rows * 2u, 128, 0, stream>>>(out, q, cache, rows, base, capacity);
  return hipGetLastError();
}

// Bound the score/factor tiles to 16 KiB. Four waves compute independent Q.K
// scores. A maximum scan exposes parallel softmax factors; 128 threads then
// consume values in causal order without changing any FP32 sum reduction.
extern "C" __global__ __launch_bounds__(128, 2)
void light_q8_attention_short_kernel(float *out, const float *q,
                                    const float *cache, uint32_t rows,
                                    uint32_t base, uint32_t capacity) {
  __shared__ float scores[2048], rescale[2048], wave_max[4];
  const uint32_t row = blockIdx.x / 24u, qh = blockIdx.x % 24u,
                 kh = qh / 6u, tid = threadIdx.x, lane = tid & 31u,
                 wave = tid >> 5, context = base + row + 1u;
  const uint16_t *values = (const uint16_t *)cache;
  float query[8];
#pragma unroll
  for (uint32_t j = 0; j < 8; ++j)
    query[j] = q[((uint64_t)row * 24u + qh) * 256u + lane + j * 32u];
  float previous_max = -3.402823466e38f, den = 0.0f, acc[2] = {};
  // Carry the ordered softmax and value state across bounded LDS windows.
  for (uint32_t offset = 0; offset < context; offset += 2048u) {
    const uint32_t length = min(2048u, context - offset);
    for (uint32_t n = wave; n < length; n += 4u) {
      float dot = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j)
        dot += query[j] * fromh(values[((uint64_t)kh * capacity + offset + n) * 256u + lane + j * 32u]);
      for (uint32_t s = 16; s; s >>= 1)
        dot += __shfl_down(dot, s, 32);
      if (lane == 0u) scores[n] = dot * 0.0625f;
    }
    __syncthreads();
    // A maximum scan is exact: it only selects existing FP32 scores. Compute
    // the two exponential factors in parallel, then retain the baseline's
    // sequential denominator and value recurrences below.
    for (uint32_t begin = 0; begin < length; begin += 128u) {
      const uint32_t n = begin + tid;
      const float score = n < length ? scores[n] : -3.402823466e38f;
      float prefix = score;
      for (uint32_t offset = 1; offset < 32; offset <<= 1) {
        const float earlier = __shfl_up(prefix, offset, 32);
        if (lane >= offset) prefix = fmaxf(prefix, earlier);
      }
      if (lane == 31u) wave_max[wave] = prefix;
      __syncthreads();
      float before_wave = previous_max;
      for (uint32_t w = 0; w < wave; ++w) before_wave = fmaxf(before_wave, wave_max[w]);
      const float inclusive = fmaxf(before_wave, prefix);
      const float preceding = __shfl_up(prefix, 1, 32);
      const float before = lane ? fmaxf(before_wave, preceding) : before_wave;
      if (n < length) {
        scores[n] = expf(score - inclusive);
        rescale[n] = expf(before - inclusive);
      }
      for (uint32_t w = 0; w < 4; ++w) previous_max = fmaxf(previous_max, wave_max[w]);
      __syncthreads();
    }
    for (uint32_t begin = 0; begin < length; begin += 8u) {
      float value[8][2], alpha[8], weight[8];
#pragma unroll
      for (uint32_t t = 0; t < 8u; ++t) {
        const uint32_t n = begin + t;
        if (n >= length) break;
        alpha[t] = rescale[n];
        weight[t] = scores[n];
#pragma unroll
        for (uint32_t j = 0; j < 2; ++j)
          value[t][j] = fromh(values[((uint64_t)(4u + kh) * capacity + offset + n) * 256u + tid + j * 128u]);
      }
#pragma unroll
      for (uint32_t t = 0; t < 8u; ++t) {
        if (begin + t >= length) break;
        den = fmaf(den, alpha[t], weight[t]);
#pragma unroll
        for (uint32_t j = 0; j < 2; ++j)
          acc[j] = fmaf(value[t][j], weight[t], __fmul_rn(acc[j], alpha[t]));
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (uint32_t j = 0; j < 2; ++j)
    out[((uint64_t)row * 24u + qh) * 256u + tid + j * 128u] = acc[j] / den;
}
extern "C" __global__ void light_attn_gate_f32_kernel(float *x, const float *g,
                                                      uint64_t n) {
  uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x;
  if (i < n)
    x[i] *= 1.0f / (1.0f + expf(-g[i]));
}
extern "C" __global__ void light_round_f16_f32_kernel(float *x, uint64_t n) {
  uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x;
  if (i < n)
    x[i] = (float)(_Float16)x[i];
}
extern "C" __global__ void light_cast_f16_kernel(uint16_t *out, const float *x,
                                                 uint64_t n) {
  uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x;
  if (i < n)
    out[i] = __builtin_bit_cast(uint16_t, (_Float16)x[i]);
}
extern "C" __global__ void light_cast_f16_pair_kernel(uint16_t *hi,
                                                      uint16_t *lo,
                                                      const float *x,
                                                      uint64_t n) {
  uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x;
  if (i < n) {
    _Float16 h = (_Float16)x[i];
    hi[i] = __builtin_bit_cast(uint16_t, h);
    lo[i] = __builtin_bit_cast(uint16_t, (_Float16)(x[i] - (float)h));
  }
}
struct light_residual_ds4_block {
  __half2 ds[4];
  int8_t q[128];
};
struct light_residual_d4_block {
  float d[4];
  int8_t q[128];
};
extern "C" __global__ void
light_q8_residual_f32_kernel(float *out, const float *in,
                             const unsigned char *packed, uint32_t m,
                             uint32_t k) {
  uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x,
           total = (uint64_t)m * k;
  if (i >= total)
    return;
  uint32_t row = (uint32_t)(i / k), kk = (uint32_t)(i - row * (uint64_t)k),
           kb = kk >> 7, g = (kk & 127u) >> 5;
  const light_residual_ds4_block &b =
      ((const light_residual_ds4_block *)packed)[(uint64_t)kb * m + row];
  out[i] = in[i] - __half2float(__low2half(b.ds[g])) * (float)b.q[kk & 127u];
}
extern "C" __global__ void
light_q8_d4_residual_f32_kernel(float *out, const float *in,
                                const unsigned char *packed, uint32_t m,
                                uint32_t k) {
  uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x,
           total = (uint64_t)m * k;
  if (i >= total)
    return;
  uint32_t row = (uint32_t)(i / k), kk = (uint32_t)(i - row * (uint64_t)k),
           kb = kk >> 7, g = (kk & 127u) >> 5;
  const light_residual_d4_block &b =
      ((const light_residual_d4_block *)packed)[(uint64_t)kb * m + row];
  out[i] = in[i] - b.d[g] * (float)b.q[kk & 127u];
}
extern "C" __global__ void light_q8_zero_sums_kernel(unsigned char *packed,
                                                     uint64_t blocks) {
  uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x;
  if (i >= blocks)
    return;
  light_residual_ds4_block &b = ((light_residual_ds4_block *)packed)[i];
  for (unsigned g = 0; g < 4u; ++g)
    b.ds[g] = __halves2half2(__low2half(b.ds[g]), __float2half(0.0f));
}
extern "C" __global__ void
light_q8_sum_correction_kernel(unsigned char *second, const float *in,
                               const unsigned char *first, uint32_t m,
                               uint32_t k) {
  uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x,
           total = (uint64_t)m * (k >> 7) * 4u;
  if (i >= total)
    return;
  uint32_t g = (uint32_t)(i & 3u), block = (uint32_t)(i >> 2), row = block % m,
           kb = block / m;
  float sum = 0.0f;
  const float *x = in + (uint64_t)row * k + kb * 128u + g * 32u;
  for (unsigned j = 0; j < 32u; ++j)
    sum += x[j];
  const light_residual_ds4_block &a =
      ((const light_residual_ds4_block *)first)[block];
  light_residual_ds4_block &b = ((light_residual_ds4_block *)second)[block];
  b.ds[g] =
      __halves2half2(__low2half(b.ds[g]),
                     __float2half(sum - __half2float(__high2half(a.ds[g]))));
}
extern "C" __global__ void
light_q8_interleave_rows_kernel(unsigned char *out, const unsigned char *first,
                                const unsigned char *second, uint32_t m,
                                uint32_t k) {
  uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x,
           total = (uint64_t)(k >> 7) * m * 2u * 9u;
  if (i >= total)
    return;
  uint32_t word = (uint32_t)(i % 9u);
  uint64_t br = i / 9u;
  uint32_t row = (uint32_t)(br % (m * 2u));
  uint64_t kb = br / (m * 2u);
  const unsigned char *src =
      (row < m ? first : second) + (kb * m + (row < m ? row : row - m)) * 144u;
  ((uint4 *)out)[i] = ((const uint4 *)src)[word];
}

template<bool split> static __device__ __forceinline__ void light_attention_native_tile_kernel_body(
    float *partial, const float *q, const float *cache, uint32_t context,
    uint32_t tiles, uint32_t capacity, const float *prefix, uint32_t shared) {
  const uint32_t z = blockIdx.x, tile = z % tiles, group = z / tiles,
                 kh = group >> 1, hbase = (group & 1u) * 3u, lane = threadIdx.x,
                 begin = tile * 256u, end = min(context, begin + 256u);
  const uint32_t origin = split && begin >= shared ? shared : 0;
  if (split && begin < shared) { cache = prefix; capacity = shared; }
  const uint16_t *values = (const uint16_t *)cache;
  float mx[3] = {-3.402823466e38f, -3.402823466e38f, -3.402823466e38f};
  float den[3] = {0, 0, 0}, acc[3][8] = {{0}};
  for (uint32_t pos = begin; pos < end; ++pos) {
    float dot[3] = {0, 0, 0}, vv[8];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
      const uint32_t d = lane + j * 32u;
      const uint64_t ki = ((uint64_t)kh * capacity + (pos - origin)) * 256u + d;
      const uint64_t vi = (((uint64_t)4u + kh) * capacity + (pos - origin)) * 256u + d;
      const float kk = fromh(values[ki]);
      vv[j] = fromh(values[vi]);
#pragma unroll
      for (uint32_t h = 0; h < 3u; ++h)
        dot[h] += q[(uint64_t)(kh * 6u + hbase + h) * 256u + d] * kk;
    }
#pragma unroll
    for (uint32_t step = 16u; step; step >>= 1u)
      for (uint32_t h = 0; h < 3u; ++h)
        dot[h] += __shfl_down(dot[h], step, 32);
#pragma unroll
    for (uint32_t h = 0; h < 3u; ++h) {
      const float score = __shfl(dot[h], 0, 32) * 0.0625f;
      const float nm = fmaxf(mx[h], score), a = expf(mx[h] - nm),
                  w = expf(score - nm);
      den[h] = den[h] * a + w;
      mx[h] = nm;
#pragma unroll
      for (uint32_t j = 0; j < 8u; ++j)
        acc[h][j] = acc[h][j] * a + vv[j] * w;
    }
  }
#pragma unroll
  for (uint32_t h = 0; h < 3u; ++h) {
    const uint32_t qh = kh * 6u + hbase + h;
    const uint64_t at = (((uint64_t)qh * tiles + tile) * 32u + lane) * 10u;
    partial[at] = mx[h];
    partial[at + 1u] = den[h];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j)
      partial[at + 2u + j] = acc[h][j];
  }
}
extern "C" __global__ __launch_bounds__(32) void light_attention_native_tile_kernel(
    float *partial, const float *q, const float *cache, uint32_t context,
    uint32_t tiles, uint32_t capacity) {
  light_attention_native_tile_kernel_body<false>(
      partial, q, cache, context, tiles, capacity, nullptr, 0);
}
extern "C" __global__ __launch_bounds__(32) void light_attention_split_tile_kernel(
    float *partial, const float *q, const float *cache, uint32_t context,
    uint32_t tiles, uint32_t capacity, const float *prefix, uint32_t shared) {
  light_attention_native_tile_kernel_body<true>(
      partial, q, cache, context, tiles, capacity, prefix, shared);
}

extern "C" __global__
__launch_bounds__(32) void light_attention_native_merge_kernel(
    float *out, const float *partial, uint32_t tiles) {
  const uint32_t qh = blockIdx.x, lane = threadIdx.x;
  float mx = -3.402823466e38f, den = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint32_t tile = 0; tile < tiles; ++tile) {
    const uint64_t at = (((uint64_t)qh * tiles + tile) * 32u + lane) * 10u;
    mx = fmaxf(mx, partial[at]);
  }
  for (uint32_t tile = 0; tile < tiles; ++tile) {
    const uint64_t at = (((uint64_t)qh * tiles + tile) * 32u + lane) * 10u;
    const float a = expf(partial[at] - mx);
    den += partial[at + 1u] * a;
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j)
      acc[j] += partial[at + 2u + j] * a;
  }
#pragma unroll
  for (uint32_t j = 0; j < 8u; ++j)
    out[(uint64_t)qh * 256u + lane + j * 32u] = acc[j] / den;
}

extern "C" __global__
__launch_bounds__(32) void light_attention_native_tile_batch_kernel(
    float *partial, const float *q, const float *first_cache,
    uint64_t cache_stride_bytes, uint32_t context, uint32_t tiles,
    uint32_t capacity) {
  const uint32_t row = blockIdx.y, z = blockIdx.x, tile = z % tiles,
                 group = z / tiles, kh = group >> 1, hbase = (group & 1u) * 3u,
                 lane = threadIdx.x, begin = tile * 256u,
                 end = min(context, begin + 256u);
  const uint16_t *values =
      (const uint16_t *)((const unsigned char *)first_cache +
                         (uint64_t)row * cache_stride_bytes);
  const float *qr = q + (uint64_t)row * 6144u;
  const uint64_t row_partial = (uint64_t)row * 24u * tiles * 32u * 10u;
  float mx[3] = {-3.402823466e38f, -3.402823466e38f, -3.402823466e38f};
  float den[3] = {0, 0, 0}, acc[3][8] = {{0}};
  for (uint32_t pos = begin; pos < end; ++pos) {
    float dot[3] = {0, 0, 0}, vv[8];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
      const uint32_t d = lane + j * 32u;
      const uint64_t ki = ((uint64_t)kh * capacity + pos) * 256u + d;
      const uint64_t vi = (((uint64_t)4u + kh) * capacity + pos) * 256u + d;
      const float kk = fromh(values[ki]);
      vv[j] = fromh(values[vi]);
#pragma unroll
      for (uint32_t h = 0; h < 3u; ++h)
        dot[h] += qr[(uint64_t)(kh * 6u + hbase + h) * 256u + d] * kk;
    }
#pragma unroll
    for (uint32_t step = 16u; step; step >>= 1u)
      for (uint32_t h = 0; h < 3u; ++h)
        dot[h] += __shfl_down(dot[h], step, 32);
#pragma unroll
    for (uint32_t h = 0; h < 3u; ++h) {
      const float score = __shfl(dot[h], 0, 32) * 0.0625f;
      const float nm = fmaxf(mx[h], score), a = expf(mx[h] - nm),
                  w = expf(score - nm);
      den[h] = den[h] * a + w;
      mx[h] = nm;
#pragma unroll
      for (uint32_t j = 0; j < 8u; ++j)
        acc[h][j] = acc[h][j] * a + vv[j] * w;
    }
  }
#pragma unroll
  for (uint32_t h = 0; h < 3u; ++h) {
    const uint32_t qh = kh * 6u + hbase + h;
    const uint64_t at =
        row_partial + (((uint64_t)qh * tiles + tile) * 32u + lane) * 10u;
    partial[at] = mx[h];
    partial[at + 1u] = den[h];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j)
      partial[at + 2u + j] = acc[h][j];
  }
}

struct light_attention_row_descriptor_device {
  const float *cache;
  uint32_t capacity;
  uint32_t context;
};
// One block computes the same 256-key partial as the serial wave, for one
// query head. Independent dots and prefix maxima can run in parallel. Keep
// the ordered denominator and value recurrences before the existing merge.
extern "C" __global__ __launch_bounds__(128)
void light_attention_parallel_tile_kernel(float *partial, const float *q,
    const float *cache, uint32_t capacity, uint32_t context, uint32_t tiles,
    const light_attention_row_descriptor_device *descriptors, uint32_t mask, uint32_t bias) {
  const uint32_t row=blockIdx.y, head=blockIdx.x/tiles, tile=blockIdx.x%tiles;
  if (!(mask & (1u<<row))) return;
  if (descriptors) {
    const auto desc=descriptors[row];
    cache=desc.cache; capacity=desc.capacity; context=desc.context+bias;
  }
  const uint32_t tid=threadIdx.x, lane=tid%32, wave=tid/32, begin=tile*256;
  const uint32_t count=context>begin ? min(context-begin,256u) : 0u;
  const auto *keys=(const uint16_t *)cache+(uint64_t(head/6)*capacity+begin)*256;
  const auto *values=keys+uint64_t(4)*capacity*256;
  const float *query=q+(uint64_t(row)*24+head)*256;
  __shared__ float score[256], alpha[256], maxima[4];
  float qry[8];
  #pragma unroll
  for (unsigned j=0;j<8;++j) qry[j]=query[j*32+lane];
  for (unsigned pos=wave;pos<count;pos+=4) {
    float dot=0;
    #pragma unroll
    for (unsigned j=0;j<8;++j) dot+=qry[j]*fromh(keys[pos*256+j*32+lane]);
    #pragma unroll
    for (unsigned s=16;s;s>>=1) dot+=__shfl_down(dot,s,32);
    if (!lane) score[pos]=dot*0.0625f;
  }
  __syncthreads();
  float mx=-3.402823466e38f;
  for (unsigned i=0;i<count;i+=128) {
    const unsigned pos=i+tid;
    const float x=pos<count ? score[pos] : -3.402823466e38f;
    float prefix=x;
    #pragma unroll
    for (unsigned s=1;s<32;s*=2) {
      const float earlier=__shfl_up(prefix,s,32);
      if (lane>=s) prefix=fmaxf(prefix,earlier);
    }
    if (lane==31) maxima[wave]=prefix;
    __syncthreads();
    float prior=mx;
    for (unsigned w=0;w<wave;++w) prior=fmaxf(prior,maxima[w]);
    const float prev=__shfl_up(prefix,1,32), next=fmaxf(prior,prefix);
    if (pos<count) {
      alpha[pos]=expf((lane ? fmaxf(prior,prev) : prior)-next);
      score[pos]=expf(x-next);
    }
    #pragma unroll
    for (unsigned w=0;w<4;++w) mx=fmaxf(mx,maxima[w]);
    __syncthreads();
  }
  float den=0, lo=0, hi=0;
  for (unsigned pos=0;pos<count;++pos) {
    const float a=alpha[pos], w=score[pos];
    den=den*a+w;
    lo=fmaf(fromh(values[pos*256+tid]),w,__fmul_rn(lo,a));
    hi=fmaf(fromh(values[pos*256+tid+128]),w,__fmul_rn(hi,a));
  }
  const uint64_t at=(((uint64_t(row)*24+head)*tiles+tile)*32+lane)*10;
  if (!wave) { partial[at]=mx; partial[at+1]=den; }
  partial[at+2+wave]=lo;
  partial[at+6+wave]=hi;
}
extern "C" __global__ void light_prepare_attention_descriptors_kernel(
    light_attention_row_descriptor_device *descriptor,
    const unsigned char *arena, const uint32_t *bases,
    const uint32_t *capacities, const uint32_t *contexts, uint32_t rows,
    uint32_t active_mask, uint32_t ordinal) {
  uint32_t row = threadIdx.x;
  if (row >= rows)
    return;
  if (!(active_mask & (1u << row))) {
    descriptor[row] = {nullptr, 0u, 0u};
    return;
  }
  uint64_t request = (uint64_t)bases[row] * 65536u;
  uint64_t layer = (uint64_t)ordinal * capacities[row] * 4096u;
  descriptor[row] = {(const float *)(arena + request + layer), capacities[row],
                     contexts[row]};
}
extern "C" __global__ void light_q8kv_store_descriptor_kernel(
    const light_attention_row_descriptor_device *descriptor, const float *k,
    const float *v, uint32_t rows, uint32_t active_mask) {
  uint32_t z = blockIdx.x, type = z / (rows * 4u * 8u),
           rkh = z % (rows * 4u * 8u), row = rkh / (4u * 8u),
           kh = (rkh / 8u) & 3u, group = rkh & 7u, lane = threadIdx.x;
  if (lane >= 32u || !(active_mask & (1u << row)))
    return;
  const auto dsc = descriptor[row];
  const float *src = type ? v : k;
  uint64_t so = ((uint64_t)row * 4u + kh) * 256u + group * 32u;
  uint16_t *values = (uint16_t *)dsc.cache;
  uint64_t at =
      (((uint64_t)type * 4u + kh) * dsc.capacity + dsc.context) * 256u +
      group * 32u + lane;
  values[at] = f16bits(src[so + lane]);
}
extern "C" __global__
__launch_bounds__(32) void light_attention_native_tile_descriptor_kernel(
    float *partial, const float *q,
    const light_attention_row_descriptor_device *descriptor, uint32_t tiles,
    uint32_t active_mask, uint32_t context_bias) {
  const uint32_t row = blockIdx.y, z = blockIdx.x, tile = z % tiles,
                 group = z / tiles, kh = group >> 1, hbase = (group & 1u) * 3u,
                 lane = threadIdx.x;
  if (!(active_mask & (1u << row)))
    return;
  const light_attention_row_descriptor_device dsc = descriptor[row];
  const uint32_t context = dsc.context + context_bias;
  const uint32_t begin = tile * 256u, end = min(context, begin + 256u);
  const uint16_t *values = (const uint16_t *)dsc.cache;
  const float *qr = q + (uint64_t)row * 6144u;
  const uint64_t row_partial = (uint64_t)row * 24u * tiles * 32u * 10u;
  float mx[3] = {-3.402823466e38f, -3.402823466e38f, -3.402823466e38f};
  float den[3] = {0, 0, 0}, acc[3][8] = {{0}};
  for (uint32_t pos = begin; pos < end; ++pos) {
    float dot[3] = {0, 0, 0}, vv[8];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
      const uint32_t dim = lane + j * 32u;
      const uint64_t ki = ((uint64_t)kh * dsc.capacity + pos) * 256u + dim;
      const uint64_t vi =
          (((uint64_t)4u + kh) * dsc.capacity + pos) * 256u + dim;
      const float kk = fromh(values[ki]);
      vv[j] = fromh(values[vi]);
#pragma unroll
      for (uint32_t h = 0; h < 3u; ++h)
        dot[h] += qr[(uint64_t)(kh * 6u + hbase + h) * 256u + dim] * kk;
    }
#pragma unroll
    for (uint32_t step = 16u; step; step >>= 1u)
      for (uint32_t h = 0; h < 3u; ++h)
        dot[h] += __shfl_down(dot[h], step, 32);
#pragma unroll
    for (uint32_t h = 0; h < 3u; ++h) {
      const float score = __shfl(dot[h], 0, 32) * 0.0625f,
                  nm = fmaxf(mx[h], score), a = expf(mx[h] - nm),
                  w = expf(score - nm);
      den[h] = den[h] * a + w;
      mx[h] = nm;
      for (uint32_t j = 0; j < 8u; ++j)
        acc[h][j] = acc[h][j] * a + vv[j] * w;
    }
  }
#pragma unroll
  for (uint32_t h = 0; h < 3u; ++h) {
    const uint32_t qh = kh * 6u + hbase + h;
    const uint64_t at =
        row_partial + (((uint64_t)qh * tiles + tile) * 32u + lane) * 10u;
    partial[at] = mx[h];
    partial[at + 1u] = den[h];
    for (uint32_t j = 0; j < 8u; ++j)
      partial[at + 2u + j] = acc[h][j];
  }
}

extern "C" __global__
__launch_bounds__(32) void light_attention_native_merge_batch_kernel(
    float *out, const float *partial, uint32_t tiles, uint32_t active_mask) {
  const uint32_t row = blockIdx.y, qh = blockIdx.x, lane = threadIdx.x;
  if (!(active_mask & (1u << row)))
    return;
  const uint64_t row_partial = (uint64_t)row * 24u * tiles * 32u * 10u;
  float mx = -3.402823466e38f, den = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint32_t tile = 0; tile < tiles; ++tile) {
    const uint64_t at =
        row_partial + (((uint64_t)qh * tiles + tile) * 32u + lane) * 10u;
    mx = fmaxf(mx, partial[at]);
  }
  for (uint32_t tile = 0; tile < tiles; ++tile) {
    const uint64_t at =
        row_partial + (((uint64_t)qh * tiles + tile) * 32u + lane) * 10u;
    const float a = expf(partial[at] - mx);
    den += partial[at + 1u] * a;
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j)
      acc[j] += partial[at + 2u + j] * a;
  }
#pragma unroll
  for (uint32_t j = 0; j < 8u; ++j)
    out[((uint64_t)row * 24u + qh) * 256u + lane + j * 32u] = acc[j] / den;
}

extern "C" __global__
__launch_bounds__(32) void light_attention_prefill_partition_kernel(
    float *partial, const float *q, const float *cache, uint32_t rows,
    uint32_t base, uint32_t parts) {
  const uint32_t z = blockIdx.x, part = z % parts, group = z / parts,
                 subgroup = group & 7u, row = group >> 3, kh = subgroup >> 1,
                 hbase = (subgroup & 1u) * 3u, lane = threadIdx.x,
                 context = base + row + 1u,
                 begin = (uint32_t)(((uint64_t)context * part) / parts),
                 end = (uint32_t)(((uint64_t)context * (part + 1u)) / parts);
  if (row >= rows)
    return;
  const uint16_t *values = (const uint16_t *)cache;
  float mx[3] = {-3.402823466e38f, -3.402823466e38f, -3.402823466e38f};
  float den[3] = {0, 0, 0}, acc[3][8] = {{0}};
  for (uint32_t pos = begin; pos < end; ++pos) {
    float dot[3] = {0, 0, 0}, vv[8];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
      const uint32_t d = lane + j * 32u;
      const uint64_t ki =
          ((uint64_t)kh * LIGHT_RUNTIME_CONTEXT_CAPACITY + pos) * 256u + d;
      const uint64_t vi =
          (((uint64_t)4u + kh) * LIGHT_RUNTIME_CONTEXT_CAPACITY + pos) * 256u +
          d;
      const float kk = fromh(values[ki]);
      vv[j] = fromh(values[vi]);
#pragma unroll
      for (uint32_t h = 0; h < 3u; ++h)
        dot[h] +=
            q[((uint64_t)row * 24u + kh * 6u + hbase + h) * 256u + d] * kk;
    }
#pragma unroll
    for (uint32_t step = 16u; step; step >>= 1u)
      for (uint32_t h = 0; h < 3u; ++h)
        dot[h] += __shfl_down(dot[h], step, 32);
#pragma unroll
    for (uint32_t h = 0; h < 3u; ++h) {
      const float score = __shfl(dot[h], 0, 32) * 0.0625f;
      const float nm = fmaxf(mx[h], score), a = expf(mx[h] - nm),
                  w = expf(score - nm);
      den[h] = den[h] * a + w;
      mx[h] = nm;
#pragma unroll
      for (uint32_t j = 0; j < 8u; ++j)
        acc[h][j] = acc[h][j] * a + vv[j] * w;
    }
  }
#pragma unroll
  for (uint32_t h = 0; h < 3u; ++h) {
    const uint32_t qh = kh * 6u + hbase + h;
    const uint64_t at =
        ((((uint64_t)row * 24u + qh) * parts + part) * 32u + lane) * 10u;
    partial[at] = mx[h];
    partial[at + 1u] = den[h];
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j)
      partial[at + 2u + j] = acc[h][j];
  }
}

extern "C" __global__
__launch_bounds__(32) void light_attention_prefill_merge_kernel(
    float *out, const float *partial, uint32_t rows, uint32_t parts) {
  const uint32_t qh_all = blockIdx.x, row = qh_all / 24u, qh = qh_all % 24u,
                 lane = threadIdx.x;
  if (row >= rows)
    return;
  float mx = -3.402823466e38f, den = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint32_t part = 0; part < parts; ++part) {
    const uint64_t at =
        ((((uint64_t)row * 24u + qh) * parts + part) * 32u + lane) * 10u;
    mx = fmaxf(mx, partial[at]);
  }
  for (uint32_t part = 0; part < parts; ++part) {
    const uint64_t at =
        ((((uint64_t)row * 24u + qh) * parts + part) * 32u + lane) * 10u;
    const float a = expf(partial[at] - mx);
    den += partial[at + 1u] * a;
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j)
      acc[j] += partial[at + 2u + j] * a;
  }
#pragma unroll
  for (uint32_t j = 0; j < 8u; ++j)
    out[((uint64_t)row * 24u + qh) * 256u + lane + j * 32u] = acc[j] / den;
}

extern "C" __global__ __launch_bounds__(
    256) void light_attention_prefill_shared_kernel(float *out, const float *q,
                                                    const float *cache,
                                                    uint32_t rows,
                                                    uint32_t base) {
  __shared__ uint16_t sk[32u * 256u];
  __shared__ uint16_t sv[32u * 256u];
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u,
                 row = blockIdx.x * 8u + wave, kh = blockIdx.y, qh0 = kh * 6u,
                 max_context = min(base + rows, base + blockIdx.x * 8u + 8u),
                 context = base + row + 1u;
  const uint16_t *values = (const uint16_t *)cache;
  float mx[6], den[6], acc[6][8];
#pragma unroll
  for (uint32_t h = 0; h < 6u; ++h) {
    mx[h] = -3.402823466e38f;
    den[h] = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < 8u; ++j)
      acc[h][j] = 0.0f;
  }
  for (uint32_t begin = 0; begin < max_context; begin += 32u) {
    const uint32_t count = min(32u, max_context - begin);
    for (uint32_t i = tid; i < count * 256u; i += 256u) {
      const uint32_t pos = begin + i / 256u, d = i & 255u;
      sk[i] =
          values[((uint64_t)kh * LIGHT_RUNTIME_CONTEXT_CAPACITY + pos) * 256u +
                 d];
      sv[i] =
          values[(((uint64_t)4u + kh) * LIGHT_RUNTIME_CONTEXT_CAPACITY + pos) *
                     256u +
                 d];
    }
    __syncthreads();
    if (row < rows) {
      const uint32_t own_count =
          min(count, context > begin ? context - begin : 0u);
      for (uint32_t p = 0; p < own_count; ++p) {
        float dot[6] = {0, 0, 0, 0, 0, 0}, vv[8];
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
          const uint32_t d = lane + j * 32u;
          const float kk = fromh(sk[p * 256u + d]);
          vv[j] = fromh(sv[p * 256u + d]);
#pragma unroll
          for (uint32_t h = 0; h < 6u; ++h)
            dot[h] += q[((uint64_t)row * 24u + qh0 + h) * 256u + d] * kk;
        }
#pragma unroll
        for (uint32_t step = 16u; step; step >>= 1u)
          for (uint32_t h = 0; h < 6u; ++h)
            dot[h] += __shfl_down(dot[h], step, 32);
#pragma unroll
        for (uint32_t h = 0; h < 6u; ++h) {
          const float score = __shfl(dot[h], 0, 32) * 0.0625f;
          const float nm = fmaxf(mx[h], score), a = expf(mx[h] - nm),
                      w = expf(score - nm);
          den[h] = den[h] * a + w;
          mx[h] = nm;
#pragma unroll
          for (uint32_t j = 0; j < 8u; ++j)
            acc[h][j] = acc[h][j] * a + vv[j] * w;
        }
      }
    }
    __syncthreads();
  }
  if (row < rows) {
#pragma unroll
    for (uint32_t h = 0; h < 6u; ++h)
#pragma unroll
      for (uint32_t j = 0; j < 8u; ++j)
        out[((uint64_t)row * 24u + qh0 + h) * 256u + lane + j * 32u] =
            acc[h][j] / den[h];
  }
}
