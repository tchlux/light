#include "iq3s_codebook.inc"
#include <hip/hip_runtime.h>
#include "light_stream.h"
#include <rocwmma/rocwmma.hpp>
#include "light_quant.h"
#include <stdint.h>

static __device__ __forceinline__ float h16(const unsigned char *p) {
  uint16_t u = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
  return (float)__builtin_bit_cast(_Float16, u);
}
static __device__ __forceinline__ void
kscale(const unsigned char *s, uint32_t g, uint32_t &sc, uint32_t &mn) {
  if (g < 4) {
    sc = s[g] & 63u;
    mn = s[g + 4] & 63u;
  } else {
    sc = (s[g + 4] & 15u) | ((s[g - 4] >> 6) << 4);
    mn = (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
  }
}
template <uint32_t type>
static __device__ __forceinline__ float weight_at_t(const unsigned char *row,
                                                    uint32_t k) {
  if constexpr (type == 0u)
    return ((const float *)row)[k];
  if constexpr (type == 8u) {
    const unsigned char *b = row + (k >> 5) * 34u;
    return h16(b) * (float)(int8_t)b[2u + (k & 31u)];
  }
  if constexpr (type == 20u) {
    constexpr int v[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                           1,    13,   25,  38,  53,  69,  89,  113};
    const unsigned char *b = row + (k >> 5) * 18u;
    uint32_t q = k & 31u, z = b[2u + (q & 15u)];
    return h16(b) * (float)v[q < 16u ? (z & 15u) : (z >> 4)];
  }
  const uint32_t q = k & 255u;
  if constexpr (type == 23u) {
    constexpr int v[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                           1,    13,   25,  38,  53,  69,  89,  113};
    const unsigned char *b = row + (k >> 8) * 136u;
    uint32_t g = q >> 5, lo = (b[4u + (g >> 1)] >> (4u * (g & 1u))) & 15u,
             hi = (b[2] | ((uint32_t)b[3] << 8)) >> (2u * g) & 3u,
             z = b[8u + g * 16u + (q & 15u)];
    int sc = (int)(lo | (hi << 4)) - 32;
    return h16(b) * (float)sc *
           (float)v[(q & 31u) < 16u ? (z & 15u) : (z >> 4)];
  }
  if constexpr (type == 12u || type == 13u) {
    uint32_t bs = type == 12u ? 144u : 176u;
    const unsigned char *b = row + (k >> 8) * bs;
    const unsigned char *s = b + 4;
    uint32_t g = q >> 5, sc, mn;
    kscale(s, g, sc, mn);
    const unsigned char *ql = b + (type == 12u ? 16u : 48u);
    uint32_t z = ql[(q >> 6) * 32u + (q & 31u)],
             iv = (q & 32u) ? (z >> 4) : (z & 15u);
    if constexpr (type == 13u) {
      const unsigned char *qh = b + 16u;
      uint32_t bit = (q >> 6) * 2u + ((q >> 5) & 1u);
      iv += ((qh[q & 31u] >> bit) & 1u) * 16u;
    }
    return h16(b) * (float)sc * (float)iv - h16(b + 2) * (float)mn;
  }
  if constexpr (type == 14u) {
    const unsigned char *b = row + (k >> 8) * 210u;
    const unsigned char *ql = b;
    const unsigned char *qh = b + 128u;
    const int8_t *sc = (const int8_t *)(b + 192u);
    uint32_t half = q >> 7, l = q & 127u, j = l & 31u, part = l >> 5;
    uint32_t low = (part < 2u ? ql[half * 64u + j + part * 32u]
                              : ql[half * 64u + j + (part - 2u) * 32u] >> 4) &
                   15u;
    uint32_t high = (qh[half * 32u + j] >> (2u * part)) & 3u;
    int iv = (int)(low | (high << 4)) - 32;
    return h16(b + 208u) * (float)sc[half * 8u + (j >> 4) + 2u * part] *
           (float)iv;
  }
  if constexpr (type == 11u) {
    const unsigned char *b = row + (k >> 8) * 110u;
    const unsigned char *hm = b, *qs = b + 32u, *s = b + 96u;
    uint32_t g = q >> 4, nb = q >> 7, seg = (q & 127u) >> 4, j = seg >> 1,
             hh = seg & 1u, l = q & 15u;
    uint32_t z = (qs[nb * 32u + hh * 16u + l] >> (2u * j)) & 3u,
             bit = 1u << (nb * 4u + j);
    int iv = (int)z - ((hm[hh * 16u + l] & bit) ? 0 : 4);
    uint32_t lo = g < 8u ? (s[g] & 15u) : (s[g - 8u] >> 4),
             hi = (s[8u + (g & 3u)] >> (2u * (g >> 2))) & 3u;
    int scale = (int)(lo | (hi << 4)) - 32;
    return h16(b + 108u) * (float)scale * (float)iv;
  }
  if constexpr (type == 21u) {
    const unsigned char *b = row + (k >> 8) * 110u;
    uint32_t pair = q >> 6, half = (q >> 5) & 1u, l = (q & 31u) >> 3,
             j = q & 7u;
    const unsigned char *qs = b + 2u + pair * 16u + half * 8u;
    uint32_t high = (b[66u + pair * 2u + half] >> (2u * l + (j >> 2))) & 1u,
             index = qs[2u * l + (j >> 2)] | (high << 8),
             packed = light_iq3s_grid[index];
    int value = (int)((packed >> (8u * (j & 3u))) & 255u);
    if ((b[74u + pair * 8u + half * 4u + l] >> j) & 1u)
      value = -value;
    uint32_t packed_scale = b[106u + pair],
             nibble = half ? (packed_scale >> 4) : (packed_scale & 15u);
    return h16(b) * (float)(1u + 2u * nibble) * (float)value;
  }
  return 0.0f;
}
static __device__ __forceinline__ float weight_at(const unsigned char *row,
                                                  uint32_t type, uint32_t k) {
  switch(type){case 0u:return weight_at_t<0u>(row,k);case 8u:return weight_at_t<8u>(row,k);case 11u:return weight_at_t<11u>(row,k);case 12u:return weight_at_t<12u>(row,k);case 13u:return weight_at_t<13u>(row,k);case 14u:return weight_at_t<14u>(row,k);case 20u:return weight_at_t<20u>(row,k);case 21u:return weight_at_t<21u>(row,k);case 23u:return weight_at_t<23u>(row,k);default:return 0.0f;}
}
static __device__ __forceinline__ uint32_t row_bytes(uint32_t type,
                                                     uint32_t k) {
  if (type == 0u)
    return k * 4u;
  if (type == 8u)
    return (k / 32u) * 34u;
  if (type == 20u)
    return (k / 32u) * 18u;
  if (type == 11u || type == 21u)
    return (k / 256u) * 110u;
  if (type == 12u)
    return (k / 256u) * 144u;
  if (type == 13u)
    return (k / 256u) * 176u;
  if (type == 14u)
    return (k / 256u) * 210u;
  if (type == 23u)
    return (k / 256u) * 136u;
  return 0u;
}
template <uint32_t type, uint32_t n, uint32_t k>
__global__ __launch_bounds__(1024) void
light_quant_m512_wmma_kernel_t(float *out, const _Float16 *x,
                               const unsigned char *w) {
  using namespace rocwmma;
  uint32_t tid = threadIdx.x, wave = tid >> 5, n0 = blockIdx.x * 32u;
  uint32_t wm = wave >> 1, wn = wave & 1u;
  __shared__ _Float16 sw[1024];
  fragment<matrix_a, 16, 16, 16, _Float16, row_major> af[2];
  fragment<matrix_b, 16, 16, 16, _Float16, row_major> bf;
  fragment<accumulator, 16, 16, 16, float> cf[2];
  fill_fragment(cf[0], 0.0f); fill_fragment(cf[1], 0.0f);
  for (uint32_t k0 = 0; k0 < k; k0 += 32u) {
    uint32_t kk = tid >> 5, nn = tid & 31u;
    const unsigned char *wr = w + (uint64_t)(n0 + nn) * row_bytes(type, k);
    sw[kk * 32u + nn] = (_Float16)weight_at_t<type>(wr, k0 + kk);
    __syncthreads();
    #pragma unroll
    for (uint32_t ks = 0; ks < 32u; ks += 16u) {
      load_matrix_sync(bf, sw + ks * 32u + wn * 16u, 32u);
      load_matrix_sync(af[0], x + (uint64_t)(wm * 16u) * k + k0 + ks, k);
      load_matrix_sync(af[1], x + (uint64_t)(wm * 16u + 256u) * k + k0 + ks, k);
      mma_sync(cf[0], af[0], bf, cf[0]); mma_sync(cf[1], af[1], bf, cf[1]);
    }
    __syncthreads();
  }
  store_matrix_sync(out + (uint64_t)(wm * 16u) * n + n0 + wn * 16u, cf[0], n, mem_row_major);
  store_matrix_sync(out + (uint64_t)(wm * 16u + 256u) * n + n0 + wn * 16u, cf[1], n, mem_row_major);
}
extern "C" light_status light_quant_matmul_m512_f16(
    float *out, const uint16_t *x, const void *w, uint32_t type, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !x || !w || !n || n % 32u || !k || k % 32u)
    return LIGHT_ERR_ARGUMENT;
#define LIGHT_PICK(t, nn, kk)                                                   \
  if (type == t && n == nn && k == kk)                                         \
    kernel = (const void *)light_quant_m512_wmma_kernel_t<t, nn, kk>
  const void *kernel = nullptr;
  LIGHT_PICK(13u,10240u,5120u); LIGHT_PICK(11u,6144u,5120u);
  LIGHT_PICK(12u,6144u,5120u); LIGHT_PICK(13u,6144u,5120u); LIGHT_PICK(23u,6144u,5120u);
  LIGHT_PICK(8u,5120u,6144u); LIGHT_PICK(14u,5120u,6144u);
  LIGHT_PICK(11u,17408u,5120u); LIGHT_PICK(12u,17408u,5120u);
  LIGHT_PICK(13u,17408u,5120u); LIGHT_PICK(23u,17408u,5120u);
  LIGHT_PICK(11u,5120u,17408u); LIGHT_PICK(12u,5120u,17408u);
  LIGHT_PICK(13u,5120u,17408u); LIGHT_PICK(23u,5120u,17408u);
  LIGHT_PICK(13u,12288u,5120u); LIGHT_PICK(12u,1024u,5120u);
  LIGHT_PICK(13u,1024u,5120u);
#undef LIGHT_PICK
  if (!kernel) return LIGHT_ERR_ARGUMENT;
  void *args[] = {&out,&x,&w};
  hipError_t e=hipLaunchKernel(kernel,dim3(n/32u),dim3(1024u),args,0,(hipStream_t)stream);
  return e==hipSuccess?LIGHT_OK:LIGHT_ERR_IO;
}
extern "C" __global__ void light_quant_matmul_kernel(float *out, const float *x,
                                                     const unsigned char *w,
                                                     uint32_t type, uint32_t m,
                                                     uint32_t n, uint32_t k) {
  uint32_t col = blockIdx.x, row0 = blockIdx.y * 8u, lane = threadIdx.x;
  __shared__ float sum[8][256];
  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const unsigned char *wr = w + (uint64_t)col * row_bytes(type, k);
  for (uint32_t i = lane; i < k; i += 256u) {
    float q = weight_at(wr, type, i);
    for (uint32_t r = 0; r < 8u; r++)
      if (row0 + r < m)
        v[r] = fmaf(x[(uint64_t)(row0 + r) * k + i], q, v[r]);
  }
  for (uint32_t r = 0; r < 8u; r++)
    sum[r][lane] = v[r];
  __syncthreads();
  for (uint32_t s = 128u; s; s >>= 1u) {
    if (lane < s)
      for (uint32_t r = 0; r < 8u; r++)
        sum[r][lane] += sum[r][lane + s];
    __syncthreads();
  }
  if (lane == 0)
    for (uint32_t r = 0; r < 8u && row0 + r < m; r++)
      out[(uint64_t)(row0 + r) * n + col] = sum[r][0];
}

extern "C" __global__ void light_quant_matvec_kernel(float *out, const float *x,
                                                       const unsigned char *w,
                                                       uint32_t type, uint32_t m,
                                                       uint32_t n, uint32_t k) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t col = blockIdx.x * 8u + (threadIdx.x >> 5);
  if (col >= n)
    return;
  const unsigned char *wr = w + (uint64_t)col * row_bytes(type, k);
  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint32_t i = lane; i < k; i += 32u) {
    const float q = weight_at(wr, type, i);
    #pragma unroll
    for (uint32_t r = 0; r < 8u; ++r)
      if (r < m)
        v[r] = fmaf(x[(uint64_t)r * k + i], q, v[r]);
  }
  #pragma unroll
  for (uint32_t offset = 16u; offset; offset >>= 1u)
    #pragma unroll
    for (uint32_t r = 0; r < 8u; ++r)
      v[r] += __shfl_down(v[r], offset, 32);
  if (lane == 0)
    #pragma unroll
    for (uint32_t r = 0; r < 8u; ++r)
      if (r < m)
        out[(uint64_t)r * n + col] = v[r];
}

template <uint32_t type, uint32_t rows>
__global__ __launch_bounds__(256) void
light_quant_matvec_typed_kernel(float *out, const float *x,
                                const unsigned char *w, uint32_t n,
                                uint32_t k) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t col = blockIdx.x * 8u + (threadIdx.x >> 5);
  if (col >= n)
    return;
  const unsigned char *wr = w + (uint64_t)col * row_bytes(type, k);
  float v[rows] = {};
  #pragma unroll 8
  for (uint32_t i = lane; i < k; i += 32u) {
    const float q = weight_at_t<type>(wr, i);
    #pragma unroll
    for (uint32_t r = 0; r < rows; ++r)
      v[r] = fmaf(x[(uint64_t)r * k + i], q, v[r]);
  }
  #pragma unroll
  for (uint32_t offset = 16u; offset; offset >>= 1u)
    #pragma unroll
    for (uint32_t r = 0; r < rows; ++r)
      v[r] += __shfl_down(v[r], offset, 32);
  if (lane == 0)
    #pragma unroll
    for (uint32_t r = 0; r < rows; ++r)
      out[(uint64_t)r * n + col] = v[r];
}

// A wave computes each output column. Share the activation tile across all
// eight columns, and load four request values from LDS with one vector read.
template<unsigned rows>
__global__ __launch_bounds__(256) void light_iq3s_batch_matvec(
    float *out, const float *x, const unsigned char *weights,
    uint32_t n, uint32_t k) {
  const unsigned tid = threadIdx.x, lane = tid % 32u;
  const unsigned col = blockIdx.x * 8u + tid / 32u;
  const auto *weight_row = weights + size_t(col < n ? col : 0) * row_bytes(21u, k);
  __shared__ float4 tile[rows / 4][256];
  float acc[rows]{};
  for (unsigned base = 0; base < k; base += 256u) {
    #pragma unroll
    for (unsigned g = 0; g < rows / 4; ++g) {
      const float *input = x + size_t(4u * g) * k + base + tid;
      tile[g][tid] = make_float4(input[0], input[k], input[2u*k], input[3u*k]);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned pos = lane; pos < 256u; pos += 32u) {
      const float w = weight_at_t<21u>(weight_row, base + pos);
      #pragma unroll
      for (unsigned g = 0; g < rows / 4; ++g) {
        const float4 v = tile[g][pos];
        acc[4*g]   = fmaf(v.x, w, acc[4*g]);
        acc[4*g+1] = fmaf(v.y, w, acc[4*g+1]);
        acc[4*g+2] = fmaf(v.z, w, acc[4*g+2]);
        acc[4*g+3] = fmaf(v.w, w, acc[4*g+3]);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (unsigned offset = 16; offset; offset >>= 1)
    #pragma unroll
    for (unsigned row = 0; row < rows; ++row)
      acc[row] += __shfl_down(acc[row], offset, 32);
  if (!lane && col < n)
    #pragma unroll
    for (unsigned row = 0; row < rows; ++row)
      out[size_t(row) * n + col] = acc[row];
}

extern "C" light_status light_quant_matvec_typed_launch(
    float *out, const float *x, const unsigned char *w, uint32_t type,
    uint32_t rows, uint32_t n, uint32_t k, void *stream) {
  const void *kernel = nullptr;
#define LIGHT_MV_TYPE(t, r)                                                     \
  if (type == t && rows == r)                                                  \
    kernel = (const void *)light_quant_matvec_typed_kernel<t, r>
#define LIGHT_MV_ROWS(t) LIGHT_MV_TYPE(t, 1u); LIGHT_MV_TYPE(t, 2u); LIGHT_MV_TYPE(t, 4u); LIGHT_MV_TYPE(t, 8u)
  LIGHT_MV_ROWS(0u); LIGHT_MV_ROWS(8u); LIGHT_MV_ROWS(11u);
  LIGHT_MV_ROWS(12u); LIGHT_MV_ROWS(13u); LIGHT_MV_ROWS(14u);
  LIGHT_MV_ROWS(20u); LIGHT_MV_ROWS(21u); LIGHT_MV_ROWS(23u);
#undef LIGHT_MV_ROWS
#undef LIGHT_MV_TYPE
  if (type == 21u && rows == 4u) kernel = (const void *)light_iq3s_batch_matvec<4>;
  if (type == 21u && rows == 8u) kernel = (const void *)light_iq3s_batch_matvec<8>;
  if (!kernel)
    return LIGHT_ERR_ARGUMENT;
  void *args[] = {&out, &x, &w, &n, &k};
  const hipError_t e = hipLaunchKernel(kernel, dim3((n + 7u) / 8u),
                                         dim3(256u), args, 0,
                                         (hipStream_t)stream);
  return e == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

template <uint32_t type>
__global__ __launch_bounds__(256) void
light_quant_m512_f32_typed_kernel(float *out, const float *x,
                                  const unsigned char *w, uint32_t n,
                                  uint32_t k) {
  const uint32_t col = blockIdx.x, row0 = blockIdx.y * 16u;
  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
  __shared__ float sums[16][8];
  float v[16] = {};
  const unsigned char *wr = w + (uint64_t)col * row_bytes(type, k);
  for (uint32_t i = tid; i < k; i += 256u) {
    const float q = weight_at_t<type>(wr, i);
    #pragma unroll
    for (uint32_t r = 0; r < 16u; ++r)
      v[r] = fmaf(x[(uint64_t)(row0 + r) * k + i], q, v[r]);
  }
  #pragma unroll
  for (uint32_t offset = 16u; offset; offset >>= 1u)
    #pragma unroll
    for (uint32_t r = 0; r < 16u; ++r)
      v[r] += __shfl_down(v[r], offset, 32);
  if (lane == 0)
    #pragma unroll
    for (uint32_t r = 0; r < 16u; ++r) sums[r][wave] = v[r];
  __syncthreads();
  if (wave == 0) {
    #pragma unroll
    for (uint32_t r = 0; r < 16u; ++r) {
      float total = lane < 8u ? sums[r][lane] : 0.0f;
      total += __shfl_down(total, 4u, 32);
      total += __shfl_down(total, 2u, 32);
      total += __shfl_down(total, 1u, 32);
      if (lane == 0) out[(uint64_t)(row0 + r) * n + col] = total;
    }
  }
}

template <uint32_t type>
__global__ __launch_bounds__(256) void
light_quant_m512_f32_tile8_kernel(float *out, const float *x,
                                 const unsigned char *w, uint32_t n,
                                 uint32_t k) {
  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
  const uint32_t row0 = blockIdx.y * 16u, col = blockIdx.x * 8u + wave;
  __shared__ float xs[16][256];
  float acc[16] = {};
  const unsigned char *wr = col < n ? w + (uint64_t)col * row_bytes(type, k)
                                    : nullptr;
  for (uint32_t k0 = 0; k0 < k; k0 += 256u) {
    #pragma unroll
    for (uint32_t r = 0; r < 16u; ++r)
      xs[r][tid] = x[(uint64_t)(row0 + r) * k + k0 + tid];
    __syncthreads();
    if (col < n) {
      #pragma unroll
      for (uint32_t kk = lane; kk < 256u; kk += 32u) {
        const float q = weight_at_t<type>(wr, k0 + kk);
        #pragma unroll
        for (uint32_t r = 0; r < 16u; ++r)
          acc[r] = fmaf(xs[r][kk], q, acc[r]);
      }
    }
    __syncthreads();
  }
  if (col < n) {
    #pragma unroll
    for (uint32_t offset = 16u; offset; offset >>= 1u)
      #pragma unroll
      for (uint32_t r = 0; r < 16u; ++r)
        acc[r] += __shfl_down(acc[r], offset, 32);
    if (lane == 0u)
      #pragma unroll
      for (uint32_t r = 0; r < 16u; ++r)
        out[(uint64_t)(row0 + r) * n + col] = acc[r];
  }
}

template <uint32_t type>
__global__ __launch_bounds__(512) void
light_quant_m512_f32_tile16_kernel(float *out, const float *x,
                                  const unsigned char *w, uint32_t n,
                                  uint32_t k) {
  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
  const uint32_t row0 = blockIdx.y * 16u, col = blockIdx.x * 16u + wave;
  __shared__ float xs[16][256];
  float acc[16] = {};
  const unsigned char *wr = col < n ? w + (uint64_t)col * row_bytes(type, k)
                                    : nullptr;
  for (uint32_t k0 = 0; k0 < k; k0 += 256u) {
    if (tid < 256u) {
      #pragma unroll
      for (uint32_t r = 0; r < 16u; ++r)
        xs[r][tid] = x[(uint64_t)(row0 + r) * k + k0 + tid];
    }
    __syncthreads();
    if (col < n) {
      #pragma unroll
      for (uint32_t kk = lane; kk < 256u; kk += 32u) {
        const float q = weight_at_t<type>(wr, k0 + kk);
        #pragma unroll
        for (uint32_t r = 0; r < 16u; ++r)
          acc[r] = fmaf(xs[r][kk], q, acc[r]);
      }
    }
    __syncthreads();
  }
  if (col < n) {
    #pragma unroll
    for (uint32_t offset = 16u; offset; offset >>= 1u)
      #pragma unroll
      for (uint32_t r = 0; r < 16u; ++r)
        acc[r] += __shfl_down(acc[r], offset, 32);
    if (lane == 0u)
      #pragma unroll
      for (uint32_t r = 0; r < 16u; ++r)
        out[(uint64_t)(row0 + r) * n + col] = acc[r];
  }
}

template <uint32_t type>
__global__ __launch_bounds__(512) void
light_quant_m512_f32_tile16r32_kernel(float *out, const float *x,
                                     const unsigned char *w, uint32_t n,
                                     uint32_t k) {
  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
  const uint32_t row0 = blockIdx.y * 32u, col = blockIdx.x * 16u + wave;
  __shared__ float xs[32][256];
  float acc[32] = {};
  const unsigned char *wr = col < n ? w + (uint64_t)col * row_bytes(type, k)
                                    : nullptr;
  for (uint32_t k0 = 0; k0 < k; k0 += 256u) {
    if (tid < 256u) {
      #pragma unroll
      for (uint32_t r = 0; r < 32u; ++r)
        xs[r][tid] = x[(uint64_t)(row0 + r) * k + k0 + tid];
    }
    __syncthreads();
    if (col < n) {
      #pragma unroll
      for (uint32_t kk = lane; kk < 256u; kk += 32u) {
        const float q = weight_at_t<type>(wr, k0 + kk);
        #pragma unroll
        for (uint32_t r = 0; r < 32u; ++r)
          acc[r] = fmaf(xs[r][kk], q, acc[r]);
      }
    }
    __syncthreads();
  }
  if (col < n) {
    #pragma unroll
    for (uint32_t offset = 16u; offset; offset >>= 1u)
      #pragma unroll
      for (uint32_t r = 0; r < 32u; ++r)
        acc[r] += __shfl_down(acc[r], offset, 32);
    if (lane == 0u)
      #pragma unroll
      for (uint32_t r = 0; r < 32u; ++r)
        out[(uint64_t)(row0 + r) * n + col] = acc[r];
  }
}

template <uint32_t type>
__global__ __launch_bounds__(1024) void
light_quant_m512_f32_tile32_kernel(float *out, const float *x,
                                  const unsigned char *w, uint32_t n,
                                  uint32_t k) {
  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
  const uint32_t row0 = blockIdx.y * 16u, col = blockIdx.x * 32u + wave;
  __shared__ float xs[16][256];
  float acc[16] = {};
  const unsigned char *wr = col < n ? w + (uint64_t)col * row_bytes(type, k)
                                    : nullptr;
  for (uint32_t k0 = 0; k0 < k; k0 += 256u) {
    if (tid < 256u) {
      #pragma unroll
      for (uint32_t r = 0; r < 16u; ++r)
        xs[r][tid] = x[(uint64_t)(row0 + r) * k + k0 + tid];
    }
    __syncthreads();
    if (col < n) {
      #pragma unroll
      for (uint32_t kk = lane; kk < 256u; kk += 32u) {
        const float q = weight_at_t<type>(wr, k0 + kk);
        #pragma unroll
        for (uint32_t r = 0; r < 16u; ++r)
          acc[r] = fmaf(xs[r][kk], q, acc[r]);
      }
    }
    __syncthreads();
  }
  if (col < n) {
    #pragma unroll
    for (uint32_t offset = 16u; offset; offset >>= 1u)
      #pragma unroll
      for (uint32_t r = 0; r < 16u; ++r)
        acc[r] += __shfl_down(acc[r], offset, 32);
    if (lane == 0u)
      #pragma unroll
      for (uint32_t r = 0; r < 16u; ++r)
        out[(uint64_t)(row0 + r) * n + col] = acc[r];
  }
}

extern "C" light_status light_quant_m512_f32_typed_launch(
    float *out, const float *x, const unsigned char *w, uint32_t type,
    uint32_t n, uint32_t k, void *stream) {
  const void *kernel = nullptr;
#define LIGHT_M512_TYPE(t)                                                     \
  if (type == t) kernel = (const void *)light_quant_m512_f32_typed_kernel<t>
  LIGHT_M512_TYPE(0u); LIGHT_M512_TYPE(8u); LIGHT_M512_TYPE(11u);
  LIGHT_M512_TYPE(12u); LIGHT_M512_TYPE(13u); LIGHT_M512_TYPE(14u);
  LIGHT_M512_TYPE(20u); LIGHT_M512_TYPE(21u); LIGHT_M512_TYPE(23u);
#undef LIGHT_M512_TYPE
  if (!kernel) return LIGHT_ERR_ARGUMENT;
  void *args[] = {&out, &x, &w, &n, &k};
  const hipError_t e = hipLaunchKernel(kernel, dim3(n, 32u), dim3(256u), args,
                                       0, (hipStream_t)stream);
  return e == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

extern "C" light_status light_quant_m512_f32_tile8_launch(
    float *out, const float *x, const unsigned char *w, uint32_t type,
    uint32_t n, uint32_t k, void *stream) {
  if (!out || !x || !w || !n || (n & 7u) || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  const void *kernel = nullptr;
#define LIGHT_M512_TILE8_TYPE(t)                                              \
  if (type == t) kernel = (const void *)light_quant_m512_f32_tile8_kernel<t>
  LIGHT_M512_TILE8_TYPE(0u); LIGHT_M512_TILE8_TYPE(8u);
  LIGHT_M512_TILE8_TYPE(11u); LIGHT_M512_TILE8_TYPE(12u);
  LIGHT_M512_TILE8_TYPE(13u); LIGHT_M512_TILE8_TYPE(14u);
  LIGHT_M512_TILE8_TYPE(20u); LIGHT_M512_TILE8_TYPE(21u);
  LIGHT_M512_TILE8_TYPE(23u);
#undef LIGHT_M512_TILE8_TYPE
  if (!kernel) return LIGHT_ERR_ARGUMENT;
  void *args[] = {&out, &x, &w, &n, &k};
  const hipError_t e = hipLaunchKernel(kernel, dim3(n / 8u, 32u), dim3(256u),
                                       args, 0, (hipStream_t)stream);
  return e == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
extern "C" light_status light_quant_m512_f32_tile16_launch(
    float *out, const float *x, const unsigned char *w, uint32_t type,
    uint32_t n, uint32_t k, uint32_t live_rows, void *stream) {
  if (!out || !x || !w || !n || (n & 15u) || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  const void *kernel = nullptr;
#define LIGHT_M512_TILE16_TYPE(t)                                             \
  if (type == t) kernel = (const void *)light_quant_m512_f32_tile16_kernel<t>
  LIGHT_M512_TILE16_TYPE(0u); LIGHT_M512_TILE16_TYPE(8u);
  LIGHT_M512_TILE16_TYPE(11u); LIGHT_M512_TILE16_TYPE(12u);
  LIGHT_M512_TILE16_TYPE(13u); LIGHT_M512_TILE16_TYPE(14u);
  LIGHT_M512_TILE16_TYPE(20u); LIGHT_M512_TILE16_TYPE(21u);
  LIGHT_M512_TILE16_TYPE(23u);
#undef LIGHT_M512_TILE16_TYPE
  if (!kernel) return LIGHT_ERR_ARGUMENT;
  void *args[] = {&out, &x, &w, &n, &k};
  const hipError_t e = hipLaunchKernel(kernel, dim3(n / 16u, (live_rows + 15u) / 16u), dim3(512u),
                                       args, 0, (hipStream_t)stream);
  return e == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
extern "C" light_status light_quant_m512_f32_tile16r32_launch(
    float *out, const float *x, const unsigned char *w, uint32_t type,
    uint32_t n, uint32_t k, void *stream) {
  if (!out || !x || !w || !n || (n & 15u) || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  const void *kernel = nullptr;
#define LIGHT_M512_TILE16R32_TYPE(t)                                          \
  if (type == t) kernel = (const void *)light_quant_m512_f32_tile16r32_kernel<t>
  LIGHT_M512_TILE16R32_TYPE(0u); LIGHT_M512_TILE16R32_TYPE(8u);
  LIGHT_M512_TILE16R32_TYPE(11u); LIGHT_M512_TILE16R32_TYPE(12u);
  LIGHT_M512_TILE16R32_TYPE(13u); LIGHT_M512_TILE16R32_TYPE(14u);
  LIGHT_M512_TILE16R32_TYPE(20u); LIGHT_M512_TILE16R32_TYPE(21u);
  LIGHT_M512_TILE16R32_TYPE(23u);
#undef LIGHT_M512_TILE16R32_TYPE
  if (!kernel) return LIGHT_ERR_ARGUMENT;
  void *args[] = {&out, &x, &w, &n, &k};
  const hipError_t e = hipLaunchKernel(kernel, dim3(n / 16u, 16u), dim3(512u),
                                       args, 0, (hipStream_t)stream);
  return e == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
extern "C" light_status light_quant_m512_f32_tile32_launch(
    float *out, const float *x, const unsigned char *w, uint32_t type,
    uint32_t n, uint32_t k, void *stream) {
  if (!out || !x || !w || !n || (n & 31u) || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  const void *kernel = nullptr;
#define LIGHT_M512_TILE32_TYPE(t)                                             \
  if (type == t) kernel = (const void *)light_quant_m512_f32_tile32_kernel<t>
  LIGHT_M512_TILE32_TYPE(0u); LIGHT_M512_TILE32_TYPE(8u);
  LIGHT_M512_TILE32_TYPE(11u); LIGHT_M512_TILE32_TYPE(12u);
  LIGHT_M512_TILE32_TYPE(13u); LIGHT_M512_TILE32_TYPE(14u);
  LIGHT_M512_TILE32_TYPE(20u); LIGHT_M512_TILE32_TYPE(21u);
  LIGHT_M512_TILE32_TYPE(23u);
#undef LIGHT_M512_TILE32_TYPE
  if (!kernel) return LIGHT_ERR_ARGUMENT;
  void *args[] = {&out, &x, &w, &n, &k};
  const hipError_t e = hipLaunchKernel(kernel, dim3(n / 32u, 32u), dim3(1024u),
                                       args, 0, (hipStream_t)stream);
  return e == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
extern "C" __global__ void
light_quant_gather_kernel(float *out, const uint32_t *tokens,
                          const unsigned char *w, uint32_t type, uint32_t m,
                          uint32_t width, uint32_t vocabulary) {
  uint32_t d = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
  if (row < m && d < width) {
    uint32_t token = tokens[row];
    if (token < vocabulary) {
      const unsigned char *wr = w + (uint64_t)token * row_bytes(type, width);
      out[(uint64_t)row * width + d] = weight_at(wr, type, d);
    }
  }
}

struct light_ds4_q8_block { __half2 ds[4]; int8_t q[128]; };
static_assert(sizeof(light_ds4_q8_block) == 144, "light_ds4_q8_block");

extern "C" __global__ __launch_bounds__(256) void
light_q5k_q8_matvec_kernel(float *out, const unsigned char *packed,
                            const unsigned char *weights, uint32_t n,
                            uint32_t k) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t col = blockIdx.x * 8u + wave;
  if (col >= n) return;
  const uint32_t blocks = k >> 8;
  const unsigned char *row = weights + (uint64_t)col * blocks * 176u;
  const light_ds4_q8_block *q8 = (const light_ds4_q8_block *)packed;
  float acc = 0.0f;
  for (uint32_t unit = lane; unit < blocks * 8u; unit += 32u) {
    const uint32_t kb = unit >> 3, g = unit & 7u;
    const unsigned char *b = row + (uint64_t)kb * 176u;
    const float d = h16(b), dm = h16(b + 2u);
    const unsigned char *scales = b + 4u;
    const unsigned char *qh = b + 16u;
    const unsigned char *ql = b + 48u;
      uint32_t sc, mn;
      kscale(scales, g, sc, mn);
      const light_ds4_q8_block &yb = q8[kb * 2u + (g >> 2)];
      const uint32_t yg = g & 3u;
      const __half2 ds = yb.ds[yg];
      int dot = 0;
      #pragma unroll
      for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t z = *(const uint32_t *)(ql + (g >> 1) * 32u + j * 4u);
        const uint32_t h = *(const uint32_t *)(qh + j * 4u);
        const uint32_t lo = (z >> (4u * (g & 1u))) & 0x0f0f0f0fu;
        const uint32_t hi = (((h >> g) & 0x01010101u) << 4u);
        const int xq = *(const int *)(yb.q + yg * 32u + j * 4u);
        dot = __builtin_amdgcn_sudot4(true, (int)(lo | hi), true, xq, dot, false);
      }
      acc += d * (float)sc * __half2float(__low2half(ds)) * (float)dot -
             dm * (float)mn * __half2float(__high2half(ds));
  }
  #pragma unroll
  for (uint32_t off = 16u; off; off >>= 1u) acc += __shfl_down(acc, off, 32);
  if (lane == 0u) out[col] = acc;
}

extern "C" light_status light_q5k_q8_matvec_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  hipLaunchKernelGGL(light_q5k_q8_matvec_kernel, dim3((n + 7u) / 8u),
                     dim3(256u), 0, (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

extern "C" __global__ __launch_bounds__(256) void
light_q5k_q8_matvec_rows2_kernel(float *out, const unsigned char *packed,
                                 const unsigned char *weights, uint32_t n,
                                 uint32_t k) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t col = blockIdx.x * 8u + wave;
  if (col >= n) return;
  const uint32_t blocks = k >> 8;
  const unsigned char *row = weights + (uint64_t)col * blocks * 176u;
  const light_ds4_q8_block *q8 = (const light_ds4_q8_block *)packed;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint32_t unit = lane; unit < blocks * 8u; unit += 32u) {
    const uint32_t kb = unit >> 3, g = unit & 7u;
    const unsigned char *b = row + (uint64_t)kb * 176u;
    const float d = h16(b), dm = h16(b + 2u);
    const unsigned char *scales = b + 4u, *qh = b + 16u, *ql = b + 48u;
    uint32_t sc, mn;
    kscale(scales, g, sc, mn);
    const uint32_t block = kb * 2u + (g >> 2u), yg = g & 3u;
    const __half2 ds0 = q8[block * 2u + 0u].ds[yg];
    const __half2 ds1 = q8[block * 2u + 1u].ds[yg];
    int dot0 = 0, dot1 = 0;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
      const uint32_t z = *(const uint32_t *)(ql + (g >> 1) * 32u + j * 4u);
      const uint32_t h = *(const uint32_t *)(qh + j * 4u);
      const int wq = (int)((z >> (4u * (g & 1u))) & 0x0f0f0f0fu) |
                     (int)(((h >> g) & 0x01010101u) << 4u);
      dot0 = __builtin_amdgcn_sudot4(true, wq, true,
                                     *(const int *)(q8[block * 2u + 0u].q + yg * 32u + j * 4u), dot0, false);
      dot1 = __builtin_amdgcn_sudot4(true, wq, true,
                                     *(const int *)(q8[block * 2u + 1u].q + yg * 32u + j * 4u), dot1, false);
    }
    acc0 += d * (float)sc * __half2float(__low2half(ds0)) * (float)dot0 -
            dm * (float)mn * __half2float(__high2half(ds0));
    acc1 += d * (float)sc * __half2float(__low2half(ds1)) * (float)dot1 -
            dm * (float)mn * __half2float(__high2half(ds1));
  }
  #pragma unroll
  for (uint32_t off = 16u; off; off >>= 1u) {
    acc0 += __shfl_down(acc0, off, 32);
    acc1 += __shfl_down(acc1, off, 32);
  }
  if (lane == 0u) {
    out[col] = acc0;
    out[(uint64_t)n + col] = acc1;
  }
}

extern "C" light_status light_q5k_q8_matvec_rows2_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  hipLaunchKernelGGL(light_q5k_q8_matvec_rows2_kernel, dim3((n + 7u) / 8u),
                     dim3(256u), 0, (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

extern "C" __global__ __launch_bounds__(256) void
light_q6k_q8_matvec_kernel(float *out, const unsigned char *packed,
                            const unsigned char *weights, uint32_t n,
                            uint32_t k) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t col = blockIdx.x * 8u + wave;
  if (col >= n) return;
  const uint32_t blocks = k >> 8;
  const unsigned char *row = weights + (uint64_t)col * blocks * 210u;
  const light_ds4_q8_block *q8 = (const light_ds4_q8_block *)packed;
  float acc = 0.0f;
  for (uint32_t unit = lane; unit < blocks * 8u; unit += 32u) {
    const uint32_t kb = unit >> 3, g = unit & 7u;
    const unsigned char *b = row + (uint64_t)kb * 210u;
    const unsigned char *ql = b;
    const unsigned char *qh = b + 128u;
    const int8_t *sc = (const int8_t *)(b + 192u);
    const float d = h16(b + 208u);
      const uint32_t half = g >> 2, part = g & 3u;
      const light_ds4_q8_block &yb = q8[kb * 2u + (g >> 2)];
      const uint32_t yg = g & 3u;
      const float d8 = __half2float(__low2half(yb.ds[yg]));
      int dot0 = 0, dot1 = 0, sum0 = 0, sum1 = 0;
      #pragma unroll
      for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t z = *(const uint32_t *)(ql + half * 64u +
            (part & 1u) * 32u + j * 4u);
        const uint32_t lo = part < 2u ? (z & 0x0f0f0f0fu)
                                     : ((z >> 4u) & 0x0f0f0f0fu);
        const uint32_t h = *(const uint32_t *)(qh + half * 32u + j * 4u);
        const uint32_t hi = ((h >> (2u * part)) & 0x03030303u) << 4u;
        const int xq = *(const int *)(yb.q + yg * 32u + j * 4u);
        int &dot = j < 4u ? dot0 : dot1;
        int &sum = j < 4u ? sum0 : sum1;
        dot = __builtin_amdgcn_sudot4(false, (int)(lo | hi), true, xq,
                                      dot, false);
        sum = __builtin_amdgcn_sudot4(false, 0x01010101, true, xq,
                                      sum, false);
      }
      acc += d * d8 * ((float)sc[half * 8u + 2u * part] *
                           (float)(dot0 - 32 * sum0) +
                       (float)sc[half * 8u + 2u * part + 1u] *
                           (float)(dot1 - 32 * sum1));
  }
  #pragma unroll
  for (uint32_t off = 16u; off; off >>= 1u) acc += __shfl_down(acc, off, 32);
  if (lane == 0u) out[col] = acc;
}

extern "C" light_status light_q6k_q8_matvec_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  hipLaunchKernelGGL(light_q6k_q8_matvec_kernel, dim3((n + 7u) / 8u),
                     dim3(256u), 0, (hipStream_t)light_stream_resolve(stream), out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

extern "C" __global__ __launch_bounds__(256) void
light_q6k_q8_matvec_rows2_kernel(float *out, const unsigned char *packed,
                                 const unsigned char *weights, uint32_t n,
                                 uint32_t k) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t col = blockIdx.x * 8u + wave;
  if (col >= n) return;
  const uint32_t blocks = k >> 8;
  const unsigned char *row = weights + (uint64_t)col * blocks * 210u;
  const light_ds4_q8_block *q8 = (const light_ds4_q8_block *)packed;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint32_t unit = lane; unit < blocks * 8u; unit += 32u) {
    const uint32_t kb = unit >> 3, g = unit & 7u;
    const unsigned char *b = row + (uint64_t)kb * 210u;
    const unsigned char *ql = b, *qh = b + 128u;
    const int8_t *sc = (const int8_t *)(b + 192u);
    const uint32_t half = g >> 2u, part = g & 3u;
    const uint32_t block = kb * 2u + (g >> 2u), yg = g & 3u;
    const float d = h16(b + 208u);
    const float d80 = __half2float(__low2half(q8[block * 2u + 0u].ds[yg]));
    const float d81 = __half2float(__low2half(q8[block * 2u + 1u].ds[yg]));
    int dot00 = 0, dot01 = 0, sum00 = 0, sum01 = 0;
    int dot10 = 0, dot11 = 0, sum10 = 0, sum11 = 0;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
      const uint32_t z = *(const uint32_t *)(ql + half * 64u +
          (part & 1u) * 32u + j * 4u);
      const uint32_t lo = part < 2u ? (z & 0x0f0f0f0fu)
                                   : ((z >> 4u) & 0x0f0f0f0fu);
      const uint32_t h = *(const uint32_t *)(qh + half * 32u + j * 4u);
      const int wq = (int)(lo | (((h >> (2u * part)) & 0x03030303u) << 4u));
      const int x0 = *(const int *)(q8[block * 2u + 0u].q + yg * 32u + j * 4u);
      const int x1 = *(const int *)(q8[block * 2u + 1u].q + yg * 32u + j * 4u);
      int &d0 = j < 4u ? dot00 : dot01, &s0 = j < 4u ? sum00 : sum01;
      int &d1 = j < 4u ? dot10 : dot11, &s1 = j < 4u ? sum10 : sum11;
      d0 = __builtin_amdgcn_sudot4(false, wq, true, x0, d0, false);
      s0 = __builtin_amdgcn_sudot4(false, 0x01010101, true, x0, s0, false);
      d1 = __builtin_amdgcn_sudot4(false, wq, true, x1, d1, false);
      s1 = __builtin_amdgcn_sudot4(false, 0x01010101, true, x1, s1, false);
    }
    acc0 += d * d80 * ((float)sc[half * 8u + 2u * part] *
                           (float)(dot00 - 32 * sum00) +
                       (float)sc[half * 8u + 2u * part + 1u] *
                           (float)(dot01 - 32 * sum01));
    acc1 += d * d81 * ((float)sc[half * 8u + 2u * part] *
                           (float)(dot10 - 32 * sum10) +
                       (float)sc[half * 8u + 2u * part + 1u] *
                           (float)(dot11 - 32 * sum11));
  }
  #pragma unroll
  for (uint32_t off = 16u; off; off >>= 1u) {
    acc0 += __shfl_down(acc0, off, 32);
    acc1 += __shfl_down(acc1, off, 32);
  }
  if (lane == 0u) {
    out[col] = acc0;
    out[(uint64_t)n + col] = acc1;
  }
}

extern "C" light_status light_q6k_q8_matvec_rows2_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  hipLaunchKernelGGL(light_q6k_q8_matvec_rows2_kernel, dim3((n + 7u) / 8u),
                     dim3(256u), 0, (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
static __device__ __forceinline__ int light_iq4nl_pack4(uint32_t z) {
  constexpr int8_t lut[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                               1,   13,  25,  38,  53,  69,  89, 113};
  const uint32_t a = (uint8_t)lut[(z >> 0u) & 15u];
  const uint32_t b = (uint8_t)lut[(z >> 8u) & 15u];
  const uint32_t c = (uint8_t)lut[(z >> 16u) & 15u];
  const uint32_t d = (uint8_t)lut[(z >> 24u) & 15u];
  return (int)(a | (b << 8u) | (c << 16u) | (d << 24u));
}

extern "C" __global__ __launch_bounds__(256) void
light_q5k_q8_m512_simple_kernel(float *out, const unsigned char *packed,
                               const unsigned char *weights, uint32_t n,
                               uint32_t k) {
  const uint64_t output = (uint64_t)blockIdx.x * 256u + threadIdx.x;
  const uint64_t outputs = (uint64_t)512u * n;
  if (output >= outputs) return;
  const uint32_t input_row = (uint32_t)(output / n);
  const uint32_t col = (uint32_t)(output - (uint64_t)input_row * n);
  const uint32_t blocks = k >> 8;
  const unsigned char *row = weights + (uint64_t)col * blocks * 176u;
  const light_ds4_q8_block *q8 = (const light_ds4_q8_block *)packed;
  float acc = 0.0f;
  for (uint32_t kb = 0; kb < blocks; ++kb) {
    const unsigned char *b = row + (uint64_t)kb * 176u;
    const float d = h16(b), dm = h16(b + 2u);
    const unsigned char *scales = b + 4u;
    const unsigned char *qh = b + 16u;
    const unsigned char *ql = b + 48u;
    #pragma unroll
    for (uint32_t g = 0; g < 8u; ++g) {
      uint32_t sc, mn; kscale(scales, g, sc, mn);
      const light_ds4_q8_block &yb =
          q8[((uint64_t)kb * 2u + (g >> 2)) * 512u + input_row];
      const uint32_t yg = g & 3u;
      const __half2 ds = yb.ds[yg];
      int dot = 0;
      #pragma unroll
      for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t z = *(const uint32_t *)(ql + (g >> 1) * 32u + j * 4u);
        const uint32_t h = *(const uint32_t *)(qh + j * 4u);
        const uint32_t lo = (z >> (4u * (g & 1u))) & 0x0f0f0f0fu;
        const uint32_t hi = (((h >> g) & 0x01010101u) << 4u);
        const int xq = *(const int *)(yb.q + yg * 32u + j * 4u);
        dot = __builtin_amdgcn_sudot4(true, (int)(lo | hi), true, xq, dot,
                                      false);
      }
      acc += d * (float)sc * __half2float(__low2half(ds)) * (float)dot -
             dm * (float)mn * __half2float(__high2half(ds));
    }
  }
  out[output] = acc;
}

extern "C" __global__ __launch_bounds__(512) void
light_q5k_q8_m512_tiled_kernel(float *out, const unsigned char *packed,
                              const unsigned char *weights, uint32_t n,
                              uint32_t k) {
  const uint32_t tid = threadIdx.x, lc = tid & 15u, lr = tid >> 4;
  const uint32_t col = blockIdx.x * 16u + lc;
  const uint32_t input_row = blockIdx.y * 32u + lr;
  const uint32_t blocks = k >> 8;
  __shared__ int8_t sw[16][256];
  __shared__ int8_t sx[32][256];
  float acc = 0.0f;
  for (uint32_t kb = 0; kb < blocks; ++kb) {
    if (tid < 256u) {
      const uint32_t kk = tid, g = kk >> 5, q = kk & 31u;
      #pragma unroll
      for (uint32_t c = 0; c < 16u; ++c) {
        const unsigned char *b = weights +
            ((uint64_t)(blockIdx.x * 16u + c) * blocks + kb) * 176u;
        const unsigned char *qh = b + 16u, *ql = b + 48u;
        sw[c][kk] = (int8_t)(((ql[(g >> 1) * 32u + q] >>
                                  (4u * (g & 1u))) & 15u) |
                               (((qh[q] >> g) & 1u) << 4u));
      }
    }
    for (uint32_t i = tid; i < 8192u; i += 512u) {
      const uint32_t r = i >> 8, kk = i & 255u;
      const light_ds4_q8_block &yb =
          ((const light_ds4_q8_block *)packed)
              [((uint64_t)kb * 2u + (kk >> 7)) * 512u +
               blockIdx.y * 32u + r];
      sx[r][kk] = yb.q[kk & 127u];
    }
    __syncthreads();
    const unsigned char *b = weights +
        ((uint64_t)col * blocks + kb) * 176u;
    const float d = h16(b), dm = h16(b + 2u);
    const unsigned char *scales = b + 4u;
    #pragma unroll
    for (uint32_t g = 0; g < 8u; ++g) {
      uint32_t sc, mn; kscale(scales, g, sc, mn);
      const light_ds4_q8_block &yb =
          ((const light_ds4_q8_block *)packed)
              [((uint64_t)kb * 2u + (g >> 2)) * 512u + input_row];
      const __half2 ds = yb.ds[g & 3u];
      int dot = 0;
      #pragma unroll
      for (uint32_t j = 0; j < 8u; ++j) {
        const int wq = *(const int *)(sw[lc] + g * 32u + j * 4u);
        const int xq = *(const int *)(sx[lr] + g * 32u + j * 4u);
        dot = __builtin_amdgcn_sudot4(true, wq, true, xq, dot, false);
      }
      acc += d * (float)sc * __half2float(__low2half(ds)) * (float)dot -
             dm * (float)mn * __half2float(__high2half(ds));
    }
    __syncthreads();
  }
  out[(uint64_t)input_row * n + col] = acc;
}

extern "C" light_status light_q5k_q8_m512_tiled_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || (n & 15u) || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  hipLaunchKernelGGL(light_q5k_q8_m512_tiled_kernel,
                     dim3(n / 16u, 16u), dim3(512u), 0,
                     (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

typedef int light_i2 __attribute__((ext_vector_type(2)));
typedef int light_i4 __attribute__((ext_vector_type(4)));
typedef int light_i8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ int8_t light_iq4_value(uint32_t q) {
  constexpr int8_t values[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                  1,   13,  25,  38,  53,  69,  89, 113};
  return values[q & 15u];
}

static __device__ __forceinline__ uint32_t light_iq4_unpack_word(
    uint32_t packed, uint32_t shift) {
  return (uint32_t)(uint8_t)light_iq4_value(packed >> (shift + 0u)) |
         ((uint32_t)(uint8_t)light_iq4_value(packed >> (shift + 8u)) << 8u) |
         ((uint32_t)(uint8_t)light_iq4_value(packed >> (shift + 16u)) << 16u) |
         ((uint32_t)(uint8_t)light_iq4_value(packed >> (shift + 24u)) << 24u);
}

static __device__ __forceinline__ void light_q5_vec_dot_mma_128(
    const int *__restrict__ tx, const int *__restrict__ ty,
    float *__restrict__ sum, uint32_t kh) {
  const uint32_t wave = threadIdx.y, lane = threadIdx.x;
  const uint32_t wi = wave * 16u + (lane & 15u), half = lane >> 4;
  constexpr uint32_t stride = 76u;
  for (uint32_t sg = 0; sg < 4u; ++sg) {
    const uint32_t g = kh * 4u + sg, ko = g * 8u;
    light_i4 av = *(const light_i4 *)(tx + wi * stride + ko + half * 4u);
    #pragma unroll
    for (uint32_t jg = 0; jg < 8u; ++jg) {
      const uint32_t jr = jg * 16u + (lane & 15u);
      light_i4 bv = *(const light_i4 *)(ty + jr * 36u + 4u + sg * 8u +
                                        half * 4u);
      light_i8 dots = {0,0,0,0,0,0,0,0};
      dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
          true, ((light_i2 *)&av)[0], true, ((light_i2 *)&bv)[0], dots, true);
      dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
          true, ((light_i2 *)&av)[1], true, ((light_i2 *)&bv)[1], dots, true);
      const __half2 ds = ((__half2 *)(ty + jr * 36u))[sg];
      #pragma unroll
      for (uint32_t l = 0; l < 8u; ++l) {
        const uint32_t co = wave * 16u + 8u * half + l;
        const __half2 dm = ((__half2 *)(tx + co * stride + 64u))[g];
        const float2 dm_f = __half22float2(dm);
        const float2 ds_f = __half22float2(ds);
        sum[jg * 8u + l] += dm_f.x * ds_f.x * (float)dots[l];
        sum[jg * 8u + l] += dm_f.y * ds_f.y;
      }
    }
  }
}

template <int QT, bool ADD = false>
__device__ __forceinline__ void light_q45k_q8_m512_wmma_body(
    float *__restrict__ out, const unsigned char *__restrict__ packed,
    const unsigned char *__restrict__ weights,
    uint32_t n, uint32_t k) {
  const uint32_t wave = threadIdx.y, lane = threadIdx.x;
  const uint32_t tid = wave * 32u + lane;
  const uint32_t col0 = blockIdx.x * 128u, row0 = blockIdx.y * 128u;
  const uint32_t blocks = k >> 8, wi = wave * 16u + (lane & 15u);
  const uint32_t half = lane >> 4;
  extern __shared__ int tile[];
  int *ty = tile;
  int *tx = tile + 128u * 36u;
  constexpr uint32_t stride = 76u;
  float acc[64] = {};
  for (uint32_t kb = 0; kb < blocks; ++kb) {
    if constexpr (QT == 5 || QT == 4) {
      #pragma unroll
      for (uint32_t i0 = 0; i0 < 128u; i0 += 8u) {
        const uint32_t c = i0 + wave;
        constexpr uint32_t block_bytes = QT == 5 ? 176u : 144u;
        const unsigned char *b = weights +
            ((uint64_t)(col0 + c) * blocks + kb) * block_bytes;
        const uint32_t ql =
            ((const uint32_t *)(b + (QT == 5 ? 48u : 16u)))[lane];
        const uint32_t ql0 = ql & 0x0f0f0f0fu;
        const uint32_t ql1 = (ql >> 4u) & 0x0f0f0f0fu;
        uint32_t qh0 = 0u, qh1 = 0u;
        if constexpr (QT == 5) {
          const uint32_t qh = ((const uint32_t *)(b + 16u))[lane & 7u];
          qh0 = ((qh >> (2u * (lane >> 3u))) << 4u) & 0x10101010u;
          qh1 = ((qh >> (2u * (lane >> 3u) + 1u)) << 4u) & 0x10101010u;
        }
        const uint32_t ky = 2u * lane;
        const uint32_t kq0 = ky - ky % 16u + lane % 8u;
        tx[c * stride + kq0] = (int)(ql0 | qh0);
        tx[c * stride + kq0 + 8u] = (int)(ql1 | qh1);
      }
    } else if constexpr (QT == 8) {
      #pragma unroll
      for (uint32_t i0 = 0; i0 < 128u; i0 += 8u) {
        const uint32_t c = i0 + wave;
        const unsigned char *b = weights +
            ((uint64_t)(col0 + c) * blocks + kb) * 272u;
        #pragma unroll
        for (uint32_t p = 0; p < 2u; ++p) {
          const uint32_t word = p * 32u + lane;
          const uint32_t g = word >> 3u, qw = word & 7u;
          tx[c * stride + word] =
              ((const int *)(b + g * 34u + 2u))[qw];
        }
      }
    } else if constexpr (QT == 20 || QT == 23) {
      #pragma unroll
      for (uint32_t i0 = 0; i0 < 128u; i0 += 8u) {
        const uint32_t c = i0 + wave, g = lane >> 2u, qi = lane & 3u;
        constexpr uint32_t block_bytes = QT == 20 ? 144u : 136u;
        const unsigned char *b = weights +
            ((uint64_t)(col0 + c) * blocks + kb) * block_bytes;
        const unsigned char *qs = QT == 20 ? b + g * 18u + 2u
                                            : b + 8u + g * 16u;
        const uint32_t z = ((const uint32_t *)qs)[qi];
        tx[c * stride + g * 8u + qi] = (int)light_iq4_unpack_word(z, 0u);
        tx[c * stride + g * 8u + qi + 4u] =
            (int)light_iq4_unpack_word(z, 4u);
      }
    } else {
    for (uint32_t c = 0; c < 128u; ++c) {
      const uint32_t kk = tid, g = kk >> 5, q = kk & 31u;
      constexpr uint32_t block_bytes = QT == 5 ? 176u :
          (QT == 4 ? 144u : (QT == 8 ? 272u : (QT == 20 ? 144u : 136u)));
      const unsigned char *b = weights +
          ((uint64_t)(col0 + c) * blocks + kb) * block_bytes;
      ((int8_t *)(tx + c * stride))[kk] =
          QT == 4 ? (int8_t)(((b + 16u)[(g >> 1) * 32u + q] >>
                                (4u * (g & 1u))) & 15u)
          : QT == 8 ? (int8_t)b[g * 34u + 2u + q]
          : QT == 20 ? light_iq4_value(
                ((b + g * 18u)[2u + (q & 15u)] >> (q < 16u ? 0u : 4u)))
                     : light_iq4_value(
                ((b + 8u + g * 16u)[q & 15u] >> (q < 16u ? 0u : 4u)));
    }
    }
    if (tid < 128u) {
      const unsigned char *b = weights +
          ((uint64_t)(col0 + tid) * blocks + kb) *
              (QT == 5 ? 176u :
               (QT == 4 ? 144u : (QT == 8 ? 272u : (QT == 20 ? 144u : 136u))));
      __half2 *dm = (__half2 *)(tx + tid * stride + 64u);
      #pragma unroll
      for (uint32_t g = 0; g < 8u; ++g) {
        if constexpr (QT == 8) {
          dm[g] = __halves2half2(__float2half(h16(b + g * 34u)),
                                 __float2half(0.0f));
        } else if constexpr (QT == 20) {
          dm[g] = __halves2half2(__float2half(h16(b + g * 18u)),
                                 __float2half(0.0f));
        } else if constexpr (QT == 23) {
          const uint32_t high = (uint32_t)b[2] | ((uint32_t)b[3] << 8u);
          const uint32_t lo = (b[4u + (g >> 1)] >> (4u * (g & 1u))) & 15u;
          const int sc = (int)(lo | (((high >> (2u * g)) & 3u) << 4u)) - 32;
          dm[g] = __halves2half2(__float2half(h16(b) * (float)sc),
                                 __float2half(0.0f));
        } else {
          uint32_t sc, mn; kscale(b + 4u, g, sc, mn);
          dm[g] = __halves2half2(__float2half(h16(b) * (float)sc),
                                 __float2half(-h16(b + 2u) * (float)mn));
        }
      }
    }
    if constexpr (QT == 5) {
      for (uint32_t z = tid; z < 128u * 36u; z += 256u) {
        const uint32_t r = z / 36u, word = z - r * 36u;
        const light_ds4_q8_block &yb =
            ((const light_ds4_q8_block *)packed)
                [(uint64_t)kb * 2u * 512u + row0 + r];
        ty[z] = ((const int *)&yb)[word];
      }
      __syncthreads();
      light_q5_vec_dot_mma_128(tx, ty, acc, 0u);
      __syncthreads();
      for (uint32_t z = tid; z < 128u * 36u; z += 256u) {
        const uint32_t r = z / 36u, word = z - r * 36u;
        const light_ds4_q8_block &yb =
            ((const light_ds4_q8_block *)packed)
                [((uint64_t)kb * 2u + 1u) * 512u + row0 + r];
        ty[z] = ((const int *)&yb)[word];
      }
      __syncthreads();
      light_q5_vec_dot_mma_128(tx, ty, acc, 1u);
      __syncthreads();
    } else {
    #pragma unroll
    for (uint32_t kh = 0; kh < 2u; ++kh) {
      for (uint32_t z = tid; z < 128u * 36u; z += 256u) {
        const uint32_t r = z / 36u, word = z - r * 36u;
        const light_ds4_q8_block &yb =
            ((const light_ds4_q8_block *)packed)
                [((uint64_t)kb * 2u + kh) * 512u + row0 + r];
        ty[z] = ((const int *)&yb)[word];
      }
      __syncthreads();
      for (uint32_t sg = 0; sg < 4u; ++sg) {
        const uint32_t g = kh * 4u + sg, ko = g * 8u;
        light_i4 av = *(const light_i4 *)(tx + wi * stride + ko + half * 4u);
        #pragma unroll
        for (uint32_t jg = 0; jg < 8u; ++jg) {
          const uint32_t jr = jg * 16u + (lane & 15u);
          light_i4 bv = *(const light_i4 *)(ty + jr * 36u + 4u + sg * 8u + half * 4u);
          light_i8 dots = {0,0,0,0,0,0,0,0};
          dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
              true, ((light_i2 *)&av)[0], true, ((light_i2 *)&bv)[0], dots, true);
          dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
              true, ((light_i2 *)&av)[1], true, ((light_i2 *)&bv)[1], dots, true);
          const uint32_t r = jg * 16u + (lane & 15u);
          #pragma unroll
          for (uint32_t l = 0; l < 8u; ++l) {
            const uint32_t co = wave * 16u + 8u * half + l;
            const __half2 dm = ((__half2 *)(tx + co * stride + 64u))[g];
            if constexpr (QT == 8 || QT == 20 || QT == 23) {
              const float d = ((const float *)(ty + r * 36u))[sg];
              acc[jg * 8u + l] += __half2float(__low2half(dm)) * d *
                                   (float)dots[l];
            } else {
              const __half2 ds = ((__half2 *)(ty + r * 36u))[sg];
              acc[jg * 8u + l] += __half2float(__low2half(dm)) *
                                       __half2float(__low2half(ds)) *
                                       (float)dots[l] +
                                   __half2float(__high2half(dm)) *
                                       __half2float(__high2half(ds));
            }
          }
        }
      }
      __syncthreads();
    }
    }
  }
  #pragma unroll
  for (uint32_t jg = 0; jg < 8u; ++jg)
    #pragma unroll
    for (uint32_t l = 0; l < 8u; ++l)
      if constexpr (ADD) {
        const uint64_t oi =
            (uint64_t)(row0 + jg * 16u + (lane & 15u)) * n + col0 +
            wave * 16u + 8u * half + l;
        out[oi] += acc[jg * 8u + l];
      } else {
        out[(uint64_t)(row0 + jg * 16u + (lane & 15u)) * n + col0 +
            wave * 16u + 8u * half + l] = acc[jg * 8u + l];
      }
}

extern "C" __global__ __launch_bounds__(256, 2) void
light_q5k_q8_m512_wmma_kernel(float *__restrict__ out,
                             const unsigned char *__restrict__ packed,
                             const unsigned char *__restrict__ weights, uint32_t n,
                             uint32_t k) {
  light_q45k_q8_m512_wmma_body<5>(out, packed, weights, n, k);
}

extern "C" __global__ __launch_bounds__(256, 2) void
light_q5k_q8_m512_wmma_add_kernel(float *__restrict__ out,
                                 const unsigned char *__restrict__ packed,
                                 const unsigned char *__restrict__ weights,
                                 uint32_t n, uint32_t k) {
  light_q45k_q8_m512_wmma_body<5, true>(out, packed, weights, n, k);
}

extern "C" __global__ __launch_bounds__(256, 2) void
light_q4k_q8_m512_wmma_kernel(float *out, const unsigned char *packed,
                             const unsigned char *weights, uint32_t n,
                             uint32_t k) {
  light_q45k_q8_m512_wmma_body<4>(out, packed, weights, n, k);
}

extern "C" __global__ __launch_bounds__(256, 2) void
light_q8_q8_m512_wmma_kernel(float *out, const unsigned char *packed,
                            const unsigned char *weights, uint32_t n,
                            uint32_t k) {
  light_q45k_q8_m512_wmma_body<8>(out, packed, weights, n, k);
}

extern "C" __global__ __launch_bounds__(256, 2) void
light_iq4nl_q8_m512_wmma_kernel(float *out, const unsigned char *packed,
                               const unsigned char *weights, uint32_t n,
                               uint32_t k) {
  light_q45k_q8_m512_wmma_body<20>(out, packed, weights, n, k);
}

extern "C" __global__ __launch_bounds__(256, 2) void
light_iq4xs_q8_m512_wmma_kernel(float *out, const unsigned char *packed,
                               const unsigned char *weights, uint32_t n,
                               uint32_t k) {
  light_q45k_q8_m512_wmma_body<23>(out, packed, weights, n, k);
}

extern "C" light_status light_q5k_q8_m512_simple_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || (n & 127u) || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  constexpr uint32_t shared_bytes =
      (128u * 36u + 128u * 76u) * sizeof(int);
  if (hipFuncSetAttribute(
          (const void *)light_q5k_q8_m512_wmma_kernel,
          hipFuncAttributeMaxDynamicSharedMemorySize,
          (int)shared_bytes) != hipSuccess)
    return LIGHT_ERR_IO;
  hipLaunchKernelGGL(light_q5k_q8_m512_wmma_kernel,
                     dim3(n / 128u, 4u), dim3(32u, 8u),
                     shared_bytes,
                     (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

extern "C" light_status light_q5k_q8_m512_add_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || (n & 127u) || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  constexpr uint32_t shared_bytes =
      (128u * 36u + 128u * 76u) * sizeof(int);
  if (hipFuncSetAttribute(
          (const void *)light_q5k_q8_m512_wmma_add_kernel,
          hipFuncAttributeMaxDynamicSharedMemorySize,
          (int)shared_bytes) != hipSuccess)
    return LIGHT_ERR_IO;
  hipLaunchKernelGGL(light_q5k_q8_m512_wmma_add_kernel,
                     dim3(n / 128u, 4u), dim3(32u, 8u), shared_bytes,
                     (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

extern "C" light_status light_q4k_q8_m512_large_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || (n & 127u) || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  constexpr uint32_t shared_bytes =
      (128u * 36u + 128u * 76u) * sizeof(int);
  if (hipFuncSetAttribute(
          (const void *)light_q4k_q8_m512_wmma_kernel,
          hipFuncAttributeMaxDynamicSharedMemorySize,
          (int)shared_bytes) != hipSuccess)
    return LIGHT_ERR_IO;
  hipLaunchKernelGGL(light_q4k_q8_m512_wmma_kernel,
                     dim3(n / 128u, 4u), dim3(32u, 8u), shared_bytes,
                     (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

extern "C" light_status light_q8_q8_m512_large_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || (n & 127u) || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  constexpr uint32_t shared_bytes =
      (128u * 36u + 128u * 76u) * sizeof(int);
  if (hipFuncSetAttribute(
          (const void *)light_q8_q8_m512_wmma_kernel,
          hipFuncAttributeMaxDynamicSharedMemorySize,
          (int)shared_bytes) != hipSuccess)
    return LIGHT_ERR_IO;
  hipLaunchKernelGGL(light_q8_q8_m512_wmma_kernel,
                     dim3(n / 128u, 4u), dim3(32u, 8u), shared_bytes,
                     (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

template <typename Kernel>
static light_status light_iq4_m512_large_launch(
    Kernel kernel, float *out, const void *packed, const void *weights,
    uint32_t n, uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || (n & 127u) || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  constexpr uint32_t shared_bytes =
      (128u * 36u + 128u * 76u) * sizeof(int);
  if (hipFuncSetAttribute((const void *)kernel,
                          hipFuncAttributeMaxDynamicSharedMemorySize,
                          (int)shared_bytes) != hipSuccess)
    return LIGHT_ERR_IO;
  hipLaunchKernelGGL(kernel, dim3(n / 128u, 4u), dim3(32u, 8u), shared_bytes,
                     (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

extern "C" light_status light_iq4nl_q8_m512_large_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  return light_iq4_m512_large_launch(light_iq4nl_q8_m512_wmma_kernel,
                                     out, packed, weights, n, k, stream);
}

extern "C" light_status light_iq4xs_q8_m512_large_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  return light_iq4_m512_large_launch(light_iq4xs_q8_m512_wmma_kernel,
                                     out, packed, weights, n, k, stream);
}

extern "C" __global__ __launch_bounds__(256) void
light_q6k_q8_m512_wmma_kernel(float *out, const unsigned char *packed,
                             const unsigned char *weights, uint32_t n,
                             uint32_t k) {
  const uint32_t wave = threadIdx.y, lane = threadIdx.x;
  const uint32_t tid = wave * 32u + lane;
  const uint32_t col0 = blockIdx.x * 128u, row0 = blockIdx.y * 128u;
  const uint32_t blocks = k >> 8, wi = wave * 16u + (lane & 15u);
  const uint32_t half = lane >> 4;
  extern __shared__ int tile[];
  int *ty = tile, *tx = tile + 128u * 36u;
  constexpr uint32_t stride = 72u;
  float acc[8][8] = {};
  for (uint32_t kb = 0; kb < blocks; ++kb) {
    #pragma unroll
    for (uint32_t i0 = 0; i0 < 128u; i0 += 8u) {
      const uint32_t c = i0 + wave, q = lane;
      const unsigned char *b = weights +
          ((uint64_t)(col0 + c) * blocks + kb) * 210u;
      #pragma unroll
      for (uint32_t g = 0; g < 8u; ++g) {
        const uint32_t h = g >> 2u, p = g & 3u;
        const uint32_t z = b[h * 64u + (p & 1u) * 32u + q];
        const uint32_t lo = p < 2u ? (z & 15u) : (z >> 4u);
        const uint32_t hi =
            ((b[128u + h * 32u + q] >> (2u * p)) & 3u) << 4u;
        ((int8_t *)(tx + c * stride))[g * 32u + q] =
            (int8_t)((lo | hi) - 32u);
      }
    }
    if (tid < 128u) {
      const unsigned char *b = weights +
          ((uint64_t)(col0 + tid) * blocks + kb) * 210u;
      *(float *)(tx + tid * stride + 64u) = h16(b + 208u);
      int8_t *sc = (int8_t *)(tx + tid * stride + 65u);
      #pragma unroll
      for (uint32_t s = 0; s < 16u; ++s) sc[s] = (int8_t)b[192u + s];
    }
    #pragma unroll
    for (uint32_t kh = 0; kh < 2u; ++kh) {
      for (uint32_t z = tid; z < 128u * 36u; z += 256u) {
        const uint32_t r = z / 36u, word = z - r * 36u;
        const light_ds4_q8_block &yb =
            ((const light_ds4_q8_block *)packed)
                [((uint64_t)kb * 2u + kh) * 512u + row0 + r];
        ty[z] = ((const int *)&yb)[word];
      }
      __syncthreads();
      for (uint32_t sg = 0; sg < 8u; ++sg) {
        const uint32_t s = kh * 8u + sg, ko = s * 4u;
        light_i2 av = *(const light_i2 *)(tx + wi * stride + ko + half * 2u);
        #pragma unroll
        for (uint32_t jg = 0; jg < 8u; ++jg) {
          const uint32_t jr = jg * 16u + (lane & 15u);
          light_i2 bv = *(const light_i2 *)(ty + jr * 36u + 4u +
                                            (sg >> 1) * 8u +
                                            (sg & 1u) * 4u + half * 2u);
          light_i8 dots = {0,0,0,0,0,0,0,0};
          dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
              true, av, true, bv, dots, false);
          const uint32_t r = jg * 16u + (lane & 15u);
          const float ds =
              ((const float *)(ty + r * 36u))[(sg >> 1) & 3u];
          #pragma unroll
          for (uint32_t l = 0; l < 8u; ++l) {
            const uint32_t co = wave * 16u + 8u * half + l;
            const float d = *(const float *)(tx + co * stride + 64u);
            const int8_t sc = ((const int8_t *)(tx + co * stride + 65u))[s];
            acc[jg][l] += d * (float)sc * ds * (float)dots[l];
          }
        }
      }
      __syncthreads();
    }
  }
  #pragma unroll
  for (uint32_t jg = 0; jg < 8u; ++jg)
    #pragma unroll
    for (uint32_t l = 0; l < 8u; ++l)
      out[(uint64_t)(row0 + jg * 16u + (lane & 15u)) * n + col0 +
          wave * 16u + 8u * half + l] = acc[jg][l];
}

extern "C" light_status light_q6k_q8_m512_large_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || (n & 127u) || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  constexpr uint32_t shared_bytes =
      (128u * 36u + 128u * 72u) * sizeof(int);
  if (hipFuncSetAttribute((const void *)light_q6k_q8_m512_wmma_kernel,
                          hipFuncAttributeMaxDynamicSharedMemorySize,
                          (int)shared_bytes) != hipSuccess)
    return LIGHT_ERR_IO;
  hipLaunchKernelGGL(light_q6k_q8_m512_wmma_kernel,
                     dim3(n / 128u, 4u), dim3(32u, 8u), shared_bytes,
                     (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

extern "C" __global__ __launch_bounds__(256, 2) void
light_q3k_q8_m512_wmma_kernel(float *out, const unsigned char *packed,
                             const unsigned char *weights, uint32_t n,
                             uint32_t k) {
  const uint32_t wave = threadIdx.y, lane = threadIdx.x;
  const uint32_t tid = wave * 32u + lane;
  const uint32_t col0 = blockIdx.x * 128u, row0 = blockIdx.y * 128u;
  const uint32_t blocks = k >> 8, wi = wave * 16u + (lane & 15u);
  const uint32_t half = lane >> 4;
  extern __shared__ int tile[];
  int *ty = tile, *tx = tile + 128u * 36u;
  constexpr uint32_t stride = 72u;
  float acc[8][8] = {};
  for (uint32_t kb = 0; kb < blocks; ++kb) {
    #pragma unroll
    for (uint32_t i0 = 0; i0 < 128u; i0 += 8u) {
      const uint32_t c = i0 + wave, g = lane >> 1u;
      const uint32_t lh = lane & 1u;
      const unsigned char *b = weights +
          ((uint64_t)(col0 + c) * blocks + kb) * 110u;
      const unsigned char *hm = b, *qs = b + 32u;
      const uint32_t nb = g >> 3u, seg = g & 7u, sj = seg >> 1u;
      const uint32_t hh = seg & 1u, bit = 1u << (nb * 4u + sj);
      #pragma unroll
      for (uint32_t j = 0; j < 2u; ++j) {
        uint32_t word = 0u;
        #pragma unroll
        for (uint32_t z = 0; z < 4u; ++z) {
          const uint32_t l = lh * 8u + j * 4u + z;
          int q = (int)((qs[nb * 32u + hh * 16u + l] >> (2u * sj)) & 3u);
          if (!(hm[hh * 16u + l] & bit)) q -= 4;
          word |= (uint32_t)(uint8_t)(int8_t)q << (8u * z);
        }
        tx[c * stride + g * 4u + lh * 2u + j] = (int)word;
      }
    }
    if (tid < 128u) {
      const unsigned char *b = weights +
          ((uint64_t)(col0 + tid) * blocks + kb) * 110u;
      *(float *)(tx + tid * stride + 64u) = h16(b + 108u);
      int8_t *sc = (int8_t *)(tx + tid * stride + 65u);
      #pragma unroll
      for (uint32_t g = 0; g < 16u; ++g) {
        const uint32_t lo = g < 8u ? (b[96u + g] & 15u)
                                    : (b[96u + g - 8u] >> 4u);
        const uint32_t hi = (b[104u + (g & 3u)] >>
                             (2u * (g >> 2u))) & 3u;
        sc[g] = (int8_t)((int)(lo | (hi << 4u)) - 32);
      }
    }
    #pragma unroll
    for (uint32_t kh = 0; kh < 2u; ++kh) {
      for (uint32_t z = tid; z < 128u * 36u; z += 256u) {
        const uint32_t r = z / 36u, word = z - r * 36u;
        const light_ds4_q8_block &yb =
            ((const light_ds4_q8_block *)packed)
                [((uint64_t)kb * 2u + kh) * 512u + row0 + r];
        ty[z] = ((const int *)&yb)[word];
      }
      __syncthreads();
      #pragma unroll
      for (uint32_t sg = 0; sg < 8u; ++sg) {
        const uint32_t g = kh * 8u + sg, ko = g * 4u;
        light_i2 av = *(const light_i2 *)(tx + wi * stride + ko + half * 2u);
        #pragma unroll
        for (uint32_t jg = 0; jg < 8u; ++jg) {
          const uint32_t jr = jg * 16u + (lane & 15u);
          light_i2 bv = *(const light_i2 *)(ty + jr * 36u + 4u +
                                            (sg >> 1u) * 8u +
                                            (sg & 1u) * 4u + half * 2u);
          light_i8 dots = {0,0,0,0,0,0,0,0};
          dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
              true, av, true, bv, dots, false);
          const float ds =
              ((const float *)(ty + jr * 36u))[(sg >> 1u) & 3u];
          #pragma unroll
          for (uint32_t l = 0; l < 8u; ++l) {
            const uint32_t co = wave * 16u + 8u * half + l;
            const float d = *(const float *)(tx + co * stride + 64u);
            const int8_t sc =
                ((const int8_t *)(tx + co * stride + 65u))[g];
            acc[jg][l] += d * (float)sc * ds * (float)dots[l];
          }
        }
      }
      __syncthreads();
    }
  }
  #pragma unroll
  for (uint32_t jg = 0; jg < 8u; ++jg)
    #pragma unroll
    for (uint32_t l = 0; l < 8u; ++l)
      out[(uint64_t)(row0 + jg * 16u + (lane & 15u)) * n + col0 +
          wave * 16u + 8u * half + l] = acc[jg][l];
}

extern "C" light_status light_q3k_q8_m512_large_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || (n & 127u) || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  constexpr uint32_t shared_bytes =
      (128u * 36u + 128u * 72u) * sizeof(int);
  if (hipFuncSetAttribute((const void *)light_q3k_q8_m512_wmma_kernel,
                          hipFuncAttributeMaxDynamicSharedMemorySize,
                          (int)shared_bytes) != hipSuccess)
    return LIGHT_ERR_IO;
  hipLaunchKernelGGL(light_q3k_q8_m512_wmma_kernel,
                     dim3(n / 128u, 4u), dim3(32u, 8u), shared_bytes,
                     (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

extern "C" __global__ __launch_bounds__(256) void
light_iq4xs_q8_matvec_kernel(float *out, const unsigned char *packed,
                              const unsigned char *weights, uint32_t n,
                              uint32_t k) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t col = blockIdx.x * 8u + wave;
  if (col >= n) return;
  const uint32_t blocks = k >> 8;
  const unsigned char *row = weights + (uint64_t)col * blocks * 136u;
  const light_ds4_q8_block *q8 = (const light_ds4_q8_block *)packed;
  float acc = 0.0f;
  for (uint32_t unit = lane; unit < blocks * 8u; unit += 32u) {
    const uint32_t kb = unit >> 3, g = unit & 7u;
    const unsigned char *b = row + (uint64_t)kb * 136u;
    const float d = h16(b);
    const uint32_t high = (uint32_t)b[2] | ((uint32_t)b[3] << 8u);
      const uint32_t lo = (b[4u + (g >> 1)] >> (4u * (g & 1u))) & 15u;
      const int sc = (int)(lo | (((high >> (2u * g)) & 3u) << 4u)) - 32;
      const light_ds4_q8_block &yb = q8[kb * 2u + (g >> 2)];
      const uint32_t yg = g & 3u;
      const float d8 = __half2float(__low2half(yb.ds[yg]));
      const unsigned char *codes = b + 8u + g * 16u;
      int dot = 0;
      #pragma unroll
      for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t z = *(const uint32_t *)(codes + (j & 3u) * 4u);
        const uint32_t nib = j < 4u ? (z & 0x0f0f0f0fu)
                                    : ((z >> 4u) & 0x0f0f0f0fu);
        const int wq = light_iq4nl_pack4(nib);
        const int xq = *(const int *)(yb.q + yg * 32u + j * 4u);
        dot = __builtin_amdgcn_sudot4(true, wq, true, xq, dot, false);
      }
      acc += d * (float)sc * d8 * (float)dot;
  }
  #pragma unroll
  for (uint32_t off = 16u; off; off >>= 1u) acc += __shfl_down(acc, off, 32);
  if (lane == 0u) out[col] = acc;
}

extern "C" light_status light_iq4xs_q8_matvec_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  hipLaunchKernelGGL(light_iq4xs_q8_matvec_kernel, dim3((n + 7u) / 8u),
                     dim3(256u), 0, (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

extern "C" __global__ __launch_bounds__(256) void
light_iq4xs_q8_matvec_rows2_kernel(float *out, const unsigned char *packed,
                                   const unsigned char *weights, uint32_t n,
                                   uint32_t k) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t col = blockIdx.x * 8u + wave;
  if (col >= n) return;
  const uint32_t blocks = k >> 8;
  const unsigned char *row = weights + (uint64_t)col * blocks * 136u;
  const light_ds4_q8_block *q8 = (const light_ds4_q8_block *)packed;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint32_t unit = lane; unit < blocks * 8u; unit += 32u) {
    const uint32_t kb = unit >> 3, g = unit & 7u;
    const unsigned char *b = row + (uint64_t)kb * 136u;
    const float d = h16(b);
    const uint32_t high = (uint32_t)b[2] | ((uint32_t)b[3] << 8u);
    const uint32_t lo = (b[4u + (g >> 1)] >> (4u * (g & 1u))) & 15u;
    const int sc = (int)(lo | (((high >> (2u * g)) & 3u) << 4u)) - 32;
    const uint32_t block = kb * 2u + (g >> 2u), yg = g & 3u;
    const float d80 = __half2float(__low2half(q8[block * 2u + 0u].ds[yg]));
    const float d81 = __half2float(__low2half(q8[block * 2u + 1u].ds[yg]));
    const unsigned char *codes = b + 8u + g * 16u;
    int dot0 = 0, dot1 = 0;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
      const uint32_t z = *(const uint32_t *)(codes + (j & 3u) * 4u);
      const uint32_t nib = j < 4u ? (z & 0x0f0f0f0fu)
                                  : ((z >> 4u) & 0x0f0f0f0fu);
      const int wq = light_iq4nl_pack4(nib);
      dot0 = __builtin_amdgcn_sudot4(true, wq, true,
          *(const int *)(q8[block * 2u + 0u].q + yg * 32u + j * 4u), dot0, false);
      dot1 = __builtin_amdgcn_sudot4(true, wq, true,
          *(const int *)(q8[block * 2u + 1u].q + yg * 32u + j * 4u), dot1, false);
    }
    acc0 += d * (float)sc * d80 * (float)dot0;
    acc1 += d * (float)sc * d81 * (float)dot1;
  }
  #pragma unroll
  for (uint32_t off = 16u; off; off >>= 1u) {
    acc0 += __shfl_down(acc0, off, 32);
    acc1 += __shfl_down(acc1, off, 32);
  }
  if (lane == 0u) { out[col] = acc0; out[(uint64_t)n + col] = acc1; }
}

extern "C" light_status light_iq4xs_q8_matvec_rows2_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  hipLaunchKernelGGL(light_iq4xs_q8_matvec_rows2_kernel,
                     dim3((n + 7u) / 8u), dim3(256u), 0,
                     (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
extern "C" __global__ __launch_bounds__(256) void
light_q3k_q8_matvec_kernel(float *out, const unsigned char *packed,
                            const unsigned char *weights, uint32_t n,
                            uint32_t k) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t col = blockIdx.x * 8u + wave;
  if (col >= n) return;
  const uint32_t blocks = k >> 8;
  const unsigned char *row = weights + (uint64_t)col * blocks * 110u;
  const light_ds4_q8_block *q8 = (const light_ds4_q8_block *)packed;
  float acc = 0.0f;
  for (uint32_t unit = lane; unit < blocks * 16u; unit += 32u) {
    const uint32_t kb = unit >> 4, g = unit & 15u;
    const unsigned char *b = row + (uint64_t)kb * 110u;
    const unsigned char *hm = b, *qs = b + 32u, *scales = b + 96u;
    const uint32_t nb = g >> 3, seg = g & 7u, sj = seg >> 1,
                   hh = seg & 1u, bit = 1u << (nb * 4u + sj);
    const uint32_t lo = g < 8u ? (scales[g] & 15u)
                                : (scales[g - 8u] >> 4u);
    const uint32_t hi = (scales[8u + (g & 3u)] >> (2u * (g >> 2u))) & 3u;
    const int scale = (int)(lo | (hi << 4u)) - 32;
    const light_ds4_q8_block &yb = q8[kb * 2u + (g >> 3u)];
    const uint32_t yg = g & 1u;
    int dot = 0;
    #pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
      uint32_t wq = 0u;
      #pragma unroll
      for (uint32_t z = 0; z < 4u; ++z) {
        const uint32_t l = j * 4u + z;
        int q = (int)((qs[nb * 32u + hh * 16u + l] >> (2u * sj)) & 3u);
        if (!(hm[hh * 16u + l] & bit)) q -= 4;
        wq |= (uint32_t)(uint8_t)(int8_t)q << (8u * z);
      }
      const int xq = *(const int *)(yb.q + yg * 16u + j * 4u);
      dot = __builtin_amdgcn_sudot4(true, (int)wq, true, xq, dot, false);
    }
    acc += h16(b + 108u) * (float)scale *
           __half2float(__low2half(yb.ds[(g >> 1u) & 3u])) * (float)dot;
  }
  #pragma unroll
  for (uint32_t off = 16u; off; off >>= 1u) acc += __shfl_down(acc, off, 32);
  if (lane == 0u) out[col] = acc;
}

extern "C" light_status light_q3k_q8_matvec_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  hipLaunchKernelGGL(light_q3k_q8_matvec_kernel, dim3((n + 7u) / 8u),
                     dim3(256u), 0, (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
extern "C" __global__ __launch_bounds__(256) void
light_q4k_q8_matvec_kernel(float *out, const unsigned char *packed,
                            const unsigned char *weights, uint32_t n,
                            uint32_t k) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t col = blockIdx.x * 8u + wave;
  if (col >= n) return;
  const uint32_t blocks = k >> 8;
  const unsigned char *row = weights + (uint64_t)col * blocks * 144u;
  const light_ds4_q8_block *q8 = (const light_ds4_q8_block *)packed;
  float acc = 0.0f;
  for (uint32_t unit = lane; unit < blocks * 8u; unit += 32u) {
    const uint32_t kb = unit >> 3, g = unit & 7u;
    const unsigned char *b = row + (uint64_t)kb * 144u;
    const float d = h16(b), dm = h16(b + 2u);
    uint32_t sc, mn;
    kscale(b + 4u, g, sc, mn);
    const unsigned char *ql = b + 16u;
    const light_ds4_q8_block &yb = q8[kb * 2u + (g >> 2)];
    const uint32_t yg = g & 3u;
    const __half2 ds = yb.ds[yg];
    int dot = 0;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
      const uint32_t z = *(const uint32_t *)(ql + (g >> 1) * 32u + j * 4u);
      const uint32_t q = (z >> (4u * (g & 1u))) & 0x0f0f0f0fu;
      const int xq = *(const int *)(yb.q + yg * 32u + j * 4u);
      dot = __builtin_amdgcn_sudot4(false, (int)q, true, xq, dot, false);
    }
    acc += d * (float)sc * __half2float(__low2half(ds)) * (float)dot -
           dm * (float)mn * __half2float(__high2half(ds));
  }
  #pragma unroll
  for (uint32_t off = 16u; off; off >>= 1u) acc += __shfl_down(acc, off, 32);
  if (lane == 0u) out[col] = acc;
}

extern "C" light_status light_q4k_q8_matvec_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  hipLaunchKernelGGL(light_q4k_q8_matvec_kernel, dim3((n + 7u) / 8u),
                     dim3(256u), 0, (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}

extern "C" __global__ __launch_bounds__(256) void
light_q4k_q8_matvec_rows2_kernel(float *out, const unsigned char *packed,
                                 const unsigned char *weights, uint32_t n,
                                 uint32_t k) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t col = blockIdx.x * 8u + wave;
  if (col >= n) return;
  const uint32_t blocks = k >> 8;
  const unsigned char *row = weights + (uint64_t)col * blocks * 144u;
  const light_ds4_q8_block *q8 = (const light_ds4_q8_block *)packed;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint32_t unit = lane; unit < blocks * 8u; unit += 32u) {
    const uint32_t kb = unit >> 3, g = unit & 7u;
    const unsigned char *b = row + (uint64_t)kb * 144u;
    const float d = h16(b), dm = h16(b + 2u);
    uint32_t sc, mn;
    kscale(b + 4u, g, sc, mn);
    const unsigned char *ql = b + 16u;
    const uint32_t block = kb * 2u + (g >> 2u), yg = g & 3u;
    const __half2 ds0 = q8[block * 2u + 0u].ds[yg];
    const __half2 ds1 = q8[block * 2u + 1u].ds[yg];
    int dot0 = 0, dot1 = 0;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
      const uint32_t z = *(const uint32_t *)(ql + (g >> 1) * 32u + j * 4u);
      const int wq = (int)((z >> (4u * (g & 1u))) & 0x0f0f0f0fu);
      dot0 = __builtin_amdgcn_sudot4(false, wq, true,
          *(const int *)(q8[block * 2u + 0u].q + yg * 32u + j * 4u), dot0, false);
      dot1 = __builtin_amdgcn_sudot4(false, wq, true,
          *(const int *)(q8[block * 2u + 1u].q + yg * 32u + j * 4u), dot1, false);
    }
    acc0 += d * (float)sc * __half2float(__low2half(ds0)) * (float)dot0 -
            dm * (float)mn * __half2float(__high2half(ds0));
    acc1 += d * (float)sc * __half2float(__low2half(ds1)) * (float)dot1 -
            dm * (float)mn * __half2float(__high2half(ds1));
  }
  #pragma unroll
  for (uint32_t off = 16u; off; off >>= 1u) {
    acc0 += __shfl_down(acc0, off, 32);
    acc1 += __shfl_down(acc1, off, 32);
  }
  if (lane == 0u) { out[col] = acc0; out[(uint64_t)n + col] = acc1; }
}

extern "C" light_status light_q4k_q8_matvec_rows2_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || !k || (k & 255u))
    return LIGHT_ERR_ARGUMENT;
  hipLaunchKernelGGL(light_q4k_q8_matvec_rows2_kernel,
                     dim3((n + 7u) / 8u), dim3(256u), 0,
                     (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
extern "C" __global__ __launch_bounds__(256) void
light_q8_q8_matvec_kernel(float *out, const unsigned char *packed,
                           const unsigned char *weights, uint32_t n,
                           uint32_t k) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t col = blockIdx.x * 8u + wave;
  if (col >= n) return;
  const uint32_t blocks = k >> 5;
  const unsigned char *row = weights + (uint64_t)col * blocks * 34u;
  const light_ds4_q8_block *q8 = (const light_ds4_q8_block *)packed;
  float acc = 0.0f;
  for (uint32_t qb = lane; qb < blocks; qb += 32u) {
    const unsigned char *b = row + (uint64_t)qb * 34u;
    const light_ds4_q8_block &yb = q8[qb >> 2];
    const uint32_t yg = qb & 3u;
    int dot = 0;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
      const int wq = *(const int *)(b + 2u + j * 4u);
      const int xq = *(const int *)(yb.q + yg * 32u + j * 4u);
      dot = __builtin_amdgcn_sudot4(true, wq, true, xq, dot, false);
    }
    acc += h16(b) * __half2float(__low2half(yb.ds[yg])) * (float)dot;
  }
  #pragma unroll
  for (uint32_t off = 16u; off; off >>= 1u) acc += __shfl_down(acc, off, 32);
  if (lane == 0u) out[col] = acc;
}

extern "C" light_status light_q8_q8_matvec_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || !k || (k & 511u))
    return LIGHT_ERR_ARGUMENT;
  hipLaunchKernelGGL(light_q8_q8_matvec_kernel, dim3((n + 7u) / 8u),
                     dim3(256u), 0, (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
extern "C" __global__ __launch_bounds__(256) void
light_iq4nl_q8_matvec_kernel(float *out, const unsigned char *packed,
                              const unsigned char *weights, uint32_t n,
                              uint32_t k) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t col = blockIdx.x * 8u + wave;
  if (col >= n) return;
  const uint32_t blocks = k >> 5;
  const unsigned char *row = weights + (uint64_t)col * blocks * 18u;
  const light_ds4_q8_block *q8 = (const light_ds4_q8_block *)packed;
  float acc = 0.0f;
  for (uint32_t qb = lane; qb < blocks; qb += 32u) {
    const unsigned char *b = row + (uint64_t)qb * 18u;
    const light_ds4_q8_block &yb = q8[qb >> 2];
    const uint32_t yg = qb & 3u;
    int dot = 0;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
      const uint32_t z = *(const uint32_t *)(b + 2u + (j & 3u) * 4u);
      const uint32_t nib = j < 4u ? (z & 0x0f0f0f0fu)
                                  : ((z >> 4u) & 0x0f0f0f0fu);
      const int wq = light_iq4nl_pack4(nib);
      const int xq = *(const int *)(yb.q + yg * 32u + j * 4u);
      dot = __builtin_amdgcn_sudot4(true, wq, true, xq, dot, false);
    }
    acc += h16(b) * __half2float(__low2half(yb.ds[yg])) * (float)dot;
  }
  #pragma unroll
  for (uint32_t off = 16u; off; off >>= 1u) acc += __shfl_down(acc, off, 32);
  if (lane == 0u) out[col] = acc;
}

extern "C" light_status light_iq4nl_q8_matvec_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || !k || (k & 511u))
    return LIGHT_ERR_ARGUMENT;
  hipLaunchKernelGGL(light_iq4nl_q8_matvec_kernel, dim3((n + 7u) / 8u),
                     dim3(256u), 0, (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
extern "C" __global__ __launch_bounds__(1024) void
light_q4k_q8_m512_kernel(float *out, const unsigned char *packed,
                          const unsigned char *weights, uint32_t n,
                          uint32_t k) {
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t n0 = blockIdx.x * 16u, parity = lane >> 4,
                 row_lane = lane & 15u, col_lane = lane & 15u;
  __shared__ int8_t sw[512];
  const uint32_t blocks = k >> 8;
  const uint32_t row = wave * 16u + row_lane;
  float acc[8] = {0,0,0,0,0,0,0,0};
  for (uint32_t k0 = 0; k0 < k; k0 += 32u) {
    if (tid < 512u) {
      const uint32_t kk = tid >> 4, nn = tid & 15u, kval = k0 + kk;
      const unsigned char *b = weights +
          ((uint64_t)(n0 + nn) * blocks + (kval >> 8)) * 144u;
      const uint32_t g = (kval & 255u) >> 5;
      sw[kk * 16u + nn] = (int8_t)((b[16u + (g >> 1u) * 32u +
          (kval & 31u)] >> (4u * (g & 1u))) & 15u);
    }
    __syncthreads();
    light_i8 dots = {0,0,0,0,0,0,0,0};
    light_i4 wv = {0,0,0,0}, xv = {0,0,0,0};
    const uint32_t input_row = wave * 16u + row_lane;
    const light_ds4_q8_block &input_block =
        ((const light_ds4_q8_block *)packed)[(k0 >> 7) * 512u + input_row];
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) {
      ((int8_t *)&wv)[i] = sw[(16u * parity + i) * 16u + row_lane];
      ((int8_t *)&xv)[i] = input_block.q[(k0 & 127u) + 16u * parity + i];
    }
    dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        false, ((light_i2 *)&wv)[0], true, ((light_i2 *)&xv)[0], dots, false);
    dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
        false, ((light_i2 *)&wv)[1], true, ((light_i2 *)&xv)[1], dots, false);
    const __half2 ds = input_block.ds[(k0 >> 5) & 3u];
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
      const uint32_t cc = 8u * parity + i;
      const unsigned char *wb = weights +
          ((uint64_t)(n0 + cc) * blocks + (k0 >> 8)) * 144u;
      uint32_t sc, mn;
      kscale(wb + 4u, (k0 & 255u) >> 5, sc, mn);
      acc[i] += h16(wb) * (float)sc * __half2float(__low2half(ds)) *
                    (float)dots[i] -
                h16(wb + 2u) * (float)mn * __half2float(__high2half(ds));
    }
    __syncthreads();
  }
  #pragma unroll
  for (uint32_t i = 0; i < 8u; ++i)
    out[(uint64_t)(wave * 16u + row_lane) * n + n0 + 8u * parity + i] = acc[i];
}

extern "C" light_status light_q4k_q8_m512_launch(
    float *out, const void *packed, const void *weights, uint32_t n,
    uint32_t k, void *stream) {
  if (!out || !packed || !weights || !n || (n & 15u) || !k || (k & 511u))
    return LIGHT_ERR_ARGUMENT;
  hipLaunchKernelGGL(light_q4k_q8_m512_kernel, dim3(n / 16u), dim3(1024u), 0,
                     (hipStream_t)stream, out,
                     (const unsigned char *)packed,
                     (const unsigned char *)weights, n, k);
  return hipGetLastError() == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
