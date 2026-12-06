#include "light_gpu_topk.h"
#include "light_stream.h"
#include <hip/hip_runtime.h>
#include <rocprim/block/block_radix_sort.hpp>
#include <algorithm>
#include <cmath>
#include <new>
#include <vector>

namespace {
constexpr uint32_t vocabulary = 200058, partition_size = 4096;
constexpr uint32_t partitions = (vocabulary + partition_size - 1) / partition_size;
__device__ bool better(double a, uint32_t ai, double b, uint32_t bi) {
  return a > b || (a == b && ai < bi);
}
struct draft_history {
  const uint32_t *seen;
  double penalty;
  __device__ double adjustment(uint32_t row, uint32_t token) const {
    return seen && seen[token] <= row ? penalty : 0.0;
  }
  __device__ uint32_t invalid_bit(uint32_t) const { return 1; }
};
struct batch_history {
  const uint32_t *bits;
  const double *penalties;
  __device__ double adjustment(uint32_t row, uint32_t token) const {
    return bits && (bits[row * LIGHT_TOPK_HISTORY_WORDS + token / 32] & (1u << (token % 32)))
        ? penalties[row] : 0.0;
  }
  __device__ uint32_t invalid_bit(uint32_t row) const { return 1u << (row & 31); }
};
template <bool final, typename History>
__global__ __launch_bounds__(256) void select_topk(const float *logits, History history,
                                                   const light_topk_entry *input, light_topk_entry *output,
                                                   uint32_t k, uint32_t *invalid,
                                                   const uint32_t *counts = nullptr) {
  __shared__ double wave_scores[8];
  __shared__ uint32_t wave_ids[8], winner_id;
  const uint32_t row = blockIdx.y, partition = blockIdx.x, tid = threadIdx.x;
  if (counts && counts[row] >= k && counts[row] <= 1024)
    return;
  const uint32_t length = final ? partitions * k : vocabulary;
  double values[16]; uint32_t ids[16];
  for (uint32_t j = 0; j < 16; ++j) {
    const uint32_t index = (final ? 0u : partition * partition_size) + tid + j * 256;
    ids[j] = UINT32_MAX; values[j] = -INFINITY;
    if (index >= length) continue;
    if constexpr (final) {
      const auto entry = input[row * partitions * k + index];
      values[j] = entry.score; ids[j] = entry.token;
    } else {
      const double score = logits[(uint64_t)row * vocabulary + index];
      if (!isfinite(score)) atomicOr(invalid, history.invalid_bit(row));
      values[j] = static_cast<float>(score) - static_cast<float>(history.adjustment(row, index));
      ids[j] = index;
    }
  }
  for (uint32_t rank = 0; rank < k; ++rank) {
    double best = -INFINITY; uint32_t id = UINT32_MAX;
    for (uint32_t j = 0; j < 16; ++j)
      if (better(values[j], ids[j], best, id)) { best = values[j]; id = ids[j]; }
    for (uint32_t step = 16; step; step >>= 1) {
      const double other = __shfl_down(best, step, 32);
      const uint32_t other_id = __shfl_down(id, step, 32);
      if (better(other, other_id, best, id)) { best = other; id = other_id; }
    }
    if (!(tid & 31u)) { wave_scores[tid >> 5] = best; wave_ids[tid >> 5] = id; }
    __syncthreads();
    if (tid < 32) {
      best = tid < 8 ? wave_scores[tid] : -INFINITY;
      id = tid < 8 ? wave_ids[tid] : UINT32_MAX;
      for (uint32_t step = 16; step; step >>= 1) {
        const double other = __shfl_down(best, step, 32);
        const uint32_t other_id = __shfl_down(id, step, 32);
        if (better(other, other_id, best, id)) { best = other; id = other_id; }
      }
      if (!tid) {
        winner_id = id;
        output[(final ? row : row * partitions + partition) * k + rank] = {
            best, id, final && id < vocabulary ? logits[(uint64_t)row * vocabulary + id] : 0.f};
      }
    }
    __syncthreads();
    for (uint32_t j = 0; j < 16; ++j)
      if (ids[j] == winner_id) { values[j] = -INFINITY; ids[j] = UINT32_MAX; }
    __syncthreads();
  }
}
// A strided vocabulary sample supplies a threshold. Every score at or above it is
// counted. Rows with too few candidates or overflow use the complete partition sort.
__global__ void rank_threshold(const float *logits, batch_history history, float *threshold) {
  using sorter = rocprim::block_radix_sort<float, 256, 16>;
  __shared__ typename sorter::storage_type tmp;
  float vals[16];
  for (int j = 0; j < 16; ++j) {
    unsigned id = (j * 256 + threadIdx.x) * 48 + blockIdx.x % 48;
    vals[j] = logits[(size_t)blockIdx.x * vocabulary + id] - (float)history.adjustment(blockIdx.x, id);
  }
  sorter().sort_desc_to_striped(vals, tmp);
  if (threadIdx.x == 3)
    threshold[blockIdx.x] = vals[0];
}
__global__ void rank_filter(const float *logits, batch_history history, const float *threshold,
                            uint32_t *counts, uint32_t *ids, uint32_t *invalid) {
  unsigned row = blockIdx.y, id = blockIdx.x * blockDim.x + threadIdx.x;
  float raw = id < vocabulary ? logits[(size_t)row * vocabulary + id] : -INFINITY;
  if (id < vocabulary && !isfinite(raw))
    atomicOr(invalid, 1u << (row & 31));
  bool keep = id < vocabulary && raw - (float)history.adjustment(row, id) >= threshold[row];
  unsigned mask = (unsigned)__ballot(keep), lane = threadIdx.x & 31, base = 0;
  if (!mask)
    return;
  if (!lane)
    base = atomicAdd(counts + row, __popc(mask));
  base = __shfl(base, 0, 32) + __popc(mask & ((1u << lane) - 1u));
  if (keep && base < 1024)
    ids[row * 1024 + base] = id;
}
__global__ void rank_candidates(const float *logits, batch_history history, const uint32_t *counts,
                                const uint32_t *ids, unsigned k, light_topk_entry *result) {
  unsigned row = blockIdx.x, count = counts[row];
  if (count < k || count > 1024)
    return;
  using sorter = rocprim::block_radix_sort<unsigned long long, 256, 4>;
  __shared__ typename sorter::storage_type tmp;
  unsigned long long keys[4];
  for (int j = 0; j < 4; ++j) {
    unsigned i = j * 256 + threadIdx.x;
    keys[j] = 0;
    if (i >= count)
      continue;
    unsigned id = ids[row * 1024 + i];
    float score = logits[(size_t)row * vocabulary + id] - (float)history.adjustment(row, id);
    unsigned bits = __builtin_bit_cast(unsigned, score == 0.f ? 0.f : score);
    unsigned sorted = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
    keys[j] = ((unsigned long long)sorted << 32) | (~id);
  }
  sorter().sort_desc_to_striped(keys, tmp);
  if (threadIdx.x < k) {
    unsigned id = ~(unsigned)keys[0];
    float raw = logits[(size_t)row * vocabulary + id];
    result[row * k + threadIdx.x] = {raw - (float)history.adjustment(row, id), id, raw};
  }
}
}
struct light_gpu_topk {
  void *allocation = nullptr;
  light_topk_entry *partial = nullptr, *result = nullptr;
  uint32_t *seen = nullptr, *invalid = nullptr, maximum = 0;
  double *penalties = nullptr;
  uint32_t *counts = nullptr, *ids = nullptr;
  float *threshold = nullptr;
  std::vector<light_topk_entry> host;
};
extern "C" light_status light_gpu_topk_create(light_gpu_topk **out, uint32_t rows) {
  if (!out || !rows || rows > 512)
    return LIGHT_ERR_ARGUMENT;
  *out = nullptr;
  try {
    auto *context = new light_gpu_topk;
    const uint64_t partial_bytes = (uint64_t)rows * partitions * 33 * sizeof(light_topk_entry);
    const uint64_t result_bytes = (uint64_t)rows * 33 * sizeof(light_topk_entry);
    const uint64_t history_words = std::max<uint64_t>(vocabulary, (uint64_t)rows * LIGHT_TOPK_HISTORY_WORDS);
    if (hipMalloc(&context->allocation, partial_bytes + result_bytes + rows * sizeof(double) +
                                            (history_words + 1 + (uint64_t)rows * 1026) * 4) != hipSuccess) {
      delete context; return LIGHT_ERR_NOMEM;
    }
    context->partial = (light_topk_entry *)context->allocation;
    context->result = (light_topk_entry *)((unsigned char *)context->allocation + partial_bytes);
    context->penalties = (double *)((unsigned char *)context->result + result_bytes);
    context->seen = (uint32_t *)(context->penalties + rows);
    context->invalid = context->seen + history_words;
    context->counts = context->invalid + 1;
    context->threshold = (float *)(context->counts + rows);
    context->ids = (uint32_t *)(context->threshold + rows);
    context->maximum = rows;
    try { context->host.resize(rows * 33); }
    catch (...) { light_gpu_topk_free(context); throw; }
    *out = context;
    return LIGHT_OK;
  } catch (...) { return LIGHT_ERR_NOMEM; }
}
extern "C" void light_gpu_topk_free(light_gpu_topk *context) {
  if (!context) return;
  (void)hipFree(context->allocation);
  delete context;
}
template<typename History>
static light_status read_topk(light_gpu_topk *context, const float *logits,
    uint32_t rows, uint32_t k, const uint32_t *seen, size_t seen_bytes, History history,
    const light_topk_entry **output, uint32_t *invalid_rows) {
  if (!logits || !rows || rows > context->maximum || !k || k > 33 || !output)
    return LIGHT_ERR_ARGUMENT;
  *output = nullptr;
  const auto stream = (hipStream_t)light_stream_resolve(nullptr);
  // Drain before returning an error: an enqueued copy may still reference
  // the caller's prefix array or the local invalid flag.
  const auto fail = [&]() { (void)hipStreamSynchronize(stream); return LIGHT_ERR_IO; };
  if (hipMemsetAsync(context->invalid, 0, 4, stream) != hipSuccess ||
      (seen && hipMemcpyAsync(context->seen, seen, seen_bytes,
                             hipMemcpyHostToDevice, stream) != hipSuccess)) return fail();
  const uint32_t *counts = nullptr;
  if constexpr (std::is_same_v<History, batch_history>) {
    if (rows >= 16 && !std::getenv("LIGHT_INKLING_DENSE_RANK")) {
      if (hipMemsetAsync(context->counts, 0, rows * sizeof(uint32_t), stream) != hipSuccess)
        return fail();
      rank_threshold<<<rows, 256, 0, stream>>>(logits, history, context->threshold);
      rank_filter<<<dim3((vocabulary + 255) / 256, rows), 256, 0, stream>>>(
          logits, history, context->threshold, context->counts, context->ids, context->invalid);
      rank_candidates<<<rows, 256, 0, stream>>>(logits, history, context->counts, context->ids, k,
                                                context->result);
      counts = context->counts;
    }
  }
  select_topk<false><<<dim3(partitions, rows), 256, 0, stream>>>(logits, history, nullptr, context->partial,
                                                                 k, context->invalid, counts);
  select_topk<true><<<dim3(1, rows), 256, 0, stream>>>(logits, draft_history{}, context->partial,
                                                       context->result, k, context->invalid, counts);
  uint32_t invalid = 0;
  if (hipGetLastError() != hipSuccess ||
      hipMemcpyAsync(context->host.data(), context->result, rows * k * sizeof(light_topk_entry),
                     hipMemcpyDeviceToHost, stream) != hipSuccess ||
      hipMemcpyAsync(&invalid, context->invalid, 4, hipMemcpyDeviceToHost, stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess) return fail();
  if (invalid_rows) *invalid_rows = invalid;
  else if (invalid) return LIGHT_ERR_FORMAT;
  *output = context->host.data();
  return LIGHT_OK;
}
extern "C" light_status light_gpu_topk_read(light_gpu_topk *context,
    const float *logits, uint32_t rows, uint32_t k, const uint32_t *seen,
    double penalty, const light_topk_entry **output) {
  if (!context || !std::isfinite(penalty)) return LIGHT_ERR_ARGUMENT;
  return read_topk(context, logits, rows, k, seen, vocabulary * sizeof(uint32_t),
                  draft_history{seen ? context->seen : nullptr, penalty}, output, nullptr);
}
extern "C" light_status light_gpu_topk_read_batch(light_gpu_topk *context,
    const float *logits, uint32_t rows, uint32_t k, const uint32_t *bits,
    const double *penalties, const light_topk_entry **output, uint32_t *invalid_rows) {
  if (!context || !logits || !rows || rows > context->maximum || !k || k > 33 || !output || !penalties ||
      !invalid_rows)
    return LIGHT_ERR_ARGUMENT;
  batch_history history{bits ? context->seen : nullptr, context->penalties};
  for (uint32_t row = 0; row < rows; ++row) {
    if (!std::isfinite(penalties[row])) return LIGHT_ERR_ARGUMENT;
  }
  auto stream = (hipStream_t)light_stream_resolve(nullptr);
  if (hipMemcpyAsync(context->penalties, penalties, rows * sizeof(double), hipMemcpyHostToDevice, stream) !=
      hipSuccess)
    return LIGHT_ERR_IO;
  return read_topk(context, logits, rows, k, bits, rows * LIGHT_TOPK_HISTORY_WORDS * sizeof(uint32_t),
                   history, output, invalid_rows);
}

namespace {
// Each workgroup reduces a contiguous tile. The second pass combines the
// tile normalizers in log space and gathers just the observed token.
__device__ float score_reduce(float value, float *shared, bool maximum) {
  const unsigned lane = threadIdx.x;
  shared[lane] = value;
  __syncthreads();
  for (unsigned step = 128; step; step >>= 1) {
    if (lane < step) shared[lane] = maximum ? fmaxf(shared[lane], shared[lane+step])
                                             : shared[lane] + shared[lane+step];
    __syncthreads();
  }
  value = shared[0];
  __syncthreads();
  return value;
}
constexpr unsigned score_tile = 1024, score_tiles = (vocabulary + score_tile - 1) / score_tile;
__global__ void score_partitions(const float *logits, float *partial) {
  __shared__ float shared[256];
  const unsigned first = blockIdx.x * score_tile + threadIdx.x;
  float values[4], maximum = -INFINITY;
  for (unsigned i = 0; i < 4; ++i) {
    unsigned id = first + i*256;
    values[i] = id < vocabulary ? logits[(size_t)blockIdx.y*vocabulary+id] : -INFINITY;
    maximum = fmaxf(maximum, values[i]);
  }
  maximum = score_reduce(maximum, shared, true);
  float sum = 0;
  for (float value : values) sum += expf(value - maximum);
  sum = score_reduce(sum, shared, false);
  if (!threadIdx.x) partial[blockIdx.y*score_tiles+blockIdx.x] = maximum + logf(sum);
}
__global__ void score_observed(const float *logits, const float *partial,
                               const uint32_t *tokens, double *output) {
  __shared__ float shared[256];
  unsigned row = blockIdx.x;
  float value = threadIdx.x < score_tiles ? partial[row*score_tiles+threadIdx.x] : -INFINITY;
  float maximum = score_reduce(value, shared, true);
  float sum = score_reduce(expf(value-maximum), shared, false);
  if (!threadIdx.x)
    output[row] = exp((double)logits[(size_t)row*vocabulary+tokens[row]] - maximum) / sum;
}
}
extern "C" light_status light_gpu_observed_probs(light_gpu_topk *ctx, const float *logits,
    uint32_t rows, const int *tokens, double *probabilities) {
  if (!ctx || !rows || rows > ctx->maximum || !logits || !tokens || !probabilities)
    return LIGHT_ERR_ARGUMENT;
  const auto stream = (hipStream_t)light_stream_resolve(nullptr);
  auto *partial = reinterpret_cast<float *>(ctx->partial);
  if (hipMemcpyAsync(ctx->seen, tokens, rows*sizeof(int), hipMemcpyHostToDevice, stream) != hipSuccess)
    return LIGHT_ERR_IO;
  score_partitions<<<dim3(score_tiles, rows), 256, 0, stream>>>(logits, partial);
  score_observed<<<rows, 256, 0, stream>>>(logits, partial, ctx->seen, ctx->penalties);
  auto status = hipGetLastError();
  if (status == hipSuccess)
    status = hipMemcpyAsync(probabilities, ctx->penalties, rows*sizeof(double), hipMemcpyDeviceToHost, stream);
  return hipStreamSynchronize(stream) == hipSuccess && status == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
}
