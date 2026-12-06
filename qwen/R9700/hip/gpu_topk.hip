#include "light_gpu_topk.h"
#include "light_stream.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <new>
#include <vector>

namespace {
constexpr uint32_t vocabulary = 248320, partition_size = 4096;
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
  double penalties[8];
  __device__ double adjustment(uint32_t row, uint32_t token) const {
    return bits && (bits[row * LIGHT_TOPK_HISTORY_WORDS + token / 32] & (1u << (token % 32)))
        ? penalties[row] : 0.0;
  }
  __device__ uint32_t invalid_bit(uint32_t row) const { return 1u << row; }
};
template<bool final, typename History>
__global__ __launch_bounds__(256) void select_topk(const float *logits,
    History history, const light_topk_entry *input,
    light_topk_entry *output, uint32_t k, uint32_t *invalid) {
  __shared__ double wave_scores[8];
  __shared__ uint32_t wave_ids[8], winner_id;
  const uint32_t row = blockIdx.y, partition = blockIdx.x, tid = threadIdx.x;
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
      values[j] = score - history.adjustment(row, index);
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
        output[(final ? row : row * partitions + partition) * k + rank] = {best, id, 0};
      }
    }
    __syncthreads();
    for (uint32_t j = 0; j < 16; ++j)
      if (ids[j] == winner_id) { values[j] = -INFINITY; ids[j] = UINT32_MAX; }
    __syncthreads();
  }
}
}
struct light_gpu_topk {
  void *allocation = nullptr;
  light_topk_entry *partial = nullptr, *result = nullptr;
  uint32_t *seen = nullptr, *invalid = nullptr, maximum = 0;
  std::vector<light_topk_entry> host;
};
extern "C" light_status light_gpu_topk_create(light_gpu_topk **out, uint32_t rows) {
  if (!out || !rows || rows > 64) return LIGHT_ERR_ARGUMENT;
  *out = nullptr;
  try {
    auto *context = new light_gpu_topk;
    const uint64_t partial_bytes = (uint64_t)rows * partitions * 32 * sizeof(light_topk_entry);
    const uint64_t result_bytes = (uint64_t)rows * 32 * sizeof(light_topk_entry);
    if (hipMalloc(&context->allocation, partial_bytes + result_bytes + (vocabulary + 1ull) * 4) != hipSuccess) {
      delete context; return LIGHT_ERR_NOMEM;
    }
    context->partial = (light_topk_entry *)context->allocation;
    context->result = (light_topk_entry *)((unsigned char *)context->allocation + partial_bytes);
    context->seen = (uint32_t *)((unsigned char *)context->result + result_bytes);
    context->invalid = context->seen + vocabulary;
    context->maximum = rows;
    try { context->host.resize(rows * 32); }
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
  if (!logits || !rows || rows > context->maximum || !k || k > 32 || !output)
    return LIGHT_ERR_ARGUMENT;
  *output = nullptr;
  const auto stream = (hipStream_t)light_stream_resolve(nullptr);
  // Drain before returning an error: an enqueued copy may still reference
  // the caller's prefix array or the local invalid flag.
  const auto fail = [&]() { (void)hipStreamSynchronize(stream); return LIGHT_ERR_IO; };
  if (hipMemsetAsync(context->invalid, 0, 4, stream) != hipSuccess ||
      (seen && hipMemcpyAsync(context->seen, seen, seen_bytes,
                             hipMemcpyHostToDevice, stream) != hipSuccess)) return fail();
  select_topk<false><<<dim3(partitions, rows), 256, 0, stream>>>(logits, history,
      nullptr, context->partial, k, context->invalid);
  select_topk<true><<<dim3(1, rows), 256, 0, stream>>>(nullptr, draft_history{},
      context->partial, context->result, k, context->invalid);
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
  if (!context || rows > 8 || !penalties || !invalid_rows) return LIGHT_ERR_ARGUMENT;
  batch_history history{bits ? context->seen : nullptr, {}};
  for (uint32_t row = 0; row < rows; ++row) {
    if (!std::isfinite(penalties[row])) return LIGHT_ERR_ARGUMENT;
    history.penalties[row] = penalties[row];
  }
  static_assert(8 * LIGHT_TOPK_HISTORY_WORDS <= vocabulary, "batch histories fit in seen");
  return read_topk(context, logits, rows, k, bits, rows * LIGHT_TOPK_HISTORY_WORDS * sizeof(uint32_t),
                   history, output, invalid_rows);
}
