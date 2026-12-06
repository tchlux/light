#include "light_model_ops.h"
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" light_status light_fattn_dense_reference(float *, void *, uint64_t, const float *,
    const void *, uint32_t, uint32_t, uint32_t, void *);
static void hip(hipError_t s) {
  if (s != hipSuccess) { std::fprintf(stderr, "%s\n", hipGetErrorString(s)); std::exit(2); }
}
int main() {
  constexpr unsigned capacity = 49152, maximum = 64, qdim = 24 * 256;
  float *q, *out;
  void *cache, *mask;
  constexpr size_t bytes = size_t(maximum) * capacity * 2;
  hip(hipMalloc(&mask, bytes));
  hip(hipMalloc(&cache, size_t(capacity) * 4096));
  hip(hipMalloc(&q, maximum * qdim * sizeof(float)));
  hip(hipMalloc(&out, maximum * qdim * sizeof(float)));
  std::mt19937 rng(12427);
  std::vector<uint16_t> kv(size_t(capacity) * 2048);
  for (auto &v : kv) v = (rng() & 0x8000u) | (0x2400 + rng() % 0x1c00);
  hip(hipMemcpy(cache, kv.data(), kv.size() * 2, hipMemcpyHostToDevice));
  std::vector<float> query(maximum * qdim);
  for (auto &v : query) v = (int(rng() % 20001u) - 10000) / 5000.f;
  hip(hipMemcpy(q, query.data(), query.size() * 4, hipMemcpyHostToDevice));
  bool exact = true;
  for (unsigned rows : {16u, 64u}) for (unsigned base : {2032u, 8197u, 32641u, 48008u}) {
    std::vector<float> result(rows * qdim), reference;
    for (bool dense : {true, false}) {
      auto run = dense ? light_fattn_dense_reference : light_fattn_prefill_256_capacity;
      const auto t = std::chrono::steady_clock::now();
      for (int rep = 0; rep < 12; ++rep)
        if (run(out, mask, bytes, q, cache, rows, base, capacity, nullptr) != LIGHT_OK) return 2;
      hip(hipDeviceSynchronize());
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count() / 12;
      hip(hipMemcpy(result.data(), out, result.size() * 4, hipMemcpyDeviceToHost));
      if (dense) reference = result;
      const bool same = std::memcmp(reference.data(), result.data(), result.size() * 4) == 0;
      std::printf("rows=%u base=%u dense=%d ms=%.4f exact=%d\n", rows, base, int(dense), ms, int(same));
      exact &= same;
    }
  }
  hip(hipFree(cache)); hip(hipFree(mask)); hip(hipFree(out)); hip(hipFree(q));
  return exact ? 0 : 1;
}
