#include "light_model_ops.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace {
void require(bool ok) { if (!ok) { std::puts("FAIL target attention tail"); std::exit(1); } }
}
int main() {
  constexpr uint32_t rows = 16, capacity = 2304, width = 6144;
  float *query = nullptr, *actual_device = nullptr, *expected_device = nullptr;
  void *cache = nullptr, *mask = nullptr;
  require(hipMalloc((void **)&query, rows * width * 4) == hipSuccess);
  require(hipMalloc((void **)&actual_device, rows * width * 4) == hipSuccess);
  require(hipMalloc((void **)&expected_device, rows * width * 4) == hipSuccess);
  require(hipMalloc(&cache, 8ull * capacity * 256 * 2) == hipSuccess);
  require(hipMalloc(&mask, rows * capacity * 2) == hipSuccess);
  std::vector<float> q(rows * width), actual(q.size()), expected(q.size());
  for (size_t i = 0; i < q.size(); ++i) q[i] = (float)((int)(i % 31) - 15) * .003f;
  require(hipMemcpy(query, q.data(), q.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  std::vector<half> host_cache(8ull * capacity * 256);
  for (uint32_t context : {2049u, 2063u, 2071u, 2080u}) {
    std::fill(host_cache.begin(), host_cache.end(), __float2half(NAN));
    for (uint32_t head = 0; head < 8; ++head)
      for (uint32_t row = 0; row < context; ++row)
        for (uint32_t c = 0; c < 256; ++c)
          host_cache[((uint64_t)head * capacity + row) * 256 + c] =
              __float2half((float)((int)((c + row * 17 + head * 13) % 97) - 48) * .0004f);
    require(hipMemcpy(cache, host_cache.data(), host_cache.size() * 2, hipMemcpyHostToDevice) == hipSuccess);
    require(light_fattn_prefill_256_capacity(actual_device, mask, rows * capacity * 2,
        query, cache, rows, context - rows, capacity, nullptr) == LIGHT_OK);
    require(light_q8_attention_native_capacity(expected_device, query, (const float *)cache,
        rows, context - rows, capacity, nullptr) == LIGHT_OK);
    require(hipMemcpy(actual.data(), actual_device, actual.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    require(hipMemcpy(expected.data(), expected_device, expected.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    float maximum = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
      require(std::isfinite(actual[i]));
      maximum = std::max(maximum, std::abs(actual[i] - expected[i]));
    }
    std::printf("target_attention context=%u max_abs=%g\n", context, maximum);
    require(maximum < 2e-5f);
  }
  (void)hipFree(mask); (void)hipFree(cache); (void)hipFree(expected_device);
  (void)hipFree(actual_device); (void)hipFree(query);
  std::puts("attention_tail=pass");
}
