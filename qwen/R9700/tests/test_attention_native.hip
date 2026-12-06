#include "light_model_ops.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "attention_native_reference.h"

namespace {
void require(bool ok, const char *stage) {
  if (ok) return;
  std::fprintf(stderr, "FAIL attention_native %s\n", stage);
  std::exit(1);
}
void hip(hipError_t e) { require(e == hipSuccess, hipGetErrorString(e)); }
struct device {
  void *p = nullptr;
  explicit device(size_t bytes) { hip(hipMalloc(&p, bytes)); }
  ~device() { (void)hipFree(p); }
  float *f() { return static_cast<float *>(p); }
};
}

int main() {
  constexpr unsigned capacity = 8704, max_rows = 512, head_width = 6144;
  device queries(max_rows * head_width * 4ull), cache(8ull * capacity * 256 * 2);
  device actual((max_rows * head_width + 128ull) * 4), expected((max_rows * head_width + 128ull) * 4);
  std::mt19937 rng(20261030);
  std::uniform_real_distribution<float> random(-1, 1);
  std::vector<float> q(max_rows * head_width), got(q.size()+128), want(got.size());
  for (float &x : q) x = random(rng) * 2;
  hip(hipMemcpy(queries.p, q.data(), q.size()*4, hipMemcpyHostToDevice));
  std::vector<uint16_t> kv(8ull * capacity * 256);
  hipEvent_t begin, end;
  hip(hipEventCreate(&begin)); hip(hipEventCreate(&end));
  unsigned cases = 0;
  for (unsigned rows : {1u, 2u, 3u, 7u, 16u, 17u, 31u, 64u, 95u, 96u, 127u, 191u, 192u, 261u, 512u}) {
    for (unsigned base : {0u, 31u, 255u, 511u, 1507u, 2047u, 2049u, 8192u}) {
      ++cases;
      std::fill(kv.begin(), kv.end(), 0x7e00u);
      for (unsigned h = 0; h < 8; ++h)
        for (unsigned n = 0; n < base + rows; ++n)
          for (unsigned d = 0; d < 256; ++d)
            kv[((uint64_t)h * capacity + n) * 256 + d] =
                static_cast<uint16_t>((rng() & 0x8000u) | (0x3000u + rng() % 0x1000u));
      hip(hipMemcpy(cache.p, kv.data(), kv.size()*2, hipMemcpyHostToDevice));
      const size_t count = (size_t)rows * head_width;
      std::fill(got.begin(), got.end(), 12345.0f);
      hip(hipMemcpy(actual.p, got.data(), got.size()*4, hipMemcpyHostToDevice));
      hip(hipMemcpy(expected.p, got.data(), got.size()*4, hipMemcpyHostToDevice));
      auto run = [&](bool reference) {
        if (reference) {
          attention_six_head_reference<<<rows*4u,32>>>(expected.f()+64, queries.f(), cache.f(), rows, base, capacity);
          hip(hipGetLastError());
        } else {
          require(light_q8_attention_native_capacity(actual.f()+64, queries.f(), cache.f(),
              rows, base, capacity, nullptr) == LIGHT_OK, "launch");
        }
      };
      run(true); run(false);
      hip(hipMemcpy(got.data(), actual.p, (count+128)*4, hipMemcpyDeviceToHost));
      hip(hipMemcpy(want.data(), expected.p, (count+128)*4, hipMemcpyDeviceToHost));
      for (size_t i = 64; i < count+64; ++i) require(std::isfinite(got[i]), "finite output");
      if (std::memcmp(got.data(), want.data(), (count+128)*4) != 0) {
        size_t mismatches = 0;
        float maximum = 0;
        for (size_t i = 0; i < count+128; ++i) {
          mismatches += got[i] != want[i];
          maximum = std::max(maximum, std::abs(got[i]-want[i]));
        }
        std::printf("rows=%u base=%u mismatches=%zu max_abs=%g\n", rows, base, mismatches, maximum);
        require(false, "bitwise output and canaries");
      }
      if (rows != 16) continue;
      float ms[2]{};
      for (unsigned mode = 0; mode < 2; ++mode) {
        hip(hipEventRecord(begin));
        for (unsigned repeat = 0; repeat < 10; ++repeat) run(mode == 0);
        hip(hipEventRecord(end)); hip(hipEventSynchronize(end));
        hip(hipEventElapsedTime(ms+mode, begin, end));
      }
      std::printf("rows=%u base=%u reference_ms=%.6f candidate_ms=%.6f speedup=%.3f\n",
          rows, base, ms[0]/10, ms[1]/10, ms[0]/ms[1]);
    }
  }
  require(light_q8_attention_native_capacity(actual.f(), queries.f(), cache.f(), 0, 0,
      capacity, nullptr) == LIGHT_ERR_ARGUMENT, "zero rows");
  require(light_q8_attention_native_capacity(actual.f(), queries.f(), cache.f(), 16,
      UINT32_MAX-7u, capacity, nullptr) == LIGHT_ERR_ARGUMENT, "context overflow");
  hip(hipEventDestroy(begin)); hip(hipEventDestroy(end));
  std::printf("attention_native=pass cases=%u bitwise=true padded_kv=NaN\n", cases);
}
