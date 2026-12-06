#include "light_dflash.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void require(bool ok, const char *message) {
  if (ok) return;
  std::fprintf(stderr, "FAIL %s\n", message); std::exit(1);
}
void hip(hipError_t code) { require(code == hipSuccess, hipGetErrorString(code)); }
struct device {
  float *p;
  explicit device(uint64_t floats) { hip(hipMalloc((void **)&p, floats * 4)); }
  ~device() { (void)hipFree(p); }
};
float pattern(uint64_t i) { return (float)((int)(i * 17 % 97) - 48) / 48.f; }
void attention_case(uint32_t rows, uint32_t position) {
  const uint32_t count = std::min(position, 2048u), total = count + rows;
  std::vector<float> q(rows * 4096), k(rows * 1024), v(k.size()), actual(q.size());
  std::vector<half> cache(2 * 8 * 2048 * 128);
  for (uint32_t i = 0; i < q.size(); ++i) q[i] = pattern(i + 6) * .7f;
  for (uint32_t i = 0; i < k.size(); ++i) { k[i] = pattern(i + 31) * .5f; v[i] = pattern(i + 100); }
  for (uint32_t pos = position - count; pos < position; ++pos)
    for (uint32_t c = 0; c < 1024; ++c) {
      const uint32_t index = ((c / 128) * 2048 + pos % 2048) * 128 + c % 128;
      cache[index] = __float2half(pattern((uint64_t)pos * 1024 + c) * .5f);
      cache[8 * 2048 * 128 + index] = __float2half(pattern((uint64_t)pos * 1024 + c + 59));
    }
  device dq(q.size()), dk(k.size()), dv(v.size()), dout(q.size());
  device dc(cache.size() / 2), linear(2 * 8 * 2112 * 128 / 2), mask(rows * 2112 / 2);
  hip(hipMemcpy(dq.p, q.data(), q.size() * 4, hipMemcpyHostToDevice));
  hip(hipMemcpy(dk.p, k.data(), k.size() * 4, hipMemcpyHostToDevice));
  hip(hipMemcpy(dv.p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
  hip(hipMemcpy(dc.p, cache.data(), cache.size() * 2, hipMemcpyHostToDevice));
  require(light_dflash_attention(dout.p, dq.p, dk.p, dv.p, dc.p, linear.p, mask.p, rows, position) == LIGHT_OK,
          "attention launch");
  hip(hipMemcpy(actual.data(), dout.p, actual.size() * 4, hipMemcpyDeviceToHost));
  double maximum = 0;
  std::vector<double> weights(total);
  for (uint32_t row = 0; row < rows; ++row) for (uint32_t head = 0; head < 32; ++head) {
    const uint32_t group = head / 4;
    double sum = 0;
    for (uint32_t t = 0; t < total; ++t) {
      double dot = 0;
      const uint32_t pos = position - count + t;
      if (std::abs((int)(position + row) - (int)pos) >= 2048) { weights[t] = 0; continue; }
      for (uint32_t c = 0; c < 128; ++c) {
        const float key = t < count ? __half2float(cache[(group * 2048 + pos % 2048) * 128 + c]) :
            __half2float(__float2half(k[(t - count) * 1024 + group * 128 + c]));
        dot += q[(row * 32 + head) * 128 + c] * key;
      }
      weights[t] = std::exp(dot / std::sqrt(128.0));
      sum += weights[t];
    }
    for (uint32_t c = 0; c < 128; ++c) {
      double value = 0;
      for (uint32_t t = 0; t < total; ++t) {
        const uint32_t pos = position - count + t;
        const float input = t < count ? __half2float(cache[8 * 2048 * 128 + (group * 2048 + pos % 2048) * 128 + c]) :
            __half2float(__float2half(v[(t - count) * 1024 + group * 128 + c]));
        value += weights[t] * input;
      }
      const double got = actual[(row * 32 + head) * 128 + c];
      require(std::isfinite(got), "finite attention");
      maximum = std::max(maximum, std::abs(got - value / sum));
    }
  }
  std::printf("draft_attention rows=%u position=%u max_abs=%g\n", rows, position, maximum);
  require(maximum < 2e-5, "attention scalar reference");
}
void conv_case() {
  const uint32_t rows = 7;
  std::vector<float> input(rows * 5120), base(4 * 5120), dynamic(rows * 1280), actual(input.size());
  for (uint32_t i = 0; i < input.size(); ++i) input[i] = pattern(i);
  for (uint32_t i = 0; i < base.size(); ++i) base[i] = pattern(i + 13);
  for (uint32_t i = 0; i < dynamic.size(); ++i) dynamic[i] = pattern(i + 76);
  device di(input.size()), db(base.size()), dd(dynamic.size()), out(input.size());
  hip(hipMemcpy(di.p, input.data(), input.size() * 4, hipMemcpyHostToDevice));
  hip(hipMemcpy(db.p, base.data(), base.size() * 4, hipMemcpyHostToDevice));
  hip(hipMemcpy(dd.p, dynamic.data(), dynamic.size() * 4, hipMemcpyHostToDevice));
  for (uint32_t stage = 0; stage < 2; ++stage) {
    require(light_dflash_conv(out.p, di.p, db.p, dd.p, rows, stage) == LIGHT_OK, "conv launch");
    hip(hipMemcpy(actual.data(), out.p, actual.size() * 4, hipMemcpyDeviceToHost));
    for (uint32_t row = 0; row < rows; ++row) for (uint32_t c = 0; c < 5120; ++c) {
      float expected = 0;
      for (uint32_t tap = 0; tap < 2; ++tap) {
        const float x = row >= tap ? input[(row - tap) * 5120 + c] : 0;
        expected += base[(stage * 2 + tap) * 5120 + c] * x;
        expected = std::fma(dynamic[row * 1280 + (stage * 2 + tap) * 320 + c / 16], x, expected);
      }
      require(std::abs(actual[row * 5120 + c] - expected) < 1e-6, "dynamic conv reference");
    }
  }
}
}
int main() {
  hip(hipSetDevice(0));
  conv_case();
  attention_case(3, 11);
  attention_case(8, 127);
  attention_case(17, 2110);
  std::puts("dflash_ops=pass");
}
