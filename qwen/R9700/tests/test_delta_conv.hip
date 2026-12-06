#include "light_model_ops.h"
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

extern "C" __global__ void reference_conv(float *, float *, float *, float *,
    const float *, const float *, uint32_t, int, float);
extern "C" __global__ void reference_conv_batch(float *, float *, float *, float *,
    uint64_t, const float *, const float *, uint32_t, float);
extern "C" __global__ void light_delta_l2_kernel(float *, uint32_t, float);
namespace {
void check(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
struct memory {
  float *p = nullptr;
  explicit memory(const std::vector<float> &v) {
    check(hipMalloc(&p, v.size() * sizeof(float)));
    check(hipMemcpy(p, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice));
  }
  ~memory() { (void)hipFree(p); }
};
void equal(const memory &a, const memory &b, size_t n, const char *label) {
  std::vector<float> x(n), y(n);
  check(hipMemcpy(x.data(), a.p, n * 4, hipMemcpyDeviceToHost));
  check(hipMemcpy(y.data(), b.p, n * 4, hipMemcpyDeviceToHost));
  if (std::memcmp(x.data(), y.data(), n * 4)) throw std::runtime_error(label);
}
void run(unsigned rows, bool batch, bool clear, unsigned pattern, hipStream_t stream) {
  constexpr unsigned guard = 16, width = 10240;
  constexpr uint64_t stride = width * 3 + 37;
  const size_t state_n = (batch ? rows : 1) * stride + 2 * guard;
  const size_t out_n = rows * width + 2 * guard;
  uint32_t seed = 217 + pattern;
  auto random = [&] { seed = seed * 1664525u + 1013904223u; return (seed >> 8) / 8388608.0f - 1.0f; };
  const float scale = pattern == 0 ? 0.001f : pattern == 1 ? 1.0f : 8.0f;
  std::vector<float> state(state_n), mixed(rows * width), weights(width * 4), output(out_n, 1234.5f);
  for (auto &x : state) x = random() * scale;
  for (auto &x : mixed) x = random() * scale;
  for (auto &x : weights) x = random() * 0.25f;
  memory so(state), sn(state), xo(mixed), w(weights), oo(output), on(output);
  auto launch = [&](bool candidate) {
    float *out = (candidate ? on.p : oo.p) + guard;
    float *q = out, *k = q + rows * 2048, *v = k + rows * 2048;
    float *s = (candidate ? sn.p : so.p) + guard;
    if (candidate) {
      const auto status = batch
          ? light_delta_conv_split_batch(q, k, v, s, stride * 4, xo.p, w.p, rows, 1e-6f, stream)
          : light_delta_conv_split(q, k, v, s, xo.p, w.p, rows, clear, 1e-6f, stream);
      if (status != LIGHT_OK) throw std::runtime_error("convolution launch");
      return;
    }
    if (batch)
      reference_conv_batch<<<dim3(width, rows), 1, 0, stream>>>(q, k, v, s, stride, xo.p, w.p, rows, 1e-6f);
    else
      reference_conv<<<width, 1, 0, stream>>>(q, k, v, s, xo.p, w.p, rows, clear, 1e-6f);
    light_delta_l2_kernel<<<rows * 16, 128, 0, stream>>>(q, rows * 16, 1e-6f);
    light_delta_l2_kernel<<<rows * 16, 128, 0, stream>>>(k, rows * 16, 1e-6f);
    check(hipGetLastError());
  };
  launch(false); launch(true); check(hipStreamSynchronize(stream));
  equal(oo, on, out_n, "convolution output or guard mismatch");
  equal(so, sn, state_n, "convolution state, stride, or guard mismatch");
  if (pattern || clear || rows > 2) return;
  for (unsigned trial = 0; trial < 3; ++trial) {
    double ms[2]{};
    for (unsigned side = 0; side < 2; ++side) {
      const unsigned variant = (side + trial) % 2;
      for (unsigned i = 0; i < 10; ++i) launch(variant);
      check(hipStreamSynchronize(stream));
      const auto start = std::chrono::steady_clock::now();
      for (unsigned i = 0; i < 200; ++i) launch(variant);
      check(hipStreamSynchronize(stream));
      ms[variant] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 200;
    }
    std::printf("conv rows=%u batch=%u trial=%u baseline_wall_ms=%.6f candidate_wall_ms=%.6f\n",
        rows, batch, trial, ms[0], ms[1]);
  }
}
}
int main() {
  try {
    hipStream_t stream; check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    unsigned cases = 0;
    for (unsigned pattern = 0; pattern < 3; ++pattern) {
      for (unsigned rows : {1u, 2u}) for (bool clear : {false, true}) {
        run(rows, false, clear, pattern, stream); ++cases;
      }
      for (unsigned rows : {1u, 2u, 4u, 8u}) {
        run(rows, true, false, pattern, stream); ++cases;
      }
    }
    check(hipStreamDestroy(stream));
    std::printf("delta_conv=pass cases=%u output_and_state_bit_exact_with_guards\n", cases);
    return 0;
  } catch (const std::exception &e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
