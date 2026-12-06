#include "light_quant.h"
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

// The unchanged generic kernel has the original 32-lane accumulation order.
extern "C" __global__ void light_quant_matvec_kernel(float *, const float *,
    const unsigned char *, uint32_t, uint32_t, uint32_t, uint32_t);
template<unsigned type, unsigned rows>
__global__ void light_quant_matvec_typed_kernel(float *, const float *,
    const unsigned char *, uint32_t, uint32_t);
namespace {
void check(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
struct buffer {
  void *p = nullptr;
  explicit buffer(size_t bytes) { check(hipMalloc(&p, bytes)); }
  ~buffer() { (void)hipFree(p); }
};
void run(unsigned type, unsigned rows, unsigned n, unsigned k, hipStream_t stream, bool bench = false) {
  unsigned block = 256, bytes = 0, scale = 0;
  switch (type) {
    case 0: block = 1; bytes = 4; break;
    case 8: block = 32; bytes = 34; break;
    case 11: bytes = 110; scale = 108; break;
    case 12: bytes = 144; break;
    case 13: bytes = 176; break;
    case 14: bytes = 210; scale = 208; break;
    case 20: block = 32; bytes = 18; break;
    case 21: bytes = 110; break;
    case 23: bytes = 136; break;
  }
  uint32_t seed = 741 + type;
  auto random = [&] { seed = seed * 1664525u + 1013904223u; return seed; };
  std::vector<unsigned char> weights((size_t)n * k / block * bytes);
  for (auto &x : weights) x = (unsigned char)(random() >> 24);
  for (size_t i = 0; i < weights.size(); i += bytes) {
    if (type == 0) {
      const float x = (int)(random() % 193) / 97.0f - 1.0f;
      std::memcpy(weights.data() + i, &x, 4);
      continue;
    }
    const uint16_t d = (uint16_t)(0x2800 + (random() & 0x7ff));
    std::memcpy(weights.data() + i + scale, &d, 2);
    if (type == 12 || type == 13) std::memcpy(weights.data() + i + 2, &d, 2);
  }
  std::vector<float> input(rows * k), a(rows * n + 32, 1234.5f), b(a);
  for (auto &x : input) x = (int)(random() % 997) / 491.0f - 1.0f;
  buffer w(weights.size()), x(input.size() * 4), old(a.size() * 4), now(a.size() * 4);
  check(hipMemcpy(w.p, weights.data(), weights.size(), hipMemcpyHostToDevice));
  check(hipMemcpy(x.p, input.data(), input.size() * 4, hipMemcpyHostToDevice));
  check(hipMemcpy(old.p, a.data(), a.size() * 4, hipMemcpyHostToDevice));
  check(hipMemcpy(now.p, a.data(), a.size() * 4, hipMemcpyHostToDevice));
  light_quant_matvec_kernel<<<(n + 7) / 8, 256, 0, stream>>>(
      (float *)old.p + 16, (float *)x.p, (unsigned char *)w.p, type, rows, n, k);
  check(hipGetLastError());
  if (light_quant_matmul_f32((float *)now.p + 16, (float *)x.p, w.p,
      type, rows, n, k, stream) != LIGHT_OK) throw std::runtime_error("typed launch");
  check(hipStreamSynchronize(stream));
  check(hipMemcpy(a.data(), old.p, a.size() * 4, hipMemcpyDeviceToHost));
  check(hipMemcpy(b.data(), now.p, b.size() * 4, hipMemcpyDeviceToHost));
  if (std::memcmp(a.data(), b.data(), a.size() * 4)) {
    std::fprintf(stderr, "type=%u rows=%u n=%u k=%u\n", type, rows, n, k);
    throw std::runtime_error("typed output or guard mismatch");
  }
  if (bench) {
    // ABBA alternates the actual predecessor and candidate after both warm up.
    for (bool candidate : {false, true, true, false}) {
      const auto start = std::chrono::steady_clock::now();
      for (unsigned iteration = 0; iteration < 32; ++iteration) {
        auto *output = (float *)now.p + 16;
        if (candidate) {
          if (light_quant_matmul_f32(output, (float *)x.p, w.p, type, rows, n, k, stream) != LIGHT_OK)
            throw std::runtime_error("benchmark launch");
        } else if (rows == 8) {
          light_quant_matvec_typed_kernel<21,8><<<(n+7)/8,256,0,stream>>>(
              output, (const float *)x.p, (const unsigned char *)w.p, n, k);
        } else {
          light_quant_matvec_typed_kernel<21,4><<<(n+7)/8,256,0,stream>>>(
              output, (const float *)x.p, (const unsigned char *)w.p, n, k);
        }
      }
      check(hipStreamSynchronize(stream));
      const double ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count() / 32;
      std::printf("iq3s rows=%u n=%u k=%u candidate=%d mean_ms=%.6f\n", rows, n, k, candidate, ms);
    }
  }
}
}
int main(int argc, char **argv) {
  try {
    hipStream_t stream; check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    if (argc == 2 && !std::strcmp(argv[1], "--iq3s")) {
      for (unsigned rows : {4u,8u}) run(21, rows, 5120, 17408, stream, true);
      check(hipStreamDestroy(stream));
      return 0;
    }
    unsigned cases = 0;
    for (unsigned type : {0u,8u,11u,12u,13u,14u,20u,21u,23u})
      for (unsigned rows : {1u,2u,4u,8u}) for (unsigned n : {1u,47u,128u})
        for (unsigned k : {256u,512u,5120u,6144u,17408u}) {
          run(type, rows, n, k, stream); ++cases;
        }
    // These formats also accept K values that leave an unrolled-loop tail.
    for (unsigned type : {0u,8u,20u}) for (unsigned rows : {1u,2u,4u,8u})
      for (unsigned n : {1u,47u}) for (unsigned k : {32u,96u,288u}) {
        run(type, rows, n, k, stream); ++cases;
      }
    check(hipStreamDestroy(stream));
    std::printf("matvec_unroll=pass cases=%u bit_exact_with_guards\n", cases);
    return 0;
  } catch (const std::exception &e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
