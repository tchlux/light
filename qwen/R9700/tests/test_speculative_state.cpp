#include "light_deltanet.h"
#include "light_speculative.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
constexpr uint32_t rows = 64, layers = 48;
constexpr uint64_t conv = 3ull * 10240, matrix = 48ull * 128 * 128;
constexpr uint64_t layer_size = conv + matrix, state_size = layers * layer_size;
void require(bool condition, const char *message) {
  if (condition) return;
  std::fprintf(stderr, "FAIL %s\n", message);
  std::exit(1);
}
void hip(hipError_t code) { require(code == hipSuccess, hipGetErrorString(code)); }
struct device {
  float *data = nullptr;
  explicit device(uint64_t elements) { hip(hipMalloc((void **)&data, elements * 4)); }
  ~device() { (void)hipFree(data); }
};
}

int main() {
  hip(hipSetDevice(0));
  std::mt19937 rng(29379);
  std::uniform_real_distribution<float> random(-1, 1);
  std::vector<float> initial(state_size + 128), journal(layers * rows * LIGHT_SPEC_FACTOR_WIDTH);
  for (float &value : initial) value = random(rng) * .03f;
  std::fill(initial.begin(), initial.begin() + 64, 12345.f);
  std::fill(initial.end() - 64, initial.end(), 12345.f);
  for (uint32_t layer = 0; layer < layers; ++layer) {
    float *key = journal.data() + (uint64_t)layer * rows * LIGHT_SPEC_FACTOR_WIDTH;
    float *value = key + rows * LIGHT_SPEC_K_WIDTH;
    float *beta = value + rows * LIGHT_SPEC_V_WIDTH;
    float *decay = beta + rows * 48;
    float *raw = decay + rows * 48;
    for (uint32_t i = 0; i < rows * LIGHT_SPEC_K_WIDTH; ++i) key[i] = random(rng) * .08f;
    for (uint32_t i = 0; i < rows * LIGHT_SPEC_V_WIDTH; ++i) value[i] = random(rng);
    for (uint32_t i = 0; i < rows * 48; ++i) {
      beta[i] = .5f + .49f * random(rng);
      decay[i] = .95f + .04f * random(rng);
    }
    for (uint32_t i = 0; i < rows * LIGHT_SPEC_CONV_WIDTH; ++i) raw[i] = random(rng);
  }
  device state(initial.size()), reference(initial.size()), factors(journal.size());
  device output(rows * LIGHT_SPEC_V_WIDTH), flag(1);
  hip(hipMemset(flag.data, 0, 4));
  hip(hipMemcpy(factors.data, journal.data(), journal.size() * 4, hipMemcpyHostToDevice));
  std::vector<float> actual(initial.size()), expected(initial.size());
  hipEvent_t start, end;
  hip(hipEventCreate(&start));
  hip(hipEventCreate(&end));
  for (uint32_t accepted = 0; accepted <= rows; ++accepted) {
    hip(hipMemcpy(state.data, initial.data(), initial.size() * 4, hipMemcpyHostToDevice));
    hip(hipMemcpy(reference.data, state.data, initial.size() * 4, hipMemcpyDeviceToDevice));
    hip(hipEventRecord(start));
    require(light_speculative_commit_state(state.data + 64, factors.data, rows,
        accepted, nullptr) == LIGHT_OK, "commit launch");
    hip(hipEventRecord(end));
    hip(hipEventSynchronize(end));
    float elapsed = 0;
    hip(hipEventElapsedTime(&elapsed, start, end));
    for (uint32_t layer = 0; layer < layers; ++layer) {
      float *key = factors.data + (uint64_t)layer * rows * LIGHT_SPEC_FACTOR_WIDTH;
      float *value = key + rows * LIGHT_SPEC_K_WIDTH;
      float *beta = value + rows * LIGHT_SPEC_V_WIDTH;
      float *decay = beta + rows * 48;
      require(light_deltanet_scan_grouped(output.data, key, key, value, beta, decay,
          reference.data + 64 + layer * layer_size + conv,
          (uint8_t *)flag.data, 1, rows, accepted, nullptr) == LIGHT_OK, "reference scan");
    }
    hip(hipMemcpy(actual.data(), state.data, actual.size() * 4, hipMemcpyDeviceToHost));
    hip(hipMemcpy(expected.data(), reference.data, expected.size() * 4, hipMemcpyDeviceToHost));
    for (uint32_t layer = 0; layer < layers; ++layer) {
      const float *raw = journal.data() + (uint64_t)layer * rows * LIGHT_SPEC_FACTOR_WIDTH +
          rows * (LIGHT_SPEC_K_WIDTH + LIGHT_SPEC_V_WIDTH + 96);
      for (uint32_t channel = 0; channel < LIGHT_SPEC_CONV_WIDTH; ++channel) {
        for (uint32_t i = 0; i < 3; ++i) {
          const int position = (int)accepted + (int)i - 3;
          const uint64_t offset = 64 + layer * layer_size + channel * 3;
          expected[offset + i] = position >= 0 ? raw[(uint64_t)position * LIGHT_SPEC_CONV_WIDTH + channel]
                                               : initial[offset + position + 3];
        }
      }
    }
    size_t different = 0;
    float maximum = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
      require(std::isfinite(actual[i]), "finite state");
      different += actual[i] != expected[i];
      maximum = std::max(maximum, std::fabs(actual[i] - expected[i]));
    }
    std::printf("accepted=%u commit_ms=%.4f different=%zu max_abs=%g\n",
                accepted, elapsed, different, maximum);
    require(different == 0, "commit must match grouped scan and convolution history bit for bit");
  }
  require(light_speculative_commit_state(state.data, factors.data, rows, rows + 1,
      nullptr) == LIGHT_ERR_ARGUMENT, "invalid prefix rejected");
  hip(hipEventDestroy(end));
  hip(hipEventDestroy(start));
  std::puts("speculative_state=pass");
}
