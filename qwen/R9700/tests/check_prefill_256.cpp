#include "light_executor.h"
#include <hip/hip_runtime.h>
#include <json.hpp>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

static void check(light_status s) {
  if (s != LIGHT_OK) throw std::runtime_error(light_status_string(s));
}
static void check_hip(hipError_t s) {
  if (s != hipSuccess) throw std::runtime_error(hipGetErrorString(s));
}

static bool equal_device(const char *region, const void *a, const void *b, size_t bytes) {
  constexpr size_t chunk = 4 * 1024 * 1024;
  std::vector<unsigned char> x(chunk), y(chunk);
  for (size_t at = 0; at < bytes; at += chunk) {
    const size_t n = std::min(chunk, bytes - at);
    check_hip(hipMemcpy(x.data(), (const char *)a + at, n, hipMemcpyDeviceToHost));
    check_hip(hipMemcpy(y.data(), (const char *)b + at, n, hipMemcpyDeviceToHost));
    const auto mismatch = std::mismatch(x.begin(), x.begin() + n, y.begin());
    if (mismatch.first != x.begin() + n) {
      std::printf("%s first unequal byte %zu\n", region, at + (mismatch.first - x.begin()));
      return false;
    }
  }
  return true;
}

int main(int argc, char **argv) {
  if (argc != 4) return 2;
  light_native_model model{};
  light_native_model_init(&model);
  void *scratch = nullptr;
  int result = 0;
  try {
    light_executor_set_block_mmq_policy(0);
    if (light_executor_can_prefill_256() ||
        light_executor_prefill_256(nullptr, nullptr, nullptr) != LIGHT_ERR_UNSUPPORTED) return 1;
    std::ifstream file(argv[2]);
    nlohmann::json fixture;
    file >> fixture;
    auto tokens = fixture.at("fixtures").at(0).at("token_ids").get<std::vector<uint32_t>>();
    const uint32_t limit = std::stoul(argv[3]);
    if (tokens.empty() || !limit || limit % 256 || limit > 98304) return 2;
    const auto original = tokens;
    while (tokens.size() < limit) tokens.insert(tokens.end(), original.begin(), original.end());
    check(light_native_model_load_with_kv_capacity(&model, argv[1], 2 * limit));
    light_executor e[2]{};
    light_runtime_row_state_slice recurrent[2]{};
    light_runtime_q8kv_sequence kv[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
      check(light_executor_bind(&e[i], &model, 1));
      const light_executor_sequence seq{i + 1, i * limit, limit, 0, i, 1, 0};
      check(light_executor_bind_sequences(&e[i], &seq, 1));
      check(light_executor_clear_sequence_state(&e[i], &seq));
      check(light_runtime_bind_row_state(&model.runtime, i, &recurrent[i]));
      check(light_runtime_bind_q8kv_sequence(&model.runtime, i + 1, i * limit, limit, &kv[i]));
    }
    constexpr size_t feature_count = 5ull * 256 * 5120;
    check_hip(hipMalloc(&scratch, (2 * feature_count + 5 * 64 * 5120 + 64ull * 248320) * sizeof(float)));
    auto *bulk = static_cast<float *>(scratch);
    float *reference = bulk + feature_count, *narrow = reference + feature_count;
    light_executor_block_output out{narrow + 5 * 64 * 5120, narrow, 64, 64};
    light_executor_set_block_mmq_policy(1);
    for (uint32_t base = 0; base < limit; base += 256) {
      for (uint32_t at = 0; at < 256; at += 64) {
        check(light_executor_forward_block(&e[0], 0, tokens.data() + base + at, 64, &out));
        for (size_t tap = 0; tap < 5; ++tap)
          check_hip(hipMemcpy(reference + (tap * 256 + at) * 5120, narrow + tap * 64 * 5120,
                              64 * 5120 * sizeof(float), hipMemcpyDeviceToDevice));
      }
      check(light_executor_prefill_256(&e[1], tokens.data() + base, bulk));
      if (!equal_device("features", reference, bulk, feature_count * sizeof(float))) {
        result = 1;
        std::printf("base %u\n", base);
        break;
      }
    }
    if (!equal_device("recurrent", recurrent[0].address, recurrent[1].address, recurrent[0].bytes)) result = 1;
    if (!equal_device("full attention", kv[0].address, kv[1].address, kv[0].bytes)) result = 1;
    std::printf("tokens %u, exact %s\n", limit, result ? "false" : "true");
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s\n", ex.what());
    result = 2;
  }
  if (scratch) (void)hipFree(scratch);
  light_native_model_free(&model);
  return result;
}
