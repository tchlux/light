#include "light_speculative.h"
#include <hip/hip_runtime.h>
#include <json.hpp>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

static void check(light_status status) {
  if (status != LIGHT_OK) throw std::runtime_error(light_status_string(status));
}
static void hip(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
static void equal(const char *region, const float *a, const float *b, size_t n) {
  std::vector<float> x(n), y(n);
  hip(hipMemcpy(x.data(), a, n * 4, hipMemcpyDeviceToHost));
  hip(hipMemcpy(y.data(), b, n * 4, hipMemcpyDeviceToHost));
  if (!std::memcmp(x.data(), y.data(), n * 4)) return;
  size_t i = 0;
  while (i < n && !std::memcmp(&x[i], &y[i], 4)) ++i;
  std::fprintf(stderr, "%s first mismatch %zu: %.9g %.9g\n", region, i, x[i], y[i]);
  throw std::runtime_error(region);
}

static void compare_rows(const light_executor_block_output &wide,
                         const light_executor_block_output &reference,
                         unsigned at, unsigned rows) {
  equal("logits", wide.device_logits + at * 248320ull, reference.device_logits, rows * 248320ull);
  for (unsigned tap = 0; tap < 5; ++tap)
    equal("features", wide.device_features + (tap * wide.capacity_rows + at) * 5120ull,
          reference.device_features + tap * reference.capacity_rows * 5120ull, rows * 5120ull);
}
int main(int argc, char **argv) {
  if (argc != 3) return 2;
  light_native_model model{};
  light_native_model_init(&model);
  light_speculative *transaction[4]{};
  int result = 0;
  try {
    std::ifstream file(argv[2]);
    nlohmann::json fixture;
    file >> fixture;
    auto tokens = fixture.at("fixtures").at(0).at("token_ids").get<std::vector<uint32_t>>();
    const auto initial = tokens;
    if (initial.empty()) return 2;
    constexpr unsigned capacity = 4608, start = 4097;
    while (tokens.size() < capacity + 64) tokens.insert(tokens.end(), initial.begin(), initial.end());
    check(light_native_model_load_with_kv_capacity(&model, argv[1], 4 * capacity));
    light_executor_set_block_mmq_policy(1);
    light_executor e[4]{};
    light_runtime_row_state_slice recurrent[4]{};
    std::vector<float> logits(248320);
    for (unsigned lane = 0; lane < 4; ++lane) {
      check(light_executor_bind(&e[lane], &model, 1));
      light_executor_sequence seq{lane + 1, lane * capacity, capacity, 0, lane, 1, 0};
      check(light_executor_bind_sequences(&e[lane], &seq, 1));
      check(light_executor_clear_sequence_state(&e[lane], &seq));
      const unsigned offset = lane >= 2 ? 17 : 0;
      check(light_executor_forward(&e[lane], tokens.data() + offset, start - offset, logits.data(), logits.size()));
      check(light_speculative_create(&transaction[lane], 64));
      check(light_runtime_bind_row_state(&model.runtime, lane, &recurrent[lane]));
    }
    for (unsigned accepted : {5u, 32u, 47u, 64u, 1u}) {
      const unsigned pos = e[0].context[0];
      const light_executor_block_output *wide, *narrow;
      check(light_speculative_verify(transaction[0], &e[0], 0, tokens.data() + pos, 64, &wide));
      for (unsigned offset = 0; offset < accepted; offset += 16) {
        check(light_speculative_verify(transaction[1], &e[1], 0, tokens.data() + pos + offset, 16, &narrow));
        compare_rows(*wide, *narrow, offset, 16);
        check(light_speculative_commit(transaction[1], std::min(16u, accepted - offset)));
      }
      check(light_speculative_commit(transaction[0], accepted));
      equal("state", static_cast<float *>(recurrent[0].address),
            static_cast<float *>(recurrent[1].address), recurrent[0].bytes / 4);
      std::printf("base %u accepted %u exact\n", pos, accepted);
    }
    light_executor pair{};
    check(light_executor_bind(&pair, &model, 2));
    light_executor_sequence lanes[] = {e[0].sequence[0], e[2].sequence[0]};
    for (unsigned i = 0; i < 2; ++i) {
      lanes[i].context_tokens = e[2*i].context[0];
      lanes[i].position = e[2*i].position[0];
    }
    check(light_executor_bind_sequences(&pair, lanes, 2));
    light_speculative *pair_tx[] = {transaction[0], transaction[2]};
    const unsigned indices[] = {0,1};
    const unsigned shapes[][2] = {{32,16}, {16,32}, {32,32}, {64,64}};
    for (const auto &widths : shapes) {
      const uint32_t *input[] = {tokens.data() + pair.context[0], tokens.data() + pair.context[1] + 17};
      const light_executor_block_output *outputs[2]{};
      check(light_speculative_verify_pair(pair_tx, &pair, indices, input, widths, outputs));
      for (unsigned i = 0; i < 2; ++i) {
        const unsigned ref = i*2+1, accepted = i ? widths[i]-3 : widths[i];
        for (unsigned at = 0; at < accepted; at += 16) {
          const light_executor_block_output *narrow;
          check(light_speculative_verify(transaction[ref], &e[ref], 0, input[i] + at, 16, &narrow));
          compare_rows(*outputs[i], *narrow, at, 16);
          check(light_speculative_commit(transaction[ref], std::min(16u, accepted-at)));
        }
        check(light_speculative_commit(pair_tx[i], accepted));
        equal("paired state", static_cast<float *>(recurrent[i*2].address),
              static_cast<float *>(recurrent[ref].address), recurrent[ref].bytes / 4);
      }
      std::printf("paired %u+%u exact\n", widths[0], widths[1]);
    }
    for (unsigned i = 0; i < 2; ++i) {
      light_runtime_q8kv_sequence kv[2]{};
      for (unsigned j = 0; j < 2; ++j) {
        const auto &seq = e[2*i+j].sequence[0];
        check(light_runtime_bind_q8kv_sequence(&model.runtime, seq.request_id,
            seq.kv_base_token, capacity, &kv[j]));
      }
      constexpr unsigned head_bytes = 256 * sizeof(uint16_t);
      for (unsigned h = 0; h < LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN / head_bytes; ++h) {
        const size_t offset = size_t(h) * capacity * head_bytes / sizeof(float);
        equal("committed KV", static_cast<float *>(kv[0].address) + offset,
              static_cast<float *>(kv[1].address) + offset, size_t(pair.context[i]) * head_bytes / sizeof(float));
      }
    }
    std::puts("committed attention KV exact");
    light_executor triple{};
    check(light_executor_bind(&triple, &model, 4));
    light_executor_sequence three[4]{};
    for (unsigned i = 0; i < 3; ++i) {
      three[i] = e[i].sequence[0];
      three[i].context_tokens = e[i].context[0];
      three[i].position = e[i].position[0];
    }
    check(light_executor_bind_sequences(&triple, three, 4));
    const unsigned ix[] = {0, 1, 2};
    for (const auto &widths : std::vector<std::array<unsigned,3>>{{16,16,16}, {16,11,13}, {16,2,8}}) {
      const uint32_t *inputs[] = {tokens.data()+19, tokens.data()+53, tokens.data()+71};
      const light_executor_block_output *outputs[3]{};
      check(light_speculative_verify_group(3, transaction, &triple, ix, inputs, widths.data(), outputs));
      for (unsigned i = 0; i < 3; ++i) {
        const light_executor_block_output *single{};
        check(light_speculative_verify(transaction[3], &triple, i, inputs[i], widths[i], &single));
        compare_rows(*outputs[i], *single, 0, widths[i]);
        check(light_speculative_abort(transaction[3]));
        check(light_speculative_abort(transaction[i]));
      }
      std::printf("three-lane %u+%u+%u logits and all features exact\n", widths[0], widths[1], widths[2]);
    }
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s\n", ex.what());
    result = 1;
  }
  for (auto *t : transaction) light_speculative_free(t);
  light_native_model_free(&model);
  return result;
}
