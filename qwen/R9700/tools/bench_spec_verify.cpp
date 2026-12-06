// Native all-row verification and transaction qualification. No draft throughput claim.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "light_executor.h"
#include "light_speculative.h"
#include "light_sampling.h"
#include "light_stream.h"
#include <hip/hip_runtime.h>
#include <json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using json = nlohmann::json;
using clock_type = std::chrono::steady_clock;
constexpr uint32_t vocab = 248320, maximum = 64;
void check(light_status status) {
  if (status != LIGHT_OK) throw std::runtime_error(light_status_string(status));
}
void hip(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
void require(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}
double elapsed(clock_type::time_point start) {
  return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
}
void emit(json value) { std::cout << value.dump() << std::endl; }
struct device {
  void *data = nullptr;
  explicit device(uint64_t bytes) { hip(hipMalloc(&data, bytes)); }
  ~device() { (void)hipFree(data); }
};
struct model_owner {
  light_native_model model{};
  model_owner() { light_native_model_init(&model); }
  ~model_owner() { light_native_model_free(&model); }
};
struct spec_owner {
  light_speculative *context = nullptr;
  spec_owner() { check(light_speculative_create(&context, maximum)); }
  ~spec_owner() { light_speculative_free(context); }
};
uint32_t argmax(const float *p) { return (uint32_t)(std::max_element(p, p + vocab) - p); }
}

int main(int argc, char **argv) {
  try {
    require(argc == 3, "usage: bench_spec_verify MODEL FIXTURES.json");
    std::ifstream file(argv[2]);
    json fixtures;
    file >> fixtures;
    auto prompt = fixtures.at("fixtures").at(0).at("token_ids").get<std::vector<uint32_t>>();
    require(!prompt.empty() && prompt.size() + maximum < 65536, "prompt bounds");
    for (auto token : prompt) require(token < vocab, "token bounds");
    model_owner holder;
    check(light_native_model_load_with_kv_capacity(&holder.model, argv[1], 65536));
    light_executor executor{};
    check(light_executor_bind(&executor, &holder.model, 1));
    std::vector<float> logits(vocab), oracle((uint64_t)maximum * vocab);
    check(light_executor_forward(&executor, prompt.data(), (uint32_t)prompt.size(), logits.data(), vocab));
    const auto before = executor;
    light_runtime_row_state_slice state{};
    check(light_runtime_bind_row_state(&holder.model.runtime, executor.sequence[0].recurrent_slot, &state));
    device checkpoint(state.bytes), direct_state(state.bytes);
    hip(hipMemcpy(checkpoint.data, state.address, state.bytes, hipMemcpyDeviceToDevice));
    auto restore = [&] {
      hip(hipMemcpy(state.address, checkpoint.data, state.bytes, hipMemcpyDeviceToDevice));
      executor = before;
    };
    std::vector<uint32_t> inputs(maximum);
    const auto oracle_start = clock_type::now();
    for (uint32_t row = 0; row < maximum; ++row) {
      inputs[row] = argmax(logits.data());
      check(light_executor_forward(&executor, &inputs[row], 1, logits.data(), vocab));
      std::copy(logits.begin(), logits.end(), oracle.begin() + (uint64_t)row * vocab);
    }
    emit({{"kind", "oracle"}, {"rows", maximum}, {"prompt_tokens", prompt.size()},
          {"wall_ms", elapsed(oracle_start)}});
    spec_owner spec;
    emit({{"kind", "allocation"}, {"bytes", light_speculative_bytes(spec.context)}});
    std::vector<float> block((uint64_t)maximum * vocab), features(5ull * maximum * 5120);
    std::vector<unsigned char> actual_state(state.bytes), expected_state(state.bytes);
    light::sampling::options sampling{.7, .95, 20, 1.5};
    for (uint32_t width : {1u, 2u, 4u, 8u, 16u, 32u, 64u}) {
      for (unsigned trial = 0; trial < 3; ++trial) {
        restore();
        const light_executor_block_output *output = nullptr;
        const auto start = clock_type::now();
        check(light_speculative_verify(spec.context, &executor, 0, inputs.data(), width, &output));
        const double verify_ms = elapsed(start);
        require(executor.context[0] == before.context[0], "verify changed durable metadata");
        hip(hipMemcpy(block.data(), output->device_logits, (uint64_t)width * vocab * 4, hipMemcpyDeviceToHost));
        hip(hipMemcpy(features.data(), output->device_features, features.size() * 4, hipMemcpyDeviceToHost));
        double max_abs = 0, max_tv = 0;
        uint32_t matches = 0;
        light::sampling::history history;
        for (uint32_t row = 0; row < width; ++row) {
          const float *p = block.data() + (uint64_t)row * vocab;
          const float *q = oracle.data() + (uint64_t)row * vocab;
          matches += argmax(p) == argmax(q);
          for (uint32_t token = 0; token < vocab; ++token) {
            require(std::isfinite(p[token]), "nonfinite block logits");
            max_abs = std::max(max_abs, std::fabs((double)p[token] - q[token]));
          }
          for (uint32_t tap = 0; tap < 5; ++tap)
            for (uint32_t column = 0; column < 5120; ++column)
              require(std::isfinite(features[((uint64_t)tap * maximum + row) * 5120 + column]), "nonfinite feature");
          history.insert(inputs[row]);
          light::sampling::distribution a, b;
          require(light::sampling::build_distribution(p, vocab, sampling, history, a) &&
                  light::sampling::build_distribution(q, vocab, sampling, history, b), "distribution");
          double tv = 0;
          for (auto x : a) tv += std::fabs(x.probability - light::sampling::probability(b, x.token));
          for (auto x : b) if (!light::sampling::probability(a, x.token)) tv += x.probability;
          max_tv = std::max(max_tv, tv * .5);
        }
        const auto commit_start = clock_type::now();
        check(light_speculative_commit(spec.context, width));
        const double commit_ms = elapsed(commit_start);
        hip(hipMemcpy(actual_state.data(), state.address, state.bytes, hipMemcpyDeviceToHost));
        require(executor.context[0] == before.context[0] + width, "commit context");
        restore();
        // Eager execution uses exactly the same block projection policy.
        check(light_executor_forward_block(&executor, 0, inputs.data(), width, output));
        hip(hipMemcpy(expected_state.data(), state.address, state.bytes, hipMemcpyDeviceToHost));
        require(actual_state == expected_state, "journal commit differs from eager block state");
        emit({{"kind", "verify"}, {"width", width}, {"trial", trial}, {"verify_ms", verify_ms},
              {"commit_ms", commit_ms}, {"argmax_matches", matches}, {"max_logit_abs_vs_b1", max_abs},
              {"max_processed_p_tv_vs_b1", max_tv}, {"full_commit_bitwise_equal", true},
              {"perfect_acceptance_ceiling_tps", 1000 * width / (verify_ms + commit_ms)}});
      }
    }
    // Abort leaves the durable state and metadata intact, including repeated reuse.
    restore();
    const light_executor_block_output *output = nullptr;
    check(light_speculative_verify(spec.context, &executor, 0, inputs.data(), 8, &output));
    check(light_speculative_abort(spec.context));
    hip(hipMemcpy(actual_state.data(), state.address, state.bytes, hipMemcpyDeviceToHost));
    hip(hipMemcpy(expected_state.data(), checkpoint.data, state.bytes, hipMemcpyDeviceToHost));
    require(actual_state == expected_state && executor.context[0] == before.context[0], "abort mutation");
    // A rejected KV suffix must remain invisible to a later ordinary step.
    check(light_executor_forward(&executor, inputs.data(), 1, logits.data(), vocab));
    const auto clean_logits = logits;
    hip(hipMemcpy(expected_state.data(), state.address, state.bytes, hipMemcpyDeviceToHost));
    restore();
    check(light_speculative_verify(spec.context, &executor, 0, inputs.data(), maximum, &output));
    check(light_speculative_abort(spec.context));
    check(light_executor_forward(&executor, inputs.data(), 1, logits.data(), vocab));
    hip(hipMemcpy(actual_state.data(), state.address, state.bytes, hipMemcpyDeviceToHost));
    require(logits == clean_logits && actual_state == expected_state,
            "aborted KV suffix changed ordinary continuation");
    emit({{"kind", "complete"}, {"abort_unchanged", true}, {"abort_continuation_bitwise_equal", true},
          {"classification", "verifier_only_not_decode_throughput"}});
  } catch (const std::exception &error) {
    emit({{"kind", "error"}, {"message", error.what()}});
    return 1;
  }
}
