// Optimistic serial-block screen, not a speculative decoder or verifier.
// Usage: bench_block_screen MODEL.gguf FIXTURES.json
// Fixtures: {"fixtures":[{"session":"...","id":123,"token_ids":[...]}]}
// Uses the first 1/4/8 real text prefixes; all lengths and token IDs are kept.
// Run only with coordinated, exclusive GPU ownership. JSONL is written to stdout.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "light_executor.h"
#include "light_native.h"
#include "light_stream.h"
#include <hip/hip_runtime.h>
#include <json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
constexpr uint32_t vocabulary = 248320u;
constexpr uint32_t oracle_steps = 8u;
constexpr unsigned trials = 5u;
constexpr std::streamoff maximum_fixture_bytes = 128ll * 1024ll * 1024ll;

void require(bool value, const std::string &message) {
  if (!value) throw std::runtime_error(message);
}
void check(light_status status, const char *operation) {
  if (status != LIGHT_OK)
    throw std::runtime_error(std::string(operation) + ": " + light_status_string(status));
}
void check_hip(hipError_t status, const char *operation) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
}
hipStream_t stream() {
  return static_cast<hipStream_t>(light_stream_resolve(nullptr));
}
void sync() { check_hip(hipStreamSynchronize(stream()), "stream synchronize"); }
struct StreamDrain {
  // Declare after host output buffers so failed forwards cannot leave a copy
  // running while exception unwinding frees those buffers.
  ~StreamDrain() { (void)hipStreamSynchronize(stream()); }
};
double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void emit(json value) { std::cout << value.dump() << std::endl; }

struct Fixture {
  json identity;
  std::vector<uint32_t> tokens;
};

std::vector<Fixture> read_fixtures(const char *path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  require(input.good(), "cannot open fixture file");
  const std::streamoff bytes = input.tellg();
  require(bytes > 0 && bytes <= maximum_fixture_bytes, "fixture file size out of bounds");
  input.seekg(0);
  json root;
  input >> root;
  require(root.is_object() && root.contains("fixtures") &&
              root["fixtures"].is_array() && root["fixtures"].size() >= 8u,
          "fixtures must contain at least eight entries");
  std::vector<Fixture> result;
  for (size_t index = 0; index < 8u; ++index) {
    const json &item = root["fixtures"][index];
    require(item.is_object() && item.contains("session") &&
                item["session"].is_string() && item.contains("id") &&
                (item["id"].is_number_integer() || item["id"].is_string()) &&
                item.contains("token_ids") && item["token_ids"].is_array(),
            "invalid fixture at index " + std::to_string(index));
    const json &ids = item["token_ids"];
    require(!ids.empty() && ids.size() <= LIGHT_RUNTIME_CONTEXT_CAPACITY - oracle_steps,
            "prompt length outside bounded screen capacity");
    Fixture fixture;
    fixture.identity = item;
    fixture.identity.erase("token_ids");
    fixture.identity["fixture_index"] = index;
    fixture.identity["prompt_tokens"] = ids.size();
    fixture.tokens.reserve(ids.size());
    for (const json &id : ids) {
      require(id.is_number_integer(), "token ID must be an integer");
      // Check signed and unsigned values before conversion to avoid wraparound.
      require(id.is_number_unsigned() ? id.get<uint64_t>() < vocabulary
                                     : id.get<int64_t>() >= 0 && id.get<int64_t>() < vocabulary,
              "token ID outside target vocabulary");
      fixture.tokens.push_back(id.get<uint32_t>());
    }
    result.push_back(std::move(fixture));
  }
  return result;
}

struct Model {
  light_native_model value{};
  Model() { light_native_model_init(&value); }
  ~Model() { light_native_model_free(&value); }
  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;
};

bool finite(const float *values, size_t count) {
  for (size_t i = 0; i < count; ++i)
    if (!std::isfinite(values[i])) return false;
  return true;
}
uint32_t argmax(const float *values) {
  return static_cast<uint32_t>(std::max_element(values, values + vocabulary) - values);
}

struct Checkpoint {
  light_executor metadata;
  std::vector<light_runtime_row_state_slice> slices;
  std::vector<std::vector<unsigned char>> host;
  uint64_t bytes = 0;
  double capture_ms = 0;

  explicit Checkpoint(const light_executor &executor) : metadata(executor) {
    sync();
    const auto begin = Clock::now();
    slices.reserve(executor.batch);
    host.reserve(executor.batch);
    for (uint32_t c = 0; c < executor.batch; ++c) {
      require((executor.active_mask & (1u << c)) != 0, "checkpoint requires all lanes active");
      light_runtime_row_state_slice slice{};
      check(light_runtime_bind_row_state(&executor.model->runtime,
                                         executor.sequence[c].recurrent_slot, &slice),
            "bind recurrent checkpoint slice");
      require(slice.address && slice.bytes == LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES &&
                  slice.bytes <= std::numeric_limits<size_t>::max(),
              "invalid recurrent checkpoint slice");
      slices.push_back(slice);
      host.emplace_back(static_cast<size_t>(slice.bytes));
      bytes += slice.bytes;
      // Blocking host copies keep the host buffers safe if a later allocation
      // or copy throws; no asynchronous transfer can outlive a vector.
      check_hip(hipMemcpy(host.back().data(), slice.address,
                         static_cast<size_t>(slice.bytes), hipMemcpyDeviceToHost),
                "capture recurrent checkpoint");
    }
    sync();
    capture_ms = elapsed_ms(begin); // Includes host allocation and transfer.
  }

  double restore(light_executor &executor) const {
    sync();
    const auto begin = Clock::now();
    for (size_t c = 0; c < slices.size(); ++c)
      check_hip(hipMemcpy(slices[c].address, host[c].data(), host[c].size(),
                         hipMemcpyHostToDevice), "restore recurrent checkpoint");
    sync();
    executor = metadata;
    return elapsed_ms(begin);
  }

  bool advanced(const light_executor &executor, uint32_t count) const {
    if (executor.batch != metadata.batch || executor.active_mask != metadata.active_mask)
      return false;
    for (uint32_t c = 0; c < metadata.batch; ++c)
      if (executor.context[c] != metadata.context[c] + count ||
          executor.position[c] != metadata.position[c] + count ||
          executor.sequence[c].request_id != metadata.sequence[c].request_id ||
          executor.sequence[c].recurrent_slot != metadata.sequence[c].recurrent_slot ||
          executor.sequence[c].kv_base_token != metadata.sequence[c].kv_base_token ||
          executor.sequence[c].kv_capacity_tokens != metadata.sequence[c].kv_capacity_tokens)
        return false;
    return true;
  }
};

std::vector<uint32_t> prepare_prefixes(light_native_model &model, light_executor &executor,
                                      uint32_t concurrency,
                                      const std::vector<Fixture> &fixtures) {
  light_executor one{};
  check(light_executor_bind(&one, &model, 1u), "bind prefill executor");
  check(light_executor_bind(&executor, &model, concurrency), "bind cohort executor");
  std::vector<light_executor_sequence> sequences(concurrency);
  std::vector<uint32_t> anchors(concurrency);
  std::vector<float> logits(vocabulary);
  StreamDrain drain;
  uint64_t base = 0;
  for (uint32_t c = 0; c < concurrency; ++c) {
    const auto &fixture = fixtures[c];
    const uint64_t capacity = (fixture.tokens.size() + oracle_steps + 255ull) & ~255ull;
    require(base + capacity <= LIGHT_RUNTIME_KV_ARENA_TOKENS, "cohort exceeds KV arena");
    sequences[c] = {c + 1ull, static_cast<uint32_t>(base), static_cast<uint32_t>(capacity),
                    0u, c, 1u, 0u};
    base += capacity;
    check(light_executor_bind_sequences(&one, &sequences[c], 1u), "bind prefill sequence");
    check(light_executor_clear_sequence_state(&one, &sequences[c]), "clear prefill sequence");
    const auto begin = Clock::now();
    check(light_executor_forward(&one, fixture.tokens.data(),
                                 static_cast<uint32_t>(fixture.tokens.size()),
                                 logits.data(), vocabulary), "prefill actual fixture");
    sync();
    const double prefill_ms = elapsed_ms(begin);
    require(finite(logits.data(), logits.size()), "nonfinite prefill logits");
    require(one.context[0] == fixture.tokens.size() && one.position[0] == fixture.tokens.size(),
            "text prefill context/position mismatch");
    sequences[c].context_tokens = one.context[0];
    sequences[c].position = one.position[0];
    anchors[c] = argmax(logits.data());
    emit({{"kind", "prefill"}, {"C", concurrency}, {"lane", c},
          {"fixture", fixture.identity}, {"kv_base", sequences[c].kv_base_token},
          {"kv_capacity", capacity}, {"recurrent_slot", c}, {"wall_ms", prefill_ms},
          {"finite_logits", true}, {"anchor", anchors[c]}});
  }
  check(light_executor_bind_sequences(&executor, sequences.data(), concurrency), "bind active cohort");
  return anchors;
}

std::vector<uint32_t> capture_oracle(light_executor &executor, std::vector<uint32_t> next) {
  const uint32_t c = executor.batch;
  std::vector<uint32_t> inputs(static_cast<size_t>(oracle_steps) * c);
  std::vector<float> logits(static_cast<size_t>(c) * vocabulary);
  StreamDrain drain;
  for (uint32_t t = 0; t < oracle_steps; ++t) {
    std::copy(next.begin(), next.end(), inputs.begin() + static_cast<size_t>(t) * c);
    check(light_executor_forward_batch(&executor, next.data(), 1u, logits.data(), logits.size()),
          "capture joint greedy oracle");
    require(finite(logits.data(), logits.size()), "nonfinite oracle logits");
    for (uint32_t lane = 0; lane < c; ++lane)
      next[lane] = argmax(logits.data() + static_cast<size_t>(lane) * vocabulary);
  }
  return inputs;
}

struct Measurement {
  double wall_ms = 0;
  double restore_ms = 0;
  bool finite_logits = false;
  bool context_advance = false;
};

Measurement measure(light_executor &executor, const Checkpoint &checkpoint,
                    const std::vector<uint32_t> &inputs, uint32_t width, bool block,
                    std::vector<float> &output) {
  Measurement result;
  result.restore_ms = checkpoint.restore(executor);
  const size_t row_values = static_cast<size_t>(executor.batch) * vocabulary;
  const auto begin = Clock::now();
  if (block) {
    check(light_executor_forward_batch(&executor, inputs.data(), width,
                                       output.data(), row_values), "timed serial block");
  } else {
    for (uint32_t t = 0; t < width; ++t)
      check(light_executor_forward_batch(&executor,
                                         inputs.data() + static_cast<size_t>(t) * executor.batch,
                                         1u, output.data() + t * row_values, row_values),
            "timed joint decode step");
  }
  sync();
  result.wall_ms = elapsed_ms(begin);
  result.finite_logits = finite(output.data(), block ? row_values : width * row_values);
  result.context_advance = checkpoint.advanced(executor, width);
  require(result.wall_ms > 0 && std::isfinite(result.wall_ms), "invalid elapsed time");
  return result;
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values.at(values.size() / 2u);
}

void screen_width(light_executor &executor, const Checkpoint &checkpoint,
                  const std::vector<uint32_t> &oracle, uint32_t width) {
  const uint32_t c = executor.batch;
  const size_t row_values = static_cast<size_t>(c) * vocabulary;
  std::vector<uint32_t> block_inputs(static_cast<size_t>(c) * width);
  for (uint32_t lane = 0; lane < c; ++lane)
    for (uint32_t t = 0; t < width; ++t)
      block_inputs[static_cast<size_t>(lane) * width + t] = oracle[static_cast<size_t>(t) * c + lane];
  std::vector<float> baseline(static_cast<size_t>(width) * row_values);
  std::vector<float> block(row_values);
  StreamDrain drain;
  std::vector<double> baseline_times, block_times, ratios;
  std::vector<double> optimistic_accepted_throughput;
  for (int trial = -1; trial < static_cast<int>(trials); ++trial) {
    Measurement normal, serial;
    const bool block_first = trial >= 0 && (trial % 2) != 0;
    if (block_first) {
      serial = measure(executor, checkpoint, block_inputs, width, true, block);
      normal = measure(executor, checkpoint, oracle, width, false, baseline);
    } else {
      normal = measure(executor, checkpoint, oracle, width, false, baseline);
      serial = measure(executor, checkpoint, block_inputs, width, true, block);
    }
    const float *endpoint = baseline.data() + static_cast<size_t>(width - 1u) * row_values;
    const bool all_finite = normal.finite_logits && serial.finite_logits;
    double max_delta = 0;
    uint32_t matches = 0;
    json lanes = json::array();
    if (all_finite) {
      for (size_t i = 0; i < row_values; ++i)
        max_delta = std::max(max_delta, std::fabs(static_cast<double>(endpoint[i]) - block[i]));
      for (uint32_t lane = 0; lane < c; ++lane) {
        const uint32_t a = argmax(endpoint + static_cast<size_t>(lane) * vocabulary);
        const uint32_t b = argmax(block.data() + static_cast<size_t>(lane) * vocabulary);
        matches += a == b;
        lanes.push_back({{"lane", lane}, {"baseline_argmax", a}, {"block_argmax", b},
                         {"start_context", checkpoint.metadata.context[lane]},
                         {"expected_end_context", checkpoint.metadata.context[lane] + width},
                         {"final_context", executor.context[lane]},
                         {"final_position", executor.position[lane]}});
      }
    }
    const double ratio = normal.wall_ms / serial.wall_ms;
    // The screen can only compare the endpoint row. Treat a matching
    // endpoint as an optimistic perfect-acceptance assumption and include
    // recurrent-state restore in the proposed verifier wall time. This is a
    // planning metric, not proof of an all-position verifier.
    const uint32_t assumed_accepted = all_finite && matches == c ? width : 0u;
    const double accepted_wall_throughput =
        (assumed_accepted && serial.wall_ms + serial.restore_ms > 0.0)
            ? (double)c * assumed_accepted * 1000.0 /
                  (serial.wall_ms + serial.restore_ms)
            : 0.0;
    emit({{"kind", trial < 0 ? "warmup" : "trial"}, {"C", c}, {"B", width},
          {"trial", trial}, {"order", block_first ? "block_then_baseline" : "baseline_then_block"},
          {"baseline_joint_steps_ms", normal.wall_ms}, {"serial_block_ms", serial.wall_ms},
          {"baseline_restore_ms_excluded", normal.restore_ms},
          {"block_restore_ms_excluded", serial.restore_ms},
          {"reduced_serial_block_ratio", ratio}, {"target_input_positions", c * width},
          {"assumed_accepted_tokens_per_sequence", assumed_accepted},
          {"optimistic_accepted_wall_tokens_per_s", accepted_wall_throughput},
          {"baseline_finite_logits", normal.finite_logits}, {"block_finite_logits", serial.finite_logits},
          {"baseline_context_advance_ok", normal.context_advance},
          {"block_context_advance_ok", serial.context_advance},
          {"endpoint_argmax_matches", matches},
          {"endpoint_max_abs_logit_delta", all_finite ? json(max_delta) : json(nullptr)},
          {"lanes", lanes}});
    require(all_finite, "nonfinite timed logits; screen aborted");
    require(normal.context_advance && serial.context_advance, "invalid context advance; screen aborted");
    if (trial < 0) continue;
    baseline_times.push_back(normal.wall_ms);
    block_times.push_back(serial.wall_ms);
    ratios.push_back(ratio);
    optimistic_accepted_throughput.push_back(accepted_wall_throughput);
  }
  emit({{"kind", "summary"}, {"C", c}, {"B", width}, {"trials", trials},
        {"baseline_joint_steps_median_ms", median(baseline_times)},
        {"serial_block_median_ms", median(block_times)},
        {"paired_ratio_median", median(ratios)},
        {"paired_ratio_min", *std::min_element(ratios.begin(), ratios.end())},
        {"paired_ratio_max", *std::max_element(ratios.begin(), ratios.end())},
        {"optimistic_accepted_wall_tokens_per_s_median",
         median(optimistic_accepted_throughput)},
        {"classification", "optimistic_reduced_serial_block_screen_only"}});
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "usage: bench_block_screen MODEL.gguf FIXTURES.json");
    const auto fixtures = read_fixtures(argv[2]);
    emit({{"kind", "configuration"}, {"model_path", argv[1]}, {"fixtures_path", argv[2]},
          {"selected_fixture_count", fixtures.size()}, {"C", {1, 2, 8}}, {"B", {4, 8}},
          {"trials", trials}, {"oracle_steps", oracle_steps},
          {"limitations", "Only last block logit row per sequence; free draft and rollback; perfect assumed acceptance; no all-row verification; fixed teacher-forced steps can pass EOS; no server throughput claim."}});
    Model model;
    check(light_native_model_load(&model.value, argv[1]), "load model");
    for (uint32_t concurrency : {1u, 2u, 8u}) {
      light_executor executor{};
      const auto anchors = prepare_prefixes(model.value, executor, concurrency, fixtures);
      const Checkpoint checkpoint(executor);
      emit({{"kind", "checkpoint"}, {"C", concurrency}, {"host_bytes", checkpoint.bytes},
            {"capture_wall_ms_including_host_allocation", checkpoint.capture_ms},
            {"extra_persistent_gpu_checkpoint_bytes", 0}});
      const auto oracle = capture_oracle(executor, anchors);
      require(checkpoint.advanced(executor, oracle_steps), "oracle context advance mismatch");
      emit({{"kind", "oracle"}, {"C", concurrency}, {"layout", "step_major"},
            {"input_token_ids", oracle}, {"finite_logits", true}});
      for (uint32_t width : {4u, 8u}) screen_width(executor, checkpoint, oracle, width);
    }
    emit({{"kind", "complete"}, {"status", "screen_completed"}});
    return 0;
  } catch (const std::exception &error) {
    emit({{"kind", "error"}, {"message", error.what()}});
    return 1;
  }
}
