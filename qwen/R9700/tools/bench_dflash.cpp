#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "light_dflash.h"
#include "light_speculative.h"
#include "light_stream.h"
#include <hip/hip_runtime.h>
#include <json.hpp>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <sstream>
#include <vector>

namespace {
using json = nlohmann::json;
using clock_type = std::chrono::steady_clock;
constexpr uint32_t vocab = 248320, maximum = 64;
void check(light_status code, const char *stage) {
  if (code != LIGHT_OK) throw std::runtime_error(std::string(stage) + ": " + light_status_string(code));
}
void hip(hipError_t code) {
  if (code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}
void require(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}
double elapsed(clock_type::time_point start) {
  return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
}
void emit(json value) { std::cout << value.dump() << std::endl; }
std::string environment_value(const char *name) {
#ifdef _WIN32
  char *value = nullptr;
  size_t bytes = 0;
  (void)_dupenv_s(&value, &bytes, name);
  const std::string result = value ? value : "";
  std::free(value);
  return result;
#else
  const char *value = std::getenv(name);
  return value ? value : "";
#endif
}
struct resources {
  light_native_model model{};
  light_dflash *draft = nullptr;
  light_speculative *spec = nullptr;
  light_gpu_topk *topk = nullptr;
  void *prefill = nullptr;
  resources() { light_native_model_init(&model); }
  ~resources() {
    (void)hipStreamSynchronize((hipStream_t)light_stream_resolve(nullptr));
    light_dflash_free(draft);
    light_speculative_free(spec);
    light_gpu_topk_free(topk);
    (void)hipFree(prefill);
    light_native_model_free(&model);
  }
};
}

int main(int argc, char **argv) {
  try {
    require(argc >= 5 && argc <= 10,
        "usage: bench_dflash TARGET DRAFT CONFIG FIXTURES [WIDTH=16] [TOKENS=256] [TEMPERATURE=.7] [PRESENCE=1.5] [DRAFT_PRESENCE=0]");
    const uint32_t width = argc > 5 ? (uint32_t)std::stoul(argv[5]) : 16;
    const uint32_t new_tokens = argc > 6 ? (uint32_t)std::stoul(argv[6]) : 256;
    const double temperature = argc > 7 ? std::stod(argv[7]) : .7;
    require(width >= 2 && width <= maximum && new_tokens >= 2 && new_tokens <= 4096, "decode bounds");
    std::ifstream file(argv[4]);
    json fixtures;
    file >> fixtures;
    auto prompt = fixtures.at("fixtures").at(0).at("token_ids").get<std::vector<uint32_t>>();
    require(!prompt.empty() && prompt.size() + new_tokens + width < 65536, "context bounds");
    for (auto token : prompt) require(token < vocab, "token bounds");
    const double presence = argc > 8 ? std::stod(argv[8]) : 1.5;
    const double draft_presence = argc > 9 ? std::stod(argv[9]) : 0;
    const light::sampling::options sampling{temperature, .95, 20, presence};
    std::mt19937_64 rng(20260919);
    resources r;
    const std::string single_mmq = environment_value("LIGHT_BATCH_MMQ_SINGLE");
    emit({{"kind", "configuration"}, {"width", width}, {"new_tokens_limit", new_tokens},
          {"target_model", argv[1]}, {"draft_model", argv[2]}, {"draft_config", argv[3]},
          {"fixtures", argv[4]}, {"kv_capacity_tokens", 65536},
          {"LIGHT_BATCH_MMQ_SINGLE", single_mmq},
          {"temperature", temperature}, {"top_p", .95}, {"top_k", 20}, {"presence_penalty", presence},
          {"draft_presence_penalty", draft_presence},
          {"seed", 20260919}, {"prompt_tokens", prompt.size()}, {"sampling", "ratio_rejection_with_positive_residual"}});
    check(light_native_model_load_with_kv_capacity(&r.model, argv[1], 65536), "target load");
    check(light_dflash_load(&r.draft, argv[2], argv[3], &r.model, maximum), "draft load");
    check(light_speculative_create(&r.spec, maximum), "speculative buffers");
    check(light_gpu_topk_create(&r.topk, maximum), "sampler buffers");
    const uint64_t logits_bytes = (uint64_t)maximum * vocab * 4;
    hip(hipMalloc(&r.prefill, logits_bytes + 5ull * maximum * 5120 * 4));
    light_executor_block_output prefill{(float *)r.prefill,
        (float *)((unsigned char *)r.prefill + logits_bytes), maximum};
    light_executor executor{};
    check(light_executor_bind(&executor, &r.model, 1), "executor bind");
    std::vector<float> logits((uint64_t)maximum * vocab);
    const auto prefill_start = clock_type::now();
    for (uint32_t done = 0; done < prompt.size();) {
      const uint32_t remaining = (uint32_t)prompt.size() - done;
      const uint32_t count = std::min(maximum, remaining);
      prefill.first_logit_row = environment_value("LIGHT_DISABLE_PREFILL_LOGIT_TRIM").empty()
          ? (done + count == prompt.size() ? count - 1 : count) : 0;
      check(light_executor_forward_block(&executor, 0, prompt.data() + done, count, &prefill), "prefill");
      check(light_dflash_append(r.draft, prefill.device_features, maximum, count), "prefill features");
      done += count;
      if (done == prompt.size()) hip(hipMemcpy(logits.data(), prefill.device_logits + (uint64_t)(count - 1) * vocab,
                                             vocab * 4, hipMemcpyDeviceToHost));
    }
    light::sampling::distribution first;
    require(light::sampling::build_distribution(logits.data(), vocab, sampling, {}, first), "anchor distribution");
    uint32_t anchor = light::sampling::draw(first, rng);
    std::vector<uint32_t> generated{anchor};
    light::sampling::history history{anchor};
    emit({{"kind", "prefill"}, {"wall_ms", elapsed(prefill_start)}, {"first_token", anchor}});
    if (!environment_value("LIGHT_BENCH_CACHE_ROUNDTRIP").empty()) {
      const uint32_t position = light_dflash_position(r.draft);
      std::stringstream snapshot(std::ios::in | std::ios::out | std::ios::binary);
      const auto save_start = clock_type::now();
      check(light_dflash_transfer_cache(r.draft, snapshot, false, position), "cache save");
      const double save_ms = elapsed(save_start);
      auto expected_rng = rng;
      std::vector<light::sampling::proposal> expected, actual;
      check(light_dflash_propose(r.draft, anchor, width, temperature, expected_rng, expected), "before save proposal");
      light_dflash_reset(r.draft);
      check(light_dflash_append(r.draft, prefill.device_features, maximum, 1), "overwrite cache");
      const auto restore_start = clock_type::now();
      check(light_dflash_transfer_cache(r.draft, snapshot, true, position), "cache restore");
      const double restore_ms = elapsed(restore_start);
      auto actual_rng = rng;
      check(light_dflash_propose(r.draft, anchor, width, temperature, actual_rng, actual), "after restore proposal");
      require(actual.size() == expected.size() && actual_rng == expected_rng, "cache proposal RNG");
      for (size_t i = 0; i < actual.size(); ++i) {
        require(actual[i].token == expected[i].token &&
                actual[i].probabilities.size() == expected[i].probabilities.size() &&
                std::equal(actual[i].probabilities.begin(), actual[i].probabilities.end(),
                  expected[i].probabilities.begin(), [](const auto &a, const auto &b) {
                    return a.token == b.token && a.probability == b.probability;
                  }), "cache proposal probabilities");
      }
      std::stringstream truncated(snapshot.str().substr(0, 1024));
      require(light_dflash_transfer_cache(r.draft, truncated, true, position) == LIGHT_ERR_IO &&
              light_dflash_position(r.draft) == 0, "truncated cache invalidates position");
      snapshot.clear(); snapshot.seekg(0);
      require(light_dflash_transfer_cache(r.draft, snapshot, true, position + 1) == LIGHT_ERR_FORMAT &&
              light_dflash_position(r.draft) == 0, "wrong cache position");
      snapshot.clear(); snapshot.seekg(0);
      check(light_dflash_transfer_cache(r.draft, snapshot, true, position), "cache restore after errors");
      emit({{"kind", "cache_roundtrip"}, {"position", position},
            {"bytes", snapshot.str().size()}, {"save_ms", save_ms}, {"restore_ms", restore_ms},
            {"proposal_probabilities_exact", true}, {"rng_exact", true},
            {"truncated_and_wrong_position_rejected", true}});
    }
    const bool profile = !environment_value("LIGHT_BENCH_PROFILE").empty();
    light_executor_profile_enable(&executor, profile);
    light_executor_profile_reset(&executor);
    std::vector<json> steps;
    std::vector<uint32_t> first_seen(vocab, UINT32_MAX);
    bool stopped = anchor == 248044 || anchor == 248046;
    const auto decode_start = clock_type::now();
    while (generated.size() < new_tokens && !stopped) {
      const auto cycle_start = clock_type::now();
      const uint32_t current_width = std::min(width, new_tokens - (uint32_t)generated.size() + 1);
      std::vector<light::sampling::proposal> draft;
      check(light_dflash_propose(r.draft, anchor, current_width, temperature, rng, draft,
                                draft_presence, &history), "draft forward");
      const double draft_ms = elapsed(cycle_start);
      std::vector<uint32_t> inputs{anchor};
      for (auto &proposal : draft) inputs.push_back(proposal.token);
      const light_executor_block_output *output = nullptr;
      const auto verify_start = clock_type::now();
      check(light_speculative_verify(r.spec, &executor, 0, inputs.data(), current_width, &output), "verify");
      const double verify_ms = elapsed(verify_start);
      const auto sample_start = clock_type::now();
      std::fill(first_seen.begin(), first_seen.end(), UINT32_MAX);
      for (uint32_t token : history) first_seen[token] = 0;
      for (uint32_t i = 0; i < draft.size(); ++i)
        first_seen[draft[i].token] = std::min(first_seen[draft[i].token], i + 1);
      const light_topk_entry *ranked = nullptr;
      check(light_gpu_topk_read(r.topk, output->device_logits, current_width, sampling.top_k,
          sampling.presence_penalty != 0 ? first_seen.data() : nullptr, sampling.presence_penalty, &ranked), "target top-k");
      std::vector<light::sampling::distribution> probabilities(current_width);
      for (uint32_t row = 0; row < current_width; ++row)
        require(light::sampling::process_top_scores(ranked + row * sampling.top_k, sampling.top_k,
                  temperature, sampling.top_p, probabilities[row]), "target probabilities");
      if (steps.empty()) {
        std::vector<uint32_t> target_top(current_width);
        for (uint32_t row = 0; row < current_width; ++row) {
          target_top[row] = ranked[row * sampling.top_k].token;
        }
        steps.push_back({{"kind", "first_proposal"}, {"input_ids", inputs}, {"target_argmax", target_top}});
      }
      light::sampling::verification accepted;
      require(light::sampling::verify_distributions(probabilities, draft, vocab, rng, accepted), "rejection sampler");
      const double sampling_ms = elapsed(sample_start);
      uint32_t emitted = 0, accepted_emitted = 0;
      for (uint32_t i = 0; i <= accepted.accepted && generated.size() < new_tokens && !stopped; ++i) {
        const uint32_t token = i < accepted.accepted ? draft[i].token : accepted.next_token;
        generated.push_back(token);
        history.insert(token);
        emitted++;
        accepted_emitted += i < accepted.accepted;
        stopped = token == 248044 || token == 248046;
      }
      const uint32_t commit_count = 1 + accepted_emitted;
      const auto commit_start = clock_type::now();
      check(light_speculative_commit(r.spec, commit_count), "commit");
      check(light_dflash_append(r.draft, output->device_features, output->capacity_rows, commit_count), "append features");
      const double commit_ms = elapsed(commit_start);
      require(light_dflash_position(r.draft) == executor.context[0], "draft and target cache positions differ");
      anchor = accepted.next_token;
      steps.push_back({{"kind", "step"}, {"index", steps.size()}, {"width", current_width},
          {"accepted", accepted.accepted}, {"emitted", emitted}, {"draft_ms", draft_ms},
          {"verify_ms", verify_ms}, {"sample_ms", sampling_ms}, {"commit_and_append_ms", commit_ms},
          {"cycle_ms", elapsed(cycle_start)}});
    }
    const double decode_ms = elapsed(decode_start);
    if (profile) {
      light_executor_profile_result result{};
      check(light_executor_profile_get(&executor, &result), "profile");
      emit({{"kind", "profile"}, {"gpu_ms", result.gpu_ms},
            {"kernel_launches", result.kernel_launches},
            {"cpu_dispatch_ms", result.cpu_dispatch_ms},
            {"synchronization_ms", result.synchronization_ms}});
    }
    // Emit detailed records after the timed decode loop so log I/O is excluded.
    for (auto &step : steps) emit(std::move(step));
    std::string output_text;
    for (const uint32_t token : generated) {
      char piece[4096]; uint32_t bytes = 0;
      check(light_token_piece(&r.model.tokenizer, token, piece, sizeof(piece), &bytes), "decode text");
      output_text.append(piece, bytes);
    }
    emit({{"kind", "result"}, {"generated_tokens", generated.size()}, {"decode_tokens", generated.size() - 1},
          {"decode_ms", decode_ms}, {"decode_tok_s", (generated.size() - 1) * 1000.0 / decode_ms},
          {"stopped_on_eos", stopped}, {"token_ids", generated}, {"text", output_text},
          {"scope", "single_request_native_dflash2_stochastic_decode"},
          {"numerical_contract", "verifier probabilities; B1 numerical equivalence not established"}});
    return 0;
  } catch (const std::exception &error) {
    emit({{"kind", "error"}, {"message", error.what()}});
    return 1;
  }
}
