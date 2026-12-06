#include "light_server.h"
#include "httplib.h"
#include "json.hpp"
#include "light_compaction.h"
#include "light_executor.h"
#include "light_sampling.h"
#include "light_dflash.h"
#include "light_copy_draft.h"
#include "light_prefix_checkpoint.h"
#include "light_prefill_clone.h"
#include "light_dflash_policy.h"
#include "light_speculative.h"
#include "light_native.h"
#include "light_kv_control.h"
#include "light_vision.h"
#include "light_serial_gate.h"
#include "light_telemetry.h"
#include "openai_chat.h"
#include "tool_protocol.h"
#ifdef _WIN32
#include "light_adapter_memory.h"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <hip/hip_runtime.h>
#include <memory>
#include <mutex>
#include <random>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using json = nlohmann::json;
using clock_type = std::chrono::steady_clock;
static uint64_t now_ns() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
      clock_type::now().time_since_epoch())
      .count();
}
static bool environment_present(const char *name) {
#ifdef _WIN32
  char *value = nullptr;
  size_t bytes = 0u;
  const int status = _dupenv_s(&value, &bytes, name);
  const bool present = status == 0 && value && *value;
  std::free(value);
  return present;
#else
  const char *value = std::getenv(name);
  return value && *value;
#endif
}
// DXGI budgets move in small WDDM accounting steps while vision work runs.
// A shortfall smaller than 256 MiB cannot change the frozen pool and is not
// evidence that a new allocation would spill. Larger pressure still fails
// closed and follows the controlled-restart path below.
static constexpr uint64_t KV_PRESSURE_TOLERANCE_TOKENS = 4096ull;
static uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }
static std::string sha256_tokens(const std::vector<uint32_t> &tokens, size_t count) {
  static const uint32_t k[64] = {0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
  std::vector<uint8_t> bytes; bytes.reserve(count * 4u + 72u);
  for (size_t i=0;i<count;++i) for (uint32_t shift : {0u,8u,16u,24u}) bytes.push_back((uint8_t)(tokens[i]>>shift));
  const uint64_t bits=(uint64_t)bytes.size()*8u; bytes.push_back(0x80u);
  while ((bytes.size()%64u)!=56u) bytes.push_back(0u);
  for (int shift=56;shift>=0;shift-=8) bytes.push_back((uint8_t)(bits>>shift));
  uint32_t h[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  for(size_t at=0;at<bytes.size();at+=64u){uint32_t w[64]{};for(uint32_t i=0;i<16u;++i)w[i]=(uint32_t)bytes[at+4*i]<<24|(uint32_t)bytes[at+4*i+1]<<16|(uint32_t)bytes[at+4*i+2]<<8|bytes[at+4*i+3];for(uint32_t i=16;i<64u;++i){uint32_t s0=rotr32(w[i-15],7)^rotr32(w[i-15],18)^(w[i-15]>>3),s1=rotr32(w[i-2],17)^rotr32(w[i-2],19)^(w[i-2]>>10);w[i]=w[i-16]+s0+w[i-7]+s1;}uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],z=h[7];for(uint32_t i=0;i<64u;++i){uint32_t s1=rotr32(e,6)^rotr32(e,11)^rotr32(e,25),ch=(e&f)^((~e)&g),t1=z+s1+ch+k[i]+w[i],s0=rotr32(a,2)^rotr32(a,13)^rotr32(a,22),maj=(a&b)^(a&c)^(b&c),t2=s0+maj;z=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;}h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=z;}
  char out[65]; for(uint32_t i=0;i<8u;++i) std::snprintf(out+i*8,9,"%08x",h[i]); out[64]=0; return out;
}
static const char *state_name(light_request_state state) {
  static const char *names[] = {"waiting",  "admitted",  "prefilling",
                                "decoding", "completed", "cancelled",
                                "failed"};
  return state <= LIGHT_REQUEST_FAILED ? names[state] : "unknown";
}
static uint32_t blocker_index(const std::string &reason) {
  static const char *names[] = {"lane_cap", "total_kv_capacity",
    "contiguous_span_fragmentation", "head_of_line_policy", "bypass_limit",
    "prefill_concurrency_policy", "scheduler_delay", "cancellation_cleanup",
    "compaction", "other"};
  for (uint32_t i = 0; i < 9u; ++i) if (reason == names[i]) return i;
  return 9u;
}
static uint32_t stall_index(const std::string &reason) {
  static const char *names[] = {"batching_delay", "prefill", "compaction",
                                "synchronization", "cancellation", "other"};
  for (uint32_t i = 0; i < 5u; ++i) if (reason == names[i]) return i;
  return 5u;
}
// The worker immediately starts another decode step when the GPU is busy.
// Give an HTTP control waiting at that boundary its turn before the next step.
class executor_boundary_mutex {
  std::mutex mutex;
  std::condition_variable changed;
  uint64_t next = 0, serving = 0;
public:
  void lock() {
    std::unique_lock<std::mutex> lock(mutex);
    const auto ticket = next++;
    changed.wait(lock, [&] { return ticket == serving; });
  }
  void unlock() {
    std::lock_guard<std::mutex> lock(mutex);
    if (++serving != next) changed.notify_all();
  }
};

struct job {
  std::mutex mutex;
  std::condition_variable changed;
  uint64_t id = 0;
  std::vector<uint32_t> prompt, generated;
  // Keep the presence-penalty membership set across decode steps. Rebuilding
  // an unordered_set from the full generated history for every token made
  // sampling host time grow with output length.
  std::unordered_set<uint32_t> generated_set;
  std::vector<float> input_embeddings;
  std::vector<uint8_t> embedding_mask;
  std::vector<uint32_t> positions;
  uint32_t text_positions = 0, visual_positions = 0, next_position = 0;
  uint32_t image_count = 0;
  uint64_t image_decode_ns = 0, vision_preprocess_ns = 0,
           vision_encode_ns = 0, multimodal_prefill_ns = 0;
  uint32_t maximum = 0, budget = 0, priority = 0;
  std::string client_request_id;
  bool elastic_output = false;
  bool ignore_eos = false;
  uint64_t sampling = 0;
  double temperature = 0.0, top_p = 1.0, presence_penalty = 0.0;
  uint32_t top_k = 1u;
  std::mt19937_64 rng;
  std::string text, error;
  std::string finish_reason = "stop";
  std::atomic<bool> cancel{false};
  std::atomic<bool> done{false};
  bool submitted = false, reaped = false;
  std::filesystem::path snapshot_path;
  uint32_t snapshot_draft_position = 0;
  uint32_t reused_prompt_tokens = 0;
  bool continuing_copy = false;
  void discard_snapshot() {
    snapshot_draft_position = 0;
    if (!snapshot_path.empty()) {
      std::error_code ec;
      std::filesystem::remove(snapshot_path, ec);
      snapshot_path.clear();
    }
  }
  ~job() { discard_snapshot(); }
  json evidence = json::object();
  uint64_t first_token_ns = 0, last_emit_ns = 0;
};
struct multimodal_input {
  std::vector<uint32_t> tokens;
  std::vector<float> embeddings;
  std::vector<uint8_t> embedding_mask;
  std::vector<uint32_t> positions;
  uint32_t text_positions = 0, visual_positions = 0, next_position = 0;
  uint32_t image_count = 0;
  uint64_t decode_ns = 0, preprocess_ns = 0, encode_ns = 0;
  uint64_t cache_hits = 0, cache_lookup_ns = 0;
};
struct kv_options {
  light_gpu_kv_policy policy{};
  uint64_t reserve_bytes = 512ull * 1024ull * 1024ull;
  uint32_t fixed_tokens = 0u;
  uint32_t initial_tokens = 0u;
  kv_options() { light_gpu_kv_policy_default(&policy); }
};
static const char *kv_action_name(light_gpu_kv_action action) {
  static const char *names[] = {"keep", "initialize", "shrink", "grow",
      "wait_growth", "minimum_unavailable", "budget_unavailable"};
  return action <= LIGHT_GPU_KV_BUDGET_UNAVAILABLE ? names[action] : "invalid";
}
static uint64_t parse_kv_option(const char *text, uint64_t maximum, bool &valid) {
  if (!text || !*text) { valid = false; return 0u; }
  for (const char *p = text; *p; ++p)
    if (*p < '0' || *p > '9') { valid = false; return 0u; }
  errno = 0;
  const uint64_t value = std::strtoull(text, nullptr, 10);
  if (errno == ERANGE || value > maximum) { valid = false; return 0u; }
  return value;
}
static bool sample(const float *logits, uint32_t n, job &j,
                   uint32_t &token, const light_topk_entry *ranked = nullptr) {
  const light::sampling::options config{
      j.temperature, j.top_p, j.top_k, j.presence_penalty};
  light::sampling::distribution probabilities;
  const bool valid = ranked
      ? light::sampling::process_top_scores(ranked, n, j.temperature, j.top_p, probabilities)
      : light::sampling::build_distribution(logits, n, config, j.generated_set, probabilities);
  if (!valid)
    return false;
  token = light::sampling::draw(probabilities, j.rng);
  return true;
}
static void append_piece(const light_tokenizer &t, uint32_t token,
                         std::string &out) {
  uint32_t bytes = 0;
  if (light_token_piece(&t, token, nullptr, 0, &bytes) != LIGHT_ERR_NOMEM)
    return;
  size_t at = out.size();
  out.resize(at + bytes);
  if (light_token_piece(&t, token, out.data() + at, bytes, &bytes) != LIGHT_OK)
    out.resize(at);
}
static bool decode_base64(const std::string &input, std::vector<uint8_t> &out) {
  static std::array<int8_t, 256> map = [] {
    std::array<int8_t, 256> value{};
    value.fill(-1);
    const char *alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; alphabet[i]; ++i)
      value[(uint8_t)alphabet[i]] = (int8_t)i;
    return value;
  }();
  if (input.empty() || (input.size() & 3u))
    return false;
  const size_t padding = (input.back() == '=') +
                         (input.size() > 1u && input[input.size() - 2u] == '=');
  const size_t decoded = input.size() / 4u * 3u - padding;
  out.clear();
  out.reserve(decoded);
  for (size_t i = 0; i < input.size(); i += 4u) {
    uint32_t value = 0u;
    for (uint32_t j = 0; j < 4u; ++j) {
      const unsigned char c = (unsigned char)input[i + j];
      if (c == '=') {
        if (i + 4u != input.size() || j < 2u)
          return false;
        value <<= 6u;
      } else {
        const int8_t digit = map[c];
        if (digit < 0)
          return false;
        value = (value << 6u) | (uint32_t)digit;
      }
    }
    if (out.size() < decoded)
      out.push_back((uint8_t)(value >> 16u));
    if (out.size() < decoded)
      out.push_back((uint8_t)(value >> 8u));
    if (out.size() < decoded)
      out.push_back((uint8_t)value);
  }
  return out.size() == decoded;
}
static bool decode_image_json(const json &value, uint64_t max_bytes,
                              std::vector<uint8_t> &bytes,
                              std::string &error) {
  if (!value.is_string()) {
    error = "image must be a Base64 string or data URL";
    return false;
  }
  std::string encoded = value.get<std::string>();
  if (encoded.rfind("data:", 0u) == 0u) {
    const size_t comma = encoded.find(',');
    if (comma == std::string::npos) {
      error = "invalid image data URL";
      return false;
    }
    const std::string header = encoded.substr(0u, comma);
    if (header != "data:image/png;base64" &&
        header != "data:image/jpeg;base64") {
      error = "unsupported image data URL; use image/png or image/jpeg Base64";
      return false;
    }
    encoded.erase(0u, comma + 1u);
  }
  if (encoded.size() > (max_bytes + 2u) / 3u * 4u + 4u ||
      !decode_base64(encoded, bytes)) {
    error = "invalid or oversized Base64 image";
    return false;
  }
  if (bytes.size() > max_bytes) {
    error = "decoded image exceeds max-image-bytes";
    return false;
  }
  return true;
}
class service {
public:
  light_native_model model{};
  light_server state{};
  light_executor b1{}, b2{}, b4{}, b8{};
  const char *dflash_path = nullptr, *dflash_config_path = nullptr;
  uint32_t dflash_width = 16;
  uint32_t spec_lanes = 3;
  bool copy_draft = !environment_present("LIGHT_DISABLE_COPY_DRAFT");
  std::atomic<uint64_t> copy_steps{0}, copy_accepted{0};
  std::atomic<light::dflash_mode> dflash_mode{light::dflash_mode::on};
  std::atomic<bool> dflash_enabled{false};
  std::atomic<uint64_t> dflash_switches{0};
  bool dflash_single_mmq = true, regular_single_mmq = false;
  light_dflash *draft = nullptr;
  light_speculative *speculation = nullptr;
  std::array<light_speculative *, 3> spec_contexts{};
  light_gpu_topk *target_topk = nullptr;
  const bool gpu_decode_sampling = !environment_present("LIGHT_DISABLE_DECODE_GPU_TOPK");
  light_executor_block_output spec_prefill{};
  std::array<uint64_t, 3> spec_owners{};
  uint32_t spec_cache_slot = 0;
  uint64_t spec_buffer_bytes = 0;
  std::vector<float> spec_host_logits;
  std::vector<uint32_t> spec_first_seen;
  std::mutex mutex, metrics_mutex;
  executor_boundary_mutex state_mutex;
  // Lock order: state_mutex -> gpu_memory_mutex. Image encoding never takes
  // state_mutex. Startup sizing excludes vision allocations; serving budget
  // queries are read-only and independent of this lock.
  std::mutex gpu_memory_mutex, kv_metrics_mutex;
  kv_options kv_config;
  json kv_metrics_cache = json::object();
  std::atomic<bool> kv_ready{false}, kv_fatal{false};
  std::atomic<bool> kv_frozen{false}, restart_requested{false};
  std::atomic<uint32_t> kv_capacity{0u};
  bool kv_inference_safe = false;
  uint64_t kv_last_good_sample_ns = 0u, kv_unavailable_since_ns = 0u;
  uint64_t kv_pressure_since_ns = 0u;
  light_gpu_budget kv_observed_budget{};
  light_gpu_kv_decision kv_observed_decision{};
  uint64_t kv_last_poll_ns = 0u, kv_resize_attempts = 0u,
           kv_resize_successes = 0u, kv_resize_failures = 0u;
  light_status kv_last_resize_status = LIGHT_OK;
  uint64_t kv_last_resize_ns = 0u;
  uint64_t kv_startup_settle_ns = 0u;
  uint32_t kv_startup_settle_samples = 0u;
  std::string kv_reason = "starting";
  light_server_metrics metrics_cache{};
  std::condition_variable wake;
  std::deque<std::shared_ptr<job>> incoming;
  std::deque<uint64_t> job_order;
  std::unordered_map<uint64_t, std::shared_ptr<job>> jobs;
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> vision_requests{0u}, vision_failures{0u},
      vision_images{0u}, vision_text_positions{0u},
      vision_visual_positions{0u}, vision_decode_ns{0u},
      vision_preprocess_ns{0u}, vision_encode_ns{0u},
      multimodal_prefill_ns{0u}, vision_host_bytes{0u},
      vision_device_bytes{0u};
  uint64_t vision_startup_warmup_ns = 0u;
  uint32_t vision_startup_warmup_shapes = 0u, vision_startup_warmup_max_tokens = 0u;
  std::atomic<uint64_t> vision_cache_hits{0}, vision_cache_misses{0},
      vision_cache_evictions{0}, vision_cache_resident_bytes{0},
      vision_cache_capacity_bytes{0}, vision_cache_lookup_ns{0},
      vision_cache_avoided_encode_ns{0}, vision_cache_insert_failures{0};
  std::atomic<uint64_t> context_pauses{0}, context_resumes{0};
  light_prefix_cache prefix_cache;
  bool draining_prefix = false;
  std::vector<uint32_t> shared_key;
  std::vector<unsigned char> shared_state;
  std::atomic<uint64_t> shared_forks{0}, shared_saved{0};
  const bool clone_prefill = !environment_present("LIGHT_DISABLE_PREFILL_CLONE");
  std::atomic<uint64_t> prefill_clones{0}, cloned_tokens{0};
  std::atomic<uint32_t> shared_resident{0};
  const bool prefix_enabled = !environment_present("LIGHT_DISABLE_PREFIX_REUSE");
  const bool multiple_prefixes = !environment_present("LIGHT_SINGLE_PREFIX_CHECKPOINT");
  std::atomic<uint64_t> prefix_hits{0}, prefix_reused{0}, prefix_saves{0},
      prefix_bytes{0}, prefix_restore_failures{0};
#ifdef _WIN32
  light_adapter_memory startup_adapter_memory;
#endif
  std::atomic<uint64_t> chat_requests{0u}, chat_template_ns{0u},
      chat_tokenization_ns{0u}, chat_validation_failures{0u},
      chat_streaming_cancellations{0u}, chat_finish_stop{0u},
      chat_finish_length{0u}, chat_tool_calls{0u}, chat_tool_rejections{0u},
      usage_accounting_discrepancies{0u},
      invalid_logits_failures{0u}, prefill_failures{0u};
  std::atomic<uint64_t> sampling_ns{0u}, sampling_calls{0u},
      sampling_failures{0u};
  std::atomic<uint64_t> inference_successes{0u}, last_inference_failure_ns{0u};
  std::atomic<uint32_t> consecutive_inference_failures{0u};
  std::atomic<uint32_t> worker_phase{0u};
  std::atomic<uint64_t> prefill_wave_tokens{0u}, prefill_completed_tokens{0u};
  std::atomic<uint64_t> prefill_evaluated_tokens{0u};
  std::thread control;
  light_telemetry telemetry;
  std::vector<uint64_t> prior_cohort;
  uint64_t last_decode_decision_ns = 0u;
  uint64_t last_occupancy_sample_ns = 0u;
  uint64_t last_admission_attempt_ns = 0u;
  std::string active_admission_blocker;
  uint64_t active_blocker_request = 0u;
  std::atomic<uint64_t> admission_blocker_count[10]{}, admission_blocker_ns[10]{},
                        decode_stall_count[6]{}, decode_stall_ns[6]{};
#ifdef LIGHT_HAS_VISION
  light_vision vision{};
  light_serial_gate vision_gate{8};
#endif
  light_status select_spec_slot(uint32_t slot) {
    if (slot == spec_cache_slot) return LIGHT_OK;
    light_status s = light_dflash_select_cache(draft, slot);
    if (s != LIGHT_OK) return s;
    spec_cache_slot = slot;
    return LIGHT_OK;
  }
  bool owns_spec(uint64_t id) const {
    return id && std::find(spec_owners.begin(), spec_owners.end(), id) != spec_owners.end();
  }
  light_status select_spec_request(uint64_t id, bool allocate = false) {
    if (!id) return LIGHT_ERR_ARGUMENT;
    const auto end = spec_owners.begin() + spec_lanes;
    auto slot = std::find(spec_owners.begin(), end, id);
    if (slot == end && allocate) slot = std::find(spec_owners.begin(), end, 0);
    if (slot == end) return LIGHT_ERR_STATE;
    auto s = select_spec_slot((uint32_t)(slot - spec_owners.begin()));
    if (s == LIGHT_OK) *slot = id;
    return s;
  }
  void release_spec(uint64_t id) {
    for (auto &owner : spec_owners) if (owner == id) owner = 0;
  }
  light_status start(const char *path, const light_server_config &config,
                     const kv_options &capacity_options,
                     const char *projector = nullptr,
                     const light_vision_limits *vision_limits = nullptr) {
    light_native_model_init(&model);
    kv_config = capacity_options;
    const uint64_t load_begin = now_ns();
    telemetry.emit("model_loading_started", 0, {{"model_path", path}}, true);
    const uint32_t initial_capacity = kv_config.fixed_tokens
        ? kv_config.fixed_tokens : kv_config.initial_tokens ? kv_config.initial_tokens : (uint32_t)kv_config.policy.minimum_tokens;
    if (kv_config.fixed_tokens)
      std::fprintf(stderr, "fixed_capacity_budget_enforcement_disabled tokens=%u "
                   "mode=isolated_benchmark_only\n", initial_capacity);
    light_status s = light_native_model_load_with_kv_capacity(
        &model, path, initial_capacity);
    if (s != LIGHT_OK) {
      telemetry.emit("model_loading_completed", 0,
                     {{"status", light_status_string(s)},
                      {"duration_ns", now_ns() - load_begin}}, true);
      return s;
    }
    telemetry.emit("model_loading_completed", 0,
                   {{"status", "ok"}, {"duration_ns", now_ns() - load_begin},
                    {"weight_bytes", model.weight_bytes},
                    {"device_arena_bytes", model.device_arena_bytes}}, true);
    kv_capacity = light_runtime_kv_capacity_tokens(&model.runtime);
    if (dflash_path || gpu_decode_sampling) {
      s = light_gpu_topk_create(&target_topk, dflash_path ? 64 : 8);
      if (s != LIGHT_OK && dflash_path) return s;
    }
    if (dflash_path) {
      s = light_dflash_load(&draft, dflash_path, dflash_config_path, &model, 64);
      if (s != LIGHT_OK) return s;
      for (uint32_t i = 0; i < spec_lanes; ++i) {
        s = light_speculative_create(&spec_contexts[i], i == 2 ? 16 : 64);
        if (s != LIGHT_OK) return s;
        spec_buffer_bytes += light_speculative_bytes(spec_contexts[i]);
        if (i) spec_buffer_bytes += light_dflash_cache_bytes();
        s = light_dflash_select_cache(draft, i);
        if (s != LIGHT_OK) return s;
      }
      s = light_dflash_select_cache(draft, 0);
      if (s != LIGHT_OK) return s;
      speculation = spec_contexts[0];
      const uint64_t logits_bytes = 64ull * 248320 * sizeof(float);
      if (hipMalloc((void **)&spec_prefill.device_logits,
          logits_bytes + 5ull * 64 * 5120 * sizeof(float)) != hipSuccess) return LIGHT_ERR_NOMEM;
      spec_prefill.device_features = (float *)((unsigned char *)spec_prefill.device_logits + logits_bytes);
      spec_prefill.capacity_rows = 64;
      spec_host_logits.resize(64ull * 248320);
      spec_first_seen.resize(248320);
      std::fprintf(stderr, "light_dflash enabled width=%u request_concurrency=%u config=%s\n",
                   dflash_width, spec_lanes, dflash_config_path);
      dflash_enabled = dflash_mode != light::dflash_mode::off;
    }
#ifdef LIGHT_HAS_VISION
    light_vision_init(&vision);
    if (projector &&
        (s = light_vision_load(&vision, projector, vision_limits)) != LIGHT_OK)
      return s;
    vision_host_bytes = vision.host_bytes;
    vision_device_bytes = vision.device_bytes;
    vision_startup_warmup_ns = vision.startup_warmup_ns;
    vision_startup_warmup_shapes = vision.startup_warmup_shapes;
    vision_startup_warmup_max_tokens = vision.startup_warmup_max_tokens;
    vision_cache_capacity_bytes = vision.cache.capacity_bytes;
#else
    if (projector || vision_limits)
      return LIGHT_ERR_UNSUPPORTED;
#endif
    // Account for backend allocations triggered by the first real inference
    // before assigning the remaining residency budget to the KV pool.
    if ((s = warmup_backend()) != LIGHT_OK) return s;
    if (draft) {
      light_executor_set_block_mmq_policy(dflash_single_mmq ? 1 : 0);
      uint32_t tokens[64];
      for (uint32_t i = 0; i < 64; ++i) tokens[i] = i + 1;
      std::mt19937_64 rng(0);
      std::vector<light::sampling::proposal> proposals;
      if ((s = light_executor_bind(&b1, &model, 1)) != LIGHT_OK ||
          (s = light_executor_forward_block(&b1, 0, tokens, 64, &spec_prefill)) != LIGHT_OK ||
          (s = light_dflash_append(draft, spec_prefill.device_features, 64, 64)) != LIGHT_OK ||
          (s = light_dflash_propose(draft, 65, dflash_width, .7, rng, proposals)) != LIGHT_OK) return s;
      tokens[0] = 65;
      for (uint32_t i = 0; i < proposals.size(); ++i) tokens[i + 1] = proposals[i].token;
      const light_executor_block_output *warm_output = nullptr;
      const light_topk_entry *warm_ranked = nullptr;
      if ((s = light_speculative_verify(speculation, &b1, 0, tokens, dflash_width, &warm_output)) != LIGHT_OK ||
          (s = light_gpu_topk_read(target_topk, warm_output->device_logits, dflash_width, 20,
                                  nullptr, 0, &warm_ranked)) != LIGHT_OK ||
          (s = light_speculative_commit(speculation, 1)) != LIGHT_OK ||
          (s = light_dflash_append(draft, warm_output->device_features, 64, 1)) != LIGHT_OK) return s;
      light_dflash_reset(draft);
      light_executor_set_block_mmq_policy(-1);
      if ((s = light_executor_reset(&b1)) != LIGHT_OK) return s;
    }
    light_gpu_budget budget{};
    light_gpu_kv_decision decision{};
    if (!kv_config.fixed_tokens) {
      std::lock_guard<std::mutex> gpu_lock(gpu_memory_mutex);
      s = sample_kv_plan(budget, decision, true);
      if (s != LIGHT_OK) {
        kv_reason = kv_action_name(decision.action);
        publish_kv(budget, decision);
        return s;
      }
      if (decision.target_tokens != light_runtime_kv_capacity_tokens(&model.runtime)) {
        if (kv_config.initial_tokens) {
          kv_reason="preallocated_pool_exceeds_startup_budget";
          publish_kv(budget,decision);
          return LIGHT_ERR_NOMEM;
        }
        const uint64_t resize_begin = now_ns();
        ++kv_resize_attempts;
        s = light_native_model_resize_kv(&model, (uint32_t)decision.target_tokens, 0u);
        kv_last_resize_status = s;
        kv_last_resize_ns = now_ns() - resize_begin;
        kv_capacity = light_runtime_kv_capacity_tokens(&model.runtime);
        if (s == LIGHT_OK) ++kv_resize_successes;
        else ++kv_resize_failures;
        telemetry.emit("kv_startup_resize", 0,
            {{"from_tokens", initial_capacity}, {"target_tokens", decision.target_tokens},
             {"actual_tokens", kv_capacity.load()}, {"status", light_status_string(s)},
             {"duration_ns", kv_last_resize_ns}}, true);
        if (s != LIGHT_OK) {
          kv_reason = "startup_resize_failed";
          publish_kv(budget, decision);
          return s;
        }
      }
    } else {
      (void)light_sample_gpu_budget(budget);
      decision.target_tokens = initial_capacity;
    }
    light_server_config applied = config;
    applied.kv_capacity_tokens = light_runtime_kv_capacity_tokens(&model.runtime);
    if ((s = light_server_init(&state, &applied)) != LIGHT_OK)
      return s;
    kv_capacity = applied.kv_capacity_tokens;
    (void)light_server_metrics_get(&state, now_ns(), &metrics_cache);
    light_executor_init(&b1);
    light_executor_init(&b2);
    light_executor_init(&b4);
    light_executor_init(&b8);
    if ((s = light_executor_bind(&b1, &model, 1u)) != LIGHT_OK ||
        (s = light_executor_bind(&b2, &model, 2u)) != LIGHT_OK ||
        (s = light_executor_bind(&b4, &model, 4u)) != LIGHT_OK ||
        (s = light_executor_bind(&b8, &model, 8u)) != LIGHT_OK)
      return s;
    const bool profile_executor =
        environment_present("LIGHT_EXECUTOR_PROFILE");
    light_executor_profile_enable(&b1, profile_executor ? 1 : 0);
    light_executor_profile_enable(&b2, profile_executor ? 1 : 0);
    light_executor_profile_enable(&b4, profile_executor ? 1 : 0);
    light_executor_profile_enable(&b8, profile_executor ? 1 : 0);
    if ((s = light_executor_reset(&b1)) != LIGHT_OK)
      return s;
    if (hipDeviceSynchronize() != hipSuccess) return LIGHT_ERR_IO;
    if (!kv_config.fixed_tokens &&
        (s = settle_startup_kv(budget, decision)) != LIGHT_OK)
      return s;
    if ((s = light_native_model_freeze_kv(&model)) != LIGHT_OK) return s;
    (void)light_server_metrics_get(&state, now_ns(), &metrics_cache);
    kv_last_poll_ns = kv_last_good_sample_ns = now_ns();
    kv_frozen = true;
    kv_inference_safe = true;
    kv_ready = true;
    kv_reason = kv_config.fixed_tokens ? "fixed_capacity_budget_enforcement_disabled" : "ready";
    publish_kv(budget, decision);
    std::fprintf(stderr, "light_kv_startup mode=%s initial_tokens=%u "
                 "actual_tokens=%u headroom_bytes=%llu reserve_bytes=%llu\n",
                 kv_config.fixed_tokens ? "fixed_benchmark" : "startup_sized_static",
                 initial_capacity, kv_capacity.load(),
                 (unsigned long long)kv_config.policy.headroom_bytes,
                 (unsigned long long)kv_config.reserve_bytes);
    control = std::thread([this] { run(); });
    return LIGHT_OK;
  }
  void finish() {
    stop = true;
    wake.notify_all();
    if (control.joinable())
      control.join();
    telemetry.emit("server_worker_stopped", 0, {}, true);
#ifdef LIGHT_HAS_VISION
    light_vision_free(&vision);
#endif
    light_dflash_free(draft); draft = nullptr;
    for (auto &context : spec_contexts) { light_speculative_free(context); context = nullptr; }
    speculation = nullptr;
    light_gpu_topk_free(target_topk); target_topk = nullptr;
    (void)hipFree(spec_prefill.device_logits);
    spec_prefill = {};
    light_native_model_free(&model);
  }
  std::shared_ptr<job> submit(std::vector<uint32_t> tokens, uint32_t maximum,
                              uint32_t budget, bool elastic_output, uint64_t sampling,
                              std::vector<float> embeddings,
                              std::vector<uint8_t> embedding_mask,
                              std::vector<uint32_t> positions,
                              uint32_t next_position,
                              uint32_t text_positions,
                              uint32_t visual_positions,
                              uint32_t image_count,
                              uint64_t image_decode_ns,
                              uint64_t vision_preprocess_ns,
                              uint64_t vision_encode_ns,
                              bool ignore_eos,
                              double temperature, double top_p,
                              uint32_t top_k,
                              double presence_penalty,
                              uint32_t priority, std::string client_request_id, json evidence) {
    auto j = std::make_shared<job>();
    j->prompt = std::move(tokens);
    j->maximum = maximum;
    j->budget = budget;
    j->elastic_output = elastic_output;
    j->priority = priority;
    j->client_request_id = std::move(client_request_id);
    j->sampling = sampling;
    j->temperature = temperature;
    j->top_p = top_p;
    j->top_k = top_k;
    j->presence_penalty = presence_penalty;
    j->rng.seed(sampling);
    j->input_embeddings = std::move(embeddings);
    j->embedding_mask = std::move(embedding_mask);
    j->positions = std::move(positions);
    j->next_position = next_position;
    j->text_positions = text_positions;
    j->visual_positions = visual_positions;
    j->image_count = image_count;
    j->image_decode_ns = image_decode_ns;
    j->vision_preprocess_ns = vision_preprocess_ns;
    j->vision_encode_ns = vision_encode_ns;
    j->ignore_eos = ignore_eos;
    j->evidence = std::move(evidence);
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (!kv_ready || stop) {
        fail(j, "gpu_capacity_unavailable");
        return j;
      }
      incoming.push_back(j);
    }
    wake.notify_one();
    return j;
  }
#ifdef LIGHT_HAS_VISION
  bool build_multimodal(const std::string &prompt,
                        const std::vector<std::vector<uint8_t>> &images,
                        multimodal_input &out, std::string &error,
                        bool tokenize_special = false) {
    ++vision_requests;
    struct failure_guard {
      std::atomic<uint64_t> &failures;
      bool success = false;
      ~failure_guard() {
        if (!success)
          ++failures;
      }
    } guard{vision_failures};
    if (!kv_ready) {
      error = "gpu_capacity_unavailable";
      return false;
    }
    if (!vision.internal) {
      error = "vision is disabled; start with --mmproj";
      return false;
    }
    auto vision_lock = vision_gate.acquire(std::chrono::seconds(120));
    if (!vision_lock) {
      error = "vision preprocessing capacity is busy";
      return false;
    }
    size_t markers = 0u, at = 0u;
    while ((at = prompt.find("<|image|>", at)) != std::string::npos) {
      ++markers;
      at += 9u;
    }
    if (markers != images.size()) {
      error = "prompt must contain one <|image|> marker for each image";
      return false;
    }
    uint32_t vision_start = 0u, vision_end = 0u, image_pad = 0u;
    if (light_token_lookup(&model.tokenizer, "<|vision_start|>",
                           &vision_start) != LIGHT_OK ||
        light_token_lookup(&model.tokenizer, "<|vision_end|>", &vision_end) !=
            LIGHT_OK ||
        light_token_lookup(&model.tokenizer, "<|image_pad|>", &image_pad) !=
            LIGHT_OK) {
      error = "model tokenizer lacks Qwen vision control tokens";
      return false;
    }
    std::vector<std::array<uint32_t, 4>> position_rows;
    uint32_t position = 0u;
    auto append_token = [&](uint32_t token) {
      out.tokens.push_back(token);
      out.embedding_mask.push_back(0u);
      position_rows.push_back({position, position, position, position});
      ++position;
      ++out.text_positions;
    };
    auto append_text = [&](const std::string &text) -> bool {
      if (text.empty())
        return true;
      uint32_t count = 0u;
      light_status s = tokenize_special
                           ? light_tokenize_special(&model.tokenizer, text.c_str(), nullptr, 0u, &count, 0)
                           : light_tokenize(&model.tokenizer, text.c_str(), nullptr, 0u, &count, 0);
      if (s != LIGHT_ERR_NOMEM)
        return false;
      std::vector<uint32_t> tokens(count);
      s = tokenize_special
              ? light_tokenize_special(&model.tokenizer, text.c_str(), tokens.data(), count, &count, 0)
              : light_tokenize(&model.tokenizer, text.c_str(), tokens.data(), count, &count, 0);
      if (s != LIGHT_OK)
        return false;
      for (uint32_t token : tokens)
        append_token(token);
      return true;
    };
    size_t begin = 0u;
    for (size_t index = 0u; index < images.size(); ++index) {
      const size_t marker = prompt.find("<|image|>", begin);
      if (!append_text(prompt.substr(begin, marker - begin))) {
        error = "prompt tokenization failed";
        return false;
      }
      append_token(vision_start);
      light_vision_result result{};
      light_status s;
      {
        std::lock_guard<std::mutex> gpu_lock(gpu_memory_mutex);
        if (!kv_ready) {
          error = "gpu_capacity_unavailable";
          return false;
        }
        s = light_vision_encode(&vision, images[index].data(),
                                images[index].size(), &result);
      }
      vision_host_bytes = vision.host_bytes;
      vision_device_bytes = vision.device_bytes;
      vision_cache_hits = vision.cache.hits;
      vision_cache_misses = vision.cache.misses;
      vision_cache_evictions = vision.cache.evictions;
      vision_cache_resident_bytes = vision.cache.resident_bytes;
      vision_cache_capacity_bytes = vision.cache.capacity_bytes;
      vision_cache_avoided_encode_ns = vision.cache.avoided_encode_ns;
      vision_cache_insert_failures = vision.cache.insert_failures;
      vision_cache_lookup_ns += result.cache_lookup_ns;
      if (s != LIGHT_OK) {
        error = std::string("image preprocessing failed: ") +
                light_status_string(s);
        light_vision_result_free(&result);
        return false;
      }
      if ((uint64_t)out.visual_positions + result.visual_tokens >
          vision.limits.max_visual_tokens) {
        error = "request exceeds max total visual positions";
        light_vision_result_free(&result);
        return false;
      }
      const uint32_t image_position = position;
      for (uint32_t i = 0u; i < result.visual_tokens; ++i) {
        out.tokens.push_back(image_pad);
        out.embedding_mask.push_back(1u);
        const uint32_t x = i % result.grid_width;
        const uint32_t y = i / result.grid_width;
        position_rows.push_back({image_position, image_position + y,
                                 image_position + x, 0u});
      }
      const uint64_t elements =
          (uint64_t)result.visual_tokens * LIGHT_VISION_EMBEDDING_DIM;
      out.embeddings.insert(out.embeddings.end(), result.embeddings,
                            result.embeddings + elements);
      position += std::max(result.grid_width, result.grid_height);
      out.visual_positions += result.visual_tokens;
      out.decode_ns += result.decode_ns;
      out.preprocess_ns += result.preprocess_ns;
      out.encode_ns += result.encode_ns;
      out.cache_hits += result.cache_hit;
      out.cache_lookup_ns += result.cache_lookup_ns;
      light_vision_result_free(&result);
      append_token(vision_end);
      begin = marker + 9u;
    }
    if (!append_text(prompt.substr(begin))) {
      error = "prompt tokenization failed";
      return false;
    }
    if (out.tokens.empty()) {
      error = "multimodal prompt is empty";
      return false;
    }
    out.positions.resize((uint64_t)out.tokens.size() * 4u);
    for (uint32_t section = 0u; section < 4u; ++section)
      for (size_t i = 0u; i < position_rows.size(); ++i)
        out.positions[(uint64_t)section * position_rows.size() + i] =
            position_rows[i][section];
    out.next_position = position;
    out.image_count = (uint32_t)images.size();
    vision_images += out.image_count;
    vision_text_positions += out.text_positions;
    vision_visual_positions += out.visual_positions;
    vision_decode_ns += out.decode_ns;
    vision_preprocess_ns += out.preprocess_ns;
    vision_encode_ns += out.encode_ns;
    guard.success = true;
    return true;
  }
#endif
  light_server_metrics metrics() {
    std::lock_guard<std::mutex> lock(metrics_mutex);
    return metrics_cache;
  }
  json kv_metrics() {
    std::lock_guard<std::mutex> lock(kv_metrics_mutex);
    return kv_metrics_cache;
  }
  uint32_t context_limit() const {
    return std::min(state.config.context_limits.request_tokens, kv_capacity.load());
  }
  json live_requests() {
    std::lock_guard<executor_boundary_mutex> lock(state_mutex);
    json result = json::array();
    auto append = [&](const light_server_request &r, uint32_t position) {
      auto j = find(r.descriptor.request_id);
      if (!j || j->done) return;
      result.push_back({{"request_id", r.descriptor.request_id}, {"priority", r.priority},
                        {"client_request_id", j->client_request_id},
                        {"status", state_name(r.descriptor.state)},
                        {"paused", position && r.descriptor.generated_tokens > 0},
                        {"queue_position", position ? json(position) : json(nullptr)}});
    };
    for (uint32_t i = 0; i < state.request_count; ++i) {
      const auto &r = state.requests[i];
      if (r.descriptor.state >= LIGHT_REQUEST_ADMITTED && r.descriptor.state <= LIGHT_REQUEST_DECODING)
        append(r, 0);
    }
    uint32_t order[LIGHT_SERVER_MAX_REQUESTS];
    const auto count = light_server_waiting_order(&state, order);
    for (uint32_t i = 0; i < count; ++i) append(state.requests[order[i]], i + 1);
    return result;
  }
  light_status set_priority(uint64_t id, uint32_t priority) {
    std::lock_guard<executor_boundary_mutex> lock(state_mutex);
    auto j = find(id);
    if (!j) return LIGHT_ERR_ARGUMENT;
    if (j->done || j->cancel) return LIGHT_ERR_STATE;
    auto status = light_server_set_priority(&state, id, priority);
    if (status == LIGHT_OK) {
      telemetry.emit("request_priority_changed", id, {{"priority", priority}}, true);
      wake.notify_one();
    }
    return status;
  }
  bool snapshot(uint64_t id, light_server_request &request) {
    std::lock_guard<executor_boundary_mutex> lock(state_mutex);
    const light_server_request *found = light_server_find(&state, id);
    if (!found)
      return false;
    request = *found;
    return true;
  }
  std::shared_ptr<job> find(uint64_t id) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = jobs.find(id);
    return it == jobs.end() ? nullptr : it->second;
  }

private:
  light_status warmup_backend() {
    const uint64_t begin = now_ns();
    telemetry.emit("backend_warmup_started", 0,
        {{"prefill_tokens", 512u}, {"decode_widths", {1u, 4u, 8u}}}, true);
    std::lock_guard<std::mutex> gpu_lock(gpu_memory_mutex);
    const uint32_t vocabulary = model.tokenizer.vocabulary_size;
    uint32_t token = model.tokenizer.padding_token;
    if (token >= vocabulary) token = model.tokenizer.bos_token;
    if (token >= vocabulary) token = 0u;
    light_status st = vocabulary ? rebind_kv_executors() : LIGHT_ERR_STATE;
    std::vector<uint32_t> tokens(512u, token);
    std::vector<float> logits((size_t)vocabulary * 8u);
    const char *phase = "b1_prefill";
    if (st == LIGHT_OK) st = light_executor_reset(&b1);
    if (st == LIGHT_OK)
      st = light_executor_forward(&b1, tokens.data(), 512u, logits.data(), vocabulary);
    if (st == LIGHT_OK) {
      phase = "b1_decode";
      st = light_executor_forward(&b1, tokens.data(), 1u, logits.data(), vocabulary);
    }
    for (uint32_t width : {4u, 8u}) {
      if (st != LIGHT_OK) break;
      phase = width == 4u ? "b4_decode" : "b8_decode";
      light_executor *e = width == 4u ? &b4 : &b8;
      st = light_executor_reset(e);
      if (st == LIGHT_OK)
        st = light_executor_forward_batch(e, tokens.data(), 1u, logits.data(),
                                           (uint64_t)vocabulary * width);
    }
    const hipError_t synchronized = hipDeviceSynchronize();
    if (st == LIGHT_OK && synchronized != hipSuccess) st = LIGHT_ERR_IO;
    const uint64_t duration = now_ns() - begin;
    telemetry.emit("backend_warmup_completed", 0,
        {{"status", light_status_string(st)}, {"duration_ns", duration},
         {"last_phase", phase}, {"hip_sync_status", (int)synchronized},
         {"kv_capacity_tokens", light_runtime_kv_capacity_tokens(&model.runtime)}}, true);
    std::fprintf(stderr, "light_backend_warmup status=%s duration_ns=%llu phase=%s\n",
                 light_status_string(st), (unsigned long long)duration, phase);
    return st;
  }
  light_status settle_startup_kv(light_gpu_budget &budget,
                                 light_gpu_kv_decision &decision) {
    // WDDM can revise the process budget after allocation. Observe the applied
    // pool before listening; never chase a larger budget during this phase.
    const uint64_t begin = now_ns(), deadline = begin + 15000000000ull;
    uint64_t previous_budget = budget.local_budget_bytes;
    uint32_t stable = 0u;
    light_status result = LIGHT_ERR_BUSY;
    std::string last_reason = "no_stable_observations";
    telemetry.emit("kv_startup_settle_started", 0,
        {{"capacity_tokens", kv_capacity.load()}, {"deadline_ms", 15000u},
         {"required_valid_observations", 2u}}, true);
    while (now_ns() < deadline && stable < 2u) {
      std::this_thread::sleep_for(std::chrono::seconds(1));
      if (now_ns() >= deadline) break;
      std::lock_guard<std::mutex> gpu_lock(gpu_memory_mutex);
      const light_status planned = sample_kv_plan(budget, decision, true);
      const uint32_t before = state.allocator.capacity_tokens;
      light_status resized = LIGHT_OK;
      ++kv_startup_settle_samples;
      if (planned != LIGHT_OK) {
        stable = 0u;
        last_reason = kv_action_name(decision.action);
      } else if (decision.target_tokens < before) {
        if (kv_config.initial_tokens) {
          result=LIGHT_ERR_NOMEM;last_reason="preallocated_pool_exceeds_settled_budget";break;
        }
        stable = 0u;
        resized = apply_startup_kv_capacity((uint32_t)decision.target_tokens);
        if (resized == LIGHT_OK) resized = light_executor_reset(&b1);
        if (resized == LIGHT_OK && hipDeviceSynchronize() != hipSuccess)
          resized = LIGHT_ERR_IO;
        last_reason = resized == LIGHT_OK ? "resized_waiting_for_budget" : "settle_resize_failed";
      } else if (decision.affordable_tokens >= before) {
        ++stable;
        last_reason = "current_capacity_affordable";
      } else {
        stable = 0u;
        last_reason = "current_capacity_not_affordable";
      }
      telemetry.emit("kv_startup_settle_observation", 0,
          {{"sample", kv_startup_settle_samples},
           {"budget", light_budget_json(budget)},
           {"previous_local_budget_bytes", previous_budget},
           {"local_budget_changed", previous_budget != budget.local_budget_bytes},
           {"capacity_before_tokens", before}, {"capacity_tokens", kv_capacity.load()},
           {"affordable_tokens", decision.affordable_tokens},
           {"consecutive_valid_observations", stable},
           {"plan_status", light_status_string(planned)},
           {"resize_status", light_status_string(resized)},
           {"reason", last_reason}, {"elapsed_ns", now_ns() - begin}}, true);
      previous_budget = budget.local_budget_bytes;
      if (resized != LIGHT_OK) { result = resized; break; }
    }
    kv_startup_settle_ns = now_ns() - begin;
    if (stable >= 2u && now_ns() <= deadline) result = LIGHT_OK;
    if (!kv_fatal)
      kv_reason = result == LIGHT_OK ? "startup_budget_settled"
          : "startup_budget_did_not_settle: " + last_reason;
    telemetry.emit("kv_startup_settle_completed", 0,
        {{"status", light_status_string(result)}, {"reason", kv_reason},
         {"duration_ns", kv_startup_settle_ns}, {"samples", kv_startup_settle_samples},
         {"capacity_tokens", kv_capacity.load()},
         {"consecutive_valid_observations", stable}}, true);
    std::fprintf(stderr, "light_kv_startup_settle status=%s reason=%s "
                 "duration_ns=%llu samples=%u tokens=%u\n",
                 light_status_string(result), kv_reason.c_str(),
                 (unsigned long long)kv_startup_settle_ns,
                 kv_startup_settle_samples, kv_capacity.load());
    publish_kv(budget, decision);
    return result;
  }
  light_status sample_kv_plan(light_gpu_budget &budget,
                             light_gpu_kv_decision &decision, bool startup) {
    // The adapter helper records failures too; the policy never guesses a GPU.
    (void)light_sample_gpu_budget(budget);
#ifdef _WIN32
    if (startup) {
      startup_adapter_memory.sample();
      if (!startup_adapter_memory.valid) return LIGHT_ERR_STATE;
      // DXGI reports this process's budget. Also bound replacement KV by
      // physical free memory across all processes on the same AMD adapter.
      budget.local_budget_bytes = std::min(budget.local_budget_bytes,
        budget.local_usage_bytes + startup_adapter_memory.free_bytes());
    }
#endif
    light_gpu_kv_policy policy = kv_config.policy;
    policy.growth_delay_ms = 0u;
    light_gpu_kv_state planning{};
    light_gpu_kv_input input{budget,
        light_runtime_kv_capacity_tokens(&model.runtime),
        startup ? kv_config.reserve_bytes : 0u,
        now_ns() / 1000000ull};
    const light_status st = light_gpu_kv_plan(&policy, &input, &planning, &decision);
    if (st == LIGHT_OK && decision.target_tokens >= policy.minimum_tokens) {
      // 4096 tokens = 256 MiB. Do not replace a multi-GiB allocation for small
      // DXGI usage jitter; round down without exceeding the safe target.
      const uint64_t granularity=kv_config.initial_tokens?policy.token_granularity:4096ull;
      decision.target_tokens = std::max<uint64_t>(policy.minimum_tokens,
          decision.target_tokens / granularity * granularity);
      decision.target_bytes = decision.target_tokens * policy.bytes_per_token;
      if (decision.target_tokens == input.current_tokens &&
          decision.action != LIGHT_GPU_KV_WAIT_GROWTH)
        decision.action = LIGHT_GPU_KV_KEEP;
    }
    return st;
  }
  void publish_kv(const light_gpu_budget &budget,
                  const light_gpu_kv_decision &decision) {
    kv_observed_budget = budget;
    kv_observed_decision = decision;
    json record{{"mode", kv_config.fixed_tokens ? "fixed_benchmark" : "startup_sized_static"},
        {"ready", kv_ready.load()}, {"fatal", kv_fatal.load()},
        {"frozen", kv_frozen.load()}, {"restart_requested", restart_requested.load()},
        {"native_capacity_frozen", bool(model.kv_capacity_frozen)},
        {"restart_needed", kv_pressure_since_ns != 0u},
        {"pressure_tolerance_tokens", KV_PRESSURE_TOLERANCE_TOKENS},
        {"pressure_since_ns", kv_pressure_since_ns},
        {"reason", kv_reason}, {"capacity_tokens", kv_capacity.load()},
        {"allocated_high_water_tokens", light_server_kv_high_water(&state)},
        {"minimum_tokens", kv_config.policy.minimum_tokens},
        {"maximum_tokens", kv_config.policy.maximum_tokens},
        {"headroom_bytes", kv_config.policy.headroom_bytes},
        {"reserve_bytes", kv_config.reserve_bytes},
        {"pending_fixed_bytes", kv_frozen ? 0u : kv_config.reserve_bytes},
        {"budget_enforcement", !kv_config.fixed_tokens},
        {"budget", light_budget_json(budget)},
        {"action", kv_frozen ? (restart_requested ? "restart_pending" :
                    (kv_ready ? "monitor_ready" : "monitor_pressure")) :
                    kv_action_name(decision.action)},
        {"budget_decision", kv_action_name(decision.action)},
        {"target_tokens", kv_frozen ? (uint64_t)kv_capacity.load() : decision.target_tokens},
        {"affordable_tokens", decision.affordable_tokens},
        {"available_kv_bytes", decision.available_kv_bytes},
        {"resize_attempts", kv_resize_attempts},
        {"resize_successes", kv_resize_successes},
        {"resize_failures", kv_resize_failures},
        {"last_resize_status", light_status_string(kv_last_resize_status)},
        {"last_resize_duration_ns", kv_last_resize_ns},
        {"startup_settle_duration_ns", kv_startup_settle_ns},
        {"startup_settle_samples", kv_startup_settle_samples},
        {"last_good_sample_ns", kv_last_good_sample_ns},
        {"unavailable_since_ns", kv_unavailable_since_ns},
        {"sample_ns", now_ns()}};
    {
      std::lock_guard<std::mutex> lock(kv_metrics_mutex);
      kv_metrics_cache = record;
    }
    telemetry.emit("kv_residency_sample", 0, std::move(record), true);
  }
  void latch_kv_failure(const char *reason) {
    kv_fatal = true;
    kv_ready = false;
    kv_inference_safe = false;
    kv_reason = reason;
    state.accepting = 0u;
  }
  light_status rebind_kv_executors() {
    // A rollback can move the old allocation. Never reuse bindings after any
    // startup resize attempt. Bindings remain unchanged throughout serving.
    light_executor_init(&b1);
    light_executor_init(&b2);
    light_executor_init(&b4);
    light_executor_init(&b8);
    if (model.kv_resize_failed || !model.loaded)
      return LIGHT_ERR_STATE;
    light_status st = light_executor_bind(&b1, &model, 1u);
    if (st == LIGHT_OK) st = light_executor_bind(&b2, &model, 2u);
    if (st == LIGHT_OK) st = light_executor_bind(&b4, &model, 4u);
    if (st == LIGHT_OK) st = light_executor_bind(&b8, &model, 8u);
    if (st == LIGHT_OK) {
      const bool profile_executor =
          environment_present("LIGHT_EXECUTOR_PROFILE");
      light_executor_profile_enable(&b1, profile_executor ? 1 : 0);
      light_executor_profile_enable(&b2, profile_executor ? 1 : 0);
      light_executor_profile_enable(&b4, profile_executor ? 1 : 0);
      light_executor_profile_enable(&b8, profile_executor ? 1 : 0);
    }
    return st;
  }
  light_status apply_startup_kv_capacity(uint32_t target) {
    if (kv_frozen) return LIGHT_ERR_STATE;
    light_status st = light_server_can_resize_kv(&state, target);
    if (st != LIGHT_OK) return st;
    const uint32_t old_capacity = state.allocator.capacity_tokens;
    const uint32_t preserve = light_server_kv_high_water(&state);
    const uint64_t begin = now_ns();
    ++kv_resize_attempts;
    st = light_native_model_resize_kv(&model, target, preserve);
    const light_status rebound = rebind_kv_executors();
    kv_last_resize_ns = now_ns() - begin;
    kv_last_resize_status = st;
    kv_capacity = light_runtime_kv_capacity_tokens(&model.runtime);
    if (rebound != LIGHT_OK || model.kv_resize_failed ||
        kv_capacity != (st == LIGHT_OK ? target : old_capacity)) {
      ++kv_resize_failures;
      latch_kv_failure("kv_resize_rollback_or_binding_failed");
      return LIGHT_ERR_STATE;
    }
    if (st != LIGHT_OK) {
      ++kv_resize_failures;
      return st;
    }
    st = light_server_resize_kv(&state, target);
    if (st != LIGHT_OK) {
      ++kv_resize_failures;
      latch_kv_failure("kv_logical_commit_failed");
      return st;
    }
    ++kv_resize_successes;
    return LIGHT_OK;
  }
  void reject_incoming_capacity() {
    std::deque<std::shared_ptr<job>> pending;
    {
      std::lock_guard<std::mutex> lock(mutex);
      pending.swap(incoming);
    }
    for (const auto &j : pending) fail(j, "gpu_capacity_unavailable");
  }
  void release_capacity_jobs(bool all) {
    // At the worker boundary all inference calls have returned. No sanitize or
    // reset is needed for abandoned sequences; each later admission clears its
    // own sequence. The frozen GPU allocation is never replaced here.
    for (uint32_t i = 0; i < state.request_count; ++i) {
      auto &r = state.requests[i];
      const auto status = r.descriptor.state;
      if (!all && status != LIGHT_REQUEST_WAITING) continue;
      auto j = find(r.descriptor.request_id);
      const bool terminal = status >= LIGHT_REQUEST_COMPLETED;
      if (terminal && (!j || j->reaped)) continue;
      if (!terminal) (void)light_server_cancel(&state, r.descriptor.request_id);
      const light_status reaped = light_server_reap_safe(
          &state, r.descriptor.request_id, now_ns());
      if (reaped != LIGHT_OK) latch_kv_failure("kv_request_release_failed");
      if (j) {
        j->reaped = reaped == LIGHT_OK;
        if (!j->done) fail(j, "gpu_capacity_unavailable");
      }
    }
    if (all) {
      state.active_width = state.active_lanes = 0u;
      prior_cohort.clear();
      reject_incoming_capacity();
    }
  }
  bool capacity_jobs_drained() {
    if (light_server_kv_high_water(&state)) return false;
    for (uint32_t i = 0; i < state.request_count; ++i)
      if (state.requests[i].descriptor.state < LIGHT_REQUEST_COMPLETED)
        return false;
    std::lock_guard<std::mutex> lock(mutex);
    if (!incoming.empty()) return false;
    for (const auto &entry : jobs)
      if (!entry.second->done || !entry.second->reaped) return false;
    return true;
  }
  void check_capacity_restart() {
    if (kv_pressure_since_ns && state.shared_tokens) refresh_shared_prefix();
    if (restart_requested || !kv_pressure_since_ns ||
        now_ns() - kv_pressure_since_ns < 6000000000ull ||
        (kv_unavailable_since_ns &&
         now_ns() - kv_unavailable_since_ns < 10000000000ull) ||
        !capacity_jobs_drained()) return;
    kv_ready = false;
    kv_inference_safe = false;
    state.accepting = 0u;
    kv_reason = "restart_required: " + kv_reason;
    restart_requested = true;
    telemetry.emit("kv_controlled_restart_requested", 0,
        {{"reason", kv_reason}, {"capacity_tokens", kv_capacity.load()},
         {"pressure_duration_ns", now_ns() - kv_pressure_since_ns},
         {"jobs_drained", true}, {"exit_code", 75}}, true);
    publish_kv(kv_observed_budget, kv_observed_decision);
  }
  void pause_capacity(bool drain_live) {
    kv_ready = false;
    kv_inference_safe = drain_live && !kv_fatal;
    state.accepting = 0u;
    if (!kv_pressure_since_ns) kv_pressure_since_ns = now_ns();
    reject_incoming_capacity();
    // Waiting jobs cannot run while admissions are closed. Active jobs keep
    // their suballocations until completion or explicit failure/reaping.
    release_capacity_jobs(false);
  }
  void unavailable_capacity(uint64_t now) {
    pause_capacity(false);
    if (!kv_unavailable_since_ns) kv_unavailable_since_ns = now;
    if (now - kv_unavailable_since_ns >= 10000000000ull)
      release_capacity_jobs(true);
  }
  void poll_kv_capacity() {
    if (restart_requested) return;
    if (kv_fatal) {
      pause_capacity(false);
      release_capacity_jobs(true);
      check_capacity_restart();
      return;
    }
    const uint64_t now = now_ns();
    if (kv_last_poll_ns && now - kv_last_poll_ns < 2000000000ull) return;
    // Serving samples only query driver-owned memory accounting. They neither
    // allocate memory nor inspect the vision allocator. Do not serialize them
    // with image encoding: consecutive encodes can starve a try-lock monitor
    // and turn healthy memory into spurious capacity rejections. The state
    // mutex still protects the fixed KV plan and its admission decisions.
    // Actual query errors and insufficient budgets retain their fail-closed
    // handling below, including the grace period and controlled restart.
    struct poll_completed {
      uint64_t &timestamp;
      ~poll_completed() { timestamp = now_ns(); }
    } completed{kv_last_poll_ns};
    light_gpu_budget budget{};
    light_gpu_kv_decision decision{};
    if (kv_config.fixed_tokens) {
      if (light_sample_gpu_budget(budget) == LIGHT_OK) kv_last_good_sample_ns = now_ns();
      decision.target_tokens = state.allocator.capacity_tokens;
      publish_kv(budget, decision);
      return;
    }
    const light_status planned = sample_kv_plan(budget, decision, false);
    const uint64_t capacity_tokens = state.allocator.capacity_tokens;
    const uint64_t pressure_deficit = capacity_tokens > decision.affordable_tokens
        ? capacity_tokens - decision.affordable_tokens : 0u;
    const bool pressure_within_tolerance = planned == LIGHT_OK &&
        pressure_deficit <= KV_PRESSURE_TOLERANCE_TOKENS;
    if (pressure_within_tolerance) {
      kv_last_good_sample_ns = now_ns();
      kv_unavailable_since_ns = kv_pressure_since_ns = 0u;
      kv_ready = kv_inference_safe = true;
      state.accepting = 1u;
      if (pressure_deficit) {
        decision.action = LIGHT_GPU_KV_KEEP;
        decision.target_tokens = capacity_tokens;
        decision.target_bytes = (uint64_t)capacity_tokens * kv_config.policy.bytes_per_token;
        kv_reason = "ready_static_capacity_pressure_tolerated";
      } else {
        kv_reason = "ready_static_capacity";
      }
    } else if (planned == LIGHT_OK) {
      // The floor remains affordable. Keep the frozen allocation intact while
      // existing inference drains, then restart to select a new startup pool.
      kv_last_good_sample_ns = now_ns();
      kv_unavailable_since_ns = 0u;
      kv_reason = "static_capacity_pressure_draining";
      pause_capacity(true);
    } else if (decision.action == LIGHT_GPU_KV_MINIMUM_UNAVAILABLE) {
      kv_last_good_sample_ns = now_ns();
      kv_unavailable_since_ns = 0u;
      kv_reason = "static_capacity_minimum_unavailable";
      pause_capacity(false);
      release_capacity_jobs(true);
    } else {
      kv_reason = "static_capacity_budget_unavailable";
      unavailable_capacity(now);
    }
    publish_kv(budget, decision);
  }
  light_executor *executor(uint32_t width) {
    return width == 1u ? &b1 : (width == 2u ? &b2 : (width == 4u ? &b4 : &b8));
  }
public:
  json executor_profiles() const {
    static const char *names[] = {"embed", "norm", "position",
      "delta_projection", "delta_conv", "delta_controls", "delta_scan",
      "delta_norm_gate", "attn_qkv", "kv_store", "attention",
      "attn_output", "ffn_gate", "ffn_up", "ffn_activation", "ffn_down",
      "output", "residual", "other"};
    json result = json::object();
    const light_executor *executors[] = {&b1, &b2, &b4, &b8};
    for (const light_executor *e : executors) {
      if (!e->profile_enabled)
        continue;
      json groups = json::object();
      for (uint32_t i = 0; i < LIGHT_EXEC_PROFILE_GROUP_COUNT; ++i)
        groups[names[i]] = {{"gpu_ms", e->profile.gpu_ms[i]},
                            {"kernel_launches", e->profile.kernel_launches[i]}};
      result[std::to_string(e->batch)] =
          {{"groups", groups},
           {"cpu_dispatch_ms", e->profile.cpu_dispatch_ms},
           {"synchronization_ms", e->profile.synchronization_ms}};
    }
    return result;
  }
private:
  void record_inference_failure() {
    last_inference_failure_ns = now_ns();
    ++consecutive_inference_failures;
  }
  void record_inference_success() {
    ++inference_successes;
    consecutive_inference_failures = 0u;
  }
  light_status sanitize(const light_server_request &request) {
    const light_executor_sequence sequence{
        request.descriptor.request_id, request.descriptor.kv_base,
        request.descriptor.reserved_tokens, request.descriptor.context_tokens,
        request.recurrent_slot, 1u, request.descriptor.context_tokens,
        state.shared_base, request.shared_tokens};
    return light_executor_clear_sequence_state(&b1, &sequence);
  }
  bool sample_for(job &j, const float *logits, uint32_t count,
                  uint32_t &token, const light_topk_entry *ranked = nullptr) {
    const uint64_t begin = now_ns();
    const bool ok = sample(logits, count, j, token, ranked);
    sampling_ns += now_ns() - begin;
    ++sampling_calls;
    if (!ok)
      ++sampling_failures;
    return ok;
  }
  void fail(const std::shared_ptr<job> &j, const char *message) {
    release_spec(j->id);
    j->discard_snapshot();
    const bool cancelled = std::strcmp(message, "cancelled") == 0 ||
                           std::strcmp(message, "server_shutdown") == 0;
    telemetry.emit("terminal_state_reached", j->id,
                   {{"state", cancelled ? "cancelled" : "failed"},
                    {"error", message}, {"cancellation_cause", cancelled ? message : ""},
                    {"generated_token_ids", j->generated}, {"response_text", j->text}}, true);
    std::lock_guard<std::mutex> lock(j->mutex);
    j->error = message;
    j->done = true;
    j->changed.notify_all();
  }
  void drain() {
    std::deque<std::shared_ptr<job>> next;
    {
      std::lock_guard<std::mutex> lock(mutex);
      next.swap(incoming);
    }
    for (auto &j : next) {
      uint64_t id = 0;
      light_status s = j->elastic_output
          ? light_server_submit_elastic(&state, (uint32_t)j->prompt.size(), j->maximum, j->sampling, now_ns(), &id)
          : light_server_submit_budget(
          &state, (uint32_t)j->prompt.size(), j->maximum, j->budget,
          j->sampling, now_ns(), &id);
      if (s != LIGHT_OK) {
        fail(j, light_status_string(s));
        continue;
      }
      light_server_set_priority(&state, id, j->priority);
      const light_server_request *submitted = light_server_find(&state, id);
      json pages = json::array();
      for (size_t end = 512u; end < j->prompt.size() + 512u; end += 512u) {
        const size_t actual = std::min(end, j->prompt.size());
        uint64_t h1 = 1469598103934665603ull, h2 = 1099511628211ull;
        for (size_t k = 0; k < actual; ++k) {
          h1 = (h1 ^ j->prompt[k]) * 1099511628211ull;
          h2 = (h2 + j->prompt[k] + 0x9e3779b97f4a7c15ull) * 14029467366897019727ull;
        }
        pages.push_back({{"end_token", actual}, {"index_hash", {h1, h2}},
                         {"sha256", sha256_tokens(j->prompt, actual)},
                         {"verification", {{"source", "data.token_ids"}, {"begin", 0}, {"end", actual}}},
                         {"safe_to_reuse", j->embedding_mask.empty()}});
        if (actual == j->prompt.size()) break;
      }
      json evidence = j->evidence;
      evidence["priority"] = j->priority;
      evidence["token_ids"] = j->prompt;
      evidence["prompt_tokens"] = j->prompt.size();
      evidence["prefix_boundaries"] = std::move(pages);
      evidence["requested_context_tokens"] = submitted ? submitted->descriptor.requested_tokens : 0u;
      evidence["rounded_reservation_tokens"] = submitted ? submitted->descriptor.reserved_tokens : 0u;
      evidence["text_positions"] = j->text_positions;
      evidence["visual_positions"] = j->visual_positions;
      evidence["image_count"] = j->image_count;
      telemetry.emit("submitted_to_scheduler", id, std::move(evidence), true);
      std::fprintf(stderr,
                   "light_request event=submitted id=%llu prompt=%zu max=%u "
                   "requested=%u reserved=%u\n",
                   (unsigned long long)id, j->prompt.size(), j->maximum,
                   submitted ? submitted->descriptor.requested_tokens : 0u,
                   submitted ? submitted->descriptor.reserved_tokens : 0u);
      {
        std::lock_guard<std::mutex> job_lock(j->mutex);
        j->id = id;
        j->submitted = true;
      }
      {
        std::lock_guard<std::mutex> lock(mutex);
        while (jobs.size() >= LIGHT_SERVER_MAX_REQUESTS) {
          auto expired = job_order.end();
          for (auto it = job_order.begin(); it != job_order.end(); ++it) {
            auto found = jobs.find(*it);
            if (found == jobs.end()) {
              expired = it;
              break;
            }
            std::lock_guard<std::mutex> job_lock(found->second->mutex);
            if (found->second->done) {
              jobs.erase(found);
              expired = it;
              break;
            }
          }
          if (expired == job_order.end())
            break;
          job_order.erase(expired);
        }
        jobs.emplace(id, j);
        job_order.push_back(id);
      }
      j->changed.notify_all();
    }
  }
  void cancel_safe() {
    std::vector<std::shared_ptr<job>> snapshot;
    {
      std::lock_guard<std::mutex> lock(mutex);
      for (auto &p : jobs)
        snapshot.push_back(p.second);
    }
    for (auto &j : snapshot)
      if (j->cancel && !j->done) {
        const light_server_request *r = light_server_find(&state, j->id);
        if (!r || r->descriptor.state == LIGHT_REQUEST_CANCELLED)
          continue;
        telemetry.emit("cancellation_observed", j->id,
                       {{"state", r ? state_name(r->descriptor.state) : "unknown"}}, true);
        (void)light_server_cancel(&state, j->id);
        if (r->descriptor.state != LIGHT_REQUEST_WAITING)
          (void)sanitize(*r);
        light_status s = light_server_reap_safe(&state, j->id, now_ns());
        if (s == LIGHT_OK) {
          j->reaped = true;
          fail(j, "cancelled");
          telemetry.emit("resources_released", j->id, {{"cause", "cancellation"}}, true);
        }
      }
  }
  bool transfer_snapshot(job &j, const light_server_request &r, bool restore) {
    light_runtime_row_state_slice row{};
    if (light_runtime_bind_row_state(&model.runtime, r.recurrent_slot, &row) != LIGHT_OK ||
        hipDeviceSynchronize() != hipSuccess) return false;
    if (!restore) {
      j.discard_snapshot();
      if (draft && dflash_enabled && owns_spec(j.id) &&
          !environment_present("LIGHT_DISABLE_DFLASH_PAUSE_CACHE")) {
        if (select_spec_request(j.id) != LIGHT_OK) return false;
        if (light_dflash_position(draft) + 1u != r.descriptor.context_tokens)
          return false;
        j.snapshot_draft_position = light_dflash_position(draft);
      }
      std::error_code ec;
      const auto directory = std::filesystem::temp_directory_path(ec);
      if (ec) return false;
      j.snapshot_path = directory /
        ("light-context-" + std::to_string(now_ns()) + "-" + std::to_string(j.id) + ".bin");
    }
    std::fstream file(j.snapshot_path, std::ios::binary |
      (restore ? std::ios::in : std::ios::out | std::ios::trunc));
    if (!file) return false;
    std::vector<unsigned char> buffer(8u * 1024u * 1024u);
    auto transfer = [&](void *device, uint64_t bytes) {
      for (uint64_t at = 0u; at < bytes; at += buffer.size()) {
        const size_t count = (size_t)std::min<uint64_t>(buffer.size(), bytes - at);
        auto *address = static_cast<unsigned char *>(device) + at;
        if (restore) {
          if (!file.read(reinterpret_cast<char *>(buffer.data()), count) ||
              hipMemcpy(address, buffer.data(), count, hipMemcpyHostToDevice) != hipSuccess) return false;
        } else if (hipMemcpy(buffer.data(), address, count, hipMemcpyDeviceToHost) != hipSuccess ||
                   !file.write(reinterpret_cast<char *>(buffer.data()), count)) return false;
      }
      return true;
    };
    auto *kv = static_cast<unsigned char *>(model.runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address) +
      uint64_t(r.descriptor.kv_base) * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN;
    // Each attention layer stores K/V by head, with reserved_tokens as
    // the head stride. Used tokens are a prefix of every head, not a
    // single prefix of the request allocation.
    bool ok = transfer(row.address, row.bytes);
    constexpr uint64_t head_token_bytes = 256u * sizeof(uint16_t);
    constexpr uint64_t heads = LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN / head_token_bytes;
    const uint32_t shared = r.shared_tokens;
    const uint64_t stride = uint64_t(r.descriptor.reserved_tokens - shared) * head_token_bytes;
    if (r.descriptor.context_tokens < shared || (restore && shared)) return false;
    const uint64_t used = uint64_t(r.descriptor.context_tokens - shared) * head_token_bytes;
    const uint64_t prefix_bytes = uint64_t(shared) * head_token_bytes;
    auto *prefix = static_cast<unsigned char *>(model.runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address) +
        uint64_t(state.shared_base) * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN;
    for (uint64_t head = 0; ok && head < heads; ++head) {
      if (shared) ok = transfer(prefix + head * prefix_bytes, prefix_bytes);
      if (ok) ok = transfer(kv + head * stride, used);
    }
    if (ok && j.snapshot_draft_position && (!restore || dflash_enabled)) {
      ok = select_spec_request(j.id, restore) == LIGHT_OK &&
           j.snapshot_draft_position + 1u == r.descriptor.context_tokens &&
           light_dflash_transfer_cache(draft, file, restore,
                                        j.snapshot_draft_position) == LIGHT_OK;
    }
    file.flush();
    return ok && bool(file);
  }
  bool pause_decode(uint64_t victim, uint64_t beneficiary, const char *policy) {
    const auto *r = light_server_find(&state, victim);
    auto j = find(victim);
    if (!r || !j) return false;
    if (!transfer_snapshot(*j, *r, false)) {
      j->discard_snapshot();
      telemetry.emit("context_pause_deferred", victim, {{"reason", "snapshot_write_failed"}}, true);
      return false;
    }
    if (sanitize(*r) != LIGHT_OK ||
        light_server_pause_safe(&state, victim, now_ns()) != LIGHT_OK) {
      latch_kv_failure("kv_eviction_release_failed");
      return false;
    }
    release_spec(victim);
    telemetry.emit("context_paused", victim, {{"waiting_request_id", beneficiary},
                   {"priority", r->priority}, {"waiting_priority", light_server_find(&state, beneficiary)->priority},
                   {"policy", policy}, {"dflash_saved", j->snapshot_draft_position != 0}}, true);
    ++context_pauses;
    return true;
  }
  void admit() {
    bool compacted = false, allow_pause = true;
    uint64_t continuing_id = 0;
    for (;;) {
      light_server_metrics before{};
      const uint64_t admission_now = now_ns();
      const uint64_t admission_interval = last_admission_attempt_ns && admission_now >= last_admission_attempt_ns
                                              ? admission_now - last_admission_attempt_ns : 0u;
      last_admission_attempt_ns = admission_now;
      (void)light_server_metrics_get(&state, admission_now, &before);
      if (!before.runnable_queue_depth) {
        active_admission_blocker.clear(); active_blocker_request = 0;
        return;
      }
      const uint32_t lane_limit = dflash_enabled ? spec_lanes : LIGHT_MAX_ROWS;
      uint64_t victim = 0;
      const uint64_t selected = light_server_plan_admission(&state, lane_limit, allow_pause, !compacted, &victim, continuing_id);
      if (continuing_id && !selected) {
        continuing_id = 0;
        continue;
      }
      const uint64_t head_id = before.queue_entries[0].request_id;
      const auto &candidate = *light_server_find(&state, selected ? selected : head_id);
      if (victim) {
        if (!pause_decode(victim, selected, "higher_priority")) {
          if (kv_fatal) return;
          continuing_id = 0;
          allow_pause = false;
          continue;
        }
        continuing_id = selected;
        refresh_shared_prefix();
        update_dflash_policy();
        continue;
      }
      if (draining_prefix) {
        bool urgent = false;
        for (uint32_t i = 0; i < state.request_count; ++i) {
          const auto &r = state.requests[i];
          if (r.shared_tokens && r.descriptor.state >= LIGHT_REQUEST_ADMITTED &&
              r.descriptor.state <= LIGHT_REQUEST_DECODING && r.priority < candidate.priority)
            urgent = true;
        }
        if (!urgent) return;
      }
      // Each speculative request needs one resident draft cache.
      if (light::dflash_admission_blocked(dflash_mode.load(), dflash_enabled.load(),
                                         draft != nullptr, before.admitted_count, spec_lanes)) return;
      if (!active_admission_blocker.empty() && admission_interval) {
        admission_blocker_ns[blocker_index(active_admission_blocker)] += admission_interval;
        telemetry.emit("admission_blocker_duration", active_blocker_request,
                       {{"blocker", active_admission_blocker},
                        {"duration_ns", admission_interval}});
      }
      json queue_ids = json::array(), queue_detail = json::array(), allocations = json::array(), free_regions = json::array();
      uint32_t order[LIGHT_SERVER_MAX_REQUESTS];
      const auto count = light_server_waiting_order(&state, order);
      for (uint32_t i = 0; i < count; ++i) {
        const auto &candidate = state.requests[order[i]];
        const uint32_t physical = candidate.descriptor.reserved_tokens - candidate.shared_tokens;
        queue_ids.push_back(candidate.descriptor.request_id);
        queue_detail.push_back({{"request_id", candidate.descriptor.request_id},
                                  {"priority", candidate.priority}, {"prompt_tokens", candidate.prompt_tokens},
                                  {"output_tokens", candidate.descriptor.max_generated_tokens},
                                  {"requested_context_tokens", candidate.descriptor.requested_tokens},
                                  {"rounded_reservation_tokens", candidate.descriptor.reserved_tokens},
                                  {"private_reservation_tokens", physical}, {"shared_prefix_tokens", candidate.shared_tokens},
                                  {"bypass_count", candidate.bypass_count},
                                  {"fits_total_free", physical <= before.kv_free_tokens},
                                  {"fits_largest_span", physical <= before.kv_largest_free_tokens}});
      }
      for (uint32_t i = 0; i < state.request_count; ++i) {
        const auto &candidate = state.requests[i];
        const uint32_t physical = candidate.descriptor.reserved_tokens - candidate.shared_tokens;
        if (candidate.descriptor.state >= LIGHT_REQUEST_ADMITTED &&
                   candidate.descriptor.state <= LIGHT_REQUEST_DECODING)
          allocations.push_back({{"request_id", candidate.descriptor.request_id},
                                 {"base", candidate.descriptor.kv_base},
                                 {"tokens", physical}});
      }
      if (state.shared_tokens)
        allocations.push_back({{"shared_prefix", true}, {"base", state.shared_base}, {"tokens", state.shared_tokens}});
      for (uint32_t i = 0; i < state.allocator.free_count; ++i)
        free_regions.push_back({{"base", state.allocator.free_ranges[i].base},
                                {"tokens", state.allocator.free_ranges[i].tokens}});
      telemetry.emit("admission_attempted", head_id,
        {{"admitted_count", before.admitted_count}, {"lane_cap", lane_limit},
         {"free_lane_slots", lane_limit - std::min(lane_limit, before.admitted_count)}, {"queue_depth", before.queue_depth},
         {"queue_order", queue_ids},
         {"queue", queue_detail},
         {"kv_total_tokens", before.kv_total_tokens}, {"kv_free_tokens", before.kv_free_tokens},
         {"kv_largest_free_tokens", before.kv_largest_free_tokens},
         {"fragmented_free_tokens", before.kv_free_tokens - before.kv_largest_free_tokens},
         {"allocated_regions", allocations}, {"free_regions", free_regions}});
      telemetry.emit("kv_allocation_attempted", selected ? selected : head_id,
                     {{"free_tokens", before.kv_free_tokens},
                      {"largest_free_tokens", before.kv_largest_free_tokens}});
      const uint64_t id = selected;
      light_status admitted = id ? light_server_admit_request(&state, now_ns(), id) : LIGHT_ERR_BUSY;
      if (admitted != LIGHT_OK) {
        const uint32_t free = light_context_free_tokens(&state.allocator),
                       largest = light_context_largest_free(&state.allocator);
        const uint32_t waiting_reservation = candidate.descriptor.reserved_tokens - candidate.shared_tokens;
        std::string blocker = !before.free_lane_slots ? "lane_cap" :
          (before.cancelling_queue_depth ? "cancellation_cleanup" :
           (waiting_reservation > free ? "total_kv_capacity" :
            (waiting_reservation > largest ? "contiguous_span_fragmentation" : "scheduler_delay")));
        const uint32_t blocker_slot = blocker_index(blocker);
        ++admission_blocker_count[blocker_slot];
        active_admission_blocker = blocker; active_blocker_request = head_id;
        telemetry.emit("admission_deferred", head_id,
            {{"blocker", blocker}, {"reservation_tokens", waiting_reservation},
             {"duration_ns", 0u},
             {"fits_total_free", waiting_reservation <= free},
             {"fits_largest_span", waiting_reservation <= largest},
             {"blocked_by", {{"lane_cap", blocker == "lane_cap"},
               {"total_kv_capacity", blocker == "total_kv_capacity"},
               {"contiguous_span_fragmentation", blocker == "contiguous_span_fragmentation"},
               {"head_of_line_policy", blocker == "head_of_line_policy"},
               {"bypass_limit", blocker == "bypass_limit"},
               {"prefill_concurrency_policy", blocker == "prefill_concurrency_policy"},
               {"scheduler_delay", blocker == "scheduler_delay"},
               {"cancellation_cleanup", blocker == "cancellation_cleanup"},
               {"compaction", blocker == "compaction"}}}});
        if (id && !state.shared_tokens && !compacted && waiting_reservation > largest &&
            waiting_reservation <= free) {
          light_request_descriptor descriptors[LIGHT_SERVER_MAX_REQUESTS]{};
          for (uint32_t i = 0; i < state.request_count; ++i)
            descriptors[i] = state.requests[i].descriptor;
          light_compaction_move planned[LIGHT_SERVER_MAX_REQUESTS]{};
          uint32_t planned_count = 0u; uint64_t planned_tokens = 0u;
          json plan = json::array();
          if (light_context_plan_compaction_for(
                  &state.allocator, descriptors, state.request_count,
                  waiting_reservation, planned, LIGHT_SERVER_MAX_REQUESTS,
                  &planned_count, &planned_tokens) == LIGHT_OK)
            for (uint32_t i = 0; i < planned_count; ++i)
              plan.push_back({{"request_id", planned[i].request_id},
                              {"old_base", planned[i].old_base},
                              {"new_base", planned[i].new_base},
                              {"tokens", planned[i].reserved_tokens}});
          const uint64_t compact_begin = now_ns();
          std::vector<uint64_t> compact_stalled;
          for (uint32_t i = 0; i < state.request_count; ++i)
            if (state.requests[i].descriptor.state == LIGHT_REQUEST_DECODING &&
                !state.requests[i].cancellation_pending)
              compact_stalled.push_back(state.requests[i].descriptor.request_id);
          telemetry.emit("compaction_started", head_id,
                         {{"required_contiguous_tokens", waiting_reservation},
                          {"plan", plan}, {"tokens_to_move", planned_tokens}});
          light_gpu_compactor mover{
              model.runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address,
              model.runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION]
                  .address,
              16ull * 1024ull * 1024ull, nullptr,
              state.allocator.capacity_tokens};
          const light_status compact_status = light_server_compact_for(
              &state, waiting_reservation, light_gpu_move_context, &mover, 0u);
          telemetry.emit("compaction_completed", head_id,
                         {{"status", light_status_string(compact_status)},
                          {"duration_ns", now_ns() - compact_begin},
                          {"tokens_moved", planned_tokens},
                          {"bytes_moved", planned_tokens * 544ull}}, true);
          for (uint64_t stalled_id : compact_stalled) {
            const uint64_t stalled_ns = now_ns() - compact_begin;
            ++decode_stall_count[stall_index("compaction")];
            decode_stall_ns[stall_index("compaction")] += stalled_ns;
            telemetry.emit("decode_ready_stall", stalled_id,
                           {{"reason", "compaction"}, {"duration_ns", stalled_ns}});
          }
          compacted = true;
          continue;
        }
        break;
      }
      continuing_id = 0;
      auto j = find(id);
      const light_server_request *r = light_server_find(&state, id);
      if (!j || !r)
        continue;
      telemetry.emit("admission_accepted", id,
        {{"kv_base_token", r->descriptor.kv_base},
         {"reserved_tokens", r->descriptor.reserved_tokens},
         {"recurrent_slot", r->recurrent_slot}}, true);
      if (id == active_blocker_request) {
        active_admission_blocker.clear(); active_blocker_request = 0u;
      }
      telemetry.emit("kv_allocation_completed", id,
                     {{"status", "ok"}, {"kv_base_token", r->descriptor.kv_base},
                      {"reserved_tokens", r->descriptor.reserved_tokens}}, true);
      telemetry.emit("prefill_queued", id);
      light_runtime_row_state_slice slice{};
      if (!j->snapshot_path.empty() && r->descriptor.generated_tokens) {
        if (!transfer_snapshot(*j, *r, true)) {
          latch_kv_failure("kv_snapshot_restore_failed");
          return;
        }
        const bool restored_draft = dflash_enabled && j->snapshot_draft_position;
        // transfer_snapshot assigned a resident draft cache when restored.
        j->discard_snapshot();
        (void)light_server_set_state(&state, id, LIGHT_REQUEST_PREFILLING, now_ns());
        (void)light_server_set_state(&state, id, LIGHT_REQUEST_DECODING, now_ns());
        telemetry.emit("context_resumed", id, {{"generated_tokens", r->descriptor.generated_tokens},
                        {"dflash_restored", restored_draft}}, true);
        ++context_resumes;
        continue;
      }
      if (light_runtime_bind_row_state(&model.runtime, r->recurrent_slot,
                                       &slice) != LIGHT_OK ||
          hipMemset(slice.address, 0, (size_t)slice.bytes) != hipSuccess) {
        fail(j, "state_reset_failed");
        (void)light_server_set_state(&state, id, LIGHT_REQUEST_PREFILLING,
                                     now_ns());
        (void)light_server_set_state(&state, id, LIGHT_REQUEST_DECODING,
                                     now_ns());
        (void)light_server_set_state(&state, id, LIGHT_REQUEST_FAILED,
                                     now_ns());
        (void)light_server_reap_safe(&state, id, now_ns());
        j->reaped = true;
      }
    }
  }
  struct prefill_copy {
    std::shared_ptr<const std::vector<float>> logits;
    light_status status = LIGHT_OK;
    uint64_t duration_ns = 0;
  };
  using prefill_copies = std::array<prefill_copy, LIGHT_MAX_ROWS>;

  void copy_matching_prefills(uint32_t leader, const job &j, const std::vector<float> &logits,
                              prefill_copies &copies) {
    const auto &source = state.requests[leader];
    std::shared_ptr<const std::vector<float>> scores;
    light::prefill::private_state src;
    for (uint32_t i = leader + 1; i < state.request_count; ++i) {
      const auto &peer = state.requests[i];
      if (peer.descriptor.state != LIGHT_REQUEST_ADMITTED || peer.shared_tokens ||
          peer.cancellation_pending) continue;
      auto &copy = copies[peer.recurrent_slot];
      if (copy.logits) continue;
      auto target = find(peer.descriptor.request_id);
      if (!target || target->cancel || target->image_count || !target->embedding_mask.empty() ||
          target->prompt != j.prompt) continue;
      if (!scores) {
        if (src.bind(model.runtime, source) != LIGHT_OK) return;
        scores = std::make_shared<const std::vector<float>>(logits);
      }
      const uint64_t begin = now_ns();
      light::prefill::private_state dst;
      copy.status = dst.bind(model.runtime, peer);
      if (copy.status == LIGHT_OK)
        copy.status = light::prefill::copy(src, dst, (uint32_t)j.prompt.size());
      if (copy.status == LIGHT_OK) copy.logits = scores;
      copy.duration_ns += now_ns() - begin;
    }
  }
  void prefill() {
    uint32_t ready = 0u;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t i = 0; i < state.request_count; ++i)
      if (state.requests[i].descriptor.state == LIGHT_REQUEST_ADMITTED) {
        ++ready;
        oldest = std::min(oldest, state.requests[i].admitted_ns);
      }
    if (!ready) return;
    const uint64_t now = now_ns();
    if (ready < LIGHT_MAX_ROWS && now >= oldest &&
        now - oldest < state.config.scheduler.batching_delay_ns) {
      for (uint32_t i = 0; i < state.request_count; ++i)
        if (state.requests[i].descriptor.state == LIGHT_REQUEST_ADMITTED)
          telemetry.emit("prefill_queue_stall", state.requests[i].descriptor.request_id,
                         {{"reason", "prefill_concurrency_policy"},
                          {"duration_ns", last_decode_decision_ns ? now - last_decode_decision_ns : 0u}});
      return;
    }
    uint64_t wave_tokens = 0u;
    for (uint32_t i = 0; i < state.request_count; ++i)
      if (state.requests[i].descriptor.state == LIGHT_REQUEST_ADMITTED) {
        auto j = find(state.requests[i].descriptor.request_id);
        if (j)
          wave_tokens += j->prompt.size();
      }
    if (wave_tokens) {
      worker_phase = 1u;
      prefill_wave_tokens = wave_tokens;
      prefill_completed_tokens = 0u;
    }
    // Only logits survive the leader's completion. Each follower already owns
    // its device copy, including when the leader stops at its first token.
    prefill_copies copies{};
    for (uint32_t i = 0; i < state.request_count; i++) {
      light_server_request &r = state.requests[i];
      if (r.descriptor.state != LIGHT_REQUEST_ADMITTED)
        continue;
      auto j = find(r.descriptor.request_id);
      if (!j)
        continue;
      if (light_server_set_state(&state, j->id, LIGHT_REQUEST_PREFILLING,
                                 now_ns()) != LIGHT_OK) {
        fail(j, "prefill_state_failed");
        continue;
      }
      // A long forward pass can span many public metric polls. Publish admission
      // and the current allocator state before entering the executor.
      {
        std::lock_guard<std::mutex> lock(metrics_mutex);
        (void)light_server_metrics_get(&state, now_ns(), &metrics_cache);
      }
      telemetry.emit("prefill_chunk_started", j->id,
                     {{"chunk_index", 0}, {"tokens", j->prompt.size()}});
      light_executor_sequence seq{
          j->id, r.descriptor.kv_base, r.descriptor.reserved_tokens,
          0u,    r.recurrent_slot,     1u, 0u, state.shared_base, r.shared_tokens};
      const auto &copy = copies[r.recurrent_slot];
      if (copy.logits) seq.context_tokens = (uint32_t)j->prompt.size();
      light_status s = light_executor_bind_sequences(&b1, &seq, 1u);
      std::vector<float> logits = copy.logits ? *copy.logits : std::vector<float>(248320u);
      // A failed device copy can leave partial state. Reset before recomputing.
      if (s == LIGHT_OK && copy.status != LIGHT_OK) s = sanitize(r);
      const uint64_t prefill_begin = now_ns();
      std::vector<uint64_t> stalled_decode;
      for (uint32_t k = 0; k < state.request_count; ++k)
        if (state.requests[k].descriptor.state == LIGHT_REQUEST_DECODING &&
            !state.requests[k].cancellation_pending)
          stalled_decode.push_back(state.requests[k].descriptor.request_id);
      release_spec(j->id);
      const bool independent_text = !dflash_enabled && !r.shared_tokens && !j->image_count &&
                                    j->embedding_mask.empty();
      const bool speculative = dflash_enabled && j->embedding_mask.empty();
      if (s == LIGHT_OK && copy.logits) {
        j->reused_prompt_tokens = seq.context_tokens;
        ++prefill_clones;
        cloned_tokens += seq.context_tokens;
        b1.prefill_logical_rows = b1.prefill_physical_rows = 0;
      } else if (s == LIGHT_OK && speculative)
        s = speculative_prefill(*j, logits);
      else if (s == LIGHT_OK && !j->embedding_mask.empty())
        s = light_executor_forward_mixed(
            &b1, j->prompt.data(), j->input_embeddings.data(),
            j->embedding_mask.data(), j->positions.data(),
            (uint32_t)j->prompt.size(), j->next_position, logits.data(),
            (uint32_t)logits.size());
      else if (s == LIGHT_OK)
        s = light_executor_forward(&b1, j->prompt.data(),
                                   (uint32_t)j->prompt.size(), logits.data(),
                                   (uint32_t)logits.size());
      if (!j->embedding_mask.empty())
        j->multimodal_prefill_ns = now_ns() - prefill_begin;
      multimodal_prefill_ns += j->multimodal_prefill_ns;
      j->input_embeddings.clear();
      j->input_embeddings.shrink_to_fit();
      j->embedding_mask.clear();
      j->embedding_mask.shrink_to_fit();
      j->positions.clear();
      j->positions.shrink_to_fit();
      if (s != LIGHT_OK) {
        ++prefill_failures;
        record_inference_failure();
        std::fprintf(stderr,
                     "light_request event=prefill_failed id=%llu slot=%u "
                     "prompt=%zu status=%s\n",
                     (unsigned long long)j->id, r.recurrent_slot,
                     j->prompt.size(), light_status_string(s));
        fail(j, light_status_string(s));
        (void)sanitize(r);
        (void)light_server_set_state(&state, j->id, LIGHT_REQUEST_FAILED,
                                     now_ns());
        (void)light_server_reap_safe(&state, j->id, now_ns());
        j->reaped = true;
        continue;
      }
      if (!speculative && !copy.logits) prefill_evaluated_tokens += j->prompt.size();
      telemetry.emit("prefill_chunk_completed", j->id,
                     {{"chunk_index", 0}, {"tokens", j->prompt.size()},
                      {"reused_tokens", j->reused_prompt_tokens},
                      {"logical_rows", b1.prefill_logical_rows},
                      {"physical_rows", b1.prefill_physical_rows},
                      {"duration_ns", copy.duration_ns + now_ns() - prefill_begin}});
      for (uint64_t stalled_id : stalled_decode)
      {
        ++decode_stall_count[stall_index("prefill")];
        decode_stall_ns[stall_index("prefill")] += now_ns() - prefill_begin;
        telemetry.emit("decode_ready_stall", stalled_id,
                       {{"reason", "prefill"}, {"duration_ns", now_ns() - prefill_begin}});
      }
      prefill_completed_tokens += j->prompt.size();
      uint32_t token = 0u;
      const uint64_t sample_begin = now_ns();
      bool sampled = sample_for(*j, logits.data(), (uint32_t)logits.size(), token);
      const bool share = sampled && clone_prefill && ready > 1 && independent_text && !copy.logits;
      if (!sampled) {
        release_spec(j->id);
        telemetry.emit("invalid_logits_recovery_started", j->id,
                       {{"stage", "prefill"},
                        {"recurrent_slot", r.recurrent_slot},
                        {"kv_base_token", r.descriptor.kv_base}}, true);
        const light_status clear_status = sanitize(r);
        seq.context_tokens = 0;
        const light_status bind_status =
            clear_status == LIGHT_OK
                ? light_executor_bind_sequences(&b1, &seq, 1u)
                : clear_status;
        const bool replay_supported = j->image_count == 0u && !r.shared_tokens;
        light_status replay_status =
            bind_status == LIGHT_OK && replay_supported
                ? light_executor_forward_diagnostic(
                      &b1, j->prompt.data(), (uint32_t)j->prompt.size(),
                      logits.data(), (uint32_t)logits.size())
                : (bind_status == LIGHT_OK ? LIGHT_ERR_UNSUPPORTED
                                           : bind_status);
        sampled = replay_status == LIGHT_OK &&
                  sample_for(*j, logits.data(), (uint32_t)logits.size(), token);
        if (replay_status == LIGHT_OK) prefill_evaluated_tokens += j->prompt.size();
        light_status reference_status = LIGHT_ERR_UNSUPPORTED;
        if (!sampled && replay_supported) {
          const light_status reference_clear = sanitize(r);
          const light_status reference_bind =
              reference_clear == LIGHT_OK
                  ? light_executor_bind_sequences(&b1, &seq, 1u)
                  : reference_clear;
          reference_status =
              reference_bind == LIGHT_OK
                  ? light_executor_forward_reference(
                        &b1, j->prompt.data(), (uint32_t)j->prompt.size(),
                        logits.data(), (uint32_t)logits.size())
                  : reference_bind;
          sampled = reference_status == LIGHT_OK &&
                    sample_for(*j, logits.data(), (uint32_t)logits.size(), token);
          if (reference_status == LIGHT_OK) prefill_evaluated_tokens += j->prompt.size();
        }
        telemetry.emit("invalid_logits_recovery_completed", j->id,
                       {{"stage", "prefill"},
                        {"clear_status", light_status_string(clear_status)},
                        {"bind_status", light_status_string(bind_status)},
                        {"replay_status", light_status_string(replay_status)},
                        {"reference_status",
                         light_status_string(reference_status)},
                        {"recovered", sampled}}, true);
      }
      if (!sampled) {
        ++invalid_logits_failures;
        record_inference_failure();
        std::fprintf(stderr,
                     "light_request event=invalid_logits id=%llu "
                     "stage=prefill slot=%u\n",
                     (unsigned long long)j->id, r.recurrent_slot);
        fail(j, "invalid_model_logits");
        (void)sanitize(r);
        (void)light_server_set_state(&state, j->id, LIGHT_REQUEST_FAILED,
                                     now_ns());
        (void)light_server_reap_safe(&state, j->id, now_ns());
        j->reaped = true;
        continue;
      }
      record_inference_success();
      {
        std::lock_guard<std::mutex> lock(j->mutex);
        j->generated.push_back(token);
        j->generated_set.insert(token);
        append_piece(model.tokenizer, token, j->text);
        j->first_token_ns = j->last_emit_ns = now_ns();
        j->changed.notify_all();
      }
      telemetry.emit("sampling_detokenization_completed", j->id,
                     {{"phase", "prefill_first_token"},
                      {"duration_ns", now_ns() - sample_begin}, {"token_id", token}});
      (void)light_server_set_state(&state, j->id, LIGHT_REQUEST_DECODING,
                                   now_ns());
      telemetry.emit("first_token_emitted", j->id,
                     {{"token_id", token}, {"decoded_text", j->text}}, true);
      telemetry.emit("decode_ready", j->id);
      (void)light_server_record_generation(&state, j->id,
                                           (uint32_t)j->prompt.size() + 1u, 1u);
      if (share) copy_matching_prefills(i, *j, logits, copies);
      if ((!j->ignore_eos && token == model.tokenizer.eos_token) ||
          j->maximum == 1u) {
        j->finish_reason = token == model.tokenizer.eos_token ? "stop" : "length";
        complete(j);
      }
    }
    if (wave_tokens)
      worker_phase = 0u;
  }
  bool shares_document(const job &j) const {
    return !shared_key.empty() && !j.image_count && j.snapshot_path.empty() &&
        j.prompt.size() > shared_key.size() &&
        std::equal(shared_key.begin(), shared_key.end(), j.prompt.begin());
  }
  void attach_prefix(light_server_request &r) {
    if (r.shared_tokens || r.cancellation_pending ||
        (r.descriptor.state != LIGHT_REQUEST_ADMITTED && r.descriptor.state != LIGHT_REQUEST_WAITING))
      return;
    auto j = find(r.descriptor.request_id);
    if (!j || !shares_document(*j)) return;
    const uint32_t count = state.shared_tokens;
    if (r.descriptor.state == LIGHT_REQUEST_ADMITTED &&
        light_context_release(&state.allocator, r.descriptor.kv_base +
            r.descriptor.reserved_tokens - count, count) != LIGHT_OK)
      throw std::runtime_error("shared prefix private allocation");
    r.shared_tokens = count;
  }
  void refresh_shared_prefix(bool reclaim_idle = false) {
    if (!state.shared_tokens) return;
    bool live = false, matching = false, conflicting = false;
    uint32_t queued = 0;
    for (uint32_t i = 0; i < state.request_count; ++i) {
      auto &r = state.requests[i];
      if (r.descriptor.state == LIGHT_REQUEST_WAITING) {
        r.shared_tokens = 0;
        if (r.cancellation_pending) continue;
        ++queued;
        auto j = find(r.descriptor.request_id);
        if (j && shares_document(*j)) matching = true;
        else conflicting = true;
      }
      if (r.shared_tokens && r.descriptor.state >= LIGHT_REQUEST_ADMITTED &&
          r.descriptor.state <= LIGHT_REQUEST_DECODING) live = true;
    }
    draining_prefix = !light::next_dflash_enabled(dflash_mode.load(), true, draft != nullptr, queued, 0);
    // Keep an idle document for the next wave. Release its pages before
    // admitting unrelated work or switching away from speculative execution.
    if (!live && (reclaim_idle || kv_pressure_since_ns || kv_fatal || draining_prefix || conflicting || (queued && !matching))) {
      if (kv_inference_safe && !kv_fatal) {
        auto *base = (unsigned char *)model.runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address;
        if (hipMemset(base + uint64_t(state.shared_base) * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN, 0,
                      uint64_t(state.shared_tokens) * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN) != hipSuccess)
          throw std::runtime_error("shared prefix clear");
      }
      if (light_context_release(&state.allocator, state.shared_base, state.shared_tokens) != LIGHT_OK)
        throw std::runtime_error("shared prefix release");
      state.shared_base = state.shared_tokens = 0;
      shared_resident = 0;
      shared_key.clear(); std::vector<unsigned char>().swap(shared_state); draining_prefix = false;
      return;
    }
    if (!draining_prefix)
      for (uint32_t i = 0; i < state.request_count; ++i) attach_prefix(state.requests[i]);
  }
  bool publish_shared_prefix(job &j, uint32_t count) {
    if (spec_lanes != 3 || state.shared_tokens || count % 256u || !count ||
        environment_present("LIGHT_DISABLE_GPU_PREFIX")) return false;
    // Split the leader's existing allocation at the checkpoint boundary. No
    // suffix exists yet. The host checkpoint holds a packed copy of every head.
    auto &seq = b1.sequence[0];
    auto *r = const_cast<light_server_request *>(light_server_find(&state, j.id));
    if (!r || b1.context[0] != count || count >= seq.kv_capacity_tokens) return false;
    light_runtime_row_state_slice row{};
    if (light_runtime_bind_row_state(&model.runtime, r->recurrent_slot, &row) != LIGHT_OK) return false;
    const size_t state_size = row.bytes + light_dflash_cache_bytes();
    if (shared_state.capacity() < state_size && !light_prefix_checkpoint::headroom(state_size)) return false;
    std::vector<uint32_t> key;
    try {
      key.assign(j.prompt.begin(), j.prompt.begin() + count);
      shared_state.reserve(state_size);
    } catch (const std::bad_alloc &) { return false; }
    auto *arena = (unsigned char *)model.runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address;
    if (!prefix_cache.publish(arena + uint64_t(seq.kv_base_token) * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN,
                              count, shared_state)) throw std::runtime_error("shared prefix publication");
    shared_key.swap(key);
    state.shared_base = seq.kv_base_token;
    state.shared_tokens = r->shared_tokens = count;
    shared_resident = count;
    r->descriptor.kv_base += count;
    seq.shared_base = state.shared_base; seq.shared_tokens = count;
    seq.position = seq.context_tokens = count;
    seq.kv_base_token = r->descriptor.kv_base;
    for (uint32_t i = 0; i < state.request_count; ++i) attach_prefix(state.requests[i]);
    return true;
  }
  light_status restore_shared_prefix(job &j, uint32_t count) {
    light_runtime_row_state_slice row{};
    auto seq = b1.sequence[0];
    if (!shares_document(j) || count != shared_key.size() ||
        light_runtime_bind_row_state(&model.runtime, seq.recurrent_slot, &row) != LIGHT_OK ||
        shared_state.size() != row.bytes + light_dflash_cache_bytes()) return LIGHT_ERR_STATE;
    if (hipMemcpy(row.address, shared_state.data(), row.bytes, hipMemcpyHostToDevice) != hipSuccess)
      return LIGHT_ERR_IO;
    auto s = light_dflash_copy_cache(draft, shared_state.data() + row.bytes, true, count);
    if (s != LIGHT_OK) return s;
    seq.position = seq.context_tokens = count;
    ++shared_forks; shared_saved += count;
    return light_executor_bind_sequences(&b1, &seq, 1);
  }
  uint32_t prefix_capture_point(const job &j, uint32_t restored, bool &peer_found) {
    // Prefer a verified common prefix with a known future consumer. With no
    // queued peer, leave a tail for a changing final question or instruction.
    const uint32_t limit = std::min<uint32_t>((uint32_t)j.prompt.size() - 1,
                                              light_prefix_checkpoint::max_tokens);
    if (limit < light_prefix_checkpoint::min_tokens) return 0;
    uint32_t shared = 0, second = 0;
    auto consider = [&](const job &peer) {
      if (&peer == &j || peer.image_count || peer.done || peer.cancel || peer.prompt.empty()) return;
      const size_t n = std::min<size_t>(limit, peer.prompt.size() - 1);
      const auto match = std::mismatch(j.prompt.begin(), j.prompt.begin() + n, peer.prompt.begin());
      const uint32_t length = uint32_t(match.first - j.prompt.begin()) & ~63u;
      second = std::max(second, std::min(shared, length));
      shared = std::max(shared, length);
    };
    {
      std::lock_guard<std::mutex> lock(mutex);
      for (const auto &peer : incoming) consider(*peer);
      for (const auto &entry : jobs)
        if (entry.first > j.id) consider(*entry.second);
    }
    if (shared >= light_prefix_checkpoint::min_tokens) {
      peer_found = true;
      if (spec_lanes == 3 && !state.shared_tokens && !environment_present("LIGHT_DISABLE_GPU_PREFIX")) {
        if (second >= light_prefix_checkpoint::min_tokens && second * 2 >= shared) shared = second;
        shared &= ~255u;
      }
      return shared > restored ? shared : 0;
    }
    return restored ? 0 : std::min<uint32_t>(limit, ((uint32_t)j.prompt.size() - 512) & ~1023u);
  }

  light_status speculative_prefill(job &j, std::vector<float> &logits) {
    light_status selected = select_spec_request(j.id, true);
    if (selected != LIGHT_OK) return selected;
    light_dflash_reset(draft);
    if (prefix_bytes) {
      prefix_cache.trim();
      prefix_bytes = prefix_cache.resident_bytes();
    }
    const uint32_t fork = b1.sequence[0].shared_tokens;
    uint32_t done = fork ? fork : prefix_enabled ? prefix_cache.match(j.prompt) : 0;
    if (fork) {
      const auto s = restore_shared_prefix(j, fork);
      if (s != LIGHT_OK) return s;
    } else if (done && !prefix_cache.restore(b1, draft)) {
      ++prefix_restore_failures;
      prefix_bytes = prefix_cache.resident_bytes();
      light_dflash_reset(draft);
      light_status clear = light_executor_clear_sequence_state(&b1, &b1.sequence[0]);
      if (clear != LIGHT_OK) return clear;
      done = 0;
    }
    if (done) {
      j.reused_prompt_tokens = done;
      prefix_reused += done;
      ++prefix_hits;
    }
    uint32_t capture = 0;
    bool peer_found = false;
    if (done && !fork && !state.shared_tokens && done % 256u == 0 && spec_lanes == 3) {
      bool common = false;
      const uint32_t best = prefix_capture_point(j, 0, common);
      if (common && best >= done) publish_shared_prefix(j, done);
    }
    // By block 16, contemporaneous HTTP submissions have had time to tokenize.
    const uint32_t inspect = std::max(done, 1024u);
    const bool wide = light_executor_can_prefill_256() != 0;
    uint64_t logical_rows = 0, physical_rows = 0;
    while (done < j.prompt.size()) {
      if (prefix_enabled && !b1.sequence[0].shared_tokens && done == inspect)
        capture = prefix_capture_point(j, j.reused_prompt_tokens, peer_found);
      const uint32_t boundary = done < inspect ? inspect :
                                done < capture ? capture : (uint32_t)j.prompt.size() - 1u;
      const uint32_t count = wide && boundary >= done + 256u &&
          j.prompt.size() > done + 256u
          ? 256u : std::min(64u, (uint32_t)j.prompt.size() - done);
      spec_prefill.first_logit_row = environment_present("LIGHT_DISABLE_PREFILL_LOGIT_TRIM")
          ? 0 : (done + count == j.prompt.size() ? count - 1 : count);
      // The draft attends to only its last window. Keep a complete window
      // at every boundary where the draft can be saved or used.
      uint32_t needed_at = capture > done ? capture : (uint32_t)j.prompt.size();
      if (done < inspect) needed_at = std::min(needed_at, light_prefix_checkpoint::min_tokens);
      const bool need_draft = !wide || done + count + LIGHT_DFLASH_WINDOW > needed_at;
      float *features = count == 256u ? spec_prefill.device_logits : spec_prefill.device_features;
      auto output = spec_prefill;
      if (!need_draft) output.device_features = features = nullptr;
      light_status s = count == 256u
          ? light_executor_prefill_256(&b1, j.prompt.data() + done, features)
          : light_executor_forward_block(&b1, 0, j.prompt.data() + done, count, &output);
      if (s != LIGHT_OK) return s;
      logical_rows += b1.prefill_logical_rows;
      physical_rows += b1.prefill_physical_rows;
      prefill_evaluated_tokens += count;
      if (need_draft && light_dflash_position(draft) != done)
        light_dflash_begin_window(draft, done);
      for (uint32_t offset = 0; need_draft && offset < count; offset += 64u) {
        s = light_dflash_append(draft, features + offset * 5120u,
            count == 256u ? 256u : 64u, std::min(64u, count - offset));
        if (s != LIGHT_OK) return s;
      }
      done += count;
      if (done == capture) {
        if (prefix_cache.save(b1, draft, j.prompt, done, multiple_prefixes)) {
          ++prefix_saves;
          if (peer_found) publish_shared_prefix(j, done);
        }
        prefix_bytes = prefix_cache.resident_bytes();
      }
      if (done == j.prompt.size() && hipMemcpy(logits.data(),
          spec_prefill.device_logits + (uint64_t)(count - 1) * 248320,
          248320 * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return LIGHT_ERR_IO;
    }
    b1.prefill_logical_rows = logical_rows;
    b1.prefill_physical_rows = physical_rows;
    return LIGHT_OK;
  }
  bool copy_eligible(const job &j, uint32_t position, uint32_t width) const {
    return copy_draft && dflash_width == 16 && dflash_single_mmq &&
        j.temperature == 0 && position >= 2048 && j.maximum - j.generated.size() >= width &&
        light_executor_can_prefill_256();
  }
  bool draft_from_history(const job &j, uint32_t position, uint32_t width,
                          std::vector<light::sampling::proposal> &proposals) const {
    return copy_eligible(j, position, width) &&
        light_copy_draft(j.prompt, j.generated, width, proposals);
  }
  light_status speculative_decode(const std::shared_ptr<job> &j, light_executor *e) {
    if (select_spec_request(j->id) != LIGHT_OK) return LIGHT_ERR_STATE;
    if (e->context[0] != light_dflash_position(draft) || j->generated.empty()) return LIGHT_ERR_STATE;
    const uint32_t remaining = j->maximum - (uint32_t)j->generated.size();
    if (!remaining) return LIGHT_ERR_STATE;
    uint32_t rows = std::min(dflash_width, remaining + 1);
    const uint64_t begin = now_ns();
    std::vector<light::sampling::proposal> proposals;
    bool copied = draft_from_history(*j, e->context[0], 64, proposals);
    light_status s = LIGHT_OK;
    if (!copied || !j->continuing_copy) {
      std::vector<light::sampling::proposal> learned;
      s = light_dflash_propose(draft, j->generated.back(), rows, j->temperature, j->rng, learned);
      if (s != LIGHT_OK) return s;
      copied = copied && std::equal(learned.begin(), learned.begin() + 4, proposals.begin(),
          [](const auto &a, const auto &b) { return a.token == b.token; });
      if (!copied && copy_eligible(*j, e->context[0], 64))
        copied = light_copy_draft(j->prompt, j->generated, 64, proposals, &learned);
      if (!copied) proposals = std::move(learned);
    }
    if (copied) rows = 64;
    const uint64_t draft_end = now_ns();
    std::vector<uint32_t> input{j->generated.back()};
    for (const auto &p : proposals) input.push_back(p.token);
    const light_executor_block_output *output = nullptr;
    s = light_speculative_verify(speculation, e, 0, input.data(), rows, &output);
    if (s != LIGHT_OK) return s;
    const uint64_t verify_end = now_ns();
    return finish_speculative(speculation, j, output, proposals, rows, begin, draft_end, verify_end, 1, copied);
  }
  light_status finish_speculative(light_speculative *transaction, const std::shared_ptr<job> &j,
      const light_executor_block_output *output,
      const std::vector<light::sampling::proposal> &proposals, uint32_t rows,
      uint64_t begin, uint64_t draft_end, uint64_t verify_end, uint32_t batch = 1, bool copied = false) {
    constexpr uint32_t vocabulary = 248320;
    const uint32_t remaining = j->maximum - (uint32_t)j->generated.size();
    light_status s = LIGHT_OK;
    const light::sampling::options config{j->temperature, j->top_p, j->top_k, j->presence_penalty};
    light::sampling::verification result;
    const uint32_t k = j->temperature == 0 ? 1 : j->top_k;
    bool sampled = false;
    if (k && k <= 32) {
      std::fill(spec_first_seen.begin(), spec_first_seen.end(), UINT32_MAX);
      for (uint32_t token : j->generated_set) spec_first_seen[token] = 0;
      for (uint32_t i = 0; i < proposals.size(); ++i)
        spec_first_seen[proposals[i].token] = std::min(spec_first_seen[proposals[i].token], i + 1);
      const light_topk_entry *ranked = nullptr;
      s = light_gpu_topk_read(target_topk, output->device_logits, rows, k,
          j->presence_penalty != 0 ? spec_first_seen.data() : nullptr, j->presence_penalty, &ranked);
      std::vector<light::sampling::distribution> probabilities(rows);
      sampled = s == LIGHT_OK;
      for (uint32_t row = 0; row < rows && sampled; ++row)
        sampled = light::sampling::process_top_scores(ranked + row * k, k,
                      j->temperature, j->top_p, probabilities[row]);
      if (sampled) sampled = light::sampling::verify_distributions(probabilities, proposals,
                                      vocabulary, j->rng, result);
    } else {
      if (hipMemcpy(spec_host_logits.data(), output->device_logits,
          (uint64_t)rows * vocabulary * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess)
        sampled = light::sampling::verify_chain(spec_host_logits.data(), vocabulary, rows,
            proposals, config, j->generated_set, j->rng, result);
    }
    sampling_ns += now_ns() - verify_end;
    ++sampling_calls;
    if (!sampled || j->cancel) {
      (void)light_speculative_abort(transaction);
      if (j->cancel) return LIGHT_OK;
      ++sampling_failures;
      return s == LIGHT_OK ? LIGHT_ERR_FORMAT : s;
    }
    std::vector<uint32_t> emitted;
    uint32_t accepted_emitted = 0;
    for (uint32_t i = 0; i <= result.accepted && emitted.size() < remaining; ++i) {
      const uint32_t token = i < result.accepted ? proposals[i].token : result.next_token;
      emitted.push_back(token);
      accepted_emitted += i < result.accepted;
      if (!j->ignore_eos && token == model.tokenizer.eos_token) break;
    }
    s = light_speculative_commit(transaction, accepted_emitted + 1);
    if (s != LIGHT_OK) return s;
    s = light_dflash_append(draft, output->device_features, output->capacity_rows, accepted_emitted + 1);
    if (s != LIGHT_OK) return s;
    j->continuing_copy = copied && result.accepted == rows - 1;
    if (copied) { ++copy_steps; copy_accepted += accepted_emitted; }
    const uint64_t elapsed = now_ns() - begin;
    if (batch == 1) { state.cohort_steps[1]++; state.cohort_executor_ns[1] += elapsed; }
    state.cohort_useful_tokens[batch] += emitted.size();
    state.cohort_physical_tokens[batch] += rows;
    telemetry.emit("speculative_decode_step", j->id,
        {{"width", rows}, {"batch_width", batch}, {"shared_batch_begin_ns", batch > 1 ? begin : 0}, {"accepted", result.accepted}, {"emitted", emitted.size()},
         {"draft_ns", draft_end - begin}, {"verify_ns", verify_end - draft_end},
         {"duration_ns", elapsed}, {"sampling", "ratio_rejection"}, {"draft_source", copied ? "lookup" : "dflash"}});
    record_inference_success();
    emit_tokens(j, emitted);
    return LIGHT_OK;
  }
  void emit_tokens(const std::shared_ptr<job> &j, const std::vector<uint32_t> &emitted) {
    for (uint32_t token : emitted) {
      uint32_t generated = 0;
      std::string piece;
      append_piece(model.tokenizer, token, piece);
      {
        std::lock_guard<std::mutex> lock(j->mutex);
        j->generated.push_back(token);
        j->generated_set.insert(token);
        j->text += piece;
        j->last_emit_ns = now_ns();
        generated = (uint32_t)j->generated.size();
        j->changed.notify_all();
      }
      (void)light_server_record_generation(&state, j->id, (uint32_t)j->prompt.size() + generated, generated);
      telemetry.emit("stream_chunk_emitted", j->id,
          {{"token_id", token}, {"decoded_text_increment", piece}, {"generated_tokens", generated}});
      if ((!j->ignore_eos && token == model.tokenizer.eos_token) || generated >= j->maximum) {
        j->finish_reason = token == model.tokenizer.eos_token ? "stop" : "length";
        complete(j);
        break;
      }
    }
  }
  light_status speculative_decode_group(const std::vector<std::shared_ptr<job>> &active,
                                        light_executor *e) {
    const uint32_t n = (uint32_t)active.size();
    if (n < 2 || n > spec_lanes) return LIGHT_ERR_ARGUMENT;
    uint32_t sequences[3]{}, rows[3]{}, anchors[3]{}, slots[3]{};
    double temperatures[3]{};
    std::mt19937_64 *rngs[3]{};
    light_speculative *contexts[3]{};
    for (uint32_t slot = 0; slot < n; ++slot) {
      const auto &j = active[slot];
      if (select_spec_request(j->id) != LIGHT_OK ||
          e->context[slot] != light_dflash_position(draft) || j->generated.empty() ||
          j->generated.size() >= j->maximum) return LIGHT_ERR_STATE;
      slots[slot] = spec_cache_slot;
      contexts[slot] = spec_contexts[slot];
      sequences[slot] = slot;
      rows[slot] = std::min(dflash_width, j->maximum - (uint32_t)j->generated.size() + 1);
      anchors[slot] = j->generated.back(); temperatures[slot] = j->temperature; rngs[slot] = &j->rng;
    }
    const uint64_t begin = now_ns();
    std::vector<light::sampling::proposal> proposals[3];
    bool copied[3]{};
    if (n == 2 && rows[0] == 16 && rows[1] == 16 && temperatures[0] == 0 && temperatures[1] == 0)
      for (uint32_t i = 0; i < 2; ++i)
        copied[i] = draft_from_history(*active[i], e->context[sequences[i]], 32, proposals[i]);
    uint32_t copy_rows = 32;
    if (copied[0] && copied[1] && active[0]->continuing_copy &&
        active[1]->continuing_copy && light_executor_can_prefill_256()) {
      std::vector<light::sampling::proposal> extended[2];
      if (draft_from_history(*active[0], e->context[sequences[0]], 64, extended[0]) &&
          draft_from_history(*active[1], e->context[sequences[1]], 64, extended[1])) {
        copy_rows = 64;
        for (uint32_t i = 0; i < 2; ++i) proposals[i] = std::move(extended[i]);
      }
    }
    light_status s = LIGHT_OK;
    if (!copied[0] && !copied[1]) {
      s = light_dflash_propose_group(draft, n, slots, anchors, rows, temperatures, rngs, proposals);
    } else {
      for (uint32_t i = 0; i < n && s == LIGHT_OK; ++i) {
        if (copied[i]) { rows[i] = copy_rows; continue; }
        s = select_spec_slot(slots[i]);
        if (s == LIGHT_OK)
          s = light_dflash_propose(draft, anchors[i], rows[i], temperatures[i], *rngs[i], proposals[i]);
      }
    }
    if (s != LIGHT_OK) return s;
    const uint64_t draft_end = now_ns();
    std::vector<uint32_t> input[3];
    for (uint32_t i = 0; i < n; ++i) {
      input[i].push_back(anchors[i]);
      for (const auto &p : proposals[i]) input[i].push_back(p.token);
    }
    const uint32_t *tokens[3] = {input[0].data(), input[1].data(), input[2].data()};
    const light_executor_block_output *output[3]{};
    s = light_speculative_verify_group(n, contexts, e, sequences, tokens, rows, output);
    if (s != LIGHT_OK) return s;
    const uint64_t verify_end = now_ns();
    for (uint32_t i = 0; i < n; ++i) {
      s = select_spec_slot(slots[i]);
      if (s == LIGHT_OK) s = finish_speculative(contexts[i], active[i], output[i], proposals[i],
                                               rows[i], begin, draft_end, verify_end, n, copied[i]);
      if (s != LIGHT_OK) return s;
    }
    const uint64_t duration = now_ns() - begin;
    ++state.cohort_steps[n]; state.cohort_executor_ns[n] += duration;
    std::vector<uint64_t> ids;
    for (const auto &j : active) ids.push_back(j->id);
    telemetry.emit("speculative_batch_step", 0,
        {{"request_ids", ids},
         {"batch_width", n}, {"proposal_rows", std::vector<uint32_t>(rows, rows + n)},
         {"duration_ns", duration}, {"draft_ns", draft_end - begin},
         {"verify_ns", verify_end - draft_end}});
    return LIGHT_OK;
  }
  void complete(const std::shared_ptr<job> &j) {
    release_spec(j->id);
    const light_server_request *r = light_server_find(&state, j->id);
    if (r && r->descriptor.state == LIGHT_REQUEST_DECODING)
      (void)light_server_set_state(&state, j->id, LIGHT_REQUEST_COMPLETED,
                                   now_ns());
    if (!j->reaped) {
      if (r)
        (void)sanitize(*r);
      (void)light_server_reap_safe(&state, j->id, now_ns());
      j->reaped = true;
    }
    const light_server_request *snapshot = light_server_find(&state, j->id);
    telemetry.emit("terminal_state_reached", j->id,
      {{"state", "completed"}, {"finish_reason", j->finish_reason},
       {"generated_token_ids", j->generated}, {"response_text", j->text},
       {"usage", {{"prompt_tokens", j->prompt.size()},
                   {"completion_tokens", j->generated.size()}}},
       {"ttft_ns", snapshot && j->first_token_ns ? j->first_token_ns - snapshot->submitted_ns : 0u},
       {"latency_ns", snapshot && snapshot->terminal_ns ? snapshot->terminal_ns - snapshot->submitted_ns : 0u}}, true);
    telemetry.emit("resources_released", j->id, {}, true);
    std::lock_guard<std::mutex> lock(j->mutex);
    j->done = true;
    j->changed.notify_all();
  }
  bool prepare_output_blocks() {
    // Size for the entire next verification, including a possible copy draft.
    // Changing verification width at a block boundary would alter sampling.
    std::vector<light_server_request *> growing;
    for (uint32_t i = 0; i < state.request_count; ++i) {
      auto &r = state.requests[i];
      const auto &d = r.descriptor;
      if (!r.elastic_output || d.state != LIGHT_REQUEST_DECODING || r.cancellation_pending) continue;
      const uint32_t width = owns_spec(d.request_id) ? (copy_draft ? 64u : dflash_width) : 1u;
      const uint32_t needed = d.context_tokens + std::min(width, d.max_generated_tokens - d.generated_tokens);
      if (needed > d.requested_tokens) growing.push_back(&r);
    }
    std::sort(growing.begin(), growing.end(), [](const auto *a, const auto *b) {
      if (a->priority != b->priority) return a->priority > b->priority;
      return a->descriptor.request_id < b->descriptor.request_id;
    });
    light_gpu_compactor mover{model.runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address,
        model.runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION].address,
        16ull * 1024ull * 1024ull, nullptr, state.allocator.capacity_tokens};
    for (auto *r : growing) {
      const auto id = r->descriptor.request_id;
      // Another grower may already have paused this request. Increase its
      // waiting demand now so readmission guarantees a complete decode step.
      auto grow = [&] { return light_server_grow_output(&state, id, light_gpu_relayout_context, &mover); };
      auto st = grow();
      if (st == LIGHT_ERR_BUSY && state.shared_tokens) {
        refresh_shared_prefix(true);
        st = grow();
      }
      while (st == LIGHT_ERR_BUSY) {
        const uint64_t victim = light_server_growth_victim(&state);
        bool saved = victim && pause_decode(victim, id, "output_growth");
        if (!saved && !kv_fatal && victim != id)
          saved = pause_decode(id, id, "output_growth");
        if (!saved) {
          if (kv_fatal) return false;
          // A failed snapshot leaves the owner's live state intact. End only
          // the request that cannot obtain space, so other decodes can proceed.
          auto j = find(id);
          fail(j, "kv_growth_snapshot_failed");
          if (sanitize(*r) != LIGHT_OK ||
              light_server_set_state(&state, id, LIGHT_REQUEST_FAILED, now_ns()) != LIGHT_OK ||
              light_server_reap_safe(&state, id, now_ns()) != LIGHT_OK) {
            latch_kv_failure("kv_growth_cleanup_failed");
            return false;
          }
          j->reaped = true;
          break;
        }
        refresh_shared_prefix(true);
        st = grow();
      }
      if (r->descriptor.state == LIGHT_REQUEST_FAILED) continue;
      if (st != LIGHT_OK) {
        latch_kv_failure("kv_growth_relayout_failed");
        return false;
      }
      telemetry.emit("output_reservation_extended", id,
                     {{"reserved_tokens", r->descriptor.reserved_tokens},
                      {"waiting", r->descriptor.state == LIGHT_REQUEST_WAITING}});
    }
    return true;
  }
  light_status rank_decode_batch(const std::vector<std::shared_ptr<job>> &active,
      const float *device_logits, uint32_t stride, const light_topk_entry **ranked,
      uint32_t *invalid_rows) {
    double penalties[8]{};
    std::vector<uint32_t> histories;
    for (size_t row = 0; row < active.size(); ++row) {
      const job &request = *active[row];
      penalties[row] = request.presence_penalty;
      if (!penalties[row] || request.generated_set.empty()) continue;
      if (histories.empty()) histories.resize(active.size() * LIGHT_TOPK_HISTORY_WORDS);
      uint32_t *bits = histories.data() + row * LIGHT_TOPK_HISTORY_WORDS;
      for (uint32_t token : request.generated_set) bits[token / 32] |= 1u << (token % 32);
    }
    return light_gpu_topk_read_batch(target_topk, device_logits, (uint32_t)active.size(), stride,
        histories.empty() ? nullptr : histories.data(), penalties, ranked, invalid_rows);
  }
  void decode() {
    if (!prepare_output_blocks()) return;
    light_decode_plan plan{};
    const uint64_t decision_ns = now_ns();
    const uint64_t decision_interval = last_decode_decision_ns && decision_ns >= last_decode_decision_ns
                                           ? decision_ns - last_decode_decision_ns : 0u;
    last_decode_decision_ns = decision_ns;
    if (light_server_decode_plan(&state, decision_ns, &plan) != LIGHT_OK)
      return;
    if (!plan.physical_width || !plan.active_count) {
      json eligible = json::array(); uint64_t oldest = UINT64_MAX;
      for (uint32_t i = 0; i < state.request_count; ++i)
        if (state.requests[i].descriptor.state == LIGHT_REQUEST_DECODING &&
            !state.requests[i].cancellation_pending) {
          eligible.push_back(state.requests[i].descriptor.request_id);
          oldest = std::min(oldest, state.requests[i].decode_begin_ns);
        }
      if (!eligible.empty()) {
        const uint64_t wait = oldest <= decision_ns ? decision_ns - oldest : 0u;
        telemetry.emit("decode_scheduling_decision", 0,
          {{"eligible_request_ids", eligible}, {"selected_request_ids", json::array()},
           {"not_selected", {{"request_ids", eligible}, {"reason", "batching_deadline"}}},
           {"batching_deadline_ns", oldest + state.config.scheduler.batching_delay_ns},
           {"wait_duration_ns", wait}, {"logical_width", 0}, {"physical_width", 0}});
        for (const auto &id : eligible)
        {
          ++decode_stall_count[stall_index("batching_delay")];
          decode_stall_ns[stall_index("batching_delay")] += decision_interval;
          telemetry.emit("decode_ready_stall", id.get<uint64_t>(),
                         {{"reason", "batching_delay"}, {"duration_ns", decision_interval}});
        }
      } else if (!prior_cohort.empty()) {
        telemetry.emit("cohort_dissolved", 0, {{"request_ids", prior_cohort}});
        prior_cohort.clear();
      }
      return;
    }
    std::vector<std::shared_ptr<job>> active;
    for (uint32_t i = 0;
         i < state.request_count && active.size() < plan.active_count; i++) {
      auto &r = state.requests[i];
      if (r.descriptor.state == LIGHT_REQUEST_DECODING &&
          !r.cancellation_pending) {
        auto j = find(r.descriptor.request_id);
        if (j)
          active.push_back(j);
      }
    }
    if (active.empty())
      return;
    std::sort(active.begin(), active.end(),
              [&](const auto &left, const auto &right) {
                return light_server_find(&state, left->id)->recurrent_slot <
                       light_server_find(&state, right->id)->recurrent_slot;
              });
    const uint32_t width = plan.physical_width;
    uint64_t active_ids[8]{};
    for (uint32_t lane = 0; lane < active.size(); ++lane)
      active_ids[lane] = active[lane]->id;
    json selected_ids = json::array();
    for (const auto &j : active) selected_ids.push_back(j->id);
    if (selected_ids != prior_cohort) {
      if (!prior_cohort.empty()) telemetry.emit("cohort_dissolved", 0, {{"request_ids", prior_cohort}});
      telemetry.emit("cohort_formed", 0, {{"request_ids", selected_ids},
                                          {"logical_width", active.size()},
                                          {"physical_width", width}});
      prior_cohort.clear(); for (const auto &j : active) prior_cohort.push_back(j->id);
    }
    telemetry.emit("decode_scheduling_decision", 0,
      {{"eligible_request_ids", selected_ids}, {"selected_request_ids", selected_ids},
       {"logical_width", active.size()}, {"physical_width", width},
       {"padded_lanes", width - active.size()}, {"selection_reason", "scheduler_plan"},
       {"batching_deadline_ns", decision_ns}, {"wait_duration_ns", 0}});
    if (light_server_set_decode_lanes(
            &state, active_ids, (uint32_t)active.size(), width) != LIGHT_OK)
      return;
    light_executor_sequence seq[8]{};
    std::vector<uint32_t> tokens(width, model.tokenizer.padding_token);
    for (uint32_t lane = 0; lane < active.size(); lane++) {
      const light_server_request *r =
          light_server_find(&state, active[lane]->id);
      const uint32_t cached_tokens =
          r->descriptor.context_tokens ? r->descriptor.context_tokens - 1u
                                       : 0u;
      seq[lane] = {active[lane]->id,
                   r->descriptor.kv_base,
                   r->descriptor.reserved_tokens,
                   cached_tokens,
                   r->recurrent_slot,
                   1u,
                   active[lane]->next_position
                       ? active[lane]->next_position +
                             (uint32_t)active[lane]->generated.size() - 1u
                       : cached_tokens, state.shared_base, r->shared_tokens};
      std::lock_guard<std::mutex> lock(active[lane]->mutex);
      tokens[lane] = active[lane]->generated.back();
    }
    light_executor *e = executor(width);
    light_status s = light_executor_bind_sequences(e, seq, width);
    if (s == LIGHT_OK && dflash_enabled && active.size() <= spec_lanes && std::all_of(active.begin(), active.end(), [&](const auto &j) { return owns_spec(j->id); })) {
      worker_phase = 2;
      s = active.size() > 1 ? speculative_decode_group(active, e) : speculative_decode(active[0], e);
      worker_phase = 0;
      if (s != LIGHT_OK) {
        for (auto *c : spec_contexts) if (c) (void)light_speculative_abort(c);
        record_inference_failure();
        for (const auto &j : active) {
          release_spec(j->id);
          if (j->done) continue;
          fail(j, light_status_string(s));
          const auto *r = light_server_find(&state, j->id);
          if (r) (void)sanitize(*r);
          (void)light_server_set_state(&state, j->id, LIGHT_REQUEST_FAILED, now_ns());
          (void)light_server_reap_safe(&state, j->id, now_ns());
          j->reaped = true;
        }
      }
      return;
    }
    if (s == LIGHT_OK && dflash_enabled && active.size() > 1 &&
        std::any_of(active.begin(), active.end(), [&](const auto &j) { return owns_spec(j->id); })) {
      worker_phase = 2;
      for (uint32_t lane = 0; lane < active.size(); ++lane) {
        auto &j = active[lane];
        s = light_executor_bind_sequences(&b1, &seq[lane], 1);
        if (s == LIGHT_OK && owns_spec(j->id)) s = speculative_decode(j, &b1);
        else if (s == LIGHT_OK) {
          std::vector<float> logits(248320u);
          const uint32_t input = j->generated.back();
          const uint64_t begin = now_ns();
          s = light_executor_forward_batch(&b1, &input, 1u, logits.data(), logits.size());
          const uint64_t elapsed = now_ns() - begin;
          if (s == LIGHT_OK) s = light_server_record_decode_step(&state, 1u, 1u, elapsed);
          telemetry.emit("decode_step_completed", 0,
              {{"request_ids", {j->id}}, {"logical_width", 1}, {"physical_width", 1},
               {"useful_tokens", 1}, {"physical_tokens", 1}, {"duration_ns", elapsed}});
          uint32_t token = 0;
          if (s == LIGHT_OK && !sample_for(*j, logits.data(), (uint32_t)logits.size(), token))
            s = LIGHT_ERR_FORMAT;
          if (s == LIGHT_OK) { record_inference_success(); emit_tokens(j, {token}); }
        }
        if (s != LIGHT_OK) {
          (void)light_speculative_abort(speculation);
          record_inference_failure();
          fail(j, light_status_string(s));
          const auto *r = light_server_find(&state, j->id);
          if (r) (void)sanitize(*r);
          (void)light_server_set_state(&state, j->id, LIGHT_REQUEST_FAILED, now_ns());
          (void)light_server_reap_safe(&state, j->id, now_ns());
          j->reaped = true;
        }
      }
      worker_phase = 0;
      return;
    }
    uint32_t counts[8]{}, stride = 0, invalid_rows = 0;
    bool rank_on_gpu = gpu_decode_sampling && target_topk && width > 1;
    for (uint32_t lane = 0; lane < active.size(); ++lane) {
      counts[lane] = active[lane]->temperature == 0 ? 1 : active[lane]->top_k;
      stride = std::max(stride, counts[lane]);
      rank_on_gpu &= counts[lane] > 0 && counts[lane] <= 32 && seq[lane].context_tokens != 0;
    }
    const light_topk_entry *ranked = nullptr;
    std::vector<float> logits;
    uint64_t decode_begin = now_ns();
    telemetry.emit("decode_step_started", 0,
      {{"request_ids", active_ids}, {"logical_width", active.size()},
       {"physical_width", width}, {"useful_tokens", active.size()},
       {"physical_tokens", width}});
    worker_phase = 2u;
    if (s == LIGHT_OK) {
      if (rank_on_gpu) {
        const float *device_logits = nullptr;
        s = light_executor_decode_device(e, tokens.data(), &device_logits);
        if (s == LIGHT_OK) {
          const uint64_t begin = now_ns();
          s = rank_decode_batch(active, device_logits, stride, &ranked, &invalid_rows);
          sampling_ns += now_ns() - begin;
        }
      } else {
        logits.resize((uint64_t)width * 248320u);
        s = light_executor_forward_batch(e, tokens.data(), 1u, logits.data(), logits.size());
      }
      if (s == LIGHT_OK)
        s = light_server_record_decode_step(
            &state, width, (uint32_t)active.size(), now_ns() - decode_begin);
    }
    worker_phase = 0u;
    telemetry.emit("decode_step_completed", 0,
      {{"request_ids", active_ids}, {"logical_width", active.size()},
       {"physical_width", width}, {"useful_tokens", active.size()},
       {"physical_tokens", width}, {"duration_ns", now_ns() - decode_begin}});
    if (s != LIGHT_OK) {
      record_inference_failure();
      for (auto &j : active) {
        fail(j, light_status_string(s));
        const light_server_request *r = light_server_find(&state, j->id);
        if (r && r->descriptor.state == LIGHT_REQUEST_DECODING) {
          (void)sanitize(*r);
          (void)light_server_set_state(&state, j->id, LIGHT_REQUEST_FAILED,
                                       now_ns());
          (void)light_server_reap_safe(&state, j->id, now_ns());
          j->reaped = true;
        }
      }
      return;
    }
    for (uint32_t lane = 0; lane < active.size(); lane++) {
      auto &j = active[lane];
      uint32_t token = 0u;
      const uint64_t sample_begin = now_ns();
      const float *row_logits = ranked ? nullptr : logits.data() + (uint64_t)lane * 248320u;
      const uint32_t count = ranked ? (invalid_rows & (1u << lane) ? 0 : counts[lane]) : 248320u;
      if (!sample_for(*j, row_logits, count, token, ranked ? ranked + lane * stride : nullptr)) {
        ++invalid_logits_failures;
        record_inference_failure();
        std::fprintf(stderr,
                     "light_request event=invalid_logits id=%llu "
                     "stage=decode lane=%u width=%u\n",
                     (unsigned long long)j->id, lane, width);
        fail(j, "invalid_model_logits");
        const light_server_request *bad = light_server_find(&state, j->id);
        if (bad && bad->descriptor.state == LIGHT_REQUEST_DECODING) {
          (void)sanitize(*bad);
          (void)light_server_set_state(&state, j->id, LIGHT_REQUEST_FAILED,
                                       now_ns());
          (void)light_server_reap_safe(&state, j->id, now_ns());
          j->reaped = true;
        }
        continue;
      }
      record_inference_success();
      uint32_t generated = 0u;
      {
        std::lock_guard<std::mutex> lock(j->mutex);
        j->generated.push_back(token);
        j->generated_set.insert(token);
        append_piece(model.tokenizer, token, j->text);
        j->last_emit_ns = now_ns();
        generated = (uint32_t)j->generated.size();
        j->changed.notify_all();
      }
      std::string decoded_increment;
      append_piece(model.tokenizer, token, decoded_increment);
      telemetry.emit("sampling_detokenization_completed", j->id,
                     {{"phase", "decode"}, {"duration_ns", now_ns() - sample_begin},
                      {"token_id", token}});
      telemetry.emit("stream_chunk_emitted", j->id,
                     {{"token_id", token}, {"decoded_text_increment", decoded_increment},
                      {"generated_tokens", generated}});
      const light_server_request *r = light_server_find(&state, j->id);
      (void)light_server_record_generation(
          &state, j->id, r->descriptor.context_tokens + 1u, generated);
      if ((!j->ignore_eos && token == model.tokenizer.eos_token) ||
          generated >= j->maximum) {
        j->finish_reason = token == model.tokenizer.eos_token ? "stop" : "length";
        complete(j);
      }
    }
  }
  void recover_worker(const char *message) {
    worker_phase = 0u;
    std::lock_guard<executor_boundary_mutex> state_lock(state_mutex);
    for (auto *c : spec_contexts) if (c) (void)light_speculative_abort(c);
    spec_owners.fill(0);
    if (model.kv_resize_failed || !model.loaded ||
        light_runtime_kv_capacity_tokens(&model.runtime) != state.allocator.capacity_tokens)
      latch_kv_failure("kv_frozen_capacity_mismatch");
    for (uint32_t i = 0; i < state.request_count; ++i) {
      light_server_request &request = state.requests[i];
      const light_request_state request_state = request.descriptor.state;
      if (request_state == LIGHT_REQUEST_COMPLETED ||
          request_state == LIGHT_REQUEST_CANCELLED ||
          request_state == LIGHT_REQUEST_FAILED)
        continue;
      auto j = find(request.descriptor.request_id);
      (void)light_server_cancel(&state, request.descriptor.request_id);
      if (light_server_reap_safe(&state, request.descriptor.request_id,
                                 now_ns()) == LIGHT_OK &&
          j)
        j->reaped = true;
      if (j)
        fail(j, message);
    }
    state.active_width = 0u;
    state.active_lanes = 0u;
    if (kv_inference_safe && !kv_fatal) {
      (void)light_executor_reset(&b1);
      (void)light_executor_reset(&b4);
      (void)light_executor_reset(&b8);
    }
    if (kv_fatal) publish_kv(kv_observed_budget, kv_observed_decision);
  }
public:
  json dflash_status() const {
    const bool enabled = dflash_enabled.load();
    const auto mode = dflash_mode.load();
    return {{"mode", light::dflash_mode_name(mode)}, {"loaded", draft != nullptr},
            {"enabled", enabled}, {"queue_threshold", 4},
            {"switches", dflash_switches.load()},
            {"pending", draft && ((mode == light::dflash_mode::on && !enabled) ||
                                    (mode == light::dflash_mode::off && enabled))},
            {"block_mmq_policy", (enabled ? dflash_single_mmq : regular_single_mmq) ? "single" : "compensated"},
            {"request_concurrency", enabled ? spec_lanes : 8}};
  }
private:
  void update_dflash_policy() {
    light_server_metrics m{};
    (void)light_server_metrics_get(&state, now_ns(), &m);
    const bool previous = dflash_enabled.load();
    const bool enabled = light::next_dflash_enabled(dflash_mode.load(), previous,
        draft != nullptr, m.runnable_queue_depth, m.admitted_count);
    if (previous != enabled && !state.shared_tokens) {
      // Verification commits target KV and recurrent state before this boundary.
      // Clear draft ownership so a batched request cannot reuse stale features.
      spec_owners.fill(0);
      light_dflash_reset(draft);
      dflash_enabled = enabled;
      ++dflash_switches;
      auto event = dflash_status();
      event["runnable_queue_depth"] = m.runnable_queue_depth;
      event["admitted"] = m.admitted_count;
      telemetry.emit("dflash_mode_changed", 0, event, true);
    }
    light_executor_set_block_mmq_policy(
        (enabled ? dflash_single_mmq : regular_single_mmq) ? 1 : 0);
  }
  void run() {
    while (!stop) {
      bool decode_progress = false;
      try {
        std::lock_guard<executor_boundary_mutex> state_lock(state_mutex);
        poll_kv_capacity();
        if (kv_ready) drain();
        else reject_incoming_capacity();
        if (kv_inference_safe && !kv_fatal) {
          cancel_safe();
          refresh_shared_prefix();
          update_dflash_policy();
          if (kv_ready) admit();
          if (kv_fatal) continue;
          prefill();
          const auto steps = [&] {
            uint64_t total = 0;
            for (uint64_t count : state.cohort_steps) total += count;
            return total;
          };
          const uint64_t previous_steps = steps();
          decode();
          decode_progress = steps() != previous_steps;
        }
        check_capacity_restart();
        light_server_metrics snapshot{};
        const uint64_t sample_ns = now_ns();
        (void)light_server_metrics_get(&state, sample_ns, &snapshot);
        if (!last_occupancy_sample_ns || sample_ns - last_occupancy_sample_ns >= 100000000ull) {
          json states = {{"waiting", json::array()}, {"admitted", json::array()},
                         {"prefilling", json::array()}, {"decoding", json::array()},
                         {"cancelling", json::array()}};
          for (uint32_t i = 0; i < state.request_count; ++i) {
            const auto &r = state.requests[i];
            if (r.cancellation_pending) states["cancelling"].push_back(r.descriptor.request_id);
            if (r.descriptor.state <= LIGHT_REQUEST_DECODING)
              states[state_name(r.descriptor.state)].push_back(r.descriptor.request_id);
          }
          telemetry.emit("occupancy_sample", 0,
            {{"request_states", states}, {"queue_depth", snapshot.queue_depth},
             {"logical_active_width", snapshot.active_lane_count},
             {"physical_executor_width", snapshot.active_physical_width},
             {"kv_total_tokens", snapshot.kv_total_tokens},
             {"kv_free_tokens", snapshot.kv_free_tokens},
             {"kv_largest_free_tokens", snapshot.kv_largest_free_tokens},
             {"fragmentation_tokens", snapshot.kv_free_tokens - snapshot.kv_largest_free_tokens},
             {"worker_phase", worker_phase.load() == 1u ? "prefill" :
                              (worker_phase.load() == 2u ? "decode" : "idle")}});
          const light_telemetry_stats writer_stats = telemetry.stats();
          telemetry.emit("telemetry_writer_sample", 0,
            {{"queue_depth", writer_stats.queue_depth},
             {"queue_capacity", writer_stats.queue_capacity},
             {"bytes_written", writer_stats.bytes}, {"events_written", writer_stats.written},
             {"dropped_events", writer_stats.dropped}, {"flush_count", writer_stats.flushes},
             {"flush_ns", writer_stats.flush_ns}, {"compression_ns", writer_stats.compression_ns},
             {"disk_errors", writer_stats.disk_errors}});
          last_occupancy_sample_ns = sample_ns;
        }
        {
          std::lock_guard<std::mutex> metrics_lock(metrics_mutex);
          metrics_cache = snapshot;
        }
      } catch (const std::exception &e) {
        std::fprintf(stderr, "light_server_worker_exception=%s\n", e.what());
        recover_worker("generation worker recovered from an internal error");
      } catch (...) {
        std::fprintf(stderr, "light_server_worker_exception=unknown\n");
        recover_worker("generation worker recovered from an unknown error");
      }
      // GPU execution already paced this iteration. A timed Windows wait here
      // added several milliseconds between completed decode steps.
      if (decode_progress) continue;
      std::unique_lock<std::mutex> lock(mutex);
      wake.wait_for(lock, std::chrono::milliseconds(1));
    }
    {
      std::lock_guard<executor_boundary_mutex> state_lock(state_mutex);
      reject_incoming_capacity();
      (void)light_server_shutdown(&state, now_ns());
    }
    std::vector<std::shared_ptr<job>> snapshot;
    {
      std::lock_guard<std::mutex> lock(mutex);
      for (auto &p : jobs)
        snapshot.push_back(p.second);
    }
    for (auto &j : snapshot)
      if (!j->done)
        fail(j, "server_shutdown");
  }
};
static json error_json(const std::string &m) {
  const int status = m == "cancelled" ? 409 :
                     (m == "busy" || m == "nomem" ? 429 :
                      (m == "server_shutdown" || m == "gpu_capacity_unavailable" ? 503 : 500));
  const char *type = status == 429 ? "rate_limit_error" : "server_error";
  const char *code = status == 429 ? "server_overloaded" :
                     (status == 503 ? "service_unavailable" :
                      (status == 409 ? "request_cancelled" :
                       "inference_failed"));
  return {{"error", {{"message", m}, {"type", type}, {"code", code}}}};
}
static int generation_error_status(const std::string &message) {
  if (message == "cancelled")
    return 409;
  if (message == "busy" || message == "nomem")
    return 429;
  if (message == "server_shutdown" || message == "gpu_capacity_unavailable")
    return 503;
  return 500;
}
static std::string json_text(const json &value) {
  return value.dump(-1, ' ', false, json::error_handler_t::replace);
}
// Token pieces can end partway through a UTF-8 character. Keep that suffix
// for the next read so the JSON encoder sees the complete character.
static size_t utf8_suffix_bytes(const std::string &text) {
  size_t start = text.size();
  while (start && text.size() - start < 4) {
    const uint8_t byte = static_cast<uint8_t>(text[--start]);
    if ((byte & 0xc0) == 0x80) continue;
    const size_t width = byte >= 0xf0 && byte <= 0xf4 ? 4 :
                         byte >= 0xe0 && byte <= 0xef ? 3 :
                         byte >= 0xc2 && byte <= 0xdf ? 2 : 1;
    const size_t available = text.size() - start;
    return available < width ? available : 0;
  }
  return 0;
}

struct chat_output_reader {
  size_t sent = 0;
  bool thinking;
  bool content_started = false;
  uint32_t reasoning_end = UINT32_MAX;
  std::string pending;

  chat_output_reader(const light_tokenizer &tokenizer, bool enable_thinking)
      : thinking(enable_thinking) {
    (void)light_token_lookup(&tokenizer, "</think>", &reasoning_end);
  }

  const char *next(const light_tokenizer &tokenizer, const job &j, std::string &text) {
    const char *field = thinking ? "reasoning_content" : "content";
    text = std::move(pending);
    pending.clear();
    while (sent < j.generated.size()) {
      const uint32_t token = j.generated[sent++];
      if (thinking && token == reasoning_end) {
        thinking = false;
        if (!text.empty()) return field;
        field = "content";
      } else if (token != tokenizer.eos_token) {
        append_piece(tokenizer, token, text);
      }
    }
    if (!j.done) {
      const size_t suffix = utf8_suffix_bytes(text);
      pending.assign(text, text.size() - suffix, suffix);
      text.resize(text.size() - suffix);
    }
    if (!thinking && !content_started) {
      text.erase(0, text.find_first_not_of(" \t\r\n"));
      content_started = !text.empty();
    }
    return text.empty() ? nullptr : field;
  }
};
static std::string request_id() {
  static std::atomic<uint64_t> sequence{0};
  char value[64];
  std::snprintf(value, sizeof(value), "chatcmpl-%llx-%llx",
                (unsigned long long)std::time(nullptr),
                (unsigned long long)++sequence);
  return value;
}
int main(int argc, char **argv) {
  const char *model = nullptr, *host = "127.0.0.1", *projector = nullptr;
  const char *dflash_model = nullptr, *dflash_config = nullptr;
  uint32_t dflash_width = 16;
  bool dflash_disabled = false;
  bool dflash_compensated = false;
  light::dflash_mode dflash_mode = light::dflash_mode::on;
  std::string template_variant = "pinned";
  int port = 8081;
  uint32_t http_threads = 0u;
  uint32_t max_images = 4u;
  uint64_t max_image_bytes = 16ull * 1024ull * 1024ull;
  light_telemetry_config telemetry_config{};
  light_openai::limits api_limits{};
  light_vision_limits vision_limits{};
#ifdef LIGHT_HAS_VISION
  light_vision_limits_default(&vision_limits);
#endif
  light_server_config config{};
  light_server_config_default(&config);
  kv_options capacity_options;
  bool valid_kv_options = true;
  for (int i = 1; i < argc; i++)
    if (!std::strcmp(argv[i], "-m") && i + 1 < argc)
      model = argv[++i];
    else if (!std::strcmp(argv[i], "--dflash-model") && i + 1 < argc)
      dflash_model = argv[++i];
    else if (!std::strcmp(argv[i], "--dflash-config") && i + 1 < argc)
      dflash_config = argv[++i];
    else if (!std::strcmp(argv[i], "--dflash-width") && i + 1 < argc)
      dflash_width = (uint32_t)parse_kv_option(argv[++i], 64, valid_kv_options);
    else if (!std::strcmp(argv[i], "--no-dflash"))
      dflash_disabled = true;
    else if (!std::strcmp(argv[i], "--dflash-mode") && i + 1 < argc) {
      if (!light::parse_dflash_mode(argv[++i], dflash_mode)) {
        std::fprintf(stderr, "dflash-mode must be auto, on, or off\n");
        return 2;
      }
    }
    else if (!std::strcmp(argv[i], "--dflash-compensated"))
      dflash_compensated = true;
    else if (!std::strcmp(argv[i], "--host") && i + 1 < argc)
      host = argv[++i];
    else if (!std::strcmp(argv[i], "--port") && i + 1 < argc)
      port = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--max-context") && i + 1 < argc)
      config.context_limits.request_tokens =
          (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--kv-min-tokens") && i + 1 < argc)
      capacity_options.policy.minimum_tokens = parse_kv_option(
          argv[++i], LIGHT_GPU_KV_TOKEN_CEILING, valid_kv_options);
    else if (!std::strcmp(argv[i], "--kv-initial-tokens") && i + 1 < argc)
      capacity_options.initial_tokens = (uint32_t)parse_kv_option(
          argv[++i], LIGHT_GPU_KV_TOKEN_CEILING, valid_kv_options);
    else if (!std::strcmp(argv[i], "--kv-max-tokens") && i + 1 < argc)
      capacity_options.policy.maximum_tokens = parse_kv_option(
          argv[++i], LIGHT_GPU_KV_TOKEN_CEILING, valid_kv_options);
    else if (!std::strcmp(argv[i], "--kv-fixed-tokens") && i + 1 < argc) {
      capacity_options.fixed_tokens = (uint32_t)parse_kv_option(
          argv[++i], LIGHT_GPU_KV_TOKEN_CEILING, valid_kv_options);
      if (!capacity_options.fixed_tokens) valid_kv_options = false;
    } else if (!std::strcmp(argv[i], "--kv-headroom-mib") && i + 1 < argc)
      capacity_options.policy.headroom_bytes = parse_kv_option(
          argv[++i], UINT64_MAX / (1024ull * 1024ull), valid_kv_options) * 1024ull * 1024ull;
    else if (!std::strcmp(argv[i], "--kv-reserve-mib") && i + 1 < argc)
      capacity_options.reserve_bytes = parse_kv_option(
          argv[++i], UINT64_MAX / (1024ull * 1024ull), valid_kv_options) * 1024ull * 1024ull;
    else if (!std::strcmp(argv[i], "--kv-growth-delay-ms") && i + 1 < argc) {
      (void)parse_kv_option(
          argv[++i], UINT64_MAX, valid_kv_options);
      std::fprintf(stderr, "--kv-growth-delay-ms is deprecated and ignored; "
                   "KV capacity is frozen before listening\n");
    }
    else if (!std::strcmp(argv[i], "--batch-delay-ms") && i + 1 < argc)
      config.scheduler.batching_delay_ns =
          (uint64_t)(std::strtod(argv[++i], nullptr) * 1000000.0);
    else if (!std::strcmp(argv[i], "--queue-limit") && i + 1 < argc)
      config.queue_limit = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--http-threads") && i + 1 < argc)
      http_threads = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--max-bypass") && i + 1 < argc) {
      ++i;
      std::fprintf(stderr, "--max-bypass is deprecated; hardware-blocked requests allow backfill\n");
    }
    else if (!std::strcmp(argv[i], "--mmproj") && i + 1 < argc)
      projector = argv[++i];
    else if (!std::strcmp(argv[i], "--template-variant") && i + 1 < argc)
      template_variant = argv[++i];
    else if (!std::strcmp(argv[i], "--max-images") && i + 1 < argc)
      max_images = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--max-image-bytes") && i + 1 < argc)
      max_image_bytes = std::strtoull(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--max-image-pixels") && i + 1 < argc)
      vision_limits.max_pixels = std::strtoull(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--max-visual-tokens") && i + 1 < argc)
      vision_limits.max_visual_tokens =
          (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--vision-threads") && i + 1 < argc)
      vision_limits.threads = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--max-request-bytes") && i + 1 < argc)
      api_limits.request_bytes = std::strtoull(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--max-messages") && i + 1 < argc)
      api_limits.messages = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--max-message-bytes") && i + 1 < argc)
      api_limits.message_bytes = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--max-output-tokens") && i + 1 < argc)
      api_limits.output_tokens = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--telemetry-dir") && i + 1 < argc)
      telemetry_config.directory = argv[++i];
    else if (!std::strcmp(argv[i], "--telemetry-queue") && i + 1 < argc)
      telemetry_config.queue_events = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--telemetry-rotate-mb") && i + 1 < argc)
      telemetry_config.rotate_bytes = std::strtoull(argv[++i], nullptr, 10) * 1024ull * 1024ull;
    else if (!std::strcmp(argv[i], "--telemetry-retention-files") && i + 1 < argc)
      telemetry_config.retention_files = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--telemetry-flush-ms") && i + 1 < argc)
      telemetry_config.flush_ms = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--telemetry-diagnostic"))
      telemetry_config.diagnostic = true;
    else if (!std::strcmp(argv[i], "--telemetry-compress"))
      telemetry_config.compress_rotated = true;
    else if (!std::strcmp(argv[i], "--no-telemetry"))
      telemetry_config.enabled = false;
    else if (!std::strncmp(argv[i], "--kv-", 5u))
      valid_kv_options = false;
  const auto &kv_policy = capacity_options.policy;
  if (dflash_disabled && (dflash_model || dflash_config)) {
    std::fprintf(stderr, "--no-dflash cannot be combined with explicit DFlash paths\n");
    return 2;
  }
  if ((dflash_model != nullptr) != (dflash_config != nullptr) ||
      dflash_width < 2 || dflash_width > 64) {
    std::fprintf(stderr, "DFlash requires both --dflash-model and --dflash-config, with width 2..64\n");
    return 2;
  }
  if (!valid_kv_options || kv_policy.minimum_tokens < 2048u ||
      (capacity_options.initial_tokens &&
       (capacity_options.initial_tokens<kv_policy.minimum_tokens || capacity_options.initial_tokens>kv_policy.maximum_tokens || capacity_options.initial_tokens%256u)) ||
      kv_policy.maximum_tokens < kv_policy.minimum_tokens ||
      kv_policy.minimum_tokens % 256u || kv_policy.maximum_tokens % 256u ||
      (capacity_options.fixed_tokens &&
       (capacity_options.fixed_tokens < 2048u || capacity_options.fixed_tokens % 256u))) {
    std::fprintf(stderr, "invalid KV options: capacities must be 256-aligned, "
                 "2048..200704 tokens, and minimum must not exceed maximum\n");
    return 2;
  }
  if (!model) {
    std::fprintf(
        stderr,
        "usage: light_server -m MODEL [--host 127.0.0.1] [--port 8081] "
        "[--max-context 200704] [--batch-delay-ms 2] [--queue-limit 256] "
        "[--mmproj FILE] [--max-images 4] "
        "[--max-image-bytes 16777216] [--max-image-pixels 33554432] "
        "[--max-visual-tokens 4096] [--vision-threads 4] "
        "[--template-variant pinned|legacy] "
        "[--dflash-model FILE --dflash-config FILE --dflash-width 16 | --no-dflash] "
        "[--dflash-mode auto|on|off] [--dflash-compensated (diagnostic arithmetic comparison)] "
        "[--kv-min-tokens 65536] [--kv-max-tokens 200704] "
        "[--kv-headroom-mib 1024] [--kv-reserve-mib 512] "
        "[--kv-fixed-tokens N (isolated benchmark; disables budget enforcement)]\n");
    return 2;
  }
  if (template_variant != "pinned" && template_variant != "legacy") {
    std::fprintf(stderr, "--template-variant must be pinned or legacy\n");
    return 2;
  }
  if (!http_threads)
    http_threads = std::min(config.queue_limit, 256u) + 64u;
  if (http_threads < 8u) {
    std::fprintf(stderr, "http-threads must be at least 8\n");
    return 2;
  }
  service app;
  app.dflash_path = dflash_model;
  app.dflash_config_path = dflash_config;
  app.dflash_width = dflash_width;
  app.spec_lanes = dflash_width > 32 || environment_present("LIGHT_DISABLE_DFLASH_PAIR") ? 1 :
      dflash_width > 16 || environment_present("LIGHT_DISABLE_DFLASH_TRIPLE") ? 2 : 3;
  app.dflash_mode = dflash_mode;
  app.dflash_single_mmq = !dflash_compensated;
  app.regular_single_mmq = environment_present("LIGHT_BATCH_MMQ_SINGLE");
  const std::string telemetry_fingerprint = std::string(model) + "|ctx=" +
      std::to_string(config.context_limits.request_tokens) + "|delay=" +
      std::to_string(config.scheduler.batching_delay_ns) + "|lanes=8|template=" +
      template_variant + "|dflash=" + (dflash_model ? dflash_model : "off") +
      "|dflash_width=" + std::to_string(dflash_width) +
      "|dflash_concurrency=" + std::to_string(app.spec_lanes) +
      "|dflash_mode=" + light::dflash_mode_name(dflash_mode) +
      "|dflash_mmq=" + (dflash_compensated ? "compensated" : "single") +
      "|mmq=" + (environment_present("LIGHT_BATCH_MMQ_SINGLE") ? "single" : "compensated");
  if (!app.telemetry.start(telemetry_config, telemetry_fingerprint))
    std::fprintf(stderr, "light_telemetry_start=failed (inference continues)\n");
  if (!max_images || !max_image_bytes) {
    std::fprintf(stderr, "invalid image limits\n");
    return 2;
  }
#ifdef LIGHT_HAS_VISION
  light_status status = app.start(model, config, capacity_options, projector, &vision_limits);
#else
  light_status status = app.start(model, config, capacity_options, projector, nullptr);
#endif
  if (status != LIGHT_OK) {
    std::fprintf(stderr, "light_server_start=%s\n",
                 light_status_string(status));
    app.finish();
    return 3;
  }
  httplib::Server http;
  const char *loaded_name_ptr = nullptr;
  std::string loaded_name =
      light_tokenizer_metadata(&app.model.tokenizer, "general.name", &loaded_name_ptr) == LIGHT_OK
          ? loaded_name_ptr : "light-model";
  const char *chat_template_ptr = nullptr;
  std::string loaded_chat_template =
      light_tokenizer_metadata(&app.model.tokenizer, "tokenizer.chat_template", &chat_template_ptr) == LIGHT_OK
          ? chat_template_ptr : "";
  std::vector<uint32_t> template_fingerprint_input(loaded_chat_template.begin(), loaded_chat_template.end());
  const std::string loaded_template_fingerprint =
      sha256_tokens(template_fingerprint_input, template_fingerprint_input.size());
  const std::string loaded_tokenizer_fingerprint = loaded_name + "|vocab=" +
      std::to_string(app.model.tokenizer.vocabulary_size) + "|eos=" +
      std::to_string(app.model.tokenizer.eos_token);
  http.new_task_queue = [http_threads] {
    return new httplib::ThreadPool(http_threads);
  };
  http.Get("/docs", [&](const httplib::Request &, httplib::Response &r) {
    static constexpr const char docs[] = R"DOC(LIGHT CHAT SERVER

BASE URL
  http://127.0.0.1:8081

OPENAI CLIENT
  Use base_url=http://127.0.0.1:8081/v1 and any non-empty API key.
  Set model to the loaded GGUF general.name value. This server currently uses
  Qwen3.8-27B. A different name returns model_not_found.

TEXT CHAT
  curl http://127.0.0.1:8081/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Hello"}],"max_tokens":128}'

STREAMING CHAT
  curl -N http://127.0.0.1:8081/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"Hello"}],"max_tokens":128,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}'
  The stream uses OpenAI chat.completion.chunk events and ends with data: [DONE].

IMAGE CHAT
  Put one or more data:image/png;base64,... or data:image/jpeg;base64,... URLs
  in user content parts. Vision must be enabled at startup with --mmproj.
  curl http://127.0.0.1:8081/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":[{"type":"text","text":"Describe this image"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBOR..."}}]}],"max_tokens":128}'

MESSAGES AND TOOLS
  Roles: system, developer, user, assistant, and tool. System and developer
  messages can appear anywhere, including after the final user message.
  Each instruction keeps its position and boundary. Leading instructions
  are not merged. Qwen renders developer messages with the system role.
  Generated reasoning/tool instructions use a separate leading system header.
  Text and tool-call history use Light's Qwen ChatML renderer.
  Images are allowed only in user messages. Tool calls require matching results
  even when instructions appear between them.
  Function tools, tool_choice "auto" or "none", and non-streaming generated
  tool_calls are supported. Streaming tool-call generation and forced tool
  choice are rejected. Generated tool calls are checked against the declared
  names and JSON schemas. Invalid or malformed calls return HTTP 422 with
  code invalid_tool_call and are never executed. Reserved model control tokens
  such as <|im_end|> are rejected in client text.
  The server uses the pinned renderer by default. The process option
  --template-variant legacy selects the minimal tool reminder for diagnostics.

SAMPLING
  Supported: temperature (0..2), top_p (0..1, exclusive of 0), top_k,
  presence_penalty (-2..2), and seed. Defaults for this Qwen family are
  temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5. Use
  temperature=0 for greedy deterministic output. n must be 1.

SPECULATIVE DECODE
  Select the draft with --dflash-model FILE --dflash-config FILE.
  --dflash-width defaults to 16 and accepts 2..64. Widths through 16 can
  serve three requests, widths 17..32 serve two, and wider blocks serve one.
  Set LIGHT_DISABLE_DFLASH_TRIPLE=1 to limit each pass to two requests.
  Set LIGHT_DISABLE_DFLASH_PAIR=1 to use one speculative request per pass.
  Use --no-dflash to disable speculative decoding.
  Single-MMQ block arithmetic is the default. --dflash-compensated selects
  compensated arithmetic for diagnostic comparisons. Concurrent requests
  share projections and keep separate draft caches and acceptance decisions.
  --dflash-mode auto switches to regular batching above four runnable waiting
  requests and returns to DFlash when work drains. on/off override this policy.
  Local GET/POST /control/dflash reports or sets {"mode":"auto|on|off"}.
  The draft stays loaded. Mode changes apply at executor boundaries. Text
  requests use ratio rejection with positive-residual correction. Image
  requests use the ordinary target decode path. top_k up to 32 uses GPU
  selection; larger values use CPU selection. /health reports this mode.
  The block verifier has different floating-point rounding from B1 decode;
  exact sampling refers to the verifier's processed probabilities.

THINKING MODE
  Chat completions return generated thinking text in message.reasoning_content.
  Streams send it in delta.reasoning_content. The final answer uses content.
  If generation reaches the token limit during thinking, the response contains
  the partial reasoning and the finish reason is length.
  Thinking is enabled by default. For direct non-thinking output, set the
  OpenAI-compatible field "reasoning_effort":"none". The Qwen/vLLM form
  "chat_template_kwargs":{"enable_thinking":false} is also supported.
  Non-thinking defaults are temperature=0.7, top_p=0.8, top_k=20, and
  presence_penalty=1.5. Explicit sampling fields override these defaults.
  Use reasoning_effort="minimal", "low", "medium", "high", or "xhigh",
  or enable_thinking=true, for thinking mode. Qwen has one thinking mode, so
  these non-none effort names are compatibility aliases, not distinct budgets.

CHAT FIELDS
  model, messages, priority, max_tokens or max_completion_tokens, stream,
  stream_options.include_usage, seed, temperature, top_p, top_k,
  presence_penalty, reasoning_effort, chat_template_kwargs, n, tools,
  tool_choice, parallel_tool_calls, and user.
  Unknown or unsupported fields and malformed combinations return a typed
  OpenAI-style JSON error. Remote image URLs, custom stop sequences, logprobs,
  frequency_penalty, structured output, audio, and image detail other than
  "auto" are not supported.

RESPONSES
  Non-streaming responses use chat.completion with choices, finish_reason,
  usage, and a stable ID. The backend generates the chat completion ID. Normal
  finish reasons are "stop", "length", and "tool_calls".

REQUEST PRIORITY
Ordinary decoding supports eight active requests. DFlash can use fewer lanes.
With eight decoding, a ninth submission can queue. When the waiting queue
fills (default 1024), native and non-streaming chat submissions receive HTTP
429. Streaming chat reports this scheduling failure in the SSE stream.
Both submission endpoints accept priority, an integer from 0 (default) through
4294967295. Higher numbers run first. Equal priorities keep original FIFO
order. A smaller request can start when a higher-ranked waiter cannot fit in
free KV. If no waiter fits, lower-priority decoding can pause and resume at an
executor boundary. The request ID, output history, and stream stay intact.
GET /v1/requests lists active work and waiters with priority and queue_position
(1 is first). Send a distinct X-Request-ID and match it to client_request_id in the list.
Completion responses do not guarantee an echo of the caller's header.
PATCH /v1/requests/{request_id} with {"priority":50} to change a live request.
Use the numeric request_id from the list or the native async submission.

RAW GENERATION
  curl http://127.0.0.1:8081/v1/generate -H "Content-Type: application/json" -d '{"prompt":"The capital of France is","max_generated_tokens":8,"total_context_tokens":512,"wait":true}'
  With wait=false, poll GET /v1/requests/{id}. Cancel with
  DELETE /v1/requests/{id}. This endpoint uses raw prompts and greedy sampling.

OPERATIONS
  GET /health returns readiness, the startup-sized static KV capacity, the
  current per-request limit, and vision state. HTTP 503 indicates capacity
  pressure or unavailable residency evidence. The default minimum is 65536
  tokens and the ceiling is 200704; 1 GiB headroom plus a 512 MiB reserve is
  kept for other allocations at startup. The pool is frozen before listening;
  serving only suballocates requests inside it. Runtime monitoring retains the
  1 GiB headroom but does not charge the startup reserve again. Persistent
  pressure pauses admissions and drains live requests, then exits with code
  75 so the supervisor can restart and size a new pool. Invalid budgets pause
  inference; a 10-second failure fails retained jobs with HTTP 503. There is
  no live KV growth, shrink, or quarantine allocation.
  GET /metrics includes adapter-budget and startup resize diagnostics,
  plus queue, KV,
  prefill, decode, chat-template, tokenization, vision, cancellation, finish,
  position, and accounting metrics. POST /shutdown stops the process.

DEFAULT LIMITS AND STARTUP
  A request may use the full 200704-token engine pool. Prompt, template,
  control, visual, and generated positions all count toward that one limit.
  If max_tokens is omitted, generation starts with up to 1024 tokens of
  output space and grows in 1024-token blocks within the effective limit.
  Under pool pressure the lowest-priority decode pauses. Newest yields on ties.
  Explicit output budgets reserve space up front. On the native endpoint a
  total_context_tokens ceiling alone also allows output to grow in blocks.
  Explicit output limits and operator limits still apply. Other defaults are 128 messages, 1 MiB per
  message, 8 MiB request body, 4 images, 16 MiB per image, 32 Mi pixels, and
  4096 visual tokens.
  light_server -m MODEL [--host 127.0.0.1] [--port 8081] [--mmproj FILE]
    [--max-context N] [--max-output-tokens N] [--max-request-bytes N]
    [--max-messages N] [--max-message-bytes N] [--max-images N]
    [--max-image-bytes N] [--max-image-pixels N] [--max-visual-tokens N]
    [--vision-threads N] [--batch-delay-ms N] [--queue-limit N]
  Omit --mmproj for text-only operation; vision components are then not loaded.
  Capacity controls: --kv-min-tokens N --kv-max-tokens N
    --kv-headroom-mib N --kv-reserve-mib N.
  --kv-fixed-tokens N is for isolated benchmarks only: it disables residency
  enforcement but retains budget diagnostics and the frozen-pool contract.
)DOC";
    r.set_content(docs, "text/plain; charset=utf-8");
  });
  http.Get("/health", [&](const httplib::Request &, httplib::Response &r) {
    const uint64_t failure_age = app.last_inference_failure_ns.load()
                                     ? now_ns() - app.last_inference_failure_ns.load()
                                     : UINT64_MAX;
    const bool degraded = app.consecutive_inference_failures.load() >= 3u &&
                          failure_age < 60000000000ull;
    const bool ready = app.kv_ready && !degraded;
    json body{{"status", ready ? "ok" : "degraded"},
              {"ready", ready},
              {"kv_capacity_tokens", app.kv_capacity.load()},
              {"max_context_tokens", app.context_limit()},
              {"kv_residency", app.kv_metrics()},
              {"consecutive_inference_failures",
               app.consecutive_inference_failures.load()},
              {"last_inference_failure_age_ns",
               failure_age == UINT64_MAX ? json(nullptr) : json(failure_age)},
              {"vision_enabled", false},
              {"dflash_enabled", app.dflash_enabled.load()},
              {"dflash_loaded", app.draft != nullptr},
              {"dflash", app.dflash_status()},
              {"dflash_width", app.draft ? app.dflash_width : 0},
              {"dflash_sampling", app.dflash_enabled ? "ratio_rejection" : "disabled"},
              {"block_mmq_policy", app.dflash_status()["block_mmq_policy"]},
              {"request_concurrency", app.dflash_enabled ? app.spec_lanes : 8}};
#ifdef LIGHT_HAS_VISION
    body["vision_enabled"] = app.vision.internal != nullptr;
    body["vision_artifact"] =
        app.vision.internal ? app.vision.artifact : "";
#endif
    r.status = ready ? 200 : 503;
    r.set_content(body.dump(), "application/json");
  });
  http.Get("/control/dflash", [&](const httplib::Request &req, httplib::Response &res) {
    if (req.remote_addr != "127.0.0.1" && req.remote_addr != "::1") {
      res.status = 403; res.set_content("{\"error\":\"local_control_only\"}", "application/json"); return;
    }
    res.set_content(app.dflash_status().dump(), "application/json");
  });
  http.Post("/control/dflash", [&](const httplib::Request &req, httplib::Response &res) {
    if (req.remote_addr != "127.0.0.1" && req.remote_addr != "::1") {
      res.status = 403; res.set_content("{\"error\":\"local_control_only\"}", "application/json"); return;
    }
    const auto body = json::parse(req.body, nullptr, false);
    light::dflash_mode mode;
    if (!body.is_object() || body.size() != 1 || !body.contains("mode") ||
        !body["mode"].is_string() ||
        !light::parse_dflash_mode(body["mode"].get<std::string>(), mode)) {
      res.status = 400; res.set_content("{\"error\":\"mode must be auto, on, or off\"}", "application/json"); return;
    }
    if (!app.draft && mode != light::dflash_mode::off) {
      res.status = 409; res.set_content("{\"error\":\"DFlash was not loaded at startup\"}", "application/json"); return;
    }
    app.dflash_mode = mode;
    app.wake.notify_all();
    res.status = 202;
    res.set_content(app.dflash_status().dump(), "application/json");
  });
  http.Post("/v1/chat/completions", [&](const httplib::Request &req,
                                         httplib::Response &res) {
    const std::string rid = request_id();
    const uint64_t http_begin = now_ns();
    app.telemetry.emit("http_request_received", 0,
      {{"request_key", rid}, {"method", "POST"}, {"path", "/v1/chat/completions"},
       {"content_bytes", req.body.size()}});
    ++app.chat_requests;
    res.set_header("x-request-id", rid);
    try {
      if (!app.kv_ready)
        throw light_openai::api_error(503, "GPU capacity is unavailable.",
                                      "server_error", "service_unavailable");
      app.telemetry.emit("validation_started", 0, {{"request_key", rid}});
      if (req.body.size() > api_limits.request_bytes)
        throw light_openai::api_error(413, "Request exceeds the configured byte limit.",
                                      "invalid_request_error", "request_too_large");
      const uint64_t template_begin = now_ns();
      app.telemetry.emit("template_construction_started", 0, {{"request_key", rid}});
      light_openai::parsed chat = light_openai::parse(
          json::parse(req.body), api_limits, loaded_name, template_variant);
      const uint64_t template_ns = now_ns() - template_begin;
      app.telemetry.emit("validation_completed", 0, {{"request_key", rid}, {"status", "ok"}});
      app.telemetry.emit("template_construction_completed", 0,
                         {{"request_key", rid}, {"duration_ns", template_ns},
                          {"rendered_bytes", chat.prompt.size()}});
      app.chat_template_ns += template_ns;
      multimodal_input multimodal;
      std::vector<uint32_t> tokens;
      const uint64_t tokenize_begin = now_ns();
      app.telemetry.emit("tokenization_started", 0, {{"request_key", rid}});
      if (!chat.images.empty()) {
        const uint64_t image_begin = now_ns();
        app.telemetry.emit("image_decoding_started", 0,
                           {{"request_key", rid}, {"image_count", chat.images.size()}});
        std::vector<std::vector<uint8_t>> images;
        uint64_t total_bytes = 0;
        for (const std::string &encoded : chat.images) {
          std::vector<uint8_t> bytes; std::string error;
          if (!decode_image_json(encoded, max_image_bytes, bytes, error))
            throw light_openai::api_error(400, error, "invalid_request_error", "invalid_image", "messages");
          total_bytes += bytes.size();
          if (total_bytes > max_image_bytes * max_images)
            throw light_openai::api_error(400, "Request exceeds the aggregate image limit.", "invalid_request_error", "images_too_large", "messages");
          images.push_back(std::move(bytes));
        }
        app.telemetry.emit("image_decoding_completed", 0,
                           {{"request_key", rid}, {"duration_ns", now_ns() - image_begin},
                            {"decoded_bytes", total_bytes}});
#ifdef LIGHT_HAS_VISION
        std::string error;
        if (!app.build_multimodal(chat.prompt, images, multimodal, error, true)) {
          if (error.find("busy") != std::string::npos)
            res.set_header("Retry-After", "5");
          throw light_openai::api_error(error.find("busy") != std::string::npos ||
                                        error == "gpu_capacity_unavailable" ? 503 : 400,
                                        error, "invalid_request_error", "vision_error", "messages");
        }
        tokens = std::move(multimodal.tokens);
        app.telemetry.emit("image_preprocessing_completed", 0,
                           {{"request_key", rid}, {"duration_ns", multimodal.preprocess_ns},
                            {"visual_positions", multimodal.visual_positions}});
        app.telemetry.emit("image_encoding_completed", 0,
                           {{"request_key", rid}, {"duration_ns", multimodal.encode_ns},
                            {"cache_hits", multimodal.cache_hits},
                            {"cache_lookup_ns", multimodal.cache_lookup_ns}});
#else
        throw light_openai::api_error(400, "This server was built without vision support.", "invalid_request_error", "vision_unavailable", "messages");
#endif
      } else {
        uint32_t count = 0; light_status status = light_tokenize_special(&app.model.tokenizer, chat.prompt.c_str(), nullptr, 0, &count, 0);
        if (status != LIGHT_ERR_NOMEM) throw light_openai::api_error(400, "Chat prompt tokenization failed.", "invalid_request_error", "tokenization_failed");
        tokens.resize(count); status = light_tokenize_special(&app.model.tokenizer, chat.prompt.c_str(), tokens.data(), count, &count, 0);
        if (status != LIGHT_OK) throw light_openai::api_error(400, "Chat prompt tokenization failed.", "invalid_request_error", "tokenization_failed");
      }
      const uint64_t tokenization_ns = now_ns() - tokenize_begin;
      app.telemetry.emit("tokenization_completed", 0,
                         {{"request_key", rid}, {"duration_ns", tokenization_ns},
                          {"token_count", tokens.size()}});
      app.chat_tokenization_ns += tokenization_ns;
      const uint32_t prompt_tokens = (uint32_t)tokens.size();
      uint32_t control_positions = 0u;
      for (const char *control : {"<|im_start|>", "<|im_end|>", "<|vision_start|>",
                                  "<|vision_end|>", "<|image_pad|>", "<think>", "</think>"}) {
        uint32_t control_id = UINT32_MAX;
        if (light_token_lookup(&app.model.tokenizer, control, &control_id) == LIGHT_OK)
          control_positions += (uint32_t)std::count(tokens.begin(), tokens.end(), control_id);
      }
      const uint32_t observed_text_positions =
          prompt_tokens >= multimodal.visual_positions + control_positions
              ? prompt_tokens - multimodal.visual_positions - control_positions : 0u;
      json position_boundaries = multimodal.positions;
      const uint32_t current_context_limit = app.context_limit();
      if (prompt_tokens >= current_context_limit ||
          (chat.maximum_explicit &&
           chat.maximum > current_context_limit - prompt_tokens))
        throw light_openai::api_error(400, "The chat template, images, and requested output exceed the context limit.", "invalid_request_error", "context_length_exceeded");
      const uint32_t maximum = chat.maximum_explicit ? chat.maximum :
        std::min(current_context_limit - prompt_tokens, api_limits.output_tokens);
      auto j = app.submit(std::move(tokens), maximum, prompt_tokens + maximum, !chat.maximum_explicit,
                          chat.seed, std::move(multimodal.embeddings),
                          std::move(multimodal.embedding_mask), std::move(multimodal.positions),
                          multimodal.next_position, observed_text_positions,
                          multimodal.visual_positions, multimodal.image_count,
                          multimodal.decode_ns, multimodal.preprocess_ns,
                          multimodal.encode_ns, false, chat.temperature,
                          chat.top_p, chat.top_k, chat.presence_penalty,
                          chat.priority, req.get_header_value("X-Request-ID"),
                          {{"request_kind", "chat"}, {"original_request", json::parse(req.body)},
                           {"request_key", rid},
                           {"rendered_prompt", chat.prompt},
                           {"template_position_count", prompt_tokens},
                           {"control_position_count", control_positions},
                           {"text_position_count", observed_text_positions},
                           {"visual_position_count", multimodal.visual_positions},
                           {"image_control_boundaries", position_boundaries},
                           {"sampling", {{"seed", chat.seed}, {"temperature", chat.temperature},
                             {"top_p", chat.top_p}, {"top_k", chat.top_k},
                             {"presence_penalty", chat.presence_penalty}}},
                           {"reasoning_mode", chat.enable_thinking ? "thinking" : "none"},
                           {"stop_sequences", json::array()},
                           {"model_fingerprint", app.telemetry.fingerprint()},
                           {"tokenizer_fingerprint", loaded_tokenizer_fingerprint},
                           {"template_fingerprint", loaded_template_fingerprint},
                           {"template_renderer", chat.template_renderer},
                           {"template_contract", light_openai::template_contract_revision},
                           {"chat_template_source", loaded_chat_template},
                           {"output_limit", maximum}});
      std::unique_lock<std::mutex> lock(j->mutex);
      j->changed.wait(lock, [&] { return j->submitted || j->done; });
      chat_output_reader output(app.model.tokenizer, chat.enable_thinking);
      if (!chat.stream) {
        while (!j->done) {
          j->changed.wait_for(lock, std::chrono::milliseconds(20));
          if (req.is_connection_closed()) { j->cancel = true; app.wake.notify_one(); return; }
        }
        if (!j->error.empty()) {
          const int status = generation_error_status(j->error);
          throw light_openai::api_error(
              status, j->error,
              status == 429 ? "rate_limit_error" : "server_error",
              status == 429 ? "server_overloaded" :
              (status == 503 ? "service_unavailable" : "inference_failed"));
        }
        const uint32_t completion_tokens = (uint32_t)j->generated.size();
        std::string finish = j->finish_reason;
        json message{{"role", "assistant"}, {"content", ""}, {"refusal", nullptr}};
        std::string text;
        while (const char *field = output.next(app.model.tokenizer, *j, text))
          message[field] = std::move(text);
        lock.unlock();
        const auto &generated_text = message["content"].get_ref<const std::string &>();
        json calls; std::string assistant_content, tool_error;
        const light_tool_protocol::output_kind tool_result = light_tool_protocol::parse_output(
            generated_text, chat.has_tools ? chat.tools : std::vector<light_openai::tool_definition>{},
            chat.parallel_tool_calls, calls, assistant_content, tool_error);
        if (tool_result == light_tool_protocol::output_kind::malformed) {
          ++app.chat_tool_rejections;
          app.telemetry.emit("tool_call_rejected", j->id,
                             {{"request_key", rid}, {"reason", tool_error},
                              {"generated_tokens", completion_tokens}}, true);
          throw light_openai::api_error(
              422, "Model produced an invalid tool call: " + tool_error,
              "server_error", "invalid_tool_call");
        }
        const bool called_tool = tool_result == light_tool_protocol::output_kind::valid;
        if (called_tool) app.chat_tool_calls += calls.size();
        if (called_tool) {
          message["content"] = assistant_content.empty() ? json(nullptr) : json(assistant_content);
          message["tool_calls"] = calls;
          finish = "tool_calls";
        }
        if (finish == "stop") ++app.chat_finish_stop; else ++app.chat_finish_length;
        res.set_content(json{{"id", rid}, {"object", "chat.completion"},
          {"created", (uint64_t)std::time(nullptr)}, {"model", loaded_name},
          {"choices", json::array({{{"index", 0}, {"message", message},
            {"logprobs", nullptr}, {"finish_reason", finish}}})},
          {"usage", {{"prompt_tokens", prompt_tokens}, {"completion_tokens", completion_tokens},
                     {"total_tokens", prompt_tokens + completion_tokens}}},
          {"system_fingerprint", nullptr},
          {"light_metrics", {{"chat_template_ns", template_ns}, {"tokenization_ns", tokenization_ns},
                             {"text_positions", j->text_positions}, {"visual_positions", j->visual_positions}}}}.dump(-1, ' ', false, json::error_handler_t::replace),
          "application/json");
        app.telemetry.emit("http_response_closed", j->id,
                           {{"request_key", rid}, {"stream", false}, {"status", 200},
                            {"duration_ns", now_ns() - http_begin}}, true);
        return;
      }
      lock.unlock();
      res.set_header("Cache-Control", "no-cache");
      res.set_header("X-Accel-Buffering", "no");
      res.set_chunked_content_provider("text/event-stream",
        [&, j, rid, loaded_name, prompt_tokens, include_usage = chat.include_usage,
         output = std::move(output), first = true,
         last_event_ns = now_ns()](size_t, httplib::DataSink &sink) mutable {
          try {
          if (!sink.is_writable()) { j->cancel = true; app.wake.notify_one(); return false; }
          json chunk{{"id", rid}, {"object", "chat.completion.chunk"},
                     {"created", (uint64_t)std::time(nullptr)}, {"model", loaded_name},
                     {"system_fingerprint", nullptr}};
          std::unique_lock<std::mutex> guard(j->mutex);
          if (first) {
            first = false; chunk["choices"] = json::array({{{"index", 0}, {"delta", {{"role", "assistant"}, {"content", ""}}}, {"logprobs", nullptr}, {"finish_reason", nullptr}}});
          } else {
            j->changed.wait_for(guard, std::chrono::milliseconds(50), [&] { return output.sent < j->generated.size() || j->done; });
            std::string piece;
            if (const char *field = output.next(app.model.tokenizer, *j, piece)) {
              chunk["choices"] = json::array({{{"index", 0}, {"delta", {{field, std::move(piece)}}}, {"logprobs", nullptr}, {"finish_reason", nullptr}}});
            }
            if (!chunk.contains("choices") && !j->done) {
              const uint64_t current_ns = now_ns();
              if (current_ns - last_event_ns < 1000000000ull)
                return true;
              const char keepalive[] = ": keepalive\n\n";
              last_event_ns = current_ns;
              return sink.write(keepalive, sizeof(keepalive) - 1u);
            }
            if (!chunk.contains("choices")) {
              if (!j->error.empty()) {
                json failure{{"error", {{"message", j->error},
                                         {"type", "server_error"},
                                         {"code", "generation_failed"},
                                         {"request_id", rid}}}};
                std::string data = "data: " + json_text(failure) + "\n\n";
                if (!sink.write(data.data(), data.size())) return false;
                const char done[] = "data: [DONE]\n\n";
                sink.write(done, sizeof(done) - 1); sink.done(); return false;
              }
              chunk["choices"] = json::array({{{"index", 0}, {"delta", json::object()}, {"logprobs", nullptr}, {"finish_reason", j->finish_reason}}});
              std::string data = "data: " + json_text(chunk) + "\n\n";
              if (!sink.write(data.data(), data.size())) return false;
              if (include_usage) {
                json usage = chunk; usage["choices"] = json::array();
                usage["usage"] = {{"prompt_tokens", prompt_tokens}, {"completion_tokens", j->generated.size()}, {"total_tokens", prompt_tokens + j->generated.size()}};
                data = "data: " + json_text(usage) + "\n\n";
                if (!sink.write(data.data(), data.size())) return false;
              }
              const char done[] = "data: [DONE]\n\n"; sink.write(done, sizeof(done) - 1); sink.done(); return false;
            }
          }
          std::string data = "data: " + json_text(chunk) + "\n\n";
          last_event_ns = now_ns();
          const bool wrote = sink.write(data.data(), data.size());
          app.telemetry.emit("http_stream_chunk_emitted", j->id,
                             {{"bytes", data.size()}, {"success", wrote},
                              {"request_key", rid}});
          return wrote;
          } catch (const std::exception &e) {
            std::fprintf(stderr,
                         "light_stream event=provider_exception id=%llu "
                         "message=%s\n",
                         (unsigned long long)j->id, e.what());
            j->cancel = true;
            app.wake.notify_one();
            const char failure[] =
                "data: {\"error\":{\"message\":\"stream_provider_failed\","
                "\"type\":\"server_error\","
                "\"code\":\"stream_provider_failed\"}}\n\n"
                "data: [DONE]\n\n";
            if (sink.is_writable()) sink.write(failure, sizeof(failure) - 1u);
            sink.done();
            return false;
          } catch (...) {
            std::fprintf(stderr,
                         "light_stream event=provider_exception id=%llu "
                         "message=unknown\n",
                         (unsigned long long)j->id);
            j->cancel = true;
            app.wake.notify_one();
            sink.done();
            return false;
          }
        }, [j, &app, rid, http_begin](bool success) {
          app.telemetry.emit("http_response_closed", j->id,
                             {{"request_key", rid}, {"stream", true}, {"success", success},
                              {"duration_ns", now_ns() - http_begin}}, true);
          if (!success && !j->done) { ++app.chat_streaming_cancellations; j->cancel = true; app.wake.notify_one(); }
        });
    } catch (const light_openai::api_error &e) {
      ++app.chat_validation_failures;
      app.telemetry.emit("validation_completed", 0,
                         {{"request_key", rid}, {"status", "error"}, {"error", e.what()}}, true);
      res.status = e.status; res.set_content(light_openai::error_body(e, rid).dump(), "application/json");
    } catch (const json::exception &e) {
      ++app.chat_validation_failures;
      light_openai::api_error error(400, std::string("Invalid JSON request: ") + e.what(), "invalid_request_error", "invalid_json");
      res.status = 400; res.set_content(light_openai::error_body(error, rid).dump(), "application/json");
      app.telemetry.emit("validation_completed", 0,
                         {{"request_key", rid}, {"status", "error"}, {"error", e.what()}}, true);
    } catch (const std::exception &e) {
      light_openai::api_error error(
          500, std::string("Chat request failed: ") + e.what(),
          "server_error", "internal_error");
      res.status = 500;
      res.set_content(light_openai::error_body(error, rid).dump(),
                      "application/json");
    } catch (...) {
      light_openai::api_error error(
          500, "Chat request failed with an unknown internal error.",
          "server_error", "internal_error");
      res.status = 500;
      res.set_content(light_openai::error_body(error, rid).dump(),
                      "application/json");
    }
    if (res.status >= 400)
      app.telemetry.emit("http_response_closed", 0,
                         {{"request_key", rid}, {"stream", false}, {"status", res.status},
                          {"duration_ns", now_ns() - http_begin}}, true);
  });
  http.Post(
      "/v1/generate", [&](const httplib::Request &req, httplib::Response &res) {
        if (!app.kv_ready) {
          res.status = 503;
          res.set_content(error_json("gpu_capacity_unavailable").dump(), "application/json");
          return;
        }
        try {
          json body = json::parse(req.body);
          const uint32_t priority = body.contains("priority") ? light_openai::parse_priority(body["priority"]) : 0u;
          std::string prompt = body.at("prompt").get<std::string>();
          uint32_t maximum = body.value("max_generated_tokens", 0u);
          uint32_t budget = body.value("total_context_tokens", 0u);
          if (body.contains("max_generated_tokens") && !maximum)
            throw std::runtime_error("max_generated_tokens must be positive");
          multimodal_input multimodal;
          std::vector<uint32_t> tokens;
          if (body.contains("images")) {
            if (!body["images"].is_array() || body["images"].empty() ||
                body["images"].size() > max_images)
              throw std::runtime_error(
                  "images must be a non-empty array within max-images");
            std::vector<std::vector<uint8_t>> images;
            uint64_t total_bytes = 0u;
            for (const json &image : body["images"]) {
              std::vector<uint8_t> bytes;
              std::string error;
              if (!decode_image_json(image, max_image_bytes, bytes, error)) {
                app.vision_failures++;
                throw std::runtime_error(error);
              }
              total_bytes += bytes.size();
              if (total_bytes > max_image_bytes * max_images)
                throw std::runtime_error(
                    "request exceeds aggregate encoded image limit");
              images.emplace_back(std::move(bytes));
            }
#ifdef LIGHT_HAS_VISION
            std::string error;
            if (!app.build_multimodal(prompt, images, multimodal, error)) {
              if (error == "vision preprocessing capacity is busy" ||
                  error == "gpu_capacity_unavailable") {
                res.status = 503;
                res.set_header("Retry-After", "5");
              } else
                res.status = 422;
              res.set_content(error_json(error).dump(), "application/json");
              return;
            }
            tokens = std::move(multimodal.tokens);
#else
            throw std::runtime_error("vision support is not built");
#endif
          } else {
            uint32_t count = 0u;
            light_status s = light_tokenize(&app.model.tokenizer,
                                            prompt.c_str(), nullptr, 0u,
                                            &count, 0);
            if (s != LIGHT_ERR_NOMEM)
              throw std::runtime_error(light_status_string(s));
            tokens.resize(count);
            s = light_tokenize(&app.model.tokenizer, prompt.c_str(),
                               tokens.data(), count, &count, 0);
            if (s != LIGHT_OK)
              throw std::runtime_error(light_status_string(s));
          }
          const uint32_t count = (uint32_t)tokens.size();
          if (!body.contains("total_context_tokens"))
            budget = maximum && maximum <= UINT32_MAX - count ? count + maximum : app.context_limit();
          if (!body.contains("max_generated_tokens") && budget > count)
            maximum = std::min(budget - count, api_limits.output_tokens);
          if (!maximum)
            throw std::runtime_error("prompt leaves no generation space");
          if (maximum > api_limits.output_tokens)
            throw std::runtime_error("max_generated_tokens exceeds operator limit");
          if (budget < count || maximum > budget - count)
            throw std::runtime_error(
                "total_context_tokens is smaller than prompt plus completion");
          if (budget > app.context_limit())
            throw std::runtime_error("total_context_tokens exceeds current KV capacity");
          auto j = app.submit(std::move(tokens), maximum, budget,
                              !body.contains("max_generated_tokens"),
                              body.value("seed", 0ull),
                              std::move(multimodal.embeddings),
                              std::move(multimodal.embedding_mask),
                              std::move(multimodal.positions),
                              multimodal.next_position,
                              multimodal.text_positions,
                              multimodal.visual_positions,
                              multimodal.image_count,
                              multimodal.decode_ns,
                              multimodal.preprocess_ns,
                              multimodal.encode_ns,
                              body.value("ignore_eos", false), 0.0, 1.0, 1u, 0.0,
                              priority, req.get_header_value("X-Request-ID"),
                              {{"request_kind", "generate"}, {"original_request", body},
                               {"rendered_prompt", prompt}, {"output_limit", maximum},
                               {"sampling", {{"seed", body.value("seed", 0ull)}}}});
          std::unique_lock<std::mutex> lock(j->mutex);
          const bool wait = body.value("wait", false);
          j->changed.wait(lock, [&] { return j->submitted || j->done; });
          if (!wait && !j->done) {
            res.status = 202;
            res.set_content(
                json{{"request_id", j->id}, {"status", "accepted"}}.dump(),
                "application/json");
            return;
          }
          while (!j->done) {
            j->changed.wait_for(lock, std::chrono::milliseconds(20));
            if (req.is_connection_closed()) {
              j->cancel = true;
              app.wake.notify_one();
              return;
            }
          }
          if (!j->error.empty()) {
            res.status = generation_error_status(j->error);
            res.set_content(error_json(j->error).dump(), "application/json");
            return;
          }
          lock.unlock();
          light_server_request completed{};
          const bool has_completed = app.snapshot(j->id, completed);
          const uint64_t ttft_ns =
              has_completed && completed.decode_begin_ns
                  ? completed.decode_begin_ns - completed.submitted_ns
                  : 0u;
          const uint64_t end_to_end_ns =
              has_completed && completed.terminal_ns
                  ? completed.terminal_ns - completed.submitted_ns
                  : 0u;
          res.set_content(json_text(json{{"request_id", j->id},
                                         {"text", j->text},
                                         {"generated_tokens", j->generated},
                                         {"ttft_ns", ttft_ns},
                                         {"end_to_end_ns", end_to_end_ns},
                                         {"text_positions", j->text_positions},
                                         {"visual_positions", j->visual_positions},
                                         {"image_count", j->image_count},
                                         {"image_decode_ns", j->image_decode_ns},
                                         {"vision_preprocess_ns", j->vision_preprocess_ns},
                                         {"vision_encode_ns", j->vision_encode_ns},
                                         {"multimodal_prefill_ns", j->multimodal_prefill_ns}}),
                          "application/json");
        } catch (const std::exception &e) {
          res.status = 400;
          res.set_content(error_json(e.what()).dump(), "application/json");
        }
      });
  http.Get("/v1/requests", [&](const httplib::Request &, httplib::Response &res) {
    res.set_content(app.live_requests().dump(), "application/json");
  });
  http.Patch(R"(/v1/requests/(\d+))", [&](const httplib::Request &req, httplib::Response &res) {
    const auto id = std::strtoull(req.matches[1].str().c_str(), nullptr, 10);
    const auto body = json::parse(req.body, nullptr, false);
    try {
      if (!body.is_object() || body.size() != 1 || !body.contains("priority"))
        throw light_openai::api_error(400, "Expected an object with one priority field.");
      const auto priority = light_openai::parse_priority(body["priority"]);
      const auto status = app.set_priority(id, priority);
      if (status != LIGHT_OK) {
        res.status = status == LIGHT_ERR_ARGUMENT ? 404 : 409;
        const char *code = res.status == 404 ? "request_not_found" : "request_inactive";
        res.set_content(json{{"error", {{"message", code}, {"code", code}}}}.dump(), "application/json");
        return;
      }
      res.set_content(json{{"request_id", id}, {"priority", priority}}.dump(), "application/json");
    } catch (const light_openai::api_error &e) {
      res.status = e.status;
      res.set_content(light_openai::error_body(e, std::to_string(id)).dump(), "application/json");
    }
  });
  http.Get(R"(/v1/requests/(\d+))", [&](const httplib::Request &req,
                                        httplib::Response &res) {
    uint64_t id = std::strtoull(req.matches[1].str().c_str(), nullptr, 10);
    auto j = app.find(id);
    if (!j) {
      res.status = 404;
      res.set_content(error_json("request_not_found").dump(),
                      "application/json");
      return;
    }
    light_server_request snapshot{};
    const bool has_snapshot = app.snapshot(id, snapshot);
    std::lock_guard<std::mutex> lock(j->mutex);
    std::string status = j->done ? (j->error.empty() ? "completed" : j->error)
                         : has_snapshot ? state_name(snapshot.descriptor.state)
                                        : "running";
    json body{{"request_id", id},
              {"status", status},
              {"text", j->text},
              {"generated_tokens", j->generated}};
    if (has_snapshot) {
      body["priority"] = snapshot.priority;
      body["paused"] = snapshot.descriptor.state == LIGHT_REQUEST_WAITING && snapshot.descriptor.generated_tokens > 0;
      body["kv_base_token"] = snapshot.descriptor.kv_base;
      body["reserved_tokens"] = snapshot.descriptor.reserved_tokens;
      body["private_reservation_tokens"] = snapshot.descriptor.reserved_tokens - snapshot.shared_tokens;
      body["shared_prefix_tokens"] = snapshot.shared_tokens;
      body["requested_tokens"] = snapshot.descriptor.requested_tokens;
      body["elastic_output"] = bool(snapshot.elastic_output);
      body["max_generated_tokens"] = snapshot.descriptor.max_generated_tokens;
      body["context_tokens"] = snapshot.descriptor.context_tokens;
      body["physical_lane"] = snapshot.descriptor.physical_lane;
      body["waiting_ns"] = snapshot.admitted_ns
                               ? snapshot.admitted_ns - snapshot.submitted_ns
                               : now_ns() - snapshot.submitted_ns;
      const uint64_t decode_ns =
          snapshot.terminal_ns && snapshot.decode_begin_ns
              ? snapshot.terminal_ns - snapshot.decode_begin_ns
              : 0u;
      body["decode_ns"] = decode_ns;
      const uint64_t decoded_tokens =
          j->generated.empty() ? 0u : j->generated.size() - 1u;
      body["token_throughput"] =
          decode_ns ? 1e9 * decoded_tokens / decode_ns : 0.0;
      body["ttft_ns"] = snapshot.decode_begin_ns
                            ? snapshot.decode_begin_ns - snapshot.submitted_ns
                            : 0u;
      body["end_to_end_ns"] = snapshot.terminal_ns
                                  ? snapshot.terminal_ns - snapshot.submitted_ns
                                  : 0u;
    }
    body["text_positions"] = j->text_positions;
    body["visual_positions"] = j->visual_positions;
    body["image_count"] = j->image_count;
    body["image_decode_ns"] = j->image_decode_ns;
    body["vision_preprocess_ns"] = j->vision_preprocess_ns;
    body["vision_encode_ns"] = j->vision_encode_ns;
    body["multimodal_prefill_ns"] = j->multimodal_prefill_ns;
    res.set_content(json_text(body), "application/json");
  });
  http.Delete(R"(/v1/requests/(\d+))", [&](const httplib::Request &req,
                                           httplib::Response &res) {
    uint64_t id = std::strtoull(req.matches[1].str().c_str(), nullptr, 10);
    auto j = app.find(id);
    if (!j) {
      res.status = 404;
      res.set_content(error_json("request_not_found").dump(),
                      "application/json");
      return;
    }
    app.telemetry.emit("cancellation_requested", id,
                       {{"source", "http_delete"}}, true);
    j->cancel = true;
    app.wake.notify_one();
    res.set_content(
        json{{"request_id", id}, {"status", "cancellation_requested"}}.dump(),
        "application/json");
  });
  http.Get("/metrics", [&](const httplib::Request &, httplib::Response &res) {
    light_server_metrics m = app.metrics();
    const light_telemetry_stats telemetry = app.telemetry.stats();
    json cohorts = json::object();
    json queued = json::array();
    for (uint32_t i = 0; i < m.queue_entries_count; ++i) {
      const light_server_queue_metric &q = m.queue_entries[i];
      queued.push_back({{"request_id", q.request_id},
                        {"priority", q.priority}, {"prompt_tokens", q.prompt_tokens},
                        {"max_generated_tokens", q.max_generated_tokens},
                        {"requested_tokens", q.requested_tokens},
                        {"reserved_tokens", q.reserved_tokens},
                        {"bypass_count", q.bypass_count},
                        {"fits_largest_free", q.fits_largest_free != 0u}});
    }
    const char *admission_block_reason =
        !m.runnable_queue_depth ? "no_runnable_requests"
        : !m.free_lane_slots ? "lane_limit"
        : !m.queued_fit_count ? "insufficient_contiguous_context"
        : "admission_pending";
    uint64_t executor_ns = 0u, useful_tokens = 0u, physical_tokens = 0u;
    static const char *blocker_names[] = {"lane_cap", "total_kv_capacity",
      "contiguous_span_fragmentation", "head_of_line_policy", "bypass_limit",
      "prefill_concurrency_policy", "scheduler_delay", "cancellation_cleanup",
      "compaction", "other"};
    static const char *stall_names[] = {"batching_delay", "prefill", "compaction",
                                        "synchronization", "cancellation", "other"};
    json blocker_metrics = json::object(), stall_metrics = json::object();
    for (uint32_t i = 0; i < 10u; ++i)
      blocker_metrics[blocker_names[i]] = {{"count", app.admission_blocker_count[i].load()},
                                          {"duration_ns", app.admission_blocker_ns[i].load()}};
    for (uint32_t i = 0; i < 6u; ++i)
      stall_metrics[stall_names[i]] = {{"count", app.decode_stall_count[i].load()},
                                      {"duration_ns", app.decode_stall_ns[i].load()}};
    for (uint32_t active = 1; active <= LIGHT_MAX_ROWS; active++) {
      if (m.cohort_steps[active] == 0u)
        continue;
      executor_ns += m.cohort_executor_ns[active];
      useful_tokens += m.cohort_useful_tokens[active];
      physical_tokens += m.cohort_physical_tokens[active];
      cohorts[std::to_string(active)] =
          json{{"steps", m.cohort_steps[active]},
               {"executor_ns", m.cohort_executor_ns[active]},
               {"useful_tokens", m.cohort_useful_tokens[active]},
               {"physical_tokens", m.cohort_physical_tokens[active]}};
    }
    res.set_content(
        json{{"dflash", app.dflash_status()},
             {"kv_total_tokens", m.kv_total_tokens},
             {"kv_high_water_tokens", m.kv_high_water_tokens},
             {"kv_residency", app.kv_metrics()},
             {"kv_free_tokens", m.kv_free_tokens},
             {"kv_largest_free_tokens", m.kv_largest_free_tokens},
             {"queue_depth", m.queue_depth},
             {"runnable_queue_depth", m.runnable_queue_depth},
             {"cancelling_queue_depth", m.cancelling_queue_depth},
             {"queued_prompt_tokens", m.queued_prompt_tokens},
             {"queued_requested_tokens", m.queued_requested_tokens},
             {"queued_reserved_tokens", m.queued_reserved_tokens},
             {"queued_fit_count", m.queued_fit_count},
             {"queued_blocked_count", m.queued_blocked_count},
             {"queued_requests", queued},
             {"context_pauses", app.context_pauses.load()},
             {"context_resumes", app.context_resumes.load()},
             {"queued_requests_truncated", m.queue_entries_truncated},
             {"free_lane_slots", m.free_lane_slots},
             {"admission_block_reason", admission_block_reason},
             {"admission_blockers", blocker_metrics},
             {"decode_ready_stalls", stall_metrics},
             {"admitted", m.admitted_count},
             {"request_states", {{"waiting", m.request_state_counts[LIGHT_REQUEST_WAITING]},
                                  {"admitted", m.request_state_counts[LIGHT_REQUEST_ADMITTED]},
                                  {"prefilling", m.request_state_counts[LIGHT_REQUEST_PREFILLING]},
                                  {"decoding", m.request_state_counts[LIGHT_REQUEST_DECODING]},
                                  {"completed", m.request_state_counts[LIGHT_REQUEST_COMPLETED]},
                                  {"cancelled", m.request_state_counts[LIGHT_REQUEST_CANCELLED]},
                                  {"failed", m.request_state_counts[LIGHT_REQUEST_FAILED]}}},
             {"physical_width", m.active_physical_width},
             {"active_lanes", m.active_lane_count},
             {"prompt_tokens", m.prompt_tokens},
             {"prefill_evaluated_tokens", app.prefill_evaluated_tokens.load()},
             {"generated_tokens", m.generated_tokens},
             {"waiting_ns", m.waiting_ns},
             {"prefill_ns", m.prefill_ns},
             {"decode_ns", m.decode_ns},
             {"aggregate_token_throughput",
              executor_ns ? 1e9 * useful_tokens / executor_ns : 0.0},
             {"physical_token_throughput",
              executor_ns ? 1e9 * physical_tokens / executor_ns : 0.0},
             {"executor_decode_ns", executor_ns},
             {"useful_decode_tokens", useful_tokens},
             {"physical_decode_tokens", physical_tokens},
             {"executor_profile", app.executor_profiles()},
             {"prefix_opportunity_tokens", 0u},
             {"prefix_actual_reuse_tokens", app.prefix_reused.load() + app.cloned_tokens.load()},
             {"ordinary_prefill_clones", app.prefill_clones.load()},
             {"ordinary_prefill_reused_tokens", app.cloned_tokens.load()},
             {"spec_verify_and_extra_cache_bytes", app.spec_buffer_bytes},
             {"gpu_prefix_resident_tokens", app.shared_resident.load()},
             {"gpu_prefix_forks", app.shared_forks.load()},
             {"gpu_prefix_tokens_shared", app.shared_saved.load()},
             {"prefix_cache_hits", app.prefix_hits.load()},
             {"prefix_cache_saves", app.prefix_saves.load()},
             {"prefix_cache_host_bytes", app.prefix_bytes.load()},
             {"copy_draft_steps", app.copy_steps.load()},
             {"copy_draft_accepted_tokens", app.copy_accepted.load()},
             {"prefix_cache_restore_failures", app.prefix_restore_failures.load()},
             {"queue_limit", config.queue_limit},
             {"max_context_tokens", app.context_limit()},
             {"batching_delay_ns", config.scheduler.batching_delay_ns},
             {"compaction_count", m.compaction_count},
             {"compaction_bytes", m.compaction_bytes},
             {"compaction_ns", m.compaction_ns},
             {"vision_enabled",
#ifdef LIGHT_HAS_VISION
              app.vision.internal != nullptr},
             {"vision_artifact",
              app.vision.internal ? app.vision.artifact : ""},
             {"vision_host_bytes", app.vision_host_bytes.load()},
             {"vision_device_bytes", app.vision_device_bytes.load()},
             {"vision_startup_warmup_ns", app.vision_startup_warmup_ns},
             {"vision_startup_warmup_shapes", app.vision_startup_warmup_shapes},
             {"vision_startup_warmup_max_tokens", app.vision_startup_warmup_max_tokens},
             {"vision_device_bytes_is_complete_process_usage", false},
#else
              false},
             {"vision_artifact", ""},
             {"vision_host_bytes", 0u},
             {"vision_device_bytes", 0u},
#endif
             {"vision_requests", app.vision_requests.load()},
             {"vision_failures", app.vision_failures.load()},
             {"vision_images", app.vision_images.load()},
             {"vision_text_positions", app.vision_text_positions.load()},
             {"vision_visual_positions", app.vision_visual_positions.load()},
             {"image_decode_ns", app.vision_decode_ns.load()},
             {"vision_preprocess_ns", app.vision_preprocess_ns.load()},
             {"vision_encode_ns", app.vision_encode_ns.load()},
             {"vision_cache_hits", app.vision_cache_hits.load()},
             {"vision_cache_misses", app.vision_cache_misses.load()},
             {"vision_cache_evictions", app.vision_cache_evictions.load()},
             {"vision_cache_resident_bytes", app.vision_cache_resident_bytes.load()},
             {"vision_cache_capacity_bytes", app.vision_cache_capacity_bytes.load()},
             {"vision_cache_lookup_ns", app.vision_cache_lookup_ns.load()},
             {"vision_cache_avoided_encode_ns_estimate", app.vision_cache_avoided_encode_ns.load()},
             {"vision_cache_insert_failures", app.vision_cache_insert_failures.load()},
             {"multimodal_prefill_ns", app.multimodal_prefill_ns.load()},
             {"sampling_ns", app.sampling_ns.load()},
             {"sampling_calls", app.sampling_calls.load()},
             {"sampling_failures", app.sampling_failures.load()},
             {"sampling_avg_ns", app.sampling_calls.load()
                                      ? app.sampling_ns.load() /
                                            (double)app.sampling_calls.load()
                                      : 0.0},
             {"chat_requests", app.chat_requests.load()},
             {"chat_template_ns", app.chat_template_ns.load()},
             {"chat_tokenization_ns", app.chat_tokenization_ns.load()},
             {"chat_validation_failures", app.chat_validation_failures.load()},
             {"chat_tool_calls", app.chat_tool_calls.load()},
             {"chat_tool_rejections", app.chat_tool_rejections.load()},
             {"chat_streaming_cancellations", app.chat_streaming_cancellations.load()},
             {"chat_finish_reasons", {{"stop", app.chat_finish_stop.load()},
                                      {"length", app.chat_finish_length.load()}}},
             {"usage_accounting_discrepancies", app.usage_accounting_discrepancies.load()},
             {"invalid_logits_failures", app.invalid_logits_failures.load()},
             {"prefill_failures", app.prefill_failures.load()},
             {"inference_successes", app.inference_successes.load()},
             {"consecutive_inference_failures",
              app.consecutive_inference_failures.load()},
             {"last_inference_failure_ns",
              app.last_inference_failure_ns.load()},
             {"worker_phase", app.worker_phase.load() == 1u ? "prefill" :
                                  (app.worker_phase.load() == 2u ? "decode" : "idle")},
             {"prefill_wave_tokens", app.prefill_wave_tokens.load()},
             {"prefill_completed_tokens", app.prefill_completed_tokens.load()},
             {"telemetry", {{"queue_depth", telemetry.queue_depth},
                              {"queue_capacity", telemetry.queue_capacity},
                              {"events_enqueued", telemetry.enqueued},
                              {"events_written", telemetry.written},
                              {"dropped_events", telemetry.dropped},
                              {"bytes_written", telemetry.bytes},
                              {"flush_count", telemetry.flushes},
                              {"flush_ns", telemetry.flush_ns},
                              {"disk_errors", telemetry.disk_errors},
                              {"rotations", telemetry.rotations},
                              {"compression_ns", telemetry.compression_ns},
                              {"compression_errors", telemetry.compression_errors}}},
             {"cohorts", cohorts}}
            .dump(),
        "application/json");
  });
  http.Post("/shutdown", [&](const httplib::Request &, httplib::Response &res) {
    res.set_content(json{{"status", "shutting_down"}}.dump(),
                    "application/json");
    app.stop = true;
    app.wake.notify_all();
    std::thread([&http] { http.stop(); }).detach();
  });
  std::fprintf(stderr, "light_server_listen=http://%s:%d\n", host, port);
  std::atomic<bool> watcher_done{false};
  std::thread restart_watcher([&] {
    while (!watcher_done) {
      if (app.restart_requested && http.is_running()) {
        app.stop = true;
        app.wake.notify_all();
        http.stop();
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
  });
  bool ok = http.listen(host, port);
  watcher_done = true;
  restart_watcher.join();
  app.finish();
  if (app.restart_requested) return 75;
  return ok ? 0 : 4;
}
