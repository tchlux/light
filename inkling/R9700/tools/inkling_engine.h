#pragma once
#include "ggml-backend.h"
#include "inkling_chat.h"
#include "inkling_vision.h"
#include "inkling_checkpoint.h"
#include "inkling_profile.h"
#include "light_gpu_topk.h"
#include "light_adapter_memory.h"
#include "light_telemetry.h"
#include "llama.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <deque>
#include <memory>
#include <list>
#include <set>
#include <mutex>
#include <thread>
#include <vector>

extern "C" void light_inkling_defer_logits(llama_context *, bool);
extern "C" const float *light_inkling_device_logits(const llama_context *ctx);
extern "C" void light_inkling_mark_step(bool start);
extern "C" void inkling_release_arena();
extern "C" bool inkling_reserve_arena(size_t bytes);
extern "C" size_t inkling_arena_largest();
extern "C" uint64_t inkling_arena_reservations();
extern "C" uint64_t inkling_gpu_backend_creations();
extern "C" void inkling_configure_window_pool(bool);
extern "C" uint32_t inkling_window_quota(llama_memory_t, uint32_t);
namespace inkling {
using namespace std::chrono_literals;
using clock = std::chrono::steady_clock;
constexpr int max_lanes = 512;
constexpr int prefill_chunk = 512;
struct job {
  uint64_t id = 0;
  clock::time_point submitted = clock::now(), first{}, ended{};
  const int64_t created = std::time(nullptr);
  std::string client, state = "waiting", finish, error;
  std::vector<int> prompt, generated;
  bool scoring = false;
  int score_begin = 0;
  std::vector<double> observed_probs;
  vision_input images;
  std::vector<json> deltas, probs;
  uint32_t priority = 0;
  int rank_k = 0;
  float presence = 0;
  int requested = 0, limit = 0, n_probs = 0, slot = -1, pos = 0;
  bool ignore_eos = false, direct_answer = false, mask_thinking = false, terminal = false, cache_prompt = true, streaming = false,
       paused = false;
  int ceiling = 0;
  bool elastic = false, growth_blocked = false;
  paused_sequence saved;
  std::shared_ptr<const std::vector<int>> shared_key;
  std::atomic<bool> cancelled{false};
  std::mutex lock;
  std::condition_variable changed;
  output_parser parsed;
  const char *phase() const {
    if (state == "running") return generated.empty() ? "prefilling" : "decoding";
    return state.c_str();
  }
  std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler{
      nullptr, llama_sampler_free};
  json usage() const {
    json totals = {{"prompt_tokens", prompt.size()},
            {"completion_tokens", generated.size()},
            {"total_tokens", prompt.size() + generated.size()},
            {"completion_tokens_details",
             {{"reasoning_tokens", parsed.reasoning_tokens}}}};
    if (images.count)
      totals["prompt_tokens_details"] = {{"image_tokens",images.positions},{"text_tokens",prompt.size()-images.positions}};
    return totals;
  }
  json summary() const {
    const auto elapsed = [&](clock::time_point t) {
      return t == clock::time_point{}
                 ? int64_t(0)
                 : std::chrono::duration_cast<std::chrono::nanoseconds>(
                       t - submitted)
                       .count();
    };
    return {{"request_id", id},
            {"client_request_id", client},
            {"status", phase()},
            {"lifecycle_status", state},
            {"phase", phase()},
            {"priority", priority},
            {"paused", paused},
            {"generated_tokens", generated},
            {"generated_token_count", generated.size()},
            {"prompt_tokens", prompt.size()},
            {"text_positions", prompt.size()-images.positions},
            {"visual_positions", images.positions},
            {"image_count", images.count},
            {"image_decode_ns", images.decode_ns},
            {"vision_preprocess_ns", images.preprocess_ns},
            {"vision_encode_ns", images.encode_ns},
            {"multimodal_prefill_ns", images.prefill_ns.load()},
            {"max_generated_tokens", limit},
            {"requested_tokens", requested},
            {"reserved_tokens", terminal || state != "running" ? 0 : requested},
            {"context_ceiling_tokens", ceiling}, {"elastic", elastic},
            {"ttft_ns", elapsed(first)},
            {"end_to_end_ns", elapsed(ended)},
            {"text", parsed.raw},
            {"error", error},
            {"finish_reason", finish}};
  }
};
using job_ptr = std::shared_ptr<job>;
inline int integer(const json &v, int lo, int hi, const char *label) {
  require(v.is_number_integer() && v >= lo && v <= hi, label);
  return v.get<int>();
}
inline uint32_t priority_of(const json &v) {
  require(v.is_number_integer() && v >= 0 && v <= UINT32_MAX,
          "Invalid priority");
  return v.get<uint32_t>();
}
inline void configure_sampler(job &j, const json &body, bool raw) {
  double temp = body.value("temperature", raw ? 0. : .75),
         p = body.value("top_p", raw ? 1. : .93);
  double pen = body.value("presence_penalty", raw ? 0. : .5),
         min_p = body.value("min_p", 0.);
  double repeat = body.value("repeat_penalty", 1.);
  int k = integer(body.value("top_k", json(raw ? 0 : 32)), 0, 200058,
                  "Invalid top_k");
  require(temp >= 0 && temp <= 2 && p > 0 && p <= 1 && pen >= -2 && pen <= 2 &&
              min_p >= 0 && min_p <= 1 && repeat > 0,
          "Invalid sampler settings");
  j.rank_k = repeat != 1 ? 0 : temp == 0 ? 1 : k;
  j.presence = static_cast<float>(pen);
  auto seed = priority_of(body.value("seed", json(LLAMA_DEFAULT_SEED)));
  j.sampler.reset(
      llama_sampler_chain_init(llama_sampler_chain_default_params()));
  auto add = [&](llama_sampler *s) {
    llama_sampler_chain_add(j.sampler.get(), s);
  };
  if (j.mask_thinking) {
    const llama_logit_bias banned{200008, -std::numeric_limits<float>::infinity()};
    add(llama_sampler_init_logit_bias(200058, 1, &banned));
  }
  if (pen != 0 || repeat != 1)
    add(llama_sampler_init_penalties(200058, 64, repeat, 0, pen));
  if (temp == 0) {
    add(llama_sampler_init_greedy());
    return;
  }
  if (k)
    add(llama_sampler_init_top_k(k));
  if (p < 1)
    add(llama_sampler_init_top_p(p, 1));
  if (min_p > 0)
    add(llama_sampler_init_min_p(min_p, 1));
  add(llama_sampler_init_temp(temp));
  add(llama_sampler_init_dist(seed));
}
struct engine {
  std::unique_ptr<llama_model, decltype(&llama_model_free)> model{
      nullptr, llama_model_free};
  std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr,
                                                            llama_free};
  const llama_vocab *vocab = nullptr;
  vision_encoder vision;
  llama_batch batch{};
  const int normal_lanes, max_parallel;
  int shared_backing = 0, burst_lanes = 0;
  std::atomic<int> layout_changes{0};
  std::atomic<int> published_capacity{0};
  int lanes, capacity, api_capacity;
  light_gpu_topk *ranker = nullptr;
  std::vector<uint32_t> history_bits;
  std::atomic<uint64_t> ranked_rows{0}, tie_fallbacks{0}, audited_rows{0};
  bool audit_rank = std::getenv("LIGHT_INKLING_AUDIT_RANK") != nullptr;
  bool diagnostic = std::getenv("LIGHT_INKLING_DIAGNOSTIC") != nullptr;
  graph_profile profiler;
  bool profile_enabled = std::getenv("LIGHT_INKLING_PROFILE") != nullptr;
  size_t arena_bytes = 0;
  int pool_capacity, window_max = 0, window_scratch = 0;
  std::atomic<int> window_rows{0};
  std::atomic<uint64_t> repartitions{0}, moved_rows{0};
  bool clone, unified;
  std::atomic<uint64_t> scored_tokens{0}, gpu_scored_tokens{0};
  bool packed_prefill = !std::getenv("LIGHT_INKLING_SERIAL_PREFILL");
  std::shared_ptr<const std::vector<int>> pinned;
  std::atomic<uint64_t> growth_blocks{0}, pause_write_failures{0};
  // The worker publishes both sides of the same allocation decision together.
  struct pool_sample { int total, free, window, pinned, lanes, slot, backing, scratch; bool shared; };
  std::mutex live_mutex;
  pool_sample pool{};
  enum class phase { waiting, paused, prefill, decode };
  struct tracked_request { job_ptr job; phase stage; };
  std::map<uint64_t, tracked_request> live_requests;
  void set_phase(const job &j, phase stage) {
    std::lock_guard<std::mutex> lock(live_mutex);
    live_requests.at(j.id).stage = stage;
  }
  struct host_prefix { std::vector<int> key; checkpoint state; };
  std::list<host_prefix> host_prefixes; // MRU first; independent of paused request spill files.
  std::atomic<size_t> paused_bytes{0};
  std::atomic<uint64_t> prefix_hits{0}, prefix_tokens{0}, prefix_bytes{0},
      pauses{0}, resumes{0};
  light_telemetry telemetry;
  std::mutex mutex;
  std::condition_variable wake;
  std::deque<job_ptr> waiting;
  std::map<uint64_t, job_ptr> jobs;
  std::vector<job_ptr> active;
  std::thread worker, observer;
  std::atomic<int> execution{0}; // -1 = prefill, positive = current decode batch width.
  std::atomic<uint64_t> submitted_tokens{0}, evaluated_prompt_tokens{0}, failed_requests{0};
  std::mutex token_mutex;
  uint64_t generated_tokens = 0, reasoning_tokens = 0;
  // One cumulative counter per occupied millisecond in the trailing two seconds.
  std::deque<std::pair<int64_t,uint64_t>> token_history;
  uint64_t expired_tokens = 0;
  static constexpr int64_t throughput_window_ms = 2000;
  struct decode_step_sample { int64_t end_ms; uint64_t tokens, ns; };
  std::deque<decode_step_sample> decode_history;
  uint64_t decode_output_tokens = 0, decode_elapsed_ns = 0;
  uint64_t recent_decode_tokens = 0, recent_decode_ns = 0;
  static int64_t clock_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(clock::now().time_since_epoch()).count();
  }
  void expire_tokens(int64_t now) {
    while (!token_history.empty() && token_history.front().first <= now-throughput_window_ms) {
      expired_tokens = token_history.front().second;
      token_history.pop_front();
    }
  }
  void expire_decode_steps(int64_t now) {
    while (!decode_history.empty() && decode_history.front().end_ms <= now-throughput_window_ms) {
      recent_decode_tokens -= decode_history.front().tokens;
      recent_decode_ns -= decode_history.front().ns;
      decode_history.pop_front();
    }
  }
  void record_decode_step(clock::time_point start, uint64_t tokens) {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-start).count();
    std::lock_guard<std::mutex> lock(token_mutex);
    const auto now = clock_ms();
    expire_decode_steps(now);
    decode_history.push_back({now, tokens, uint64_t(ns)});
    decode_output_tokens += tokens;
    decode_elapsed_ns += ns;
    recent_decode_tokens += tokens;
    recent_decode_ns += ns;
  }
  void count_token(bool reasoning) {
    std::lock_guard<std::mutex> lock(token_mutex);
    auto now = clock_ms();
    expire_tokens(now);
    ++generated_tokens;
    reasoning_tokens += reasoning;
    if (!token_history.empty() && token_history.back().first == now) token_history.back().second = generated_tokens;
    else token_history.emplace_back(now, generated_tokens);
  }
  std::atomic<bool> stopping{false};
  uint64_t next_id = 0;
  std::atomic<int> running{0}, failures{0};
  std::atomic<uint64_t> sample_ns{0};
  std::atomic<uint64_t> reused{0}, clones{0}, completed{0}, cancellations{0},
      prefill_ns{0}, decode_ns{0};
  std::array<std::atomic<uint64_t>, max_lanes + 1> widths{};
  engine(const std::string &path, int total, bool use_clone, const std::string &logs, bool shared,
         int parallel, int headroom, int request_ceiling, const std::string &projector)
      : normal_lanes(parallel), max_parallel(headroom && parallel == 32 ? 384 : parallel), lanes(parallel),
        capacity(total), api_capacity(total), pool_capacity(total), clone(use_clone), unified(shared),
        active(lanes) {
    // HIP graph instances can allocate device resources at capture time. Use
    // the preallocated scheduler and one prewarmed BLAS stream in frozen mode.
    if (headroom || !projector.empty()) _putenv_s("GGML_CUDA_DISABLE_GRAPHS", "1");
    // The bundled Lt path fails on the vision FFN at 16,385 patch rows on gfx1201.
    if (!projector.empty()) _putenv_s("ROCBLAS_USE_HIPBLASLT", "0");
    llama_backend_init();
    require(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr,
            "ROCm GPU unavailable");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    model.reset(llama_model_load_from_file(path.c_str(), mp));
    require(model != nullptr, "Inkling GGUF load failed");
    vision.load(projector, model.get());
    vocab = llama_model_get_vocab(model.get());
    require(llama_vocab_n_tokens(vocab) == 200058 &&
                llama_vocab_eos(vocab) == 200006,
            "Unexpected Inkling vocabulary");
    batch = llama_batch_init(2048, 0, 1);
    light_telemetry_config cfg;
    cfg.directory = logs;
    require(telemetry.start(cfg, "inkling2-8aa2f23f6"), "Telemetry startup failed");
    if (!std::getenv("LIGHT_INKLING_CPU_RANK")) {
      require(light_gpu_topk_create(&ranker, max_parallel) == LIGHT_OK, "Rank workspace allocation failed");
      history_bits.resize(max_parallel * LIGHT_TOPK_HISTORY_WORDS);
    }
    if (headroom) {
      size_t max_bytes = SIZE_MAX;
      light_adapter_memory adapter;
      for (;;) {
        fit_shared_context(headroom, total, max_bytes);
        shared_backing = pool_capacity;
        if (max_parallel > normal_lanes && arena_bytes >= (8ull<<30)) {
          // Qualify the largest short layout inside this same backing, then
          // return its pages to the ordinary shared cache before readiness.
          for (int width : {384,320,256,192}) {
            try {
              allocate_context(width*128,width,false);
              if (inkling_arena_largest() < (256ull<<20)) continue;
              warm_context();
              burst_lanes = width;
              break;
            } catch (const std::exception &) {}
          }
          allocate_context(shared_backing, normal_lanes, true);
        }
        warm_context();
        uint64_t least_free = UINT64_MAX;
        for (int i = 0; i < 4; ++i) {
          std::this_thread::sleep_for(250ms);
          adapter.sample();
          require(adapter.valid, "Unable to settle R9700 memory budget");
          least_free = std::min<uint64_t>(least_free, adapter.free_bytes());
        }
        const size_t needed = size_t(headroom) << 20;
        if (least_free >= needed) break;
        const size_t reduction = needed - least_free + (128ull << 20);
        require(arena_bytes > reduction, "Insufficient settled GPU budget");
        max_bytes = arena_bytes - reduction;
        ctx.reset();
        burst_lanes = 0;
        inkling_release_arena();
      }
    } else {
      allocate_context(total, lanes, shared);
    }
    api_capacity = std::min(capacity, request_ceiling);
    sync_windows();
    worker = std::thread([this] { loop(); });
    observer = std::thread([this] { observe(); });
  }
  void warm_context() {
    for (int width : {1, lanes}) {
      if (window_max) claim_windows(window_scratch + width);
      batch.n_tokens = 0;
      for (int i = 0; i < width; ++i) add(1000+i, 0, i, true);
      require(llama_decode(ctx.get(), batch) == 0, "Startup decode workspace warmup failed");
      llama_synchronize(ctx.get());
      for (int i = 0; i < width; ++i)
        require(llama_memory_seq_rm(llama_get_memory(ctx.get()), i, -1, -1), "Warmup state release failed");
    }
    sync_windows();
  }
  void fit_shared_context(int headroom_mib, int ceiling, size_t max_bytes) {
    constexpr size_t mib = 1ull << 20;
    light_adapter_memory adapter;
    adapter.sample();
    require(adapter.valid, "Cannot obtain R9700 dedicated residency");
    auto *gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    size_t available = 0, device_total = 0;
    ggml_backend_dev_memory(gpu, &available, &device_total);
    // Leave the policy headroom plus space for driver code and BLAS initialization.
    size_t free = std::min<size_t>(available, adapter.free_bytes());
    const size_t debit = (headroom_mib + 512ull) * mib;
    require(free > debit, "Insufficient dedicated memory for KV");
    // Windows are aliases of the 32 KiB base rows. A configured small pool
    // needs only its backing, recurrent/compute workspace and fit reserve.
    const size_t useful = size_t(ceiling)*32768 + 768*mib;
    for (arena_bytes = std::min({free - debit, useful, max_bytes}) / (64*mib) * (64*mib);
         arena_bytes >= 256*mib; arena_bytes -= 64*mib)
      if (inkling_reserve_arena(arena_bytes)) break;
    require(arena_bytes >= 256*mib, "Cannot reserve GPU arena");
    // Probe actual kernel graph and KV shapes inside the same physical allocation.
    int low = 0, high = std::min<size_t>(ceiling, arena_bytes / 32768) / 2048;
    while (low < high) {
      int mid = (low + high + 1) / 2;
      bool fits = false;
      try {
        allocate_context(mid * 2048, normal_lanes, true);
        fits = inkling_arena_largest() >= 256*mib;
      } catch (const std::exception &) {}
      if (fits) low = mid;
      else high = mid - 1;
    }
    require(low > 0, "Cannot fit minimum shared KV pool");
    if (!ctx || pool_capacity != low * 2048) allocate_context(low * 2048, normal_lanes, true);
  }
  void allocate_context(int total, int parallel, bool shared) {
    // No job may hold live recurrent or KV state at a layout change.
    ctx.reset();
    pinned.reset();
    lanes = parallel;
    unified = shared;
    active.assign(lanes, nullptr);
    auto cp = llama_context_default_params();
    cp.swa_full = arena_bytes ? !shared : total <= 65536;
    cp.n_ctx = total;
    cp.n_batch = 2048;
    cp.n_outputs_max = lanes + (arena_bytes && shared ? 1 : 0);
    cp.n_outputs_max_per_seq = 1;
    cp.n_ubatch = arena_bytes && shared ? std::max(16, lanes + 1) : (total > 65536 ? 32 : packed_width());
    cp.n_seq_max = cp.n_outputs_max;
    cp.n_threads = 6;
    cp.n_threads_batch = 6;
    cp.kv_unified = unified;
    if (profile_enabled) {
      cp.cb_eval = graph_profile::observe;
      cp.cb_eval_user_data = &profiler;
    }
    inkling_configure_window_pool(arena_bytes && shared);
    ctx.reset(llama_init_from_model(model.get(), cp));
    inkling_configure_window_pool(false);
    require(ctx != nullptr, "Inkling context allocation failed");
    capacity = llama_n_ctx_seq(ctx.get());
    pool_capacity = llama_n_ctx(ctx.get());
    window_rows = 0;
    window_max = arena_bytes && shared ? inkling_window_quota(llama_get_memory(ctx.get()), UINT32_MAX) : 0;
    require(!(arena_bytes && shared) || window_max, "Inkling window bank geometry unavailable");
    window_scratch = window_max ? cp.n_ubatch : 0;
    if (window_max) {
      capacity = std::min(capacity, pool_capacity - 5*(window_scratch + 1024));
      if (capacity < 1024 || window_max < 1024 + window_scratch)
        capacity = std::min((pool_capacity-5*window_scratch)/6, window_max-window_scratch);
      require(capacity > 0, "Insufficient cache for one request");
    }
    published_capacity = pool_capacity;
  }
  ~engine() {
    shutdown();
    if (worker.joinable())
      worker.join();
    if (observer.joinable()) observer.join();
    llama_batch_free(batch);
    light_gpu_topk_free(ranker);
    telemetry.stop();
    ctx.reset();
    vision.close();
    if (arena_bytes) inkling_release_arena();
  }
  void shutdown() {
    stopping = true;
    std::lock_guard<std::mutex> l(mutex);
    for (auto &kv : jobs)
      kv.second->cancelled = true;
    wake.notify_all();
  }
  std::vector<int> tokenize(const std::string &s, bool special = true,
                            bool add = false) const {
    int n = llama_tokenize(vocab, s.data(), (int)s.size(), nullptr, 0, add,
                           special);
    std::vector<int> ids(n < 0 ? -n : n);
    if (!ids.empty())
      require(llama_tokenize(vocab, s.data(), (int)s.size(), ids.data(),
                             ids.size(), add, special) == (int)ids.size(),
              "Tokenization failed");
    return ids;
  }
  std::string piece(int id) const {
    char buf[256];
    int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
    if (n >= 0)
      return std::string(buf, n);
    std::string out(-n, '\0');
    require(llama_token_to_piece(vocab, id, out.data(), out.size(), 0, true) ==
                (int)out.size(),
            "Invalid token piece");
    return out;
  }
  void submit(const job_ptr &j) {
    std::lock_guard<std::mutex> l(mutex);
    require(!stopping, "Server is stopping");
    if (waiting.size() >= 1024)
      throw std::length_error("Request queue full");
    while (jobs.size() >= 1100) {
      auto it = std::find_if(jobs.begin(), jobs.end(), [](const auto &kv) {
        std::lock_guard<std::mutex> jl(kv.second->lock);
        return kv.second->terminal;
      });
      if (it == jobs.end())
        break;
      jobs.erase(it);
    }
    j->id = ++next_id;
    jobs.emplace(j->id, j);
    waiting.push_back(j);
    { std::lock_guard<std::mutex> lock(live_mutex); live_requests.emplace(j->id, tracked_request{j,phase::waiting}); }
    submitted_tokens += j->prompt.size();
    wake.notify_one();
    telemetry.emit(
        "request_submitted", j->id,
        {{"prompt_tokens", j->prompt.size()}, {"max_tokens", j->limit}});
  }
  void finish(job &j, std::string status, const std::string &err = {}) {
    j.ended = clock::now();
    j.state = std::move(status);
    j.error = err;
    j.terminal = true;
    if (j.state == "cancelled")
      ++cancellations;
    if (j.state == "completed")
      ++completed;
    if (j.state == "failed") ++failed_requests;
    { std::lock_guard<std::mutex> lock(live_mutex); live_requests.erase(j.id); }
    if (j.paused) {
      paused_bytes -= j.saved.bytes;
      j.saved.clear();
      j.paused = false;
    }
    j.sampler.reset();
    j.images.release();
    if (diagnostic)
      telemetry.emit("request_tokens", j.id,
                     {{"input_ids", j.prompt}, {"output_ids", j.generated}},
                     true);
    telemetry.emit("request_terminal", j.id,
                   {{"status", j.state},
                    {"usage", j.usage()},
                    {"finish_reason", j.finish}},
                   true);
    j.changed.notify_all();
  }
  void add(int token, int pos, int slot, bool logits) {
    int r = batch.n_tokens++;
    batch.token[r] = token;
    batch.pos[r] = pos;
    batch.n_seq_id[r] = 1;
    batch.seq_id[r][0] = slot;
    batch.logits[r] = logits;
  }
  void evaluate(bool prefill, const float *embeddings = nullptr, bool scoring = false) {
    auto start = clock::now();
    int width = prefill ? 0 : batch.n_tokens;
    execution = prefill ? -1 : width;
    if (profile_enabled)
      profiler.start(width);
    static const int event_width =
        std::getenv("LIGHT_INKLING_EVENT_WIDTH") ? std::atoi(std::getenv("LIGHT_INKLING_EVENT_WIDTH")) : -1;
    static bool captured = false;
    const bool mark = !captured && width == event_width;
    if (mark)
      light_inkling_mark_step(true);
    light_inkling_defer_logits(ctx.get(), ranker && (scoring || (!prefill && width >= 2 && !audit_rank)));
    auto input = batch;
    if (embeddings) { input.token = nullptr; input.embd = const_cast<float *>(embeddings); }
    int code = llama_decode(ctx.get(), input);
    if (code != 0)
      throw std::runtime_error("GPU decode failed (" + std::to_string(code) +
                               ")");
    llama_synchronize(ctx.get());
    if (mark) {
      light_inkling_mark_step(false);
      captured = true;
    }
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                  clock::now() - start)
                  .count();
    (prefill ? prefill_ns : decode_ns) += ns;
    if (prefill) evaluated_prompt_tokens += batch.n_tokens;
    if (profile_enabled && profiler.measure)
      telemetry.emit("inkling_device_profile", 0, profiler.result(width), true);
  }
  const light_topk_entry *rank(const std::vector<job_ptr> &cohort,
                               int &stride) {
    const float *device = light_inkling_device_logits(ctx.get());
    if (!ranker || !device || cohort.size() < 2)
      return nullptr;
    double penalties[max_lanes]{};
    std::fill_n(history_bits.begin(), cohort.size() * LIGHT_TOPK_HISTORY_WORDS, 0);
    for (size_t i = 0; i < cohort.size(); ++i) {
      const auto &j = *cohort[i];
      if (!j.rank_k || j.rank_k > 32 || j.n_probs)
        return nullptr;
      stride = std::max(stride, j.rank_k + 1);
      penalties[i] = j.presence;
      size_t begin = j.generated.size() > 64 ? j.generated.size() - 64 : 0;
      for (size_t t = begin; t < j.generated.size(); ++t) {
        uint32_t id = j.generated[t];
        history_bits[i * LIGHT_TOPK_HISTORY_WORDS + id / 32] |= 1u << (id % 32);
      }
    }
    const light_topk_entry *ranked = nullptr;
    uint32_t invalid = 0;
    auto status = light_gpu_topk_read_batch(ranker, device, cohort.size(), stride, history_bits.data(),
                                            penalties, &ranked, &invalid);
    require(status == LIGHT_OK && !invalid, "Invalid GPU vocabulary ranking");
    return ranked;
  }
  int draw(job &j, int row, const light_topk_entry *ranked) {
    if (!ranked)
      return llama_sampler_sample(j.sampler.get(), ctx.get(), row);
    // Mask before top-k. A banned candidate at the cutoff requires the
    // full vocabulary to preserve the original top-k and nucleus distribution.
    if (j.mask_thinking)
      for (int i = 0; i < j.rank_k; ++i)
        if (ranked[i].token == 200008) return llama_sampler_sample(j.sampler.get(), ctx.get(), row);
    // An exact tie can depend on the reference partial-sort order, including at
    // the k boundary.
    for (int i = 0; i < j.rank_k; ++i)
      if (ranked[i].score == ranked[i + 1].score) {
        ++tie_fallbacks;
        return llama_sampler_sample(j.sampler.get(), ctx.get(), row);
      }
    llama_token_data entries[32];
    for (int i = 0; i < j.rank_k; ++i) {
      int id = ranked[i].token;
      entries[i] = {id, ranked[i].raw_score, 0.f};
    }
    llama_token_data_array candidates{entries, static_cast<size_t>(j.rank_k),
                                      -1, false};
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> control(
        audit_rank ? llama_sampler_clone(j.sampler.get()) : nullptr,
        llama_sampler_free);
    llama_sampler_apply(j.sampler.get(), &candidates);
    require(candidates.selected >= 0 &&
                static_cast<size_t>(candidates.selected) < candidates.size,
            "Invalid sampler selection");
    int token = candidates.data[candidates.selected].id;
    if (control) {
      require(llama_sampler_sample(control.get(), ctx.get(), row) == token,
              "CPU and GPU candidate selection diverged");
      ++audited_rows;
    }
    llama_sampler_accept(j.sampler.get(), token);
    ++ranked_rows;
    return token;
  }
  bool sample(job &j, int row, const light_topk_entry *ranked = nullptr) {
    std::lock_guard<std::mutex> l(j.lock);
    if (j.cancelled) {
      finish(j, "cancelled");
      return false;
    }
    if (j.n_probs) {
      const float *logits = llama_get_logits_ith(ctx.get(), row);
      require(logits != nullptr, "Missing output logits");
      std::vector<int> order(llama_vocab_n_tokens(vocab));
      double sum = 0;
      float maximum = *std::max_element(logits, logits + order.size());
      for (size_t i = 0; i < order.size(); ++i) {
        require(std::isfinite(logits[i]), "Nonfinite logit");
        order[i] = (int)i;
        sum += std::exp(logits[i] - maximum);
      }
      std::partial_sort(order.begin(), order.begin() + j.n_probs, order.end(),
                        [&](int a, int b) { return logits[a] > logits[b]; });
      json top = json::array();
      for (int i = 0; i < j.n_probs; ++i)
        top.push_back({{"id", order[i]},
                       {"prob", std::exp(logits[order[i]] - maximum) / sum},
                       {"logit", logits[order[i]]}});
      j.probs.push_back(std::move(top));
    }
    auto sampled_at = clock::now();
    int token = draw(j, row, ranked);
    sample_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                     clock::now() - sampled_at)
                     .count();
    require(token >= 0 && token < llama_vocab_n_tokens(vocab),
            "Invalid sampled token");
    if (j.generated.empty()) {
      j.first = clock::now();
      set_phase(j, phase::decode);
    }
    j.generated.push_back(token);
    const auto previous_reasoning = j.parsed.reasoning_tokens;
    try {
      auto delta = j.parsed.push(token, piece(token));
      if (j.streaming && !delta.is_null())
        j.deltas.push_back(std::move(delta));
    } catch (const json::exception &) {
      count_token(j.parsed.reasoning_tokens > previous_reasoning);
      finish(j, "failed", "Model emitted an invalid tool call");
      return true;
    }
    count_token(j.parsed.reasoning_tokens > previous_reasoning);
    // Direct chat preopens one answer segment. Finish at its boundary before
    // the model can open a second segment or generate hidden reasoning.
    const bool stop = (!j.ignore_eos && llama_vocab_is_eog(vocab, token)) ||
                      (j.direct_answer && j.parsed.mode != output_parser::answer);
    if (stop || (int)j.generated.size() >= j.limit) {
      j.finish =
          stop ? (j.parsed.calls.empty() ? "stop" : "tool_calls") : "length";
      finish(j, "completed");
    }
    j.changed.notify_all();
    return true;
  }
  void cleanup() {
    for (auto &j : active)
      if (j) {
        bool done;
        {
          std::lock_guard<std::mutex> l(j->lock);
          if (!j->terminal && j->cancelled)
            finish(*j, "cancelled");
          done = j->terminal;
        }
        if (done) {
          require(
              llama_memory_seq_rm(llama_get_memory(ctx.get()), j->slot, -1, -1),
              "Failed to release sequence");
          j.reset();
          --running;
        }
      }
    sync_windows();
  }
  static bool short_job(const job_ptr &j) { return !j->scoring && !j->elastic && j->requested <= 128; }
  bool burst_waiting() const {
    return burst_lanes && !paused_bytes && waiting.size() >= 96 && short_job(waiting.front()) &&
           std::count_if(waiting.begin(),waiting.end(),short_job) >= 96;
  }
  void select_idle_layout() {
    if (!burst_lanes || running || paused_bytes || waiting.empty()) return;
    const bool wide = burst_waiting();
    if (wide == !unified) return;
    if (wide) allocate_context(128*burst_lanes,burst_lanes,false);
    else allocate_context(shared_backing,normal_lanes,true);
    sync_windows();
    ++layout_changes;
  }
  void admit() {
    std::unique_lock<std::mutex> l(mutex);
    if (!running) {
      // Give a just-finished burst a brief opportunity to reuse its graph.
      if (burst_lanes && !unified && waiting.empty() && !stopping &&
          !wake.wait_for(l, 300ms, [&] { return stopping || !waiting.empty(); })) {
        allocate_context(shared_backing,normal_lanes,true);
        sync_windows();
        ++layout_changes;
      }
      wake.wait(l, [&] { return stopping || !waiting.empty(); });
      if (!stopping && waiting.size() < size_t(max_parallel))
        wake.wait_for(l, burst_lanes && short_job(waiting.front()) ? 100ms : 2ms,
                      [&] { return stopping || waiting.size() >= size_t(max_parallel); });
    }
    if (!running && (burst_lanes || (!arena_bytes && max_parallel >= 128)) &&
        waiting.size() >= 8 && waiting.size() < size_t(max_parallel) &&
        short_job(waiting.front()))
      wake.wait_for(l, 300ms, [&] { return stopping || waiting.size() >= size_t(max_parallel); });
    for (auto it = waiting.begin(); it != waiting.end();) {
      if (!(*it)->cancelled) {
        ++it;
        continue;
      }
      {
        std::lock_guard<std::mutex> jl((*it)->lock);
        finish(**it, "cancelled");
      }
      it = waiting.erase(it);
    }
    sort_waiters();
    select_idle_layout();
    // A short wave can arrive through a cold HTTP worker pool over several
    // scheduler turns. Drain an already short cohort so the backlog can widen.
    if (running && unified && burst_waiting() &&
        std::all_of(active.begin(),active.end(),[](const auto &j) { return !j || short_job(j); }) &&
        std::none_of(active.begin(),active.end(),[&](const auto &j) { return j && j->priority < waiting.front()->priority; }))
      return;
    if (!waiting.empty() && !unified && waiting.front()->requested > capacity && (running || !paused_bytes))
      return;

    // Grow before decode consumes the next token position. The request object
    // retains the sampler, output parser, pending token, ID and stream on disk spill.
    auto ordered = active;
    ordered.erase(std::remove(ordered.begin(), ordered.end(), nullptr), ordered.end());
    std::sort(ordered.begin(), ordered.end(), precedes);
    for (auto &j : ordered) {
      if (j->paused || !j->elastic || j->pos + 1 < j->requested || j->requested >= j->ceiling) continue;
      const int next = std::min(j->ceiling, j->requested + 1024);
      const int delta = unified ? next - j->requested + 5*(local_rows(next)-local_rows(j->requested)) : 0;
      if (make_room(j, delta, false)) {
        std::lock_guard<std::mutex> jl(j->lock);
        j->requested = next;
        j->growth_blocked = false;
        ++growth_blocks;
      } else if (spill(j)) {
        std::lock_guard<std::mutex> jl(j->lock);
        j->requested = next;
        j->growth_blocked = false;
      } else {
        // No durable copy exists. Allow other owners to make progress.
        j->growth_blocked = true;
      }
    }
    sort_waiters();
    if (!waiting.empty() && waiting.front()->requested <= capacity) {
      auto head = waiting.front();
      make_room(head, admission_cost(*head), true);
      sort_waiters();
    }
    for (int i = 0; i < lanes && !waiting.empty(); ++i)
      if (!active[i]) {
        auto it = std::find_if(waiting.begin(), waiting.end(), [&](const auto &j) {
          return j->requested <= capacity && admission_cost(*j) <= available_tokens() &&
                 (!window_max || desired_windows()+local_rows(j->requested) <= window_max);
        });
        if (it == waiting.end())
          break;
        auto j = *it;
        waiting.erase(it);
        active[i] = j;
        ++running;

        std::lock_guard<std::mutex> jl(j->lock);
        j->slot = i;
        j->state = "running";
        set_phase(*j, j->generated.empty() ? phase::prefill : phase::decode);
        if (hits_pin(*j)) {
          llama_memory_seq_cp(llama_get_memory(ctx.get()), lanes, i, -1, -1);
          j->shared_key = pinned;
          j->pos = pinned->size();
          ++prefix_hits;
          prefix_tokens += j->pos;
        }
        if (j->paused) {
          sync_windows();
          if (!j->saved.load(ctx.get(), i)) {
            llama_memory_seq_rm(llama_get_memory(ctx.get()), i, -1, -1);
            finish(*j, "failed", "Unable to restore spilled sequence");
            continue;
          }
          paused_bytes -= j->saved.bytes;
          j->saved.clear();
          j->paused = false;
          ++resumes;
        }
      }
    sync_windows();

  }
  static bool precedes(const job_ptr &a, const job_ptr &b) {
    return a->priority != b->priority ? a->priority > b->priority : a->id < b->id;
  }
  void sort_waiters() { std::stable_sort(waiting.begin(), waiting.end(), precedes); }

  int local_rows(int positions) const { return window_max ? std::min(positions,1024) : 0; }
  int desired_windows() const {
    if (!window_max) return 0;
    int n = window_scratch + (pinned ? local_rows(pinned->size()) : 0);
    for (auto &j : active) if (j) n += local_rows(j->requested);
    return n;
  }
  void claim_windows(int n) {
    if (!window_max || n == window_rows) return;
    require(n <= window_max, "Admission exceeded sliding-window address space");
    moved_rows += inkling_window_quota(llama_get_memory(ctx.get()), n);
    window_rows = n;
    published_capacity = pool_capacity-5*n;
    ++repartitions;
  }
  void sync_windows() {
    if (window_max) claim_windows(desired_windows());
    const pool_sample next{history_capacity(), available_tokens(), window_rows.load(), pinned ? int(pinned->size()) : 0,
                           lanes, capacity, pool_capacity, window_scratch, unified};
    std::lock_guard<std::mutex> lock(live_mutex);
    pool = next;
  }
  int history_capacity() const { return published_capacity.load(); }
  int available_tokens() const {
    int used = 0;
    std::set<const std::vector<int> *> shared;
    if (pinned) shared.insert(pinned.get());
    for (auto &j : active) if (j) {
      used += reservation(*j);
      if (!unified) continue;
      if (j->shared_key) {
        shared.insert(j->shared_key.get());
        used -= static_cast<int>(j->shared_key->size());
      }
    }
    for (auto key : shared) used += static_cast<int>(key->size());
    return pool_capacity - used - 5*desired_windows();
  }
  bool hits_pin(const job &j) const {
    return pinned && !j.paused && j.cache_prompt && pinned->size() < j.prompt.size() &&
           std::equal(pinned->begin(), pinned->end(), j.prompt.begin());
  }
  int admission_cost(const job &j) const {
    return reservation(j) + 5*local_rows(j.requested) - (hits_pin(j) ? static_cast<int>(pinned->size()) : 0);
  }
  bool spill(const job_ptr &j) {
    if (!j->pos || j->paused) return false;
    if (!j->saved.save(ctx.get(), j->slot)) { ++pause_write_failures; return false; }
    require(llama_memory_seq_rm(llama_get_memory(ctx.get()), j->slot, -1, -1), "Pause release failed");
    std::lock_guard<std::mutex> jl(j->lock);
    active[j->slot].reset();
    j->shared_key.reset();
    j->paused = true;
    j->state = "waiting";
    set_phase(*j, phase::paused);
    paused_bytes += j->saved.bytes;
    waiting.push_back(j);
    --running;
    ++pauses;
    return true;
  }
  bool make_room(const job_ptr &owner, int cost, bool admission) {
    auto fits = [&] { return available_tokens() >= cost &&
      (!admission || (running < lanes && (!window_max || desired_windows()+local_rows(owner->requested) <= window_max))); };
    if (fits()) return true;
    if (pinned && (available_tokens() < cost ||
        (admission && desired_windows()+local_rows(owner->requested) > window_max))) {
      require(llama_memory_seq_rm(llama_get_memory(ctx.get()), lanes, -1, -1), "Prefix eviction failed");
      pinned.reset();
      if (admission) cost = admission_cost(*owner);
      if (fits()) return true;
    }
    auto victims = active;
    victims.erase(std::remove_if(victims.begin(), victims.end(), [&](const auto &j) {
      return !j || j == owner || !j->pos ||
             (admission ? owner->priority <= j->priority : !precedes(owner, j));
    }), victims.end());
    std::sort(victims.begin(), victims.end(), [](const auto &a, const auto &b) { return precedes(b,a); });
    int possible = available_tokens();
    std::map<const std::vector<int>*, int> references;
    for (const auto &j : active) if (j && j->shared_key) ++references[j->shared_key.get()];
    if (pinned) ++references[pinned.get()];
    for (auto &j : victims) {
      possible += reservation(*j) + 5*local_rows(j->requested);
      if (j->shared_key && --references[j->shared_key.get()] > 0) possible -= j->shared_key->size();
    }
    if (possible < cost) return false;
    for (auto &j : victims) if (spill(j) && fits()) return true;
    return false;
  }
  int reservation(const job &j) const {
    return unified ? j.requested : capacity;
  }

  int packed_width() const {
    const char *width = std::getenv("LIGHT_INKLING_PREFILL_BATCH");
    return width ? std::clamp(std::atoi(width), prefill_chunk, 2048) : prefill_chunk;
  }
  // Share an in-flight prompt prefix only when at least four independent
  // requests agree on every token. Each continuation owns its recurrent tail.
  void prefill_common_prefixes() {
    std::vector<job_ptr> jobs;
    for (auto &j : active)
      if (j && !j->scoring && !j->images.count && !j->pos && !j->cancelled && j->prompt.size() >= 17 && j->prompt.size() < prefill_chunk)
        jobs.push_back(j);
    if (jobs.size() < (window_max ? 4 : 16))
      return;
    std::sort(jobs.begin(), jobs.end(), [](const auto &a, const auto &b) { return a->prompt < b->prompt; });
    // Adjacent sorted prompts bound the common prefix of each contiguous group.
    // Maximize reused tokens. Charge one short model invocation per group.
    struct group {
      size_t first = 0, end = 0, prefix = 0;
    };
    std::vector<int> saved(jobs.size() + 1);
    std::vector<group> parent(jobs.size() + 1);
    for (size_t end = 1; end <= jobs.size(); ++end) {
      saved[end] = saved[end - 1];
      parent[end] = {end - 1, end, 0};
      const auto &last = jobs[end - 1]->prompt;
      size_t common = last.size();
      for (size_t first = end - 1; first > 0;) {
        --first;
        const auto &key = jobs[first]->prompt;
        common =
            std::mismatch(last.begin(), last.begin() + common, key.begin(), key.end()).first - last.begin();
        if (common < 16)
          break;
        const size_t size = end - first;
        if (size < 4)
          continue;
        int score = saved[first] + static_cast<int>((size - 1) * common) - 64;
        if (score <= saved[end])
          continue;
        saved[end] = score;
        // Identical full prompts are handled by the full-prompt clone in step().
        parent[end] = {first, end, key == last ? 0 : std::min(common, key.size() - 1)};
      }
    }
    std::map<size_t, std::vector<group>> batches;
    for (size_t end = jobs.size(); end;) {
      auto g = parent[end];
      end = g.first;
      if (g.prefix)
        batches[g.prefix].push_back(g);
    }
    // Fixed KV splits a physical microbatch at a gap in the stream IDs. Give
    // equal-length tails neighboring slots before any of these jobs owns state.
    if (!unified && !std::getenv("LIGHT_INKLING_ARRIVAL_SLOTS")) {
      std::map<uint64_t, size_t> remaining;
      std::vector<int> slots;
      auto physical = jobs;
      for (const auto &j : jobs) {
        remaining.emplace(j->id, j->prompt.size());
        slots.push_back(j->slot);
      }
      for (const auto &[length, groups] : batches)
        for (const auto &g : groups)
          for (size_t i = g.first; i < g.end; ++i) remaining.at(jobs[i]->id) -= length;
      std::sort(slots.begin(), slots.end());
      std::stable_sort(physical.begin(), physical.end(), [&](const auto &a, const auto &b) {
        return remaining.at(a->id) < remaining.at(b->id);
      });
      for (size_t i = 0; i < slots.size(); ++i) {
        auto &j = physical[i];
        std::lock_guard<std::mutex> lock(j->lock);
        j->slot = slots[i];
        active[slots[i]] = j;
      }
    }
    for (const auto &[length, groups] : batches) {
      size_t count = std::getenv("LIGHT_INKLING_VERIFY_FORKS") ? 1 : packed_width() / length;
      for (size_t begin = 0; begin < groups.size(); begin += count) {
        size_t stop = std::min(begin + count, groups.size());
        batch.n_tokens = 0;
        for (size_t i = begin; i < stop; ++i) {
          auto &owner = jobs[groups[i].first];
          for (size_t t = 0; t < length; ++t)
            add(owner->prompt[t], t, owner->slot, false);
        }
        evaluate(true);
        for (size_t i = begin; i < stop; ++i) {
          auto g = groups[i];
          auto &owner = jobs[g.first];
          owner->pos = length;
          if (unified && !std::getenv("LIGHT_INKLING_RECOMPUTE_FORKS"))
            owner->shared_key = std::make_shared<const std::vector<int>>(owner->prompt.begin(), owner->prompt.begin()+length);
          for (size_t j = g.first + 1; j < g.end; ++j) {
            if (std::getenv("LIGHT_INKLING_RECOMPUTE_FORKS")) {
              batch.n_tokens = 0;
              for (size_t t = 0; t < length; ++t) add(jobs[j]->prompt[t], t, jobs[j]->slot, false);
              evaluate(true);
            } else {
              llama_memory_seq_cp(llama_get_memory(ctx.get()), owner->slot, jobs[j]->slot, -1, -1);
              jobs[j]->shared_key = owner->shared_key;
              ++clones;
              reused += length;
            }
            jobs[j]->pos = length;
          }
        }
      }
    }
  }
  void prefill_short_batches() {
    // Recurrent microbatches have equal sequence lengths. Pack independent
    // prompts of equal size and leave cacheable long prompts to the prefix path.
    std::map<size_t, std::vector<job_ptr>> lengths;
    for (auto &j : active)
      if (j && !j->scoring && !j->images.count && j->generated.empty() && j->pos < j->prompt.size() && !j->terminal && !j->cancelled &&
          j->prompt.size() < prefill_chunk)
        lengths[j->prompt.size() - j->pos].push_back(j);
    for (auto &[length, jobs] : lengths) {
      if (jobs.size() < 2)
        continue;
      std::vector<std::vector<job_ptr>> groups;
      for (auto &j : jobs) {
        auto it = clone ? std::find_if(groups.begin(), groups.end(),
                                       [&](const auto &g) {
                                         return g.front()->pos == j->pos && g.front()->prompt == j->prompt;
                                       })
                        : groups.end();
        if (it == groups.end())
          groups.push_back({j});
        else
          it->push_back(j);
      }
      if (groups.size() < 2)
        continue;
      const size_t per_batch = packed_width() / length;
      for (size_t begin = 0; begin < groups.size(); begin += per_batch) {
        size_t end = std::min(groups.size(), begin + per_batch);
        batch.n_tokens = 0;
        for (size_t g = begin; g < end; ++g) {
          const auto &owner = groups[g].front();
          for (size_t t = 0; t < length; ++t)
            add(owner->prompt[owner->pos + t], owner->pos + t, owner->slot, t + 1 == length);
        }
        evaluate(true);
        for (size_t g = begin; g < end; ++g) {
          auto &group = groups[g];
          if (unified && group.size() > 1 && !group.front()->shared_key)
            group.front()->shared_key = std::make_shared<const std::vector<int>>(group.front()->prompt);
          for (auto &j : group) {
            if (j != group.front()) {
              llama_memory_seq_cp(llama_get_memory(ctx.get()), group.front()->slot, j->slot, -1, -1);
              j->shared_key = group.front()->shared_key;
              ++clones;
              reused += length;
            }
            j->pos = static_cast<int>(j->prompt.size());
            sample(*j, static_cast<int>((g - begin + 1) * length - 1));
          }
        }
      }
    }
  }
  void prefill_image(job &j) {
    const auto start = clock::now();
    const size_t turn_end = std::min(j.prompt.size(), size_t(j.pos) + prefill_chunk);
    while (size_t(j.pos) < turn_end && !j.cancelled) {
      size_t end = turn_end;
      const float *embedding = nullptr;
      for (const auto &span : j.images.spans) {
        if (span.begin > size_t(j.pos)) { end = std::min(end, span.begin); break; }
        const size_t span_end = span.begin + span.embedding->size()/vision.width;
        if (span_end <= size_t(j.pos)) continue;
        embedding = span.embedding->data() + (j.pos-span.begin)*vision.width;
        end = std::min(end, span_end);
        break;
      }
      batch.n_tokens = 0;
      for (size_t i = j.pos; i < end; ++i) add(j.prompt[i], i, j.slot, i+1 == j.prompt.size());
      evaluate(true, embedding);
      j.pos = int(end);
    }
    j.images.prefill_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-start).count();
    if (size_t(j.pos) == j.prompt.size() && !j.cancelled) {
      j.images.release();
      sample(j, batch.n_tokens-1);
    }
  }
  void score_chunk(job &j) {
    // A row at position i predicts token i+1. Stop before the last input.
    const int last = static_cast<int>(j.prompt.size()) - 1;
    const int first_row = std::max(0, j.score_begin - 1);
    const int width = std::min<int>(lanes, llama_n_ubatch(ctx.get()));
    // Project only the final row of an unscored prefix. Keeping that row
    // in the prefix batch also matches generation's first-step arithmetic.
    const int end = j.pos < first_row ? std::min(first_row + 1, j.pos + prefill_chunk)
                                     : std::min(last, j.pos + width);
    const int start = std::max(j.pos, first_row);
    const int count = std::max(0, end - start);
    batch.n_tokens = 0;
    for (int i = j.pos; i < end; ++i) add(j.prompt[i], i, j.slot, i >= first_row);
    if (batch.n_tokens) evaluate(true, nullptr, count > 0);
    if (count) {
      const int *targets = j.prompt.data() + start + 1;
      double *result = j.observed_probs.data() + (start + 1 - j.score_begin);
      const float *device = light_inkling_device_logits(ctx.get());
      if (device && ranker) {
        require(light_gpu_observed_probs(ranker, device, count, targets, result) == LIGHT_OK,
                "GPU probability reduction failed");
        gpu_scored_tokens += count;
      } else {
        const int size = llama_vocab_n_tokens(vocab);
        for (int r = 0; r < count; ++r) {
          const float *row = llama_get_logits_ith(ctx.get(), start - j.pos + r);
          require(row != nullptr, "Missing score logits");
          const double maximum = *std::max_element(row, row + size);
          double sum = 0;
          for (int i = 0; i < size; ++i) sum += std::exp(row[i] - maximum);
          result[r] = std::exp(row[targets[r]] - maximum) / sum;
        }
      }
      for (int r = 0; r < count; ++r) {
        require(std::isfinite(result[r]) && result[r] >= 0 && result[r] <= 1.00001, "Invalid token probability");
        result[r] = std::min(1.0, result[r]);
      }
      scored_tokens += count;
    }
    j.pos = end;
    if (end == last) {
      std::lock_guard<std::mutex> lock(j.lock);
      finish(j, "completed");
    }
  }
  void step() {
    if (clone && packed_prefill && (arena_bytes || lanes >= 32) && !std::getenv("LIGHT_INKLING_DISABLE_COMMON_PREFIX"))
      prefill_common_prefixes();
    if (packed_prefill)
      prefill_short_batches();
    // Prefill each exact token vector once. Only the owner mutates KV and the
    // four convolution histories.
    for (auto &j : active)
      if (j && j->generated.empty() && !j->terminal) {
        if (j->scoring) {
          if (!j->cancelled) score_chunk(*j);
          continue;
        }
        if (j->images.count) { prefill_image(*j); continue; }
        if (clone && !j->pos && j->prompt.size() > prefill_chunk &&
            std::any_of(active.begin(), active.end(), [&](const auto &owner) {
              return owner && !owner->scoring && owner != j && owner->pos && owner->generated.empty() &&
                     !owner->cancelled && !owner->terminal && owner->prompt == j->prompt;
            })) continue;
        size_t restored = j->pos;
        if (!restored && hits_pin(*j)) {
          llama_memory_seq_cp(llama_get_memory(ctx.get()), lanes, j->slot, -1, -1);
          j->shared_key = pinned;
          restored = pinned->size();
          ++prefix_hits;
          prefix_tokens += restored;
        }
        if (!restored && j->cache_prompt) {
          auto best = host_prefixes.end();
          for (auto it = host_prefixes.begin(); it != host_prefixes.end(); ++it) {
            if (it->key.size() < j->prompt.size() && (best == host_prefixes.end() || it->key.size() > best->key.size()) &&
                std::equal(it->key.begin(), it->key.end(), j->prompt.begin())) best = it;
          }
          if (best != host_prefixes.end()) {
            if (best->state.load(ctx.get(), j->slot)) {
              restored = best->key.size();
              ++prefix_hits;
              prefix_tokens += restored;
              host_prefixes.splice(host_prefixes.begin(), host_prefixes, best);
            } else {
              require(llama_memory_seq_rm(llama_get_memory(ctx.get()), j->slot,-1,-1), "Partial prefix restore");
              prefix_bytes -= best->state.data.size();
              host_prefixes.erase(best);
            }
          }
        }
        const size_t boundary =
            (j->prompt.size() - 1) / prefill_chunk * prefill_chunk;
        // Return to the priority queue between long prefill chunks. Other
        // lanes can decode and a partially prefetched request can spill.
        const size_t turn_end = arena_bytes ? std::min(j->prompt.size(), restored + prefill_chunk) : j->prompt.size();
        for (size_t begin = restored; begin < turn_end;
             begin += prefill_chunk) {
          if (j->cancelled)
            break;
          auto end = std::min(begin + prefill_chunk, j->prompt.size());
          batch.n_tokens = 0;
          for (size_t t = begin; t < end; ++t)
            add(j->prompt[t], t, j->slot, t + 1 == j->prompt.size());
          evaluate(true);
          j->pos = end;
          const int pin_extra = local_rows(end) - (pinned ? local_rows(pinned->size()) : 0);
          if (window_max && j->cache_prompt && end == boundary &&
              (!window_max || (desired_windows()+pin_extra <= window_max &&
                               available_tokens() >= 5*pin_extra + (j->shared_key ? int(j->shared_key->size()) : 0)))) {
            require(llama_memory_seq_rm(llama_get_memory(ctx.get()), lanes, -1, -1), "Prefix release failed");
            llama_memory_seq_cp(llama_get_memory(ctx.get()), j->slot, lanes, -1, -1);
            pinned = std::make_shared<const std::vector<int>>(j->prompt.begin(), j->prompt.begin()+end);
            j->shared_key = pinned;
            sync_windows();
          }
          if (j->cache_prompt && end == boundary) {
            host_prefix entry;
            if (entry.state.save(ctx.get(), j->slot, 512ull << 20)) {
              entry.key.assign(j->prompt.begin(), j->prompt.begin()+end);
              if (host_prefixes.size() == 2) {
                prefix_bytes -= host_prefixes.back().state.data.size();
                host_prefixes.pop_back();
              }
              prefix_bytes += entry.state.data.size();
              host_prefixes.push_front(std::move(entry));
            }
          }
        }
        if (j->cancelled || j->pos < j->prompt.size())
          continue;
        int row = batch.n_tokens - 1;
        if (clone)
          for (auto &f : active)
            if (f && !f->scoring && f != j && !f->pos && !f->terminal && !f->cancelled &&
                f->prompt == j->prompt) {
              llama_memory_seq_cp(llama_get_memory(ctx.get()), j->slot, f->slot,
                                  -1, -1);
              if (unified) {
                if (!j->shared_key) j->shared_key = std::make_shared<const std::vector<int>>(j->prompt);
                f->shared_key = j->shared_key;
              }
              f->pos = j->pos;
              ++clones;
              reused += f->pos;
              sample(*f, row);
            }
        sample(*j, row);
      }
    cleanup();
    batch.n_tokens = 0;
    std::vector<job_ptr> cohort;
    for (auto &j : active)
      if (j && !j->generated.empty() && !j->cancelled && !j->growth_blocked) {
        add(j->generated.back(), j->pos++, j->slot, true);
        cohort.push_back(j);
      }
    if (cohort.empty()) {
      for (auto &j : active) if (j && j->growth_blocked) {
        std::lock_guard<std::mutex> jl(j->lock);
        finish(*j, "failed", "No writable spill storage for context growth");
        break;
      }
      return;
    }
    ++widths[cohort.size()];
    const auto decode_start = clock::now();
    evaluate(false);
    int stride = 0;
    auto *ranked = rank(cohort, stride);
    uint64_t output = 0;
    for (size_t i = 0; i < cohort.size(); ++i)
      output += sample(*cohort[i], i, ranked ? ranked + i * stride : nullptr);
    record_decode_step(decode_start, output);
  }
  void loop() {
    try {
      while (true) {
        execution = 0;
        cleanup();
        admit();
        if (stopping && !running)
          break;
        step();
      }
    } catch (const std::exception &e) {
      execution = 0;
      std::fprintf(stderr, "Inkling worker stopped: %s\n", e.what());
      ++failures;
      std::lock_guard<std::mutex> l(mutex);
      stopping = true;
      for (auto &kv : jobs) {
        auto &j = *kv.second;
        std::lock_guard<std::mutex> jl(j.lock);
        if (!j.terminal)
          finish(j, "failed", e.what());
      }
    }
  }
  // Readers never wait for a GPU step, disk checkpoint or scheduler layout change.
  json occupancy(bool replay = false) {
    int waiting_count = 0, prefill = 0, decode = 0, paused = 0;
    json ids;
    if (replay) ids = {{"waiting", json::array()}, {"admitted", json::array()},
                       {"prefilling", json::array()}, {"decoding", json::array()},
                       {"cancelling", json::array()}};
    pool_sample kv;
    {
      std::lock_guard<std::mutex> lock(live_mutex);
      kv = pool;
      for (const auto &[id, request] : live_requests) {
        const char *group = "waiting";
        switch (request.stage) {
          case phase::paused: ++paused; [[fallthrough]];
          case phase::waiting: ++waiting_count; break;
          case phase::prefill: ++prefill; group = "prefilling"; break;
          case phase::decode: ++decode; group = "decoding"; break;
        }
        if (replay) {
          ids[group].push_back(id);
          if (request.job->cancelled) ids["cancelling"].push_back(id);
        }
      }
    }
    const auto occupied = prefill + decode;
    const int width = execution.load();
    const int preparing = vision.preparing.load();
    json states = {{"waiting", waiting_count}, {"admitted", 0}, {"prefilling", prefill},
                   {"decoding", decode}, {"completed", completed.load()},
                   {"cancelled", cancellations.load()}, {"failed", failed_requests.load()}};
    json m = {{"model","Inkling-2-Mini"}, {"request_states",states},
              {"worker_phase",width < 0 ? "prefill" : width > 0 ? "decode" :
                              occupied || waiting_count ? "scheduling" : preparing ? "vision" : "idle"},
              {"queue_depth",waiting_count}, {"waiting_requests",waiting_count}, {"paused_requests",paused},
              {"active_requests",occupied}, {"admitted",occupied}, {"active_lanes",occupied},
              {"request_concurrency",kv.lanes}, {"free_lane_slots",kv.lanes-occupied},
              {"physical_width",std::max(0,width)}, {"vision_preparing_requests",preparing},
              {"active_pool_tokens",kv.total}, {"kv_total_tokens",kv.total},
              {"kv_free_tokens",kv.free}, {"kv_used_tokens",kv.total-kv.free},
              {"reserved_context_tokens",kv.total-kv.free}, {"gpu_prefix_resident_tokens",kv.pinned},
              {"kv_largest_free_tokens",kv.shared ? kv.free : std::min(kv.slot,kv.free)},
              {"active_slot_context",kv.slot}, {"kv_backing_rows",kv.backing},
              {"window_workspace_rows",kv.scratch}, {"active_shared_kv",kv.shared},
              {"window_rows",kv.window}, {"prompt_tokens",submitted_tokens.load()},
              {"scored_tokens",scored_tokens.load()}, {"gpu_scored_tokens",gpu_scored_tokens.load()},
              {"prefill_evaluated_tokens",evaluated_prompt_tokens.load()}};
    {
      std::lock_guard<std::mutex> lock(token_mutex);
      const auto now = clock_ms();
      expire_tokens(now);
      expire_decode_steps(now);
      const double rate = 1000.0*(generated_tokens-expired_tokens)/throughput_window_ms;
      m["generated_tokens"] = generated_tokens;
      m["reasoning_tokens"] = reasoning_tokens;
      m["completion_tokens_per_second"] = rate;
      m["throughput_window_ms"] = throughput_window_ms;
      m["aggregate_token_throughput"] = rate;
      m["decode_output_tokens"] = decode_output_tokens;
      m["decode_elapsed_ns"] = decode_elapsed_ns;
      m["decode_tokens_per_second"] = recent_decode_ns
          ? json(1e9*recent_decode_tokens/recent_decode_ns) : json(nullptr);
      m["decode_sample_age_ms"] = decode_history.empty()
          ? json(nullptr) : json(now-decode_history.back().end_ms);
    }
    if (replay) {
      m["request_state_counts"] = std::move(states);
      m["request_states"] = std::move(ids);
      m["logical_active_width"] = occupied;
      m["physical_executor_width"] = std::max(0,width);
    }
    return m;
  }
  void observe() {
    uint64_t last = UINT64_MAX;
    bool previously_busy = false;
    while (!stopping) {
      auto m = occupancy(true);
      uint64_t output = m["generated_tokens"];
      bool busy = m["active_requests"] != 0 || m["queue_depth"] != 0 ||
                  m["vision_preparing_requests"] != 0 || m["completion_tokens_per_second"] != 0;
      if (busy || previously_busy || output != last)
        telemetry.emit("occupancy_sample", 0, std::move(m));
      previously_busy = busy;
      last = output;
      std::this_thread::sleep_for(500ms);
    }
  }
  json metrics() {
    auto m = occupancy();
    json cohorts = json::object();
    for (int i = 1; i <= max_parallel; ++i)
      cohorts[std::to_string(i)] = {{"steps", widths[i].load()}};
    auto stats = telemetry.stats();
    m.update(json{{"layout_changes", layout_changes.load()}, {"short_request_lanes",burst_lanes},
            {"max_context_tokens",api_capacity}, {"window_transfers",repartitions.load()},
            {"kv_rows_relocated",moved_rows.load()},
            {"gpu_arena_bytes", arena_bytes}, {"gpu_arena_reservations",inkling_arena_reservations()},
            {"gpu_backend_creations",inkling_gpu_backend_creations()},
            {"completed", completed.load()},
            {"cancelled", cancellations.load()},
            {"inference_errors", failures.load()},
            {"ordinary_prefill_clones", clones.load()},
            {"ordinary_prefill_reused_tokens", reused.load()},
            {"prefix_cache_hits", prefix_hits.load()},
            {"prefix_actual_reuse_tokens", prefix_tokens.load()},
            {"prefix_cache_host_bytes", prefix_bytes.load()},
            {"growth_blocks", growth_blocks.load()},
            {"pause_disk_bytes", paused_bytes.load()}, {"pause_write_failures", pause_write_failures.load()},
            {"pauses", pauses.load()},
            {"resumes", resumes.load()},
            {"gpu_rank_audited_rows", audited_rows.load()},
            {"gpu_ranked_rows", ranked_rows.load()},
            {"rank_tie_fallbacks", tie_fallbacks.load()},
            {"sampling_ns", sample_ns.load()},
            {"prefill_ns", prefill_ns.load()},
            {"decode_ns", decode_ns.load()},
            {"cohorts", cohorts},
            {"telemetry",
             {{"dropped", stats.dropped}, {"disk_errors", stats.disk_errors}, {"written", stats.written}}}});
    return m;
  }
};
} // namespace inkling
