#include "light_deltanet.h"
#include "light_executor.h"
#include "light_speculative.h"
#include "light_llama_mmq.h"
#include "light_model_ops.h"
#include "light_q4k_attn_k_prefill.h"
#include "light_q4k_ffn_gate_prefill.h"
#include "light_q4k_mmq.h"
#include "light_q5k_attn_o_prefill.h"
#include "light_q5k_attn_q_prefill.h"
#include "light_q5k_attn_v_prefill.h"
#include "light_q5k_ffn_up_prefill.h"
#include "light_q5k_prefill.h"
#include "light_q5k_qkv_prefill.h"
#include "light_q6k_attn_o_prefill.h"
#include "light_q8_1_ds4.h"
#include "light_quant.h"
#include "light_stream.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <vector>
#include <new>
#ifdef LIGHT_EXECUTOR_FFN_CAPTURE
#include "light_executor_ffn_probe.h"
static thread_local light_executor_ffn_probe ffn_probe = nullptr;
static thread_local void *ffn_probe_user = nullptr;
extern "C" void light_executor_set_ffn_probe(light_executor_ffn_probe callback,
                                              void *user) {
  ffn_probe = callback;
  ffn_probe_user = user;
}
#endif

struct mmq_trace_event {
  hipEvent_t begin, end;
  uint32_t type, n, k;
};
static thread_local std::vector<mmq_trace_event> mmq_trace_events;
static void mmq_trace_reset() {
  for (const auto &x : mmq_trace_events) {
    (void)hipEventDestroy(x.begin);
    (void)hipEventDestroy(x.end);
  }
  mmq_trace_events.clear();
}
static void mmq_trace_report() {
  struct group {
    uint32_t type, n, k, count;
    double ms;
  };
  std::vector<group> groups;
  for (const auto &x : mmq_trace_events) {
    float ms = 0.0f;
    if (hipEventSynchronize(x.end) == hipSuccess &&
        hipEventElapsedTime(&ms, x.begin, x.end) == hipSuccess) {
      auto it = groups.begin();
      for (; it != groups.end(); ++it)
        if (it->type == x.type && it->n == x.n && it->k == x.k)
          break;
      if (it == groups.end())
        groups.push_back({x.type, x.n, x.k, 1u, ms});
      else {
        it->count++;
        it->ms += ms;
      }
    }
  }
  for (const auto &g : groups)
    std::fprintf(stderr,
                 "light_mmq_kernel_profile type=%u n=%u k=%u calls=%u "
                 "gpu_ms=%.3f mean_ms=%.4f\n",
                 g.type, g.n, g.k, g.count, g.ms, g.ms / g.count);
  mmq_trace_reset();
}

#include "light_fattn_lanes.h"
extern "C" light_status light_fattn_split_capacity(float *, void *, uint64_t, const float *,
    const void *, uint32_t, uint32_t, uint32_t, void *, const void *, uint32_t, bool);

struct block_lane {
  uint32_t sequence, first, rows;
  light_speculative *spec;
};

struct light_speculative {
  void *allocation = nullptr;
  uint64_t bytes = 0;
  uint32_t maximum_rows = 0, rows = 0, sequence = 0;
  float *short_conv = nullptr, *journal = nullptr;
  light_executor_block_output output{};
  light_executor *owner = nullptr;
  light_executor before{}, working{};
};

namespace {
bool executor_ready(const light_executor *e) {
  return e && e->initialized && e->model && e->model->loaded && e->model->runtime.bound;
}
bool overlaps(uint32_t base, uint32_t size, uint32_t other, uint32_t extent) {
  return size && extent && uint64_t(base) < uint64_t(other) + extent &&
         uint64_t(other) < uint64_t(base) + size;
}
bool sequence_fits_pool(const light_executor *e, uint32_t sequence, uint32_t capacity) {
  const auto &s = e->sequence[sequence];
  return capacity && s.kv_capacity_tokens &&
      s.shared_tokens < s.kv_capacity_tokens &&
      (uint64_t)s.shared_base + s.shared_tokens <= capacity &&
      (uint64_t)s.kv_base_token + s.kv_capacity_tokens - s.shared_tokens <= capacity;
}
constexpr uint64_t kConvStateBytes = 3ull * 10240ull * sizeof(float);
constexpr uint64_t kMatrixStateBytes = 48ull * 128ull * 128ull * sizeof(float);
constexpr uint64_t kDeltaLayerStateBytes = kConvStateBytes + kMatrixStateBytes;
constexpr uint64_t kWorkspaceB = 40ull * 1024ull * 1024ull;
constexpr uint64_t kHalfScratch = 90ull * 1024ull * 1024ull;
constexpr uint64_t kQ8Scratch = 112ull * 1024ull * 1024ull;
constexpr uint64_t kTailInputScratch = LIGHT_RUNTIME_TAIL_INPUT_OFFSET;
constexpr uint64_t kTailOutputScratch = LIGHT_RUNTIME_TAIL_OUTPUT_OFFSET;
thread_local light_executor *active_executor = nullptr;
thread_local bool finite_diagnostic = false;
thread_local bool finite_diagnostic_found = false;
thread_local bool reference_prefill = false;
thread_local bool verify_projection = false;
thread_local int block_mmq_policy = -1;
thread_local light_speculative *active_speculation = nullptr;
light_mmq_context *llama_mmq_context() {
  static light_mmq_context *context = light_mmq_context_create();
  return context;
}
light_mmq_type llama_mmq_type(uint32_t type) { return (light_mmq_type)type; }
bool wmma_prefill_requested() {
#ifdef _WIN32
  char *value = nullptr;
  size_t bytes = 0;
  const bool enabled = _dupenv_s(&value, &bytes, "LIGHT_WMMA_PREFILL") == 0 &&
                       value && bytes > 1u;
  std::free(value);
  return enabled;
#else
  return std::getenv("LIGHT_WMMA_PREFILL") != nullptr;
#endif
}
bool trace_q4_finite_requested() {
#ifdef _WIN32
  char *value = nullptr;
  size_t bytes = 0;
  const bool enabled =
      _dupenv_s(&value, &bytes, "LIGHT_TRACE_Q4_FINITE") == 0 && value &&
      bytes > 1u;
  std::free(value);
  return enabled;
#else
  return std::getenv("LIGHT_TRACE_Q4_FINITE") != nullptr;
#endif
}
bool q4_mmq_requested() {
#ifdef _WIN32
  char *value = nullptr;
  size_t bytes = 0;
  const bool enabled =
      _dupenv_s(&value, &bytes, "LIGHT_Q4_MMQ") == 0 && value && bytes > 1u;
  std::free(value);
  return enabled;
#else
  return std::getenv("LIGHT_Q4_MMQ") != nullptr;
#endif
}
light_q4k_mmq_m512 *q4_mmq_module() {
  static light_q4k_mmq_m512 *module = [] {
    light_q4k_mmq_m512 *created = nullptr;
    char *configured = nullptr;
    size_t bytes = 0;
    (void)_dupenv_s(&configured, &bytes, "LIGHT_Q4_MMQ_HSACO");
    const char *path = configured && bytes > 1u
                           ? configured
                           : "assets/luce_q4k_m512_gfx1201.hsaco";
    const light_status status = light_q4k_mmq_m512_create(&created, path);
    std::free(configured);
    return status == LIGHT_OK ? created : nullptr;
  }();
  return module;
}
bool environment_requested(const char *name) {
#ifdef _WIN32
  char *value = nullptr;
  size_t bytes = 0;
  const bool enabled =
      _dupenv_s(&value, &bytes, name) == 0 && value && bytes > 1u;
  std::free(value);
  return enabled;
#else
  return std::getenv(name) != nullptr;
#endif
}
bool exact_mmq_enabled() {
  return !environment_requested("LIGHT_DISABLE_LLAMA_MMQ");
}
bool single_block_mmq() {
  return block_mmq_policy < 0 ? environment_requested("LIGHT_BATCH_MMQ_SINGLE")
                            : block_mmq_policy != 0;
}
bool delta_group_runs_enabled() {
  // Keep the unvalidated candidate opt-in until GPU and replay gates pass.
  static const bool enabled = [] {
#ifdef _WIN32
    char *value = nullptr;
    size_t bytes = 0;
    (void)_dupenv_s(&value, &bytes, "LIGHT_DELTA_GROUP_RUNS");
    const bool use_runs = value && std::strcmp(value, "1") == 0;
    std::free(value);
    return use_runs;
#else
    const char *value = std::getenv("LIGHT_DELTA_GROUP_RUNS");
    return value && std::strcmp(value, "1") == 0;
#endif
  }();
  return enabled;
}
bool environment_layer_enabled(const char *name, uint32_t layer) {
#ifdef _WIN32
  char *value = nullptr;
  size_t bytes = 0;
  if (_dupenv_s(&value, &bytes, name) != 0 || !value || bytes <= 1u) {
    std::free(value);
    return false;
  }
  char *end = nullptr;
  const unsigned long maximum = std::strtoul(value, &end, 10);
  const bool enabled = end != value && *end == '\0' && layer <= maximum;
  std::free(value);
  return enabled;
#else
  const char *value = std::getenv(name);
  if (!value)
    return false;
  char *end = nullptr;
  const unsigned long maximum = std::strtoul(value, &end, 10);
  return end != value && *end == '\0' && layer <= maximum;
#endif
}
bool environment_u32_matches(const char *name, uint32_t expected) {
#ifdef _WIN32
  char *value = nullptr;
  size_t bytes = 0;
  if (_dupenv_s(&value, &bytes, name) != 0 || !value || bytes <= 1u) {
    std::free(value);
    return false;
  }
  char *end = nullptr;
  const unsigned long parsed = std::strtoul(value, &end, 10);
  const bool matches = end != value && *end == '\0' && parsed == expected;
  std::free(value);
  return matches;
#else
  const char *value = std::getenv(name);
  if (!value)
    return false;
  char *end = nullptr;
  const unsigned long parsed = std::strtoul(value, &end, 10);
  return end != value && *end == '\0' && parsed == expected;
#endif
}
light_status trace_layer_values(uint32_t layer, uint32_t rows,
                                const float *values) {
  const bool trace_all = environment_requested("LIGHT_TRACE_LAYERS");
  if ((!trace_all && !finite_diagnostic) ||
      (finite_diagnostic && finite_diagnostic_found))
    return LIGHT_OK;
  std::vector<float> host((uint64_t)rows * 5120u);
  if (hipMemcpy(host.data(), values, host.size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess)
    return LIGHT_ERR_IO;
  float maximum = 0.0f;
  size_t bad = host.size();
  for (size_t i = 0; i < host.size(); ++i) {
    if (!std::isfinite(host[i])) {
      bad = i;
      break;
    }
    maximum = std::fmax(maximum, std::fabs(host[i]));
  }
  std::fprintf(stderr, "light_layer_trace layer=%u rows=%u max=%g bad=%zu\n",
               layer, rows, maximum, bad);
  if (finite_diagnostic && bad != host.size()) {
    finite_diagnostic_found = true;
    std::fprintf(stderr,
                 "light_nonfinite_first stage=block_tail layer=%u rows=%u "
                 "element=%zu\n",
                 layer, rows, bad);
  }
  return LIGHT_OK;
}
light_status trace_attention_values(const char *stage, uint32_t layer,
                                    const float *values, uint64_t elements) {
  if (!environment_requested("LIGHT_TRACE_ATTENTION") ||
      elements > 512ull * 12288ull)
    return LIGHT_OK;
  std::vector<float> host(elements);
  if (hipMemcpy(host.data(), values, elements * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess)
    return LIGHT_ERR_IO;
  double maximum = 0.0;
  uint64_t bad = elements;
  for (uint64_t i = 0; i < elements; ++i) {
    if (!std::isfinite(host[i])) {
      bad = i;
      break;
    }
    maximum = std::fmax(maximum, std::fabs((double)host[i]));
  }
  std::fprintf(stderr,
               "light_attention_trace layer=%u stage=%s max=%g bad=%llu\n",
               layer, stage, maximum, (unsigned long long)bad);
  return LIGHT_OK;
}

template <class F>
light_status measured(light_executor_profile_group group, uint64_t launches,
                      F &&call) {
  light_executor *e = active_executor;
  if (!e || !e->profile_enabled)
    return call();
  static thread_local hipEvent_t begin = nullptr, end = nullptr;
  if ((!begin && hipEventCreate(&begin) != hipSuccess) ||
      (!end && hipEventCreate(&end) != hipSuccess))
    return LIGHT_ERR_IO;
  using clock = std::chrono::steady_clock;
  if (hipEventRecord(begin) != hipSuccess)
    return LIGHT_ERR_IO;
  const auto dispatch_begin = clock::now();
  const light_status status = call();
  const hipError_t record_status = hipEventRecord(end);
  const auto dispatch_end = clock::now();
  const auto sync_begin = clock::now();
  const hipError_t sync_status = hipEventSynchronize(end);
  const auto sync_end = clock::now();
  float gpu_ms = 0.0f;
  const hipError_t elapsed_status = hipEventElapsedTime(&gpu_ms, begin, end);
  if (record_status != hipSuccess || sync_status != hipSuccess ||
      elapsed_status != hipSuccess)
    return LIGHT_ERR_IO;
  e->profile.gpu_ms[group] += gpu_ms;
  e->profile.kernel_launches[group] += launches;
  e->profile.cpu_dispatch_ms +=
      std::chrono::duration<double, std::milli>(dispatch_end - dispatch_begin)
          .count();
  e->profile.synchronization_ms +=
      std::chrono::duration<double, std::milli>(sync_end - sync_begin).count();
  return status;
}

light_executor_profile_group projection_group(light_gguf_role role) {
  switch (role) {
  case LIGHT_GGUF_ROLE_FFN_GATE:
    return LIGHT_EXEC_PROFILE_FFN_GATE;
  case LIGHT_GGUF_ROLE_FFN_UP:
    return LIGHT_EXEC_PROFILE_FFN_UP;
  case LIGHT_GGUF_ROLE_FFN_DOWN:
    return LIGHT_EXEC_PROFILE_FFN_DOWN;
  case LIGHT_GGUF_ROLE_ATTN_Q:
  case LIGHT_GGUF_ROLE_ATTN_K:
  case LIGHT_GGUF_ROLE_ATTN_V:
    return LIGHT_EXEC_PROFILE_ATTN_QKV;
  case LIGHT_GGUF_ROLE_ATTN_O:
    return LIGHT_EXEC_PROFILE_ATTN_OUTPUT;
  case LIGHT_GGUF_ROLE_ATTN_QKV:
  case LIGHT_GGUF_ROLE_ATTN_GATE:
  case LIGHT_GGUF_ROLE_SSM_ALPHA:
  case LIGHT_GGUF_ROLE_SSM_BETA:
  case LIGHT_GGUF_ROLE_SSM_OUT:
    return LIGHT_EXEC_PROFILE_DELTA_PROJECTION;
  default:
    return LIGHT_EXEC_PROFILE_OTHER;
  }
}
light_status profile_cast(uint16_t *out, const float *in, uint64_t elements) {
  return measured(LIGHT_EXEC_PROFILE_OTHER, 1u,
                  [&] { return light_cast_f16(out, in, elements, nullptr); });
}
light_status profile_cast_pair(uint16_t *high, uint16_t *low, const float *in,
                               uint64_t elements) {
  return measured(LIGHT_EXEC_PROFILE_OTHER, 1u, [&] {
    return light_cast_f16_pair(high, low, in, elements, nullptr);
  });
}
light_status profile_round(float *data, uint64_t elements) {
  return measured(LIGHT_EXEC_PROFILE_OTHER, 1u,
                  [&] { return light_round_f16_f32(data, elements, nullptr); });
}

light_status diagnose_projection_values(const light_model_block &block,
                                        light_gguf_role role,
                                        const float *values, uint32_t rows,
                                        uint32_t columns) {
  if (!finite_diagnostic || finite_diagnostic_found)
    return LIGHT_OK;
  const uint64_t count = (uint64_t)rows * columns;
  std::vector<float> host(count);
  if (hipMemcpy(host.data(), values, count * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess)
    return LIGHT_ERR_IO;
  for (uint64_t i = 0; i < count; ++i)
    if (!std::isfinite(host[i])) {
      finite_diagnostic_found = true;
      std::fprintf(stderr,
                   "light_nonfinite_first stage=projection layer=%u role=%u "
                   "rows=%u columns=%u element=%llu\n",
                   block.layer, (unsigned)role, rows, columns,
                   (unsigned long long)i);
      break;
    }
  return LIGHT_OK;
}

const light_gguf_tensor *tensor(const light_native_model *m,
                                const light_model_block &b,
                                light_gguf_role role, const void **device) {
  int32_t i = b.tensor_index[(uint32_t)role];
  if (i < 0 || (uint64_t)i >= m->inventory.tensor_count)
    return nullptr;
  *device = light_native_tensor_device(m, (uint32_t)i);
  return *device ? &m->inventory.tensors[i] : nullptr;
}
// The ordinary four/eight-lane path computes both terms of its compensated
// projection in one weight traversal. Each row retains its original FP32 sum.
light_status compensated_projection(light_mmq_context *ctx, light_mmq_type type,
    const light_mmq_matrix &matrix, const float *in, float *out,
    unsigned char *workspace, uint32_t rows) {
  auto *packed = workspace + (100ull << 20);
  auto *products = (float *)(workspace + (104ull << 20));
  if (light_mmq_pack_compensated(type, in, packed, (uint32_t)matrix.k, rows, nullptr))
    return LIGHT_ERR_IO;
  if (rows == 8 && matrix.m % 64 == 0 &&
      (type == LIGHT_MMQ_Q4_K || type == LIGHT_MMQ_Q5_K ||
       type == LIGHT_MMQ_Q6_K || type == LIGHT_MMQ_IQ4_XS) &&
      !environment_requested("LIGHT_DISABLE_DECODE_MMQ8"))
    return light_mmq_compensated_eight(type, &matrix, packed, out, nullptr) ? LIGHT_ERR_IO : LIGHT_OK;
  if (light_mmq_launch_packed(ctx, type, &matrix, packed, products, 2u*rows, nullptr))
    return LIGHT_ERR_IO;
  const size_t count = size_t(rows)*matrix.m;
  return light_add_f32(out, products, products+count, count, nullptr);
}
light_status project(light_native_model *m, const light_model_block &b,
                     light_gguf_role role, float *out, const float *in,
                     uint32_t rows, uint32_t n, uint32_t k,
                     const uint16_t *half_input = nullptr,
                     const uint16_t *half_input_low = nullptr,
                     bool input_prepacked = false, uint32_t useful_rows = 0) {
  const void *w = nullptr;
  const light_gguf_tensor *t = tensor(m, b, role, &w);
  if (!t || t->n_dims != 2u || t->dims[0] != k || t->dims[1] != n)
    return LIGHT_ERR_FORMAT;
  const bool pad_tail = rows >= 16u && rows < LIGHT_RUNTIME_PREFILL_ROWS &&
                        active_executor && active_executor->batch == 1u &&
                        !reference_prefill && !verify_projection &&
                        !environment_requested("LIGHT_DISABLE_PREFILL_PADDING");
  const bool iq4nl_ffn =
      t->ggml_type == 20u &&
      (role == LIGHT_GGUF_ROLE_FFN_GATE || role == LIGHT_GGUF_ROLE_FFN_UP ||
       role == LIGHT_GGUF_ROLE_FFN_DOWN);
  const bool q3k_ffn =
      t->ggml_type == 11u &&
      (role == LIGHT_GGUF_ROLE_FFN_GATE || role == LIGHT_GGUF_ROLE_FFN_UP ||
       role == LIGHT_GGUF_ROLE_FFN_DOWN);
  const bool q4k_ffn =
      t->ggml_type == 12u &&
      (role == LIGHT_GGUF_ROLE_FFN_GATE || role == LIGHT_GGUF_ROLE_FFN_UP ||
       role == LIGHT_GGUF_ROLE_FFN_DOWN);
  const bool iq4xs_ffn =
      t->ggml_type == 23u &&
      (role == LIGHT_GGUF_ROLE_FFN_GATE || role == LIGHT_GGUF_ROLE_FFN_UP ||
       role == LIGHT_GGUF_ROLE_FFN_DOWN);
  const bool ffn_role = role == LIGHT_GGUF_ROLE_FFN_GATE ||
                        role == LIGHT_GGUF_ROLE_FFN_UP ||
                        role == LIGHT_GGUF_ROLE_FFN_DOWN;
  const bool mmq_all_roles = exact_mmq_enabled();
  const bool batch_mmq = (rows == 2u || rows == 4u || rows == 8u ||
                         (verify_projection && rows > 1u &&
                          (rows <= LIGHT_EXECUTOR_VERIFY_MAX_ROWS || rows == 128u || rows == 256u))) &&
                         !environment_requested("LIGHT_DISABLE_BATCH_MMQ");
  if (rows == 2u && !environment_requested("LIGHT_DISABLE_BATCH_Q8_SHARED") &&
      (t->ggml_type == 12u || t->ggml_type == 13u || t->ggml_type == 14u ||
       t->ggml_type == 23u) &&
      active_executor) {
    unsigned char *packed =
        (unsigned char *)active_executor->model->runtime.plan
            .region[LIGHT_RUNTIME_REGION_PROJECTION]
            .address +
        kQ8Scratch;
    light_status ps = light_q8_1_ds4_pack(packed, in, rows, k, nullptr);
    if (ps != LIGHT_OK)
      return ps;
    switch (t->ggml_type) {
    case 12u:
      return light_q4k_q8_matvec_rows2_launch(out, packed, w, n, k, nullptr);
    case 13u:
      return light_q5k_q8_matvec_rows2_launch(out, packed, w, n, k, nullptr);
    case 14u:
      return light_q6k_q8_matvec_rows2_launch(out, packed, w, n, k, nullptr);
    case 23u:
      return light_iq4xs_q8_matvec_rows2_launch(out, packed, w, n, k,
                                                 nullptr);
    default:
      break;
    }
  }
  // MMQ columns are independent. Execute the original prefill projection on
  // the live input and output directly. The small Q8 projection uses different
  // arithmetic at <=64 rows, so retain its padded dispatch in that range.
  const bool trim_tail = pad_tail && (n > 64u || rows > 64u) &&
      !environment_requested("LIGHT_DISABLE_TAIL_MMQ_TRIM") &&
      !environment_requested("LIGHT_LLAMA_MMQ_DUAL");
  if ((rows == 512u || trim_tail || batch_mmq) && (ffn_role || mmq_all_roles) &&
      (t->ggml_type == 8u || t->ggml_type == 11u || t->ggml_type == 12u ||
       t->ggml_type == 13u || t->ggml_type == 14u || t->ggml_type == 20u ||
       t->ggml_type == 23u) &&
      !(k & 255u) && exact_mmq_enabled() &&
      (!environment_requested("LIGHT_LLAMA_MMQ_SKIP_TYPE") ||
       !environment_u32_matches("LIGHT_LLAMA_MMQ_SKIP_TYPE", t->ggml_type)) &&
      (!environment_requested("LIGHT_LLAMA_MMQ_MAX") ||
       environment_layer_enabled("LIGHT_LLAMA_MMQ_MAX", b.layer)) &&
      (!batch_mmq || !environment_requested("LIGHT_BATCH_MMQ_MAX") ||
       environment_layer_enabled("LIGHT_BATCH_MMQ_MAX", b.layer)) &&
      (!batch_mmq || !environment_requested("LIGHT_BATCH_MMQ_ROLE") ||
       environment_u32_matches("LIGHT_BATCH_MMQ_ROLE", (uint32_t)role)) &&
      (!environment_requested("LIGHT_LLAMA_MMQ_ONLY_LAYER") ||
       environment_u32_matches("LIGHT_LLAMA_MMQ_ONLY_LAYER", b.layer)) &&
      (!environment_requested("LIGHT_LLAMA_MMQ_ROLE") ||
       environment_u32_matches("LIGHT_LLAMA_MMQ_ROLE", (uint32_t)role)) &&
      active_executor) {
    unsigned char *packed =
        (unsigned char *)active_executor->model->runtime.plan
            .region[LIGHT_RUNTIME_REGION_PROJECTION]
            .address +
        kQ8Scratch;
    const bool trace_llama_mmq = environment_requested("LIGHT_TRACE_LLAMA_MMQ");
    const bool exact_single_type =
        t->ggml_type == 8u || t->ggml_type == 20u || t->ggml_type == 21u;
    const bool compensated_mmq =
        environment_requested("LIGHT_LLAMA_MMQ_DUAL") ||
        (batch_mmq && !exact_single_type &&
         !single_block_mmq() &&
         (!environment_requested("LIGHT_BATCH_MMQ_SINGLE_TYPE") ||
          !environment_u32_matches("LIGHT_BATCH_MMQ_SINGLE_TYPE",
                                   t->ggml_type)));
    const auto llama_mmq_begin = std::chrono::steady_clock::now();
    if (trace_llama_mmq)
      std::fprintf(stderr,
                   "light_llama_mmq_begin layer=%u role=%u type=%u n=%u k=%u\n",
                   b.layer, (unsigned)role, t->ggml_type, n, k);
    light_status status = measured(projection_group(role), 2u, [&] {
      light_mmq_context *context = llama_mmq_context();
      if (!context)
        return LIGHT_ERR_IO;
      const light_mmq_type type = llama_mmq_type(t->ggml_type);
      static thread_local const float *cached_input = nullptr;
      static thread_local uint32_t cached_k = 0, cached_rows = 0,
                                   cached_layout = UINT32_MAX,
                                   cached_type = UINT32_MAX,
                                   cached_layer = UINT32_MAX,
                                   cached_role = UINT32_MAX;
      const uint32_t layout = t->ggml_type == 12u || t->ggml_type == 13u;
      if (!verify_projection && (rows == 4u || rows == 8u) && compensated_mmq &&
          !input_prepacked && !environment_requested("LIGHT_DISABLE_FUSED_COMPENSATION")) {
        cached_input = nullptr;
        const light_mmq_matrix matrix{w, k, n, (int64_t)(t->byte_size/n)};
        auto *base = (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION].address;
        return compensated_projection(context, type, matrix, in, out, base, rows);
      }
      int e = 0;
      const bool reuse_gate_pack =
          role == LIGHT_GGUF_ROLE_FFN_UP &&
          cached_role == LIGHT_GGUF_ROLE_FFN_GATE && cached_layer == b.layer &&
          cached_input == in && cached_k == k && cached_rows == rows &&
          cached_layout == layout && cached_type == t->ggml_type;
      if (!input_prepacked && !reuse_gate_pack) {
        e = light_mmq_pack_q8_1(type, in, packed, k, rows, nullptr);
        if (e != 0)
          return LIGHT_ERR_IO;
      }
      cached_input = in;
      cached_k = k;
      cached_rows = rows;
      cached_layout = layout;
      cached_type = t->ggml_type;
      cached_layer = b.layer;
      cached_role = role;
      const light_mmq_matrix matrix = {w, (int64_t)k, (int64_t)n,
                                       (int64_t)(t->byte_size / n)};
      if (batch_mmq && compensated_mmq) {
        unsigned char *base =
            (unsigned char *)active_executor->model->runtime.plan
                .region[LIGHT_RUNTIME_REGION_PROJECTION]
                .address;
        float *residual_input = (float *)(base +
            (verify_projection ? 120ull : 96ull) * 1024ull * 1024ull);
        unsigned char *combined_packed = base +
            (verify_projection ? 128ull : 100ull) * 1024ull * 1024ull;
        float *combined_output = (float *)(base +
            (verify_projection ? 136ull : 104ull) * 1024ull * 1024ull);
        const size_t packed_bytes = light_mmq_q8_1_bytes(k, rows);
        unsigned char *packed_residual = packed + packed_bytes;
        const bool ds4 = t->ggml_type == 12u || t->ggml_type == 13u;
        light_status s =
            ds4 ? light_q8_residual_f32(residual_input, in, packed, rows, k,
                                        nullptr)
                : light_q8_d4_residual_f32(residual_input, in, packed, rows, k,
                                           nullptr);
        if (s == LIGHT_OK &&
            light_mmq_pack_q8_1(type, residual_input, packed_residual, k, rows,
                                nullptr) != 0)
          s = LIGHT_ERR_IO;
        if (s == LIGHT_OK && ds4)
          s = light_q8_sum_correction(packed_residual, in, packed, rows, k,
                                      nullptr);
        if (s == LIGHT_OK)
          s = light_q8_interleave_rows(combined_packed, packed, packed_residual,
                                       rows, k, nullptr);
        if (s == LIGHT_OK &&
            light_mmq_launch_packed(context, type, &matrix, combined_packed,
                                    combined_output, rows * 2u, nullptr) != 0)
          s = LIGHT_ERR_IO;
        if (s == LIGHT_OK)
          s = light_add_f32(out, combined_output,
                            combined_output + (uint64_t)rows * n,
                            (uint64_t)rows * n, nullptr);
        return s;
      }
      hipEvent_t tb = nullptr, te = nullptr;
      const bool trace_events = environment_requested("LIGHT_TRACE_MMQ_EVENTS");
      if (trace_events && (hipEventCreate(&tb) != hipSuccess ||
                           hipEventCreate(&te) != hipSuccess ||
                           hipEventRecord(tb) != hipSuccess))
        return LIGHT_ERR_IO;
      e = light_mmq_launch_packed(context, type, &matrix, packed, out, rows,
                                  nullptr);
      if (trace_events) {
        if (hipEventRecord(te) != hipSuccess)
          return LIGHT_ERR_IO;
        mmq_trace_events.push_back({tb, te, t->ggml_type, n, k});
      }
      if (e != 0 || !compensated_mmq)
        return e == 0 ? LIGHT_OK : LIGHT_ERR_IO;
      unsigned char *base =
          (unsigned char *)active_executor->model->runtime.plan
              .region[LIGHT_RUNTIME_REGION_PROJECTION]
              .address;
      float *residual_input =
          (float *)(base +
                    (batch_mmq ? 96ull * 1024ull * 1024ull : kWorkspaceB));
      unsigned char *packed_residual =
          base +
          (batch_mmq ? 100ull * 1024ull * 1024ull : 76ull * 1024ull * 1024ull);
      float *residual_output =
          (float *)(base +
                    (batch_mmq ? 104ull * 1024ull * 1024ull : kHalfScratch));
      const bool ds4 = t->ggml_type == 12u || t->ggml_type == 13u;
      light_status s = ds4 ? light_q8_residual_f32(residual_input, in, packed,
                                                   rows, k, nullptr)
                           : light_q8_d4_residual_f32(residual_input, in,
                                                      packed, rows, k, nullptr);
      if (s == LIGHT_OK &&
          light_mmq_pack_q8_1(type, residual_input, packed_residual, k, rows,
                              nullptr) != 0)
        s = LIGHT_ERR_IO;
      if (s == LIGHT_OK && ds4)
        s = light_q8_sum_correction(packed_residual, in, packed, rows, k,
                                    nullptr);
      if (s == LIGHT_OK &&
          light_mmq_launch_packed(context, type, &matrix, packed_residual,
                                  residual_output, rows, nullptr) != 0)
        s = LIGHT_ERR_IO;
      if (s == LIGHT_OK)
        s = light_add_f32(out, out, residual_output, (uint64_t)rows * n,
                          nullptr);
      if (s == LIGHT_OK && environment_requested("LIGHT_LLAMA_MMQ_TRIPLE"))
        s = ds4 ? light_q8_residual_f32(residual_input, residual_input,
                                        packed_residual, rows, k, nullptr)
                : light_q8_d4_residual_f32(residual_input, residual_input,
                                           packed_residual, rows, k, nullptr);
      if (s == LIGHT_OK && environment_requested("LIGHT_LLAMA_MMQ_TRIPLE") &&
          light_mmq_pack_q8_1(type, residual_input, packed_residual, k, rows,
                              nullptr) != 0)
        s = LIGHT_ERR_IO;
      if (s == LIGHT_OK && environment_requested("LIGHT_LLAMA_MMQ_TRIPLE") &&
          light_mmq_launch_packed(context, type, &matrix, packed_residual,
                                  residual_output, rows, nullptr) != 0)
        s = LIGHT_ERR_IO;
      if (s == LIGHT_OK && environment_requested("LIGHT_LLAMA_MMQ_TRIPLE"))
        s = light_add_f32(out, out, residual_output, (uint64_t)rows * n,
                          nullptr);
      return s;
    });
    if (trace_llama_mmq) {
      const hipError_t sync = hipDeviceSynchronize();
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - llama_mmq_begin)
              .count();
      std::fprintf(
          stderr,
          "light_llama_mmq_end layer=%u role=%u status=%d hip=%d ms=%.3f\n",
          b.layer, (unsigned)role, (int)status, (int)sync, elapsed_ms);
      if (sync != hipSuccess)
        return LIGHT_ERR_IO;
    }
    return status;
  }
  if (pad_tail) {
    unsigned char *base =
        (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION]
            .address;
    float *padded_input = (float *)(base + kTailInputScratch);
    float *padded_output = (float *)(base + kTailOutputScratch);
    const uint64_t input_elements = (uint64_t)LIGHT_RUNTIME_PREFILL_ROWS * k;
    const uint64_t output_elements = (uint64_t)LIGHT_RUNTIME_PREFILL_ROWS * n;
    if (kTailInputScratch + input_elements * sizeof(float) >
            kTailOutputScratch ||
        kTailOutputScratch + output_elements * sizeof(float) >
            m->runtime.plan.sizes.projection_bytes)
      return LIGHT_ERR_STATE;
    hipStream_t stream = (hipStream_t)light_stream_resolve(nullptr);
    if (hipMemcpyAsync(padded_input, in, (uint64_t)rows * k * sizeof(float),
                       hipMemcpyDeviceToDevice, stream) != hipSuccess ||
        hipMemsetAsync(padded_input + (uint64_t)rows * k, 0,
                       (input_elements - (uint64_t)rows * k) * sizeof(float),
                       stream) != hipSuccess)
      return LIGHT_ERR_IO;
    light_status status = project(
        m, b, role, padded_output, padded_input,
        (uint32_t)LIGHT_RUNTIME_PREFILL_ROWS, n, k, nullptr, nullptr, false,
        environment_requested("LIGHT_DISABLE_TAIL_MMQ_TRIM") ? 0u : rows);
    if (status != LIGHT_OK)
      return status;
    if (hipMemcpyAsync(out, padded_output,
                       (uint64_t)rows * n * sizeof(float),
                       hipMemcpyDeviceToDevice, stream) != hipSuccess)
      return LIGHT_ERR_IO;
    return diagnose_projection_values(b, role, out, rows, n);
  }
  if (rows == 1u &&
      (t->ggml_type == 8u || q4k_ffn || t->ggml_type == 13u ||
       t->ggml_type == 14u || iq4xs_ffn) &&
      active_executor) {
    unsigned char *packed =
        (unsigned char *)active_executor->model->runtime.plan
            .region[LIGHT_RUNTIME_REGION_PROJECTION]
            .address +
        kHalfScratch;
    return measured(projection_group(role), 2u, [&] {
      light_status s = light_q8_1_ds4_pack(packed, in, 1u, k, nullptr);
      if (s != LIGHT_OK)
        return s;
      if (t->ggml_type == 8u)
        return light_q8_q8_matvec_launch(out, packed, w, n, k, nullptr);
      if (t->ggml_type == 20u)
        return light_iq4nl_q8_matvec_launch(out, packed, w, n, k, nullptr);
      if (t->ggml_type == 11u)
        return light_q3k_q8_matvec_launch(out, packed, w, n, k, nullptr);
      if (t->ggml_type == 12u)
        return light_q4k_q8_matvec_launch(out, packed, w, n, k, nullptr);
      if (t->ggml_type == 13u)
        return light_q5k_q8_matvec_launch(out, packed, w, n, k, nullptr);
      if (t->ggml_type == 14u)
        return light_q6k_q8_matvec_launch(out, packed, w, n, k, nullptr);
      return light_iq4xs_q8_matvec_launch(out, packed, w, n, k, nullptr);
    });
  }
  if (rows == 512u && t->ggml_type == 13u &&
      environment_requested("LIGHT_Q8_MMQ_Q5") &&
      (!environment_requested("LIGHT_Q8_MMQ_Q5_MAX") ||
       environment_layer_enabled("LIGHT_Q8_MMQ_Q5_MAX", b.layer)) &&
      (!environment_requested("LIGHT_Q8_MMQ_Q5_ROLE") ||
       environment_u32_matches("LIGHT_Q8_MMQ_Q5_ROLE", (uint32_t)role)) &&
      (!environment_requested("LIGHT_Q8_MMQ_Q5_SKIP_ROLE") ||
       !environment_u32_matches("LIGHT_Q8_MMQ_Q5_SKIP_ROLE", (uint32_t)role)) &&
      active_executor) {
    unsigned char *packed =
        (unsigned char *)active_executor->model->runtime.plan
            .region[LIGHT_RUNTIME_REGION_PROJECTION]
            .address +
        kQ8Scratch;
    const auto q5_begin = std::chrono::steady_clock::now();
    const bool q5_dual = environment_requested("LIGHT_Q8_MMQ_Q5_DUAL");
    unsigned char *q5_base =
        (unsigned char *)active_executor->model->runtime.plan
            .region[LIGHT_RUNTIME_REGION_PROJECTION]
            .address;
    if (q5_dual)
      packed = q5_base + 76ull * 1024ull * 1024ull;
    const char *q5_stage = "pack-primary";
    light_status q5_status =
        measured(projection_group(role), q5_dual ? 7u : 2u, [&] {
          light_status s = light_q8_1_ds4_pack(packed, in, rows, k, nullptr);
          if (s != LIGHT_OK)
            return s;
          q5_stage = "mmq-primary";
          s = environment_requested("LIGHT_Q8_MMQ_Q5_DP4A")
                  ? light_q5k_q8_m512_tiled_launch(out, packed, w, n, k,
                                                   nullptr)
                  : light_q5k_q8_m512_simple_launch(out, packed, w, n, k,
                                                    nullptr);
          if (s != LIGHT_OK || !q5_dual)
            return s;
          unsigned char *base = q5_base;
          float *residual_input =
              (float *)(base + (k == 17408u ? kHalfScratch
                                            : 100ull * 1024ull * 1024ull));
          unsigned char *packed_residual = base + 124ull * 1024ull * 1024ull;
          q5_stage = "residual";
          s = light_q8_residual_f32(residual_input, in, packed, rows, k,
                                    nullptr);
          if (s == LIGHT_OK) {
            q5_stage = "pack-residual";
            s = light_q8_1_ds4_pack(packed_residual, residual_input, rows, k,
                                    nullptr);
          }
          if (s == LIGHT_OK) {
            q5_stage = "sum-correction";
            s = light_q8_sum_correction(packed_residual, in, packed, rows, k,
                                        nullptr);
          }
          if (s == LIGHT_OK) {
            q5_stage = "mmq-residual";
            s = light_q5k_q8_m512_add_launch(out, packed_residual, w, n, k,
                                             nullptr);
          }
          if (s == LIGHT_OK &&
              environment_requested("LIGHT_Q8_MMQ_Q5_TRIPLE")) {
            q5_stage = "residual-second";
            s = light_q8_residual_f32(residual_input, residual_input,
                                      packed_residual, rows, k, nullptr);
          }
          if (s == LIGHT_OK &&
              environment_requested("LIGHT_Q8_MMQ_Q5_TRIPLE")) {
            q5_stage = "pack-second";
            s = light_q8_1_ds4_pack(packed_residual, residual_input, rows, k,
                                    nullptr);
          }
          if (s == LIGHT_OK &&
              environment_requested("LIGHT_Q8_MMQ_Q5_TRIPLE")) {
            q5_stage = "mmq-second";
            s = light_q5k_q8_m512_add_launch(out, packed_residual, w, n, k,
                                             nullptr);
          }
          return s;
        });
    if (q5_status == LIGHT_OK &&
        environment_requested("LIGHT_COMPARE_Q5_MMQ")) {
      std::vector<float> mmq((uint64_t)rows * n), reference(mmq.size());
      if (hipMemcpy(mmq.data(), out, mmq.size() * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess)
        return LIGHT_ERR_IO;
      q5_status =
          light_quant_matmul_f32(out, in, w, t->ggml_type, rows, n, k, nullptr);
      if (q5_status != LIGHT_OK ||
          hipMemcpy(reference.data(), out, reference.size() * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess)
        return LIGHT_ERR_IO;
      double maximum = 0.0, mean = 0.0, refmax = 0.0;
      for (size_t i = 0; i < mmq.size(); ++i) {
        maximum = std::fmax(maximum, std::fabs((double)mmq[i] - reference[i]));
        mean += std::fabs((double)mmq[i] - reference[i]);
        refmax = std::fmax(refmax, std::fabs((double)reference[i]));
      }
      std::fprintf(stderr,
                   "light_q5_compare layer=%u role=%u n=%u k=%u max=%g mean=%g "
                   "refmax=%g\n",
                   b.layer, (unsigned)role, n, k, maximum, mean / mmq.size(),
                   refmax);
    }
    if (environment_requested("LIGHT_TRACE_Q5_MMQ")) {
      const hipError_t sync_status = hipDeviceSynchronize();
      const double milliseconds =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - q5_begin)
              .count();
      std::fprintf(stderr,
                   "light_q5_mmq layer=%u role=%u n=%u k=%u ms=%.3f status=%d "
                   "stage=%s\n",
                   b.layer, (unsigned)role, n, k, milliseconds,
                   sync_status == hipSuccess ? (int)q5_status
                                             : (int)LIGHT_ERR_IO,
                   q5_stage);
    }
    return q5_status;
  }
  if (rows == 512u && t->ggml_type == 12u && (ffn_role || mmq_all_roles) &&
      environment_requested("LIGHT_Q8_MMQ_Q4") &&
      (!environment_requested("LIGHT_Q8_MMQ_Q4_MAX") ||
       environment_layer_enabled("LIGHT_Q8_MMQ_Q4_MAX", b.layer)) &&
      active_executor) {
    unsigned char *packed =
        (unsigned char *)active_executor->model->runtime.plan
            .region[LIGHT_RUNTIME_REGION_PROJECTION]
            .address +
        kQ8Scratch;
    const auto q4_begin = std::chrono::steady_clock::now();
    light_status q4_status = measured(projection_group(role), 2u, [&] {
      light_status s = light_q8_1_ds4_pack(packed, in, rows, k, nullptr);
      return s == LIGHT_OK
                 ? light_q4k_q8_m512_large_launch(out, packed, w, n, k, nullptr)
                 : s;
    });
    if (environment_requested("LIGHT_TRACE_Q4_MMQ")) {
      const hipError_t sync_status = hipDeviceSynchronize();
      const double milliseconds =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - q4_begin)
              .count();
      std::fprintf(
          stderr, "light_q4_mmq layer=%u role=%u n=%u k=%u ms=%.3f status=%d\n",
          b.layer, (unsigned)role, n, k, milliseconds,
          sync_status == hipSuccess ? (int)q4_status : (int)LIGHT_ERR_IO);
    }
    return q4_status;
  }
  if (rows == 512u && t->ggml_type == 11u && (ffn_role || mmq_all_roles) &&
      !(n & 127u) && !(k & 255u) && environment_requested("LIGHT_Q8_MMQ_Q3") &&
      active_executor) {
    unsigned char *packed =
        (unsigned char *)active_executor->model->runtime.plan
            .region[LIGHT_RUNTIME_REGION_PROJECTION]
            .address +
        kQ8Scratch;
    return measured(projection_group(role), 2u, [&] {
      light_status s = light_q8_1_d4_pack(packed, in, rows, k, nullptr);
      return s == LIGHT_OK
                 ? light_q3k_q8_m512_large_launch(out, packed, w, n, k, nullptr)
                 : s;
    });
  }
  if (rows == 512u && t->ggml_type == 8u && (ffn_role || mmq_all_roles) &&
      !(n & 127u) && !(k & 255u) && environment_requested("LIGHT_Q8_MMQ_Q8") &&
      (!environment_requested("LIGHT_Q8_MMQ_Q8_MAX") ||
       environment_layer_enabled("LIGHT_Q8_MMQ_Q8_MAX", b.layer)) &&
      active_executor) {
    unsigned char *packed =
        (unsigned char *)active_executor->model->runtime.plan
            .region[LIGHT_RUNTIME_REGION_PROJECTION]
            .address +
        kQ8Scratch;
    return measured(projection_group(role), 2u, [&] {
      light_status s = light_q8_1_d4_pack(packed, in, rows, k, nullptr);
      return s == LIGHT_OK
                 ? light_q8_q8_m512_large_launch(out, packed, w, n, k, nullptr)
                 : s;
    });
  }
  if (rows == 512u && (ffn_role || mmq_all_roles) &&
      (t->ggml_type == 20u || t->ggml_type == 23u) && !(n & 127u) &&
      !(k & 255u) && environment_requested("LIGHT_Q8_MMQ_IQ4") &&
      active_executor) {
    unsigned char *packed =
        (unsigned char *)active_executor->model->runtime.plan
            .region[LIGHT_RUNTIME_REGION_PROJECTION]
            .address +
        kQ8Scratch;
    const bool trace_iq4 = environment_requested("LIGHT_TRACE_IQ4_MMQ");
    if (trace_iq4)
      std::fprintf(stderr,
                   "light_iq4_begin layer=%u role=%u type=%u n=%u k=%u\n",
                   b.layer, (unsigned)role, t->ggml_type, n, k);
    const light_status iq4_status = measured(projection_group(role), 2u, [&] {
      light_status s = light_q8_1_d4_pack(packed, in, rows, k, nullptr);
      if (s != LIGHT_OK)
        return s;
      return t->ggml_type == 20u
                 ? light_iq4nl_q8_m512_large_launch(out, packed, w, n, k,
                                                    nullptr)
                 : light_iq4xs_q8_m512_large_launch(out, packed, w, n, k,
                                                    nullptr);
    });
    if (trace_iq4) {
      const hipError_t sync_status = hipDeviceSynchronize();
      std::fprintf(stderr, "light_iq4_end layer=%u role=%u type=%u status=%d\n",
                   b.layer, (unsigned)role, t->ggml_type,
                   sync_status == hipSuccess ? (int)iq4_status
                                             : (int)LIGHT_ERR_IO);
      if (sync_status != hipSuccess)
        return LIGHT_ERR_IO;
    }
    return iq4_status;
  }
  if (rows == 512u && t->ggml_type == 14u && (ffn_role || mmq_all_roles) &&
      !(n & 127u) && !(k & 255u) && environment_requested("LIGHT_Q8_MMQ_Q6") &&
      active_executor) {
    unsigned char *packed =
        (unsigned char *)active_executor->model->runtime.plan
            .region[LIGHT_RUNTIME_REGION_PROJECTION]
            .address +
        kQ8Scratch;
    return measured(projection_group(role), 2u, [&] {
      light_status s = light_q8_1_d4_pack(packed, in, rows, k, nullptr);
      return s == LIGHT_OK
                 ? light_q6k_q8_m512_large_launch(out, packed, w, n, k, nullptr)
                 : s;
    });
  }
  if (rows == 512u && q4k_ffn && role == LIGHT_GGUF_ROLE_FFN_DOWN &&
      n == 5120u && k == 17408u && wmma_prefill_requested() &&
      q4_mmq_requested() &&
      (!environment_requested("LIGHT_Q4_MMQ_MAX") ||
       environment_layer_enabled("LIGHT_Q4_MMQ_MAX", b.layer)) &&
      active_executor) {
    unsigned char *packed =
        (unsigned char *)active_executor->model->runtime.plan
            .region[LIGHT_RUNTIME_REGION_PROJECTION]
            .address +
        kQ8Scratch;
    const bool dual = environment_requested("LIGHT_Q4_MMQ_DUAL");
    light_status status = measured(projection_group(role), dual ? 7u : 2u, [&] {
      light_status s = light_q8_1_ds4_pack(packed, in, rows, k, nullptr);
      if (s != LIGHT_OK)
        return s;
      light_q4k_mmq_m512 *module = q4_mmq_module();
      if (!module)
        return LIGHT_ERR_IO;
      s = light_q4k_mmq_m512_launch(module, out, w, packed, nullptr);
      if (s != LIGHT_OK || !dual)
        return s;
      unsigned char *base =
          (unsigned char *)active_executor->model->runtime.plan
              .region[LIGHT_RUNTIME_REGION_PROJECTION]
              .address;
      float *residual_input = (float *)(base + kWorkspaceB);
      unsigned char *packed_residual = base + 76ull * 1024ull * 1024ull;
      float *residual_output = (float *)(base + kHalfScratch);
      s = light_q8_residual_f32(residual_input, in, packed, rows, k, nullptr);
      if (s == LIGHT_OK)
        s = light_q8_1_ds4_pack(packed_residual, residual_input, rows, k,
                                nullptr);
      if (s == LIGHT_OK)
        s = light_q8_sum_correction(packed_residual, in, packed, rows, k,
                                    nullptr);
      if (s == LIGHT_OK)
        s = light_q4k_mmq_m512_launch(module, residual_output, w,
                                      packed_residual, nullptr);
      if (s == LIGHT_OK)
        s = light_add_f32(out, out, residual_output, (uint64_t)rows * n,
                          nullptr);
      return s;
    });
    if (status == LIGHT_OK && trace_q4_finite_requested()) {
      std::vector<float> values((uint64_t)rows * n);
      if (hipMemcpy(values.data(), out, values.size() * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess)
        return LIGHT_ERR_IO;
      float maximum = 0.0f;
      size_t bad = values.size();
      for (size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i])) {
          bad = i;
          break;
        }
        maximum = std::fmax(maximum, std::fabs(values[i]));
      }
      std::fprintf(stderr,
                   "light_q4_trace layer=%u role=%u k=%u n=%u max=%g bad=%zu\n",
                   b.layer, (unsigned)role, k, n, maximum, bad);
    }
    return status;
  }
  const bool delta_role =
      (role == LIGHT_GGUF_ROLE_ATTN_QKV &&
       environment_layer_enabled("LIGHT_WMMA_DELTA_QKV_MAX", b.layer)) ||
      (role == LIGHT_GGUF_ROLE_ATTN_GATE &&
       environment_requested("LIGHT_WMMA_DELTA_GATE")) ||
      (role == LIGHT_GGUF_ROLE_SSM_OUT &&
       environment_requested("LIGHT_WMMA_DELTA_OUT"));
  const bool attention_role = (role == LIGHT_GGUF_ROLE_ATTN_Q &&
                               environment_requested("LIGHT_WMMA_ATTN_Q")) ||
                              (role == LIGHT_GGUF_ROLE_ATTN_K &&
                               environment_requested("LIGHT_WMMA_ATTN_K")) ||
                              (role == LIGHT_GGUF_ROLE_ATTN_V &&
                               environment_requested("LIGHT_WMMA_ATTN_V")) ||
                              (role == LIGHT_GGUF_ROLE_ATTN_O &&
                               environment_requested("LIGHT_WMMA_ATTN_O"));
  const bool compensated_role =
      (role == LIGHT_GGUF_ROLE_ATTN_QKV &&
       environment_requested("LIGHT_WMMA_DELTA_QKV_COMP")) ||
      (role == LIGHT_GGUF_ROLE_ATTN_Q &&
       environment_layer_enabled("LIGHT_WMMA_ATTN_Q_COMP_MAX", b.layer));
  if (rows == 512u && half_input && wmma_prefill_requested() &&
      (ffn_role || delta_role || attention_role || compensated_role)) {
    return measured(
        projection_group(role), compensated_role && half_input_low ? 3u : 1u,
        [&] {
          light_status s =
              compensated_role
                  ? light_fixed_wmma_compensated_m512(
                        out, half_input, w, t->ggml_type, n, k, nullptr)
                  : light_fixed_wmma_m512(out, half_input, w, t->ggml_type, n,
                                          k, nullptr);
          if (s == LIGHT_OK && compensated_role && half_input_low) {
            float *temporary =
                (float *)((unsigned char *)active_executor->model->runtime.plan
                              .region[LIGHT_RUNTIME_REGION_PROJECTION]
                              .address +
                          kWorkspaceB);
            s = light_fixed_wmma_compensated_m512(temporary, half_input_low, w,
                                                  t->ggml_type, n, k, nullptr);
            if (s == LIGHT_OK)
              s = light_add_f32(out, out, temporary, (uint64_t)rows * n,
                                nullptr);
          }
          if (s == LIGHT_ERR_ARGUMENT)
            s = light_quant_matmul_m512_f16(out, half_input, w, t->ggml_type, n,
                                            k, nullptr);
          if (s == LIGHT_ERR_ARGUMENT)
            return light_quant_matmul_f32(out, in, w, t->ggml_type, rows, n, k,
                                          nullptr);
          return s;
        });
  }
  return measured(projection_group(role), 1u, [&] {
    if (useful_rows)
      return light_quant_matmul_padded_tail(out, in, w, t->ggml_type, useful_rows, n, k, nullptr);
    return light_quant_matmul_f32(out, in, w, t->ggml_type, rows, n, k,
                                  nullptr);
  });
}
light_status norm(light_native_model *m, const light_model_block &b,
                  light_gguf_role role, float *out, const float *in,
                  uint32_t rows, uint32_t width) {
  const void *w = nullptr;
  const light_gguf_tensor *t = tensor(m, b, role, &w);
  if (!t || t->ggml_type != 0u || t->n_dims != 1u || t->dims[0] != width)
    return LIGHT_ERR_FORMAT;
  return measured(LIGHT_EXEC_PROFILE_NORM, 1u, [&] {
    return light_rmsnorm_f32(out, in, (const float *)w, rows, width,
                             m->inventory.rms_epsilon, nullptr);
  });
}
light_status run_ffn(light_native_model *m, const light_model_block &b,
                     float *residual, float *normalized, float *workspace,
                     uint32_t rows) {
#ifdef LIGHT_EXECUTOR_FFN_CAPTURE
  if (ffn_probe) {
    const light_status probe_status = ffn_probe(ffn_probe_user, b.layer, rows,
                                               0, residual, normalized);
    if (probe_status != LIGHT_OK) return probe_status;
  }
#endif
  float *gate = workspace,
        *up = (float *)((unsigned char *)workspace + kWorkspaceB);
  uint16_t *half = (uint16_t *)((unsigned char *)workspace + kHalfScratch);
  light_status s = LIGHT_OK;
  if (rows == 512u && !exact_mmq_enabled()) {
    s = profile_cast(half, normalized, (uint64_t)rows * 5120u);
    if (s != LIGHT_OK)
      return s;
  }
  s = project(m, b, LIGHT_GGUF_ROLE_FFN_GATE, gate, normalized, rows, 17408u,
              5120u, rows == 512u ? half : nullptr);
  if (s != LIGHT_OK)
    return s;
  s = project(m, b, LIGHT_GGUF_ROLE_FFN_UP, up, normalized, rows, 17408u, 5120u,
              rows == 512u ? half : nullptr);
  if (s != LIGHT_OK)
    return s;
  const void *down_weights = nullptr;
  const light_gguf_tensor *down =
      tensor(m, b, LIGHT_GGUF_ROLE_FFN_DOWN, &down_weights);
  const bool fused_pack = down && rows == 512u && exact_mmq_enabled() &&
                          (down->ggml_type == 8u || down->ggml_type == 11u ||
                           down->ggml_type == 12u || down->ggml_type == 13u ||
                           down->ggml_type == 14u || down->ggml_type == 20u ||
                           down->ggml_type == 23u);
  s = measured(LIGHT_EXEC_PROFILE_FFN_ACTIVATION, 1u, [&] {
    if (!fused_pack)
      return light_silu_mul_f32(gate, up, (uint64_t)rows * 17408u, nullptr);
    unsigned char *packed =
        (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION]
            .address +
        kQ8Scratch;
    return light_mmq_pack_q8_1_silu_mul(llama_mmq_type(down->ggml_type), gate,
                                        up, packed, 17408u, rows, nullptr) == 0
               ? LIGHT_OK
               : LIGHT_ERR_IO;
  });
  if (s != LIGHT_OK)
    return s;
  if (rows == 512u && !exact_mmq_enabled()) {
    s = profile_cast(half, gate, (uint64_t)rows * 17408u);
    if (s != LIGHT_OK)
      return s;
  }
  s = project(m, b, LIGHT_GGUF_ROLE_FFN_DOWN, normalized, gate, rows, 5120u,
              17408u, rows == 512u ? half : nullptr, nullptr, fused_pack);
  if (s != LIGHT_OK)
    return s;
  s = measured(LIGHT_EXEC_PROFILE_RESIDUAL, 1u, [&] {
    return light_add_f32(residual, residual, normalized, (uint64_t)rows * 5120u,
                         nullptr);
  });
#ifdef LIGHT_EXECUTOR_FFN_CAPTURE
  if (s == LIGHT_OK && ffn_probe)
    s = ffn_probe(ffn_probe_user, b.layer, rows, 1, residual, nullptr);
#endif
  return s;
}
light_status run_delta(light_executor *e, uint32_t sequence, uint32_t layer,
                       uint32_t ordinal, float *residual, float *normalized,
                       float *workspace, uint32_t rows, int clear,
                       const block_lane *lanes = nullptr, uint32_t lane_count = 0) {
  light_native_model *m = e->model;
  const light_model_block &b = m->plan.block[layer];
  unsigned char *a = (unsigned char *)workspace, *wb = a + kWorkspaceB;
  float *mixed = (float *)a, *z = (float *)(a + 20971520ull),
        *alpha = (float *)(a + 33554432ull),
        *beta_raw = alpha + (uint64_t)rows * 48u,
        *decay = beta_raw + (uint64_t)rows * 48u,
        *beta = decay + (uint64_t)rows * 48u;
  float *q = (float *)wb, *k = q + (uint64_t)rows * 2048u,
        *v = k + (uint64_t)rows * 2048u, *scan = v + (uint64_t)rows * 6144u;
  uint16_t *half = (uint16_t *)(a + kHalfScratch);
  light_status s = LIGHT_OK;
  if (rows == 512u && !exact_mmq_enabled()) {
    s = profile_round(normalized, (uint64_t)rows * 5120u);
    if (s != LIGHT_OK)
      return s;
  }
  if (rows == 512u && !exact_mmq_enabled()) {
    s = profile_cast(half, normalized, (uint64_t)rows * 5120u);
    if (s != LIGHT_OK)
      return s;
  }
  s = project(m, b, LIGHT_GGUF_ROLE_ATTN_QKV, mixed, normalized, rows, 10240u,
              5120u, rows == 512u ? half : nullptr);
  if (s != LIGHT_OK)
    return s;
  s = project(m, b, LIGHT_GGUF_ROLE_ATTN_GATE, z, normalized, rows, 6144u,
              5120u, rows == 512u ? half : nullptr);
  if (s != LIGHT_OK)
    return s;
  const uint32_t step = verify_projection && rows == 256u ? 64u : rows;
  for (uint32_t i = 0; i < rows; i += step) {
    s = project(m, b, LIGHT_GGUF_ROLE_SSM_ALPHA, alpha + i * 48u,
                normalized + i * 5120u, step, 48u, 5120u);
    if (s != LIGHT_OK) return s;
    s = project(m, b, LIGHT_GGUF_ROLE_SSM_BETA, beta_raw + i * 48u,
                normalized + i * 5120u, step, 48u, 5120u);
    if (s != LIGHT_OK) return s;
  }
  if (rows == 512u && !exact_mmq_enabled()) {
    s = profile_round(mixed, (uint64_t)rows * 10240u);
    if (s != LIGHT_OK)
      return s;
    s = profile_round(z, (uint64_t)rows * 6144u);
    if (s != LIGHT_OK)
      return s;
    s = profile_round(alpha, (uint64_t)rows * 48u);
    if (s != LIGHT_OK)
      return s;
    s = profile_round(beta_raw, (uint64_t)rows * 48u);
    if (s != LIGHT_OK)
      return s;
  }
  const void *cw = nullptr, *aw = nullptr, *bias = nullptr;
  const light_gguf_tensor *ct = tensor(m, b, LIGHT_GGUF_ROLE_SSM_CONV, &cw),
                          *at = tensor(m, b, LIGHT_GGUF_ROLE_SSM_A, &aw),
                          *bt =
                              tensor(m, b, LIGHT_GGUF_ROLE_SSM_DT_BIAS, &bias);
  if (!ct || !at || !bt || ct->ggml_type || at->ggml_type || bt->ggml_type ||
      ct->n_dims != 2u || ct->dims[0] != 4u || ct->dims[1] != 10240u ||
      at->dims[0] != 48u || bt->dims[0] != 48u)
    return LIGHT_ERR_FORMAT;
  s = measured(LIGHT_EXEC_PROFILE_DELTA_CONTROLS, 1u, [&] {
    return light_delta_controls(decay, beta, alpha, beta_raw, (const float *)aw,
                                (const float *)bias, rows, nullptr);
  });
  if (s != LIGHT_OK)
    return s;
  auto state_step = [&](uint32_t sequence, uint32_t rows, float *mixed,
      float *q, float *k, float *v, float *scan, float *beta, float *decay,
      light_speculative *active_speculation, int clear) -> light_status {
  light_runtime_row_state_slice rs;
  s = light_runtime_bind_row_state(&m->runtime,
                                   e->sequence[sequence].recurrent_slot, &rs);
  if (s != LIGHT_OK)
    return s;
  unsigned char *state =
      (unsigned char *)rs.address + ordinal * kDeltaLayerStateBytes;
  float *conv_state = (float *)state;
  if (active_speculation) {
    // The scan keeps tentative matrix updates in registers. Only the one-
    // and two-row convolution kernel needs a private writable input.
    if (rows <= 2) {
      conv_state = active_speculation->short_conv;
      if (hipMemcpyAsync(conv_state, state, kConvStateBytes, hipMemcpyDeviceToDevice,
                         (hipStream_t)light_stream_resolve(nullptr)) != hipSuccess) return LIGHT_ERR_IO;
    }
    float *journal = active_speculation->journal +
        (uint64_t)ordinal * active_speculation->maximum_rows * LIGHT_SPEC_FACTOR_WIDTH;
    float *raw = journal + (uint64_t)active_speculation->maximum_rows *
        (LIGHT_SPEC_K_WIDTH + LIGHT_SPEC_V_WIDTH + 2u * LIGHT_SPEC_CONTROL_WIDTH);
    if (hipMemcpyAsync(raw, mixed, (uint64_t)rows * LIGHT_SPEC_CONV_WIDTH * sizeof(float),
                       hipMemcpyDeviceToDevice,
                       (hipStream_t)light_stream_resolve(nullptr)) != hipSuccess)
      return LIGHT_ERR_IO;
  }
  s = measured(LIGHT_EXEC_PROFILE_DELTA_CONV, 3u, [&] {
    return light_delta_conv_split_mode(q, k, v, conv_state, mixed, (const float *)cw,
                                     rows, clear, m->inventory.rms_epsilon, !active_speculation, nullptr);
  });
  if (s != LIGHT_OK)
    return s;
  if (active_speculation) {
    const uint32_t capacity = active_speculation->maximum_rows;
    float *destination = active_speculation->journal +
        (uint64_t)ordinal * capacity * LIGHT_SPEC_FACTOR_WIDTH;
    const float *sources[4] = {k, v, beta, decay};
    const uint32_t widths[4] = {LIGHT_SPEC_K_WIDTH, LIGHT_SPEC_V_WIDTH, 48u, 48u};
    for (uint32_t part = 0; part < 4u; ++part) {
      if (hipMemcpyAsync(destination, sources[part], (uint64_t)rows * widths[part] * sizeof(float),
                         hipMemcpyDeviceToDevice,
                         (hipStream_t)light_stream_resolve(nullptr)) != hipSuccess)
        return LIGHT_ERR_IO;
      destination += (uint64_t)capacity * widths[part];
    }
  }
  unsigned char *flags =
      (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROFILE]
          .address +
      4096;
  s = measured(LIGHT_EXEC_PROFILE_DELTA_SCAN, 1u, [&] {
    return light_deltanet_scan_grouped_mode(scan, q, k, v, beta, decay,
                                       (float *)(state + kConvStateBytes),
                                       flags + (clear ? 1 : 0), 1u, rows, rows,
                                       !active_speculation, nullptr);
  });
  if (s != LIGHT_OK)
    return s;
  if (environment_requested("LIGHT_TRACE_DELTA_STATE")) {
    const uint64_t count = 48ull * 128ull * 128ull;
    std::vector<float> host(count);
    if (hipMemcpy(host.data(), state + kConvStateBytes, count * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess)
      return LIGHT_ERR_IO;
    double maximum = 0.0;
    uint64_t bad = count;
    for (uint64_t i = 0; i < count; ++i) {
      if (!std::isfinite(host[i])) {
        bad = i;
        break;
      }
      maximum = std::fmax(maximum, std::fabs((double)host[i]));
    }
    std::fprintf(stderr, "light_delta_state layer=%u rows=%u max=%g bad=%llu\n",
                 b.layer, rows, maximum, (unsigned long long)bad);
  }
    return LIGHT_OK;
  };
  const block_lane single{sequence, 0, rows, active_speculation};
  if (!lanes) { lanes = &single; lane_count = 1; }
  for (uint32_t lane = 0; lane < lane_count; ++lane) {
    const auto &part = lanes[lane];
    const uint32_t block_rows = std::min(step, part.rows);
    if (part.spec && part.rows != block_rows) return LIGHT_ERR_ARGUMENT;
    for (uint32_t offset = 0; offset < part.rows; offset += block_rows) {
      const uint64_t at = part.first + offset;
      s = state_step(part.sequence, block_rows, mixed + at * 10240u,
          q + at * 2048u, k + at * 2048u, v + at * 6144u, scan + at * 6144u,
          beta + at * 48u, decay + at * 48u, part.spec, offset ? 0 : clear);
      if (s != LIGHT_OK) return s;
    }
  }
  const void *nw = nullptr;
  const light_gguf_tensor *nt = tensor(m, b, LIGHT_GGUF_ROLE_SSM_NORM, &nw);
  if (!nt || nt->ggml_type || nt->dims[0] != 128u)
    return LIGHT_ERR_FORMAT;
  s = measured(LIGHT_EXEC_PROFILE_DELTA_NORM_GATE, 1u, [&] {
    return light_delta_norm_gate(v, scan, z, (const float *)nw, rows,
                                 m->inventory.rms_epsilon, nullptr);
  });
  if (s != LIGHT_OK)
    return s;
  if (rows == 512u && !exact_mmq_enabled()) {
    s = profile_round(v, (uint64_t)rows * 6144u);
    if (s != LIGHT_OK)
      return s;
  }
  if (rows == 512u && !exact_mmq_enabled()) {
    s = profile_cast(half, v, (uint64_t)rows * 6144u);
    if (s != LIGHT_OK)
      return s;
  }
  s = project(m, b, LIGHT_GGUF_ROLE_SSM_OUT, normalized, v, rows, 5120u, 6144u,
              rows == 512u ? half : nullptr);
  if (s != LIGHT_OK)
    return s;
  if (rows == 512u && !exact_mmq_enabled()) {
    s = profile_round(normalized, (uint64_t)rows * 5120u);
    if (s != LIGHT_OK)
      return s;
  }
  return measured(LIGHT_EXEC_PROFILE_RESIDUAL, 1u, [&] {
    return light_add_f32(residual, residual, normalized, (uint64_t)rows * 5120u,
                         nullptr);
  });
}
light_status embedding(light_native_model *m, float *out,
                       const uint32_t *tokens, uint32_t rows) {
  unsigned char *p =
      (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROFILE]
          .address;
  uint32_t *ids = (uint32_t *)p;
  if (hipMemcpyAsync(ids, tokens, rows * sizeof(uint32_t),
                     hipMemcpyHostToDevice,
                     (hipStream_t)light_stream_resolve(nullptr)) != hipSuccess)
    return LIGHT_ERR_IO;
  int32_t i = m->plan.global_index[LIGHT_GGUF_ROLE_TOKEN_EMBEDDING];
  if (i < 0)
    return LIGHT_ERR_FORMAT;
  const light_gguf_tensor &t = m->inventory.tensors[i];
  return light_quant_gather_f32(out, ids,
                                light_native_tensor_device(m, (uint32_t)i),
                                t.ggml_type, rows, 5120u, 248320u, nullptr);
}
light_status run_attention(light_executor *e, uint32_t sequence, uint32_t layer,
                           uint32_t ordinal, float *residual, float *normalized,
                           float *workspace, uint32_t rows,
                           const uint32_t *positions = nullptr,
                           const block_lane *lanes = nullptr, uint32_t lane_count = 0) {
  light_native_model *m = e->model;
  const light_model_block &b = m->plan.block[layer];
  float *joint = workspace,
        *qraw = (float *)((unsigned char *)workspace + kWorkspaceB);
  float *kraw = joint + (uint64_t)rows * 12288u,
        *vraw = kraw + (uint64_t)rows * 1024u,
        *gate = qraw + (uint64_t)rows * 6144u,
        *attn = gate + (uint64_t)rows * 6144u, *qrope = joint,
        *krope = qrope + (uint64_t)rows * 6144u;
  uint16_t *half = (uint16_t *)((unsigned char *)workspace + kHalfScratch);
  uint16_t *half_low =
      (uint16_t *)((unsigned char *)workspace + 96ull * 1024ull * 1024ull);
  const bool q_comp =
      environment_layer_enabled("LIGHT_WMMA_ATTN_Q_COMP_MAX", b.layer);
  light_status s = LIGHT_OK;
  if (rows == 512u && !exact_mmq_enabled()) {
    s = q_comp ? profile_cast_pair(half, half_low, normalized,
                                   (uint64_t)rows * 5120u)
               : profile_cast(half, normalized, (uint64_t)rows * 5120u);
    if (s != LIGHT_OK)
      return s;
  }
  s = project(m, b, LIGHT_GGUF_ROLE_ATTN_Q, joint, normalized, rows, 12288u,
              5120u, rows == 512u ? half : nullptr,
              rows == 512u && q_comp ? half_low : nullptr);
  if (s != LIGHT_OK)
    return s;
  s = project(m, b, LIGHT_GGUF_ROLE_ATTN_K, kraw, normalized, rows, 1024u,
              5120u, rows == 512u ? half : nullptr);
  if (s != LIGHT_OK)
    return s;
  s = project(m, b, LIGHT_GGUF_ROLE_ATTN_V, vraw, normalized, rows, 1024u,
              5120u, rows == 512u ? half : nullptr);
  if (s != LIGHT_OK)
    return s;
  if (rows == 1u) {
    s = trace_attention_values("joint", layer, joint, 12288u);
    if (s != LIGHT_OK)
      return s;
  }
  s = trace_attention_values("kraw", layer, kraw, (uint64_t)rows * 1024u);
  if (s != LIGHT_OK)
    return s;
  s = trace_attention_values("vraw", layer, vraw, (uint64_t)rows * 1024u);
  if (s != LIGHT_OK)
    return s;
  s = measured(LIGHT_EXEC_PROFILE_OTHER, 1u, [&] {
    return light_attn_split_q_gate(qraw, gate, joint, rows, nullptr);
  });
  if (s != LIGHT_OK)
    return s;
  const void *qw = nullptr, *kw = nullptr;
  const light_gguf_tensor *qt = tensor(m, b, LIGHT_GGUF_ROLE_ATTN_Q_NORM, &qw),
                          *kt = tensor(m, b, LIGHT_GGUF_ROLE_ATTN_K_NORM, &kw);
  if (!qt || !kt || qt->ggml_type || kt->ggml_type || qt->dims[0] != 256u ||
      kt->dims[0] != 256u)
    return LIGHT_ERR_FORMAT;
  s = measured(LIGHT_EXEC_PROFILE_NORM, 1u, [&] {
    return light_rmsnorm_f32(qraw, qraw, (const float *)qw, rows * 24u, 256u,
                             m->inventory.rms_epsilon, nullptr);
  });
  if (s != LIGHT_OK)
    return s;
  s = measured(LIGHT_EXEC_PROFILE_NORM, 1u, [&] {
    return light_rmsnorm_f32(kraw, kraw, (const float *)kw, rows * 4u, 256u,
                             m->inventory.rms_epsilon, nullptr);
  });
  if (s != LIGHT_OK)
    return s;
  bool group_flash = lanes && lane_count >= 2 && lane_count <= 3 &&
      !environment_requested("LIGHT_DISABLE_GROUP_FLASH");
  for (uint32_t i = 0; group_flash && i < lane_count; ++i)
    group_flash = lanes[i].rows == lanes[0].rows && lanes[i].rows % 16u == 0 &&
                  e->context[lanes[i].sequence] + lanes[i].rows >= 2048u;
  light_fattn_lanes flash_lanes{};
  uint32_t flash_count = 0;
  auto attention_step = [&](uint32_t sequence, uint32_t rows,
      float *qraw, float *kraw, float *vraw, float *qrope, float *krope,
      float *attn) -> light_status {
  void *position_scratch =
      m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROFILE].address;
  s = measured(LIGHT_EXEC_PROFILE_POSITION, 1u, [&] {
    return positions
               ? light_mrope_visual(qrope, qraw, rows, 24u, positions,
                                    position_scratch, 8192u,
                                    m->inventory.rope_freq_base, nullptr)
               : light_mrope_text(qrope, qraw, rows, 24u,
                                  e->position[sequence],
                                  m->inventory.rope_freq_base, nullptr);
  });
  if (s != LIGHT_OK)
    return s;
  s = measured(LIGHT_EXEC_PROFILE_POSITION, 1u, [&] {
    return positions
               ? light_mrope_visual(krope, kraw, rows, 4u, positions,
                                    position_scratch, 8192u,
                                    m->inventory.rope_freq_base, nullptr)
               : light_mrope_text(krope, kraw, rows, 4u,
                                  e->position[sequence],
                                  m->inventory.rope_freq_base, nullptr);
  });
  if (s != LIGHT_OK)
    return s;
  if (rows == 1u) {
    s = trace_attention_values("qrope", layer, qrope, 6144u);
    if (s != LIGHT_OK)
      return s;
    s = trace_attention_values("krope", layer, krope, 1024u);
    if (s != LIGHT_OK)
      return s;
  }
  light_runtime_q8kv_sequence kv;
  const auto &binding = e->sequence[sequence];
  const uint32_t shared = binding.shared_tokens;
  if (shared && e->context[sequence] < shared) return LIGHT_ERR_STATE;
  s = light_runtime_bind_q8kv_sequence(
      &m->runtime, e->sequence[sequence].request_id,
      e->sequence[sequence].kv_base_token,
      binding.kv_capacity_tokens - shared, &kv);
  if (s != LIGHT_OK)
    return s;
  const uint64_t layer_bytes = kv.bytes / 16ull;
  float *cache = (float *)((unsigned char *)kv.address + ordinal * layer_bytes);
  if (!shared && rows == 1u && environment_requested("LIGHT_TRACE_ATTENTION")) {
    const uint16_t *cache16 = (const uint16_t *)cache;
    uint64_t nan_count = 0;
    std::vector<uint16_t> cache_host((uint64_t)e->context[sequence] * 256u);
    for (uint32_t head = 0; head < 8u; ++head) {
      const uint16_t *source =
          cache16 + (uint64_t)head * kv.context_capacity * 256u;
      if (hipMemcpy(cache_host.data(), source,
                    cache_host.size() * sizeof(uint16_t),
                    hipMemcpyDeviceToHost) != hipSuccess)
        return LIGHT_ERR_IO;
      for (uint16_t bits : cache_host)
        nan_count += ((bits & 0x7c00u) == 0x7c00u && (bits & 0x03ffu));
    }
    std::fprintf(stderr,
                 "light_attention_trace layer=%u stage=cache-before nan=%llu\n",
                 layer, (unsigned long long)nan_count);
  }
  s = measured(LIGHT_EXEC_PROFILE_KV_STORE, 1u, [&] {
    return light_q8kv_store_capacity(cache, krope, vraw, rows,
                                     e->context[sequence] - shared, kv.context_capacity,
                                     nullptr);
  });
  if (s != LIGHT_OK)
    return s;
  const uint32_t attention_context = e->context[sequence] + rows;
  if (!shared && environment_requested("LIGHT_TRACE_ATTENTION")) {
    const uint16_t *cache16 = (const uint16_t *)cache;
    uint64_t nan_count = 0;
    std::vector<uint16_t> cache_host((uint64_t)attention_context * 256u);
    for (uint32_t head = 0; head < 8u; ++head) {
      const uint16_t *source =
          cache16 + (uint64_t)head * kv.context_capacity * 256u;
      if (hipMemcpy(cache_host.data(), source,
                    cache_host.size() * sizeof(uint16_t),
                    hipMemcpyDeviceToHost) != hipSuccess)
        return LIGHT_ERR_IO;
      uint64_t head_nan = 0;
      for (uint16_t bits : cache_host)
        head_nan += ((bits & 0x7c00u) == 0x7c00u && (bits & 0x03ffu));
      nan_count += head_nan;
      if (head_nan)
        std::fprintf(
            stderr,
            "light_attention_trace layer=%u stage=cache-head%u nan=%llu\n",
            layer, head, (unsigned long long)head_nan);
    }
    std::fprintf(stderr,
                 "light_attention_trace layer=%u stage=cache nan=%llu\n", layer,
                 (unsigned long long)nan_count);
  }
  s = measured(
      LIGHT_EXEC_PROFILE_ATTENTION,
      rows == 1u && attention_context >= 512u ? 2u : 1u, [&] {
        if (group_flash) {
          const auto *arena = (const unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address;
          const void *prefix = !shared ? nullptr : arena + uint64_t(binding.shared_base) *
              LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN + uint64_t(ordinal) * shared * (LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN / 16);
          flash_lanes.lane[flash_count++] = {attn, qrope, cache, prefix,
              e->context[sequence], kv.context_capacity, shared};
          return LIGHT_OK;
        }
        if (shared) {
          const auto *arena = (const unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address;
          const float *prefix = (const float *)(arena + (uint64_t(binding.shared_base) +
              uint64_t(ordinal) * shared / 16u) * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN);
          if (rows % 16u == 0) {
            constexpr uint64_t mask_offset = 76ull << 20;
            return light_fattn_split_capacity(attn, (unsigned char *)workspace + mask_offset,
                (128ull << 20) - mask_offset, qrope, cache, rows, e->context[sequence],
                kv.context_capacity, nullptr, prefix, shared, verify_projection && rows == 256u);
          }
          return light_attention_split_capacity(attn, (float *)((unsigned char *)workspace + kHalfScratch),
              qrope, cache, rows, e->context[sequence], kv.context_capacity, prefix, shared, nullptr);
        }
        if (rows == 1u && attention_context >= 512u) {
          float *partial = (float *)((unsigned char *)workspace + kHalfScratch);
          return light_attention_native_tiled_capacity(
              attn, partial, 38ull * 1024ull * 1024ull, qrope, cache,
              attention_context, kv.context_capacity, nullptr);
        }
        if (rows > 1u && (rows % 16u) == 0u &&
            attention_context >= 2048u) {
          constexpr uint64_t mask_offset = 76ull * 1024ull * 1024ull;
          void *mask = (unsigned char *)workspace + mask_offset;
          auto launch = verify_projection && rows == 256u ?
              light_fattn_prefill_grouped_capacity : light_fattn_prefill_256_capacity;
          return launch(
              attn, mask, 128ull * 1024ull * 1024ull - mask_offset, qrope,
              cache, rows, e->context[sequence], kv.context_capacity, nullptr);
        }
        return light_q8_attention_native_capacity(attn, qrope, cache, rows,
                                                  e->context[sequence],
                                                  kv.context_capacity, nullptr);
      });
  if (s != LIGHT_OK)
    return s;
  if (rows == 1u) {
    s = trace_attention_values("attention", layer, attn, 6144u);
    if (s != LIGHT_OK)
      return s;
  }
    return LIGHT_OK;
  };
  const block_lane single{sequence, 0, rows, nullptr};
  if (!lanes) { lanes = &single; lane_count = 1; }
  for (uint32_t lane = 0; lane < lane_count; ++lane) {
    const auto &part = lanes[lane];
    const uint32_t block_rows = verify_projection && part.rows == 256u &&
        e->context[part.sequence] < 1984u ? 64u : part.rows;
    for (uint32_t offset = 0; offset < part.rows; offset += block_rows) {
      const uint64_t at = part.first + offset;
      e->context[part.sequence] += offset;
      e->position[part.sequence] += offset;
      s = attention_step(part.sequence, block_rows, qraw + at * 6144u,
          kraw + at * 1024u, vraw + at * 1024u, qrope + at * 6144u,
          krope + at * 1024u, attn + at * 6144u);
      e->context[part.sequence] -= offset;
      e->position[part.sequence] -= offset;
      if (s != LIGHT_OK) return s;
    }
  }
  if (group_flash) {
    constexpr uint64_t offset = 76ull << 20;
    s = measured(LIGHT_EXEC_PROFILE_ATTENTION, 2u, [&] {
      return light_fattn_multi_capacity((unsigned char *)workspace + offset, (128ull << 20) - offset,
                                        flash_lanes, flash_count, lanes[0].rows);
    });
    if (s != LIGHT_OK) return s;
  }
  const void *output_weights = nullptr;
  const light_gguf_tensor *output_tensor =
      tensor(m, b, LIGHT_GGUF_ROLE_ATTN_O, &output_weights);
  const bool fused_gate_pack =
      output_tensor && rows == 512u && exact_mmq_enabled() &&
      (output_tensor->ggml_type == 8u || output_tensor->ggml_type == 11u ||
       output_tensor->ggml_type == 12u || output_tensor->ggml_type == 13u ||
       output_tensor->ggml_type == 14u || output_tensor->ggml_type == 20u ||
       output_tensor->ggml_type == 23u);
  s = measured(LIGHT_EXEC_PROFILE_ATTENTION, 1u, [&] {
    if (!fused_gate_pack)
      return light_attn_gate_f32(attn, gate, (uint64_t)rows * 6144u, nullptr);
    unsigned char *packed =
        (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION]
            .address +
        kQ8Scratch;
    return light_mmq_pack_q8_1_sigmoid_mul(
               llama_mmq_type(output_tensor->ggml_type), attn, gate, packed,
               6144u, rows, nullptr) == 0
               ? LIGHT_OK
               : LIGHT_ERR_IO;
  });
  if (s != LIGHT_OK)
    return s;
  if (rows == 512u && !exact_mmq_enabled()) {
    s = profile_cast(half, attn, (uint64_t)rows * 6144u);
    if (s != LIGHT_OK)
      return s;
  }
  s = project(m, b, LIGHT_GGUF_ROLE_ATTN_O, normalized, attn, rows, 5120u,
              6144u, rows == 512u ? half : nullptr, nullptr, fused_gate_pack);
  if (s != LIGHT_OK)
    return s;
  return measured(LIGHT_EXEC_PROFILE_RESIDUAL, 1u, [&] {
    return light_add_f32(residual, residual, normalized, (uint64_t)rows * 5120u,
                         nullptr);
  });
}
light_status block_tail(light_native_model *m, const light_model_block &b,
                        float *res, float *nrm, float *work, uint32_t rows) {
  light_status s =
      norm(m, b, LIGHT_GGUF_ROLE_ATTN_POST_NORM, nrm, res, rows, 5120u);
  return s == LIGHT_OK ? run_ffn(m, b, res, nrm, work, rows) : s;
}

light_status run_delta_batch_decode(light_executor *e, uint32_t layer,
                                    uint32_t ordinal, float *residual,
                                    float *normalized, float *workspace) {
  light_native_model *m = e->model;
  const light_model_block &b = m->plan.block[layer];
  const uint32_t rows = e->batch;
  unsigned char *a = (unsigned char *)workspace, *wb = a + kWorkspaceB;
  float *mixed = (float *)a, *z = (float *)(a + 20971520ull),
        *alpha = (float *)(a + 33554432ull),
        *beta_raw = alpha + (uint64_t)rows * 48u,
        *decay = beta_raw + (uint64_t)rows * 48u,
        *beta = decay + (uint64_t)rows * 48u;
  float *q = (float *)wb, *k = q + (uint64_t)rows * 2048u,
        *v = k + (uint64_t)rows * 2048u, *scan = v + (uint64_t)rows * 6144u;
  light_status s = project(m, b, LIGHT_GGUF_ROLE_ATTN_QKV, mixed, normalized,
                           rows, 10240u, 5120u);
  if (s == LIGHT_OK)
    s = project(m, b, LIGHT_GGUF_ROLE_ATTN_GATE, z, normalized, rows, 6144u,
                5120u);
  if (s == LIGHT_OK)
    s = project(m, b, LIGHT_GGUF_ROLE_SSM_ALPHA, alpha, normalized, rows, 48u,
                5120u);
  if (s == LIGHT_OK)
    s = project(m, b, LIGHT_GGUF_ROLE_SSM_BETA, beta_raw, normalized, rows, 48u,
                5120u);
  if (s != LIGHT_OK)
    return s;
  const void *cw = nullptr, *aw = nullptr, *bias = nullptr;
  const light_gguf_tensor *ct = tensor(m, b, LIGHT_GGUF_ROLE_SSM_CONV, &cw),
                          *at = tensor(m, b, LIGHT_GGUF_ROLE_SSM_A, &aw),
                          *bt =
                              tensor(m, b, LIGHT_GGUF_ROLE_SSM_DT_BIAS, &bias);
  if (!ct || !at || !bt || ct->ggml_type || at->ggml_type || bt->ggml_type)
    return LIGHT_ERR_FORMAT;
  s = measured(LIGHT_EXEC_PROFILE_DELTA_SCAN, 1u, [&] {
    return light_delta_controls(decay, beta, alpha, beta_raw, (const float *)aw,
                                (const float *)bias, rows, nullptr);
  });
  if (s != LIGHT_OK)
    return s;
  const uint32_t full_mask = (1u << rows) - 1u;
  bool state_fast = e->active_mask == full_mask;
  const uint32_t first_slot = e->sequence[0].recurrent_slot;
  for (uint32_t row = 0; row < rows && state_fast; ++row)
    state_fast = e->sequence[row].recurrent_slot == first_slot + row;
  light_runtime_row_state_slice rs;
  s = light_runtime_bind_row_state(&m->runtime, state_fast ? first_slot : 0u,
                                   &rs);
  if (s != LIGHT_OK)
    return s;
  unsigned char *state =
      (unsigned char *)rs.address + ordinal * kDeltaLayerStateBytes;
  if (state_fast) {
    s = measured(LIGHT_EXEC_PROFILE_DELTA_SCAN, 3u, [&] {
      return light_delta_conv_split_batch(
          q, k, v, (float *)state, LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES, mixed,
          (const float *)cw, rows, m->inventory.rms_epsilon, nullptr);
    });
    if (s == LIGHT_OK)
      s = measured(LIGHT_EXEC_PROFILE_DELTA_SCAN, 1u, [&] {
        return light_deltanet_scan_grouped_strided(
            scan, q, k, v, beta, decay, (float *)(state + kConvStateBytes),
            LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES, rows, nullptr);
      });
  } else {
    unsigned char *flags =
        (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROFILE]
            .address +
        4096u;
    const bool group_runs = delta_group_runs_enabled();
    for (uint32_t row = 0; row < rows && s == LIGHT_OK;) {
      if (!(e->active_mask & (1u << row))) {
        if (hipMemsetAsync(v + (uint64_t)row * 6144u, 0, 6144u * sizeof(float),
                           (hipStream_t)light_stream_resolve(nullptr)) !=
                hipSuccess ||
            hipMemsetAsync(
                scan + (uint64_t)row * 6144u, 0, 6144u * sizeof(float),
                (hipStream_t)light_stream_resolve(nullptr)) != hipSuccess)
          return LIGHT_ERR_IO;
        ++row;
        continue;
      }
      uint32_t run_rows = 1u;
      // Both layouts must be contiguous: activations follow physical rows,
      // while recurrent state follows the request's persistent slot.
      while (group_runs && row + run_rows < rows &&
             (e->active_mask & (1u << (row + run_rows))) &&
             e->sequence[row + run_rows].recurrent_slot ==
                 e->sequence[row].recurrent_slot + run_rows)
        ++run_rows;
      s = light_runtime_bind_row_state(&m->runtime,
                                       e->sequence[row].recurrent_slot, &rs);
      if (s != LIGHT_OK)
        break;
      state = (unsigned char *)rs.address + ordinal * kDeltaLayerStateBytes;
      float *run_q = q + (uint64_t)row * 2048u,
            *run_k = k + (uint64_t)row * 2048u,
            *run_v = v + (uint64_t)row * 6144u,
            *run_scan = scan + (uint64_t)row * 6144u;
      const float *run_mixed = mixed + (uint64_t)row * 10240u,
                  *run_beta = beta + (uint64_t)row * 48u,
                  *run_decay = decay + (uint64_t)row * 48u;
      s = measured(LIGHT_EXEC_PROFILE_DELTA_SCAN, 3u, [&] {
        if (run_rows > 1u)
          return light_delta_conv_split_batch(
              run_q, run_k, run_v, (float *)state,
              LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES, run_mixed,
              (const float *)cw, run_rows, m->inventory.rms_epsilon, nullptr);
        return light_delta_conv_split(
            run_q, run_k, run_v, (float *)state, run_mixed,
            (const float *)cw, 1u, 0, m->inventory.rms_epsilon, nullptr);
      });
      if (s == LIGHT_OK)
        s = measured(LIGHT_EXEC_PROFILE_DELTA_SCAN, 1u, [&] {
          if (run_rows > 1u)
            return light_deltanet_scan_grouped_strided(
                run_scan, run_q, run_k, run_v, run_beta, run_decay,
                (float *)(state + kConvStateBytes),
                LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES, run_rows, nullptr);
          return light_deltanet_scan_grouped(
              run_scan, run_q, run_k, run_v, run_beta, run_decay,
              (float *)(state + kConvStateBytes), flags, 1u, 1u, 1u, nullptr);
        });
      row += run_rows;
    }
  }
  if (s != LIGHT_OK)
    return s;
  const void *nw = nullptr;
  const light_gguf_tensor *nt = tensor(m, b, LIGHT_GGUF_ROLE_SSM_NORM, &nw);
  if (!nt || nt->ggml_type || nt->dims[0] != 128u)
    return LIGHT_ERR_FORMAT;
  s = measured(LIGHT_EXEC_PROFILE_DELTA_SCAN, 1u, [&] {
    return light_delta_norm_gate(v, scan, z, (const float *)nw, rows,
                                 m->inventory.rms_epsilon, nullptr);
  });
  if (s == LIGHT_OK)
    s = project(m, b, LIGHT_GGUF_ROLE_SSM_OUT, normalized, v, rows, 5120u,
                6144u);
  if (s != LIGHT_OK)
    return s;
  return measured(LIGHT_EXEC_PROFILE_RESIDUAL, 1u, [&] {
    return light_add_f32(residual, residual, normalized, (uint64_t)rows * 5120u,
                         nullptr);
  });
}

light_status run_attention_batch_decode(light_executor *e, uint32_t layer,
                                        uint32_t ordinal, float *residual,
                                        float *normalized, float *workspace) {
  light_native_model *m = e->model;
  const light_model_block &b = m->plan.block[layer];
  const uint32_t rows = e->batch;
  float *joint = workspace,
        *qraw = (float *)((unsigned char *)workspace + kWorkspaceB);
  float *kraw = joint + (uint64_t)rows * 12288u,
        *vraw = kraw + (uint64_t)rows * 1024u,
        *gate = qraw + (uint64_t)rows * 6144u,
        *attn = gate + (uint64_t)rows * 6144u, *qrope = joint,
        *krope = qrope + (uint64_t)rows * 6144u;
  light_status s = project(m, b, LIGHT_GGUF_ROLE_ATTN_Q, joint, normalized,
                           rows, 12288u, 5120u);
  if (s == LIGHT_OK)
    s = project(m, b, LIGHT_GGUF_ROLE_ATTN_K, kraw, normalized, rows, 1024u,
                5120u);
  if (s == LIGHT_OK)
    s = project(m, b, LIGHT_GGUF_ROLE_ATTN_V, vraw, normalized, rows, 1024u,
                5120u);
  if (s == LIGHT_OK)
    s = measured(LIGHT_EXEC_PROFILE_OTHER, 1u, [&] {
      return light_attn_split_q_gate(qraw, gate, joint, rows, nullptr);
    });
  if (s != LIGHT_OK)
    return s;
  const void *qw = nullptr, *kw = nullptr;
  const light_gguf_tensor *qt = tensor(m, b, LIGHT_GGUF_ROLE_ATTN_Q_NORM, &qw),
                          *kt = tensor(m, b, LIGHT_GGUF_ROLE_ATTN_K_NORM, &kw);
  if (!qt || !kt || qt->ggml_type || kt->ggml_type)
    return LIGHT_ERR_FORMAT;
  s = measured(LIGHT_EXEC_PROFILE_NORM, 1u, [&] {
    return light_rmsnorm_f32(qraw, qraw, (const float *)qw, rows * 24u, 256u,
                             m->inventory.rms_epsilon, nullptr);
  });
  if (s == LIGHT_OK)
    s = measured(LIGHT_EXEC_PROFILE_NORM, 1u, [&] {
      return light_rmsnorm_f32(kraw, kraw, (const float *)kw, rows * 4u, 256u,
                               m->inventory.rms_epsilon, nullptr);
    });
  if (s != LIGHT_OK)
    return s;
  {
    uint32_t contexts[8]{};
    void *descriptors =
        (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROFILE]
            .address +
        8192u;
    const uint32_t *device_bases =
        (const uint32_t *)((unsigned char *)m->runtime.plan
                               .region[LIGHT_RUNTIME_REGION_PROFILE]
                               .address +
                           8704u);
    const uint32_t *device_capacities = device_bases + 8u;
    const uint32_t *device_contexts = device_capacities + 8u;
    const uint32_t *device_positions = device_contexts + 8u;
    s = measured(LIGHT_EXEC_PROFILE_POSITION, 2u, [&] {
      light_status x = light_mrope_text_positions_device(
          qrope, qraw, rows, 24u, e->position, e->active_mask,
          device_positions, m->inventory.rope_freq_base, nullptr);
      return x == LIGHT_OK
                 ? light_mrope_text_positions_device(
                       krope, kraw, rows, 4u, e->position, e->active_mask,
                       device_positions, m->inventory.rope_freq_base, nullptr)
                 : x;
    });
    if (s != LIGHT_OK)
      return s;
    bool split = false;
    for (uint32_t i = 0; i < rows; ++i) split |= e->sequence[i].active && e->sequence[i].shared_tokens;
    for (uint32_t sequence = 0; sequence < rows; ++sequence) {
      if (!(e->active_mask & (1u << sequence))) {
        if (hipMemsetAsync(
                attn + (uint64_t)sequence * 6144u, 0, 6144u * sizeof(float),
                (hipStream_t)light_stream_resolve(nullptr)) != hipSuccess)
          return LIGHT_ERR_IO;
        continue;
      }
      light_runtime_q8kv_sequence kv;
      s = light_runtime_bind_q8kv_sequence(
          &m->runtime, e->sequence[sequence].request_id,
          e->sequence[sequence].kv_base_token,
          e->sequence[sequence].kv_capacity_tokens - e->sequence[sequence].shared_tokens, &kv);
      if (s != LIGHT_OK)
        return s;
      contexts[sequence] = e->context[sequence];
      if (split) {
        const auto &seq = e->sequence[sequence];
        const uint32_t shared = seq.shared_tokens, base = contexts[sequence];
        auto *cache = (float *)((unsigned char *)kv.address + ordinal * (kv.bytes / 16));
        if (base < shared) return LIGHT_ERR_STATE;
        s = light_q8kv_store_capacity(cache, krope + sequence * 1024u, vraw + sequence * 1024u,
                                      1, base - shared, kv.context_capacity, nullptr);
        if (s != LIGHT_OK) return s;
        auto *partial = (float *)((unsigned char *)workspace + kHalfScratch);
        float *out = attn + sequence * 6144u;
        const float *query = qrope + sequence * 6144u;
        if (shared) {
          const auto *arena = (const unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address;
          auto *prefix = (const float *)(arena + uint64_t(seq.shared_base) * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN +
              uint64_t(ordinal) * shared * (LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN / 16));
          s = light_attention_split_capacity(out, partial, query, cache, 1, base,
                                             kv.context_capacity, prefix, shared, nullptr);
        } else {
          s = light_attention_native_tiled_capacity(out, partial, 38ull << 20, query, cache,
                                                    base + 1, kv.context_capacity, nullptr);
        }
        if (s != LIGHT_OK) return s;
      }
    }
    if (!split) {
      s = measured(LIGHT_EXEC_PROFILE_KV_STORE, 1u, [&] {
        return light_q8kv_prepare_and_store_batch(
            descriptors,
            m->runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address,
            device_bases, device_capacities, device_contexts, krope, vraw, rows,
            e->active_mask, ordinal, nullptr);
      });
      if (s != LIGHT_OK)
        return s;
      s = measured(LIGHT_EXEC_PROFILE_ATTENTION, 2u, [&] {
        float *partial = (float *)((unsigned char *)workspace + kHalfScratch);
        return light_attention_native_tiled_batch_prepared(
            attn, partial, 38ull * 1024ull * 1024ull, qrope, contexts, rows,
            e->active_mask, descriptors, nullptr);
      });
      if (s != LIGHT_OK)
        return s;
    }
  }
  s = measured(LIGHT_EXEC_PROFILE_ATTENTION, 1u, [&] {
    return light_attn_gate_f32(attn, gate, (uint64_t)rows * 6144u, nullptr);
  });
  if (s == LIGHT_OK)
    s = project(m, b, LIGHT_GGUF_ROLE_ATTN_O, normalized, attn, rows, 5120u,
                6144u);
  if (s != LIGHT_OK)
    return s;
  return measured(LIGHT_EXEC_PROFILE_RESIDUAL, 1u, [&] {
    return light_add_f32(residual, residual, normalized, (uint64_t)rows * 5120u,
                         nullptr);
  });
}
} // namespace
extern "C" void light_executor_set_block_mmq_policy(int single) {
  block_mmq_policy = single;
}
extern "C" void light_executor_init(light_executor *e) {
  if (e)
    std::memset(e, 0, sizeof(*e));
}
extern "C" void light_executor_profile_enable(light_executor *e, int enabled) {
  if (e)
    e->profile_enabled = enabled ? 1u : 0u;
}
extern "C" void light_executor_profile_reset(light_executor *e) {
  if (e)
    std::memset(&e->profile, 0, sizeof(e->profile));
}
extern "C" light_status
light_executor_profile_get(const light_executor *e,
                           light_executor_profile_result *result) {
  if (!e || !result)
    return LIGHT_ERR_ARGUMENT;
  *result = e->profile;
  return LIGHT_OK;
}
extern "C" light_status
light_executor_bind(light_executor *e, light_native_model *m, uint32_t batch) {
  // B2 has a complete batch path. It uses the same state/KV descriptor
  // kernels as B4/B8 while avoiding two padded lanes for the common pair
  // cohort. Projection dispatch falls back to the generic small-row path.
  if (!e || !m || !m->loaded ||
      (batch != 1u && batch != 2u && batch != 4u && batch != 8u))
    return LIGHT_ERR_ARGUMENT;
  light_executor x{};
  x.model = m;
  x.batch = batch;
  x.active_mask = (1u << batch) - 1u;
  const uint32_t default_capacity =
      (light_runtime_kv_capacity_tokens(&m->runtime) / batch) & ~255u;
  if (!default_capacity) return LIGHT_ERR_NOMEM;
  for (uint32_t i = 0; i < batch; ++i) {
    x.sequence[i].request_id = (uint64_t)i + 1u;
    x.sequence[i].kv_base_token = i * default_capacity;
    x.sequence[i].kv_capacity_tokens = default_capacity;
    x.sequence[i].recurrent_slot = i;
    x.sequence[i].active = 1u;
  }
  x.initialized = 1;
  *e = x;
  return LIGHT_OK;
}
extern "C" light_status
light_executor_bind_sequences(light_executor *e,
                              const light_executor_sequence *sequences,
                              uint32_t count) {
  if (!executor_ready(e) || !sequences || count != e->batch)
    return LIGHT_ERR_ARGUMENT;
  uint32_t mask = 0u;
  const uint32_t pool_capacity = light_runtime_kv_capacity_tokens(&e->model->runtime);
  if (!pool_capacity) return LIGHT_ERR_STATE;
  for (uint32_t i = 0; i < count; ++i) {
    const light_executor_sequence &s = sequences[i];
    const uint64_t end = (uint64_t)s.kv_base_token + s.kv_capacity_tokens - s.shared_tokens;
    if (!s.active)
      continue;
    if (!s.request_id || !s.kv_capacity_tokens || (s.kv_base_token % 256u) ||
        (s.kv_capacity_tokens % 256u) || end > pool_capacity ||
        s.shared_tokens >= s.kv_capacity_tokens || s.shared_tokens % 256u ||
        (uint64_t)s.shared_base + s.shared_tokens > pool_capacity ||
        (s.shared_tokens && (s.shared_base % 256 || overlaps(s.shared_base, s.shared_tokens,
                                      s.kv_base_token, s.kv_capacity_tokens - s.shared_tokens))) ||
        s.context_tokens > s.kv_capacity_tokens ||
        s.recurrent_slot >= LIGHT_MAX_ROWS)
      return LIGHT_ERR_ARGUMENT;
    for (uint32_t j = 0; j < i; ++j) {
      if (!sequences[j].active)
        continue;
      const auto &other = sequences[j];
      const uint32_t tail = s.kv_capacity_tokens - s.shared_tokens;
      const uint32_t other_tail = other.kv_capacity_tokens - other.shared_tokens;
      const bool same_prefix = s.shared_base == other.shared_base && s.shared_tokens == other.shared_tokens;
      if (s.request_id == other.request_id || s.recurrent_slot == other.recurrent_slot ||
          overlaps(s.kv_base_token, tail, other.kv_base_token, other_tail) ||
          overlaps(s.kv_base_token, tail, other.shared_base, other.shared_tokens) ||
          overlaps(other.kv_base_token, other_tail, s.shared_base, s.shared_tokens) ||
          (!same_prefix && overlaps(s.shared_base, s.shared_tokens, other.shared_base, other.shared_tokens)))
        return LIGHT_ERR_ARGUMENT;
    }
    mask |= 1u << i;
  }
  if (!mask)
    return LIGHT_ERR_ARGUMENT;
  for (uint32_t i = 0; i < count; ++i) {
    e->sequence[i] = sequences[i];
    e->context[i] = sequences[i].context_tokens;
    e->position[i] = sequences[i].position ? sequences[i].position
                                           : sequences[i].context_tokens;
  }
  e->active_mask = mask;
  return LIGHT_OK;
}
extern "C" light_status light_executor_reset(light_executor *e) {
  if (!executor_ready(e))
    return LIGHT_ERR_STATE;
  std::memset(e->context, 0, sizeof(e->context));
  std::memset(e->position, 0, sizeof(e->position));
  light_native_model *m = e->model;
  active_executor = e;
  if (hipMemset(m->runtime.plan.region[LIGHT_RUNTIME_REGION_Q8_KV].address, 0,
                (size_t)m->runtime.plan.sizes.q8_kv_bytes) != hipSuccess ||
      hipMemset(m->runtime.plan.region[LIGHT_RUNTIME_REGION_RECURRENT].address,
                0, (size_t)m->runtime.plan.sizes.recurrent_bytes) != hipSuccess)
    return LIGHT_ERR_IO;
  return LIGHT_OK;
}
extern "C" light_status light_executor_clear_sequence_state(
    light_executor *e, const light_executor_sequence *sequence) {
  if (!executor_ready(e) || !sequence || !sequence->active)
    return LIGHT_ERR_ARGUMENT;
  light_runtime_row_state_slice recurrent{};
  light_runtime_q8kv_sequence kv{};
  light_status status = light_runtime_bind_row_state(
      &e->model->runtime, sequence->recurrent_slot, &recurrent);
  if (status == LIGHT_OK)
    status = light_runtime_bind_q8kv_sequence(
        &e->model->runtime, sequence->request_id, sequence->kv_base_token,
        sequence->kv_capacity_tokens - sequence->shared_tokens, &kv);
  if (status != LIGHT_OK)
    return status;
  hipStream_t stream = (hipStream_t)light_stream_resolve(nullptr);
  if (hipMemsetAsync(recurrent.address, 0, (size_t)recurrent.bytes, stream) !=
          hipSuccess ||
      hipMemsetAsync(kv.address, 0, (size_t)kv.bytes, stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess)
    return LIGHT_ERR_IO;
  // Clearing device state is also a logical reset.  Recovery can be issued
  // through the single lane executor while the request was last decoded by a
  // wider executor.  Reset any matching lane metadata so a later batch bind
  // cannot inherit the old context or position.
  for (uint32_t lane = 0; lane < e->batch; ++lane) {
    if (!e->sequence[lane].active)
      continue;
    if (e->sequence[lane].request_id == sequence->request_id ||
        e->sequence[lane].recurrent_slot == sequence->recurrent_slot) {
      e->context[lane] = 0u;
      e->position[lane] = 0u;
      e->sequence[lane].context_tokens = 0u;
      e->sequence[lane].position = 0u;
    }
  }
  return LIGHT_OK;
}
extern "C" light_status
light_executor_delta_block_smoke(light_executor *e, uint32_t layer,
                                 const uint32_t *tokens, uint32_t count,
                                 float *host, uint64_t elements) {
  if (!executor_ready(e) || e->batch != 1u || !tokens || !count ||
      count > 512u || !host || elements < (uint64_t)count * 5120u ||
      layer >= 64u ||
      e->model->plan.block[layer].kind != LIGHT_MODEL_BLOCK_DELTANET)
    return LIGHT_ERR_ARGUMENT;
  light_native_model *m = e->model;
  active_executor = e;
  float *res =
            (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PING]
                .address,
        *nrm =
            (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PONG]
                .address,
        *work = (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION]
                    .address;
  unsigned char *profile =
      (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROFILE]
          .address;
  uint32_t *dt = (uint32_t *)profile;
  unsigned char flags[2] = {0, 1};
  if (hipMemcpy(dt, tokens, count * 4u, hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(profile + 4096, flags, 2, hipMemcpyHostToDevice) != hipSuccess)
    return LIGHT_ERR_IO;
  int32_t ei = m->plan.global_index[LIGHT_GGUF_ROLE_TOKEN_EMBEDDING];
  if (ei < 0)
    return LIGHT_ERR_FORMAT;
  const light_gguf_tensor &emb = m->inventory.tensors[ei];
  light_status s = light_quant_gather_f32(
      res, dt, light_native_tensor_device(m, (uint32_t)ei), emb.ggml_type,
      count, 5120u, 248320u, nullptr);
  if (s != LIGHT_OK)
    return s;
  s = norm(m, m->plan.block[layer], LIGHT_GGUF_ROLE_ATTN_NORM, nrm, res, count,
           5120u);
  if (s != LIGHT_OK)
    return s;
  uint32_t ordinal = 0;
  for (uint32_t i = 0; i < layer; i++)
    if (m->plan.block[i].kind == LIGHT_MODEL_BLOCK_DELTANET)
      ordinal++;
  s = run_delta(e, 0u, layer, ordinal, res, nrm, work, count, 1);
  if (s != LIGHT_OK)
    return s;
  s = norm(m, m->plan.block[layer], LIGHT_GGUF_ROLE_ATTN_POST_NORM, nrm, res,
           count, 5120u);
  if (s != LIGHT_OK)
    return s;
  s = run_ffn(m, m->plan.block[layer], res, nrm, work, count);
  if (s != LIGHT_OK)
    return s;
  if (hipMemcpy(host, res, (size_t)((uint64_t)count * 5120u * 4u),
                hipMemcpyDeviceToHost) != hipSuccess)
    return LIGHT_ERR_IO;
  return LIGHT_OK;
}
extern "C" light_status
light_executor_delta_core_smoke(light_executor *e, uint32_t layer,
                                const uint32_t *tokens, uint32_t count,
                                float *host, uint64_t elements) {
  if (!executor_ready(e) || e->batch != 1u || !tokens || !count ||
      count > 512u || !host || elements < (uint64_t)count * 5120u ||
      layer >= 64u ||
      e->model->plan.block[layer].kind != LIGHT_MODEL_BLOCK_DELTANET)
    return LIGHT_ERR_ARGUMENT;
  light_native_model *m = e->model;
  float *res =
            (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PING]
                .address,
        *nrm =
            (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PONG]
                .address,
        *work = (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION]
                    .address;
  unsigned char *profile =
      (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROFILE]
          .address;
  unsigned char flags[2] = {0, 1};
  if (hipMemcpyAsync(profile + 4096, flags, 2, hipMemcpyHostToDevice,
                     (hipStream_t)light_stream_resolve(nullptr)) != hipSuccess)
    return LIGHT_ERR_IO;
  light_status s = embedding(m, res, tokens, count);
  if (s != LIGHT_OK)
    return s;
  s = norm(m, m->plan.block[layer], LIGHT_GGUF_ROLE_ATTN_NORM, nrm, res, count,
           5120u);
  if (s != LIGHT_OK)
    return s;
  uint32_t ordinal = 0;
  for (uint32_t i = 0; i < layer; i++)
    if (m->plan.block[i].kind == LIGHT_MODEL_BLOCK_DELTANET)
      ordinal++;
  s = run_delta(e, 0u, layer, ordinal, res, nrm, work, count, 1);
  if (s != LIGHT_OK)
    return s;
  if (hipMemcpy(host, res, (size_t)((uint64_t)count * 5120u * 4u),
                hipMemcpyDeviceToHost) != hipSuccess)
    return LIGHT_ERR_IO;
  return LIGHT_OK;
}
extern "C" light_status
light_executor_delta_projection_smoke(light_executor *e, uint32_t layer,
                                      const uint32_t *tokens, uint32_t count,
                                      float *host, uint64_t elements) {
  constexpr uint32_t stride = 5120u + 10240u + 6144u + 48u + 48u;
  if (!executor_ready(e) || e->batch != 1u || !tokens || !count ||
      count > 512u || !host || elements < (uint64_t)count * stride ||
      layer >= 64u ||
      e->model->plan.block[layer].kind != LIGHT_MODEL_BLOCK_DELTANET)
    return LIGHT_ERR_ARGUMENT;
  light_native_model *m = e->model;
  const light_model_block &b = m->plan.block[layer];
  float *res =
            (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PING]
                .address,
        *nrm =
            (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PONG]
                .address;
  unsigned char *a =
      (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION]
          .address;
  float *qkv = (float *)a, *gate = (float *)(a + 20971520ull),
        *alpha = (float *)(a + 33554432ull),
        *beta = alpha + (uint64_t)count * 48u;
  light_status s = embedding(m, res, tokens, count);
  if (s != LIGHT_OK)
    return s;
  s = norm(m, b, LIGHT_GGUF_ROLE_ATTN_NORM, nrm, res, count, 5120u);
  if (s != LIGHT_OK)
    return s;
  s = light_round_f16_f32(nrm, (uint64_t)count * 5120u, nullptr);
  if (s != LIGHT_OK)
    return s;
  s = project(m, b, LIGHT_GGUF_ROLE_ATTN_QKV, qkv, nrm, count, 10240u, 5120u);
  if (s != LIGHT_OK)
    return s;
  s = project(m, b, LIGHT_GGUF_ROLE_ATTN_GATE, gate, nrm, count, 6144u, 5120u);
  if (s != LIGHT_OK)
    return s;
  s = project(m, b, LIGHT_GGUF_ROLE_SSM_ALPHA, alpha, nrm, count, 48u, 5120u);
  if (s != LIGHT_OK)
    return s;
  s = project(m, b, LIGHT_GGUF_ROLE_SSM_BETA, beta, nrm, count, 48u, 5120u);
  if (s != LIGHT_OK)
    return s;
  uint64_t off = 0;
  const float *src[] = {nrm, qkv, gate, alpha, beta};
  const uint32_t width[] = {5120u, 10240u, 6144u, 48u, 48u};
  for (uint32_t i = 0; i < 5u; i++) {
    uint64_t n = (uint64_t)count * width[i];
    if (hipMemcpy(host + off, src[i], (size_t)(n * sizeof(float)),
                  hipMemcpyDeviceToHost) != hipSuccess)
      return LIGHT_ERR_IO;
    off += n;
  }
  return LIGHT_OK;
}
extern "C" light_status
light_executor_delta_ffn_smoke(light_executor *e, uint32_t layer,
                               const uint32_t *tokens, uint32_t count,
                               float *host, uint64_t elements) {
  constexpr uint32_t stride = 67584u;
  if (!executor_ready(e) || e->batch != 1u || !tokens || !count ||
      count > 512u || !host || elements < (uint64_t)count * stride ||
      layer >= 64u ||
      e->model->plan.block[layer].kind != LIGHT_MODEL_BLOCK_DELTANET)
    return LIGHT_ERR_ARGUMENT;
  light_native_model *m = e->model;
  const light_model_block &b = m->plan.block[layer];
  float *res =
            (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PING]
                .address,
        *nrm =
            (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PONG]
                .address,
        *work = (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION]
                    .address,
        *gate = work, *up = (float *)((unsigned char *)work + kWorkspaceB);
  unsigned char *profile =
      (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROFILE]
          .address;
  unsigned char flags[2] = {0, 1};
  if (hipMemcpy(profile + 4096, flags, 2, hipMemcpyHostToDevice) != hipSuccess)
    return LIGHT_ERR_IO;
  light_status s = embedding(m, res, tokens, count);
  if (s != LIGHT_OK)
    return s;
  s = norm(m, b, LIGHT_GGUF_ROLE_ATTN_NORM, nrm, res, count, 5120u);
  if (s != LIGHT_OK)
    return s;
  s = run_delta(e, 0u, layer, 0u, res, nrm, work, count, 1);
  if (s != LIGHT_OK)
    return s;
  s = norm(m, b, LIGHT_GGUF_ROLE_ATTN_POST_NORM, nrm, res, count, 5120u);
  if (s != LIGHT_OK)
    return s;
  uint64_t off = 0, n = (uint64_t)count * 5120u;
  if (hipMemcpy(host + off, nrm, (size_t)(n * 4u), hipMemcpyDeviceToHost) !=
      hipSuccess)
    return LIGHT_ERR_IO;
  off += n;
  s = project(m, b, LIGHT_GGUF_ROLE_FFN_GATE, gate, nrm, count, 17408u, 5120u);
  if (s != LIGHT_OK)
    return s;
  n = (uint64_t)count * 17408u;
  if (hipMemcpy(host + off, gate, (size_t)(n * 4u), hipMemcpyDeviceToHost) !=
      hipSuccess)
    return LIGHT_ERR_IO;
  off += n;
  s = project(m, b, LIGHT_GGUF_ROLE_FFN_UP, up, nrm, count, 17408u, 5120u);
  if (s != LIGHT_OK)
    return s;
  if (hipMemcpy(host + off, up, (size_t)(n * 4u), hipMemcpyDeviceToHost) !=
      hipSuccess)
    return LIGHT_ERR_IO;
  off += n;
  s = light_silu_mul_f32(gate, up, n, nullptr);
  if (s != LIGHT_OK)
    return s;
  if (hipMemcpy(host + off, gate, (size_t)(n * 4u), hipMemcpyDeviceToHost) !=
      hipSuccess)
    return LIGHT_ERR_IO;
  off += n;
  s = project(m, b, LIGHT_GGUF_ROLE_FFN_DOWN, nrm, gate, count, 5120u, 17408u);
  if (s != LIGHT_OK)
    return s;
  n = (uint64_t)count * 5120u;
  if (hipMemcpy(host + off, nrm, (size_t)(n * 4u), hipMemcpyDeviceToHost) !=
      hipSuccess)
    return LIGHT_ERR_IO;
  off += n;
  s = light_add_f32(res, res, nrm, n, nullptr);
  if (s != LIGHT_OK)
    return s;
  if (hipMemcpy(host + off, res, (size_t)(n * 4u), hipMemcpyDeviceToHost) !=
      hipSuccess)
    return LIGHT_ERR_IO;
  return LIGHT_OK;
}
extern "C" light_status
light_executor_attention_block_smoke(light_executor *e, uint32_t layer,
                                     const uint32_t *tokens, uint32_t count,
                                     float *host, uint64_t elements) {
  if (!executor_ready(e) || e->batch != 1u || !tokens || !count ||
      count > 512u || !host || elements < (uint64_t)count * 5120u ||
      layer >= 64u ||
      e->model->plan.block[layer].kind != LIGHT_MODEL_BLOCK_FULL_ATTN)
    return LIGHT_ERR_ARGUMENT;
  light_native_model *m = e->model;
  float *res =
            (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PING]
                .address,
        *nrm =
            (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PONG]
                .address,
        *work = (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION]
                    .address;
  light_status s = embedding(m, res, tokens, count);
  if (s != LIGHT_OK)
    return s;
  s = norm(m, m->plan.block[layer], LIGHT_GGUF_ROLE_ATTN_NORM, nrm, res, count,
           5120u);
  if (s != LIGHT_OK)
    return s;
  uint32_t ordinal = 0;
  for (uint32_t i = 0; i < layer; i++)
    if (m->plan.block[i].kind == LIGHT_MODEL_BLOCK_FULL_ATTN)
      ordinal++;
  e->context[0] = 0;
  s = run_attention(e, 0u, layer, ordinal, res, nrm, work, count);
  if (s != LIGHT_OK)
    return s;
  s = block_tail(m, m->plan.block[layer], res, nrm, work, count);
  if (s != LIGHT_OK)
    return s;
  if (hipMemcpy(host, res, (size_t)((uint64_t)count * 5120u * 4u),
                hipMemcpyDeviceToHost) != hipSuccess)
    return LIGHT_ERR_IO;
  e->context[0] = count;
  return LIGHT_OK;
}
static light_status block_output_head(light_native_model *m, const float *res,
                                      float *normalized, float *work,
                                      uint32_t rows, float *device_logits,
                                      uint32_t first_row = 0) {
  if (first_row == rows) return LIGHT_OK;
  const bool single_row_input = rows == 1;
  res += (uint64_t)first_row * 5120u;
  rows -= first_row;
  const int32_t ni = m->plan.global_index[LIGHT_GGUF_ROLE_OUTPUT_NORM];
  const int32_t oi = m->plan.global_index[LIGHT_GGUF_ROLE_OUTPUT];
  if (ni < 0 || oi < 0) return LIGHT_ERR_FORMAT;
  const auto &nt = m->inventory.tensors[ni];
  const auto &ot = m->inventory.tensors[oi];
  const void *nw = light_native_tensor_device(m, (uint32_t)ni);
  const void *ow = light_native_tensor_device(m, (uint32_t)oi);
  if (!nw || !ow || nt.ggml_type != 0u || nt.dims[0] != 5120u ||
      ot.ggml_type != 14u || ot.dims[0] != 5120u || ot.dims[1] != 248320u)
    return LIGHT_ERR_FORMAT;
  light_status s = light_rmsnorm_f32(normalized, res, (const float *)nw,
      rows, 5120u, m->inventory.rms_epsilon, nullptr);
  if (s != LIGHT_OK) return s;
  unsigned char *base = (unsigned char *)work;
  unsigned char *packed = base + kQ8Scratch;
  if (single_row_input) {
    s = light_q8_1_ds4_pack(packed, normalized, 1u, 5120u, nullptr);
    if (s != LIGHT_OK) return s;
    return light_q6k_q8_matvec_launch(device_logits, packed, ow,
                                     248320u, 5120u, nullptr);
  }
  light_mmq_context *context = llama_mmq_context();
  const light_mmq_type type = llama_mmq_type(ot.ggml_type);
  const light_mmq_matrix matrix{ow, 5120, 248320,
                                (int64_t)(ot.byte_size / 248320u)};
  float *residual_input = (float *)(base + 96ull * 1024ull * 1024ull);
  unsigned char *packed_residual = base + 100ull * 1024ull * 1024ull;
  if (!context || light_mmq_pack_q8_1(type, normalized, packed, 5120u,
                                     rows, nullptr) != 0)
    return LIGHT_ERR_IO;
  if (single_block_mmq())
    return light_mmq_launch_packed(context, type, &matrix, packed, device_logits,
                                   rows, nullptr) == 0 ? LIGHT_OK : LIGHT_ERR_IO;
  s = light_q8_d4_residual_f32(residual_input, normalized, packed,
                              rows, 5120u, nullptr);
  if (s != LIGHT_OK) return s;
  if (light_mmq_pack_q8_1(type, residual_input, packed_residual, 5120u,
                         rows, nullptr) != 0 ||
      light_mmq_launch_packed(context, type, &matrix, packed, device_logits,
                             rows, nullptr) != 0 ||
      light_mmq_launch_packed(context, type, &matrix, packed_residual, work,
                             rows, nullptr) != 0)
    return LIGHT_ERR_IO;
  return light_add_f32(device_logits, device_logits, work,
                       (uint64_t)rows * 248320u, nullptr);
}

extern "C" light_status light_executor_embed_device(light_native_model *model,
    const uint32_t *tokens, uint32_t count, float *output) {
  if (!model || !model->loaded || !tokens || !output || !count || count > 64)
    return LIGHT_ERR_ARGUMENT;
  return embedding(model, output, tokens, count);
}
extern "C" light_status light_executor_project_device(light_native_model *model,
    const float *hidden, uint32_t count, float *logits) {
  if (!model || !model->loaded || !hidden || !logits || !count || count > 64)
    return LIGHT_ERR_ARGUMENT;
  const int32_t index = model->plan.global_index[LIGHT_GGUF_ROLE_OUTPUT];
  if (index < 0) return LIGHT_ERR_FORMAT;
  const auto &tensor = model->inventory.tensors[index];
  auto *base = (unsigned char *)model->runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION].address;
  void *packed = base + kQ8Scratch;
  light_mmq_context *context = llama_mmq_context();
  const auto type = llama_mmq_type(tensor.ggml_type);
  light_mmq_matrix matrix{light_native_tensor_device(model, index), 5120, 248320,
                          (int64_t)(tensor.byte_size / 248320)};
  if (!context || light_mmq_pack_q8_1(type, hidden, packed, 5120, count, nullptr) ||
      light_mmq_launch_packed(context, type, &matrix, packed, logits, count, nullptr))
    return LIGHT_ERR_IO;
  return LIGHT_OK;
}

static light_status forward_row(light_executor *e, uint32_t sequence,
                                const uint32_t *tokens, uint32_t count,
                                float *host_logits, uint32_t logits_count,
                                const float *input_embeddings = nullptr,
                                const uint8_t *embedding_mask = nullptr,
                                const uint32_t *input_positions = nullptr,
                                uint32_t next_position = 0u,
                                const light_executor_block_output *block = nullptr) {
  if (!executor_ready(e) || sequence >= e->batch || !tokens || !count ||
      (!block && (!host_logits || logits_count < 248320u)) ||
      !e->sequence[sequence].active ||
      (uint64_t)e->context[sequence] + count > e->sequence[sequence].kv_capacity_tokens ||
      !sequence_fits_pool(e, sequence, light_runtime_kv_capacity_tokens(&e->model->runtime)))
    return LIGHT_ERR_ARGUMENT;
  light_native_model *m = e->model;
  active_executor = e;
  float *res =
            (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PING]
                .address,
        *nrm =
            (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PONG]
                .address,
        *work = (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION]
                    .address;
  unsigned char *profile =
      (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROFILE]
          .address;
  unsigned char flags[2] = {0, 1};
  if (hipMemcpyAsync(profile + 4096, flags, 2, hipMemcpyHostToDevice,
                     (hipStream_t)light_stream_resolve(nullptr)) != hipSuccess)
    return LIGHT_ERR_IO;
  uint32_t done = 0;
  e->prefill_logical_rows = 0u;
  e->prefill_physical_rows = 0u;
  while (done < count) {
    uint32_t rows = count - done;
    if (rows > 512u)
      rows = 512u;
    constexpr uint64_t prefill_mask_bytes = 52ull * 1024ull * 1024ull;
    while ((!block || block->device_logits) && rows > 1u && e->context[sequence] + rows >= 2048u &&
           (uint64_t)rows * (e->context[sequence] + rows) * sizeof(uint16_t) >
               prefill_mask_bytes)
      --rows;
    e->prefill_logical_rows += rows;
    e->prefill_physical_rows +=
        rows >= 16u && rows < LIGHT_RUNTIME_PREFILL_ROWS &&
                !reference_prefill && !verify_projection &&
                !environment_requested("LIGHT_DISABLE_PREFILL_PADDING")
            ? LIGHT_RUNTIME_PREFILL_ROWS
            : rows;
    if (rows == 1u && environment_requested("LIGHT_TRACE_ATTENTION")) {
      light_runtime_q8kv_sequence debug_kv;
      light_status ds =
          light_runtime_bind_q8kv_sequence(&m->runtime, e->sequence[sequence].request_id, e->sequence[sequence].kv_base_token, e->sequence[sequence].kv_capacity_tokens, &debug_kv);
      if (ds != LIGHT_OK)
        return ds;
      std::vector<uint16_t> host((uint64_t)e->context[sequence] * 256u);
      if (hipMemcpy(host.data(), debug_kv.address,
                    host.size() * sizeof(uint16_t),
                    hipMemcpyDeviceToHost) != hipSuccess)
        return LIGHT_ERR_IO;
      uint64_t bad = 0;
      for (uint16_t bits : host)
        bad += ((bits & 0x7c00u) == 0x7c00u && (bits & 0x03ffu));
      std::fprintf(
          stderr,
          "light_attention_trace decode-start layer3-cache-head0-nan=%llu\n",
          (unsigned long long)bad);
    }
    light_status s = measured(LIGHT_EXEC_PROFILE_EMBED, 1u, [&] {
      return embedding(m, res, tokens + done, rows);
    });
    if (s != LIGHT_OK)
      return s;
    if (input_embeddings && embedding_mask) {
      uint32_t visual_index = 0u;
      for (uint32_t i = 0; i < done; ++i)
        visual_index += embedding_mask[i] != 0u;
      uint32_t row = 0u;
      while (row < rows) {
        while (row < rows && !embedding_mask[done + row])
          ++row;
        uint32_t begin = row;
        while (row < rows && embedding_mask[done + row])
          ++row;
        if (begin != row) {
          const uint64_t elements = (uint64_t)(row - begin) * 5120u;
          if (hipMemcpyAsync(res + (uint64_t)begin * 5120u,
                             input_embeddings + (uint64_t)visual_index * 5120u,
                             elements * sizeof(float), hipMemcpyHostToDevice,
                             (hipStream_t)light_stream_resolve(nullptr)) !=
              hipSuccess)
            return LIGHT_ERR_IO;
          visual_index += row - begin;
        }
      }
    }
    std::vector<uint32_t> chunk_positions;
    const uint32_t *position_ptr = nullptr;
    if (input_positions) {
      chunk_positions.resize((uint64_t)rows * 4u);
      for (uint32_t section = 0; section < 4u; ++section)
        std::memcpy(chunk_positions.data() + (uint64_t)section * rows,
                    input_positions + (uint64_t)section * count + done,
                    rows * sizeof(uint32_t));
      position_ptr = chunk_positions.data();
    }
    uint32_t delta = 0, attn = 0;
    for (uint32_t layer = 0; layer < 64u; layer++) {
      const light_model_block &b = m->plan.block[layer];
      s = norm(m, b, LIGHT_GGUF_ROLE_ATTN_NORM, nrm, res, rows, 5120u);
      if (s != LIGHT_OK)
        return s;
      if (b.kind == LIGHT_MODEL_BLOCK_DELTANET)
        s = run_delta(e, sequence, layer, delta++, res, nrm, work, rows,
                      e->context[sequence] == 0u);
      else
        s = run_attention(e, sequence, layer, attn++, res, nrm, work, rows,
                          position_ptr);
      if (s != LIGHT_OK)
        return s;
      s = block_tail(m, b, res, nrm, work, rows);
      if (s != LIGHT_OK)
        return s;
      if (block && block->device_features) {
        constexpr uint32_t taps[LIGHT_EXECUTOR_FEATURE_LAYERS] = {5,19,33,47,61};
        for (uint32_t tap = 0; tap < LIGHT_EXECUTOR_FEATURE_LAYERS; ++tap) {
          if (layer != taps[tap]) continue;
          float *destination = block->device_features +
              ((uint64_t)tap * block->capacity_rows + done) * 5120u;
          if (hipMemcpyAsync(destination, res, (uint64_t)rows * 5120u * sizeof(float),
                             hipMemcpyDeviceToDevice,
                             (hipStream_t)light_stream_resolve(nullptr)) != hipSuccess)
            return LIGHT_ERR_IO;
        }
      }
      s = trace_layer_values(layer, rows, res);
      if (s != LIGHT_OK)
        return s;
      if (environment_requested("LIGHT_TRACE_ATTENTION")) {
        light_runtime_q8kv_sequence debug_kv;
        s = light_runtime_bind_q8kv_sequence(&m->runtime, e->sequence[sequence].request_id, e->sequence[sequence].kv_base_token, e->sequence[sequence].kv_capacity_tokens, &debug_kv);
        if (s != LIGHT_OK)
          return s;
        const uint16_t *source = (const uint16_t *)debug_kv.address;
        std::vector<uint16_t> host((uint64_t)(e->context[sequence] + rows) *
                                   256u);
        uint64_t nan_count = 0;
        if (hipMemcpy(host.data(), source, host.size() * sizeof(uint16_t),
                      hipMemcpyDeviceToHost) != hipSuccess)
          return LIGHT_ERR_IO;
        for (uint16_t bits : host)
          nan_count += ((bits & 0x7c00u) == 0x7c00u && (bits & 0x03ffu));
        if (rows == 1u || nan_count)
          std::fprintf(stderr,
                       "light_attention_trace rows=%u after-layer=%u "
                       "layer3-cache-head0-nan=%llu\n",
                       rows, layer, (unsigned long long)nan_count);
      }
    }
    e->context[sequence] += rows;
    if (!input_positions)
      e->position[sequence] += rows;
    done += rows;
    if (block) {
      const uint32_t first = block->first_logit_row > done - rows
          ? std::min(rows, block->first_logit_row - (done - rows)) : 0;
      if (first == rows) continue;
      s = block_output_head(m, res, nrm, work, rows,
                            block->device_logits + (uint64_t)(done - rows + first) * 248320u,
                            first);
      if (s != LIGHT_OK) return s;
      continue;
    }
    if (done == count) {
      if (environment_requested("LIGHT_TRACE_ATTENTION")) {
        light_runtime_q8kv_sequence debug_kv;
        s = light_runtime_bind_q8kv_sequence(&m->runtime, e->sequence[sequence].request_id, e->sequence[sequence].kv_base_token, e->sequence[sequence].kv_capacity_tokens, &debug_kv);
        if (s != LIGHT_OK)
          return s;
        std::vector<uint16_t> host((uint64_t)e->context[sequence] * 256u);
        if (hipMemcpy(host.data(), debug_kv.address,
                      host.size() * sizeof(uint16_t),
                      hipMemcpyDeviceToHost) != hipSuccess)
          return LIGHT_ERR_IO;
        uint64_t bad = 0;
        for (uint16_t bits : host)
          bad += ((bits & 0x7c00u) == 0x7c00u && (bits & 0x03ffu));
        std::fprintf(stderr,
                     "light_attention_trace stage=before-output "
                     "layer3-cache-head0-nan=%llu\n",
                     (unsigned long long)bad);
      }
      int32_t ni = m->plan.global_index[LIGHT_GGUF_ROLE_OUTPUT_NORM],
              oi = m->plan.global_index[LIGHT_GGUF_ROLE_OUTPUT];
      if (ni < 0 || oi < 0)
        return LIGHT_ERR_FORMAT;
      const light_gguf_tensor &nt = m->inventory.tensors[ni],
                              &ot = m->inventory.tensors[oi];
      const void *nw = light_native_tensor_device(m, (uint32_t)ni),
                 *ow = light_native_tensor_device(m, (uint32_t)oi);
      if (!nw || !ow || nt.ggml_type || nt.dims[0] != 5120u ||
          ot.n_dims != 2u || ot.dims[0] != 5120u || ot.dims[1] != 248320u)
        return LIGHT_ERR_FORMAT;
      float *last = res + (uint64_t)(rows - 1u) * 5120u;
      s = measured(LIGHT_EXEC_PROFILE_NORM, 1u, [&] {
        return light_rmsnorm_f32(nrm, last, (const float *)nw, 1u, 5120u,
                                 m->inventory.rms_epsilon, nullptr);
      });
      if (s != LIGHT_OK)
        return s;
      auto trace_cache_after = [&](const char *stage) -> light_status {
        if (!environment_requested("LIGHT_TRACE_ATTENTION"))
          return LIGHT_OK;
        light_runtime_q8kv_sequence debug_kv;
        light_status ds =
            light_runtime_bind_q8kv_sequence(&m->runtime, e->sequence[sequence].request_id, e->sequence[sequence].kv_base_token, e->sequence[sequence].kv_capacity_tokens, &debug_kv);
        if (ds != LIGHT_OK)
          return ds;
        std::vector<uint16_t> host((uint64_t)e->context[sequence] * 256u);
        if (hipMemcpy(host.data(), debug_kv.address,
                      host.size() * sizeof(uint16_t),
                      hipMemcpyDeviceToHost) != hipSuccess)
          return LIGHT_ERR_IO;
        uint64_t bad = 0;
        for (uint16_t bits : host)
          bad += ((bits & 0x7c00u) == 0x7c00u && (bits & 0x03ffu));
        std::fprintf(
            stderr,
            "light_attention_trace stage=%s layer3-cache-head0-nan=%llu\n",
            stage, (unsigned long long)bad);
        return LIGHT_OK;
      };
      s = trace_cache_after("after-output-norm");
      if (s != LIGHT_OK)
        return s;
      float *gpu_logits = work;
      s = measured(LIGHT_EXEC_PROFILE_OUTPUT, 2u, [&] {
        unsigned char *packed = (unsigned char *)m->runtime.plan
                                    .region[LIGHT_RUNTIME_REGION_PROJECTION]
                                    .address +
                                kHalfScratch;
        light_status ps = light_q8_1_ds4_pack(packed, nrm, 1u, 5120u, nullptr);
        if (ps != LIGHT_OK)
          return ps;
        return light_q6k_q8_matvec_launch(gpu_logits, packed, ow, 248320u,
                                          5120u, nullptr);
      });
      if (s != LIGHT_OK)
        return s;
      s = trace_cache_after("after-output-projection");
      if (s != LIGHT_OK)
        return s;
      if (hipMemcpyAsync(host_logits, gpu_logits, 248320u * sizeof(float),
                         hipMemcpyDeviceToHost,
                         (hipStream_t)light_stream_resolve(nullptr)) !=
          hipSuccess)
        return LIGHT_ERR_IO;
    }
  }
  if (input_positions)
    e->position[sequence] = next_position;
  return hipStreamSynchronize((hipStream_t)light_stream_resolve(nullptr)) ==
                 hipSuccess
             ? LIGHT_OK
             : LIGHT_ERR_IO;
}
static light_status forward_projected_block(light_executor *e,
    uint32_t sequence, const uint32_t *tokens, uint32_t count,
    const light_executor_block_output *output) {
  struct projection_scope {
    bool previous = verify_projection;
    light_executor *previous_executor = active_executor;
    projection_scope() { verify_projection = true; }
    ~projection_scope() {
      verify_projection = previous;
      active_executor = previous_executor;
    }
  } scope;
  return forward_row(e, sequence, tokens, count, nullptr, 0u,
                      nullptr, nullptr, nullptr, 0u, output);
}
extern "C" light_status light_executor_forward_block(light_executor *e,
    uint32_t sequence, const uint32_t *tokens, uint32_t count,
    const light_executor_block_output *output) {
  if (!output || !output->device_logits || !count ||
      count > LIGHT_EXECUTOR_VERIFY_MAX_ROWS || output->capacity_rows < count ||
      output->first_logit_row > count ||
      output->capacity_rows > LIGHT_EXECUTOR_VERIFY_MAX_ROWS)
    return LIGHT_ERR_ARGUMENT;
  return forward_projected_block(e, sequence, tokens, count, output);
}
extern "C" int light_executor_can_prefill_256(void) {
  if (!single_block_mmq()) return 0;
  for (const char *option : {"LIGHT_DISABLE_WIDE_PREFILL", "LIGHT_DISABLE_PREFILL_LOGIT_TRIM",
       "LIGHT_DISABLE_LLAMA_MMQ", "LIGHT_DISABLE_BATCH_MMQ", "LIGHT_LLAMA_MMQ_DUAL",
       "LIGHT_LLAMA_MMQ_SKIP_TYPE", "LIGHT_LLAMA_MMQ_MAX", "LIGHT_LLAMA_MMQ_ROLE",
       "LIGHT_LLAMA_MMQ_ONLY_LAYER", "LIGHT_BATCH_MMQ_MAX", "LIGHT_BATCH_MMQ_ROLE"})
    if (environment_requested(option)) return 0;
  return 1;
}
extern "C" light_status light_executor_prefill_256(light_executor *e,
    const uint32_t *tokens, float *device_features) {
  if (!light_executor_can_prefill_256()) return LIGHT_ERR_UNSUPPORTED;
  const light_executor_block_output output{nullptr, device_features, 256u, 256u};
  return forward_projected_block(e, 0, tokens, 256u, &output);
}
extern "C" light_status light_speculative_create(light_speculative **out,
                                                  uint32_t maximum_rows) {
  if (!out || !maximum_rows || maximum_rows > LIGHT_EXECUTOR_VERIFY_MAX_ROWS)
    return LIGHT_ERR_ARGUMENT;
  *out = nullptr;
  auto *context = new (std::nothrow) light_speculative;
  if (!context) return LIGHT_ERR_NOMEM;
  const uint64_t state_bytes = kConvStateBytes;
  const uint64_t journal_bytes = 48ull * maximum_rows * LIGHT_SPEC_FACTOR_WIDTH * sizeof(float);
  const uint64_t logits_bytes = (uint64_t)maximum_rows * 248320u * sizeof(float);
  const uint64_t feature_bytes = 5ull * maximum_rows * 5120u * sizeof(float);
  context->bytes = state_bytes + journal_bytes + logits_bytes + feature_bytes;
  if (hipMalloc(&context->allocation, context->bytes) != hipSuccess) {
    delete context;
    return LIGHT_ERR_NOMEM;
  }
  auto *base = (unsigned char *)context->allocation;
  context->maximum_rows = maximum_rows;
  context->short_conv = (float *)base;
  context->journal = (float *)(base + state_bytes);
  context->output.device_logits = (float *)(base + state_bytes + journal_bytes);
  context->output.device_features = (float *)(base + state_bytes + journal_bytes + logits_bytes);
  context->output.capacity_rows = maximum_rows;
  *out = context;
  return LIGHT_OK;
}
extern "C" void light_speculative_free(light_speculative *context) {
  if (!context) return;
  (void)hipFree(context->allocation);
  delete context;
}
extern "C" uint64_t light_speculative_bytes(const light_speculative *context) {
  return context ? context->bytes : 0u;
}
extern "C" light_status light_speculative_verify(light_speculative *context,
    light_executor *executor, uint32_t sequence, const uint32_t *tokens,
    uint32_t count, const light_executor_block_output **output) {
  if (!context || context->owner || active_speculation || !output ||
      !executor_ready(executor) || sequence >= executor->batch || !tokens ||
      !count || count > context->maximum_rows || !executor->context[sequence])
    return LIGHT_ERR_ARGUMENT;
  *output = nullptr;
  light_runtime_row_state_slice state{};
  light_status status = light_runtime_bind_row_state(&executor->model->runtime,
      executor->sequence[sequence].recurrent_slot, &state);
  if (status != LIGHT_OK) return status;
  if (state.bytes != 48u * kDeltaLayerStateBytes) return LIGHT_ERR_FORMAT;
  context->before = *executor;
  context->working = *executor;
  context->sequence = sequence;
  auto stream = (hipStream_t)light_stream_resolve(nullptr);
  {
    struct speculation_scope {
      explicit speculation_scope(light_speculative *value) { active_speculation = value; }
      ~speculation_scope() { active_speculation = nullptr; }
    } scope(context);
    status = light_executor_forward_block(&context->working, sequence, tokens,
                                          count, &context->output);
  }
  if (status != LIGHT_OK) {
    (void)hipStreamSynchronize(stream);
    return status;
  }
  context->owner = executor;
  context->rows = count;
  *output = &context->output;
  return LIGHT_OK;
}
extern "C" light_status light_speculative_abort(light_speculative *context) {
  if (!context || !context->owner) return LIGHT_ERR_ARGUMENT;
  context->owner = nullptr;
  context->rows = 0u;
  return LIGHT_OK;
}
extern "C" light_status light_speculative_verify_pair(
    light_speculative *const contexts[2], light_executor *e,
    const uint32_t sequences[2], const uint32_t *const tokens[2],
    const uint32_t counts[2], const light_executor_block_output *outputs[2]) {
  return light_speculative_verify_group(2, contexts, e, sequences, tokens, counts, outputs);
}
extern "C" light_status light_speculative_verify_group(uint32_t n, 
    light_speculative *const contexts[], light_executor *e,
    const uint32_t sequences[], const uint32_t *const tokens[],
    const uint32_t counts[], const light_executor_block_output *outputs[]) {
  if (!contexts || !sequences || !tokens || !counts || !outputs ||
      !executor_ready(e) || active_speculation || n < 2 || n > 3) return LIGHT_ERR_ARGUMENT;
  uint64_t total = 0;
  bool short_tail = false;
  for (uint32_t i = 0; i < n; ++i) {
    outputs[i] = nullptr;
    total += counts[i];
    short_tail |= counts[i] <= 2;
  }
  const bool wide_pair = n == 2 && counts[0] == 64 && counts[1] == 64 &&
                         light_executor_can_prefill_256();
  if (total > LIGHT_EXECUTOR_VERIFY_MAX_ROWS && !wide_pair) return LIGHT_ERR_ARGUMENT;
  for (uint32_t i = 0; i < n; ++i) {
    if (!contexts[i] || contexts[i]->owner || !tokens[i] || !counts[i] ||
        counts[i] > contexts[i]->maximum_rows || sequences[i] >= e->batch)
      return LIGHT_ERR_ARGUMENT;
    const uint32_t seq = sequences[i];
    if (!e->sequence[seq].active || !e->context[seq] ||
        (uint64_t)e->context[seq] + counts[i] > e->sequence[seq].kv_capacity_tokens ||
        !sequence_fits_pool(e, seq, light_runtime_kv_capacity_tokens(&e->model->runtime)))
      return LIGHT_ERR_ARGUMENT;
  }
  for (uint32_t i = 0; i < n; ++i) {
    const auto &a = e->sequence[sequences[i]];
    for (uint32_t j = 0; j < i; ++j) {
      const auto &b = e->sequence[sequences[j]];
      if (contexts[i] == contexts[j] || a.recurrent_slot == b.recurrent_slot ||
          ((uint64_t)a.kv_base_token < (uint64_t)b.kv_base_token + b.kv_capacity_tokens - b.shared_tokens &&
           (uint64_t)b.kv_base_token < (uint64_t)a.kv_base_token + a.kv_capacity_tokens - a.shared_tokens))
        return LIGHT_ERR_ARGUMENT;
    }
  }
  if (short_tail) {
    for (uint32_t i = 0; i < n; ++i) {
      auto s = light_speculative_verify(contexts[i], e, sequences[i], tokens[i], counts[i], &outputs[i]);
      if (s == LIGHT_OK) continue;
      while (i) { --i; light_speculative_abort(contexts[i]); outputs[i] = nullptr; }
      return s;
    }
    return LIGHT_OK;
  }
  const uint32_t rows = (uint32_t)total;
  light_executor working = *e;
  struct scope_type {
    bool previous = verify_projection;
    light_executor *previous_executor = active_executor;
    explicit scope_type(light_executor *working) {
      verify_projection = true; active_executor = working;
    }
    ~scope_type() { verify_projection = previous; active_executor = previous_executor; }
  } scope(&working);
  const auto stream = (hipStream_t)light_stream_resolve(nullptr);
  auto execute = [&]() -> light_status {
    for (uint32_t i = 0; i < n; ++i) {
      auto *c = contexts[i];
      light_runtime_row_state_slice state{};
      light_status s = light_runtime_bind_row_state(&e->model->runtime,
          e->sequence[sequences[i]].recurrent_slot, &state);
      if (s != LIGHT_OK) return s;
      if (state.bytes != 48u * kDeltaLayerStateBytes) return LIGHT_ERR_FORMAT;
      c->before = *e; c->working = *e; c->sequence = sequences[i];
    }
    auto *m = e->model;
    float *res = (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PING].address;
    float *nrm = (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PONG].address;
    float *work = (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION].address;
    auto *profile = (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROFILE].address;
    const unsigned char flags[2] = {0, 1};
    if (hipMemcpyAsync(profile + 4096, flags, 2, hipMemcpyHostToDevice, stream) != hipSuccess)
      return LIGHT_ERR_IO;
    std::vector<uint32_t> input;
    block_lane lanes[3]{};
    for (uint32_t i = 0; i < n; ++i) {
      lanes[i] = {sequences[i], (uint32_t)input.size(), counts[i], contexts[i]};
      input.insert(input.end(), tokens[i], tokens[i] + counts[i]);
    }
    light_status s = embedding(m, res, input.data(), rows);
    if (s != LIGHT_OK) return s;
    uint32_t delta = 0, attention = 0;
    for (uint32_t layer = 0; layer < 64; ++layer) {
      const auto &block = m->plan.block[layer];
      s = norm(m, block, LIGHT_GGUF_ROLE_ATTN_NORM, nrm, res, rows, 5120u);
      if (s != LIGHT_OK) return s;
      s = block.kind == LIGHT_MODEL_BLOCK_DELTANET
          ? run_delta(&working, sequences[0], layer, delta++, res, nrm, work, rows, 0, lanes, n)
          : run_attention(&working, sequences[0], layer, attention++, res, nrm, work, rows, nullptr, lanes, n);
      if (s != LIGHT_OK) return s;
      s = block_tail(m, block, res, nrm, work, rows);
      if (s != LIGHT_OK) return s;
      constexpr uint32_t taps[5] = {5,19,33,47,61};
      for (uint32_t tap = 0; tap < 5; ++tap) {
        if (layer != taps[tap]) continue;
        for (uint32_t lane = 0; lane < n; ++lane) {
          auto &out = contexts[lane]->output;
          if (hipMemcpyAsync(out.device_features + (uint64_t)tap * out.capacity_rows * 5120u,
              res + (uint64_t)lanes[lane].first * 5120u,
              (uint64_t)counts[lane] * 5120u * sizeof(float), hipMemcpyDeviceToDevice, stream) != hipSuccess)
            return LIGHT_ERR_IO;
        }
      }
    }
    if (wide_pair || rows > contexts[0]->maximum_rows) {
      for (uint32_t i = 0; i < n; ++i) {
        const auto &lane = lanes[i];
        s = block_output_head(m, res + uint64_t(lane.first) * 5120u, nrm, work,
                              lane.rows, lane.spec->output.device_logits);
        if (s != LIGHT_OK) return s;
      }
    } else {
      s = block_output_head(m, res, nrm, work, rows, contexts[0]->output.device_logits);
      if (s != LIGHT_OK) return s;
      for (uint32_t i = 1; i < n; ++i)
        if (hipMemcpyAsync(contexts[i]->output.device_logits,
            contexts[0]->output.device_logits + (uint64_t)lanes[i].first * 248320u,
            (uint64_t)counts[i] * 248320u * sizeof(float), hipMemcpyDeviceToDevice, stream) != hipSuccess)
          return LIGHT_ERR_IO;
    }
    // input and flags must remain alive until their asynchronous copies complete.
    return hipStreamSynchronize(stream) == hipSuccess ? LIGHT_OK : LIGHT_ERR_IO;
  };
  const light_status result = execute();
  if (result != LIGHT_OK) { (void)hipStreamSynchronize(stream); return result; }
  for (uint32_t i = 0; i < n; ++i) {
    auto *c = contexts[i];
    c->working.profile = working.profile;
    c->working.prefill_logical_rows = c->working.prefill_physical_rows = counts[i];
    c->owner = e; c->rows = counts[i]; outputs[i] = &c->output;
  }
  return LIGHT_OK;
}
extern "C" light_status light_speculative_commit(light_speculative *context,
                                                  uint32_t input_count) {
  if (!context || !context->owner || input_count > context->rows)
    return LIGHT_ERR_ARGUMENT;
  light_executor *executor = context->owner;
  const light_executor &before = context->before;
  const uint32_t index = context->sequence;
  const auto &current = executor->sequence[index];
  const auto &old = before.sequence[index];
  if (!executor_ready(executor) || executor->model != before.model ||
      executor->batch != before.batch || executor->active_mask != before.active_mask ||
      executor->context[index] != before.context[index] ||
      executor->position[index] != before.position[index] ||
      current.request_id != old.request_id || current.kv_base_token != old.kv_base_token ||
      current.kv_capacity_tokens != old.kv_capacity_tokens ||
      current.shared_base != old.shared_base || current.shared_tokens != old.shared_tokens ||
      current.recurrent_slot != old.recurrent_slot || current.active != old.active)
    return LIGHT_ERR_ARGUMENT;
  light_runtime_row_state_slice state{};
  light_status status = light_runtime_bind_row_state(&executor->model->runtime,
      current.recurrent_slot, &state);
  if (status != LIGHT_OK) return status;
  status = light_speculative_commit_state((float *)state.address, context->journal,
      context->maximum_rows, input_count, nullptr);
  const hipError_t synchronized = hipStreamSynchronize(
      (hipStream_t)light_stream_resolve(nullptr));
  // A failed device write is fatal to this request; do not retry a partial commit.
  context->owner = nullptr;
  context->rows = 0u;
  if (status != LIGHT_OK || synchronized != hipSuccess) return LIGHT_ERR_IO;
  executor->context[index] += input_count;
  executor->position[index] += input_count;
  executor->prefill_logical_rows = context->working.prefill_logical_rows;
  executor->prefill_physical_rows = context->working.prefill_physical_rows;
  executor->profile = context->working.profile;
  return LIGHT_OK;
}
extern "C" light_status light_executor_forward(light_executor *e,
                                               const uint32_t *tokens,
                                               uint32_t count,
                                               float *host_logits,
                                               uint32_t logits_count) {
  if (!executor_ready(e) || e->batch != 1u)
    return LIGHT_ERR_ARGUMENT;
  const bool trace_mmq_events = environment_requested("LIGHT_TRACE_MMQ_EVENTS");
  if (trace_mmq_events)
    mmq_trace_reset();
  if (environment_requested("LIGHT_TEST_GRAPH")) {
    hipStream_t stream = nullptr;
    hipGraph_t graph = nullptr;
    if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess)
      return LIGHT_ERR_IO;
    light_stream_set(stream);
    const hipError_t begin_status =
        hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal);
    const light_status captured =
        begin_status == hipSuccess
            ? forward_row(e, 0u, tokens, count, host_logits, logits_count)
            : LIGHT_ERR_IO;
    const hipError_t end_status = begin_status == hipSuccess
                                      ? hipStreamEndCapture(stream, &graph)
                                      : begin_status;
    hipGraphExec_t executable = nullptr;
    size_t graph_nodes = 0;
    if (graph)
      (void)hipGraphGetNodes(graph, nullptr, &graph_nodes);
    std::vector<hipGraphNode_t> node_list(graph_nodes);
    if (graph_nodes)
      (void)hipGraphGetNodes(graph, node_list.data(), &graph_nodes);
    size_t node_types[16] = {};
    for (hipGraphNode_t node : node_list) {
      hipGraphNodeType type;
      if (hipGraphNodeGetType(node, &type) == hipSuccess &&
          (unsigned)type < 16u)
        node_types[(unsigned)type]++;
    }
    hipEvent_t gb = nullptr, ge = nullptr;
    hipError_t instantiate_status =
        graph ? hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0)
              : end_status;
    if (instantiate_status == hipSuccess)
      instantiate_status = hipGraphUpload(executable, stream);
    if (instantiate_status == hipSuccess &&
        (hipEventCreate(&gb) != hipSuccess ||
         hipEventCreate(&ge) != hipSuccess ||
         hipEventRecord(gb, stream) != hipSuccess ||
         hipGraphLaunch(executable, stream) != hipSuccess ||
         hipEventRecord(ge, stream) != hipSuccess ||
         hipDeviceSynchronize() != hipSuccess))
      instantiate_status = hipErrorUnknown;
    float graph_ms = 0.0f;
    if (instantiate_status == hipSuccess)
      (void)hipEventElapsedTime(&graph_ms, gb, ge);
    std::fprintf(
        stderr, "light_graph_test begin=%d captured=%d end=%d graph=%p\n",
        (int)begin_status, (int)captured, (int)end_status, (void *)graph);
    std::fprintf(stderr,
                 "light_graph_test instantiate=%d nodes=%zu launch_ms=%.3f\n",
                 (int)instantiate_status, graph_nodes, graph_ms);
    std::fprintf(stderr,
                 "light_graph_test types kernel=%zu memcpy=%zu empty=%zu\n",
                 node_types[(unsigned)hipGraphNodeTypeKernel],
                 node_types[(unsigned)hipGraphNodeTypeMemcpy],
                 node_types[(unsigned)hipGraphNodeTypeEmpty]);
    if (gb)
      (void)hipEventDestroy(gb);
    if (ge)
      (void)hipEventDestroy(ge);
    if (executable)
      (void)hipGraphExecDestroy(executable);
    if (graph)
      (void)hipGraphDestroy(graph);
    light_stream_set(nullptr);
    (void)hipStreamDestroy(stream);
    return instantiate_status == hipSuccess ? captured : LIGHT_ERR_IO;
  }
  if (!environment_requested("LIGHT_TRACE_TOTAL_GPU")) {
    const light_status status =
        forward_row(e, 0u, tokens, count, host_logits, logits_count);
    if (trace_mmq_events)
      mmq_trace_report();
    return status;
  }
  hipEvent_t begin = nullptr, end = nullptr;
  if (hipEventCreate(&begin) != hipSuccess ||
      hipEventCreate(&end) != hipSuccess || hipEventRecord(begin) != hipSuccess)
    return LIGHT_ERR_IO;
  const light_status status =
      forward_row(e, 0u, tokens, count, host_logits, logits_count);
  float ms = 0.0f;
  if (hipEventRecord(end) != hipSuccess ||
      hipEventSynchronize(end) != hipSuccess ||
      hipEventElapsedTime(&ms, begin, end) != hipSuccess)
    return LIGHT_ERR_IO;
  (void)hipEventDestroy(begin);
  (void)hipEventDestroy(end);
  std::fprintf(stderr, "light_total_gpu_ms=%.3f rows=%u\n", ms, count);
  return status;
}

extern "C" light_status light_executor_forward_diagnostic(
    light_executor *e, const uint32_t *tokens, uint32_t count,
    float *host_logits, uint32_t logits_count) {
  if (finite_diagnostic)
    return LIGHT_ERR_STATE;
  finite_diagnostic = true;
  finite_diagnostic_found = false;
  const light_status status = light_executor_forward(
      e, tokens, count, host_logits, logits_count);
  if (status == LIGHT_OK && !finite_diagnostic_found) {
    uint32_t bad = logits_count;
    float maximum = 0.0f;
    for (uint32_t i = 0; i < logits_count; ++i) {
      if (!std::isfinite(host_logits[i])) {
        bad = i;
        break;
      }
      maximum = std::fmax(maximum, std::fabs(host_logits[i]));
    }
    std::fprintf(stderr,
                 "light_diagnostic_logits count=%u max=%g bad=%u\n",
                 logits_count, maximum, bad);
    if (bad != logits_count)
      std::fprintf(stderr,
                   "light_nonfinite_first stage=output logits_index=%u\n",
                   bad);
  }
  finite_diagnostic = false;
  return status;
}

extern "C" light_status light_executor_forward_reference(
    light_executor *e, const uint32_t *tokens, uint32_t count,
    float *host_logits, uint32_t logits_count) {
  if (reference_prefill)
    return LIGHT_ERR_STATE;
  reference_prefill = true;
  const light_status status = light_executor_forward(
      e, tokens, count, host_logits, logits_count);
  reference_prefill = false;
  return status;
}

extern "C" light_status light_executor_forward_mixed(
    light_executor *e, const uint32_t *tokens, const float *embeddings,
    const uint8_t *embedding_mask, const uint32_t *positions, uint32_t count,
    uint32_t next_position, float *host_logits, uint32_t logits_count) {
  if (!executor_ready(e) || e->batch != 1u || !tokens || !embeddings || !embedding_mask ||
      !positions || !count || !next_position)
    return LIGHT_ERR_ARGUMENT;
  bool has_embedding = false;
  for (uint32_t i = 0; i < count; ++i)
    has_embedding = has_embedding || embedding_mask[i] != 0u;
  if (!has_embedding)
    return LIGHT_ERR_ARGUMENT;
  return forward_row(e, 0u, tokens, count, host_logits, logits_count,
                     embeddings, embedding_mask, positions, next_position);
}

static light_status forward_batch_decode(light_executor *e,
                                         const uint32_t *tokens,
                                         float *host_logits, const float **device_logits) {
  light_native_model *m = e->model;
  active_executor = e;
  float *res =
            (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PING]
                .address,
        *nrm =
            (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_RESIDUAL_PONG]
                .address,
        *work = (float *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROJECTION]
                    .address;
  unsigned char *profile =
      (unsigned char *)m->runtime.plan.region[LIGHT_RUNTIME_REGION_PROFILE]
          .address;
  unsigned char flags[2] = {0, 1};
  if (hipMemcpy(profile + 4096, flags, 2, hipMemcpyHostToDevice) != hipSuccess)
    return LIGHT_ERR_IO;
  uint32_t metadata[32]{};
  for (uint32_t row = 0; row < e->batch; ++row) {
    metadata[row] = e->sequence[row].kv_base_token;
    metadata[8u + row] = e->sequence[row].kv_capacity_tokens;
    metadata[16u + row] = e->context[row];
    metadata[24u + row] = e->position[row];
  }
  if (hipMemcpyAsync(profile + 8704u, metadata, sizeof(metadata),
                     hipMemcpyHostToDevice,
                     (hipStream_t)light_stream_resolve(nullptr)) != hipSuccess)
    return LIGHT_ERR_IO;
  light_status s = measured(LIGHT_EXEC_PROFILE_EMBED, 1u, [&] {
    return embedding(m, res, tokens, e->batch);
  });
  if (s != LIGHT_OK)
    return s;
  uint32_t delta = 0, attn = 0;
  for (uint32_t layer = 0; layer < 64u; ++layer) {
    const light_model_block &b = m->plan.block[layer];
    s = norm(m, b, LIGHT_GGUF_ROLE_ATTN_NORM, nrm, res, e->batch, 5120u);
    if (s != LIGHT_OK)
      return s;
    if (b.kind == LIGHT_MODEL_BLOCK_DELTANET)
      s = run_delta_batch_decode(e, layer, delta++, res, nrm, work);
    else
      s = run_attention_batch_decode(e, layer, attn++, res, nrm, work);
    if (s != LIGHT_OK)
      return s;
    s = block_tail(m, b, res, nrm, work, e->batch);
    if (s != LIGHT_OK)
      return s;
  }
  int32_t ni = m->plan.global_index[LIGHT_GGUF_ROLE_OUTPUT_NORM],
          oi = m->plan.global_index[LIGHT_GGUF_ROLE_OUTPUT];
  if (ni < 0 || oi < 0)
    return LIGHT_ERR_FORMAT;
  const light_gguf_tensor &nt = m->inventory.tensors[ni],
                          &ot = m->inventory.tensors[oi];
  const void *nw = light_native_tensor_device(m, (uint32_t)ni),
             *ow = light_native_tensor_device(m, (uint32_t)oi);
  if (!nw || !ow || nt.ggml_type || nt.dims[0] != 5120u || ot.n_dims != 2u ||
      ot.dims[0] != 5120u || ot.dims[1] != 248320u)
    return LIGHT_ERR_FORMAT;
  s = measured(LIGHT_EXEC_PROFILE_NORM, 1u, [&] {
    return light_rmsnorm_f32(nrm, res, (const float *)nw, e->batch, 5120u,
                             m->inventory.rms_epsilon, nullptr);
  });
  if (s != LIGHT_OK)
    return s;
  s = measured(LIGHT_EXEC_PROFILE_OUTPUT, 7u, [&] {
    unsigned char *base = (unsigned char *)work;
    unsigned char *packed = base + kQ8Scratch;
    float *residual_input = (float *)(base + 96ull * 1024ull * 1024ull);
    unsigned char *packed_residual = base + 100ull * 1024ull * 1024ull;
    float *residual_output = (float *)(base + 76ull * 1024ull * 1024ull);
    light_mmq_context *context = llama_mmq_context();
    const light_mmq_type type = llama_mmq_type(ot.ggml_type);
    const light_mmq_matrix matrix = {ow, 5120, 248320,
                                     (int64_t)(ot.byte_size / 248320u)};
    if (!context) return LIGHT_ERR_IO;
    if ((e->batch == 4u || e->batch == 8u) && ot.ggml_type == 14u &&
        !environment_requested("LIGHT_DISABLE_FUSED_COMPENSATION"))
      return compensated_projection(context, type, matrix, nrm, work, base, e->batch);
    if (e->batch == 2u && ot.ggml_type == 14u &&
        !environment_requested("LIGHT_DISABLE_BATCH_OUTPUT_Q6K")) {
      if (!environment_requested("LIGHT_DISABLE_BATCH_OUTPUT_Q6K_SHARED")) {
        light_status ps = light_q8_1_ds4_pack(packed, nrm, 2u, 5120u, nullptr);
        if (ps != LIGHT_OK) return ps;
        return light_q6k_q8_matvec_rows2_launch(work, packed, ow, 248320u,
            5120u, light_stream_resolve(nullptr));
      }
      const size_t packed_row = (5120u / 128u) * 144u;
      for (uint32_t row = 0; row < e->batch; ++row) {
        if (light_q8_1_ds4_pack(
                packed + (uint64_t)row * packed_row,
                nrm + (uint64_t)row * 5120u, 1u, 5120u, nullptr) != LIGHT_OK)
          return LIGHT_ERR_IO;
        if (light_q6k_q8_matvec_launch(
                work + (uint64_t)row * 248320u,
                packed + (uint64_t)row * packed_row, ow, 248320u, 5120u,
                nullptr) != LIGHT_OK)
          return LIGHT_ERR_IO;
      }
      return LIGHT_OK;
    }
    if (light_mmq_pack_q8_1(type, nrm, packed, 5120u, e->batch, nullptr))
      return LIGHT_ERR_IO;
    light_status os = light_q8_d4_residual_f32(residual_input, nrm, packed,
                                               e->batch, 5120u, nullptr);
    if (os == LIGHT_OK &&
        light_mmq_pack_q8_1(type, residual_input, packed_residual, 5120u,
                            e->batch, nullptr) != 0)
      os = LIGHT_ERR_IO;
    if (os == LIGHT_OK &&
        light_mmq_launch_packed(context, type, &matrix, packed, work, e->batch,
                                nullptr) != 0)
      os = LIGHT_ERR_IO;
    if (os == LIGHT_OK &&
        light_mmq_launch_packed(context, type, &matrix, packed_residual,
                                residual_output, e->batch, nullptr) != 0)
      os = LIGHT_ERR_IO;
    if (os == LIGHT_OK)
      os = light_add_f32(work, work, residual_output,
                         (uint64_t)e->batch * 248320u, nullptr);
    return os;
  });
  if (s != LIGHT_OK)
    return s;
  for (uint32_t sequence = 0; sequence < e->batch; ++sequence) {
    if (!(e->active_mask & (1u << sequence)))
      continue;
    if (host_logits && hipMemcpyAsync(host_logits + (uint64_t)sequence * 248320u,
                       work + (uint64_t)sequence * 248320u,
                       248320u * sizeof(float), hipMemcpyDeviceToHost,
                       (hipStream_t)light_stream_resolve(nullptr)) !=
        hipSuccess)
      return LIGHT_ERR_IO;
    ++e->context[sequence];
    ++e->position[sequence];
  }
  if (hipStreamSynchronize((hipStream_t)light_stream_resolve(nullptr)) !=
      hipSuccess)
    return LIGHT_ERR_IO;
  if (device_logits) *device_logits = work;
  return LIGHT_OK;
}

static light_status forward_batch(light_executor *e, const uint32_t *tokens,
    uint32_t count, float *host_logits, uint64_t logits_count, const float **device_logits) {
  if (!executor_ready(e) || !tokens || !count ||
      (!device_logits && (!host_logits || logits_count < (uint64_t)e->batch * 248320u)))
    return LIGHT_ERR_ARGUMENT;
  const uint32_t pool_capacity = light_runtime_kv_capacity_tokens(&e->model->runtime);
  for (uint32_t sequence = 0; sequence < e->batch; ++sequence)
    if ((e->active_mask & (1u << sequence)) &&
        (!sequence_fits_pool(e, sequence, pool_capacity) ||
         (uint64_t)e->context[sequence] + count > e->sequence[sequence].kv_capacity_tokens))
      return LIGHT_ERR_STATE;
  if (count == 1u && e->batch > 1u) {
    bool all_started = true;
    for (uint32_t sequence = 0; sequence < e->batch; ++sequence) {
      if ((e->active_mask & (1u << sequence)) &&
          e->context[sequence] >= e->sequence[sequence].kv_capacity_tokens)
        return LIGHT_ERR_STATE;
      all_started = all_started && (!(e->active_mask & (1u << sequence)) ||
                                    e->context[sequence] != 0u);
    }
    if (all_started) {
      const light_status batch_status =
          forward_batch_decode(e, tokens, host_logits, device_logits);
      if (batch_status != LIGHT_OK && e->batch == 2u)
        std::fprintf(stderr,
                     "light_batch_decode_failed batch=2 status=%s\n",
                     light_status_string(batch_status));
      return batch_status;
    }
  }
  if (device_logits) return LIGHT_ERR_ARGUMENT;
  for (uint32_t sequence = 0; sequence < e->batch; ++sequence) {
    if (!(e->active_mask & (1u << sequence)))
      continue;
    light_status s =
        forward_row(e, sequence, tokens + (uint64_t)sequence * count, count,
                    host_logits + (uint64_t)sequence * 248320u, 248320u);
    if (s != LIGHT_OK)
      return s;
  }
  return LIGHT_OK;
}
extern "C" light_status light_executor_forward_batch(light_executor *e, const uint32_t *tokens,
    uint32_t count, float *host_logits, uint64_t logits_count) {
  return forward_batch(e, tokens, count, host_logits, logits_count, nullptr);
}
extern "C" light_status light_executor_decode_device(light_executor *e, const uint32_t *tokens,
    const float **device_logits) {
  if (!device_logits) return LIGHT_ERR_ARGUMENT;
  *device_logits = nullptr;
  return forward_batch(e, tokens, 1, nullptr, 0, device_logits);
}
