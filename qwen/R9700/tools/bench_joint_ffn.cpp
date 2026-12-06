// Capture-backed FFN experiment. No synthetic inputs and no executor changes here.
// Usage: bench_joint_ffn MODEL.gguf CAPTURES.json
// Capture format: light_joint_ffn_capture_v1 (contract agreed with capture tool).
// Each entry supplies layer, C=4/8, B=4/8, fixtures[C], projection_passes
// {gate,up,down}=1/2, and normalized_f32/residual_f32/reference_tail_f32 paths.
// Files contain exactly C*B*5120 native little-endian FP32 values, sequence-major.
// Requires coordinated exclusive GPU access. Writes JSONL, never a server claim.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "light_executor.h"
#include "light_llama_mmq.h"
#include "light_model_ops.h"
#include "light_native.h"
#include "light_stream.h"
#include <hip/hip_runtime.h>
#include <json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
constexpr uint32_t hidden = 5120u, intermediate = 17408u;
constexpr unsigned trials = 5u;

void require(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}
void check(light_status s, const char *where) {
  if (s != LIGHT_OK) throw std::runtime_error(std::string(where) + ": " + light_status_string(s));
}
void hip_check(hipError_t s, const char *where) {
  if (s != hipSuccess) throw std::runtime_error(std::string(where) + ": " + hipGetErrorString(s));
}
void mmq_check(int s, const char *where) {
  if (s != 0) throw std::runtime_error(std::string(where) + ": MMQ status " + std::to_string(s));
}
hipStream_t stream() { return static_cast<hipStream_t>(light_stream_resolve(nullptr)); }
void sync() { hip_check(hipStreamSynchronize(stream()), "synchronize"); }
void emit(json value) { std::cout << value.dump() << std::endl; }

struct Device {
  void *pointer = nullptr;
  size_t bytes;
  explicit Device(size_t size) : bytes(size) {
    require(size > 0, "zero device allocation");
    hip_check(hipMalloc(&pointer, size), "allocate bounded benchmark buffer");
  }
  ~Device() { if (pointer) (void)hipFree(pointer); }
  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;
  float *f() { return static_cast<float *>(pointer); }
};
struct Model {
  light_native_model value{};
  Model() { light_native_model_init(&value); }
  ~Model() { light_native_model_free(&value); }
  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;
};
struct Mmq {
  light_mmq_context *value = light_mmq_context_create();
  Mmq() { require(value != nullptr, "MMQ device contract unavailable"); }
  ~Mmq() { light_mmq_context_destroy(value); }
  Mmq(const Mmq &) = delete;
  Mmq &operator=(const Mmq &) = delete;
};

std::vector<float> read_floats(const std::filesystem::path &path, size_t elements) {
  require(elements <= 64ull * intermediate, "capture element count exceeds bound");
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  require(input.good(), "cannot open capture: " + path.string());
  const size_t bytes = elements * sizeof(float);
  require(input.tellg() == static_cast<std::streamoff>(bytes), "capture size mismatch: " + path.string());
  std::vector<float> values(elements);
  input.seekg(0);
  input.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(bytes));
  require(input.good(), "cannot read capture: " + path.string());
  for (float value : values) require(std::isfinite(value), "capture contains nonfinite values");
  return values;
}
void upload(Device &buffer, const std::vector<float> &values) {
  require(buffer.bytes >= values.size() * sizeof(float), "upload exceeds buffer");
  hip_check(hipMemcpy(buffer.pointer, values.data(), values.size() * sizeof(float),
                      hipMemcpyHostToDevice), "upload capture");
}
std::vector<float> download(Device &buffer, size_t elements) {
  require(buffer.bytes >= elements * sizeof(float), "download exceeds buffer");
  sync();
  std::vector<float> values(elements);
  hip_check(hipMemcpy(values.data(), buffer.pointer, elements * sizeof(float),
                      hipMemcpyDeviceToHost), "download result");
  return values;
}

json statistics(const std::vector<float> &reference, const std::vector<float> &candidate,
                uint32_t columns) {
  require(reference.size() == candidate.size() && columns && reference.size() % columns == 0,
          "statistics shape mismatch");
  uint64_t bit_matches = 0, bad_reference = 0, bad_candidate = 0, argmax_matches = 0;
  double maximum = 0, total = 0, squared = 0, relative = 0;
  for (size_t i = 0; i < reference.size(); ++i) {
    bad_reference += !std::isfinite(reference[i]);
    bad_candidate += !std::isfinite(candidate[i]);
    bit_matches += std::memcmp(&reference[i], &candidate[i], sizeof(float)) == 0;
    if (!std::isfinite(reference[i]) || !std::isfinite(candidate[i])) continue;
    const double delta = std::fabs(static_cast<double>(reference[i]) - candidate[i]);
    maximum = std::max(maximum, delta);
    relative = std::max(relative, delta / std::max(1e-6, std::fabs(static_cast<double>(reference[i]))));
    total += delta;
    squared += delta * delta;
  }
  const bool finite = bad_reference == 0 && bad_candidate == 0;
  if (finite)
    for (size_t row = 0; row < reference.size(); row += columns) {
      const auto a = std::max_element(reference.begin() + row, reference.begin() + row + columns);
      const auto b = std::max_element(candidate.begin() + row, candidate.begin() + row + columns);
      argmax_matches += a - (reference.begin() + row) == b - (candidate.begin() + row);
    }
  return {{"elements", reference.size()}, {"rows", reference.size() / columns},
          {"columns", columns}, {"reference_nonfinite", bad_reference},
          {"candidate_nonfinite", bad_candidate}, {"all_finite", finite},
          {"bitwise_equal_elements", bit_matches}, {"bitwise_equal", bit_matches == reference.size()},
          {"max_abs", finite ? json(maximum) : json(nullptr)},
          {"mean_abs", finite ? json(total / reference.size()) : json(nullptr)},
          {"rmse", finite ? json(std::sqrt(squared / reference.size())) : json(nullptr)},
          {"max_relative_with_1e_minus_6_floor", finite ? json(relative) : json(nullptr)},
          {"row_argmax_matches", argmax_matches}};
}

struct Weight {
  light_mmq_matrix matrix{};
  light_mmq_type type;
  uint32_t n, k, passes;
};
Weight weight(light_native_model &m, uint32_t layer, light_gguf_role role,
              uint32_t n, uint32_t k, uint32_t passes) {
  const int32_t index = m.plan.block[layer].tensor_index[role];
  require(index >= 0 && static_cast<uint64_t>(index) < m.inventory.tensor_count, "missing FFN weight");
  const auto &t = m.inventory.tensors[index];
  require(t.n_dims == 2u && t.dims[0] == k && t.dims[1] == n, "FFN tensor shape mismatch");
  const uint32_t type = t.ggml_type;
  require(type == 8 || type == 11 || type == 12 || type == 13 || type == 14 || type == 20 || type == 23,
          "unsupported MMQ FFN type");
  require(passes == 1 || passes == 2, "projection_passes must be one or two");
  const void *device = light_native_tensor_device(&m, static_cast<uint32_t>(index));
  require(device != nullptr && t.byte_size % n == 0, "invalid FFN device tensor");
  return {{device, k, n, static_cast<int64_t>(t.byte_size / n)},
          static_cast<light_mmq_type>(type), n, k, passes};
}

struct Scratch {
  Device primary, second, combined, residual_input, second_output, combined_output;
  explicit Scratch(uint32_t rows)
      : primary(light_mmq_q8_1_bytes(intermediate, rows)),
        second(primary.bytes), combined(2u * primary.bytes),
        residual_input(static_cast<size_t>(rows) * intermediate * sizeof(float)),
        second_output(residual_input.bytes), combined_output(2u * residual_input.bytes) {}
  size_t bytes() const {
    return primary.bytes + second.bytes + combined.bytes + residual_input.bytes +
           second_output.bytes + combined_output.bytes;
  }
};

// combined_mode reproduces executor.cpp's compensated small-B path.
// Joint mode deliberately uses two separate MMQs and avoids interleave m>8.
void projection(Mmq &mmq, Scratch &s, const Weight &w, uint32_t rows,
                const float *input, float *output, bool combined_mode,
                bool primary_already_packed = false) {
  require(rows > 0 && rows <= 64 && (!combined_mode || rows <= 8), "projection rows out of bounds");
  require(light_mmq_q8_1_bytes(w.k, rows) <= s.primary.bytes &&
              static_cast<size_t>(rows) * w.k * sizeof(float) <= s.residual_input.bytes &&
              static_cast<size_t>(rows) * w.n * sizeof(float) <= s.second_output.bytes,
          "projection scratch too small");
  if (!primary_already_packed)
    mmq_check(light_mmq_pack_q8_1(w.type, input, s.primary.pointer, w.k, rows, nullptr), "pack primary");
  if (w.passes == 1) {
    mmq_check(light_mmq_launch_packed(mmq.value, w.type, &w.matrix, s.primary.pointer,
                                     output, rows, nullptr), "single-pass MMQ");
    return;
  }
  const bool ds4 = w.type == LIGHT_MMQ_Q4_K || w.type == LIGHT_MMQ_Q5_K;
  check(ds4 ? light_q8_residual_f32(s.residual_input.f(), input, s.primary.pointer, rows, w.k, nullptr)
            : light_q8_d4_residual_f32(s.residual_input.f(), input, s.primary.pointer, rows, w.k, nullptr),
        "reconstruct residual");
  mmq_check(light_mmq_pack_q8_1(w.type, s.residual_input.f(), s.second.pointer, w.k, rows, nullptr),
            "pack residual");
  if (ds4)
    check(light_q8_sum_correction(s.second.pointer, input, s.primary.pointer, rows, w.k, nullptr),
          "sum correction");
  if (combined_mode) {
    check(light_q8_interleave_rows(s.combined.pointer, s.primary.pointer, s.second.pointer,
                                   rows, w.k, nullptr), "combine small-B packed rows");
    mmq_check(light_mmq_launch_packed(mmq.value, w.type, &w.matrix, s.combined.pointer,
                                     s.combined_output.f(), 2u * rows, nullptr), "combined small-B MMQ");
    check(light_add_f32(output, s.combined_output.f(),
                         s.combined_output.f() + static_cast<size_t>(rows) * w.n,
                         static_cast<uint64_t>(rows) * w.n, nullptr), "combine small-B outputs");
    return;
  }
  mmq_check(light_mmq_launch_packed(mmq.value, w.type, &w.matrix, s.primary.pointer,
                                   output, rows, nullptr), "joint primary MMQ");
  mmq_check(light_mmq_launch_packed(mmq.value, w.type, &w.matrix, s.second.pointer,
                                   s.second_output.f(), rows, nullptr), "joint residual MMQ");
  check(light_add_f32(output, output, s.second_output.f(),
                       static_cast<uint64_t>(rows) * w.n, nullptr), "add joint correction");
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values.at(values.size() / 2u);
}
template<class Function> double timed(Function &&function) {
  sync();
  const auto begin = Clock::now();
  function();
  sync();
  return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}
template<class Baseline, class Joint>
void probe(json identity, const char *name, Baseline &&baseline, Joint &&joint,
           Device &output, uint32_t rows, uint32_t columns) {
  baseline();
  const auto reference = download(output, static_cast<size_t>(rows) * columns);
  joint();
  const auto candidate = download(output, reference.size());
  const json stats = statistics(reference, candidate, columns);
  emit({{"kind", "numerical"}, {"capture", identity}, {"operation", name}, {"statistics", stats}});
  require(stats["all_finite"].get<bool>(), "nonfinite projection/tail output");
  std::vector<double> a, b, ratios;
  for (unsigned trial = 0; trial < trials; ++trial) {
    double normal, combined;
    if (trial % 2u) { combined = timed(joint); normal = timed(baseline); }
    else { normal = timed(baseline); combined = timed(joint); }
    require(normal > 0 && combined > 0, "invalid benchmark duration");
    a.push_back(normal); b.push_back(combined); ratios.push_back(normal / combined);
    emit({{"kind", "trial"}, {"capture", identity}, {"operation", name}, {"trial", trial},
          {"order", trial % 2u ? "joint_then_baseline" : "baseline_then_joint"},
          {"baseline_ms", normal}, {"joint_ms", combined}, {"ratio", normal / combined}});
  }
  emit({{"kind", "summary"}, {"capture", identity}, {"operation", name},
        {"baseline_median_ms", median(a)}, {"joint_median_ms", median(b)},
        {"median_local_saving_ms", median(a) - median(b)}, {"paired_ratio_median", median(ratios)},
        {"paired_ratio_min", *std::min_element(ratios.begin(), ratios.end())},
        {"paired_ratio_max", *std::max_element(ratios.begin(), ratios.end())},
        {"local_gate_all_pairs_joint_faster", *std::min_element(ratios.begin(), ratios.end()) > 1.0},
        {"whole_cycle_2x_gate_evaluated", false}});
}

void run_capture(light_native_model &model, Mmq &mmq, const json &entry,
                 const std::filesystem::path &directory, size_t index) {
  const uint32_t c = entry.at("C").get<uint32_t>(), b = entry.at("B").get<uint32_t>();
  const uint32_t layer = entry.at("layer").get<uint32_t>(), rows = c * b;
  require((c == 4 || c == 8) && (b == 4 || b == 8) && layer < 64,
          "capture must use C4/C8, B4/B8 and target layer0..63");
  require(entry.at("fixtures").is_array() && entry.at("fixtures").size() == c,
          "capture requires provenance for every sequence");
  const auto &passes = entry.at("projection_passes");
  const Weight gate = weight(model, layer, LIGHT_GGUF_ROLE_FFN_GATE, intermediate, hidden,
                             passes.at("gate").get<uint32_t>());
  const Weight up = weight(model, layer, LIGHT_GGUF_ROLE_FFN_UP, intermediate, hidden,
                           passes.at("up").get<uint32_t>());
  const Weight down = weight(model, layer, LIGHT_GGUF_ROLE_FFN_DOWN, hidden, intermediate,
                             passes.at("down").get<uint32_t>());
  const int32_t ni = model.plan.block[layer].tensor_index[LIGHT_GGUF_ROLE_ATTN_POST_NORM];
  require(ni >= 0 && static_cast<uint64_t>(ni) < model.inventory.tensor_count, "missing post-attention norm");
  const auto &nt = model.inventory.tensors[ni];
  require(nt.ggml_type == 0 && nt.n_dims == 1 && nt.dims[0] == hidden, "invalid post-attention norm");
  const float *norm_weights = static_cast<const float *>(light_native_tensor_device(&model, static_cast<uint32_t>(ni)));
  require(norm_weights != nullptr, "missing norm device pointer");
  const size_t h = static_cast<size_t>(rows) * hidden, f = static_cast<size_t>(rows) * intermediate;
  const auto normalized = read_floats(directory / entry.at("normalized_f32").get<std::string>(), h);
  const auto residual = read_floats(directory / entry.at("residual_f32").get<std::string>(), h);
  const auto production = read_floats(directory / entry.at("reference_tail_f32").get<std::string>(), h);
  Device input(h * sizeof(float)), res(h * sizeof(float)), norm(h * sizeof(float));
  Device gates(f * sizeof(float)), ups(f * sizeof(float)), activation(f * sizeof(float));
  Device output(f * sizeof(float)), tail(h * sizeof(float));
  Scratch scratch(rows);
  upload(input, normalized); upload(res, residual);
  json identity = {{"index", index}, {"layer", layer}, {"C", c}, {"B", b}, {"rows", rows},
                   {"types", {int(gate.type), int(up.type), int(down.type)}}, {"projection_passes", passes}};
  emit({{"kind", "capture"}, {"capture", identity}, {"fixtures", entry.at("fixtures")},
        {"scratch_bytes", scratch.bytes()}, {"stage", "actual_pre_ffn_capture"}});

  auto project_all = [&](const Weight &w, const float *in, float *out, bool joint) {
    if (joint) { projection(mmq, scratch, w, rows, in, out, false); return; }
    for (uint32_t sequence = 0; sequence < c; ++sequence)
      projection(mmq, scratch, w, b, in + static_cast<size_t>(sequence) * b * w.k,
                 out + static_cast<size_t>(sequence) * b * w.n, true);
  };
  auto run_tail = [&](bool joint) {
    const uint32_t groups = joint ? 1u : c, count = joint ? rows : b;
    for (uint32_t sequence = 0; sequence < groups; ++sequence) {
      const size_t offset = static_cast<size_t>(sequence) * count * hidden;
      float *normal = norm.f() + offset;
      check(light_rmsnorm_f32(normal, res.f() + offset, norm_weights, count, hidden,
                              model.inventory.rms_epsilon, nullptr), "tail post-attention norm");
      projection(mmq, scratch, gate, count, normal, gates.f(), !joint);
      projection(mmq, scratch, up, count, normal, ups.f(), !joint, gate.type == up.type);
      check(light_silu_mul_f32(gates.f(), ups.f(), static_cast<uint64_t>(count) * intermediate, nullptr),
            "tail activation");
      projection(mmq, scratch, down, count, gates.f(), output.f(), !joint);
      check(light_add_f32(tail.f() + offset, res.f() + offset, output.f(),
                           static_cast<uint64_t>(count) * hidden, nullptr), "tail residual add");
    }
  };
  run_tail(false);
  const json norm_stats = statistics(normalized, download(norm, h), hidden);
  const json production_stats = statistics(production, download(tail, h), hidden);
  emit({{"kind", "production_reference"}, {"capture", identity},
        {"normalization_reconstruction", norm_stats}, {"baseline_tail", production_stats}});
  require(norm_stats["all_finite"].get<bool>() && production_stats["all_finite"].get<bool>(),
          "nonfinite production reference comparison");
  // An arithmetic clone must match the production capture before its timings
  // can support a decision. Otherwise fix policy/implementation first.
  require(norm_stats["bitwise_equal"].get<bool>() && production_stats["bitwise_equal"].get<bool>(),
          "baseline clone differs from production capture; benchmark rejected");
  probe(identity, "gate_projection", [&] { project_all(gate, input.f(), output.f(), false); },
        [&] { project_all(gate, input.f(), output.f(), true); }, output, rows, intermediate);
  probe(identity, "up_projection", [&] { project_all(up, input.f(), output.f(), false); },
        [&] { project_all(up, input.f(), output.f(), true); }, output, rows, intermediate);
  project_all(gate, input.f(), activation.f(), false);
  project_all(up, input.f(), ups.f(), false);
  check(light_silu_mul_f32(activation.f(), ups.f(), f, nullptr), "prepare baseline-derived down input");
  sync();
  probe(identity, "down_projection_from_baseline_activation",
        [&] { project_all(down, activation.f(), output.f(), false); },
        [&] { project_all(down, activation.f(), output.f(), true); }, output, rows, hidden);
  probe(identity, "whole_post_norm_ffn_tail", [&] { run_tail(false); },
        [&] { run_tail(true); }, tail, rows, hidden);
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "usage: bench_joint_ffn MODEL.gguf CAPTURES.json");
    const uint16_t endian = 1;
    require(*reinterpret_cast<const unsigned char *>(&endian) == 1 && sizeof(float) == 4 &&
                std::numeric_limits<float>::is_iec559, "captures require little-endian IEEE FP32");
    const std::filesystem::path manifest(argv[2]);
    std::ifstream input(manifest, std::ios::binary | std::ios::ate);
    require(input.good() && input.tellg() > 0 && input.tellg() <= 16ll * 1024ll * 1024ll,
            "capture manifest missing or too large");
    input.seekg(0);
    json root; input >> root;
    require(root.at("format") == "light_joint_ffn_capture_v1" && root.at("captures").is_array() &&
                !root["captures"].empty() && root["captures"].size() <= 1024,
            "invalid capture manifest");
    emit({{"kind", "configuration"}, {"model_path", argv[1]}, {"capture_manifest", argv[2]},
          {"trials", trials}, {"baseline", "per-sequence compensated small-B MMQ"},
          {"joint", "R-row MMQ, two separate passes where compensation is required"},
          {"limitations", "FFN-only microbenchmark. Captured production tail must match baseline clone exactly. Clone timing omits production dispatch/environment checks. Joint numerical differences are reported. No whole-model verification, rollback, acceptance, or throughput claim."},
          {"whole_cycle_gate", "Measure Q=ordinary B joint decode steps and K=non-FFN block cost. Joint sum over all layer tails must be less than Q/2-K before draft/rollback/all-row-head costs. Selected-layer ratios cannot establish this gate."}});
    Model model;
    check(light_native_model_load(&model.value, argv[1]), "load model");
    Mmq mmq;
    size_t index = 0;
    for (const auto &entry : root["captures"]) {
      const auto &passes = entry.at("projection_passes");
      if (passes.at("gate") == 0 || passes.at("up") == 0 || passes.at("down") == 0) {
        emit({{"kind", "unsupported_capture"}, {"layer", entry.at("layer")},
              {"C", entry.at("C")}, {"B", entry.at("B")},
              {"reason", "Contains ordinary typed projection outside MMQ screen; retain this layer's existing tail"}});
        continue;
      }
      run_capture(model.value, mmq, entry, manifest.parent_path(), index++);
    }
    emit({{"kind", "complete"}, {"captures", index}});
    return 0;
  } catch (const std::exception &error) {
    emit({{"kind", "error"}, {"message", error.what()}});
    return 1;
  }
}
