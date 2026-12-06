#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "json.hpp"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check(bool ok, const char *msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
constexpr int rows = 64, experts = 16, selected = 8;

struct input_file {
  ggml_context *metadata = nullptr;
  gguf_context *file;
  std::ifstream stream;
  explicit input_file(const char *path)
      : file(gguf_init_from_file(path, {true, &metadata})),
        stream(path, std::ios::binary) {
    check(file && stream.good(), "Could not open checkpoint");
  }
  ~input_file() {
    gguf_free(file);
    ggml_free(metadata);
  }
  void read(const std::string &name, size_t offset, void *dest, size_t bytes) {
    int64_t id = gguf_find_tensor(file, name.c_str());
    check(id >= 0, "Missing tensor");
    check(offset + bytes <= gguf_get_tensor_size(file, id),
          "Slice outside tensor");
    stream.seekg(gguf_get_data_offset(file) + gguf_get_tensor_offset(file, id) +
                 offset);
    stream.read(static_cast<char *>(dest), bytes);
    check(stream.good(), "Incomplete GGUF slice");
  }
};

nlohmann::json exercise(input_file &input, ggml_backend_t gpu,
                        const std::string &base, int width) {
  const auto name = base + ".weight";
  auto *src = ggml_get_tensor(input.metadata, name.c_str());
  check(src && src->ne[2] == 128 && src->ne[1] >= rows,
        "Unexpected expert dimensions");
  auto *scale_src = ggml_get_tensor(input.metadata, (base + ".scale").c_str());
  check(src->type == GGML_TYPE_Q8_0 || src->type == GGML_TYPE_NVFP4,
        "Unexpected expert quantization");
  check(src->type != GGML_TYPE_NVFP4 || scale_src,
        "Missing NVFP4 expert scales");
  if (scale_src)
    check(ggml_nelements(scale_src) == 128 && scale_src->type == GGML_TYPE_F32,
          "Unexpected scale layout");
  const int k = static_cast<int>(src->ne[0]);
  const int channels = base.find("down_exps") == std::string::npos ? 1 : selected;
  const size_t row_bytes = ggml_row_size(src->type, k);
  ggml_context *ctx = ggml_init({2u << 20, nullptr, true});
  auto *weights = ggml_new_tensor_3d(ctx, src->type, k, rows, experts);
  auto *activations = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, channels, width);
  auto *routing = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, selected, width);
  auto *scale = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, experts);
  auto *product = ggml_mul_mat_id(ctx, weights, activations, routing);
  auto *flat_ids = ggml_reshape_1d(ctx, routing, selected * width);
  auto *gathered = ggml_reshape_3d(ctx, ggml_get_rows(ctx, scale, flat_ids), 1,
                                   selected, width);
  auto *result = ggml_mul(ctx, product, gathered);
  auto *graph = ggml_new_graph(ctx);
  ggml_build_forward_expand(graph, result);
  auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
  check(buffer, "GPU allocation failed");
  std::vector<unsigned char> packed(row_bytes * rows * experts);
  std::vector<float> scales(experts, 1.f), x(k * channels * width),
      out(rows * selected * width), dequant(k);
  std::vector<int32_t> ids(selected * width);
  for (int e = 0; e < experts; ++e) {
    const int physical = (e * 17 + 3) % 128;
    input.read(name, physical * src->nb[2],
               packed.data() + e * rows * row_bytes, rows * row_bytes);
    if (scale_src)
      input.read(base + ".scale", physical * sizeof(float), &scales[e],
                 sizeof(float));
    check(std::isfinite(scales[e]) && scales[e] > 0,
          "Nonpositive expert scale");
  }
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = static_cast<float>(std::sin(i * .017) + .25 * std::cos(i * .13));
  for (int i = 0; i < width * selected; ++i)
    ids[i] = (i + i / selected * 3) % experts;
  ggml_backend_tensor_set(weights, packed.data(), 0, packed.size());
  ggml_backend_tensor_set(scale, scales.data(), 0,
                          scales.size() * sizeof(float));
  ggml_backend_tensor_set(activations, x.data(), 0, x.size() * sizeof(float));
  ggml_backend_tensor_set(routing, ids.data(), 0, ids.size() * sizeof(int32_t));
  check(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS,
        "Routed projection failed");
  ggml_backend_tensor_get(result, out.data(), 0, out.size() * sizeof(float));
  auto unpack = ggml_get_type_traits(src->type)->to_float;
  check(unpack, "Missing reference dequantizer");
  double error2 = 0, energy = 0, maximum = 0;
  for (int t = 0; t < width; ++t)
    for (int slot = 0; slot < selected; ++slot)
      for (int r = 0; r < rows; ++r) {
        const int e = ids[t * selected + slot];
        unpack(packed.data() + (e * rows + r) * row_bytes, dequant.data(), k);
        double dot = 0;
        for (int j = 0; j < k; ++j)
          dot += double(dequant[j]) * x[(t * channels + slot % channels) * k + j];
        dot *= scales[e];
        double diff = out[(t * selected + slot) * rows + r] - dot;
        check(std::isfinite(diff), "Nonfinite projection");
        error2 += diff * diff;
        energy += dot * dot;
        maximum = std::max(maximum, std::abs(diff));
      }
  ggml_backend_buffer_free(buffer);
  ggml_free(ctx);
  return {{"tensor", base},
          {"type", ggml_type_name(src->type)},
          {"width", width},
          {"outputs", out.size()},
          {"min_scale", *std::min_element(scales.begin(), scales.end())},
          {"max_scale", *std::max_element(scales.begin(), scales.end())},
          {"relative_rms", std::sqrt(error2 / energy)},
          {"max_abs", maximum}};
}
} // namespace
int main(int argc, char **argv) {
  try {
    check(argc == 2, "Supply the Inkling GGUF path");
    llama_backend_init();
    auto *gpu =
        ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    check(gpu, "Missing HIP backend");
    input_file input(argv[1]);
    bool passed = true;
    nlohmann::json results = nlohmann::json::array();
    for (const auto type : {GGML_TYPE_Q8_0, GGML_TYPE_NVFP4}) {
      for (const auto *role : {"ffn_gate_up_exps", "ffn_down_exps"}) {
        std::string name;
        for (int layer = 0; layer < 24; ++layer) {
          auto prefix = "blk." + std::to_string(layer) + "." + role;
          auto *w =
              ggml_get_tensor(input.metadata, (prefix + ".weight").c_str());
          if (w && w->type == type) {
            name = prefix;
            break;
          }
        }
        check(!name.empty(), "Missing expected expert type and role");
        for (int width : {1, 3, 8, 15, 32}) {
          auto row = exercise(input, gpu, name, width);
          passed &= row.at("relative_rms").get<double>() < .025;
          results.push_back(std::move(row));
        }
      }
    }
    ggml_backend_free(gpu);
    std::cout << results.dump(2) << "\n";
    return passed ? 0 : 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 2;
  }
}
