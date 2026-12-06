#include "light_dflash.h"
#include "light_gguf.h"
#include "light_llama_mmq.h"
#include "light_model_ops.h"
#include "light_quant.h"
#include "light_stream.h"
#include <hip/hip_runtime.h>
#include <json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <new>
#include <string>

namespace {
constexpr uint32_t hidden = 5120, vocab = 248320, window = LIGHT_DFLASH_WINDOW;
constexpr uint64_t cache_layer_bytes = 2ull * 8 * window * 128 * sizeof(uint16_t);
void check(light_status status) { if (status != LIGHT_OK) throw status; }
void hip(hipError_t status) { if (status != hipSuccess) throw LIGHT_ERR_IO; }
void require(bool condition) { if (!condition) throw LIGHT_ERR_FORMAT; }
struct tensor {
  const void *data = nullptr;
  uint32_t k = 0, n = 0, type = 0;
  uint64_t bytes = 0;
};
struct layer {
  tensor norm, q, k, v, o, qnorm, knorm, ffn_norm, gate, up, down;
  tensor attn_base, attn_proj, ffn_base, ffn_proj;
};
hipStream_t stream() { return (hipStream_t)light_stream_resolve(nullptr); }
light_status error_status() {
  try { throw; }
  catch (light_status value) { return value; }
  catch (const std::bad_alloc &) { return LIGHT_ERR_NOMEM; }
  catch (...) { return LIGHT_ERR_FORMAT; }
}
}

struct light_dflash {
  light_native_model *target = nullptr;
  light_gguf_inventory inventory{};
  light_mmq_context *mmq = nullptr;
  light_gpu_topk *topk = nullptr;
  void *weights = nullptr, *workspace = nullptr;
  uint32_t maximum = 0, position = 0;
  uint32_t cache_slot = 0, cache_positions[3]{};
  void *caches[3]{};
  tensor fc, hidden_norm, out_norm, hproj, pred, succ;
  std::array<layer, 5> layers{};
  float *features, *fused, *residual, *normalized, *convolved, *dynamic;
  float *q, *k, *v, *attention, *branch, *gate, *up, *logits, *selector;
  float *pred_rows, *succ_rows;
  uint32_t *ids;
  void *packed, *cache, *linear, *mask;
  std::vector<float> host_selector, host_pred, host_succ;
  std::vector<uint32_t> candidate_ids;

  ~light_dflash() {
    (void)hipStreamSynchronize(stream());
    (void)hipFree(workspace);
    (void)hipFree(caches[1]);
    (void)hipFree(caches[2]);
    (void)hipFree(weights);
    light_mmq_context_destroy(mmq);
    light_gpu_topk_free(topk);
    light_gguf_inventory_free(&inventory);
  }
  tensor find(const std::string &name, uint32_t width, uint32_t columns,
              uint32_t type) const {
    const auto *t = light_gguf_find(&inventory, name.c_str());
    require(t && t->dims[0] == width && t->ggml_type == type);
    require(columns ? t->n_dims == 2 && t->dims[1] == columns : t->n_dims == 1);
    return {(const unsigned char *)weights + t->byte_offset - inventory.data_offset,
             width, columns ? columns : 1, type, t->byte_size};
  }
  tensor conv_base(const std::string &name) const {
    const auto *t = light_gguf_find(&inventory, name.c_str());
    require(t && t->ggml_type == 0 && t->n_dims == 3 &&
            t->dims[0] == hidden && t->dims[1] == 2 && t->dims[2] == 2);
    return {(const unsigned char *)weights + t->byte_offset - inventory.data_offset,
            hidden, 4, 0, t->byte_size};
  }
  void project(float *out, const tensor &weight, const float *input, uint32_t rows) {
    const light_mmq_matrix matrix{weight.data, weight.k, weight.n,
                                  (int64_t)(weight.bytes / weight.n)};
    if (light_mmq_pack_q8_1((light_mmq_type)weight.type, input, packed, weight.k, rows, nullptr) ||
        light_mmq_launch_packed(mmq, (light_mmq_type)weight.type, &matrix, packed, out, rows, nullptr))
      throw LIGHT_ERR_IO;
  }
  void norm(float *out, const float *in, const tensor &weight, uint32_t rows) {
    check(light_rmsnorm_f32(out, in, (const float *)weight.data, rows, weight.k, 1e-6f, nullptr));
  }
  void prepare_conv(const tensor &base, const tensor &projection, uint32_t rows) {
    project(dynamic, projection, normalized, rows);
    check(light_dflash_conv(convolved, normalized, (const float *)base.data, dynamic, rows, 0));
  }
  void finish_conv(const tensor &base, uint32_t rows) {
    check(light_dflash_conv(convolved, branch, (const float *)base.data, dynamic, rows, 1));
    check(light_add_f32(residual, residual, convolved, (uint64_t)rows * hidden, nullptr));
  }
};

light_status light_dflash_load(light_dflash **out, const char *path,
    const char *config_path, light_native_model *target, uint32_t maximum) {
  if (!out || !path || !config_path || !target || !target->loaded || maximum < 2 || maximum > 64)
    return LIGHT_ERR_ARGUMENT;
  *out = nullptr;
  try {
    std::ifstream config_file(config_path);
    nlohmann::json config;
    config_file >> config;
    require(config.at("architectures") == nlohmann::json::array({"DFlash2DraftModel"}) &&
            config.at("hidden_size") == 5120 && config.at("intermediate_size") == 17408 &&
            config.at("num_hidden_layers") == 5 && config.at("num_attention_heads") == 32 &&
            config.at("num_key_value_heads") == 8 && config.at("head_dim") == 128 &&
            config.at("vocab_size") == vocab && config.at("is_causal") == false &&
            config.at("sliding_window") == 2048 && config.at("attention_bias") == false &&
            config.at("rope_parameters").at("rope_theta") == 10000000 &&
            config.at("rope_parameters").at("rope_type") == "default");
    require(std::abs(config.at("rms_norm_eps").get<double>() - 1e-6) < 1e-12);
    const auto &dc = config.at("dflash_config");
    require(dc.at("block_size") == 8 && dc.at("mask_token_id") == 248070 &&
            dc.at("conv_group_size") == 16 && dc.at("conv_kernel_size") == 2 &&
            dc.at("selector_rank") == 256 && dc.at("selector_top_k") == 16 &&
            dc.at("target_layer_ids") == nlohmann::json::array({5,19,33,47,61}));
    require(config.at("layer_types") == nlohmann::json::array({"sliding_attention", "sliding_attention",
            "sliding_attention", "sliding_attention", "sliding_attention"}));
    std::unique_ptr<light_dflash> draft(new light_dflash);
    draft->target = target;
    draft->maximum = maximum;
    check(light_gguf_inventory_init(&draft->inventory));
    check(light_gguf_inventory_load(&draft->inventory, path, 0));
    require(draft->inventory.tensor_count == 81 && !draft->inventory.unsupported_types);
    const uint64_t bytes = draft->inventory.file_bytes - draft->inventory.data_offset;
    require(bytes == 2045465600ull);
    hip(hipMalloc(&draft->weights, bytes));
    std::ifstream weights(path, std::ios::binary);
    weights.seekg(draft->inventory.data_offset);
    std::vector<char> buffer(8u * 1024u * 1024u);
    for (uint64_t offset = 0; offset < bytes; offset += buffer.size()) {
      const size_t count = (size_t)std::min<uint64_t>(buffer.size(), bytes - offset);
      weights.read(buffer.data(), count);
      require(weights.good());
      hip(hipMemcpy((unsigned char *)draft->weights + offset, buffer.data(), count, hipMemcpyHostToDevice));
    }
    draft->fc = draft->find("dflash.fc.weight", 25600, hidden, 8);
    draft->hidden_norm = draft->find("dflash.hidden_norm.weight", hidden, 0, 0);
    draft->out_norm = draft->find("output_norm.weight", hidden, 0, 0);
    draft->hproj = draft->find("dflash.selector.hproj.weight", hidden, 256, 8);
    draft->pred = draft->find("dflash.selector.pred_cb", 256, vocab, 8);
    draft->succ = draft->find("dflash.selector.succ_cb", 256, vocab, 8);
    for (uint32_t i = 0; i < 5; ++i) {
      const std::string p = "blk." + std::to_string(i) + ".";
      auto &l = draft->layers[i];
      l.norm = draft->find(p + "attn_norm.weight", hidden, 0, 0);
      l.q = draft->find(p + "attn_q.weight", hidden, 4096, 8);
      l.k = draft->find(p + "attn_k.weight", hidden, 1024, 8);
      l.v = draft->find(p + "attn_v.weight", hidden, 1024, 8);
      l.o = draft->find(p + "attn_output.weight", 4096, hidden, 8);
      l.qnorm = draft->find(p + "attn_q_norm.weight", 128, 0, 0);
      l.knorm = draft->find(p + "attn_k_norm.weight", 128, 0, 0);
      l.ffn_norm = draft->find(p + "ffn_norm.weight", hidden, 0, 0);
      l.gate = draft->find(p + "ffn_gate.weight", hidden, 17408, 8);
      l.up = draft->find(p + "ffn_up.weight", hidden, 17408, 8);
      l.down = draft->find(p + "ffn_down.weight", 17408, hidden, 8);
      l.attn_base = draft->conv_base(p + "attn_conv.base");
      l.attn_proj = draft->find(p + "attn_conv.proj.weight", hidden, 1280, 8);
      l.ffn_base = draft->conv_base(p + "ffn_conv.base");
      l.ffn_proj = draft->find(p + "ffn_conv.proj.weight", hidden, 1280, 8);
    }
    // Fixed workspace. Every suballocation begins at a 256-byte boundary.
    hip(hipMalloc(&draft->workspace, 160ull * 1024 * 1024));
    uint64_t offset = 0;
    auto take = [&](uint64_t count) -> void * {
      const uint64_t start = offset;
      offset += (count + 255u) & ~255ull;
      require(offset <= 160ull * 1024 * 1024);
      return (unsigned char *)draft->workspace + start;
    };
    auto floats = [&](uint32_t width) { return (float *)take((uint64_t)maximum * width * 4); };
    draft->features = floats(25600); draft->fused = floats(hidden);
    draft->residual = floats(hidden); draft->normalized = floats(hidden);
    draft->convolved = floats(hidden); draft->dynamic = floats(1280);
    draft->q = floats(4096); draft->k = floats(1024); draft->v = floats(1024);
    draft->attention = floats(4096); draft->branch = floats(hidden);
    draft->gate = floats(17408); draft->up = floats(17408);
    draft->logits = floats(vocab); draft->selector = floats(256);
    draft->pred_rows = (float *)take((1ull + maximum * 16) * 256 * 4);
    draft->succ_rows = (float *)take((1ull + maximum * 16) * 256 * 4);
    draft->ids = (uint32_t *)take((1ull + maximum * 16) * 4);
    draft->packed = take(light_mmq_q8_1_bytes(25600, maximum));
    draft->cache = draft->caches[0] = take(5u * cache_layer_bytes);
    draft->linear = take(2ull * 8 * 2112 * 128 * 2);
    draft->mask = take((uint64_t)maximum * 2112 * 2);
    draft->mmq = light_mmq_context_create();
    require(draft->mmq != nullptr);
    check(light_gpu_topk_create(&draft->topk, maximum));
    draft->host_selector.resize((uint64_t)maximum * 256);
    draft->host_pred.resize((1ull + maximum * 16) * 256);
    draft->host_succ.resize((1ull + maximum * 16) * 256);
    draft->candidate_ids.resize(1ull + maximum * 16);
    *out = draft.release();
    return LIGHT_OK;
  } catch (...) { return error_status(); }
}
void light_dflash_free(light_dflash *draft) { delete draft; }
void light_dflash_reset(light_dflash *draft) { if (draft) draft->position = 0; }
void light_dflash_begin_window(light_dflash *draft, uint32_t position) {
  if (draft) draft->position = position;
}
uint32_t light_dflash_position(const light_dflash *draft) { return draft ? draft->position : 0; }

light_status light_dflash_select_cache(light_dflash *d, uint32_t slot) {
  if (!d || slot >= 3) return LIGHT_ERR_ARGUMENT;
  if (slot == d->cache_slot) return LIGHT_OK;
  if (!d->caches[slot] && hipMalloc(&d->caches[slot], 5u * cache_layer_bytes) != hipSuccess)
    return LIGHT_ERR_NOMEM;
  d->cache_positions[d->cache_slot] = d->position;
  d->cache = d->caches[slot];
  d->cache_slot = slot;
  d->position = d->cache_positions[slot];
  return LIGHT_OK;
}

size_t light_dflash_cache_bytes() { return 5u * cache_layer_bytes; }

light_status light_dflash_copy_cache(light_dflash *d, unsigned char *host,
    bool restore, uint32_t position) {
  if (!d || !host || !position || (!restore && d->position != position))
    return LIGHT_ERR_ARGUMENT;
  if (restore) d->position = 0;
  const auto status = restore
      ? hipMemcpy(d->cache, host, light_dflash_cache_bytes(), hipMemcpyHostToDevice)
      : hipMemcpy(host, d->cache, light_dflash_cache_bytes(), hipMemcpyDeviceToHost);
  if (status != hipSuccess) return LIGHT_ERR_IO;
  if (restore) d->position = position;
  return LIGHT_OK;
}

light_status light_dflash_transfer_cache(light_dflash *d, std::iostream &file,
    bool restore, uint32_t expected_position) {
  if (!d || !expected_position || expected_position > 262144u ||
      (!restore && d->position != expected_position)) return LIGHT_ERR_ARGUMENT;
  constexpr uint32_t bytes = 5u * cache_layer_bytes;
  const uint32_t expected[4] = {0x44464348u, 1u, expected_position, bytes};
  uint32_t header[4]{};
  if (restore) d->position = 0; // A partial restore must never be proposed from.
  try {
    hip(hipStreamSynchronize(stream()));
    if (restore) {
      if (!file.read(reinterpret_cast<char *>(header), sizeof(header))) return LIGHT_ERR_IO;
      if (!std::equal(std::begin(header), std::end(header), std::begin(expected)))
        return LIGHT_ERR_FORMAT;
    } else if (!file.write(reinterpret_cast<const char *>(expected), sizeof(expected))) {
      return LIGHT_ERR_IO;
    }
    std::vector<char> buffer(1024u * 1024u);
    for (uint32_t at = 0; at < bytes; at += (uint32_t)buffer.size()) {
      const size_t count = std::min<size_t>(buffer.size(), bytes - at);
      auto *address = static_cast<unsigned char *>(d->cache) + at;
      if (restore) {
        if (!file.read(buffer.data(), count)) return LIGHT_ERR_IO;
        hip(hipMemcpy(address, buffer.data(), count, hipMemcpyHostToDevice));
      } else {
        hip(hipMemcpy(buffer.data(), address, count, hipMemcpyDeviceToHost));
        if (!file.write(buffer.data(), count)) return LIGHT_ERR_IO;
      }
    }
    if (restore) d->position = expected_position;
    return LIGHT_OK;
  } catch (...) { return error_status(); }
}

light_status light_dflash_append(light_dflash *d, const float *features,
    uint32_t stride, uint32_t rows) {
  if (!d || !features || !rows || rows > d->maximum || stride < rows || d->position + rows > 262144)
    return LIGHT_ERR_ARGUMENT;
  try {
    check(light_dflash_pack_features(d->features, features, rows, stride));
    d->project(d->fused, d->fc, d->features, rows);
    d->norm(d->fused, d->fused, d->hidden_norm, rows);
    for (uint32_t i = 0; i < 5; ++i) {
      const auto &l = d->layers[i];
      d->project(d->k, l.k, d->fused, rows);
      d->project(d->v, l.v, d->fused, rows);
      d->norm(d->k, d->k, l.knorm, rows * 8);
      check(light_dflash_rope(d->k, d->k, rows, 8, d->position));
      check(light_dflash_store((unsigned char *)d->cache + i * cache_layer_bytes,
                              d->k, d->v, rows, d->position));
    }
    hip(hipStreamSynchronize(stream()));
    d->position += rows;
    return LIGHT_OK;
  } catch (...) { (void)hipStreamSynchronize(stream()); return error_status(); }
}

light_status light_dflash_propose(light_dflash *d, uint32_t anchor, uint32_t rows,
    double temperature, std::mt19937_64 &rng, std::vector<light::sampling::proposal> &proposals,
    double presence_penalty, const light::sampling::history *generated) {
  if (!d || anchor >= vocab || rows < 2 || rows > d->maximum ||
      !std::isfinite(temperature) || temperature < 0 || !d->position ||
      !std::isfinite(presence_penalty) || (presence_penalty != 0 && !generated))
    return LIGHT_ERR_ARGUMENT;
  try {
    std::vector<uint32_t> noise(rows, 248070);
    noise[0] = anchor;
    check(light_executor_embed_device(d->target, noise.data(), rows, d->residual));
    for (uint32_t i = 0; i < 5; ++i) {
      const auto &l = d->layers[i];
      d->norm(d->normalized, d->residual, l.norm, rows);
      d->prepare_conv(l.attn_base, l.attn_proj, rows);
      d->project(d->q, l.q, d->convolved, rows);
      d->project(d->k, l.k, d->convolved, rows);
      d->project(d->v, l.v, d->convolved, rows);
      d->norm(d->q, d->q, l.qnorm, rows * 32);
      d->norm(d->k, d->k, l.knorm, rows * 8);
      check(light_dflash_rope(d->q, d->q, rows, 32, d->position));
      check(light_dflash_rope(d->k, d->k, rows, 8, d->position));
      check(light_dflash_attention(d->attention, d->q, d->k, d->v,
          (unsigned char *)d->cache + i * cache_layer_bytes, d->linear, d->mask, rows, d->position));
      d->project(d->branch, l.o, d->attention, rows);
      d->finish_conv(l.attn_base, rows);
      d->norm(d->normalized, d->residual, l.ffn_norm, rows);
      d->prepare_conv(l.ffn_base, l.ffn_proj, rows);
      d->project(d->gate, l.gate, d->convolved, rows);
      d->project(d->up, l.up, d->convolved, rows);
      check(light_silu_mul_f32(d->gate, d->up, (uint64_t)rows * 17408, nullptr));
      d->project(d->branch, l.down, d->gate, rows);
      d->finish_conv(l.ffn_base, rows);
    }
    d->norm(d->normalized, d->residual, d->out_norm, rows);
    const uint32_t candidates = rows - 1;
    d->project(d->selector, d->hproj, d->normalized + hidden, candidates);
    check(light_executor_project_device(d->target, d->normalized + hidden, candidates, d->logits));
    const light_topk_entry *unary = nullptr;
    check(light_gpu_topk_read(d->topk, d->logits, candidates, 16, nullptr, 0, &unary));
    hip(hipMemcpyAsync(d->host_selector.data(), d->selector, (uint64_t)candidates * 256 * 4, hipMemcpyDeviceToHost, stream()));
    hip(hipStreamSynchronize(stream()));
    d->candidate_ids[0] = anchor;
    for (uint32_t row = 0; row < candidates; ++row) {
      for (uint32_t j = 0; j < 16; ++j) d->candidate_ids[1 + row * 16 + j] = unary[row * 16 + j].token;
    }
    const uint32_t id_count = 1 + candidates * 16;
    hip(hipMemcpyAsync(d->ids, d->candidate_ids.data(), id_count * 4, hipMemcpyHostToDevice, stream()));
    check(light_quant_gather_f32(d->pred_rows, d->ids, d->pred.data, 8, id_count, 256, vocab, nullptr));
    check(light_quant_gather_f32(d->succ_rows, d->ids, d->succ.data, 8, id_count, 256, vocab, nullptr));
    hip(hipMemcpyAsync(d->host_pred.data(), d->pred_rows, (uint64_t)id_count * 256 * 4, hipMemcpyDeviceToHost, stream()));
    hip(hipMemcpyAsync(d->host_succ.data(), d->succ_rows, (uint64_t)id_count * 256 * 4, hipMemcpyDeviceToHost, stream()));
    hip(hipStreamSynchronize(stream()));
    auto local_rng = rng;
    std::vector<light::sampling::proposal> result;
    light::sampling::history prefix = generated ? *generated : light::sampling::history{};
    uint32_t previous = 0;
    const light::sampling::options sample_config{temperature, 1.0, 0, 0.0};
    for (uint32_t row = 0; row < candidates; ++row) {
      float scores[16];
      for (uint32_t j = 0; j < 16; ++j) {
        double compatibility = 0;
        const uint32_t index = 1 + row * 16 + j;
        for (uint32_t r = 0; r < 256; ++r)
          compatibility += (double)d->host_pred[(uint64_t)previous * 256 + r] *
              d->host_selector[(uint64_t)row * 256 + r] * d->host_succ[(uint64_t)index * 256 + r];
        scores[j] = (float)(unary[row * 16 + j].score + compatibility -
            (prefix.count(d->candidate_ids[index]) ? presence_penalty : 0.0));
      }
      light::sampling::distribution q;
      require(light::sampling::build_distribution(scores, 16, sample_config, {}, q));
      const uint32_t chosen = light::sampling::draw(q, local_rng);
      previous = 1 + row * 16 + chosen;
      for (auto &value : q) value.token = d->candidate_ids[1 + row * 16 + value.token];
      result.push_back({d->candidate_ids[previous], std::move(q)});
      if (presence_penalty != 0) prefix.insert(d->candidate_ids[previous]);
    }
    proposals = std::move(result);
    rng = local_rng;
    return LIGHT_OK;
  } catch (...) { (void)hipStreamSynchronize(stream()); return error_status(); }
}

light_status light_dflash_propose_pair(light_dflash *d, const uint32_t anchors[2],
    const uint32_t counts[2], const double temperatures[2],
    std::mt19937_64 *const rngs[2], std::vector<light::sampling::proposal> proposals[2],
    const double *presence_penalties,
    const light::sampling::history *const *generated) {
  const uint32_t slots[2] = {0, 1};
  return light_dflash_propose_group(d, 2, slots, anchors, counts, temperatures,
                                    rngs, proposals, presence_penalties, generated);
}
light_status light_dflash_propose_group(light_dflash *d, uint32_t lanes, const uint32_t *slots, const uint32_t anchors[],
    const uint32_t counts[], const double temperatures[],
    std::mt19937_64 *const rngs[], std::vector<light::sampling::proposal> proposals[],
    const double *presence_penalties,
    const light::sampling::history *const *generated) {
  if (!d || lanes < 2 || lanes > 3 || !slots || !anchors || !counts ||
      !temperatures || !rngs || !proposals) return LIGHT_ERR_ARGUMENT;
  uint32_t rows = 0, first[3]{}, positions[3]{}, candidate_first[3]{}, used = 0;
  const void *caches[3]{};
  for (uint32_t i = 0; i < lanes; ++i) {
    const uint32_t slot = slots[i];
    if (slot >= 3 || (used & (1u << slot)) || !d->caches[slot] ||
        counts[i] < 2 || counts[i] > d->maximum - rows) return LIGHT_ERR_ARGUMENT;
    used |= 1u << slot;
    first[i] = rows;
    candidate_first[i] = rows - i;
    rows += counts[i];
    positions[i] = slot == d->cache_slot ? d->position : d->cache_positions[slot];
    caches[i] = d->caches[slot];
  }
  for (uint32_t i = 0; i < lanes; ++i)
    if (!positions[i] || !rngs[i] || anchors[i] >= vocab ||
        !std::isfinite(temperatures[i]) || temperatures[i] < 0 ||
        (presence_penalties && (!std::isfinite(presence_penalties[i]) ||
          (presence_penalties[i] != 0 && (!generated || !generated[i]))))) return LIGHT_ERR_ARGUMENT;
  try {
    std::vector<uint32_t> noise(rows, 248070);
    for (uint32_t i = 0; i < lanes; ++i) noise[first[i]] = anchors[i];
    check(light_executor_embed_device(d->target, noise.data(), rows, d->residual));
    auto convolve = [&](const tensor &base, const tensor &projection, uint32_t stage) {
      if (!stage) d->project(d->dynamic, projection, d->normalized, rows);
      for (uint32_t i = 0; i < lanes; ++i) {
        const uint64_t at = first[i];
        check(light_dflash_conv(d->convolved + at * hidden,
            (stage ? d->branch : d->normalized) + at * hidden,
            (const float *)base.data, d->dynamic + at * 1280, counts[i], stage));
      }
      if (stage) check(light_add_f32(d->residual, d->residual, d->convolved,
                                     (uint64_t)rows * hidden, nullptr));
    };
    for (uint32_t layer = 0; layer < 5; ++layer) {
      const auto &l = d->layers[layer];
      d->norm(d->normalized, d->residual, l.norm, rows);
      convolve(l.attn_base, l.attn_proj, 0);
      d->project(d->q, l.q, d->convolved, rows);
      d->project(d->k, l.k, d->convolved, rows);
      d->project(d->v, l.v, d->convolved, rows);
      d->norm(d->q, d->q, l.qnorm, rows * 32);
      d->norm(d->k, d->k, l.knorm, rows * 8);
      for (uint32_t i = 0; i < lanes; ++i) {
        const uint64_t at = first[i];
        check(light_dflash_rope(d->q + at * 4096, d->q + at * 4096, counts[i], 32, positions[i]));
        check(light_dflash_rope(d->k + at * 1024, d->k + at * 1024, counts[i], 8, positions[i]));
        check(light_dflash_attention(d->attention + at * 4096, d->q + at * 4096,
            d->k + at * 1024, d->v + at * 1024,
            (const unsigned char *)caches[i] + layer * cache_layer_bytes,
            d->linear, d->mask, counts[i], positions[i]));
      }
      d->project(d->branch, l.o, d->attention, rows);
      convolve(l.attn_base, l.attn_proj, 1);
      d->norm(d->normalized, d->residual, l.ffn_norm, rows);
      convolve(l.ffn_base, l.ffn_proj, 0);
      d->project(d->gate, l.gate, d->convolved, rows);
      d->project(d->up, l.up, d->convolved, rows);
      check(light_silu_mul_f32(d->gate, d->up, (uint64_t)rows * 17408, nullptr));
      d->project(d->branch, l.down, d->gate, rows);
      convolve(l.ffn_base, l.ffn_proj, 1);
    }
    d->norm(d->normalized, d->residual, d->out_norm, rows);
    const uint32_t candidates = rows - lanes;
    for (uint32_t i = 0; i < lanes; ++i)
      hip(hipMemcpyAsync(d->residual + (uint64_t)candidate_first[i] * hidden,
          d->normalized + (uint64_t)(first[i] + 1) * hidden,
          (uint64_t)(counts[i] - 1) * hidden * sizeof(float), hipMemcpyDeviceToDevice, stream()));
    d->project(d->selector, d->hproj, d->residual, candidates);
    check(light_executor_project_device(d->target, d->residual, candidates, d->logits));
    const light_topk_entry *unary = nullptr;
    check(light_gpu_topk_read(d->topk, d->logits, candidates, 16, nullptr, 0, &unary));
    hip(hipMemcpyAsync(d->host_selector.data(), d->selector, (uint64_t)candidates * 256 * 4, hipMemcpyDeviceToHost, stream()));
    hip(hipStreamSynchronize(stream()));
    std::copy(anchors, anchors + lanes, d->candidate_ids.begin());
    for (uint32_t row = 0; row < candidates; ++row)
      for (uint32_t j = 0; j < 16; ++j) d->candidate_ids[lanes + row * 16 + j] = unary[row * 16 + j].token;
    const uint32_t id_count = lanes + candidates * 16;
    hip(hipMemcpyAsync(d->ids, d->candidate_ids.data(), id_count * 4, hipMemcpyHostToDevice, stream()));
    check(light_quant_gather_f32(d->pred_rows, d->ids, d->pred.data, 8, id_count, 256, vocab, nullptr));
    check(light_quant_gather_f32(d->succ_rows, d->ids, d->succ.data, 8, id_count, 256, vocab, nullptr));
    hip(hipMemcpyAsync(d->host_pred.data(), d->pred_rows, (uint64_t)id_count * 256 * 4, hipMemcpyDeviceToHost, stream()));
    hip(hipMemcpyAsync(d->host_succ.data(), d->succ_rows, (uint64_t)id_count * 256 * 4, hipMemcpyDeviceToHost, stream()));
    hip(hipStreamSynchronize(stream()));
    std::mt19937_64 local_rng[3];
    std::vector<light::sampling::proposal> result[3];
    for (uint32_t i = 0; i < lanes; ++i) {
      local_rng[i] = *rngs[i];
      uint32_t previous = i;
      const double penalty = presence_penalties ? presence_penalties[i] : 0;
      light::sampling::history prefix = generated && generated[i] ? *generated[i] : light::sampling::history{};
      const light::sampling::options config{temperatures[i], 1.0, 0, 0.0};
      for (uint32_t local = 0; local < counts[i] - 1; ++local) {
        const uint32_t row = candidate_first[i] + local;
        float scores[16];
        for (uint32_t j = 0; j < 16; ++j) {
          double compatibility = 0;
          const uint32_t index = lanes + row * 16 + j;
          for (uint32_t r = 0; r < 256; ++r)
            compatibility += (double)d->host_pred[(uint64_t)previous * 256 + r] *
                d->host_selector[(uint64_t)row * 256 + r] * d->host_succ[(uint64_t)index * 256 + r];
          scores[j] = (float)(unary[row * 16 + j].score + compatibility -
              (prefix.count(d->candidate_ids[index]) ? penalty : 0.0));
        }
        light::sampling::distribution q;
        require(light::sampling::build_distribution(scores, 16, config, {}, q));
        const uint32_t chosen = light::sampling::draw(q, local_rng[i]);
        previous = lanes + row * 16 + chosen;
        for (auto &value : q) value.token = d->candidate_ids[lanes + row * 16 + value.token];
        result[i].push_back({d->candidate_ids[previous], std::move(q)});
        if (penalty != 0) prefix.insert(d->candidate_ids[previous]);
      }
    }
    for (uint32_t i = 0; i < lanes; ++i) { proposals[i] = std::move(result[i]); *rngs[i] = local_rng[i]; }
    return LIGHT_OK;
  } catch (...) { (void)hipStreamSynchronize(stream()); return error_status(); }
}
