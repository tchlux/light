#pragma once
#include "ggml-backend.h"
#include "json.hpp"
#include <chrono>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace inkling {
// Diagnostic mode fences individual graph nodes. These timings exclude normal
// graph fusion.
struct graph_profile {
  using timer = std::chrono::steady_clock;
  struct timing {
    int64_t ns = 0;
    int calls = 0;
  };
  std::map<std::string, timing> groups;
  std::map<std::string, std::vector<int32_t>> routes;
  std::set<int> seen;
  timer::time_point begin;
  bool measure = false;
  void start(int width) {
    measure = seen.insert(width).second;
    if (measure) {
      groups.clear();
      routes.clear();
    }
  }
  static bool observe(ggml_tensor *t, bool ask, void *data) {
    auto &p = *static_cast<graph_profile *>(data);
    if (!p.measure)
      return false;
    if (ask) {
      p.begin = timer::now();
      return true;
    }
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                  timer::now() - p.begin)
                  .count();
    std::string op = ggml_op_name(t->op);
    if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
      const auto *w = t->src[0];
      op += "/" + std::string(ggml_type_name(w->type)) + "/" +
            std::to_string(w->ne[0]) + "x" + std::to_string(w->ne[1]);
    }
    auto &group = p.groups[op];
    group.ns += ns;
    ++group.calls;
    std::string name = t->name;
    if (t->type == GGML_TYPE_I32 && name.rfind("ffn_moe_topk", 0) == 0 &&
        t->ne[0] == 8) {
      std::vector<int32_t> first(8);
      ggml_backend_tensor_get(t, first.data(), 0, 8 * sizeof(int32_t));
      p.routes[name] = std::move(first);
    }
    return true;
  }
  nlohmann::json result(int width) {
    nlohmann::json rows = nlohmann::json::object();
    for (const auto &g : groups)
      rows[g.first] = {{"calls", g.second.calls}, {"ns", g.second.ns}};
    return {{"decode_width", width},
            {"ops", rows},
            {"first_token_experts", routes}};
  }
};
} // namespace inkling
