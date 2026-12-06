#pragma once
#include "json.hpp"
#include <stdexcept>

namespace light_memory {
using json = nlohmann::json;
inline json defaults() {
  return {{"profile", "shared"}, {"max_context_tokens", 200704},
          {"min_context_tokens", 2048}, {"headroom_mib", 1024},
          {"d1_reserve_mib", 8192}, {"revision", 1}};
}
inline json validate(const json & input, const json & previous) {
  if (!input.is_object()) throw std::invalid_argument("Expected a JSON object");
  auto result = previous;
  for (auto it = input.begin(); it != input.end(); ++it) {
    if (it.key() != "profile" && it.key() != "max_context_tokens" &&
        it.key() != "min_context_tokens" && it.key() != "headroom_mib")
      throw std::invalid_argument("Unknown or read-only memory policy field: " + it.key());
    result[it.key()] = it.value();
  }
  if (!result["profile"].is_string() ||
      (result["profile"] != "shared" && result["profile"] != "completions" &&
       result["profile"] != "object3d"))
    throw std::invalid_argument("profile must be shared, completions, or object3d");
  for (auto key : {"min_context_tokens", "max_context_tokens", "headroom_mib"})
    if (!result[key].is_number_integer() || result[key].get<int64_t>() < 0)
      throw std::invalid_argument(std::string(key) + " must be a nonnegative integer");
  auto minimum = result["min_context_tokens"].get<int64_t>();
  auto maximum = result["max_context_tokens"].get<int64_t>();
  auto headroom = result["headroom_mib"].get<int64_t>();
  if (minimum < 2048 || maximum > 200704 || minimum > maximum || minimum % 256 || maximum % 256)
    throw std::invalid_argument("Context bounds must be multiples of 256 within 2048..200704");
  if (headroom < 1024 || headroom > 16384)
    throw std::invalid_argument("headroom_mib must be within 1024..16384");
  return result;
}
}
