#pragma once
#include "light_manager_lifecycle.h"
#include "json.hpp"
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace light_manager {
using config_json = nlohmann::json;
inline constexpr const char *timer_fields[] = {
  "idle_ms", "startup_ms", "stop_grace_ms", "game_exit_delay_ms", "health_grace_ms"
};

inline lifecycle_config read_timers(const config_json &value, const config_json &startup_config) {
  if (!value.is_object()) throw std::runtime_error("Manager config must be a JSON object");
  for (const auto *key : timer_fields) {
    if (value.contains(key) && !value.at(key).is_number_unsigned())
      throw std::runtime_error(std::string(key) + " must be a nonnegative integer in milliseconds");
  }
  lifecycle_config timers;
  if (startup_config.value("service_kind",std::string("light"))=="light")
    timers.idle_ms=8ULL*60*60*1000;
  timers.idle_ms=value.value("idle_ms",timers.idle_ms);
  timers.startup_ms=value.value("startup_ms",uint64_t(180000));
  timers.stop_grace_ms=value.value("stop_grace_ms",uint64_t(startup_config.value("test_mode",false)?5000:15000));
  timers.game_exit_delay_ms=value.value("game_exit_delay_ms",uint64_t(60000));
  timers.health_grace_ms=value.value("health_grace_ms",uint64_t(10000));
  return timers;
}

inline config_json read_gpu_policy(const config_json &config, const std::filesystem::path &root) {
  if (!config.contains("gpu_policy_file")) return nullptr;
  std::ifstream input(root / std::filesystem::u8path(config.at("gpu_policy_file").get<std::string>()));
  if (!input) throw std::runtime_error("Cannot read GPU priority policy");
  auto policy = config_json::parse(input);
  if (!policy.is_object() || policy.size() != 8)
    throw std::runtime_error("Invalid GPU priority policy fields");
  for (auto field : {"game_exit_delay_ms", "vision_idle_ms", "handoff_timeout_ms", "text_drain_quiet_ms",
                     "chat_idle_ms", "decision_idle_ms", "decision_gpu_queue_ms"}) {
    if (!policy.contains(field) || !policy[field].is_number_unsigned() || policy[field].get<uint64_t>() > UINT32_MAX)
      throw std::runtime_error(std::string(field) + " must be a nonnegative 32-bit millisecond value");
  }
  if (!policy.value("handoff_timeout_ms", 0u)) throw std::runtime_error("handoff_timeout_ms must be positive");
  const auto vision = policy.value("vision_on_game", std::string());
  if (vision != "cancel" && vision != "finish_active")
    throw std::runtime_error("vision_on_game must be cancel or finish_active");
  return policy;
}

inline lifecycle_config apply_gpu_timers(lifecycle_config timers, const config_json &policy, bool chat) {
  if (policy.is_null()) return timers;
  timers.game_exit_delay_ms = policy.at("game_exit_delay_ms").get<uint64_t>();
  timers.idle_ms = policy.at(chat ? "chat_idle_ms" : "decision_idle_ms").get<uint64_t>();
  return timers;
}

// Read the contents, not only the timestamp: atomic replacements and edits with
// unchanged timestamps must also be detected. Failed reads never replace state.
class config_watch {
public:
  config_watch(std::filesystem::path path, config_json initial, uint64_t now,
               uint64_t interval_ms=600000)
      : path_(std::move(path)), initial_(std::move(initial)), observed_(initial_),
        last_check_(now), interval_ms_(interval_ms) {}
  bool due(uint64_t now) const { return now-last_check_ >= interval_ms_; }
  bool poll(uint64_t now, lifecycle_config &timers) {
    if (!due(now)) return false;
    last_check_=now;
    std::ifstream file(path_);
    if (!file) throw std::runtime_error("Cannot read manager config");
    auto candidate=config_json::parse(file);
    auto parsed=read_timers(candidate,initial_);
    if (candidate==observed_) return false;
    observed_=std::move(candidate);
    timers=parsed;
    return true;
  }
  config_json restart_fields() const {
    auto before=initial_, after=observed_;
    for (auto key:timer_fields) { before.erase(key); after.erase(key); }
    config_json fields=config_json::array();
    for (auto it=before.begin();it!=before.end();++it)
      if (!after.contains(it.key()) || after.at(it.key())!=it.value()) fields.push_back(it.key());
    for (auto it=after.begin();it!=after.end();++it)
      if (!before.contains(it.key())) fields.push_back(it.key());
    return fields;
  }
private:
  std::filesystem::path path_;
  config_json initial_, observed_;
  uint64_t last_check_, interval_ms_;
};
}
