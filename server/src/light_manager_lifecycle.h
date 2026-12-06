#ifndef LIGHT_MANAGER_LIFECYCLE_H
#define LIGHT_MANAGER_LIFECYCLE_H

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

// Pure control logic. The Windows caller owns process handles, health probes,
// persisted pause, and all start/stop operations. No clock or OS calls occur here.
namespace light_manager {

enum class lifecycle_state {
  unloaded, loading, ready, stopping, gaming_blocked, manually_paused, faulted
};
enum class lifecycle_action { none, start, stop, force_stop };

inline const char *state_name(lifecycle_state state) {
  switch (state) {
  case lifecycle_state::unloaded: return "unloaded";
  case lifecycle_state::loading: return "loading";
  case lifecycle_state::ready: return "ready";
  case lifecycle_state::stopping: return "stopping";
  case lifecycle_state::gaming_blocked: return "gaming_blocked";
  case lifecycle_state::manually_paused: return "manually_paused";
  case lifecycle_state::faulted: return "faulted";
  }
  return "faulted";
}

struct lifecycle_config {
  uint64_t idle_ms = 300000;
  uint64_t startup_ms = 180000;
  uint64_t stop_grace_ms = 5000;
  uint64_t game_exit_delay_ms = 60000;
  uint64_t health_grace_ms = 10000;
};

struct lifecycle_input {
  uint64_t now_ms = 0; // Monotonic. Backward samples are clamped to the last time.
  bool demand = false; // New real request pulse; never set for a status poll.
  uint32_t active_requests = 0; // Count actual requests through completion.
  bool process_running = false;
  bool process_ready = false; // Caller also gates admissions on this directly.
  bool game_running = false; // True while any configured game is running.
  bool manually_paused = false; // Authoritative persisted setting from caller.
  bool retry = false; // Manual pulse: clear circuit/backoff and request a load.
  bool start_failed = false; // Optional pulse for a failed process launch.
  bool memory_blocked = false; // Drain before changing a shared memory policy.
  bool retain_pending_demand = true; // GPU overflow is recomputed from the live CPU queue every tick.
};

struct lifecycle_output {
  lifecycle_state state = lifecycle_state::unloaded;
  lifecycle_action action = lifecycle_action::none;
  uint64_t deadline_ms = 0; // Absolute; zero means no timed transition is pending.
  uint32_t consecutive_failures = 0;
  bool circuit_open = false;
  const char *reason = "awaiting_demand";
};

class lifecycle {
public:
  explicit lifecycle(lifecycle_config config = {}) : config_(config) {}

  // Keep current work, idle history, and timers already in progress intact.
  void reconfigure(lifecycle_config config) { config_ = config; }
  void reset_failures() {
    failures_ = startup_failure_count_ = 0;
    circuit_open_ = fault_active_ = false;
    retry_deadline_ = 0;
  }

  bool game_priority_active() const {
    return game_was_running_ || last_now_ < game_exit_deadline_;
  }

  lifecycle_output update(const lifecycle_input &in) {
    const uint64_t now = (std::max)(last_now_, in.now_ms);
    last_now_ = now;
    observe_games(in.game_running, now);
    const bool gaming = game_priority_active();
    const bool blocked = gaming || in.manually_paused;
    if (blocked) return update_blocked(in, now, gaming);

    if (state_ == lifecycle_state::gaming_blocked ||
        state_ == lifecycle_state::manually_paused) {
      state_ = lifecycle_state::unloaded;
      reason_ = "awaiting_demand";
    }
    if (!in.retain_pending_demand) pending_demand_ = false;
    if (in.retry) {
      reset_failures();
      pending_demand_ = true;
    }
    pending_demand_ = pending_demand_ || in.demand;

    if (in.memory_blocked && state_ != lifecycle_state::stopping) {
      reason_ = in.process_running ? "memory_policy_draining" : "memory_policy_wait";
      if (in.process_running && !in.active_requests) return begin_stop(now, "memory_policy_change");
      if (!in.process_running) state_ = lifecycle_state::unloaded;
      return output();
    }

    if (state_ == lifecycle_state::stopping) {
      if (in.process_running) return continue_stopping(now);
      state_ = fault_active_ ? lifecycle_state::faulted : lifecycle_state::unloaded;
      reason_ = fault_active_ ? "awaiting_retry_demand" : "awaiting_demand";
    }
    if (state_ == lifecycle_state::loading) return update_loading(in, now);
    if (state_ == lifecycle_state::ready) return update_ready(in, now);

    // An unexpected remaining child must stop before a new child can start.
    if (in.process_running) return begin_stop(now, "unexpected_process");
    if (circuit_open_) {
      if (pending_demand_) {
        state_ = lifecycle_state::faulted;
        reason_ = "startup_circuit_open_manual_retry_required";
        pending_demand_ = false;
      }
      return output();
    }
    if (pending_demand_ && now >= retry_deadline_) {
      pending_demand_ = false;
      seen_running_ = fault_active_ = idle_tracking_ = false;
      state_ = lifecycle_state::loading;
      reason_ = "demand_start";
      startup_deadline_ = after(now, config_.startup_ms);
      return output(lifecycle_action::start);
    }
    if (state_ == lifecycle_state::faulted)
      reason_ = now < retry_deadline_ ? "failure_backoff" : "awaiting_retry_demand";
    return output();
  }

private:
  static uint64_t after(uint64_t now, uint64_t duration) {
    const uint64_t maximum = (std::numeric_limits<uint64_t>::max)();
    return duration > maximum - now ? maximum : now + duration;
  }
  void observe_games(bool running, uint64_t now) {
    if (running) game_exit_deadline_ = 0;
    else if (game_was_running_)
      game_exit_deadline_ = after(now, config_.game_exit_delay_ms);
    game_was_running_ = running;
  }
  lifecycle_output update_blocked(const lifecycle_input &in, uint64_t now,
                                  bool gaming) {
    pending_demand_ = idle_tracking_ = fault_active_ = false;
    retry_deadline_ = 0; // Game/pause cancels pending launch and retry work.
    const char *reason = gaming ? (in.game_running ? "game_running" : "game_exit_cooldown")
                                : "manual_pause";
    if (state_ == lifecycle_state::stopping && in.process_running)
      return continue_stopping(now);
    if (in.process_running || state_ == lifecycle_state::loading)
      return begin_stop(now, reason);
    state_ = gaming ? lifecycle_state::gaming_blocked : lifecycle_state::manually_paused;
    reason_ = reason;
    return output();
  }
  lifecycle_output update_loading(const lifecycle_input &in, uint64_t now) {
    if (in.start_failed)
      return failed(in, now, true, "process_launch_failed");
    if (!in.process_running && seen_running_)
      return failed(in, now, true, "startup_process_exited");
    seen_running_ = seen_running_ || in.process_running;
    if (in.process_running && in.process_ready) {
      state_ = lifecycle_state::ready;
      reason_ = "engine_ready";
      health_unready_ = false;
      pending_demand_ = false;
      idle_tracking_ = in.active_requests == 0;
      idle_since_ = now;
      return output();
    }
    if (now >= startup_deadline_)
      return failed(in, now, true, "startup_timeout");
    return output(); // A start action may precede process-running acknowledgement.
  }
  lifecycle_output update_ready(const lifecycle_input &in, uint64_t now) {
    if (!in.process_running)
      return failed(in, now, false, "unexpected_process_exit");
    // A transient health failure may be a pressure drain or long GPU phase.
    // State stays ready during grace; the caller must still gate new requests
    // on its current health result. A persistent failure requests a safe stop.
    if (!in.process_ready) {
      if (!health_unready_) health_deadline_ = after(now, config_.health_grace_ms);
      health_unready_ = true;
      reason_ = "engine_temporarily_unready";
      if (now >= health_deadline_)
        return failed(in, now, false, "engine_readiness_timeout");
    } else {
      health_unready_ = false;
      reason_ = "engine_ready";
    }
    pending_demand_ = false; // Requests on an existing engine are not reload work.
    if (in.active_requests) {
      idle_tracking_ = false;
      return output();
    }
    if (!idle_tracking_) {
      idle_tracking_ = true;
      idle_since_ = now;
    }
    if (now >= after(idle_since_, config_.idle_ms))
      return begin_stop(now, "idle_timeout");
    return output();
  }
  lifecycle_output begin_stop(uint64_t now, const char *reason) {
    state_ = lifecycle_state::stopping;
    reason_ = reason;
    force_sent_ = idle_tracking_ = health_unready_ = false;
    stop_deadline_ = after(now, config_.stop_grace_ms);
    return output(lifecycle_action::stop);
  }
  lifecycle_output continue_stopping(uint64_t now) {
    if (!force_sent_ && now >= stop_deadline_) {
      force_sent_ = true;
      reason_ = "stop_grace_expired";
      return output(lifecycle_action::force_stop);
    }
    return output();
  }
  void record_startup_failure(uint64_t now) {
    uint32_t retained = 0;
    for (uint32_t i = 0; i < startup_failure_count_; ++i)
      if (now - startup_failures_[i] < 600000)
        startup_failures_[retained++] = startup_failures_[i];
    startup_failure_count_ = retained;
    if (startup_failure_count_ < startup_failures_.size())
      startup_failures_[startup_failure_count_++] = now;
    if (startup_failure_count_ == startup_failures_.size()) circuit_open_ = true;
  }
  lifecycle_output failed(const lifecycle_input &in, uint64_t now,
                          bool startup, const char *reason) {
    if (failures_ < (std::numeric_limits<uint32_t>::max)()) ++failures_;
    static constexpr uint64_t delays[] = {5000, 10000, 20000, 40000, 60000};
    retry_deadline_ = after(now, delays[(std::min)(failures_ - 1u, 4u)]);
    if (startup) record_startup_failure(now);
    fault_active_ = true;
    idle_tracking_ = false;
    state_ = lifecycle_state::faulted;
    reason_ = circuit_open_ ? "startup_circuit_open_manual_retry_required" : reason;
    if (in.process_running) return begin_stop(now, reason_);
    return output();
  }
  lifecycle_output output(lifecycle_action action = lifecycle_action::none) const {
    uint64_t deadline = 0;
    if (state_ == lifecycle_state::loading) deadline = startup_deadline_;
    else if (state_ == lifecycle_state::stopping && !force_sent_) deadline = stop_deadline_;
    else if (state_ == lifecycle_state::gaming_blocked) deadline = game_exit_deadline_;
    else if (state_ == lifecycle_state::ready && idle_tracking_)
      deadline = after(idle_since_, config_.idle_ms);
    else if (state_ == lifecycle_state::faulted && !circuit_open_ &&
             last_now_ < retry_deadline_) deadline = retry_deadline_;
    if (state_ == lifecycle_state::ready && health_unready_)
      deadline = deadline ? (std::min)(deadline, health_deadline_) : health_deadline_;
    return {state_, action, deadline, failures_, circuit_open_, reason_};
  }

  lifecycle_config config_;
  lifecycle_state state_ = lifecycle_state::unloaded;
  const char *reason_ = "awaiting_demand";
  uint64_t last_now_ = 0, startup_deadline_ = 0, stop_deadline_ = 0;
  uint64_t retry_deadline_ = 0, game_exit_deadline_ = 0, idle_since_ = 0;
  uint64_t health_deadline_ = 0;
  uint32_t failures_ = 0, startup_failure_count_ = 0;
  std::array<uint64_t, 3> startup_failures_{};
  bool pending_demand_ = false, seen_running_ = false, idle_tracking_ = false;
  bool game_was_running_ = false, force_sent_ = false, fault_active_ = false;
  bool circuit_open_ = false;
  bool health_unready_ = false;
};
} // namespace light_manager
#endif
