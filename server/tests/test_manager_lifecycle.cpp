#include "light_manager_lifecycle.h"
#include <cassert>
#include <cstring>
#include <limits>

using namespace light_manager;
using state = lifecycle_state;
using action = lifecycle_action;

struct fixture {
  lifecycle controller;
  lifecycle_input in{};
  lifecycle_output tick(uint64_t now) {
    in.now_ms = now;
    const auto out = controller.update(in);
    in.demand = in.retry = in.start_failed = false;
    return out;
  }
  void load(uint64_t now) {
    in.demand = true;
    auto out = tick(now);
    assert(out.state == state::loading && out.action == action::start);
    assert(out.deadline_ms == now + 180000);
    // The process launcher can acknowledge on a later control iteration.
    assert(tick(now + 1).state == state::loading);
    in.process_running = true;
    assert(tick(now + 2).state == state::loading);
    in.process_ready = true;
    out = tick(now + 3);
    assert(out.state == state::ready && out.action == action::none);
  }
};

static void demand_and_idle() {
  fixture f;
  assert(f.tick(0).state == state::unloaded);
  assert(f.tick(1000000).action == action::none); // Polls cannot load.
  f.load(1000001);
  const uint64_t idle_end = 1300004;
  auto out = f.tick(1100000);
  assert(out.deadline_ms == idle_end);
  f.in.demand = true; // A rejected request/load pulse is not active work.
  assert(f.tick(1200000).deadline_ms == idle_end);
  assert(f.tick(idle_end - 1).state == state::ready);
  out = f.tick(idle_end);
  assert(out.state == state::stopping && out.action == action::stop);
  assert(std::strcmp(out.reason, "idle_timeout") == 0);
  assert(out.deadline_ms == idle_end + 5000);
  assert(f.tick(idle_end + 4999).action == action::none);
  assert(f.tick(idle_end + 5000).action == action::force_stop);
  assert(f.tick(idle_end + 5001).action == action::none); // One force request.
  f.in.process_running = f.in.process_ready = false;
  out = f.tick(idle_end + 5002);
  assert(out.state == state::unloaded && out.consecutive_failures == 0);
  assert(f.tick(idle_end + 1000000).action == action::none);
}

static void active_requests_control_idle() {
  fixture f;
  f.in.active_requests = 2;
  f.load(0);
  assert(f.tick(400000).state == state::ready);
  assert(f.tick(400001).deadline_ms == 0);
  f.in.active_requests = 1;
  assert(f.tick(600000).deadline_ms == 0);
  f.in.active_requests = 0;
  assert(f.tick(600001).deadline_ms == 900001);
  f.in.active_requests = 1;
  assert(f.tick(800000).deadline_ms == 0);
  f.in.active_requests = 0;
  assert(f.tick(800001).deadline_ms == 1100001);
  assert(f.tick(1100000).state == state::ready);
  assert(f.tick(1100001).action == action::stop);
}

static void reload_preserves_idle_and_active_work() {
  fixture f;
  f.load(0);
  lifecycle_config timers;
  timers.idle_ms=1800000;
  f.controller.reconfigure(timers);
  assert(f.tick(300003).state == state::ready);
  assert(f.tick(300004).deadline_ms == 1800003);
  timers.idle_ms=1000;
  f.controller.reconfigure(timers);
  f.in.active_requests=1;
  assert(f.tick(300005).state == state::ready);
  f.in.active_requests=0;
  assert(f.tick(300006).deadline_ms == 301006);
  assert(f.tick(301006).action == action::stop);

  fixture idle;
  idle.load(0);
  idle.controller.reconfigure(timers);
  assert(idle.tick(1003).action == action::stop);
}

static void gaming_cancels_and_cools_down() {
  fixture f;
  f.in.demand = true;
  assert(f.tick(0).action == action::start);
  f.in.game_running = true;
  auto out = f.tick(1);
  assert(out.action == action::stop && out.state == state::stopping);
  // Also cancel a launch that has not acknowledged process_running yet.
  out = f.tick(2);
  assert(out.state == state::gaming_blocked && out.consecutive_failures == 0);
  f.in.demand = true;
  assert(f.tick(500).action == action::none);
  f.in.game_running = false;
  out = f.tick(1000);
  assert(out.deadline_ms == 61000);
  f.in.demand = true;
  assert(f.tick(60000).state == state::gaming_blocked);
  f.in.game_running = true; // Another game restarts the last-game-exit delay.
  assert(f.tick(60500).deadline_ms == 0);
  f.in.game_running = false;
  assert(f.tick(70000).deadline_ms == 130000);
  assert(f.tick(129999).state == state::gaming_blocked);
  out = f.tick(130000);
  assert(out.state == state::unloaded && out.action == action::none);
  assert(!f.controller.game_priority_active());
  assert(f.tick(200000).action == action::none); // Never auto-reload after gaming.
  f.load(200001);
  f.in.active_requests = 2;
  f.in.game_running = true;
  assert(f.tick(200010).action == action::stop);
  f.in.game_running = false;
  assert(f.tick(200011).state == state::stopping);
  assert(f.controller.game_priority_active());
  f.in.process_running = f.in.process_ready = false;
  out = f.tick(200012);
  assert(out.state == state::gaming_blocked && out.consecutive_failures == 0);
}

static void persisted_pause() {
  fixture f;
  f.in.manually_paused = true;
  f.in.demand = f.in.retry = true;
  auto out = f.tick(0);
  assert(out.state == state::manually_paused && out.action == action::none);
  f.in.manually_paused = false;
  assert(f.tick(1).state == state::unloaded);
  assert(f.tick(2).action == action::none);
  f.load(3);
  f.in.manually_paused = true;
  assert(f.tick(10).action == action::stop);
  f.in.process_running = f.in.process_ready = false;
  out = f.tick(11);
  assert(out.state == state::manually_paused && out.consecutive_failures == 0);
  // A newly constructed controller still respects the caller's persisted flag.
  lifecycle restarted;
  assert(restarted.update(f.in).state == state::manually_paused);
  f.in.manually_paused = false;
  assert(f.tick(12).action == action::none);
}

static void startup_timeout_and_acknowledgement() {
  fixture f;
  f.in.demand = true;
  assert(f.tick(0).action == action::start);
  assert(f.tick(179999).state == state::loading);
  auto out = f.tick(180000);
  assert(out.state == state::faulted && out.action == action::none);
  assert(out.consecutive_failures == 1 && out.deadline_ms == 185000);
  f.in.demand = true;
  assert(f.tick(180001).action == action::none);
  assert(f.tick(184999).action == action::none);
  assert(f.tick(185000).action == action::start); // Latched real demand.
  f.in.process_running = true;
  assert(f.tick(185001).state == state::loading);
  out = f.tick(365000);
  assert(out.state == state::stopping && out.action == action::stop);
  assert(out.consecutive_failures == 2);
  assert(f.tick(365001).consecutive_failures == 2); // Timeout is counted once.
  f.in.process_running = false;
  out = f.tick(365002);
  assert(out.state == state::faulted && out.action == action::none);

  fixture launched;
  launched.in.demand = true;
  assert(launched.tick(0).action == action::start);
  launched.in.process_running = true;
  assert(launched.tick(1).state == state::loading);
  launched.in.process_running = false;
  out = launched.tick(2);
  assert(out.state == state::faulted && out.consecutive_failures == 1);
}

static void demand_backoff_and_game_cancellation() {
  fixture f;
  uint64_t now = 0;
  const uint64_t expected[] = {5000, 10000, 20000, 40000, 60000, 60000};
  for (uint32_t i = 0; i < 6; ++i) {
    f.load(now);
    now += 4;
    f.in.process_running = f.in.process_ready = false;
    auto out = f.tick(now);
    assert(out.state == state::faulted && out.consecutive_failures == i + 1);
    assert(out.deadline_ms == now + expected[i] && !out.circuit_open);
    assert(f.tick(now + expected[i]).action == action::none); // Demand-only retry.
    now += expected[i] + 1;
  }
  // A pending demand during backoff is cancelled when a game starts.
  f.in.demand = true;
  assert(f.tick(now).action == action::start);
  f.in.start_failed = true;
  assert(f.tick(now + 1).state == state::faulted);
  f.in.demand = true;
  assert(f.tick(now + 2).action == action::none);
  f.in.game_running = true;
  assert(f.tick(now + 3).state == state::gaming_blocked);
  f.in.game_running = false;
  assert(f.tick(now + 4).state == state::gaming_blocked);
  const auto out = f.tick(now + 60004);
  assert(out.state == state::unloaded && out.action == action::none);
}

static void startup_circuit_and_manual_retry() {
  fixture f;
  uint64_t now = 0;
  for (uint32_t i = 0; i < 3; ++i) {
    f.in.demand = true;
    assert(f.tick(now).action == action::start);
    f.in.start_failed = true;
    const auto out = f.tick(now + 1);
    assert(out.consecutive_failures == i + 1);
    assert(out.circuit_open == (i == 2));
    now += i == 0 ? 5001 : 10001;
  }
  f.in.demand = true;
  auto out = f.tick(1000000);
  assert(out.state == state::faulted && out.circuit_open && out.action == action::none);
  f.in.retry = true;
  out = f.tick(1000001);
  assert(out.state == state::loading && out.action == action::start);
  assert(!out.circuit_open && out.consecutive_failures == 0);
}

static void startup_failure_window() {
  fixture f;
  const uint64_t starts[] = {0, 600000, 610001};
  for (uint64_t now : starts) {
    f.in.demand = true;
    assert(f.tick(now).action == action::start);
    f.in.start_failed = true;
    assert(!f.tick(now + 1).circuit_open);
  }
  f.in.demand = true;
  assert(f.tick(630002).action == action::start);
  f.in.start_failed = true;
  assert(f.tick(630003).circuit_open);
}

static void readiness_grace() {
  fixture f;
  f.load(0);
  f.in.process_ready = false;
  auto out = f.tick(100);
  assert(out.state == state::ready && out.action == action::none);
  assert(out.deadline_ms == 10100);
  f.in.process_ready = true;
  assert(f.tick(10099).state == state::ready);
  f.in.process_ready = false;
  assert(f.tick(11000).deadline_ms == 21000);
  assert(f.tick(20999).action == action::none);
  out = f.tick(21000);
  assert(out.state == state::stopping && out.action == action::stop);
  assert(out.consecutive_failures == 1 && !out.circuit_open);
  f.in.process_running = false;
  assert(f.tick(21001).state == state::faulted);
}

static void clock_boundaries_and_names() {
  fixture f;
  f.in.demand = true;
  assert(f.tick(100).deadline_ms == 180100);
  assert(f.tick(0).deadline_ms == 180100); // A clock rollback cannot expire a timer.
  assert(f.tick(180099).state == state::loading);
  assert(f.tick(180100).state == state::faulted);
  lifecycle c;
  lifecycle_input in{};
  in.now_ms = std::numeric_limits<uint64_t>::max() - 10;
  in.demand = true;
  assert(c.update(in).deadline_ms == std::numeric_limits<uint64_t>::max());
  assert(std::strcmp(state_name(state::unloaded), "unloaded") == 0);
  assert(std::strcmp(state_name(state::gaming_blocked), "gaming_blocked") == 0);
  assert(std::strcmp(state_name(state::faulted), "faulted") == 0);
}

static void gpu_demand_expires_with_the_cpu_queue() {
  fixture f;
  f.in.retain_pending_demand = false;
  f.in.demand = f.in.memory_blocked = true;
  assert(f.tick(1).action == action::none);
  f.in.memory_blocked = false;
  assert(f.tick(2).action == action::none);
  f.in.demand = true;
  assert(f.tick(3).action == action::start);
}

int main() {
  gpu_demand_expires_with_the_cpu_queue();
  demand_and_idle();
  active_requests_control_idle();
  reload_preserves_idle_and_active_work();
  gaming_cancels_and_cools_down();
  persisted_pause();
  startup_timeout_and_acknowledgement();
  demand_backoff_and_game_cancellation();
  startup_circuit_and_manual_retry();
  startup_failure_window();
  readiness_grace();
  clock_boundaries_and_names();
}
