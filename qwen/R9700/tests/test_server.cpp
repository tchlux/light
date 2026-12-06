#include "light_server.h"
#include <cassert>
#include <cstring>
#include <memory>
static light_status mover(void *, uint32_t, uint32_t, uint32_t) {
  return LIGHT_OK;
}
static void test_lane_priority() {
  light_server_config config{};
  light_server_config_default(&config);
  auto s = std::make_unique<light_server>();
  assert(light_server_init(s.get(), &config) == LIGHT_OK);
  uint64_t first, second, third, admitted, victim;
  for (auto *id : {&first, &second}) {
    assert(light_server_submit(s.get(), 10, 10, 0, 1, id) == LIGHT_OK);
    assert(light_server_admit(s.get(), 2, &admitted) == LIGHT_OK && admitted == *id);
    assert(light_server_set_state(s.get(), *id, LIGHT_REQUEST_PREFILLING, 3) == LIGHT_OK);
    assert(light_server_set_state(s.get(), *id, LIGHT_REQUEST_DECODING, 4) == LIGHT_OK);
  }
  assert(light_server_submit(s.get(), 10, 10, 0, 5, &third) == LIGHT_OK);
  assert(light_server_plan_admission(s.get(), 2, true, true, &victim, 0) == 0 && !victim);
  assert(light_server_set_priority(s.get(), third, 1) == LIGHT_OK);
  assert(light_server_plan_admission(s.get(), 3, true, true, &victim, 0) == third && !victim);
  assert(light_server_plan_admission(s.get(), 2, true, true, &victim, 0) == third && victim == second);
  assert(light_server_set_priority(s.get(), second, 2) == LIGHT_OK);
  assert(light_server_plan_admission(s.get(), 2, true, true, &victim, 0) == third && victim == first);
}
static void test_shared_allocation() {
  light_server_config config{};
  light_server_config_default(&config);
  config.kv_capacity_tokens = 8192;
  auto s = std::make_unique<light_server>();
  assert(light_server_init(s.get(), &config) == LIGHT_OK);
  constexpr uint32_t prefix = 4096, tail = 1024;
  assert(light_context_allocate(&s->allocator, prefix, &s->shared_base) == LIGHT_OK);
  s->shared_tokens = prefix;
  uint64_t ids[3]{}, got{};
  for (unsigned i = 0; i < 3; ++i) {
    assert(light_server_submit_budget(s.get(), prefix + 1, tail - 1, prefix + tail,
                                      i, 10 + i, &ids[i]) == LIGHT_OK);
    s->requests[i].shared_tokens = prefix;
    assert(light_server_admit(s.get(), 20 + i, &got) == LIGHT_OK && got == ids[i]);
    assert(light_server_set_state(s.get(), got, LIGHT_REQUEST_PREFILLING, 30 + i) == LIGHT_OK);
    assert(light_server_set_state(s.get(), got, LIGHT_REQUEST_DECODING, 40 + i) == LIGHT_OK);
  }
  assert(light_context_free_tokens(&s->allocator) == tail);
  assert(light_server_compact_for(s.get(), tail, mover, nullptr, 0) == LIGHT_ERR_BUSY);
  assert(light_server_pause_safe(s.get(), ids[1], 50) == LIGHT_OK);
  assert(s->requests[1].shared_tokens == 0 && light_context_free_tokens(&s->allocator) == 2 * tail);
  for (auto id : ids) {
    assert(light_server_cancel(s.get(), id) == LIGHT_OK);
    assert(light_server_reap_safe(s.get(), id, 60) == LIGHT_OK);
  }
  assert(light_context_free_tokens(&s->allocator) == config.kv_capacity_tokens - prefix);
  assert(light_context_release(&s->allocator, s->shared_base, prefix) == LIGHT_OK);
  assert(light_server_kv_high_water(s.get()) == 0);
}
static void test_resize() {
  light_server_config c{};
  light_server_config_default(&c);
  assert(c.kv_capacity_tokens == LIGHT_CONTEXT_ARENA_TOKENS);
  auto s = std::make_unique<light_server>();
  c.kv_capacity_tokens = 0u;
  assert(light_server_init(s.get(), &c) == LIGHT_OK);
  assert(s->allocator.capacity_tokens == LIGHT_CONTEXT_ARENA_TOKENS);
  c.kv_capacity_tokens = 1025u;
  assert(light_server_init(s.get(), &c) == LIGHT_ERR_ARGUMENT);
  c.kv_capacity_tokens = LIGHT_CONTEXT_ARENA_TOKENS + 256u;
  assert(light_server_init(s.get(), &c) == LIGHT_ERR_ARGUMENT);
  c.kv_capacity_tokens = 2048u;
  assert(light_server_init(s.get(), &c) == LIGHT_OK);
  uint64_t first = 0u, second = 0u, queued = 0u, got = 0u;
  assert(light_server_submit_budget(s.get(), 1u, 1u, 2049u, 0u, 1u, &got) ==
         LIGHT_ERR_NOMEM);
  assert(light_server_submit_budget(s.get(), 1u, 1u, 512u, 0u, 1u, &first) ==
         LIGHT_OK);
  assert(light_server_submit_budget(s.get(), 1u, 1u, 512u, 0u, 2u, &second) ==
         LIGHT_OK);
  assert(light_server_kv_high_water(s.get()) == 0u);
  assert(light_server_admit(s.get(), 3u, &got) == LIGHT_OK && got == first);
  assert(light_server_admit(s.get(), 4u, &got) == LIGHT_OK && got == second);
  assert(light_server_kv_high_water(s.get()) == 1024u);
  assert(light_server_submit_budget(s.get(), 1u, 1u, 1536u, 0u, 5u, &queued) ==
         LIGHT_OK);
  assert(light_server_kv_high_water(s.get()) == 1024u);
  const auto queued_before = *light_server_find(s.get(), queued);
  auto before = std::make_unique<light_server>(*s);
  // The free tail can shrink, but not below a queued request's reservation.
  assert(light_server_can_resize_kv(s.get(), 1024u) == LIGHT_ERR_BUSY);
  assert(light_server_resize_kv(s.get(), 1024u) == LIGHT_ERR_BUSY);
  assert(std::memcmp(s.get(), before.get(), sizeof(*s)) == 0);
  assert(light_server_can_resize_kv(s.get(), 1536u) == LIGHT_OK);
  assert(std::memcmp(s.get(), before.get(), sizeof(*s)) == 0);
  assert(light_server_resize_kv(s.get(), 1536u) == LIGHT_OK);
  assert(std::memcmp(light_server_find(s.get(), queued), &queued_before,
                     sizeof(queued_before)) == 0);
  light_server_metrics m{};
  assert(light_server_metrics_get(s.get(), 6u, &m) == LIGHT_OK);
  assert(m.kv_total_tokens == 1536u && m.kv_free_tokens == 512u &&
         m.kv_high_water_tokens == 1024u && m.queued_blocked_count == 1u);
  assert(light_server_admit(s.get(), 7u, &got) == LIGHT_ERR_BUSY);
  assert(light_server_resize_kv(s.get(), 3072u) == LIGHT_OK);
  assert(s->config.kv_capacity_tokens == 3072u);
  assert(s->config.context_limits.request_tokens == LIGHT_CONTEXT_ARENA_TOKENS);
  assert(light_server_admit(s.get(), 8u, &got) == LIGHT_OK && got == queued);
  assert(light_server_kv_high_water(s.get()) == 2560u);
  assert(light_server_cancel(s.get(), queued) == LIGHT_OK);
  assert(light_server_reap_safe(s.get(), queued, 9u) == LIGHT_OK);
  assert(light_server_cancel(s.get(), first) == LIGHT_OK);
  assert(light_server_reap_safe(s.get(), first, 10u) == LIGHT_OK);
  *before = *s;
  assert(light_server_resize_kv(s.get(), 512u) == LIGHT_ERR_BUSY);
  assert(std::memcmp(s.get(), before.get(), sizeof(*s)) == 0);
  // Existing compaction moves the remaining reservation below the target.
  assert(light_server_compact(s.get(), mover, nullptr, 1u) == LIGHT_OK);
  assert(light_server_kv_high_water(s.get()) == 512u);
  assert(light_server_resize_kv(s.get(), 512u) == LIGHT_OK);
  assert(light_server_metrics_get(s.get(), 11u, &m) == LIGHT_OK);
  assert(m.kv_total_tokens == 512u && m.kv_free_tokens == 0u &&
         m.kv_high_water_tokens == 512u && m.compaction_count == 1u);
  *before = *s;
  assert(light_server_resize_kv(s.get(), 513u) == LIGHT_ERR_ARGUMENT);
  assert(std::memcmp(s.get(), before.get(), sizeof(*s)) == 0);
  assert(light_server_submit_budget(s.get(), 1u, 1u, 768u, 0u, 12u, &got) ==
         LIGHT_ERR_NOMEM);
  assert(light_server_set_state(s.get(), second, LIGHT_REQUEST_PREFILLING,
                                13u) == LIGHT_OK);
  assert(light_server_set_state(s.get(), second, LIGHT_REQUEST_FAILED,
                                14u) == LIGHT_OK);
  // Terminal does not mean safely released: the allocator still owns the tail.
  assert(light_server_kv_high_water(s.get()) == 512u);
  assert(light_server_resize_kv(s.get(), 256u) == LIGHT_ERR_BUSY);
  assert(light_server_reap_safe(s.get(), second, 15u) == LIGHT_OK);
  assert(light_server_shutdown(s.get(), 16u) == LIGHT_OK);
  assert(light_server_kv_high_water(s.get()) == 0u);
  assert(light_server_resize_kv(s.get(), 256u) == LIGHT_OK);
  assert(light_server_can_resize_kv(nullptr, 256u) == LIGHT_ERR_ARGUMENT);
  assert(light_server_kv_high_water(nullptr) == 0u);
}
static void test_full_queue() {
  light_server_config config{};
  light_server_config_default(&config);
  auto server = std::make_unique<light_server>();
  assert(light_server_init(server.get(), &config) == LIGHT_OK);
  uint64_t id = 0, admitted = 0;
  for (unsigned i = 0; i < LIGHT_MAX_ROWS; ++i) {
    assert(light_server_submit(server.get(), 1, 1, 0, i + 1, &id) == LIGHT_OK);
    assert(light_server_admit(server.get(), i + 1, &admitted) == LIGHT_OK && admitted == id);
  }
  for (unsigned i = 0; i < 1024; ++i)
    assert(light_server_submit(server.get(), 1, 1, 0, 10, &id) == LIGHT_OK);
  assert(light_server_submit(server.get(), 1, 1, 0, 10, &id) == LIGHT_ERR_BUSY);
}
static light_status relayout(void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {
  return LIGHT_OK;
}
static void test_output_blocks() {
  auto s = std::make_unique<light_server>();
  light_server_config c{};
  light_server_config_default(&c);
  c.kv_capacity_tokens = 98304;
  assert(light_server_init(s.get(), &c) == LIGHT_OK);
  uint64_t first, second, got;
  assert(light_server_submit_elastic(s.get(), 5686, 92619, 0, 1, &first) == LIGHT_ERR_NOMEM);
  assert(light_server_submit_elastic(s.get(), 5686, 92618, 0, 1, &first) == LIGHT_OK);
  const auto &r = *light_server_find(s.get(), first);
  assert(r.descriptor.requested_tokens == 6710 && r.descriptor.reserved_tokens == 6912);
  assert(r.descriptor.max_generated_tokens == 92618);
  assert(light_server_can_resize_kv(s.get(), 8192) == LIGHT_ERR_BUSY);
  assert(light_server_submit_budget(s.get(), 1, 100, 98304 - 6912, 0, 2, &second) == LIGHT_OK);
  for (auto id : {first, second}) {
    assert(light_server_admit(s.get(), 3, &got) == LIGHT_OK && got == id);
    assert(light_server_set_state(s.get(), id, LIGHT_REQUEST_PREFILLING, 4) == LIGHT_OK);
    assert(light_server_set_state(s.get(), id, LIGHT_REQUEST_DECODING, 5) == LIGHT_OK);
  }
  assert(light_server_record_generation(s.get(), first, 6710, 1024) == LIGHT_OK);
  assert(light_server_grow_output(s.get(), first, relayout, nullptr) == LIGHT_ERR_BUSY);
  assert(r.descriptor.reserved_tokens == 6912 && !light_context_free_tokens(&s->allocator));
  assert(light_server_growth_victim(s.get()) == second);
  assert(light_server_set_priority(s.get(), second, 1) == LIGHT_OK);
  assert(light_server_growth_victim(s.get()) == first);
  assert(light_server_pause_safe(s.get(), first, 6) == LIGHT_OK);
  assert(light_server_grow_output(s.get(), first, relayout, nullptr) == LIGHT_OK);
  assert(r.descriptor.requested_tokens == 7734 && r.descriptor.reserved_tokens == 7936);
  assert(light_server_admit(s.get(), 7, &got) == LIGHT_ERR_BUSY);
  assert(light_server_set_state(s.get(), second, LIGHT_REQUEST_COMPLETED, 8) == LIGHT_OK);
  assert(light_server_reap_safe(s.get(), second, 8) == LIGHT_OK);
  assert(light_server_admit(s.get(), 9, &got) == LIGHT_OK && got == first);
  assert(light_server_set_state(s.get(), first, LIGHT_REQUEST_PREFILLING, 10) == LIGHT_OK);
  assert(light_server_set_state(s.get(), first, LIGHT_REQUEST_DECODING, 11) == LIGHT_OK);
  while (r.descriptor.requested_tokens < 98304)
    assert(light_server_grow_output(s.get(), first, relayout, nullptr) == LIGHT_OK);
  assert(r.descriptor.reserved_tokens == 98304 && !light_context_free_tokens(&s->allocator));
  assert(light_server_grow_output(s.get(), first, relayout, nullptr) == LIGHT_ERR_STATE);
  assert(light_server_shutdown(s.get(), 12) == LIGHT_OK);
  assert(light_context_free_tokens(&s->allocator) == 98304);
}
static void test_fragmented_growth() {
  auto s = std::make_unique<light_server>();
  light_server_config c{};
  light_server_config_default(&c);
  c.kv_capacity_tokens = 4096;
  assert(light_server_init(s.get(), &c) == LIGHT_OK);
  uint64_t id, other;
  assert(light_server_submit_elastic(s.get(), 512, 3584, 0, 1, &id) == LIGHT_OK);
  assert(light_server_admit_request(s.get(), 2, id) == LIGHT_OK);
  assert(light_server_set_state(s.get(), id, LIGHT_REQUEST_PREFILLING, 3) == LIGHT_OK);
  assert(light_server_set_state(s.get(), id, LIGHT_REQUEST_DECODING, 4) == LIGHT_OK);
  assert(light_server_record_generation(s.get(), id, 1536, 1024) == LIGHT_OK);
  assert(light_context_allocate(&s->allocator, 256, &s->shared_base) == LIGHT_OK);
  s->shared_tokens = 256;
  assert(light_server_submit_budget(s.get(), 300, 100, 1280, 0, 5, &other) == LIGHT_OK);
  s->requests[1].shared_tokens = 256;
  assert(light_server_admit_request(s.get(), 6, other) == LIGHT_OK);
  unsigned calls = 0;
  auto inject_failure = [](void *user, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {
    return ++*static_cast<unsigned *>(user) == 2 ? LIGHT_ERR_IO : LIGHT_OK;
  };
  auto before = std::make_unique<light_server>(*s);
  assert(light_server_grow_output(s.get(), id, inject_failure, &calls) == LIGHT_ERR_IO);
  assert(calls == 2 && std::memcmp(s.get(), before.get(), sizeof(*s)) == 0);
  assert(light_server_grow_output(s.get(), id, relayout, nullptr) == LIGHT_OK);
  assert(s->requests[0].descriptor.reserved_tokens == 2560);
  assert(s->shared_base == 2816 && s->requests[1].descriptor.kv_base == 3072);
  assert(light_context_free_tokens(&s->allocator) == 256);
  assert(light_server_shutdown(s.get(), 7) == LIGHT_OK);
  assert(light_context_free_tokens(&s->allocator) == 3840);
}
int main() {
  test_fragmented_growth();
  test_output_blocks();
  test_full_queue();
  test_lane_priority();
  test_shared_allocation();
  {
    auto s = std::make_unique<light_server>();
    light_server_config c{};
    light_server_config_default(&c);
    c.kv_capacity_tokens = 2048u;
    assert(light_server_init(s.get(), &c) == LIGHT_OK);
    uint64_t a=0, b=0, waiter=0, picked=0;
    assert(light_server_submit_budget(s.get(), 10, 2038, 2048, 0, 1, &a) == LIGHT_OK);
    assert(light_server_admit(s.get(), 2, &picked) == LIGHT_OK && picked == a);
    assert(light_server_set_state(s.get(), a, LIGHT_REQUEST_PREFILLING, 3) == LIGHT_OK);
    assert(light_server_set_state(s.get(), a, LIGHT_REQUEST_DECODING, 4) == LIGHT_OK);
    assert(light_server_record_generation(s.get(), a, 20, 10) == LIGHT_OK);
    assert(light_server_submit_budget(s.get(), 10, 2038, 2048, 0, 5, &b) == LIGHT_OK);
    assert(!light_server_plan_admission(s.get(), 8, true, true, &waiter, 0) && !waiter);
    assert(light_server_set_priority(s.get(), b, 1) == LIGHT_OK);
    assert(light_server_plan_admission(s.get(), 8, true, true, &waiter, 0) == b && waiter == a);
    assert(light_server_pause_safe(s.get(), a, 30000000006ull) == LIGHT_OK);
    assert(light_context_free_tokens(&s->allocator) == 2048u);
    assert(light_server_find(s.get(), a)->descriptor.generated_tokens == 10u);
    assert(light_server_admit(s.get(), 30000000007ull, &picked) == LIGHT_OK && picked == b);
    assert(light_server_cancel(s.get(), b) == LIGHT_OK);
    assert(light_server_reap_safe(s.get(), b, 30000000008ull) == LIGHT_OK);
    assert(light_server_admit(s.get(), 30000000009ull, &picked) == LIGHT_OK && picked == a);
    assert(light_server_find(s.get(), a)->descriptor.context_tokens == 20u);
    assert(light_server_init(s.get(), &c) == LIGHT_OK);
    uint64_t older=0, newer=0, blocked=0;
    assert(light_server_submit_budget(s.get(), 10, 502, 512, 0, 1, &older) == LIGHT_OK);
    assert(light_server_submit_budget(s.get(), 10, 502, 512, 0, 2, &newer) == LIGHT_OK);
    for (auto id : {older, newer}) {
      assert(light_server_admit(s.get(), 3, &picked) == LIGHT_OK && picked == id);
      assert(light_server_set_state(s.get(), id, LIGHT_REQUEST_PREFILLING, 4) == LIGHT_OK);
      assert(light_server_set_state(s.get(), id, LIGHT_REQUEST_DECODING, 5) == LIGHT_OK);
    }
    assert(light_server_record_generation(s.get(), older, 20, 10) == LIGHT_OK);
    assert(light_server_record_generation(s.get(), newer, 30, 20) == LIGHT_OK);
    assert(light_server_submit_budget(s.get(), 10, 1526, 1536, 0, 6, &blocked) == LIGHT_OK);
    // The head needs a small range in addition to free KV. It cannot displace an equal-priority owner.
    assert(light_server_set_priority(s.get(), older, 5) == LIGHT_OK);
    assert(light_server_set_priority(s.get(), newer, 5) == LIGHT_OK);
    assert(light_server_set_priority(s.get(), blocked, 4) == LIGHT_OK);
    uint64_t small = 0, last = 0;
    assert(light_server_submit(s.get(), 10, 10, 0, 8, &small) == LIGHT_OK);
    assert(light_server_submit(s.get(), 10, 10, 0, 8, &last) == LIGHT_OK);
    assert(light_server_plan_admission(s.get(), 3, true, true, &waiter, 0) == small && !waiter);
    assert(light_server_set_priority(s.get(), last, 2) == LIGHT_OK);
    assert(light_server_plan_admission(s.get(), 3, true, true, &waiter, 0) == last && !waiter);
    assert(light_server_set_priority(s.get(), newer, 3) == LIGHT_OK);
    assert(light_server_plan_admission(s.get(), 2, true, true, &waiter, 0) == blocked && waiter == newer);
    // A and another lower-priority owner are preemptible, but C still uses a free lane first.
    assert(light_server_plan_admission(s.get(), 3, true, true, &waiter, 0) == last && !waiter);
    // A high-priority request which still cannot fit after all legal pauses must backfill.
    assert(light_server_submit_budget(s.get(), 10, 10, 2048, 0, 9, &last) == LIGHT_OK);
    assert(light_server_set_priority(s.get(), last, 5) == LIGHT_OK);
    assert(light_server_plan_admission(s.get(), 2, true, true, &waiter, 0) == blocked && waiter == newer);
    assert(light_server_set_priority(s.get(), newer, 5) == LIGHT_OK);
    assert(!light_server_plan_admission(s.get(), 2, true, true, &waiter, 0) && !waiter);
    assert(light_server_set_priority(s.get(), older, 0) == LIGHT_OK);
    assert(light_server_set_priority(s.get(), newer, 0) == LIGHT_OK);
    assert(light_server_plan_admission(s.get(), 2, true, true, &waiter, 0) == last && waiter == newer);
    assert(light_server_pause_safe(s.get(), newer, 10) == LIGHT_OK);
    assert(light_server_plan_admission(s.get(), 2, true, true, &waiter, last) == last && waiter == older);
    assert(light_server_pause_safe(s.get(), older, 11) == LIGHT_OK);
    assert(light_server_plan_admission(s.get(), 2, true, true, &waiter, last) == last && !waiter);
    assert(light_server_admit_request(s.get(), 12, last) == LIGHT_OK);
    assert(light_server_cancel(s.get(), last) == LIGHT_OK);
    assert(light_server_set_priority(s.get(), last, 4) == LIGHT_ERR_STATE);
    assert(light_server_reap_safe(s.get(), last, 13) == LIGHT_OK);
    assert(light_server_set_priority(s.get(), older, 5) == LIGHT_OK);
    assert(light_server_set_priority(s.get(), newer, 5) == LIGHT_OK);
    // Both paused requests retain their FIFO rank even after changes and reverse-order pauses.
    assert(light_server_admit(s.get(), 14, &picked) == LIGHT_OK && picked == older);
    assert(light_server_admit(s.get(), 15, &picked) == LIGHT_OK && picked == newer);
    assert(light_server_set_priority(s.get(), 999, 4) == LIGHT_ERR_ARGUMENT);

  }
  test_resize();
  light_server_config c{};
  light_server_config_default(&c);
  assert(c.context_limits.model_tokens == LIGHT_RUNTIME_KV_ARENA_TOKENS);
  assert(c.context_limits.request_tokens == LIGHT_RUNTIME_KV_ARENA_TOKENS);
  assert(LIGHT_CONTEXT_ARENA_TOKENS == LIGHT_RUNTIME_KV_ARENA_TOKENS);
  light_server_config impossible = c;
  impossible.context_limits.model_tokens = LIGHT_CONTEXT_ARENA_TOKENS + 1u;
  impossible.context_limits.request_tokens = LIGHT_CONTEXT_ARENA_TOKENS + 1u;
  auto impossible_server_storage = std::make_unique<light_server>();
  auto &impossible_server = *impossible_server_storage;
  assert(light_server_init(&impossible_server, &impossible) ==
         LIGHT_ERR_ARGUMENT);
  c.context_limits.request_tokens = 65536u;
  c.queue_limit = 16u;
  auto s_storage = std::make_unique<light_server>();
  auto &s = *s_storage;
  assert(light_server_init(&s, &c) == LIGHT_OK);
  uint64_t a = 0, b = 0;
  assert(light_server_submit_budget(&s, 17000u, 100u, 20000u, 1u, 10u, &a) ==
         LIGHT_OK);
  assert(light_server_find(&s, a)->descriptor.reserved_tokens == 20224u);
  assert(light_server_submit_budget(&s, 10u, 10u, 19u, 1u, 10u, &b) ==
         LIGHT_ERR_ARGUMENT);
  assert(light_server_submit(&s, 65000u, 1000u, 1u, 20u, &b) ==
         LIGHT_ERR_NOMEM);
  assert(light_server_submit(&s, 10u, 10u, 1u, 20u, &b) == LIGHT_OK);
  uint64_t got = 0;
  assert(light_server_admit(&s, 30u, &got) == LIGHT_OK && got == a);
  const auto *r = light_server_find(&s, a);
  assert(r->descriptor.kv_base == 0u && r->descriptor.reserved_tokens > 16896u);
  assert(light_server_set_state(&s, a, LIGHT_REQUEST_PREFILLING, 40u) ==
         LIGHT_OK);
  assert(light_server_cancel(&s, a) == LIGHT_OK);
  assert(light_server_reap_safe(&s, a, 50u) == LIGHT_OK);
  assert(light_server_find(&s, a)->descriptor.state == LIGHT_REQUEST_CANCELLED);
  assert(light_server_admit(&s, 60u, &got) == LIGHT_OK && got == b);
  assert(light_server_compact(&s, mover, nullptr, 123u) == LIGHT_OK);
  assert(light_server_shutdown(&s, 70u) == LIGHT_OK);
  light_server_metrics m{};
  assert(light_server_metrics_get(&s, 70u, &m) == LIGHT_OK);
  assert(m.kv_free_tokens == m.kv_total_tokens && m.queue_depth == 0u);

  auto telemetry_storage = std::make_unique<light_server>();
  auto &telemetry = *telemetry_storage;
  assert(light_server_init(&telemetry, &c) == LIGHT_OK);
  uint64_t tq1 = 0u, tq2 = 0u;
  assert(light_server_submit_budget(&telemetry, 100u, 200u, 512u, 0u, 1u,
                                    &tq1) == LIGHT_OK);
  assert(light_server_submit_budget(&telemetry, 200u, 300u, 1024u, 0u, 2u,
                                    &tq2) == LIGHT_OK);
  assert(light_server_cancel(&telemetry, tq2) == LIGHT_OK);
  assert(light_server_metrics_get(&telemetry, 3u, &m) == LIGHT_OK);
  assert(m.queue_depth == 2u && m.runnable_queue_depth == 1u &&
         m.cancelling_queue_depth == 1u && m.queued_prompt_tokens == 100u &&
         m.queued_requested_tokens == 512u &&
         m.queued_reserved_tokens == 512u && m.queued_fit_count == 1u &&
         m.queue_entries_count == 1u &&
         m.queue_entries[0].request_id == tq1 && m.free_lane_slots == 8u);

  auto prefill_failure_storage = std::make_unique<light_server>();
  auto &prefill_failure = *prefill_failure_storage;
  assert(light_server_init(&prefill_failure, &c) == LIGHT_OK);
  uint64_t failed_prefill = 0u;
  assert(light_server_submit_budget(&prefill_failure, 32u, 64u, 1024u, 7u,
                                    80u, &failed_prefill) == LIGHT_OK);
  assert(light_server_admit(&prefill_failure, 81u, &got) == LIGHT_OK);
  assert(light_server_set_state(&prefill_failure, failed_prefill,
                                LIGHT_REQUEST_PREFILLING, 82u) == LIGHT_OK);
  assert(light_server_set_state(&prefill_failure, failed_prefill,
                                LIGHT_REQUEST_FAILED, 83u) == LIGHT_OK);
  assert(light_server_reap_safe(&prefill_failure, failed_prefill, 84u) ==
         LIGHT_OK);
  assert(light_server_metrics_get(&prefill_failure, 85u, &m) == LIGHT_OK);
  assert(m.kv_free_tokens == m.kv_total_tokens && m.admitted_count == 0u);

  auto lifecycle_storage = std::make_unique<light_server>();
  auto &lifecycle = *lifecycle_storage;
  assert(light_server_init(&lifecycle, &c) == LIGHT_OK);
  uint64_t queued = 0u;
  assert(light_server_submit(&lifecycle, 4u, 4u, 2u, 100u, &queued) ==
         LIGHT_OK);
  assert(light_server_cancel(&lifecycle, queued) == LIGHT_OK);
  assert(light_server_reap_safe(&lifecycle, queued, 101u) == LIGHT_OK);
  assert(light_server_find(&lifecycle, queued)->descriptor.state ==
         LIGHT_REQUEST_CANCELLED);
  uint64_t decoding = 0u;
  assert(light_server_submit_budget(&lifecycle, 8u, 32u, 1024u, 3u, 110u,
                                    &decoding) == LIGHT_OK);
  assert(light_server_admit(&lifecycle, 120u, &got) == LIGHT_OK &&
         got == decoding);
  const uint32_t first_slot =
      light_server_find(&lifecycle, decoding)->recurrent_slot;
  assert(light_server_set_state(&lifecycle, decoding, LIGHT_REQUEST_PREFILLING,
                                130u) == LIGHT_OK);
  assert(light_server_set_state(&lifecycle, decoding, LIGHT_REQUEST_DECODING,
                                140u) == LIGHT_OK);
  assert(light_server_set_decode_lanes(&lifecycle, &decoding, 1u, 1u) ==
         LIGHT_OK);
  assert(light_server_find(&lifecycle, decoding)->descriptor.physical_lane ==
         0u);
  assert(light_server_record_generation(&lifecycle, decoding, 11u, 3u) ==
         LIGHT_OK);
  assert(light_server_record_decode_step(&lifecycle, 4u, 3u, 500u) == LIGHT_OK);
  assert(light_server_set_state(&lifecycle, decoding, LIGHT_REQUEST_COMPLETED,
                                150u) == LIGHT_OK);
  assert(light_server_reap_safe(&lifecycle, decoding, 150u) == LIGHT_OK);
  uint64_t reused = 0u;
  assert(light_server_submit(&lifecycle, 2u, 2u, 4u, 160u, &reused) ==
         LIGHT_OK);
  assert(light_server_admit(&lifecycle, 170u, &got) == LIGHT_OK &&
         got == reused);
  assert(light_server_find(&lifecycle, reused)->recurrent_slot == first_slot);
  assert(light_server_shutdown(&lifecycle, 180u) == LIGHT_OK);
  assert(light_server_metrics_get(&lifecycle, 180u, &m) == LIGHT_OK);
  assert(m.cohort_steps[3] == 1u && m.cohort_useful_tokens[3] == 3u &&
         m.cohort_physical_tokens[3] == 4u &&
         m.kv_free_tokens == m.kv_total_tokens);

  light_server_config stress_config{};
  light_server_config_default(&stress_config);
  stress_config.queue_limit = LIGHT_SERVER_MAX_QUEUE;
  auto stress_storage = std::make_unique<light_server>();
  auto &stress = *stress_storage;
  assert(light_server_init(&stress, &stress_config) == LIGHT_OK);
  uint64_t previous = 0u;
  for (uint32_t i = 0; i < 1100u; ++i) {
    uint64_t id = 0u;
    assert(light_server_submit(&stress, 1u, 1u, 0u, i, &id) == LIGHT_OK);
    assert(id > previous);
    previous = id;
    assert(light_server_cancel(&stress, id) == LIGHT_OK);
    assert(light_server_reap_safe(&stress, id, i) == LIGHT_OK);
  }
  assert(stress.request_count == LIGHT_SERVER_MAX_REQUESTS);

  light_server_config capacity_config{};
  light_server_config_default(&capacity_config);
  capacity_config.queue_limit = 8u;
  auto capacity_storage = std::make_unique<light_server>();
  auto &capacity = *capacity_storage;
  assert(light_server_init(&capacity, &capacity_config) == LIGHT_OK);
  uint64_t large[8]{};
  for (uint32_t i = 0; i < 8u; ++i)
    assert(light_server_submit_budget(&capacity, 1024u, 1024u, 33536u, i,
                                      2000u + i, &large[i]) == LIGHT_OK);
  uint32_t admitted = 0u;
  while (light_server_admit(&capacity, 3000u + admitted, &got) == LIGHT_OK) {
    const light_server_request *entry = light_server_find(&capacity, got);
    assert(entry != nullptr);
    assert((uint64_t)entry->descriptor.kv_base +
               entry->descriptor.reserved_tokens <=
           LIGHT_RUNTIME_KV_ARENA_TOKENS);
    ++admitted;
  }
  assert(admitted == LIGHT_RUNTIME_KV_ARENA_TOKENS / 33536u);
  assert(admitted == LIGHT_RUNTIME_KV_ARENA_TOKENS / 33536u);
  assert(light_server_metrics_get(&capacity, 4000u, &m) == LIGHT_OK);
  assert(m.kv_total_tokens == LIGHT_RUNTIME_KV_ARENA_TOKENS);
  assert(m.queue_depth == 8u - admitted);
}
