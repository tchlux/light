#include "light_server.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

namespace {
uint32_t private_tokens(const light_server_request &r) {
  return r.descriptor.reserved_tokens - r.shared_tokens;
}
bool ranks_before(const light_server_request &a, const light_server_request &b) {
  if (a.priority != b.priority) return a.priority > b.priority;
  return a.descriptor.request_id < b.descriptor.request_id;
}
bool terminal(light_request_state s) {
  return s == LIGHT_REQUEST_COMPLETED || s == LIGHT_REQUEST_CANCELLED ||
         s == LIGHT_REQUEST_FAILED;
}
light_server_request *find_mut(light_server *s, uint64_t id) {
  if (!s || !id)
    return nullptr;
  for (uint32_t i = 0; i < s->request_count; i++)
    if (s->requests[i].descriptor.request_id == id)
      return &s->requests[i];
  return nullptr;
}
} // namespace
extern "C" void light_server_config_default(light_server_config *c) {
  if (!c)
    return;
  std::memset(c, 0, sizeof(*c));
  c->context_limits = {LIGHT_CONTEXT_ARENA_TOKENS,
                       LIGHT_CONTEXT_ARENA_TOKENS};
  c->scheduler = {2000000ull, 0u};
  c->queue_limit = LIGHT_SERVER_MAX_QUEUE;
  c->kv_capacity_tokens = LIGHT_CONTEXT_ARENA_TOKENS;
}
extern "C" light_status light_server_init(light_server *s,
                                          const light_server_config *c) {
  if (!s || !c || !c->queue_limit ||
      c->queue_limit > LIGHT_SERVER_MAX_QUEUE ||
      !c->context_limits.model_tokens || !c->context_limits.request_tokens ||
      c->context_limits.request_tokens > c->context_limits.model_tokens ||
      c->context_limits.request_tokens > LIGHT_CONTEXT_ARENA_TOKENS ||
      !c->scheduler.batching_delay_ns)
    return LIGHT_ERR_ARGUMENT;
  const uint32_t capacity = c->kv_capacity_tokens
                                ? c->kv_capacity_tokens
                                : LIGHT_CONTEXT_ARENA_TOKENS;
  if (capacity > LIGHT_CONTEXT_ARENA_TOKENS ||
      capacity % LIGHT_CONTEXT_GRANULARITY)
    return LIGHT_ERR_ARGUMENT;
  std::memset(s, 0, sizeof(*s));
  s->config = *c;
  s->config.kv_capacity_tokens = capacity;
  s->accepting = 1u;
  s->next_request_id = 1u;
  light_context_allocator_init(&s->allocator, capacity,
                               LIGHT_CONTEXT_GRANULARITY);
  return LIGHT_OK;
}
extern "C" uint32_t light_server_kv_high_water(const light_server *s) {
  if (!s)
    return 0u;
  uint32_t cursor = 0u, high_water = 0u;
  for (uint32_t i = 0; i < s->allocator.free_count; ++i) {
    const auto &r = s->allocator.free_ranges[i];
    if (r.base > cursor)
      high_water = r.base;
    cursor = r.base + r.tokens;
  }
  return cursor < s->allocator.capacity_tokens
             ? s->allocator.capacity_tokens : high_water;
}
extern "C" light_status light_server_can_resize_kv(const light_server *s,
                                                   uint32_t capacity) {
  if (!s || !capacity || capacity > LIGHT_CONTEXT_ARENA_TOKENS ||
      capacity % LIGHT_CONTEXT_GRANULARITY)
    return LIGHT_ERR_ARGUMENT;
  if (s->request_count > LIGHT_SERVER_MAX_REQUESTS)
    return LIGHT_ERR_STATE;
  for (uint32_t i = 0; i < s->request_count; ++i) {
    const auto &r = s->requests[i].descriptor;
    if (terminal(r.state))
      continue;
    if (!r.reserved_tokens || r.requested_tokens > r.reserved_tokens ||
        r.context_tokens > r.requested_tokens ||
        r.reserved_tokens % LIGHT_CONTEXT_GRANULARITY)
      return LIGHT_ERR_STATE;
    if (s->requests[i].elastic_output &&
        s->requests[i].prompt_tokens + r.max_generated_tokens > capacity)
      return LIGHT_ERR_BUSY;
    if (r.state == LIGHT_REQUEST_WAITING) {
      if (r.reserved_tokens > capacity)
        return LIGHT_ERR_BUSY;
      continue;
    }
    const uint32_t physical = private_tokens(s->requests[i]);
    if (r.kv_base % LIGHT_CONTEXT_GRANULARITY ||
        r.kv_base > s->allocator.capacity_tokens ||
        physical > s->allocator.capacity_tokens - r.kv_base)
      return LIGHT_ERR_STATE;
    if (r.kv_base > capacity || physical > capacity - r.kv_base)
      return LIGHT_ERR_BUSY;
  }
  light_context_allocator planned = s->allocator;
  return light_context_resize(&planned, capacity);
}
extern "C" light_status light_server_resize_kv(light_server *s,
                                               uint32_t capacity) {
  light_status st = light_server_can_resize_kv(s, capacity);
  if (st != LIGHT_OK)
    return st;
  st = light_context_resize(&s->allocator, capacity);
  if (st == LIGHT_OK)
    s->config.kv_capacity_tokens = capacity;
  return st;
}
extern "C" light_status light_server_submit(light_server *s, uint32_t prompt,
                                            uint32_t maximum, uint64_t sampling,
                                            uint64_t now, uint64_t *id) {
  if (maximum > UINT32_MAX - prompt)
    return LIGHT_ERR_ARGUMENT;
  return light_server_submit_budget(s, prompt, maximum, prompt + maximum,
                                    sampling, now, id);
}
extern "C" light_status
light_server_submit_budget(light_server *s, uint32_t prompt, uint32_t maximum,
                           uint32_t budget, uint64_t sampling, uint64_t now,
                           uint64_t *id) {
  if (!s || !id || !s->accepting)
    return LIGHT_ERR_STATE;
  uint32_t waiting = 0;
  for (uint32_t i = 0; i < s->request_count; i++)
    waiting += s->requests[i].descriptor.state == LIGHT_REQUEST_WAITING;
  if (waiting >= s->config.queue_limit)
    return LIGHT_ERR_BUSY;
  if (maximum > UINT32_MAX - prompt || budget < prompt + maximum)
    return LIGHT_ERR_ARGUMENT;
  uint32_t requested = 0, reserved = 0;
  light_status st =
      light_context_required(&s->allocator, &s->config.context_limits, budget,
                             0u, &requested, &reserved);
  if (st != LIGHT_OK)
    return st;
  uint32_t slot = s->request_count;
  if (slot < LIGHT_SERVER_MAX_REQUESTS) {
    ++s->request_count;
  } else {
    slot = UINT32_MAX;
    for (uint32_t i = 0; i < s->request_count; ++i)
      if (terminal(s->requests[i].descriptor.state) &&
          s->requests[i].descriptor.physical_lane == LIGHT_CONTEXT_NO_LANE) {
        slot = i;
        break;
      }
    if (slot == UINT32_MAX)
      return LIGHT_ERR_BUSY;
    const light_server_request &old = s->requests[slot];
    s->retired_prompt_tokens += old.prompt_tokens;
    s->retired_generated_tokens += old.descriptor.generated_tokens;
    if (old.admitted_ns)
      s->retired_waiting_ns += old.admitted_ns - old.submitted_ns;
    if (old.decode_begin_ns)
      s->retired_prefill_ns += old.decode_begin_ns - old.prefill_begin_ns;
    if (old.terminal_ns && old.decode_begin_ns)
      s->retired_decode_ns += old.terminal_ns - old.decode_begin_ns;
  }
  light_server_request &r = s->requests[slot];
  std::memset(&r, 0, sizeof(r));
  r.descriptor = {s->next_request_id++,
                  0u,
                  reserved,
                  requested,
                  0u,
                  LIGHT_CONTEXT_NO_LANE,
                  maximum,
                  0u,
                  sampling,
                  LIGHT_REQUEST_WAITING};
  r.prompt_tokens = prompt;
  r.submitted_ns = now;
  r.queued_ns = now;
  *id = r.descriptor.request_id;
  return LIGHT_OK;
}
extern "C" light_status light_server_submit_elastic(light_server *s, uint32_t prompt,
    uint32_t maximum, uint64_t sampling, uint64_t now, uint64_t *id) {
  uint32_t requested, reserved;
  if (!s || !maximum) return LIGHT_ERR_ARGUMENT;
  auto st = light_context_required(&s->allocator, &s->config.context_limits, prompt,
                                   maximum, &requested, &reserved);
  if (st != LIGHT_OK) return st;
  st = light_server_submit(s, prompt, std::min(maximum, LIGHT_SERVER_OUTPUT_BLOCK), sampling, now, id);
  if (st == LIGHT_OK) {
    auto *r = find_mut(s, *id);
    r->descriptor.max_generated_tokens = maximum;
    r->elastic_output = 1;
  }
  return st;
}

extern "C" uint64_t light_server_growth_victim(const light_server *s) {
  const light_server_request *victim = nullptr;
  for (uint32_t i = 0; i < s->request_count; ++i) {
    const auto &r = s->requests[i];
    if (r.descriptor.state == LIGHT_REQUEST_DECODING && !r.cancellation_pending &&
        (!victim || ranks_before(*victim, r))) victim = &r;
  }
  return victim ? victim->descriptor.request_id : 0;
}

extern "C" light_status light_server_grow_output(light_server *s, uint64_t id,
                                                 light_kv_relayout_fn move, void *user) {
  auto *r = find_mut(s, id);
  if (!r || !r->elastic_output || !move) return LIGHT_ERR_ARGUMENT;
  auto &d = r->descriptor;
  if (d.state != LIGHT_REQUEST_DECODING && !(d.state == LIGHT_REQUEST_WAITING && d.generated_tokens))
    return LIGHT_ERR_STATE;
  const uint32_t limit = r->prompt_tokens + d.max_generated_tokens;
  if (d.requested_tokens >= limit) return LIGHT_ERR_STATE;
  uint32_t requested, reserved;
  auto status = light_context_required(&s->allocator, &s->config.context_limits,
      std::min(limit, d.requested_tokens + LIGHT_SERVER_OUTPUT_BLOCK), 0, &requested, &reserved);
  if (status != LIGHT_OK) return status;
  if (d.state == LIGHT_REQUEST_DECODING && reserved > d.reserved_tokens) {
    const uint32_t added = reserved - d.reserved_tokens;
    const uint32_t free = light_context_free_tokens(&s->allocator);
    if (added > free) return LIGHT_ERR_BUSY;
    const auto old_stride = private_tokens(*r), new_stride = old_stride + added;
    auto planned = s->allocator;
    status = light_context_release(&planned, d.kv_base, old_stride);
    if (status != LIGHT_OK) return status;
    uint32_t base = 0;
    struct relocation { uint32_t *base, destination, size; };
    std::vector<relocation> moves;
    if (light_context_allocate(&planned, new_stride, &base) != LIGHT_OK) {
      // Pack neighbours away from the growing span. Move outermost spans
      // first so every source survives until its copy. Include the shared KV.
      struct span { uint32_t *base, size; };
      std::vector<span> others;
      if (s->shared_tokens) others.push_back({&s->shared_base, s->shared_tokens});
      for (uint32_t i = 0; i < s->request_count; ++i) {
        auto &other = s->requests[i];
        if (&other != r && other.descriptor.state >= LIGHT_REQUEST_ADMITTED &&
            other.descriptor.state <= LIGHT_REQUEST_DECODING)
          others.push_back({&other.descriptor.kv_base, private_tokens(other)});
      }
      std::sort(others.begin(), others.end(), [](span a, span b) { return *a.base < *b.base; });
      uint32_t end = planned.capacity_tokens, split = 0;
      while (split < others.size() && *others[split].base < d.kv_base) ++split;
      for (uint32_t i = 0; i < split; ++i) base += others[i].size;
      for (size_t i = split; i < others.size(); ++i) end -= others[i].size;
      if (end < base || end - base != free + old_stride) return LIGHT_ERR_STATE;
      uint32_t left = 0, right = planned.capacity_tokens;
      auto shift = [&](span other, uint32_t to) {
        if (*other.base != to) moves.push_back({other.base, to, other.size});
      };
      for (uint32_t i = 0; i < split; ++i) {
        shift(others[i], left);
        left += others[i].size;
      }
      for (size_t i = others.size(); i > split; --i) {
        right -= others[i - 1].size;
        shift(others[i - 1], right);
      }
      planned.free_count = free > added ? 1 : 0;
      planned.free_ranges[0] = {base + new_stride, free - added};
    }
    for (const auto &m : moves) {
      status = move(user, m.destination, m.size, *m.base, m.size, m.size);
      if (status != LIGHT_OK) return status;
    }
    status = move(user, base, new_stride, d.kv_base, old_stride, d.context_tokens - r->shared_tokens);
    if (status != LIGHT_OK) return status;
    s->allocator = planned;
    for (const auto &m : moves) *m.base = m.destination;
    d.kv_base = base;
  }
  d.requested_tokens = requested;
  d.reserved_tokens = reserved;
  return LIGHT_OK;
}

extern "C" uint32_t light_server_waiting_order(const light_server *s, uint32_t *indices) {
  uint32_t count = 0;
  for (uint32_t i = 0; i < s->request_count; ++i) {
    const auto &r = s->requests[i];
    if (r.descriptor.state == LIGHT_REQUEST_WAITING && !r.cancellation_pending)
      indices[count++] = i;
  }
  std::sort(indices, indices + count, [&](uint32_t a, uint32_t b) {
    return ranks_before(s->requests[a], s->requests[b]);
  });
  return count;
}
extern "C" light_status light_server_set_priority(light_server *s, uint64_t id,
                                                  uint32_t priority) {
  auto *r = find_mut(s, id);
  if (!r) return LIGHT_ERR_ARGUMENT;
  if (terminal(r->descriptor.state) || r->cancellation_pending) return LIGHT_ERR_STATE;
  r->priority = priority;
  return LIGHT_OK;
}
extern "C" uint64_t light_server_plan_admission(const light_server *s, uint32_t lanes,
                                                int allow_pause, int compact, uint64_t *victim_id,
                                                uint64_t continuing_id) {
  if (!s || !victim_id || !lanes || lanes > LIGHT_MAX_ROWS) return 0;
  *victim_id = 0;
  uint32_t order[LIGHT_SERVER_MAX_REQUESTS];
  const auto waiting = light_server_waiting_order(s, order);
  if (!waiting) return 0;

  const light_server_request *owners[LIGHT_MAX_ROWS];
  uint32_t active = 0, victims = 0, readers = 0;
  for (uint32_t i = 0; i < s->request_count; ++i) {
    const auto &r = s->requests[i];
    if (r.descriptor.state < LIGHT_REQUEST_ADMITTED || terminal(r.descriptor.state)) continue;
    ++active;
    readers += r.shared_tokens != 0;
    if (allow_pause && !r.cancellation_pending && r.descriptor.state == LIGHT_REQUEST_DECODING)
      owners[victims++] = &r;
  }
  // Use a free lane immediately, even when the queue head would need a pause.
  if (!continuing_id && active < lanes) {
    const auto largest = light_context_largest_free(&s->allocator);
    for (uint32_t i = 0; i < waiting; ++i) {
      const auto &r = s->requests[order[i]];
      if (private_tokens(r) <= largest) return r.descriptor.request_id;
    }
  }
  std::sort(owners, owners + victims, [](const auto *a, const auto *b) {
    return ranks_before(*b, *a);
  });

  // At most eight owners. Compute capacity once for each possible set of
  // releases. A pinned document prevents compaction until its last reader leaves.
  struct capacity { uint32_t private_span, whole_span; };
  capacity space[LIGHT_MAX_ROWS + 1];
  auto available = [&](const light_context_allocator &allocator, bool pinned) {
    return compact && !pinned ? light_context_free_tokens(&allocator)
                              : light_context_largest_free(&allocator);
  };
  const auto initial = available(s->allocator, s->shared_tokens != 0);
  space[0] = {initial, initial};
  if (victims && s->requests[order[0]].priority > owners[0]->priority) {
    auto planned = s->allocator;
    for (uint32_t i = 0; i < victims; ++i) {
      const auto &r = *owners[i];
      if (light_context_release(&planned, r.descriptor.kv_base, private_tokens(r)) != LIGHT_OK) return 0;
      readers -= r.shared_tokens != 0;
      const auto span = available(planned, s->shared_tokens != 0);
      space[i + 1] = {span, span};
      if (s->shared_tokens && !readers) {
        auto unpinned = planned;
        if (light_context_release(&unpinned, s->shared_base, s->shared_tokens) != LIGHT_OK) return 0;
        space[i + 1].whole_span = available(unpinned, false);
      }
    }
  }
  for (uint32_t i = 0; i < waiting; ++i) {
    const auto &r = s->requests[order[i]];
    if (continuing_id && r.descriptor.request_id != continuing_id) continue;
    for (uint32_t released = 0; released <= victims; ++released) {
      if (released && owners[released - 1]->priority >= r.priority) break;
      const auto span = r.shared_tokens ? space[released].private_span : space[released].whole_span;
      if (active - released >= lanes || private_tokens(r) > span) continue;
      if (released) *victim_id = owners[0]->descriptor.request_id;
      return r.descriptor.request_id;
    }
  }
  return 0;
}
extern "C" light_status light_server_pause_safe(light_server *s, uint64_t id,
                                                uint64_t now) {
  auto *r = find_mut(s, id);
  if (!r || r->cancellation_pending || r->descriptor.state != LIGHT_REQUEST_DECODING)
    return LIGHT_ERR_STATE;
  const auto status = light_context_release(&s->allocator, r->descriptor.kv_base,
                                            private_tokens(*r));
  if (status != LIGHT_OK) return status;
  r->shared_tokens = 0;
  r->descriptor.state = LIGHT_REQUEST_WAITING;
  r->descriptor.physical_lane = LIGHT_CONTEXT_NO_LANE;
  r->descriptor.kv_base = 0u;
  r->queued_ns = now;
  r->bypass_count = 0u;
  return LIGHT_OK;
}
extern "C" light_status light_server_admit(light_server *s, uint64_t now,
                                           uint64_t *id) {
  if (!s || !id)
    return LIGHT_ERR_ARGUMENT;
  uint64_t victim = 0;
  const auto selected = light_server_plan_admission(s, LIGHT_MAX_ROWS, false, false, &victim, 0);
  if (!selected) return LIGHT_ERR_BUSY;
  const auto status = light_server_admit_request(s, now, selected);
  if (status == LIGHT_OK) *id = selected;
  return status;
}
extern "C" light_status light_server_admit_request(light_server *s, uint64_t now, uint64_t id) {
  auto *request = find_mut(s, id);
  if (!request || request->descriptor.state != LIGHT_REQUEST_WAITING || request->cancellation_pending)
    return LIGHT_ERR_STATE;
  auto &r = *request;
  bool occupied[LIGHT_MAX_ROWS]{};
  for (uint32_t i = 0; i < s->request_count; i++) {
    const auto &live = s->requests[i];
    if (live.descriptor.state >= LIGHT_REQUEST_ADMITTED &&
        !terminal(live.descriptor.state) &&
        live.recurrent_slot < LIGHT_MAX_ROWS)
      occupied[live.recurrent_slot] = true;
  }
  uint32_t slot = 0u;
  while (slot < LIGHT_MAX_ROWS && occupied[slot])
    ++slot;
  if (slot == LIGHT_MAX_ROWS)
    return LIGHT_ERR_BUSY;
  uint32_t base = 0;
  light_status st = light_context_allocate(&s->allocator, private_tokens(r), &base);
  if (st != LIGHT_OK)
    return st;
  for (uint32_t i = 0; i < s->request_count; ++i) {
    auto &waiting = s->requests[i];
    if (waiting.descriptor.state == LIGHT_REQUEST_WAITING && !waiting.cancellation_pending &&
        ranks_before(waiting, r) && waiting.bypass_count < UINT32_MAX)
      ++waiting.bypass_count;
  }
  r.descriptor.kv_base = base;
  r.descriptor.state = LIGHT_REQUEST_ADMITTED;
  r.recurrent_slot = slot;
  if (!r.admitted_ns) r.admitted_ns = now;
  r.slice_begin_ns = now;
  return LIGHT_OK;
}
extern "C" light_status light_server_compact(light_server *s,
                                             light_context_move_fn move,
                                             void *user, uint64_t duration) {
  if (!s)
    return LIGHT_ERR_ARGUMENT;
  return light_server_compact_for(s, light_context_free_tokens(&s->allocator),
                                  move, user, duration);
}
extern "C" light_status light_server_compact_for(light_server *s,
                                                 uint32_t required,
                                                 light_context_move_fn move,
                                                 void *user,
                                                 uint64_t duration) {
  if (!s || !move)
    return LIGHT_ERR_ARGUMENT;
  if (s->shared_tokens) return LIGHT_ERR_BUSY;
  light_request_descriptor descriptors[LIGHT_SERVER_MAX_REQUESTS]{};
  for (uint32_t i = 0; i < s->request_count; i++)
    descriptors[i] = s->requests[i].descriptor;
  light_compaction_move moves[LIGHT_SERVER_MAX_REQUESTS]{};
  uint32_t count = 0;
  uint64_t tokens = 0;
  light_status st = light_context_plan_compaction_for(
      &s->allocator, descriptors, s->request_count, required, moves,
      LIGHT_SERVER_MAX_REQUESTS, &count, &tokens);
  if (st != LIGHT_OK)
    return st;
  const auto begin = std::chrono::steady_clock::now();
  st = light_context_apply_compaction(
      &s->allocator, descriptors, s->request_count, moves, count, move, user);
  if (st != LIGHT_OK)
    return st;
  if (!duration)
    duration = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now() - begin)
                   .count();
  for (uint32_t i = 0; i < s->request_count; i++)
    s->requests[i].descriptor.kv_base = descriptors[i].kv_base;
  if (count) {
    ++s->compaction_count;
    s->compaction_tokens += tokens;
    s->compaction_ns += duration;
  }
  return LIGHT_OK;
}
extern "C" light_status light_server_set_state(light_server *s, uint64_t id,
                                               light_request_state state,
                                               uint64_t now) {
  light_server_request *r = find_mut(s, id);
  if (!r)
    return LIGHT_ERR_ARGUMENT;
  light_request_state old = r->descriptor.state;
  bool valid =
      (old == LIGHT_REQUEST_ADMITTED && state == LIGHT_REQUEST_PREFILLING) ||
      (old == LIGHT_REQUEST_PREFILLING &&
       (state == LIGHT_REQUEST_DECODING || state == LIGHT_REQUEST_FAILED)) ||
      (old == LIGHT_REQUEST_DECODING &&
       (state == LIGHT_REQUEST_COMPLETED || state == LIGHT_REQUEST_FAILED));
  if (!valid)
    return LIGHT_ERR_STATE;
  r->descriptor.state = state;
  if (state == LIGHT_REQUEST_PREFILLING && !r->prefill_begin_ns)
    r->prefill_begin_ns = now;
  if (state == LIGHT_REQUEST_DECODING && !r->decode_begin_ns)
    r->decode_begin_ns = now;
  if (terminal(state))
    r->terminal_ns = now;
  return LIGHT_OK;
}
extern "C" light_status light_server_record_generation(light_server *s,
                                                       uint64_t id,
                                                       uint32_t context,
                                                       uint32_t generated) {
  light_server_request *r = find_mut(s, id);
  if (!r || r->descriptor.state != LIGHT_REQUEST_DECODING ||
      context > r->descriptor.requested_tokens ||
      generated > r->descriptor.max_generated_tokens ||
      context < r->prompt_tokens || generated < r->descriptor.generated_tokens)
    return LIGHT_ERR_ARGUMENT;
  r->descriptor.context_tokens = context;
  r->descriptor.generated_tokens = generated;
  return LIGHT_OK;
}
extern "C" light_status light_server_record_decode_step(light_server *s,
                                                        uint32_t width,
                                                        uint32_t active,
                                                        uint64_t duration) {
  if (!s || (width != 1u && width != 2u && width != 4u && width != 8u) || active == 0u ||
      active > width || active > LIGHT_MAX_ROWS || duration == 0u)
    return LIGHT_ERR_ARGUMENT;
  s->cohort_steps[active]++;
  s->cohort_executor_ns[active] += duration;
  s->cohort_useful_tokens[active] += active;
  s->cohort_physical_tokens[active] += width;
  return LIGHT_OK;
}
extern "C" light_status light_server_cancel(light_server *s, uint64_t id) {
  light_server_request *r = find_mut(s, id);
  if (!r)
    return LIGHT_ERR_ARGUMENT;
  if (terminal(r->descriptor.state))
    return LIGHT_ERR_STATE;
  r->cancellation_pending = 1u;
  return LIGHT_OK;
}
extern "C" light_status light_server_reap_safe(light_server *s, uint64_t id,
                                               uint64_t now) {
  light_server_request *r = find_mut(s, id);
  if (!r)
    return LIGHT_ERR_ARGUMENT;
  if (r->cancellation_pending && !terminal(r->descriptor.state)) {
    if (r->descriptor.state != LIGHT_REQUEST_WAITING) {
      light_status st = light_context_release(
          &s->allocator, r->descriptor.kv_base, private_tokens(*r));
      if (st != LIGHT_OK)
        return st;
    }
    r->descriptor.state = LIGHT_REQUEST_CANCELLED;
    r->descriptor.physical_lane = LIGHT_CONTEXT_NO_LANE;
    r->terminal_ns = now;
    return LIGHT_OK;
  }
  if (!terminal(r->descriptor.state) ||
      r->descriptor.state == LIGHT_REQUEST_CANCELLED)
    return LIGHT_ERR_STATE;
  light_status st = light_context_release(&s->allocator, r->descriptor.kv_base,
                                          private_tokens(*r));
  if (st != LIGHT_OK)
    return st;
  r->descriptor.physical_lane = LIGHT_CONTEXT_NO_LANE;
  return LIGHT_OK;
}
extern "C" light_status light_server_decode_plan(light_server *s, uint64_t now,
                                                 light_decode_plan *p) {
  if (!s || !p)
    return LIGHT_ERR_ARGUMENT;
  light_schedule_candidate q[LIGHT_MAX_ROWS]{};
  uint32_t n = 0;
  for (uint32_t i = 0; i < s->request_count && n < LIGHT_MAX_ROWS; i++) {
    auto &r = s->requests[i];
    if (r.descriptor.state == LIGHT_REQUEST_DECODING && !r.cancellation_pending)
      q[n++] = {r.descriptor.request_id,
                r.decode_begin_ns,
                n,
                private_tokens(r),
                1u,
                0u,
                0u};
  }
  light_status st =
      light_scheduler_decode_plan(&s->config.scheduler, q, n, now, p);
  if (st == LIGHT_OK) {
    s->active_width = p->physical_width;
    s->active_lanes = p->active_count;
  }
  return st;
}
extern "C" light_status light_server_set_decode_lanes(light_server *s,
                                                      const uint64_t *ids,
                                                      uint32_t active,
                                                      uint32_t width) {
  if (!s || !ids || !active || active > width ||
      (width != 1u && width != 2u && width != 4u && width != 8u))
    return LIGHT_ERR_ARGUMENT;
  for (uint32_t lane = 0; lane < active; ++lane) {
    light_server_request *r = find_mut(s, ids[lane]);
    if (!r || r->descriptor.state != LIGHT_REQUEST_DECODING ||
        r->cancellation_pending)
      return LIGHT_ERR_STATE;
    for (uint32_t prior = 0; prior < lane; ++prior)
      if (ids[prior] == ids[lane])
        return LIGHT_ERR_ARGUMENT;
  }
  for (uint32_t i = 0; i < s->request_count; ++i)
    s->requests[i].descriptor.physical_lane = LIGHT_CONTEXT_NO_LANE;
  for (uint32_t lane = 0; lane < active; ++lane)
    find_mut(s, ids[lane])->descriptor.physical_lane = lane;
  s->active_width = width;
  s->active_lanes = active;
  return LIGHT_OK;
}
extern "C" light_status light_server_metrics_get(const light_server *s,
                                                 uint64_t now,
                                                 light_server_metrics *m) {
  if (!s || !m)
    return LIGHT_ERR_ARGUMENT;
  std::memset(m, 0, sizeof(*m));
  m->prompt_tokens = s->retired_prompt_tokens;
  m->generated_tokens = s->retired_generated_tokens;
  m->waiting_ns = s->retired_waiting_ns;
  m->prefill_ns = s->retired_prefill_ns;
  m->decode_ns = s->retired_decode_ns;
  m->kv_total_tokens = s->allocator.capacity_tokens;
  m->kv_free_tokens = light_context_free_tokens(&s->allocator);
  m->kv_largest_free_tokens = light_context_largest_free(&s->allocator);
  m->kv_high_water_tokens = light_server_kv_high_water(s);
  m->active_physical_width = s->active_width;
  m->active_lane_count = s->active_lanes;
  m->compaction_count = s->compaction_count;
  m->compaction_bytes =
      s->compaction_tokens * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN;
  m->compaction_ns = s->compaction_ns;
  std::memcpy(m->cohort_steps, s->cohort_steps, sizeof(m->cohort_steps));
  std::memcpy(m->cohort_executor_ns, s->cohort_executor_ns,
              sizeof(m->cohort_executor_ns));
  std::memcpy(m->cohort_useful_tokens, s->cohort_useful_tokens,
              sizeof(m->cohort_useful_tokens));
  std::memcpy(m->cohort_physical_tokens, s->cohort_physical_tokens,
              sizeof(m->cohort_physical_tokens));
  for (uint32_t i = 0; i < s->request_count; i++) {
    const auto &r = s->requests[i];
    if (r.descriptor.state <= LIGHT_REQUEST_FAILED)
      ++m->request_state_counts[r.descriptor.state];
    m->prompt_tokens += r.prompt_tokens;
    m->generated_tokens += r.descriptor.generated_tokens;
    if (r.descriptor.state == LIGHT_REQUEST_WAITING) {
      ++m->queue_depth;
      if (r.cancellation_pending) {
        ++m->cancelling_queue_depth;
      } else {
        ++m->runnable_queue_depth;
        m->queued_prompt_tokens += r.prompt_tokens;
        m->queued_requested_tokens += r.descriptor.requested_tokens;
        m->queued_reserved_tokens += private_tokens(r);
        const bool fits = private_tokens(r) <=
                          m->kv_largest_free_tokens;
        if (fits)
          ++m->queued_fit_count;
        else
          ++m->queued_blocked_count;
      }
    }
    m->admitted_count += r.descriptor.state >= LIGHT_REQUEST_ADMITTED &&
                         !terminal(r.descriptor.state);
    if (r.admitted_ns)
      m->waiting_ns += r.admitted_ns - r.submitted_ns;
    else if (r.descriptor.state == LIGHT_REQUEST_WAITING)
      m->waiting_ns += now - r.submitted_ns;
    if (r.decode_begin_ns)
      m->prefill_ns += r.decode_begin_ns - r.prefill_begin_ns;
    if (r.terminal_ns && r.decode_begin_ns)
      m->decode_ns += r.terminal_ns - r.decode_begin_ns;
  }
  m->free_lane_slots = m->admitted_count < LIGHT_MAX_ROWS
                           ? LIGHT_MAX_ROWS - m->admitted_count
                           : 0u;
  if (m->runnable_queue_depth) {
    uint32_t order[LIGHT_SERVER_MAX_REQUESTS];
    const uint32_t count = light_server_waiting_order(s, order);
    m->queue_entries_count = std::min(count, LIGHT_SERVER_METRIC_QUEUE_ENTRIES);
    m->queue_entries_truncated = count - m->queue_entries_count;
    for (uint32_t i = 0; i < m->queue_entries_count; ++i) {
      const auto &r = s->requests[order[i]];
      m->queue_entries[i] = {r.descriptor.request_id, r.prompt_tokens,
        r.descriptor.max_generated_tokens, r.descriptor.requested_tokens, private_tokens(r),
        r.bypass_count, 0u, private_tokens(r) <= m->kv_largest_free_tokens ? 1u : 0u, r.priority};
    }
  }
  return LIGHT_OK;
}
extern "C" light_status light_server_shutdown(light_server *s, uint64_t now) {
  if (!s)
    return LIGHT_ERR_ARGUMENT;
  s->accepting = 0u;
  for (uint32_t i = 0; i < s->request_count; i++)
    if (!terminal(s->requests[i].descriptor.state)) {
      s->requests[i].cancellation_pending = 1u;
      light_status st =
          light_server_reap_safe(s, s->requests[i].descriptor.request_id, now);
      if (st != LIGHT_OK)
        return st;
    }
  return LIGHT_OK;
}
extern "C" const light_server_request *light_server_find(const light_server *s,
                                                         uint64_t id) {
  if (!s || !id)
    return nullptr;
  for (uint32_t i = 0; i < s->request_count; i++)
    if (s->requests[i].descriptor.request_id == id)
      return &s->requests[i];
  return nullptr;
}
