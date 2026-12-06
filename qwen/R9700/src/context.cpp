#include "light_context.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

namespace {
bool terminal(light_request_state state) {
  return state == LIGHT_REQUEST_COMPLETED || state == LIGHT_REQUEST_CANCELLED ||
         state == LIGHT_REQUEST_FAILED || state == LIGHT_REQUEST_WAITING;
}
bool add_ok(uint32_t a, uint32_t b, uint32_t *sum) {
  if (!sum || b > std::numeric_limits<uint32_t>::max() - a)
    return false;
  *sum = a + b;
  return true;
}
} // namespace

extern "C" void light_context_allocator_init(light_context_allocator *a,
                                             uint32_t capacity,
                                             uint32_t granularity) {
  if (!a)
    return;
  std::memset(a, 0, sizeof(*a));
  if (!capacity || !granularity || capacity % granularity)
    return;
  a->capacity_tokens = capacity;
  a->granularity_tokens = granularity;
  a->free_count = 1u;
  a->free_ranges[0] = {0u, capacity};
}

extern "C" light_status
light_context_resize(light_context_allocator *a, uint32_t capacity) {
  if (!a || !capacity || capacity > LIGHT_CONTEXT_ARENA_TOKENS ||
      capacity % LIGHT_CONTEXT_GRANULARITY ||
      a->granularity_tokens != LIGHT_CONTEXT_GRANULARITY)
    return LIGHT_ERR_ARGUMENT;
  if (!a->capacity_tokens || a->capacity_tokens > LIGHT_CONTEXT_ARENA_TOKENS ||
      a->capacity_tokens % LIGHT_CONTEXT_GRANULARITY ||
      a->free_count > LIGHT_CONTEXT_MAX_REQUESTS + 1u)
    return LIGHT_ERR_STATE;

  uint32_t cursor = 0u, high_water = 0u;
  for (uint32_t i = 0; i < a->free_count; ++i) {
    const auto &r = a->free_ranges[i];
    if (!r.tokens || r.base % LIGHT_CONTEXT_GRANULARITY ||
        r.tokens % LIGHT_CONTEXT_GRANULARITY || r.base < cursor ||
        r.base > a->capacity_tokens ||
        r.tokens > a->capacity_tokens - r.base)
      return LIGHT_ERR_STATE;
    if (r.base > cursor)
      high_water = r.base;
    cursor = r.base + r.tokens;
  }
  if (cursor < a->capacity_tokens)
    high_water = a->capacity_tokens;
  if (capacity < high_water)
    return LIGHT_ERR_BUSY;
  if (capacity == a->capacity_tokens)
    return LIGHT_OK;

  if (capacity > a->capacity_tokens) {
    const uint32_t added = capacity - a->capacity_tokens;
    if (a->free_count && cursor == a->capacity_tokens) {
      a->free_ranges[a->free_count - 1u].tokens += added;
    } else {
      if (a->free_count == LIGHT_CONTEXT_MAX_REQUESTS + 1u)
        return LIGHT_ERR_NOMEM;
      a->free_ranges[a->free_count++] = {a->capacity_tokens, added};
    }
  } else {
    while (a->free_count &&
           a->free_ranges[a->free_count - 1u].base >= capacity)
      a->free_ranges[--a->free_count] = {};
    if (a->free_count) {
      auto &tail = a->free_ranges[a->free_count - 1u];
      tail.tokens = std::min(tail.tokens, capacity - tail.base);
    }
  }
  a->capacity_tokens = capacity;
  return LIGHT_OK;
}

extern "C" light_status
light_context_required(const light_context_allocator *a,
                       const light_context_limits *limits, uint32_t prompt,
                       uint32_t generated, uint32_t *requested,
                       uint32_t *reserved) {
  uint32_t need = 0u;
  if (!a || !limits || !requested || !reserved || !a->granularity_tokens ||
      !add_ok(prompt, generated, &need) || !need)
    return LIGHT_ERR_ARGUMENT;
  const uint32_t limit = std::min(limits->model_tokens, limits->request_tokens);
  if (!limit || need > limit || need > a->capacity_tokens)
    return LIGHT_ERR_NOMEM;
  const uint64_t rounded = ((uint64_t)need + a->granularity_tokens - 1u) /
                           a->granularity_tokens * a->granularity_tokens;
  if (rounded > limit || rounded > a->capacity_tokens)
    return LIGHT_ERR_NOMEM;
  *requested = need;
  *reserved = (uint32_t)rounded;
  return LIGHT_OK;
}

extern "C" light_status light_context_allocate(light_context_allocator *a,
                                               uint32_t tokens,
                                               uint32_t *base) {
  if (!a || !base || !tokens || tokens % a->granularity_tokens)
    return LIGHT_ERR_ARGUMENT;
  for (uint32_t i = 0; i < a->free_count; ++i) {
    light_context_range &r = a->free_ranges[i];
    if (r.tokens < tokens)
      continue;
    *base = r.base;
    r.base += tokens;
    r.tokens -= tokens;
    if (!r.tokens) {
      for (uint32_t j = i + 1u; j < a->free_count; ++j)
        a->free_ranges[j - 1u] = a->free_ranges[j];
      --a->free_count;
    }
    return LIGHT_OK;
  }
  return LIGHT_ERR_NOMEM;
}

extern "C" light_status light_context_release(light_context_allocator *a,
                                              uint32_t base, uint32_t tokens) {
  uint32_t end = 0u;
  if (!a || !tokens || base % a->granularity_tokens ||
      tokens % a->granularity_tokens || !add_ok(base, tokens, &end) ||
      end > a->capacity_tokens ||
      a->free_count >= LIGHT_CONTEXT_MAX_REQUESTS + 1u)
    return LIGHT_ERR_ARGUMENT;
  uint32_t at = 0u;
  while (at < a->free_count && a->free_ranges[at].base < base)
    ++at;
  if ((at &&
       a->free_ranges[at - 1u].base + a->free_ranges[at - 1u].tokens > base) ||
      (at < a->free_count && end > a->free_ranges[at].base))
    return LIGHT_ERR_STATE;
  for (uint32_t j = a->free_count; j > at; --j)
    a->free_ranges[j] = a->free_ranges[j - 1u];
  a->free_ranges[at] = {base, tokens};
  ++a->free_count;
  if (at &&
      a->free_ranges[at - 1u].base + a->free_ranges[at - 1u].tokens == base) {
    a->free_ranges[at - 1u].tokens += tokens;
    for (uint32_t j = at + 1u; j < a->free_count; ++j)
      a->free_ranges[j - 1u] = a->free_ranges[j];
    --a->free_count;
    --at;
  }
  if (at + 1u < a->free_count &&
      a->free_ranges[at].base + a->free_ranges[at].tokens ==
          a->free_ranges[at + 1u].base) {
    a->free_ranges[at].tokens += a->free_ranges[at + 1u].tokens;
    for (uint32_t j = at + 2u; j < a->free_count; ++j)
      a->free_ranges[j - 1u] = a->free_ranges[j];
    --a->free_count;
  }
  return LIGHT_OK;
}

extern "C" uint32_t
light_context_free_tokens(const light_context_allocator *a) {
  uint64_t total = 0u;
  if (!a)
    return 0u;
  for (uint32_t i = 0; i < a->free_count; ++i)
    total += a->free_ranges[i].tokens;
  return total <= UINT32_MAX ? (uint32_t)total : 0u;
}
extern "C" uint32_t
light_context_largest_free(const light_context_allocator *a) {
  uint32_t largest = 0u;
  if (!a)
    return 0u;
  for (uint32_t i = 0; i < a->free_count; ++i)
    largest = std::max(largest, a->free_ranges[i].tokens);
  return largest;
}

extern "C" light_status light_context_plan_compaction(
    const light_context_allocator *a, const light_request_descriptor *requests,
    uint32_t count, light_compaction_move *moves, uint32_t capacity,
    uint32_t *move_count, uint64_t *tokens_moved) {
  if (!a)
    return LIGHT_ERR_ARGUMENT;
  return light_context_plan_compaction_for(a, requests, count,
                                           light_context_free_tokens(a), moves,
                                           capacity, move_count, tokens_moved);
}

extern "C" light_status light_context_plan_compaction_for(
    const light_context_allocator *a, const light_request_descriptor *requests,
    uint32_t count, uint32_t required, light_compaction_move *moves,
    uint32_t capacity, uint32_t *move_count, uint64_t *tokens_moved) {
  if (!a || (!requests && count) || !required || !move_count || !tokens_moved ||
      required % a->granularity_tokens ||
      required > light_context_free_tokens(a))
    return LIGHT_ERR_ARGUMENT;
  std::vector<const light_request_descriptor *> live;
  for (uint32_t i = 0; i < count; ++i)
    if (!terminal(requests[i].state))
      live.push_back(&requests[i]);
  std::sort(live.begin(), live.end(), [](const auto *x, const auto *y) {
    return x->kv_base < y->kv_base;
  });
  uint32_t prior_end = 0u;
  for (const auto *r : live) {
    if (!r->reserved_tokens ||
        r->kv_base + r->reserved_tokens > a->capacity_tokens ||
        r->kv_base < prior_end || r->context_tokens > r->requested_tokens ||
        r->requested_tokens > r->reserved_tokens)
      return LIGHT_ERR_STATE;
    prior_end = r->kv_base + r->reserved_tokens;
  }
  for (uint32_t i = 0; i < a->free_count; ++i)
    if (a->free_ranges[i].tokens >= required) {
      *move_count = 0u;
      *tokens_moved = 0u;
      return LIGHT_OK;
    }

  std::vector<light_compaction_move> best;
  uint64_t best_tokens = UINT64_MAX;
  for (uint32_t start = 0; start < live.size(); ++start) {
    uint32_t cursor =
        start ? live[start - 1u]->kv_base + live[start - 1u]->reserved_tokens
              : 0u;
    std::vector<light_compaction_move> candidate;
    uint64_t moved = 0u;
    for (uint32_t at = start; at < live.size(); ++at) {
      const auto *r = live[at];
      if (r->kv_base != cursor) {
        candidate.push_back(
            {r->request_id, r->kv_base, cursor, r->reserved_tokens});
        moved += r->reserved_tokens;
      }
      cursor += r->reserved_tokens;
      const uint32_t next =
          at + 1u < live.size() ? live[at + 1u]->kv_base : a->capacity_tokens;
      if (next - cursor >= required) {
        if (moved < best_tokens ||
            (moved == best_tokens && candidate.size() < best.size())) {
          best = candidate;
          best_tokens = moved;
        }
        break;
      }
    }
  }
  if (best_tokens == UINT64_MAX)
    return LIGHT_ERR_STATE;
  if (!moves || best.size() > capacity)
    return LIGHT_ERR_NOMEM;
  for (uint32_t i = 0; i < best.size(); ++i)
    moves[i] = best[i];
  *move_count = (uint32_t)best.size();
  *tokens_moved = best_tokens;
  return LIGHT_OK;
}

extern "C" light_status light_context_apply_compaction(
    light_context_allocator *a, light_request_descriptor *requests,
    uint32_t count, const light_compaction_move *moves, uint32_t move_count,
    light_context_move_fn move, void *user) {
  if (!a || (!requests && count) || (!moves && move_count) ||
      (move_count && !move))
    return LIGHT_ERR_ARGUMENT;
  for (uint32_t i = 0; i < move_count; ++i) {
    bool found = false;
    for (uint32_t j = 0; j < count; ++j)
      if (requests[j].request_id == moves[i].request_id &&
          requests[j].kv_base == moves[i].old_base &&
          requests[j].reserved_tokens == moves[i].reserved_tokens) {
        found = true;
        break;
      }
    if (!found)
      return LIGHT_ERR_STATE;
  }
  for (uint32_t i = 0; i < move_count; ++i) {
    light_status s = move(user, moves[i].new_base, moves[i].old_base,
                          moves[i].reserved_tokens);
    if (s != LIGHT_OK)
      return s;
  }
  for (uint32_t i = 0; i < move_count; ++i) {
    bool found = false;
    for (uint32_t j = 0; j < count; ++j)
      if (requests[j].request_id == moves[i].request_id &&
          requests[j].kv_base == moves[i].old_base) {
        requests[j].kv_base = moves[i].new_base;
        found = true;
        break;
      }
    if (!found)
      return LIGHT_ERR_STATE;
  }
  std::vector<const light_request_descriptor *> live;
  for (uint32_t i = 0; i < count; ++i)
    if (!terminal(requests[i].state))
      live.push_back(&requests[i]);
  std::sort(live.begin(), live.end(), [](const auto *x, const auto *y) {
    return x->kv_base < y->kv_base;
  });
  a->free_count = 0u;
  uint32_t cursor = 0u;
  for (const auto *r : live) {
    if (r->kv_base < cursor)
      return LIGHT_ERR_STATE;
    if (r->kv_base > cursor)
      a->free_ranges[a->free_count++] = {cursor, r->kv_base - cursor};
    cursor = r->kv_base + r->reserved_tokens;
  }
  if (cursor < a->capacity_tokens)
    a->free_ranges[a->free_count++] = {cursor, a->capacity_tokens - cursor};
  return LIGHT_OK;
}
