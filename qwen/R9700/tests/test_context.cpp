#include "light_context.h"
#include <cassert>
#include <cstring>
#include <vector>
struct memory {
  std::vector<unsigned char> bytes;
  uint32_t stride;
};
static light_status move_range(void *user, uint32_t dst, uint32_t src,
                               uint32_t tokens) {
  memory *m = static_cast<memory *>(user);
  std::memmove(m->bytes.data() + (uint64_t)dst * m->stride,
               m->bytes.data() + (uint64_t)src * m->stride,
               (uint64_t)tokens * m->stride);
  return LIGHT_OK;
}
static light_status fail_move(void *, uint32_t, uint32_t, uint32_t) {
  return LIGHT_ERR_IO;
}
static void test_resize() {
  light_context_allocator a{};
  light_context_allocator_init(&a, 1024u, LIGHT_CONTEXT_GRANULARITY);
  uint32_t base = 0u;
  assert(light_context_allocate(&a, 1024u, &base) == LIGHT_OK);
  assert(light_context_resize(&a, 2048u) == LIGHT_OK);
  assert(a.free_count == 1u && a.free_ranges[0].base == 1024u &&
         light_context_free_tokens(&a) == 1024u);
  assert(light_context_resize(&a, 3072u) == LIGHT_OK);
  assert(a.free_count == 1u && light_context_largest_free(&a) == 2048u);
  assert(light_context_allocate(&a, 256u, &base) == LIGHT_OK && base == 1024u);
  assert(light_context_release(&a, 0u, 1024u) == LIGHT_OK);
  const auto before = a;
  // Free space below an occupied tail must not justify removing that tail.
  assert(light_context_resize(&a, 1024u) == LIGHT_ERR_BUSY);
  assert(std::memcmp(&a, &before, sizeof(a)) == 0);
  for (uint32_t invalid : {0u, 1279u, LIGHT_CONTEXT_ARENA_TOKENS + 256u}) {
    assert(light_context_resize(&a, invalid) == LIGHT_ERR_ARGUMENT);
    assert(std::memcmp(&a, &before, sizeof(a)) == 0);
  }
  assert(light_context_resize(&a, 1536u) == LIGHT_OK);
  assert(a.capacity_tokens == 1536u && light_context_free_tokens(&a) == 1280u);
  assert(light_context_resize(&a, 1280u) == LIGHT_OK);
  assert(a.free_count == 1u && light_context_free_tokens(&a) == 1024u);
  assert(light_context_release(&a, base, 256u) == LIGHT_OK);
  assert(light_context_resize(&a, 256u) == LIGHT_OK);
  assert(light_context_free_tokens(&a) == 256u);
  assert(light_context_resize(&a, LIGHT_CONTEXT_ARENA_TOKENS) == LIGHT_OK);
  assert(light_context_free_tokens(&a) == LIGHT_CONTEXT_ARENA_TOKENS);
  const auto unchanged = a;
  assert(light_context_resize(&a, a.capacity_tokens) == LIGHT_OK);
  assert(std::memcmp(&a, &unchanged, sizeof(a)) == 0);

  a.free_ranges[0].tokens += 256u;
  const auto invalid_allocator = a;
  assert(light_context_resize(&a, 1024u) == LIGHT_ERR_STATE);
  assert(std::memcmp(&a, &invalid_allocator, sizeof(a)) == 0);
  light_context_allocator empty{};
  assert(light_context_resize(&empty, 1024u) == LIGHT_ERR_ARGUMENT);
  assert(light_context_resize(nullptr, 1024u) == LIGHT_ERR_ARGUMENT);
}
int main() {
  test_resize();
  light_context_allocator a{};
  light_context_allocator_init(&a, 2048u, 256u);
  light_context_limits limits{4096u, 2048u};
  uint32_t requested = 0, reserved = 0;
  assert(light_context_required(&a, &limits, 257u, 1u, &requested, &reserved) ==
         LIGHT_OK);
  assert(requested == 258u && reserved == 512u);
  assert(light_context_required(&a, &limits, 2048u, 1u, &requested,
                                &reserved) == LIGHT_ERR_NOMEM);
  uint32_t x = 0, y = 0, z = 0;
  assert(light_context_allocate(&a, 512u, &x) == LIGHT_OK && x == 0u);
  assert(light_context_allocate(&a, 1024u, &y) == LIGHT_OK && y == 512u);
  assert(light_context_allocate(&a, 512u, &z) == LIGHT_OK && z == 1536u);
  assert(light_context_free_tokens(&a) == 0u);
  assert(light_context_release(&a, x, 512u) == LIGHT_OK);
  assert(light_context_release(&a, z, 512u) == LIGHT_OK);
  assert(light_context_free_tokens(&a) == 1024u &&
         light_context_largest_free(&a) == 512u);
  assert(light_context_allocate(&a, 1024u, &x) == LIGHT_ERR_NOMEM);
  light_request_descriptor r[1]{};
  r[0] = {7u,    y,
          1024u, 900u,
          700u,  LIGHT_CONTEXT_NO_LANE,
          200u,  0u,
          0u,    LIGHT_REQUEST_DECODING};
  light_compaction_move moves[1]{};
  uint32_t move_count = 0;
  uint64_t moved = 0;
  assert(light_context_plan_compaction(&a, r, 1, moves, 1, &move_count,
                                       &moved) == LIGHT_OK);
  assert(move_count == 1u && moves[0].old_base == 512u &&
         moves[0].new_base == 0u && moved == 1024u);
  memory m{std::vector<unsigned char>(2048u, 0xcc), 1u};
  for (uint32_t i = 0; i < 1024u; i++)
    m.bytes[512u + i] = (unsigned char)(i & 255u);
  const light_request_descriptor before_request = r[0];
  const light_context_allocator before_allocator = a;
  assert(light_context_apply_compaction(&a, r, 1, moves, move_count, fail_move,
                                        nullptr) == LIGHT_ERR_IO);
  assert(std::memcmp(&r[0], &before_request, sizeof(r[0])) == 0);
  assert(std::memcmp(&a, &before_allocator, sizeof(a)) == 0);
  assert(light_context_apply_compaction(&a, r, 1, moves, move_count, move_range,
                                        &m) == LIGHT_OK);
  assert(r[0].kv_base == 0u && light_context_largest_free(&a) == 1024u);
  assert(light_context_resize(&a, 1024u) == LIGHT_OK);
  assert(light_context_free_tokens(&a) == 0u);
  for (uint32_t i = 0; i < 1024u; i++)
    assert(m.bytes[i] == (unsigned char)(i & 255u));
  assert(light_context_release(&a, 0u, 1024u) == LIGHT_OK);
  assert(light_context_largest_free(&a) == 1024u);

  light_context_allocator targeted{};
  light_context_allocator_init(&targeted, 1536u, 256u);
  uint32_t bases[6]{};
  for (uint32_t i = 0; i < 6u; ++i)
    assert(light_context_allocate(&targeted, 256u, &bases[i]) == LIGHT_OK);
  assert(light_context_release(&targeted, bases[0], 256u) == LIGHT_OK);
  assert(light_context_release(&targeted, bases[2], 256u) == LIGHT_OK);
  assert(light_context_release(&targeted, bases[4], 256u) == LIGHT_OK);
  light_request_descriptor live[3]{
      {11u, bases[1], 256u, 200u, 100u, LIGHT_CONTEXT_NO_LANE, 100u, 0u, 0u,
       LIGHT_REQUEST_DECODING},
      {12u, bases[3], 256u, 200u, 100u, LIGHT_CONTEXT_NO_LANE, 100u, 0u, 0u,
       LIGHT_REQUEST_DECODING},
      {13u, bases[5], 256u, 200u, 100u, LIGHT_CONTEXT_NO_LANE, 100u, 0u, 0u,
       LIGHT_REQUEST_DECODING}};
  light_compaction_move targeted_moves[3]{};
  assert(light_context_plan_compaction_for(&targeted, live, 3u, 512u,
                                           targeted_moves, 3u, &move_count,
                                           &moved) == LIGHT_OK);
  assert(move_count == 1u && moved == 256u);
  memory targeted_memory{std::vector<unsigned char>(1536u, 0u), 1u};
  assert(light_context_apply_compaction(&targeted, live, 3u, targeted_moves,
                                        move_count, move_range,
                                        &targeted_memory) == LIGHT_OK);
  assert(light_context_largest_free(&targeted) == 512u);
}
