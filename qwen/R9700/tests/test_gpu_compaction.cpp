#include "light_compaction.h"
#include "light_context.h"
#include "light_runtime.h"
#include "../tools/light_prefill_clone.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <hip/hip_runtime.h>
#include <vector>

static void check_prefill_copy(unsigned char *arena, unsigned char *scratch) {
  constexpr size_t head_bytes = 512u, heads = LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN / head_bytes;
  constexpr uint32_t used = 253, src_pitch = 512, dst_pitch = 256;
  constexpr uint32_t state_bytes = 16384;
  light::prefill::private_state src{}, dst{};
  src.recurrent = {0, 0, 0, state_bytes, state_bytes, scratch};
  dst.recurrent = {1, 0, state_bytes, state_bytes, state_bytes, scratch + state_bytes};
  src.kv.base_token = 0;
  src.kv.context_capacity = src_pitch;
  src.kv.address = arena;
  dst.kv.base_token = src_pitch;
  dst.kv.context_capacity = dst_pitch;
  dst.kv.address = arena + src_pitch * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN;
  std::vector<unsigned char> input(src_pitch * heads * head_bytes), output(dst_pitch * heads * head_bytes);
  for (size_t i = 0; i < input.size(); ++i) input[i] = (i / 457 + i) % 251;
  assert(hipMemcpy(src.kv.address, input.data(), input.size(), hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemcpy(src.recurrent.address, input.data(), state_bytes, hipMemcpyHostToDevice) == hipSuccess);
  assert(hipMemset(dst.kv.address, 0xfe, output.size()) == hipSuccess);
  assert(hipMemset(dst.recurrent.address, 0xfe, state_bytes) == hipSuccess);
  assert(light::prefill::copy(src, src, used) == LIGHT_ERR_ARGUMENT);
  assert(light::prefill::copy(src, dst, dst_pitch + 1) == LIGHT_ERR_ARGUMENT);
  assert(light::prefill::copy(src, dst, used) == LIGHT_OK);
  assert(hipMemcpy(output.data(), dst.kv.address, output.size(), hipMemcpyDeviceToHost) == hipSuccess);
  for (size_t h = 0; h < heads; ++h) {
    auto begin = output.begin() + h * dst_pitch * head_bytes;
    auto end = begin + used * head_bytes;
    assert(std::equal(begin, end, input.begin() + h * src_pitch * head_bytes));
    assert(std::all_of(end, begin + dst_pitch * head_bytes, [](auto v) { return v == 0xfe; }));
  }
  assert(hipMemcpy(output.data(), dst.recurrent.address, state_bytes, hipMemcpyDeviceToHost) == hipSuccess);
  assert(std::equal(output.begin(), output.begin() + state_bytes, input.begin()));
}
int main() {
  constexpr uint32_t capacity = 1024u, guard = 4096u;
  const uint64_t arena_bytes =
      (uint64_t)capacity * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN;
  unsigned char *raw = nullptr, *scratch = nullptr;
  assert(hipMalloc((void **)&raw, arena_bytes + 2u * guard) == hipSuccess);
  assert(hipMalloc((void **)&scratch,
                   256ull * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN) == hipSuccess);
  assert(hipMemset(raw, 0x7d, arena_bytes + 2u * guard) == hipSuccess);
  unsigned char *arena = raw + guard;
  light_context_allocator allocator{};
  light_context_allocator_init(&allocator, capacity, 256u);
  uint32_t a = 0, b = 0, c = 0;
  assert(light_context_allocate(&allocator, 256u, &a) == LIGHT_OK);
  assert(light_context_allocate(&allocator, 512u, &b) == LIGHT_OK);
  assert(light_context_allocate(&allocator, 256u, &c) == LIGHT_OK);
  assert(hipMemset(arena + (uint64_t)b * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN,
                   0x31,
                   256ull * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN) == hipSuccess);
  assert(hipMemset(
             arena + (uint64_t)(b + 256u) * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN,
             0x62, 256ull * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN) == hipSuccess);
  assert(light_context_release(&allocator, a, 256u) == LIGHT_OK);
  assert(light_context_release(&allocator, c, 256u) == LIGHT_OK);
  light_request_descriptor request{9u,   b,
                                   512u, 500u,
                                   400u, LIGHT_CONTEXT_NO_LANE,
                                   100u, 0u,
                                   0u,   LIGHT_REQUEST_DECODING};
  light_compaction_move move{};
  uint32_t count = 0;
  uint64_t moved = 0;
  assert(light_context_plan_compaction(&allocator, &request, 1u, &move, 1u,
                                       &count, &moved) == LIGHT_OK);
  assert(count == 1u && move.old_base == 256u && move.new_base == 0u &&
         moved == 512u);
  light_gpu_compactor gpu{arena, scratch,
                          256ull * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN, nullptr, capacity};
  assert(light_gpu_move_context(&gpu, capacity, 0u, 1u) == LIGHT_ERR_ARGUMENT);
  assert(light_gpu_move_context(&gpu, 0u, capacity, 1u) == LIGHT_ERR_ARGUMENT);
  assert(light_gpu_move_context(&gpu, UINT32_MAX, 0u, 1u) == LIGHT_ERR_ARGUMENT);
  const auto begin = std::chrono::steady_clock::now();
  assert(light_context_apply_compaction(&allocator, &request, 1u, &move, count,
                                        light_gpu_move_context,
                                        &gpu) == LIGHT_OK);
  const uint64_t duration_ns =
      (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - begin)
          .count();
  assert(request.kv_base == 0u);
  std::vector<unsigned char> sample(8192u);
  assert(hipMemcpy(sample.data(), arena, sample.size(),
                   hipMemcpyDeviceToHost) == hipSuccess);
  for (auto v : sample)
    assert(v == 0x31u);
  assert(hipMemcpy(sample.data(),
                   arena + 256ull * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN,
                   sample.size(), hipMemcpyDeviceToHost) == hipSuccess);
  for (auto v : sample)
    assert(v == 0x62u);
  std::vector<unsigned char> guards(guard);
  // Shift left by one old half-span while expanding. Some heads move left
  // and others right. Check every used byte, including overlapping copies.
  constexpr uint32_t head_bytes = 512, heads = LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN / head_bytes;
  constexpr uint32_t old_stride = 512, new_stride = 1024, used = 509;
  std::vector<unsigned char> src(old_stride * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN);
  for (uint32_t h = 0; h < heads; ++h)
    for (uint32_t i = 0; i < old_stride * head_bytes; ++i)
      src[h * old_stride * head_bytes + i] = (h * 11 + (i / 503) + i) % 251;
  assert(hipMemcpy(arena + 256 * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN, src.data(), src.size(),
                   hipMemcpyHostToDevice) == hipSuccess);
  gpu.scratch_bytes = 64 * 1024;
  assert(light_gpu_relayout_context(&gpu, 0, new_stride, 256, old_stride, used) == LIGHT_OK);
  std::vector<unsigned char> head(used * head_bytes);
  for (uint32_t h = 0; h < heads; ++h) {
    assert(hipMemcpy(head.data(), arena + h * new_stride * head_bytes, head.size(),
                     hipMemcpyDeviceToHost) == hipSuccess);
    assert(std::equal(head.begin(), head.end(), src.begin() + h * old_stride * head_bytes));
  }
  assert(hipMemcpy(guards.data(), raw, guard, hipMemcpyDeviceToHost) ==
         hipSuccess);
  for (auto v : guards)
    assert(v == 0x7du);
  std::printf("gpu_compaction bytes=%llu duration_ns=%llu\n",
              (unsigned long long)(moved * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN),
              (unsigned long long)duration_ns);
  assert(hipMemcpy(guards.data(), raw + guard + arena_bytes, guard,
                   hipMemcpyDeviceToHost) == hipSuccess);
  for (auto v : guards)
    assert(v == 0x7du);
  check_prefill_copy(arena, scratch);
  (void)hipFree(scratch);
  (void)hipFree(raw);
}
