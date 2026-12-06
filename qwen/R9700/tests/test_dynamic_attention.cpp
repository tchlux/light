#include "light_model_ops.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <vector>
int main() {
  assert(light_fattn_prefill_256_capacity(
             (float *)1, (void *)1, UINT64_MAX, (const float *)1,
             (const void *)1, 475u, 4096u, 8192u, nullptr) ==
         LIGHT_ERR_ARGUMENT);
  constexpr uint32_t rows = 8u, width = 6144u;
  std::vector<float> hq((uint64_t)rows * width);
  for (size_t i = 0; i < hq.size(); ++i)
    hq[i] = ((int)(i * 17u % 101u) - 50) * 0.002f;
  float *dq = nullptr, *dout = nullptr, *dref = nullptr, *partial = nullptr;
  void *descriptor = nullptr;
  assert(hipMalloc((void **)&dq, hq.size() * sizeof(float)) == hipSuccess);
  assert(hipMalloc((void **)&dout, hq.size() * sizeof(float)) == hipSuccess);
  assert(hipMalloc((void **)&dref, hq.size() * sizeof(float)) == hipSuccess);
  assert(hipMalloc((void **)&partial, 8ull * 24u * 2u * 32u * 10u * 4u) ==
         hipSuccess);
  assert(hipMalloc(&descriptor, 512u) == hipSuccess);
  assert(hipMemcpy(dq, hq.data(), hq.size() * sizeof(float),
                   hipMemcpyHostToDevice) == hipSuccess);
  const float *cache[rows]{};
  uint32_t capacity[rows]{}, context[rows]{};
  std::vector<void *> allocations;
  const uint16_t patterns[] = {0x0000u, 0x2800u, 0x2c00u, 0x3000u,
                               0xa800u, 0xac00u, 0xb000u};
  for (uint32_t r = 0; r < rows; ++r) {
    capacity[r] = (r & 1u) ? 512u : 256u;
    context[r] = 3u + r * 7u;
    void *p = nullptr;
    uint64_t bytes = (uint64_t)capacity[r] * 4096u;
    assert(hipMalloc(&p, bytes) == hipSuccess);
    allocations.push_back(p);
    std::vector<uint16_t> host(bytes / 2u);
    for (size_t i = 0; i < host.size(); ++i)
      host[i] =
          patterns[(i + r * 13u) % (sizeof(patterns) / sizeof(patterns[0]))];
    assert(hipMemcpy(p, host.data(), bytes, hipMemcpyHostToDevice) ==
           hipSuccess);
    cache[r] = (const float *)p;
  }
  for (uint32_t active : {2u, 3u, 5u, 6u, 7u}) {
    const uint32_t mask = (1u << active) - 1u;
    assert(hipMemset(dout, 0xa5, hq.size() * sizeof(float)) == hipSuccess);
    assert(hipMemset(dref, 0, hq.size() * sizeof(float)) == hipSuccess);
    for (uint32_t r = 0; r < active; ++r)
      assert(light_attention_native_tiled_capacity(
                 dref + (uint64_t)r * width, partial,
                 8ull * 24u * 2u * 32u * 10u * 4u, dq + (uint64_t)r * width,
                 cache[r], context[r], capacity[r], nullptr) == LIGHT_OK);
    assert(light_attention_native_tiled_batch_descriptors(
               dout, partial, 8ull * 24u * 2u * 32u * 10u * 4u, dq, cache,
               capacity, context, rows, mask, descriptor, 512u,
               nullptr) == LIGHT_OK);
    assert(hipDeviceSynchronize() == hipSuccess);
    std::vector<float> out(hq.size()), ref(hq.size());
    assert(hipMemcpy(out.data(), dout, out.size() * sizeof(float),
                     hipMemcpyDeviceToHost) == hipSuccess);
    assert(hipMemcpy(ref.data(), dref, ref.size() * sizeof(float),
                     hipMemcpyDeviceToHost) == hipSuccess);
    float error = 0;
    for (uint32_t r = 0; r < active; ++r)
      for (uint32_t i = 0; i < width; ++i)
        error = std::max(error, std::fabs(out[(uint64_t)r * width + i] -
                                          ref[(uint64_t)r * width + i]));
    assert(error < 1e-6f);
    const uint32_t sentinel = 0xa5a5a5a5u;
    for (uint32_t r = active; r < rows; ++r)
      for (uint32_t i = 0; i < width; ++i)
        assert(__builtin_bit_cast(uint32_t, out[(uint64_t)r * width + i]) ==
               sentinel);
  }
  void *arena = nullptr, *metadata = nullptr;
  float *dk = nullptr, *dv = nullptr;
  constexpr uint32_t arena_capacity = 4096u;
  assert(hipMalloc(&arena, (uint64_t)arena_capacity * 65536u) == hipSuccess);
  assert(hipMalloc(&metadata, 24u * sizeof(uint32_t)) == hipSuccess);
  assert(hipMalloc((void **)&dk, (uint64_t)rows * 1024u * sizeof(float)) ==
         hipSuccess);
  assert(hipMalloc((void **)&dv, (uint64_t)rows * 1024u * sizeof(float)) ==
         hipSuccess);
  assert(hipMemset(dk, 0, (uint64_t)rows * 1024u * sizeof(float)) ==
         hipSuccess);
  assert(hipMemset(dv, 0, (uint64_t)rows * 1024u * sizeof(float)) ==
         hipSuccess);
  uint32_t host_metadata[24]{};
  for (uint32_t r = 0; r < rows; ++r) {
    host_metadata[r] = r * 512u;
    host_metadata[8u + r] = 512u;
    host_metadata[16u + r] = context[r];
    assert(hipMemcpy((unsigned char *)arena + (uint64_t)r * 512u * 65536u,
                     cache[r], (uint64_t)capacity[r] * 4096u,
                     hipMemcpyDeviceToDevice) == hipSuccess);
  }
  assert(hipMemcpy(metadata, host_metadata, sizeof(host_metadata),
                   hipMemcpyHostToDevice) == hipSuccess);
  constexpr uint32_t prepared_mask = 127u;
  assert(light_q8kv_prepare_and_store_batch(
             descriptor, arena, (uint32_t *)metadata, (uint32_t *)metadata + 8u,
             (uint32_t *)metadata + 16u, dk, dv, rows, prepared_mask, 0u,
             nullptr) == LIGHT_OK);
  assert(light_attention_native_tiled_batch_prepared(
             dout, partial, 8ull * 24u * 2u * 32u * 10u * 4u, dq, context, rows,
             prepared_mask, descriptor, nullptr) == LIGHT_OK);
  for (uint32_t r = 0; r < 7u; ++r)
    assert(light_attention_native_tiled_capacity(
               dref + (uint64_t)r * width, partial,
               8ull * 24u * 2u * 32u * 10u * 4u, dq + (uint64_t)r * width,
               (float *)((unsigned char *)arena + (uint64_t)r * 512u * 65536u),
               context[r] + 1u, 512u, nullptr) == LIGHT_OK);
  assert(hipDeviceSynchronize() == hipSuccess);
  std::vector<float> prepared(hq.size()), prepared_ref(hq.size());
  assert(hipMemcpy(prepared.data(), dout, prepared.size() * sizeof(float),
                   hipMemcpyDeviceToHost) == hipSuccess);
  assert(hipMemcpy(prepared_ref.data(), dref,
                   prepared_ref.size() * sizeof(float),
                   hipMemcpyDeviceToHost) == hipSuccess);
  for (uint32_t r = 0; r < 7u; ++r)
    for (uint32_t i = 0; i < width; ++i)
      assert(std::fabs(prepared[(uint64_t)r * width + i] -
                       prepared_ref[(uint64_t)r * width + i]) < 1e-6f);
  (void)hipFree(dv);
  (void)hipFree(dk);
  (void)hipFree(metadata);
  (void)hipFree(arena);
  for (void *p : allocations)
    (void)hipFree(p);
  (void)hipFree(descriptor);
  (void)hipFree(partial);
  (void)hipFree(dref);
  (void)hipFree(dout);
  (void)hipFree(dq);
}
