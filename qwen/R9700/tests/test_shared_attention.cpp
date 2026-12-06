#include "light_fattn_lanes.h"
#include "light_model_ops.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void require(bool ok, const char *where) {
  if (!ok) { std::fprintf(stderr, "shared attention failed at %s\n", where); std::exit(1); }
}
template<class T> struct buffer {
  T *ptr{};
  explicit buffer(size_t n) { require(hipMalloc((void **)&ptr, n * sizeof(T)) == hipSuccess, "allocate"); }
  ~buffer() { (void)hipFree(ptr); }
};
static void exact(float *a, float *b, size_t n) {
  std::vector<float> x(n), y(n);
  require(hipMemcpy(x.data(), a, n * 4, hipMemcpyDeviceToHost) == hipSuccess, "read reference");
  require(hipMemcpy(y.data(), b, n * 4, hipMemcpyDeviceToHost) == hipSuccess, "read result");
  require(!std::memcmp(x.data(), y.data(), n * 4), "bit parity");
}
int main() {
  constexpr uint32_t shared = 4096, tail = 512, capacity = shared + tail, width = 6144;
  constexpr size_t pitch = 8 * 256, stride = 32 * width;
  buffer<half> prefix(shared * pitch), tails(3 * tail * pitch), full(3 * capacity * pitch);
  buffer<float> q(3 * stride), reference(3 * stride), result(3 * stride), partial(1u << 20);
  buffer<half> mask(64 * capacity);
  std::vector<float> query(3 * stride);
  for (size_t i = 0; i < query.size(); ++i) query[i] = (int((i * 13) % 103) - 50) * .037f;
  require(hipMemcpy(q.ptr, query.data(), query.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "query");
  light_fattn_lanes group{};
  std::vector<half> cache(capacity * pitch);
  for (uint32_t i = 0; i < 3; ++i) {
    for (uint32_t h = 0; h < 8; ++h)
      for (uint32_t p = 0; p < capacity; ++p)
        for (uint32_t k = 0; k < 256; ++k)
          cache[(h * capacity + p) * 256 + k] = __float2half(
              (int((p * 37 + k * 3 + h + (p >= shared ? i * 53 : 0)) % 251) - 123) * .007f);
    auto *flat = full.ptr + i * capacity * pitch, *suffix = tails.ptr + i * tail * pitch;
    require(hipMemcpy(flat, cache.data(), cache.size() * 2, hipMemcpyHostToDevice) == hipSuccess, "flat");
    require(hipMemcpy2D(suffix, tail * 512, flat + shared * 256, capacity * 512,
                        tail * 512, 8, hipMemcpyDeviceToDevice) == hipSuccess, "tail");
    if (!i) require(hipMemcpy2D(prefix.ptr, shared * 512, flat, capacity * 512,
                                shared * 512, 8, hipMemcpyDeviceToDevice) == hipSuccess, "prefix");
    group.lane[i] = {result.ptr + i * stride, q.ptr + i * stride, suffix, prefix.ptr,
                     shared + i * 53 + 17, tail, shared};
  }
  for (uint32_t rows : {1u, 7u, 16u, 32u}) {
    for (unsigned i = 0; i < 3; ++i) {
      auto &lane = group.lane[i];
      const auto *flat = (float *)(full.ptr + i * capacity * pitch);
      float *out = reference.ptr + i * stride;
      light_status s = rows == 1 ? light_attention_native_tiled_capacity(out, partial.ptr, 4u << 20,
          lane.query, flat, lane.base + rows, capacity, nullptr) :
          rows == 7 ? light_q8_attention_native_capacity(out, lane.query, flat, rows, lane.base, capacity, nullptr) :
          light_fattn_prefill_256_capacity(out, mask.ptr, 128 * capacity, lane.query, flat,
                                           rows, lane.base, capacity, nullptr);
      require(s == LIGHT_OK, "reference launch");
      if (rows < 16) require(light_attention_split_capacity(lane.out, partial.ptr, lane.query,
          (const float *)lane.cache, rows, lane.base, tail, (const float *)lane.prefix, shared, nullptr)
          == LIGHT_OK, "short split launch");
    }
    if (rows >= 16) {
      // One lane uses an ordinary reservation. The others share the document.
      auto mixed = group;
      mixed.lane[1].shared = 0; mixed.lane[1].prefix = nullptr;
      mixed.lane[1].cache = full.ptr + capacity * pitch; mixed.lane[1].capacity = capacity;
      require(light_fattn_multi_capacity(mask.ptr, 128 * capacity, mixed, 3, rows) == LIGHT_OK, "group launch");
    }
    for (unsigned i = 0; i < 3; ++i) exact(reference.ptr + i * stride, result.ptr + i * stride, rows * width);
  }
  std::puts("three unequal contexts, private tails, mixed prefix layouts and all attention rows exact");
}
