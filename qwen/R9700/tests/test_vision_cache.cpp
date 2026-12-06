#include "light_vision_cache.h"
#include <array>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using image_bytes = std::array<uint8_t, 5>;
const image_bytes image_a{{0x89, 0x50, 0x4e, 0x47, 1}};
const image_bytes image_b{{0x89, 0x50, 0x4e, 0x47, 2}};
const image_bytes image_c{{0x89, 0x50, 0x4e, 0x47, 3}};
const light_vision_limits limits{8192u, 8192u, 33554432ull, 1u, 4096u, 4u};

struct fixture {
  std::vector<float> values;
  light_vision_result result{};
  fixture() : values(LIGHT_VISION_EMBEDDING_DIM) {
    for (size_t i = 0; i < values.size(); ++i)
      values[i] = float(int(i % 127u) - 63) / 16.0f;
    values[0] = -0.0f;
    result.embeddings = values.data();
    result.visual_tokens = 1u;
    result.grid_width = result.grid_height = 1u;
    result.source_width = 48u;
    result.source_height = 64u;
    result.decode_ns = 11u;
    result.preprocess_ns = 22u;
    result.encode_ns = 33u;
    result.host_bytes = values.size() * sizeof(float);
    result.device_bytes = 123456u;
  }
};

void insert(light_vision_cache &cache, const image_bytes &image,
            const fixture &source) {
  cache.insert(image.data(), image.size(), limits, source.result);
}

light_vision_result get(light_vision_cache &cache, const image_bytes &image) {
  light_vision_result out{};
  bool hit = false;
  assert(cache.lookup(image.data(), image.size(), limits, &out, hit) == LIGHT_OK);
  assert(hit && out.embeddings && out.cache_hit == 1u);
  return out;
}

void expect_miss(light_vision_cache &cache, const uint8_t *image, size_t bytes,
                 const light_vision_limits &key_limits) {
  light_vision_result out{};
  out.source_width = 987u;
  out.encode_ns = 654u;
  bool hit = true;
  assert(cache.lookup(image, bytes, key_limits, &out, hit) == LIGHT_OK);
  assert(!hit && !out.embeddings);
  assert(out.source_width == 987u && out.encode_ns == 654u);
}

void expect_miss(light_vision_cache &cache, const image_bytes &image) {
  expect_miss(cache, image.data(), image.size(), limits);
}

uint64_t entry_bytes(const fixture &source) {
  light_vision_cache probe;
  insert(probe, image_a, source);
  const uint64_t size = probe.stats().resident_bytes;
  assert(size >= image_a.size() + source.values.size() * sizeof(float));
  return size;
}

void test_owned_copies_and_metadata() {
  fixture source;
  const std::vector<float> expected = source.values;
  image_bytes input = image_a;
  light_vision_cache cache;
  cache.insert(input.data(), input.size(), limits, source.result);
  input.back() ^= 0xffu;
  source.values.assign(source.values.size(), 999.0f);

  auto first = get(cache, image_a);
  auto second = get(cache, image_a);
  const size_t bytes = expected.size() * sizeof(float);
  assert(first.embeddings != source.values.data());
  assert(first.embeddings != second.embeddings);
  assert(std::memcmp(first.embeddings, expected.data(), bytes) == 0);
  assert(std::memcmp(second.embeddings, expected.data(), bytes) == 0);
  assert(first.visual_tokens == 1u && first.grid_width == 1u);
  assert(first.grid_height == 1u && first.source_width == 48u);
  assert(first.source_height == 64u && first.host_bytes == bytes);
  assert(first.decode_ns == 0u && first.preprocess_ns == 0u);
  assert(first.encode_ns == 0u);
  first.embeddings[1] = 54321.0f;
  std::free(first.embeddings);
  assert(std::memcmp(second.embeddings, expected.data(), bytes) == 0);
  std::free(second.embeddings);
  auto third = get(cache, image_a);
  assert(std::memcmp(third.embeddings, expected.data(), bytes) == 0);
  std::free(third.embeddings);
  assert(cache.stats().hits == 3u && cache.stats().misses == 0u);
  assert(cache.stats().avoided_encode_ns == 3u * source.result.encode_ns);
}

void test_exact_bytes_and_limits() {
  fixture source;
  light_vision_cache cache;
  insert(cache, image_a, source);
  expect_miss(cache, image_b);
  expect_miss(cache, image_a.data(), image_a.size() - 1u, limits);
  std::array<light_vision_limits, 6> changed;
  changed.fill(limits);
  ++changed[0].max_width;
  ++changed[1].max_height;
  ++changed[2].max_pixels;
  ++changed[3].min_visual_tokens;
  ++changed[4].max_visual_tokens;
  ++changed[5].threads;
  for (const auto &key_limits : changed)
    expect_miss(cache, image_a.data(), image_a.size(), key_limits);
  assert(cache.stats().misses == 8u);
  auto hit = get(cache, image_a);
  std::free(hit.embeddings);
}

void test_budget_boundaries() {
  fixture source;
  const uint64_t size = entry_bytes(source);
  light_vision_cache disabled(0u);
  insert(disabled, image_a, source);
  expect_miss(disabled, image_a);
  assert(disabled.stats().resident_bytes == 0u);
  assert(disabled.stats().evictions == 0u);

  light_vision_cache too_small(size - 1u);
  insert(too_small, image_a, source);
  expect_miss(too_small, image_a);
  assert(too_small.stats().resident_bytes == 0u);
  assert(too_small.stats().evictions == 0u);

  light_vision_cache exact(size);
  insert(exact, image_a, source);
  assert(exact.stats().resident_bytes == exact.stats().capacity_bytes);
  auto hit = get(exact, image_a);
  std::free(hit.embeddings);
  fixture oversized;
  oversized.values.resize(2u * LIGHT_VISION_EMBEDDING_DIM);
  oversized.result.embeddings = oversized.values.data();
  oversized.result.visual_tokens = 2u;
  insert(exact, image_b, oversized);
  expect_miss(exact, image_b);
  assert(exact.stats().resident_bytes == size);
  assert(exact.stats().evictions == 0u);
  hit = get(exact, image_a);
  std::free(hit.embeddings);
}

void test_lru_and_evicted_result_lifetime() {
  fixture source;
  const uint64_t size = entry_bytes(source);
  light_vision_cache cache(2u * size);
  insert(cache, image_a, source);
  insert(cache, image_b, source);
  auto owned_b = get(cache, image_b);
  auto promoted_a = get(cache, image_a);
  std::free(promoted_a.embeddings);
  insert(cache, image_c, source);
  assert(cache.stats().evictions == 1u);
  assert(cache.stats().resident_bytes == 2u * size);
  expect_miss(cache, image_b);
  auto a = get(cache, image_a);
  auto c = get(cache, image_c);
  assert(std::memcmp(owned_b.embeddings, source.values.data(),
                     source.values.size() * sizeof(float)) == 0);
  std::free(owned_b.embeddings);
  std::free(a.embeddings);
  std::free(c.embeddings);
}

void test_context_destruction() {
  fixture source;
  light_vision_result caller_owned{};
  {
    light_vision_cache context;
    insert(context, image_a, source);
    caller_owned = get(context, image_a);
  }
  assert(std::memcmp(caller_owned.embeddings, source.values.data(),
                     source.values.size() * sizeof(float)) == 0);
  std::free(caller_owned.embeddings);
  light_vision_cache next_context;
  assert(next_context.stats().resident_bytes == 0u);
  assert(next_context.stats().hits == 0u);
  expect_miss(next_context, image_a);
}
} // namespace

int main() {
  test_owned_copies_and_metadata();
  test_exact_bytes_and_limits();
  test_budget_boundaries();
  test_lru_and_evicted_result_lifetime();
  test_context_destruction();
}
