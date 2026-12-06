// Real-projector cache integration check. Run only with coordinated GPU ownership.
// Usage: test_vision_cache_images PROJECTOR IMAGE [IMAGE ...]
// Encoded PNG/JPEG inputs must be distinct and their results fit a 256 MiB cache.
// Two contexts: cache disabled reference; fresh cache cold then warm. No LM load.
#include "light_vision.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr uint64_t mib = 1024ull * 1024ull;
constexpr uint64_t cache_bytes = 256ull * mib;
constexpr uint64_t max_image_bytes = 32ull * mib;
constexpr uint64_t max_input_bytes = 128ull * mib;
constexpr size_t max_images = 8;

void require(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}
void check(light_status status, const char *operation) {
  if (status == LIGHT_OK) return;
  std::fprintf(stderr, "operation=%s status=%d\n", operation, int(status));
  throw std::runtime_error("vision API failed");
}
uint64_t hash_bytes(const void *data, size_t size) {
  // Diagnostic fingerprint only. Equality always checks the complete byte span.
  uint64_t hash = 14695981039346656037ull;
  const auto *bytes = static_cast<const unsigned char *>(data);
  for (size_t i = 0; i < size; ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
  return hash;
}

struct cache_environment {
  bool present = false;
  std::string original;
  cache_environment() {
    const char *value = std::getenv("LIGHT_VISION_CACHE_MB");
    if (value) { present = true; original = value; }
  }
  static void set(const char *value) {
#ifdef _WIN32
    require(_putenv_s("LIGHT_VISION_CACHE_MB", value) == 0, "set cache environment failed");
#else
    require(setenv("LIGHT_VISION_CACHE_MB", value, 1) == 0, "set cache environment failed");
#endif
  }
  ~cache_environment() {
#ifdef _WIN32
    (void)_putenv_s("LIGHT_VISION_CACHE_MB", present ? original.c_str() : "");
#else
    if (present) (void)setenv("LIGHT_VISION_CACHE_MB", original.c_str(), 1);
    else (void)unsetenv("LIGHT_VISION_CACHE_MB");
#endif
  }
};
struct context {
  light_vision value{};
  context() { light_vision_init(&value); }
  ~context() { light_vision_free(&value); }
  context(const context &) = delete;
  context &operator=(const context &) = delete;
};
struct result {
  light_vision_result value{};
  ~result() { light_vision_result_free(&value); }
  result() = default;
  result(const result &) = delete;
  result &operator=(const result &) = delete;
};
struct reference {
  light_vision_result metadata{};
  std::vector<float> embeddings;
};

std::vector<uint8_t> read_image(const char *path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  require(bool(file), "cannot open image input");
  const std::streamoff length = file.tellg();
  require(length > 0 && uint64_t(length) <= max_image_bytes, "image file must be 1..32 MiB");
  std::vector<uint8_t> bytes(static_cast<size_t>(length));
  file.seekg(0);
  require(bool(file.read(reinterpret_cast<char *>(bytes.data()), length)), "cannot read complete image input");
  return bytes;
}

size_t validate_result(const light_vision_result &r, const light_vision_limits &limits) {
  require(r.embeddings && r.visual_tokens, "empty embedding result");
  require(r.visual_tokens <= limits.max_visual_tokens, "visual token limit exceeded");
  require(uint64_t(r.grid_width) * r.grid_height == r.visual_tokens, "grid/token mismatch");
  require(r.source_width && r.source_height && r.source_width <= limits.max_width &&
              r.source_height <= limits.max_height &&
              uint64_t(r.source_width) * r.source_height <= limits.max_pixels,
          "source dimensions exceed configured limits");
  const uint64_t elements = uint64_t(r.visual_tokens) * LIGHT_VISION_EMBEDDING_DIM;
  require(elements <= std::numeric_limits<size_t>::max() / sizeof(float), "embedding size overflow");
  require(r.host_bytes == elements * sizeof(float), "host byte count mismatch");
  for (size_t i = 0; i < size_t(elements); ++i)
    require(std::isfinite(r.embeddings[i]), "nonfinite embedding value");
  return size_t(elements);
}

bool compare(const reference &expected, const light_vision_result &actual,
             const light_vision_limits &limits, size_t index, const char *phase) {
  const size_t elements = validate_result(actual, limits);
  const auto &e = expected.metadata;
  const bool metadata_equal = e.visual_tokens == actual.visual_tokens && e.grid_width == actual.grid_width &&
              e.grid_height == actual.grid_height && e.source_width == actual.source_width &&
              e.source_height == actual.source_height && e.host_bytes == actual.host_bytes;
  const size_t expected_bytes = expected.embeddings.size() * sizeof(float);
  const size_t bytes = elements * sizeof(float);
  const bool equal = metadata_equal && expected_bytes == bytes &&
                     std::memcmp(expected.embeddings.data(), actual.embeddings, bytes) == 0;
  const size_t shared = std::min(elements, expected.embeddings.size());
  size_t different_floats = std::max(elements, expected.embeddings.size()) - shared;
  double max_absolute_difference = 0.0;
  for (size_t i = 0; i < shared; ++i) {
    different_floats += std::memcmp(&expected.embeddings[i], &actual.embeddings[i], sizeof(float)) != 0;
    max_absolute_difference = std::max(max_absolute_difference,
        std::fabs(double(expected.embeddings[i]) - double(actual.embeddings[i])));
  }
  std::printf("phase=%s image_index=%zu visual_tokens=%u float_count=%zu byte_count=%zu "
              "cache_hit=%u expected_fnv1a64=%016llx actual_fnv1a64=%016llx exact_equal=%u "
              "metadata_equal=%u different_float_bitpatterns=%zu max_absolute_difference=%.17g\n",
              phase, index, actual.visual_tokens, elements, bytes, actual.cache_hit,
              static_cast<unsigned long long>(hash_bytes(expected.embeddings.data(), expected_bytes)),
              static_cast<unsigned long long>(hash_bytes(actual.embeddings, bytes)), unsigned(equal),
              unsigned(metadata_equal), different_floats, max_absolute_difference);
  std::fflush(stdout);
  if (!equal) {
    const auto *a = reinterpret_cast<const uint8_t *>(expected.embeddings.data());
    const auto *b = reinterpret_cast<const uint8_t *>(actual.embeddings);
    size_t first = 0;
    while (first < std::min(bytes, expected_bytes) && a[first] == b[first]) ++first;
    std::fprintf(stderr, "phase=%s image_index=%zu first_different_byte=%zu\n", phase, index, first);
  }
  return equal;
}

void cache_stats(const light_vision &v, const char *phase) {
  const auto &s = v.cache;
  std::printf("phase=%s hits=%llu misses=%llu evictions=%llu resident_bytes=%llu "
              "capacity_bytes=%llu insert_failures=%llu\n", phase,
              static_cast<unsigned long long>(s.hits), static_cast<unsigned long long>(s.misses),
              static_cast<unsigned long long>(s.evictions), static_cast<unsigned long long>(s.resident_bytes),
              static_cast<unsigned long long>(s.capacity_bytes), static_cast<unsigned long long>(s.insert_failures));
  std::fflush(stdout);
}
} // namespace

int main(int argc, char **argv) {
  if (argc < 3 || size_t(argc - 2) > max_images) {
    std::fprintf(stderr, "usage: test_vision_cache_images PROJECTOR IMAGE [IMAGE ...] (1..8 unique PNG/JPEG files)\n");
    return 2;
  }
  try {
    std::vector<std::vector<uint8_t>> images;
    uint64_t input_bytes = 0;
    for (int i = 2; i < argc; ++i) {
      auto bytes = read_image(argv[i]);
      input_bytes += bytes.size();
      require(input_bytes <= max_input_bytes, "total input bytes exceed 128 MiB test budget");
      require(std::find(images.begin(), images.end(), bytes) == images.end(), "duplicate encoded input bytes");
      std::printf("image_index=%zu encoded_bytes=%zu encoded_fnv1a64=%016llx\n", images.size(),
                  bytes.size(), static_cast<unsigned long long>(hash_bytes(bytes.data(), bytes.size())));
      images.push_back(std::move(bytes));
    }
    light_vision_limits limits{};
    light_vision_limits_default(&limits);
    cache_environment environment;
    std::vector<reference> references;
    std::vector<reference> cold_references;
    bool fresh_exact = true, warm_exact = true;
    uint64_t retained_bytes = input_bytes;
    {
      cache_environment::set("0");
      context uncached;
      check(light_vision_load(&uncached.value, argv[1], &limits), "load_uncached");
      require(uncached.value.cache.capacity_bytes == 0, "uncached context has nonzero cache capacity");
      for (size_t i = 0; i < images.size(); ++i) {
        result r;
        check(light_vision_encode(&uncached.value, images[i].data(), images[i].size(), &r.value), "encode_uncached");
        const size_t elements = validate_result(r.value, limits);
        require(r.value.cache_hit == 0, "uncached encode reported cache hit");
        retained_bytes += elements * sizeof(float) + 4096u;
        require(retained_bytes <= cache_bytes, "fixture set will not fit bounded 256 MiB cache");
        reference saved;
        saved.metadata = r.value;
        saved.metadata.embeddings = nullptr;
        saved.embeddings.assign(r.value.embeddings, r.value.embeddings + elements);
        compare(saved, r.value, limits, i, "uncached_reference");
        references.push_back(std::move(saved));
      }
      cache_stats(uncached.value, "uncached_complete");
      require(uncached.value.cache.hits == 0 && uncached.value.cache.misses == images.size() &&
                  uncached.value.cache.resident_bytes == 0 && uncached.value.cache.evictions == 0,
              "disabled cache counters/residency unexpected");
    } // Frees the entire uncached projector before the cached context is loaded.
    {
      cache_environment::set("256");
      context cached;
      check(light_vision_load(&cached.value, argv[1], &limits), "load_cached");
      require(cached.value.cache.capacity_bytes == cache_bytes && cached.value.cache.hits == 0 &&
                  cached.value.cache.misses == 0 && cached.value.cache.resident_bytes == 0,
              "fresh cached context has unexpected state");
      for (unsigned warm = 0; warm < 2; ++warm) {
        for (size_t i = 0; i < images.size(); ++i) {
          result r;
          check(light_vision_encode(&cached.value, images[i].data(), images[i].size(), &r.value), "encode_cached");
          require(r.value.cache_hit == warm, "unexpected cold/warm cache-hit flag");
          if (warm) require(r.value.decode_ns == 0 && r.value.preprocess_ns == 0 && r.value.encode_ns == 0,
                            "warm hit reran decode/preprocess/encoder");
          if (!warm) {
            fresh_exact &= compare(references[i], r.value, limits, i, "fresh_context_vs_uncached");
            reference own_cold;
            own_cold.metadata = r.value;
            own_cold.metadata.embeddings = nullptr;
            const size_t elements = size_t(r.value.visual_tokens) * LIGHT_VISION_EMBEDDING_DIM;
            own_cold.embeddings.assign(r.value.embeddings, r.value.embeddings + elements);
            cold_references.push_back(std::move(own_cold));
          } else {
            // Always test the cache against the exact payload inserted in this
            // context, even if a fresh encoder execution differed from baseline.
            warm_exact &= compare(cold_references[i], r.value, limits, i, "warm_vs_own_cold");
          }
        }
        cache_stats(cached.value, warm ? "warm_complete" : "cold_complete");
        require(cached.value.cache.misses == images.size() && cached.value.cache.hits == warm * images.size(),
                "cold/warm cache counters unexpected");
        require(cached.value.cache.evictions == 0 && cached.value.cache.insert_failures == 0 &&
                    cached.value.cache.resident_bytes > 0 && cached.value.cache.resident_bytes <= cache_bytes,
                "cache retention or insertion failed");
      }
    }
    std::printf("vision_cache_images=%s images=%zu uncached_encodes=%zu cold_encodes=%zu warm_hits=%zu "
                "fresh_context_exact=%u warm_copy_exact=%u "
                "float_comparison=byte_exact metadata_comparison=semantic\n",
                fresh_exact && warm_exact ? "pass" : "fail", images.size(), images.size(),
                images.size(), images.size(), unsigned(fresh_exact), unsigned(warm_exact));
    return fresh_exact && warm_exact ? 0 : 1;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "vision_cache_images=fail reason=%s\n", error.what());
    return 1;
  }
}
