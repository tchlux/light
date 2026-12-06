// Standalone regression for executor.cpp's partial-batch recurrent runs.
// Link the existing light model-ops, DeltaNet, stream and HIP implementations.
// This is a correctness test, not a benchmark. Default: all 255 masks and three
// slot permutations, boundary layers, and multi-step transitions. --quick uses
// a smaller mask set. Two full-stride state arenas need about 2.34 GiB of VRAM.
#include "light_deltanet.h"
#include "light_model_ops.h"
#include "light_runtime.h"
#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {
constexpr uint32_t kRows = 8, kQ = 2048, kV = 6144, kMixed = 10240;
constexpr uint64_t kConv = 3ull * kMixed;
constexpr uint64_t kMatrix = 48ull * 128 * 128;
constexpr uint64_t kLayer = kConv + kMatrix;
constexpr uint64_t kStride = LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES / sizeof(float);
constexpr uint64_t kState = kRows * kStride;
constexpr uint32_t kGuard = 64;
constexpr uint32_t kGuardBits = 0x4b654321u;
constexpr float kEps = 1e-6f;
static_assert(kStride == 48 * kLayer, "Test must use the production state layout");
using Slots = std::array<uint32_t, kRows>;
constexpr std::array<Slots, 3> kMaps{{
    {{0, 1, 2, 3, 4, 5, 6, 7}},
    {{0, 2, 4, 6, 1, 3, 5, 7}},
    {{7, 6, 5, 4, 3, 2, 1, 0}},
}};

void hip_check(hipError_t status, const char *what) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(status));
}
void light_check(light_status status, const char *what) {
  if (status != LIGHT_OK)
    throw std::runtime_error(std::string(what) + ": status=" + std::to_string(status));
}

struct Stream {
  hipStream_t value{};
  Stream() { hip_check(hipStreamCreateWithFlags(&value, hipStreamNonBlocking), "stream"); }
  ~Stream() { if (value) (void)hipStreamDestroy(value); }
};
struct Buffer {
  float *raw{};
  uint64_t count{};
  explicit Buffer(uint64_t n) : count(n) {
    hip_check(hipMalloc(reinterpret_cast<void **>(&raw), (n + 2 * kGuard) * sizeof(float)), "allocate");
  }
  ~Buffer() { if (raw) (void)hipFree(raw); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  float *data() const { return raw + kGuard; }
};
struct IO {
  Buffer q{kRows * kQ}, k{kRows * kQ}, v{kRows * kV}, scan{kRows * kV};
};
struct Errors {
  unsigned count[4]; // active mismatch, inactive write, other-layer write, guard
  unsigned long long first[4];
};

__host__ __device__ float pattern(uint64_t index, uint32_t salt) {
  uint32_t x = static_cast<uint32_t>(index) ^ (static_cast<uint32_t>(index >> 32) * 0x9e3779b9u);
  x ^= salt * 0x85ebca6bu;
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
  // Small, exactly representable, nonzero values with per-slot/per-element variation.
  return (static_cast<int>(x % 251u) - 125.5f) * (1.0f / 4096.0f);
}
__device__ void record(Errors *errors, unsigned kind, uint64_t index) {
  if (atomicAdd(&errors->count[kind], 1u) == 0u) errors->first[kind] = index;
}
__global__ void initialize(float *raw, uint64_t n, uint32_t salt) {
  uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n + 2 * kGuard) return;
  raw[i] = (i < kGuard || i >= n + kGuard)
               ? __uint_as_float(kGuardBits) : pattern(i - kGuard, salt);
}
__global__ void initialize_layer(float *a, float *b, uint32_t ordinal, uint32_t salt) {
  uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= kRows * kLayer) return;
  uint64_t at = (i / kLayer) * kStride + ordinal * kLayer + i % kLayer;
  a[at] = b[at] = pattern(at, salt);
}
__global__ void initialize_controls(float *beta, float *decay) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kRows * 48) return;
  beta[i] = 0.1f + static_cast<float>(i % 13) * 0.025f;
  decay[i] = 0.93f + static_cast<float>(i % 7) * 0.0075f;
}
__global__ void compare_io(const float *a, const float *b, uint64_t n, uint32_t width,
                          uint32_t mask, uint32_t salt, bool zero_inactive, Errors *errors) {
  uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n + 2 * kGuard) return;
  if (i < kGuard || i >= n + kGuard) {
    if (__float_as_uint(a[i]) != kGuardBits || __float_as_uint(b[i]) != kGuardBits)
      record(errors, 3, i);
    return;
  }
  uint64_t at = i - kGuard;
  if (__float_as_uint(a[i]) != __float_as_uint(b[i])) record(errors, 0, at);
  if (!(mask & (1u << (at / width)))) {
    float expected = zero_inactive ? 0.0f : pattern(at, salt);
    if (__float_as_uint(a[i]) != __float_as_uint(expected) ||
        __float_as_uint(b[i]) != __float_as_uint(expected)) record(errors, 1, at);
  }
}
__global__ void compare_state(const float *a, const float *b, const float *before,
                             uint32_t ordinal, uint32_t active_slots, Errors *errors) {
  uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= kState + 2 * kGuard) return;
  if (i < kGuard || i >= kState + kGuard) {
    if (__float_as_uint(a[i]) != kGuardBits || __float_as_uint(b[i]) != kGuardBits)
      record(errors, 3, i);
    return;
  }
  uint64_t at = i - kGuard, slot = at / kStride, within = at % kStride;
  if (__float_as_uint(a[i]) != __float_as_uint(b[i])) record(errors, 0, at);
  bool selected_layer = within / kLayer == ordinal;
  if (selected_layer && (active_slots & (1u << slot))) return;
  float expected = selected_layer ? before[slot * kLayer + within % kLayer] : pattern(at, 9);
  if (__float_as_uint(a[i]) != __float_as_uint(expected) ||
      __float_as_uint(b[i]) != __float_as_uint(expected))
    record(errors, selected_layer ? 1 : 2, at);
}

unsigned blocks(uint64_t n) { return static_cast<unsigned>((n + 255) / 256); }
void init(Buffer &b, uint32_t salt, hipStream_t stream) {
  initialize<<<blocks(b.count + 2 * kGuard), 256, 0, stream>>>(b.raw, b.count, salt);
  hip_check(hipGetLastError(), "initialize launch");
}
void init_io(IO &io, hipStream_t stream) {
  init(io.q, 21, stream); init(io.k, 22, stream);
  init(io.v, 23, stream); init(io.scan, 24, stream);
}
void zero_inactive(IO &io, uint32_t row, hipStream_t stream) {
  hip_check(hipMemsetAsync(io.v.data() + row * kV, 0, kV * sizeof(float), stream), "zero v");
  hip_check(hipMemsetAsync(io.scan.data() + row * kV, 0, kV * sizeof(float), stream), "zero scan");
}

struct Fixture {
  Stream stream;
  Buffer old_state{kState}, new_state{kState}, before{kRows * kLayer};
  IO old_io, new_io;
  Buffer mixed{kRows * kMixed}, weights{kMixed * 4}, beta{kRows * 48}, decay{kRows * 48};
  Buffer initial{1}, result{(sizeof(Errors) + sizeof(float) - 1) / sizeof(float)};
  unsigned cases{}, singleton_calls{}, grouped_calls{}, saved_runs{};

  Fixture() {
    init(weights, 71, stream.value);
    initialize_controls<<<2, 256, 0, stream.value>>>(beta.data(), decay.data());
    hip_check(hipGetLastError(), "controls launch");
    hip_check(hipMemsetAsync(initial.data(), 0, sizeof(float), stream.value), "initial flag");
  }
  void reset_states() {
    init(old_state, 9, stream.value); init(new_state, 9, stream.value);
  }
  void reset_layer(uint32_t ordinal, uint32_t salt) {
    initialize_layer<<<blocks(kRows * kLayer), 256, 0, stream.value>>>(
        old_state.data(), new_state.data(), ordinal, salt);
    hip_check(hipGetLastError(), "layer initialization launch");
  }
  void singleton(IO &io, Buffer &state, uint32_t ordinal, const Slots &slots, unsigned row) {
    float *conv = state.data() + slots[row] * kStride + ordinal * kLayer;
    light_check(light_delta_conv_split(io.q.data() + row * kQ, io.k.data() + row * kQ,
        io.v.data() + row * kV, conv, mixed.data() + row * kMixed, weights.data(),
        1, 0, kEps, stream.value), "singleton conv");
    light_check(light_deltanet_scan_grouped(io.scan.data() + row * kV,
        io.q.data() + row * kQ, io.k.data() + row * kQ, io.v.data() + row * kV,
        beta.data() + row * 48, decay.data() + row * 48, conv + kConv,
        reinterpret_cast<uint8_t *>(initial.data()), 1, 1, 1, stream.value), "singleton scan");
  }
  void run_group(unsigned first, unsigned count, uint32_t ordinal, const Slots &slots) {
    if (count == 1) { singleton(new_io, new_state, ordinal, slots, first); ++singleton_calls; return; }
    ++grouped_calls; saved_runs += count - 1;
    float *conv = new_state.data() + slots[first] * kStride + ordinal * kLayer;
    light_check(light_delta_conv_split_batch(new_io.q.data() + first * kQ,
        new_io.k.data() + first * kQ, new_io.v.data() + first * kV, conv,
        LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES, mixed.data() + first * kMixed,
        weights.data(), count, kEps, stream.value), "run conv");
    light_check(light_deltanet_scan_grouped_strided(new_io.scan.data() + first * kV,
        new_io.q.data() + first * kQ, new_io.k.data() + first * kQ,
        new_io.v.data() + first * kV, beta.data() + first * 48, decay.data() + first * 48,
        conv + kConv, LIGHT_RUNTIME_DELTA_STATE_ROW_BYTES, count, stream.value), "run scan");
  }
  void step(uint32_t ordinal, uint32_t mask, const Slots &slots, uint32_t salt, const char *label) {
    uint32_t used = 0;
    for (unsigned row = 0; row < kRows; ++row) {
      if (slots[row] >= kRows || (used & (1u << slots[row]))) throw std::runtime_error("invalid slot fixture");
      used |= 1u << slots[row];
    }
    init_io(old_io, stream.value); init_io(new_io, stream.value); init(mixed, salt, stream.value);
    hip_check(hipMemcpy2DAsync(before.data(), kLayer * sizeof(float),
        old_state.data() + ordinal * kLayer, kStride * sizeof(float),
        kLayer * sizeof(float), kRows, hipMemcpyDeviceToDevice, stream.value), "before snapshot");
    // Reference exactly mirrors the current executor fallback, including inactive IO.
    for (unsigned row = 0; row < kRows; ++row) {
      if (mask & (1u << row)) singleton(old_io, old_state, ordinal, slots, row);
      else zero_inactive(old_io, row, stream.value);
    }
    for (unsigned row = 0; row < kRows;) {
      if (!(mask & (1u << row))) { zero_inactive(new_io, row++, stream.value); continue; }
      unsigned end = row + 1;
      while (end < kRows && (mask & (1u << end)) && slots[end] == slots[end - 1] + 1) ++end;
      run_group(row, end - row, ordinal, slots); row = end;
    }
    auto *errors = reinterpret_cast<Errors *>(result.data());
    hip_check(hipMemsetAsync(errors, 0, sizeof(Errors), stream.value), "clear errors");
    auto compare = [&](Buffer &a, Buffer &b, unsigned width, unsigned io_salt, bool zeros) {
      compare_io<<<blocks(a.count + 2 * kGuard), 256, 0, stream.value>>>(
          a.raw, b.raw, a.count, width, mask, io_salt, zeros, errors);
    };
    compare(old_io.q, new_io.q, kQ, 21, false); compare(old_io.k, new_io.k, kQ, 22, false);
    compare(old_io.v, new_io.v, kV, 23, true); compare(old_io.scan, new_io.scan, kV, 24, true);
    uint32_t active_slots = 0;
    for (unsigned row = 0; row < kRows; ++row) if (mask & (1u << row)) active_slots |= 1u << slots[row];
    compare_state<<<blocks(kState + 2 * kGuard), 256, 0, stream.value>>>(
        old_state.raw, new_state.raw, before.data(), ordinal, active_slots, errors);
    hip_check(hipGetLastError(), "comparison launch");
    Errors host{};
    hip_check(hipMemcpyAsync(&host, errors, sizeof(host), hipMemcpyDeviceToHost, stream.value), "read errors");
    hip_check(hipStreamSynchronize(stream.value), "step completion");
    for (unsigned kind = 0; kind < 4; ++kind) if (host.count[kind]) {
      std::fprintf(stderr, "FAIL label=%s ordinal=%u mask=0x%02x salt=%u kind=%u count=%u first=%llu slots=",
          label, ordinal, mask, salt, kind, host.count[kind], host.first[kind]);
      for (unsigned slot : slots) std::fprintf(stderr, "%u,", slot);
      std::fprintf(stderr, "\n");
      throw std::runtime_error("exact comparison failed");
    }
    ++cases;
  }
};

void exhaustive(Fixture &f, bool quick) {
  constexpr std::array<unsigned, 10> smoke{{1, 2, 5, 31, 63, 85, 127, 170, 254, 255}};
  for (unsigned mapping = 0; mapping < kMaps.size(); ++mapping) {
    f.reset_states();
    for (unsigned mask = 1; mask <= 255; ++mask) {
      bool selected = !quick;
      for (unsigned candidate : smoke) selected = selected || candidate == mask;
      if (!selected) continue;
      f.reset_layer(23, 1000 + mask);
      f.step(23, mask, kMaps[mapping], 2000 + mask, "mask sweep");
    }
    std::printf("mapping=%u mask_sweep=pass\n", mapping); std::fflush(stdout);
  }
}
void transitions(Fixture &f) {
  constexpr std::array<unsigned, 12> masks{{255, 127, 85, 31, 170, 63, 1, 254, 255, 3, 129, 255}};
  // No state reset between these steps: slots retain history across lane moves.
  for (unsigned ordinal : {0u, 23u, 47u}) {
    f.reset_states();
    f.reset_layer(ordinal, 3000 + ordinal);
    for (unsigned step = 0; step < masks.size(); ++step) {
      Slots map = kMaps[step % kMaps.size()];
      for (unsigned &slot : map) slot = (slot + step) % kRows;
      f.step(ordinal, masks[step], map, 4000 + step, "state transition");
    }
    std::printf("ordinal=%u transitions=pass\n", ordinal); std::fflush(stdout);
  }
}
} // namespace

int main(int argc, char **argv) {
  bool quick = argc == 2 && std::strcmp(argv[1], "--quick") == 0;
  if (argc > 1 && !quick) { std::fprintf(stderr, "usage: test_delta_group_runs [--quick]\n"); return 2; }
  try {
    Fixture fixture;
    exhaustive(fixture, quick);
    transitions(fixture);
    if (!fixture.grouped_calls || !fixture.singleton_calls || !fixture.saved_runs)
      throw std::runtime_error("fixture failed to exercise both dispatch paths");
    std::printf("light_delta_group_runs=pass mode=%s cases=%u grouped_calls=%u singleton_calls=%u "
                "saved_runs=%u exact=q,k,v,scan,state inactive=preserved guards=pass\n",
        quick ? "quick" : "all_masks", fixture.cases, fixture.grouped_calls,
        fixture.singleton_calls, fixture.saved_runs);
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "light_delta_group_runs=fail error=%s\n", error.what());
    return 1;
  }
}
