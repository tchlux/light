#pragma once
#include "light_dflash.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <memory>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif

// The control thread owns this checkpoint. No addresses or scheduler slots
// from the source request survive. Pack only the used positions of each head.
class light_prefix_checkpoint {
public:
  static constexpr uint32_t min_tokens = 4096;
  static constexpr uint32_t max_tokens = 49152;

  uint32_t match(const std::vector<uint32_t> &prompt) const {
    if (key.empty() || key.size() >= prompt.size()) return 0;
    return std::equal(key.begin(), key.end(), prompt.begin()) ? (uint32_t)key.size() : 0;
  }

  static bool headroom(size_t extra = 0) {
#ifdef _WIN32
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (!GlobalMemoryStatusEx(&memory)) return false;
    const uint64_t reserve = std::max<uint64_t>(4ull << 30, memory.ullTotalPhys / 10);
    return memory.ullAvailPhys >= reserve + extra && memory.ullAvailPageFile >= reserve + extra;
#else
    return true;
#endif
  }

  void clear() {
    key.clear();
    storage.reset();
    bytes = 0;
  }

  bool save(light_executor &e, light_dflash *draft, const std::vector<uint32_t> &prompt,
            uint32_t count) {
    if (count < min_tokens || count > max_tokens || count % 64 || count >= prompt.size() ||
        e.context[0] != count || e.position[0] != count) return false;
    light_runtime_row_state_slice row{};
    light_runtime_q8kv_sequence kv{};
    if (!bind(e, row, kv)) return false;
    const size_t needed = count * uint64_t(LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN) +
                          row.bytes + light_dflash_cache_bytes();
    key.clear();
    if (bytes < needed) {
      clear();
      if (!headroom(needed)) return false;
      storage.reset(new (std::nothrow) unsigned char[needed]);
      if (!storage) return false;
      bytes = needed;
    }
    saved_state_bytes = row.bytes + light_dflash_cache_bytes();
    if (!transfer(row, kv, draft, count, false)) { clear(); return false; }
    try { key.assign(prompt.begin(), prompt.begin() + count); }
    catch (const std::bad_alloc &) { clear(); return false; }
    return true;
  }

  bool restore(light_executor &e, light_dflash *draft) {
    auto seq = e.sequence[0];
    light_runtime_row_state_slice row{};
    light_runtime_q8kv_sequence kv{};
    const auto count = (uint32_t)key.size();
    if (!count || count >= seq.kv_capacity_tokens || !bind(e, row, kv) ||
        !transfer(row, kv, draft, count, true)) return false;
    seq.position = seq.context_tokens = count;
    return light_executor_bind_sequences(&e, &seq, 1) == LIGHT_OK;
  }

  bool publish(void *device, uint32_t count, std::vector<unsigned char> &branch_state) const {
    if (key.size() != count || !storage) return false;
    const size_t kv_bytes = uint64_t(count) * LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN;
    // The allocation may have been reused for a shorter checkpoint.
    const size_t state_bytes = saved_state_bytes;
    if (!state_bytes || state_bytes + kv_bytes > bytes) return false;
    branch_state.assign(storage.get(), storage.get() + state_bytes);
    return hipMemcpy(device, storage.get() + state_bytes, kv_bytes, hipMemcpyHostToDevice) == hipSuccess;
  }

  size_t resident_bytes() const { return bytes; }

private:
  std::vector<uint32_t> key;
  std::unique_ptr<unsigned char[]> storage;
  size_t bytes = 0, saved_state_bytes = 0;

  static bool bind(light_executor &e, light_runtime_row_state_slice &row,
                   light_runtime_q8kv_sequence &kv) {
    const auto &s = e.sequence[0];
    return light_runtime_bind_row_state(&e.model->runtime, s.recurrent_slot, &row) == LIGHT_OK &&
           light_runtime_bind_q8kv_sequence(&e.model->runtime, s.request_id, s.kv_base_token,
                                             s.kv_capacity_tokens, &kv) == LIGHT_OK;
  }

  bool transfer(const light_runtime_row_state_slice &row, const light_runtime_q8kv_sequence &kv,
                light_dflash *draft, uint32_t count, bool restore) {
    if (hipDeviceSynchronize() != hipSuccess) return false;
    auto copy = [restore](unsigned char *host, void *device, size_t n) {
      return (restore ? hipMemcpy(device, host, n, hipMemcpyHostToDevice)
                      : hipMemcpy(host, device, n, hipMemcpyDeviceToHost)) == hipSuccess;
    };
    unsigned char *host = storage.get();
    if (!copy(host, row.address, row.bytes)) return false;
    host += row.bytes;
    if (light_dflash_copy_cache(draft, host, restore, count) != LIGHT_OK) return false;
    host += light_dflash_cache_bytes();
    constexpr size_t head_bytes = 256u * sizeof(uint16_t);
    constexpr size_t heads = LIGHT_RUNTIME_Q8KV_BYTES_PER_TOKEN / head_bytes;
    const size_t width = count * head_bytes, pitch = kv.context_capacity * head_bytes;
    auto *device = static_cast<unsigned char *>(kv.address);
    for (size_t head = 0; head < heads; ++head)
      if (!copy(host + head * width, device + head * pitch, width)) return false;
    return true;
  }
};

// The most recently used document is first. Each entry owns a complete
// checkpoint, so a failed copy can invalidate only that entry.
class light_prefix_cache {
public:
  uint32_t match(const std::vector<uint32_t> &prompt) {
    const uint32_t first = entries[0].match(prompt);
    const uint32_t second = entries[1].match(prompt);
    if (second <= first) return first;
    std::swap(entries[0], entries[1]);
    return second;
  }

  bool restore(light_executor &executor, light_dflash *draft) {
    if (entries[0].restore(executor, draft)) return true;
    entries[0].clear();
    return false;
  }

  bool save(light_executor &executor, light_dflash *draft, const std::vector<uint32_t> &prompt,
            uint32_t count, bool multiple) {
    // Extend the document in place. On a miss, replace the older document.
    const bool replace_oldest = multiple && entries[0].resident_bytes() && !entries[0].match(prompt);
    if (replace_oldest && entries[1].save(executor, draft, prompt, count)) {
      std::swap(entries[0], entries[1]);
      return true;
    }
    // With limited RAM, reuse the existing buffer for a single document.
    return entries[0].save(executor, draft, prompt, count);
  }

  bool publish(void *device, uint32_t count, std::vector<unsigned char> &branch_state) const {
    return entries[0].publish(device, count, branch_state);
  }
  void trim() {
    if (!light_prefix_checkpoint::headroom()) entries[1].clear();
    if (!light_prefix_checkpoint::headroom()) entries[0].clear();
  }

  size_t resident_bytes() const {
    return entries[0].resident_bytes() + entries[1].resident_bytes();
  }
private:
  std::array<light_prefix_checkpoint, 2> entries;
};
