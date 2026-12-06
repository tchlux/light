#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "llama.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <windows.h>

namespace inkling {
// A paused request owns its own spill file. Never evict it as a prefix-cache entry.
class paused_sequence {
  std::string path;
  HANDLE file_handle = INVALID_HANDLE_VALUE;
public:
  size_t bytes = 0;
  paused_sequence() = default;
  paused_sequence(const paused_sequence &) = delete;
  ~paused_sequence() { clear(); }
  void clear() {
    if (file_handle != INVALID_HANDLE_VALUE) {
      CloseHandle(file_handle);
      file_handle = INVALID_HANDLE_VALUE;
    }
    if (!path.empty()) DeleteFileA(path.c_str());
    path.clear();
    bytes = 0;
  }
  bool save(llama_context *ctx, int slot) {
    clear();
    char directory[MAX_PATH], file[MAX_PATH];
    const auto len = GetTempPathA(MAX_PATH, directory);
    if (!len || len >= MAX_PATH || !GetTempFileNameA(directory, "ilp", 0, file)) return false;
    path = file;
    llama_token dummy = 0;
    bytes = llama_state_seq_save_file(ctx, file, slot, &dummy, 0);
    // Detect close-time ENOSPC before releasing the only live GPU state.
    // Hold the file against replacement or modification until resume/cancel.
    file_handle = CreateFileA(file, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    LARGE_INTEGER stored{};
    if (!bytes || file_handle == INVALID_HANDLE_VALUE || !FlushFileBuffers(file_handle) ||
        !GetFileSizeEx(file_handle, &stored) || uint64_t(stored.QuadPart) != bytes) clear();
    return bytes != 0;
  }
  bool load(llama_context *ctx, int slot) const {
    size_t count = 0;
    llama_token dummy = 0;
    return bytes && llama_state_seq_load_file(ctx, path.c_str(), slot, &dummy, 0, &count) == bytes;
  }
};
struct checkpoint {
  std::vector<uint8_t> data;
  bool save(llama_context *ctx, int slot, size_t budget) {
    size_t n = llama_state_seq_get_size(ctx, slot);
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    if (!n || n > budget || !GlobalMemoryStatusEx(&m)) {
      std::fprintf(stderr, "checkpoint unavailable: bytes=%zu budget=%zu\n", n,
                   budget);
      return false;
    }
    auto margin = std::max<uint64_t>(4ull << 30, m.ullTotalPhys / 10);
    if (std::min(m.ullAvailPhys, m.ullAvailPageFile) < margin + n) {
      std::fprintf(
          stderr, "checkpoint headroom: bytes=%zu available=%llu commit=%llu\n",
          n, m.ullAvailPhys, m.ullAvailPageFile);
      return false;
    }
    try {
      std::vector<uint8_t> bytes(n);
      if (llama_state_seq_get_data(ctx, bytes.data(), n, slot) != n) {
        std::fprintf(stderr,
                     "checkpoint serialization failed: bytes=%zu slot=%d\n", n,
                     slot);
        return false;
      }
      data.swap(bytes);
      return true;
    } catch (const std::bad_alloc &) {
      return false;
    }
  }
  bool load(llama_context *ctx, int slot) const {
    return !data.empty() &&
           llama_state_seq_set_data(ctx, data.data(), data.size(), slot) ==
               data.size();
  }
};
} // namespace inkling
