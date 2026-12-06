#ifndef LIGHT_TELEMETRY_H
#define LIGHT_TELEMETRY_H

#include "json.hpp"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

struct light_telemetry_config {
  std::string directory = "logs/telemetry";
  uint64_t rotate_bytes = 256ull * 1024ull * 1024ull;
  uint64_t rotate_ns = 3600ull * 1000ull * 1000ull * 1000ull;
  uint32_t queue_events = 16384u;
  uint32_t flush_ms = 250u;
  uint32_t retention_files = 24u;
  bool enabled = true;
  bool diagnostic = false;
  bool compress_rotated = false;
};

struct light_telemetry_stats {
  uint64_t enqueued = 0, written = 0, dropped = 0, bytes = 0;
  uint64_t flushes = 0, flush_ns = 0, disk_errors = 0, rotations = 0;
  uint64_t compression_ns = 0, compression_errors = 0;
  uint32_t queue_depth = 0, queue_capacity = 0;
};

class light_telemetry {
public:
  light_telemetry() = default;
  ~light_telemetry();
  bool start(const light_telemetry_config &config, std::string fingerprint);
  void stop();
  void emit(const char *type, uint64_t request_id,
            nlohmann::json data = nlohmann::json::object(),
            bool important = false) noexcept;
  light_telemetry_stats stats() const noexcept;
  const std::string &session_id() const noexcept { return session_; }
  const std::string &fingerprint() const noexcept { return fingerprint_; }

private:
  struct record { std::string line; bool important; };
  void run() noexcept;
  bool open_file(uint64_t mono) noexcept;
  void rotate(uint64_t mono) noexcept;
  void flush() noexcept;
  void prune() noexcept;
  void compress(const std::string &path) noexcept;
  light_telemetry_config config_{};
  std::string fingerprint_, session_, current_path_;
  mutable std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<record> queue_;
  std::thread worker_;
  void *file_ = nullptr;
  std::atomic<bool> running_{false};
  std::atomic<uint64_t> sequence_{0}, enqueued_{0}, written_{0}, dropped_{0},
      bytes_{0}, flushes_{0}, flush_ns_{0}, disk_errors_{0}, rotations_{0};
  std::atomic<uint64_t> compression_ns_{0}, compression_errors_{0};
  uint64_t file_bytes_ = 0, opened_ns_ = 0;
  uint32_t part_ = 0;
};

#endif
