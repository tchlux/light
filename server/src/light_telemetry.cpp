#include "light_telemetry.h"
#include <chrono>
#include <algorithm>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <vector>
#if defined(_WIN32)
#include <process.h>
#include <windows.h>
#include <winioctl.h>
#else
#include <unistd.h>
#endif

namespace {
uint64_t mono_ns() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
std::string utc_now() {
  const auto now = std::chrono::system_clock::now();
  const auto sec = std::chrono::system_clock::to_time_t(now);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      now.time_since_epoch()).count() % 1000;
  std::tm tm{};
#if defined(_WIN32)
  gmtime_s(&tm, &sec);
#else
  gmtime_r(&sec, &tm);
#endif
  std::ostringstream out;
  out << std::put_time(&tm, "%Y-%m-%dT%H:%M:%S") << '.'
      << std::setfill('0') << std::setw(3) << ms << 'Z';
  return out.str();
}
uint32_t pid() {
#if defined(_WIN32)
  return (uint32_t)_getpid();
#else
  return (uint32_t)getpid();
#endif
}
FILE *open_append(const char *path) {
#if defined(_WIN32)
  FILE *file = nullptr;
  return fopen_s(&file, path, "ab") == 0 ? file : nullptr;
#else
  return std::fopen(path, "ab");
#endif
}
}

light_telemetry::~light_telemetry() { stop(); }

bool light_telemetry::start(const light_telemetry_config &c,
                            std::string fingerprint) {
  if (running_ || !c.enabled) return !c.enabled;
  config_ = c;
  fingerprint_ = std::move(fingerprint);
  session_ = std::to_string((unsigned long long)std::time(nullptr)) + "-" +
             std::to_string(pid()) + "-" +
             std::to_string((unsigned long long)mono_ns());
  try { std::filesystem::create_directories(config_.directory); }
  catch (...) { ++disk_errors_; return false; }
  running_ = true;
  worker_ = std::thread([this] { run(); });
  emit("session_started", 0, {{"mode", config_.diagnostic ? "diagnostic" : "detailed"},
       {"queue_capacity", config_.queue_events}, {"rotate_bytes", config_.rotate_bytes},
       {"rotate_ns", config_.rotate_ns}}, true);
  return true;
}

void light_telemetry::stop() {
  if (!running_) return;
  emit("session_stopping", 0, {}, true);
  running_ = false;
  wake_.notify_all();
  if (worker_.joinable()) worker_.join();
}

void light_telemetry::emit(const char *type, uint64_t request_id,
                           nlohmann::json data, bool important) noexcept {
  if (!running_ || !type) return;
  try {
    const uint64_t seq = ++sequence_;
    nlohmann::json event{{"schema_version", "1.0.0"}, {"session_id", session_},
      {"monotonic_ns", mono_ns()}, {"utc", utc_now()}, {"pid", pid()},
      {"process_cpu_ns", (uint64_t)((long double)std::clock() * 1000000000.0L / CLOCKS_PER_SEC)},
      {"sequence", seq}, {"event", type}, {"config_fingerprint", fingerprint_},
      {"data", std::move(data)}};
    if (request_id) event["request_id"] = request_id;
    std::string line = event.dump(-1, ' ', false,
                                  nlohmann::json::error_handler_t::replace);
    line.push_back('\n');
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (queue_.size() >= config_.queue_events) {
        ++dropped_;
        return;
      }
      queue_.push_back({std::move(line), important});
      ++enqueued_;
    }
    wake_.notify_one();
  } catch (...) { ++dropped_; }
}

light_telemetry_stats light_telemetry::stats() const noexcept {
  light_telemetry_stats s{enqueued_, written_, dropped_, bytes_, flushes_,
                          flush_ns_, disk_errors_, rotations_, compression_ns_,
                          compression_errors_};
  std::lock_guard<std::mutex> lock(mutex_);
  s.queue_depth = (uint32_t)queue_.size();
  s.queue_capacity = config_.queue_events;
  return s;
}

bool light_telemetry::open_file(uint64_t mono) noexcept {
  try {
    current_path_ = (std::filesystem::path(config_.directory) /
      ("session-" + session_ + "-" + std::to_string(part_) + ".jsonl")).string();
    file_ = open_append(current_path_.c_str());
    if (!file_) { ++disk_errors_; return false; }
    file_bytes_ = (uint64_t)std::filesystem::file_size(current_path_);
    opened_ns_ = mono;
    return true;
  } catch (...) { ++disk_errors_; return false; }
}

void light_telemetry::flush() noexcept {
  if (!file_) return;
  const uint64_t begin = mono_ns();
  if (std::fflush((FILE *)file_) != 0) ++disk_errors_;
  ++flushes_;
  flush_ns_ += mono_ns() - begin;
}

void light_telemetry::rotate(uint64_t mono) noexcept {
  const std::string prior = current_path_;
  flush();
  if (file_) std::fclose((FILE *)file_);
  file_ = nullptr;
  if (config_.compress_rotated && !prior.empty()) compress(prior);
  ++part_;
  ++rotations_;
  (void)open_file(mono);
  prune();
}

void light_telemetry::compress(const std::string &path) noexcept {
  const uint64_t begin = mono_ns();
#if defined(_WIN32)
  HANDLE file = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                            FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
  USHORT format = COMPRESSION_FORMAT_DEFAULT;
  DWORD returned = 0;
  if (file == INVALID_HANDLE_VALUE ||
      !DeviceIoControl(file, FSCTL_SET_COMPRESSION, &format, sizeof(format),
                       nullptr, 0, &returned, nullptr))
    ++compression_errors_;
  if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
#else
  (void)path;
  ++compression_errors_;
#endif
  compression_ns_ += mono_ns() - begin;
}

void light_telemetry::prune() noexcept {
  if (!config_.retention_files) return;
  try {
    std::vector<std::filesystem::directory_entry> files;
    for (const auto &e : std::filesystem::directory_iterator(config_.directory))
      if (e.is_regular_file() && e.path().extension() == ".jsonl") files.push_back(e);
    std::sort(files.begin(), files.end(), [](const auto &a, const auto &b) {
      return a.last_write_time() < b.last_write_time();
    });
    while (files.size() > config_.retention_files) {
      std::filesystem::remove(files.front().path());
      files.erase(files.begin());
    }
  } catch (...) { ++disk_errors_; }
}

void light_telemetry::run() noexcept {
  (void)open_file(mono_ns());
  auto last_flush = std::chrono::steady_clock::now();
  for (;;) {
    record item;
    bool have = false;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      wake_.wait_for(lock, std::chrono::milliseconds(config_.flush_ms),
                     [&] { return !queue_.empty() || !running_; });
      if (!queue_.empty()) { item = std::move(queue_.front()); queue_.pop_front(); have = true; }
      else if (!running_) break;
    }
    if (have) {
      const uint64_t now = mono_ns();
      if (!file_ || (config_.rotate_bytes && file_bytes_ + item.line.size() > config_.rotate_bytes) ||
          (config_.rotate_ns && now - opened_ns_ >= config_.rotate_ns)) rotate(now);
      if (file_) {
        const size_t n = std::fwrite(item.line.data(), 1, item.line.size(), (FILE *)file_);
        if (n == item.line.size()) { ++written_; bytes_ += n; file_bytes_ += n; }
        else ++disk_errors_;
      }
      if (item.important) flush();
    }
    if (std::chrono::steady_clock::now() - last_flush >=
        std::chrono::milliseconds(config_.flush_ms)) { flush(); last_flush = std::chrono::steady_clock::now(); }
  }
  while (true) {
    record item;
    { std::lock_guard<std::mutex> lock(mutex_); if (queue_.empty()) break;
      item = std::move(queue_.front()); queue_.pop_front(); }
    if (file_ && std::fwrite(item.line.data(), 1, item.line.size(), (FILE *)file_) == item.line.size()) {
      ++written_; bytes_ += item.line.size();
    } else ++disk_errors_;
  }
  flush();
  if (file_) std::fclose((FILE *)file_);
  file_ = nullptr;
}
