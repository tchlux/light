#pragma once
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>

// Bounded FIFO admission to a non-reentrant runtime. Waiting does not hold
// the runtime lock, and timed-out requests cannot strand the queue.
class light_serial_gate {
public:
  class lease {
  public:
    explicit lease(light_serial_gate *gate) : gate_(gate) {}
    lease(const lease &) = delete;
    lease &operator=(const lease &) = delete;
    ~lease() { if (gate_) gate_->release(); }
    explicit operator bool() const { return gate_ != nullptr; }
  private:
    light_serial_gate *gate_;
  };
  explicit light_serial_gate(size_t capacity) : capacity_(capacity) {}
  lease acquire(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (queue_.size() + size_t(active_) >= capacity_)
      return lease(nullptr);
    const uint64_t ticket = next_++;
    queue_.push_back(ticket);
    if (!ready_.wait_for(lock, timeout, [&] {
          return !active_ && queue_.front() == ticket;
        })) {
      queue_.erase(std::find(queue_.begin(), queue_.end(), ticket));
      ready_.notify_all();
      return lease(nullptr);
    }
    queue_.pop_front();
    active_ = true;
    return lease(this);
  }
private:
  void release() {
    std::lock_guard<std::mutex> lock(mutex_);
    active_ = false;
    ready_.notify_all();
  }
  const size_t capacity_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<uint64_t> queue_;
  uint64_t next_ = 0;
  bool active_ = false;
};
