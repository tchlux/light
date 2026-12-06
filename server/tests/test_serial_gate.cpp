#include "light_serial_gate.h"
#include <atomic>
#include <cassert>
#include <thread>
#include <vector>
using namespace std::chrono_literals;
int main() {
  light_serial_gate single(1);
  {
    auto first = single.acquire(1s);
    assert(first);
    auto full = single.acquire(1ms);
    assert(!full);
  }
  assert(single.acquire(1s));
  light_serial_gate gate(8);
  {
    auto held = gate.acquire(1s);
    std::thread waiter([&] { assert(!gate.acquire(10ms)); });
    waiter.join();
  }
  assert(gate.acquire(1s)); // A timed-out waiter must not block later work.
  std::atomic<int> inside{0}, done{0};
  std::vector<std::thread> workers;
  for (int i = 0; i < 8; ++i)
    workers.emplace_back([&] {
      for (int j = 0; j < 20; ++j) {
        auto held = gate.acquire(5s);
        assert(held);
        assert(inside.fetch_add(1) == 0);
        std::this_thread::yield();
        assert(inside.fetch_sub(1) == 1);
        ++done;
      }
    });
  for (auto &worker : workers) worker.join();
  assert(done == 160);
}
