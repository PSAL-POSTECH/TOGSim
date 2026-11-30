#ifndef CHANNEL_THREADS_H
#define CHANNEL_THREADS_H
#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

// Runs one job over the parts 0..n-1 of a fixed split, each part on its own thread (part 0 on the caller's), and
// returns when every part is done. It is called once a DRAM cycle, about a microsecond of work a part, so the
// threads do not sleep between calls: they spin, and yield the processor when nothing comes for a while.
class ChannelThreads {
 public:
  ChannelThreads(uint32_t threads, std::function<void(uint32_t part)> job) : _job(std::move(job)) {
    for (uint32_t part = 1; part < threads; part++)
      _threads.emplace_back([this, part] { work(part); });
  }
  ~ChannelThreads() {
    _stop.store(true, std::memory_order_release);
    for (auto& thread : _threads) thread.join();
  }
  ChannelThreads(const ChannelThreads&) = delete;
  ChannelThreads& operator=(const ChannelThreads&) = delete;

  uint32_t threads() const { return static_cast<uint32_t>(_threads.size()) + 1; }

  void run() {
    _done.store(0, std::memory_order_relaxed);
    _round.fetch_add(1, std::memory_order_release);
    _job(0);
    for (uint32_t spins = 0; _done.load(std::memory_order_acquire) != _threads.size(); spins++) wait(spins);
  }

 private:
  static constexpr uint32_t kSpinsBeforeYield = 4096;

  static void wait(uint32_t spins) {
    if (spins < kSpinsBeforeYield) {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#elif defined(__aarch64__)
      __asm__ __volatile__("yield");
#endif
    } else {
      std::this_thread::yield();
    }
  }

  void work(uint32_t part) {
    uint64_t seen = 0;
    for (;;) {
      uint64_t round;
      for (uint32_t spins = 0; (round = _round.load(std::memory_order_acquire)) == seen; spins++) {
        if (_stop.load(std::memory_order_acquire)) return;
        wait(spins);
      }
      seen = round;
      _job(part);
      _done.fetch_add(1, std::memory_order_release);
    }
  }

  std::function<void(uint32_t)> _job;
  std::vector<std::thread> _threads;
  alignas(64) std::atomic<uint64_t> _round{0};
  alignas(64) std::atomic<uint32_t> _done{0};
  std::atomic<bool> _stop{false};
};

#endif
