// ChannelThreads without the simulator. channel_threads_test [check] runs the named check, or all of them: exit 1
// if one failed, 2 if no check has that name.
#include <atomic>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "ChannelThreads.h"

// Each of 3 parts runs once a round, for 20000 rounds, and run() returns only when all have.
static bool every_part_runs_once_a_round() {
  std::vector<uint64_t> runs(3, 0);
  std::atomic<uint32_t> in_round{0};
  ChannelThreads threads(3, [&](uint32_t part) { runs[part]++; in_round.fetch_add(1); });
  if (threads.threads() != 3) return false;
  for (int round = 0; round < 20000; round++) {
    in_round.store(0);
    threads.run();
    if (in_round.load() != 3) return false;
  }
  return runs == std::vector<uint64_t>(3, 20000);
}

// What a part throws on another thread, run() throws on the caller's once the other parts are done; the lowest
// part's when two threw; and the next round runs as if nothing had happened.
static bool a_thrown_exception_reaches_the_caller() {
  bool fail = true;
  std::atomic<uint32_t> ran{0};
  ChannelThreads threads(4, [&](uint32_t part) {
    ran.fetch_add(1);
    if (fail && part >= 2) throw std::runtime_error("part " + std::to_string(part));
  });
  std::string said;
  try {
    threads.run();
  } catch (const std::runtime_error& error) {
    said = error.what();
  }
  if (said != "part 2" || ran.load() != 4) return false;
  fail = false;
  threads.run();
  return ran.load() == 8;
}

int main(int argc, char** argv) {
  const struct { const char* name; bool (*check)(); } checks[] = {
      {"every_part_runs_once_a_round", every_part_runs_once_a_round},
      {"a_thrown_exception_reaches_the_caller", a_thrown_exception_reaches_the_caller},
  };
  int ran = 0, failed = 0;
  for (const auto& c : checks) {
    if (argc > 1 && std::strcmp(argv[1], c.name) != 0) continue;
    ran++;
    const bool ok = c.check();
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", c.name);
    failed += !ok;
  }
  if (!ran) return 2;
  return failed ? 1 : 0;
}
