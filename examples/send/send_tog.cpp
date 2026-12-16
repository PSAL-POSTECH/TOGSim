#include "togsim.hpp"
using namespace togsim;

#if defined(GATHER_MULTICAST)
constexpr int64_t MODE = 1;
#elif defined(GATHER_UNICAST)
constexpr int64_t MODE = 2;
#else
constexpr int64_t MODE = 0;
#endif

struct SendTog : Tog<SendTog> {
  static constexpr Buf SLICE{.id = 1}, GATHERED{.id = 2};
  static constexpr std::array buffers{SLICE, GATHERED};
  static constexpr int64_t S = 4096;
  static constexpr int64_t N = 4;
  static constexpr CoreSem ARRIVED{.id = 1};
  static constexpr Node STEP{.id = 0, .count = 1};
  struct Args { int64_t core; int64_t mode; };

  void entry(Kernel& k) const {
    inflight(k, 1);
    for (int64_t c = 0; c < N; c++) dispatch<&SendTog::body>(k, (int32_t)c, {.spad = 2 * S, .args = Args{c, MODE}});
  }

  void body(Item& w, const Args& a) const {
    Semaphore acked = semaphore(w);
    if (a.mode == 0) {
      if (a.core == 0) {
        send(w, {.src = SLICE, .bytes = S, .to = {1, 2, 3}, .at = ARRIVED, .sem = acked});
        wait(w, {.sem = acked});
      } else {
        recv(w, {.sem = ARRIVED, .bytes = S, .into = {GATHERED}});
        compute(w, {.node = STEP, .reads = {GATHERED}, .writes = {SLICE}});
      }
      return;
    }
    std::vector<int32_t> others;
    for (int64_t c = 0; c < N; c++)
      if (c != a.core) others.push_back((int32_t)c);
    if (a.mode == 1) {
      send(w, {.src = SLICE, .bytes = S, .to = others, .at = ARRIVED, .sem = acked});
    } else {
      for (int32_t c : others) send(w, {.src = SLICE, .bytes = S, .to = {c}, .at = ARRIVED, .sem = acked});
    }
    recv(w, {.sem = ARRIVED, .bytes = (N - 1) * S, .into = {GATHERED}});
    wait(w, {.sem = acked});
    compute(w, {.node = STEP, .reads = {GATHERED}, .writes = {SLICE}});
  }
};
