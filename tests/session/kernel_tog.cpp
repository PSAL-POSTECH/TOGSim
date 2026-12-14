// One kernel of a session: ITEMS work-items (default two), each a 16 KB load, one compute tile and a 16 KB store.
// -DNO_CALLS: the work-items make no call. -DNO_COMPUTE: they copy, the store draining what the load filled.
#include "togsim.hpp"
using namespace togsim;

struct SessionKernel : Tog<SessionKernel> {
#ifdef ITEMS
  static constexpr int64_t N = ITEMS;
#else
  static constexpr int64_t N = 2;
#endif
  static constexpr int64_t ROWS = 64, COLS = 64;
  static constexpr Buf IN{.id = 1}, OUT{.id = 2};
  static constexpr std::array buffers{IN, OUT};
  static constexpr int64_t SPAD = per_lane(f32(ROWS, COLS) + f32(ROWS, COLS), 128);
  static constexpr Node STEP{.id = 0, .count = 1};

  struct At {
    int64_t i;
  };

  void entry(Kernel& k) const {
    for (int64_t i = 0; i < N; i++) dispatch<&SessionKernel::tile>(k, {.spad = SPAD, .args = At{.i = i}});
  }

  void tile([[maybe_unused]] Item& w, [[maybe_unused]] const At& a) const {
#if !defined(NO_CALLS)
    const int64_t at = a.i * ROWS * COLS;
    Semaphore ready = semaphore(w);
    load(w, {.src = {.ptr = 0, .type = f32, .offset = at, .dims = {ROWS, COLS}, .strides = {COLS, 1}}, .dst = IN,
             .sem = ready});
    wait(w, {.sem = ready});
#if defined(NO_COMPUTE)
    store(w, {.src = IN, .dst = {.ptr = 1, .type = f32, .offset = at, .dims = {ROWS, COLS}, .strides = {COLS, 1}}});
#else
    compute(w, {.node = STEP, .reads = {IN}, .writes = {OUT}});
    store(w, {.src = OUT, .dst = {.ptr = 1, .type = f32, .offset = at, .dims = {ROWS, COLS}, .strides = {COLS, 1}}});
#endif
#endif
  }
};
