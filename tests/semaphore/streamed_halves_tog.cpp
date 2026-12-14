// togsim.hpp: two 64x64 f32 loads into IN on one semaphore, a partial wait for the first half's bytes, then a wait
// with the default bytes (the rest, a full wait), then a compute that reads IN. -DSHARED_OUT: the second load fills
// OUT, so the partial wait is on a semaphore of two buffers. -DREAD_AFTER_PARTIAL: the compute right after the
// partial wait.
#include "togsim.hpp"
using namespace togsim;

struct Halves : Tog<Halves> {
  static constexpr Buf IN{.id = 1}, OUT{.id = 2};
  static constexpr std::array buffers{IN, OUT};
  static constexpr int64_t HALF = f32(64, 64);
  static constexpr int64_t SPAD = per_lane(3 * HALF, 128);
  static constexpr Node STEP{.id = 0, .count = 1};
  static constexpr Desc A{.ptr = 0, .type = f32, .offset = 0, .dims = {64, 64}, .strides = {64, 1}};
  static constexpr Desc B{.ptr = 0, .type = f32, .offset = 64 * 64, .dims = {64, 64}, .strides = {64, 1}};
#if defined(SHARED_OUT)
  static constexpr Buf SECOND = OUT;
#else
  static constexpr Buf SECOND = IN;
#endif

  void entry(Kernel& k) const { dispatch<&Halves::body>(k, {.spad = SPAD}); }

  void body(Item& w) const {
    Semaphore ready = semaphore(w);
    load(w, {.src = A, .dst = IN, .sem = ready});
    load(w, {.src = B, .dst = SECOND, .sem = ready});
    wait(w, {.sem = ready, .bytes = HALF});
#if defined(READ_AFTER_PARTIAL)
    compute(w, {.node = STEP, .reads = {IN}, .writes = {OUT}});
#endif
    wait(w, {.sem = ready});
    compute(w, {.node = STEP, .reads = {IN}, .writes = {OUT}});
  }
};
