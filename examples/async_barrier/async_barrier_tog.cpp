// Two loads, A and B, on one semaphore that one wait covers, then a compute that reads both and a store.
// -DWAIT_EACH waits for each load before the next; -DTWO_STEPS first computes PARTIAL from A alone. Its dispatch
// states its spad: the four buffers, 4 x 16384 bytes over tpuv6e's 128 lanes.
#include "togsim.hpp"
using namespace togsim;

struct AsyncBarrier : Tog<AsyncBarrier> {
  static constexpr Buf A{.id = 1}, B{.id = 2}, OUT{.id = 3}, PARTIAL{.id = 4};
  static constexpr std::array buffers{A, B, OUT, PARTIAL};
  static constexpr int64_t SPAD = per_lane(4 * f32(64, 64), 128);
  static constexpr Node STEP{.id = 0, .count = 1};
  static constexpr Desc LHS{.ptr = 0, .type = f32, .offset = 0, .dims = {64, 64}, .strides = {64, 1}};
  static constexpr Desc RHS{.ptr = 1, .type = f32, .offset = 0, .dims = {64, 64}, .strides = {64, 1}};
  static constexpr Desc DST{.ptr = 2, .type = f32, .offset = 0, .dims = {64, 64}, .strides = {64, 1}};

  void entry(Kernel& k) const { dispatch<&AsyncBarrier::body>(k, {.spad = SPAD}); }

  // A load is done once its requests are sent; the wait, a full wait, is done once its semaphore counts the bytes of
  // every load on it, when their data has all arrived.
  void body(Item& w) const {
    Semaphore ab = semaphore(w);
    load(w, {.src = LHS, .dst = A, .sem = ab});
#if defined(WAIT_EACH)
    wait(w, {.sem = ab});
#endif
    load(w, {.src = RHS, .dst = B, .sem = ab});
    wait(w, {.sem = ab});
#if defined(TWO_STEPS)
    compute(w, {.node = STEP, .reads = {A}, .writes = {PARTIAL}});
    compute(w, {.node = STEP, .reads = {PARTIAL, B}, .writes = {OUT}});
#else
    compute(w, {.node = STEP, .reads = {A, B}, .writes = {OUT}});
#endif
    store(w, {.src = OUT, .dst = DST});
  }
};
