// Two loads, of A and of B, on one semaphore that one wait covers, then a compute that uses both and a store.
// -DWAIT_EACH waits for each load before the next; -DTWO_STEPS first computes a partial result from A alone. Its
// dispatch states its spad: four 64x64 f32 tiles, 4 x 16384 bytes over tpuv6e's 128 lanes.
#include "togsim.hpp"
using namespace togsim;

struct AsyncBarrier : Tog<AsyncBarrier> {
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
    load(w, {.src = LHS, .sem = ab});
#if defined(WAIT_EACH)
    wait(w, {.sem = ab});
#endif
    load(w, {.src = RHS, .sem = ab});
    wait(w, {.sem = ab});
#if defined(TWO_STEPS)
    compute(w, {.node = STEP});
    compute(w, {.node = STEP});
#else
    compute(w, {.node = STEP});
#endif
    store(w, {.dst = DST});
  }
};
