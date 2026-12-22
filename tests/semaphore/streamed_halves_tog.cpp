// togsim.hpp: two 64x64 f32 loads on one semaphore, a partial wait for the first half's bytes, then a wait with the
// default bytes (the rest, a full wait), then a compute.
#include "togsim.hpp"
using namespace togsim;

struct Halves : Tog<Halves> {
  static constexpr int64_t HALF = f32(64, 64);
  static constexpr int64_t SPAD = per_lane(3 * HALF, 128);
  static constexpr Node STEP{.id = 0, .count = 1};
  static constexpr Desc A{.ptr = 0, .type = f32, .offset = 0, .dims = {64, 64}, .strides = {64, 1}};
  static constexpr Desc B{.ptr = 0, .type = f32, .offset = 64 * 64, .dims = {64, 64}, .strides = {64, 1}};

  void entry(Kernel& k) const { dispatch<&Halves::body>(k, {.spad = SPAD}); }

  void body(Item& w) const {
    Semaphore ready = semaphore(w);
    load(w, {.src = A, .sem = ready});
    load(w, {.src = B, .sem = ready});
    wait(w, {.sem = ready, .bytes = HALF});
    wait(w, {.sem = ready});
    compute(w, {.node = STEP});
  }
};
