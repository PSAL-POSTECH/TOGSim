// The smallest TOG: one work-item loads a 64x64 f32 tile of tensor 0, computes on it (tile 0 of the cycle table),
// and stores a 64x64 f32 tile to tensor 1. Each call is one modeled instruction, issued in call order. Its
// dispatch states its spad: the two tiles, 2 x 16384 bytes over tpuv6e's 128 lanes.
#include "togsim.hpp"
using namespace togsim;

struct Hello : Tog<Hello> {
  static constexpr int64_t SPAD = per_lane(2 * f32(64, 64), 128);
  static constexpr Node STEP{.id = 0, .count = 1};
  static constexpr Desc SRC{.ptr = 0, .type = f32, .offset = 0, .dims = {64, 64}, .strides = {64, 1}};
  static constexpr Desc DST{.ptr = 1, .type = f32, .offset = 0, .dims = {64, 64}, .strides = {64, 1}};

  void entry(Kernel& k) const { dispatch<&Hello::body>(k, {.spad = SPAD}); }

  void body(Item& w) const {
    Semaphore ready = semaphore(w);
    load(w, {.src = SRC, .sem = ready});
    wait(w, {.sem = ready});
    compute(w, {.node = STEP});
    store(w, {.dst = DST});
  }
};
