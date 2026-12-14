// A valid TOG (a load, its wait, a compute, a store) that one -D<NAME> breaks in a way TOGSim does NOT refuse: the run exits
// 0. TENSOR_PAST_LIST stores to a tensor tog_tensor_bytes.txt lacks, which a warning names. CONSUMER_FIRST stores OUT
// before the compute that writes it: the store follows nothing, and nothing names it.
#include "togsim.hpp"
using namespace togsim;

struct Silent : Tog<Silent> {
  static constexpr Buf IN{.id = 1}, OUT{.id = 2};
  static constexpr std::array buffers{IN, OUT};
  static constexpr int64_t SPAD = per_lane(2 * f32(64, 64), 128);
  static constexpr Node STEP{.id = 0, .count = 1};
  static constexpr Desc SRC{.ptr = 0, .type = f32, .offset = 0, .dims = {64, 64}, .strides = {64, 1}};
#if defined(TENSOR_PAST_LIST)
  static constexpr Desc DST{.ptr = 2, .type = f32, .offset = 0, .dims = {64, 64}, .strides = {64, 1}};
#else
  static constexpr Desc DST{.ptr = 1, .type = f32, .offset = 0, .dims = {64, 64}, .strides = {64, 1}};
#endif

  void entry(Kernel& k) const { dispatch<&Silent::body>(k, {.spad = SPAD}); }

  void body(Item& w) const {
    Semaphore ready = semaphore(w);
    load(w, {.src = SRC, .dst = IN, .sem = ready});
    wait(w, {.sem = ready});
#if defined(CONSUMER_FIRST)
    store(w, {.src = OUT, .dst = DST});
    compute(w, {.node = STEP, .reads = {IN}, .writes = {OUT}});
#else
    compute(w, {.node = STEP, .reads = {IN}, .writes = {OUT}});
    store(w, {.src = OUT, .dst = DST});
#endif
  }
};
