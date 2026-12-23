// A valid TOG (a load, its wait, a compute, a store) that one -D<NAME> breaks in a way TOGSim does NOT refuse: the run
// exits 0. TENSOR_PAST_LIST stores to a tensor tog_tensor_bytes.txt lacks, which a warning names. NO_WAIT leaves out
// the load's wait: the compute issues while the data is on the way, and a warning names the semaphore no wait is on.
// CONSUMER_FIRST stores before the compute that makes what it stores: the store follows nothing, and nothing names
// it.
#include "togsim.hpp"
using namespace togsim;

struct Silent : Tog<Silent> {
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
    load(w, {.src = SRC, .sem = ready});
#if !defined(NO_WAIT)
    wait(w, {.sem = ready});
#endif
#if defined(CONSUMER_FIRST)
    store(w, {.dst = DST});
    compute(w, {.node = STEP});
#else
    compute(w, {.node = STEP});
    store(w, {.dst = DST});
#endif
  }
};
