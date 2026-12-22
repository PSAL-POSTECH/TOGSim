// The same through togsim.hpp: a compute, a load and its wait, a store.
//   -DLOAD_FIRST     the load, then the compute, then the wait, then the store
//   none of them     the compute, then the load and its wait, then the store
#include "togsim.hpp"
using namespace togsim;

struct BlockingApi : Tog<BlockingApi> {
  static constexpr Node STEP{.id = 0, .count = 1};
  static constexpr Desc SRC{.ptr = 0, .type = f32, .offset = 0, .dims = {16, 16}, .strides = {16, 1}};
  static constexpr Desc DST{.ptr = 0, .type = f32, .offset = 256, .dims = {16, 16}, .strides = {16, 1}};

  void entry(Kernel& k) const { dispatch<&BlockingApi::body>(k, {.spad = 8}); }

  void body(Item& w) const {
    Semaphore ready = semaphore(w);
#if defined(LOAD_FIRST)
    load(w, {.src = SRC, .sem = ready});
    compute(w, {.node = STEP});
    wait(w, {.sem = ready});
    store(w, {.dst = DST});
#else
    compute(w, {.node = STEP});
    load(w, {.src = SRC, .sem = ready});
    wait(w, {.sem = ready});
    store(w, {.dst = DST});
#endif
  }
};
