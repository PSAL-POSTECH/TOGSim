// The same through togsim.hpp. A compute writes X; a load fills Y and its wait follows; a store drains a buffer.
//   -DLOAD_FIRST     the load, then the compute, then the wait, then a store of X (the compute's output)
//   -DOUT_OF_RANGE   the compute writes Buf{1024}: refused by togsim.hpp
//   none of them     the compute, then the load and its wait, then a store of Y
#include "togsim.hpp"
using namespace togsim;

struct BlockingApi : Tog<BlockingApi> {
  static constexpr Buf X{.id = 1}, Y{.id = 2};
  static constexpr std::array buffers{X, Y};
  static constexpr Node STEP{.id = 0, .count = 1};
  static constexpr Desc SRC{.ptr = 0, .type = f32, .offset = 0, .dims = {16, 16}, .strides = {16, 1}};
  static constexpr Desc DST{.ptr = 0, .type = f32, .offset = 256, .dims = {16, 16}, .strides = {16, 1}};

  void entry(Kernel& k) const { dispatch<&BlockingApi::body>(k, {.spad = 8}); }

  void body(Item& w) const {
    Semaphore ready = semaphore(w);
#if defined(LOAD_FIRST)
    load(w, {.src = SRC, .dst = Y, .sem = ready});
    compute(w, {.node = STEP, .writes = {X}});
    wait(w, {.sem = ready});
    store(w, {.src = X, .dst = DST});
#elif defined(OUT_OF_RANGE)
    compute(w, {.node = STEP, .writes = {Buf{1024}}});
#else
    compute(w, {.node = STEP, .writes = {X}});
    load(w, {.src = SRC, .dst = Y, .sem = ready});
    wait(w, {.sem = ready});
    store(w, {.src = Y, .dst = DST});
#endif
  }
};
