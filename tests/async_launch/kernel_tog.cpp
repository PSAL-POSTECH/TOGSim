// A kernel of a session, of ITEMS work-items (default one) that each state SPAD bytes per lane (default 1024).
// -DCOMPUTE: each is one compute and moves nothing. Else each loads ROWS x 1024 f32 (default 64 rows) of argument 0 and,
// without -DLOADS_ONLY, stores them to argument 1; with -DADDRESSES a compute precedes the load.
#include "togsim.hpp"
using namespace togsim;

#ifndef ITEMS
#define ITEMS 1
#endif
#ifndef SPAD
#define SPAD 1024
#endif
#ifndef ROWS
#define ROWS 64
#endif

struct SessionKernel : Tog<SessionKernel> {
  static constexpr int64_t COLS = 1024;
  static constexpr Node STEP{.id = 0, .count = 1};

  struct At {
    int64_t i;
  };

  void entry(Kernel& k) const {
    for (int64_t i = 0; i < ITEMS; i++) dispatch<&SessionKernel::tile>(k, {.spad = SPAD, .args = At{.i = i}});
  }

  void tile(Item& w, [[maybe_unused]] const At& a) const {
#ifdef COMPUTE
    compute(w, {.node = STEP});
#else
#ifdef ADDRESSES
    compute(w, {.node = STEP});
#endif
    const int64_t at = a.i * ROWS * COLS;
    Semaphore ready = semaphore(w);
    load(w, {.src = {.ptr = 0, .type = f32, .offset = at, .dims = {ROWS, COLS}, .strides = {COLS, 1}}, .sem = ready});
    wait(w, {.sem = ready});
#ifndef LOADS_ONLY
    store(w, {.dst = {.ptr = 1, .type = f32, .offset = at, .dims = {ROWS, COLS}, .strides = {COLS, 1}}});
#endif
#endif
  }
};
