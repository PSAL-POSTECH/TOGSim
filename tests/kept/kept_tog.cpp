// A kernel of ITEMS work-items (default one), each one compute, that reads or writes a [128, 64] bf16 tensor the graph
// keeps in the scratchpad, argument 1: -DSTORE_ROWS, -DLOAD_ROWS lane r holds row r; -DLOAD_COLUMNS lane c takes column
// c; -DLOAD_ALL every lane takes it whole. -DDRAM_LOAD loads it from DRAM instead.
#include "togsim.hpp"
using namespace togsim;

#ifndef ITEMS
#define ITEMS 1
#endif

struct Kept : Tog<Kept> {
  static constexpr int64_t LANES = 128, ROWS = 128, COLS = 64;
  static constexpr Node STEP{.id = 0, .count = 1};

  struct At {
    int64_t i;
  };

  void entry(Kernel& k) const {
    for (int64_t i = 0; i < ITEMS; i++) dispatch<&Kept::tile>(k, {.spad = 1024, .args = At{.i = i}});
  }

  void tile(Item& w, [[maybe_unused]] const At& a) const {
    [[maybe_unused]] const Desc rows{.ptr = 1, .type = bf16, .offset = 0, .dims = {ROWS, COLS}, .strides = {COLS, 1}};
#ifdef LOAD_ROWS
    kept_load(w, rows);
#endif
#ifdef LOAD_COLUMNS
    kept_load(w, {.ptr = 1, .type = bf16, .offset = 0, .dims = {COLS, ROWS}, .strides = {1, COLS}});
#endif
#ifdef LOAD_ALL
    kept_load(w, {.ptr = 1, .type = bf16, .offset = 0, .dims = {LANES, ROWS * COLS}, .strides = {0, 1}});
#endif
#ifdef DRAM_LOAD
    Semaphore ready = semaphore(w);
    load(w, {.src = rows, .sem = ready});
    wait(w, {.sem = ready});
#endif
    compute(w, {.node = STEP});
#ifdef STORE_ROWS
    kept_store(w, rows);
#endif
  }
};
