// ITEMS work-items (key 10, 11, ...) whose calls the case writes: -DBODY is one work-item's statements, of L(n) a load
// of SIZES[n] bytes and its wait, S(n) a store of SIZES[n] bytes, C() a compute of tile 0; `i` is the work-item's
// number. -DSIZES lists those byte counts; -DSPAD is each dispatch's spad per lane (it may read i).
#include "togsim_runtime.h"

#ifndef ITEMS
#define ITEMS 1
#endif

static const int64_t moved[] = {SIZES};
extern "C" const int32_t togsim_runtime_attribute_count = 0;
extern "C" const int32_t* const togsim_runtime_attribute_rank = nullptr;

static void tile(EmitCtx* ctx, int64_t* iv, int32_t n_iv) {
  (void)n_iv;
  const int64_t i = iv[0];
  uint64_t at = (uint64_t)i << 24;
  auto dma = [&](int32_t dir, int64_t b) {
    const int64_t bytes[1] = {moved[b]}, contiguous[1] = {1};
    togsim_dma(ctx, dir, dir, at, 1, bytes, contiguous, 8, dir == TOGSIM_DMA_LOAD, nullptr, 0);
    if (dir == TOGSIM_DMA_LOAD) togsim_memory_barrier(ctx, 1, bytes[0], bytes[0]);
    at += (uint64_t)bytes[0];
  };
  auto L = [&](int64_t b) { dma(TOGSIM_DMA_LOAD, b); };
  auto S = [&](int64_t b) { dma(TOGSIM_DMA_STORE, b); };
  auto C = [&] { togsim_compute(ctx, 0); };
  (void)L; (void)S; (void)C; (void)i;
  BODY;
}

extern "C" void togsim_kernel(EmitCtx* ctx, int64_t* shape_args, int32_t n_shape_args) {
  (void)shape_args; (void)n_shape_args;
  for (int64_t i = 0; i < ITEMS; i++) {
    int64_t iv[1] = {i};
    togsim_dispatch(ctx, tile, iv, 1, 10 + i, SPAD);
  }
}
