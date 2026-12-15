// One load feeds two computes that do not depend on each other (tile 0, then tile 1), in each of two work-items: a
// core runs one compute at a time, so neither overlaps the other.
#include "togsim_runtime.h"
#define SPAD_PER_LANE (((ROWS * COLS * 4) + (ROWS * COLS * 4) + (ROWS * COLS * 4) + 127) / 128)

#define ROWS 64
#define COLS 64

static void tile(EmitCtx* ctx, int64_t* iv, int32_t n_iv) {
  (void)iv; (void)n_iv;
  const int64_t d[2] = {ROWS, COLS}, st[2] = {COLS, 1};
  const int64_t in[1] = {1}, x[1] = {2}, y[1] = {3};
  togsim_dma(ctx, 0, 0, 0, 2, d, st, 32, 1, in[0], nullptr, 0, -1);
  togsim_memory_barrier(ctx, 1, ROWS * COLS * 4, ROWS * COLS * 4);
  togsim_compute(ctx, 0, 0, 0, nullptr, in, 1, x, 1);
  togsim_compute(ctx, 1, 0, 0, nullptr, in, 1, y, 1);
  togsim_dma(ctx, 1, 1, 0, 2, d, st, 32, 0, x[0], nullptr, 0, -1);
  togsim_dma(ctx, 1, 2, 0, 2, d, st, 32, 0, y[0], nullptr, 0, -1);
}

extern "C" void togsim_kernel(EmitCtx* ctx, int64_t* shape_args, int32_t n_shape_args) {
  (void)shape_args; (void)n_shape_args;
  for (int64_t i = 0; i < 2; i++) {
    int64_t iv[1] = {i};
    togsim_dispatch(ctx, tile, iv, 1, i, SPAD_PER_LANE);
  }
}

extern "C" const int32_t togsim_runtime_attribute_count = 0;
extern "C" const int32_t togsim_runtime_attribute_rank[1] = {0};
