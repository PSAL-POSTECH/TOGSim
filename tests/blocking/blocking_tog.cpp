// The raw C ABI. Compute 0 (tile 0) writes buffer 1, then a load fills buffer 2 and its wait follows.
//   -DLOAD_FIRST   the load first, then compute 0, then the wait
//   -DTWO          compute 1 (tile 1) after compute 0, then the load and its wait
//   -DZERO         compute 2 (tile 2, 0 cycles) instead of compute 0, then the load and its wait
//   -DTWO_ITEMS    two work-items on the core: the first computes tile 0; the second loads buffer 2, waits, then
//                  computes tile 1, which reads it
//   -DTHREE_ITEMS  three work-items, two in flight at once: the first computes tile 0, the second tile 1, the third
//                  loads buffer 2 and waits
//   none of them   compute 0, then the load and its wait
#include "togsim_runtime.h"

static void load_and_wait(EmitCtx* ctx) {
  const int64_t dims[2] = {16, 16}, strides[2] = {16, 1};
  togsim_dma(ctx, 0, 0, 0, 2, dims, strides, 32, 1, 2, nullptr, 0, -1);
  togsim_memory_barrier(ctx, 1, 16 * 16 * 4, 16 * 16 * 4);
}

static void tile(EmitCtx* ctx, int64_t* iv, int32_t n_iv) {
  (void)n_iv;
  const int64_t x[1] = {1}, y[1] = {2}, z[1] = {3};
  (void)y; (void)z; (void)iv;
#if defined(THREE_ITEMS)
  if (iv[0] == 2) load_and_wait(ctx);
  else togsim_compute(ctx, iv[0], 0, 0, nullptr, nullptr, 0, iv[0] == 0 ? x : z, 1);
#elif defined(TWO_ITEMS)
  if (iv[0] == 0) {
    togsim_compute(ctx, 0, 0, 0, nullptr, nullptr, 0, x, 1);
  } else {
    load_and_wait(ctx);
    togsim_compute(ctx, 1, 0, 0, nullptr, y, 1, z, 1);
  }
#elif defined(LOAD_FIRST)
  const int64_t dims[2] = {16, 16}, strides[2] = {16, 1};
  togsim_dma(ctx, 0, 0, 0, 2, dims, strides, 32, 1, 2, nullptr, 0, -1);
  togsim_compute(ctx, 0, 0, 0, nullptr, nullptr, 0, x, 1);
  togsim_memory_barrier(ctx, 1, 16 * 16 * 4, 16 * 16 * 4);
#elif defined(ZERO)
  togsim_compute(ctx, 2, 0, 0, nullptr, nullptr, 0, x, 1);
  load_and_wait(ctx);
#else
  togsim_compute(ctx, 0, 0, 0, nullptr, nullptr, 0, x, 1);
#if defined(TWO)
  togsim_compute(ctx, 1, 0, 0, nullptr, nullptr, 0, z, 1);
#endif
  load_and_wait(ctx);
#endif
}

extern "C" void togsim_kernel(EmitCtx* ctx, int64_t* shape_args, int32_t n_shape_args) {
  (void)shape_args; (void)n_shape_args;
#if defined(TWO_ITEMS) || defined(THREE_ITEMS)
#if defined(THREE_ITEMS)
  const int64_t items = 3;
#else
  const int64_t items = 2;
#endif
  for (int64_t i = 0; i < items; i++) {
    int64_t iv[1] = {i};
    togsim_dispatch(ctx, tile, iv, 1, i, 8);
  }
#else
  int64_t iv[1] = {0};
  togsim_dispatch(ctx, tile, iv, 1, 0, 8);
#endif
}

extern "C" const int32_t togsim_runtime_attribute_count = 0;
extern "C" const int32_t togsim_runtime_attribute_rank[1] = {0};
