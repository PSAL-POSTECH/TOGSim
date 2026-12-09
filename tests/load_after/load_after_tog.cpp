// One compute writes buffer 1; then a load names buffer 1 in its `after` (read_bufs) and fills buffer 2.
// -DNO_AFTER drops the `after`: the load then depends on nothing and starts while the compute runs.
#include "togsim_runtime.h"

static void tile(EmitCtx* ctx, int64_t* iv, int32_t n_iv) {
  (void)iv; (void)n_iv;
  const int64_t dims[2] = {16, 16}, strides[2] = {16, 1};
  const int64_t x[1] = {1}, y[1] = {2};
  togsim_compute(ctx, 0, 0, 0, nullptr, nullptr, 0, x, 1);
#if defined(NO_AFTER)
  togsim_dma(ctx, 0, 0, 0, 2, dims, strides, 32, 0, 0, nullptr, 0, y, 1, nullptr, 0);
#else
  togsim_dma(ctx, 0, 0, 0, 2, dims, strides, 32, 0, 0, x, 1, y, 1, nullptr, 0);
#endif
}

extern "C" void togsim_kernel(EmitCtx* ctx, int64_t* shape_args, int32_t n_shape_args) {
  (void)shape_args; (void)n_shape_args;
  int64_t iv[1] = {0};
  togsim_dispatch(ctx, tile, iv, 1, 0, 8);
}

extern "C" const int32_t togsim_runtime_attribute_count = 0;
extern "C" const int32_t togsim_runtime_attribute_rank[1] = {0};
