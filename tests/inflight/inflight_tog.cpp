#include "togsim_runtime.h"

extern "C" const int32_t togsim_runtime_attribute_count = 0;
extern "C" const int32_t togsim_runtime_attribute_rank[1] = {0};

static void tile(EmitCtx* ctx, int64_t* iv, int32_t n_iv) {
  (void)n_iv;
  const int64_t bytes[1] = {16384}, contiguous[1] = {1}, reads[1] = {1}, writes[1] = {2};
  const uint64_t at = (uint64_t)iv[0] << 24;
  togsim_dma(ctx, TOGSIM_DMA_LOAD, 0, at, 1, bytes, contiguous, 8, 1, 1, nullptr, 0, -1);
  togsim_memory_barrier(ctx, 1, bytes[0], bytes[0]);
  togsim_compute(ctx, 0, 0, 0, nullptr, reads, 1, writes, 1);
  togsim_dma(ctx, TOGSIM_DMA_STORE, 1, at, 1, bytes, contiguous, 8, 0, 2, nullptr, 0, -1);
}

extern "C" void togsim_kernel(EmitCtx* ctx, int64_t* shape_args, int32_t n_shape_args) {
  (void)shape_args; (void)n_shape_args;
  BEFORE;
  for (int64_t i = 0; i < ITEMS; i++) {
    int64_t iv[1] = {i};
    togsim_dispatch(ctx, tile, iv, 1, i, SPAD);
    AFTER;
  }
}
