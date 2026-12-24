// One work-item: LOADS loads of 4 KB of one tensor, then the wait for all of them.
//   -DSTRIDE=<bytes>  load k starts k * STRIDE bytes in
//   without it        load k starts at a 4 KB slot of the first 4 GB, no two the same, in no order (slot_of)
#include "togsim_runtime.h"

static const int64_t bytes[1] = {4096}, contiguous[1] = {1};
extern "C" const int32_t togsim_runtime_attribute_count = 0;
extern "C" const int32_t togsim_runtime_attribute_rank[1] = {0};

#ifndef STRIDE
static uint64_t slot_of(uint64_t k) {
  const uint64_t mask = (1u << 20) - 1;
  for (int round = 0; round < 3; round++) {
    k = (k * 0x2545d + 0x1f351) & mask;
    k ^= k >> 9;
  }
  return k;
}
#endif

static void tile(EmitCtx* ctx, int64_t* iv, int32_t n_iv) {
  (void)iv; (void)n_iv;
  for (int64_t k = 0; k < LOADS; k++) {
#ifdef STRIDE
    const uint64_t at = (uint64_t)k * STRIDE;
#else
    const uint64_t at = slot_of(k) * 4096;
#endif
    togsim_dma(ctx, TOGSIM_DMA_LOAD, 0, at, 1, bytes, contiguous, 8, 1, nullptr, 0);
  }
  togsim_memory_barrier(ctx, 1, LOADS * bytes[0], LOADS * bytes[0]);
}

extern "C" void togsim_kernel(EmitCtx* ctx, int64_t* shape_args, int32_t n_shape_args) {
  (void)shape_args; (void)n_shape_args;
  int64_t iv[1] = {0};
  togsim_dispatch(ctx, tile, iv, 1, 0, 1024);
}
