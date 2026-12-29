// The raw C ABI: a load of 8 x 64 f32 by togsim_dma_lanes, its lane dim -DLANE_DIM; -DINDIRECT states the same places as
// element offsets.
#include "togsim_runtime.h"

extern "C" const int32_t togsim_runtime_attribute_count = 0;
extern "C" const int32_t* const togsim_runtime_attribute_rank = nullptr;

static void tile(EmitCtx* ctx, int64_t*, int32_t) {
  const int64_t dims[2] = {8, 64};
#ifdef INDIRECT
  int64_t strides[2] = {}, offsets[512];
  for (int64_t k = 0; k < 512; k++) offsets[k] = k;
  togsim_dma_lanes(ctx, TOGSIM_DMA_LOAD, 0, 0, 2, dims, strides, 32, 1, offsets, 512, LANE_DIM);
#else
  const int64_t strides[2] = {64, 1};
  togsim_dma_lanes(ctx, TOGSIM_DMA_LOAD, 0, 0, 2, dims, strides, 32, 1, nullptr, 0, LANE_DIM);
#endif
  togsim_memory_barrier(ctx, 1, togsim_bytes(512, 32), togsim_bytes(512, 32));
}

extern "C" void togsim_kernel(EmitCtx* ctx, int64_t*, int32_t) { togsim_dispatch(ctx, tile, nullptr, 0, 0, 0); }
