// The raw C ABI, 64x64 f32 DMAs (16 KB, 512 requests of 32 bytes).
//   -DSTORE_THEN_LOAD  one work-item: load A, store OUT, load B, then the wait for both loads. The store and load B
//                      issue while load A holds the DMA engine.
//   -DLOAD_THEN_STORE  one work-item: store OUT, load A, store OUT2, then the wait for load A. Load A and the second
//                      store issue while the first store holds the DMA engine.
//   -DTWO_ITEMS        two work-items on the core, each a load of its own tensor, its wait, and compute 0
//   -DTAKE_TURNS       two work-items on the core, each two computes of tile 0 in a row
#include "togsim_runtime.h"

static const int64_t dims[2] = {64, 64}, strides[2] = {64, 1};

static void load(EmitCtx* ctx, int32_t tensor, int64_t buf) {
  togsim_dma(ctx, 0, tensor, 0, 2, dims, strides, 32, 1, buf, nullptr, 0, -1);
}

static void store(EmitCtx* ctx, int32_t tensor, int64_t buf) {
  togsim_dma(ctx, 1, tensor, 0, 2, dims, strides, 32, 0, buf, nullptr, 0, -1);
}

static void tile(EmitCtx* ctx, int64_t* iv, int32_t n_iv) {
  (void)n_iv; (void)iv;
#if defined(STORE_THEN_LOAD)
  load(ctx, 0, 1);
  store(ctx, 2, 3);
  load(ctx, 1, 2);
  togsim_memory_barrier(ctx, 1, 2 * 64 * 64 * 4, 2 * 64 * 64 * 4);
#elif defined(LOAD_THEN_STORE)
  store(ctx, 2, 3);
  load(ctx, 0, 1);
  store(ctx, 3, 4);
  togsim_memory_barrier(ctx, 1, 64 * 64 * 4, 64 * 64 * 4);
#elif defined(TAKE_TURNS)
  const int64_t out[1] = {2};
  togsim_compute(ctx, 0, 0, 0, nullptr, nullptr, 0, out, 1);
  togsim_compute(ctx, 0, 0, 0, nullptr, nullptr, 0, out, 1);
#else
  const int64_t in[1] = {1}, out[1] = {2};
  load(ctx, (int32_t)iv[0], 1);
  togsim_memory_barrier(ctx, 1, 64 * 64 * 4, 64 * 64 * 4);
  togsim_compute(ctx, 0, 0, 0, nullptr, in, 1, out, 1);
#endif
}

extern "C" void togsim_kernel(EmitCtx* ctx, int64_t* shape_args, int32_t n_shape_args) {
  (void)shape_args; (void)n_shape_args;
#if defined(TWO_ITEMS) || defined(TAKE_TURNS)
  const int64_t n = 2;
#else
  const int64_t n = 1;
#endif
  for (int64_t i = 0; i < n; i++) {
    int64_t iv[1] = {i};
    togsim_dispatch(ctx, tile, iv, 1, i, 512);
  }
}

extern "C" const int32_t togsim_runtime_attribute_count = 0;
extern "C" const int32_t togsim_runtime_attribute_rank[1] = {0};
