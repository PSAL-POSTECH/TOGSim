// Load A (BYTES bytes) on sem 3, wait for it consuming nothing, A = f(A) in place (tile 0, long), wait for it again
// consuming it all, then a store reads A. The second wait has no load since the first: its bytes are on the
// semaphore already, so it finishes when it issues, after the compute, and the store follows f.
// -DSECOND_WAIT_BYTES=<n> asks the second wait for n bytes; -DFIRST_CONSUME=<n> makes the first wait consume n.
#include "togsim_runtime.h"
#define SPAD_PER_LANE ((8 * 16 * 4 + 127) / 128)
#define BYTES (8 * 16 * 4)
#if !defined(SECOND_WAIT_BYTES)
#define SECOND_WAIT_BYTES BYTES
#endif
#if !defined(FIRST_CONSUME)
#define FIRST_CONSUME 0
#endif

static void tile(EmitCtx* ctx, int64_t* iv, int32_t n_iv) {
  (void)iv; (void)n_iv;
  const int64_t dims[2] = {8, 16}, st[2] = {16, 1};
  const int64_t a[1] = {1};
  togsim_dma(ctx, 0, 0, 0, 2, dims, st, 32, 3, a[0], nullptr, 0, -1);
  togsim_memory_barrier(ctx, 3, BYTES, FIRST_CONSUME);
  togsim_compute(ctx, 0, 0, 0, nullptr, a, 1, a, 1);
  togsim_memory_barrier(ctx, 3, SECOND_WAIT_BYTES, SECOND_WAIT_BYTES);
  togsim_dma(ctx, 1, 1, 0, 2, dims, st, 32, 0, a[0], nullptr, 0, -1);
}

extern "C" void togsim_kernel(EmitCtx* ctx, int64_t* shape_args, int32_t n_shape_args) {
  (void)shape_args; (void)n_shape_args;
  int64_t iv[1] = {0};
  togsim_dispatch(ctx, tile, iv, 1, 0, SPAD_PER_LANE);
}

extern "C" const int32_t togsim_runtime_attribute_count = 0;
extern "C" const int32_t togsim_runtime_attribute_rank[1] = {0};
