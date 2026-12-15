// Two async loads add their bytes to one semaphore; the first is strided across DRAM rows so the second, issued
// later, arrives first. One full wait waits for both (FULL bytes), one compute reads the buffer. Defines break the
// semaphore contract or pin a rule:
//   -DNEVER_REACHED     the wait asks for FULL + 1 bytes
//   -DUNLOADED_SEM      the wait is on sem 8, which no load adds to
//   -DNO_WAIT           no wait (and no compute): the loads end the work-item unwaited, a warning
//   -DREAD_FIRST        the compute before the wait
//   -DSTORE_FIRST       a store of the buffer before the wait
//   -DPARTIAL_READ      the wait is partial (SMALL bytes), then the compute reads the buffer
//   -DNOT_ZERO          the full wait consumes SMALL bytes: the semaphore holds the rest at the end
//   -DNO_BYTES          the wait asks for 0 bytes
//   -DOVER_CONSUME      the wait consumes more than it asks for
//   -DPARTIAL_THEN_REST a partial wait for SMALL bytes, then a wait for the rest: the buffer is read after the second
//   -DTWO_BUFFERS       with PARTIAL_THEN_REST: the small load fills buffer 3, so the partial wait is refused
//   -DINT4=<n>          instead: one load of <n> int4 elements, waited for WAIT_BYTES (default ceil(n / 2)) bytes
#include "togsim_runtime.h"
#define SPAD_PER_LANE ((((ROWS + 1) * 16 * 4) + (16 * 4) + 127) / 128)

#define ROWS 256
#define ROW_STRIDE 65536
#define SMALL (16 * 4)
#define FULL (ROWS * 16 * 4 + SMALL)
#if defined(TWO_BUFFERS)
#define SMALL_BUF 3
#else
#define SMALL_BUF 1
#endif

static void tile(EmitCtx* ctx, int64_t* iv, int32_t n_iv) {
  (void)iv; (void)n_iv;
  const int64_t buf[1] = {1}, out[1] = {2};
#if defined(INT4)
#if !defined(WAIT_BYTES)
#define WAIT_BYTES ((INT4 + 1) / 2)
#endif
  const int64_t dims[2] = {1, INT4}, strides[2] = {INT4, 1};
  togsim_dma(ctx, 0, 0, 0, 2, dims, strides, 4, 7, buf[0], nullptr, 0, -1);
  togsim_memory_barrier(ctx, 7, WAIT_BYTES, WAIT_BYTES);
  togsim_compute(ctx, 0, 0, 0, nullptr, buf, 1, out, 1);
#else
  const int64_t big[2] = {ROWS, 16}, small[2] = {1, 16};
  const int64_t big_st[2] = {ROW_STRIDE, 1}, small_st[2] = {16, 1};
  togsim_dma(ctx, 0, 0, 0, 2, big, big_st, 32, 7, buf[0], nullptr, 0, -1);
  togsim_dma(ctx, 0, 1, 0, 2, small, small_st, 32, 7, SMALL_BUF, nullptr, 0, -1);
#if defined(NEVER_REACHED)
  togsim_memory_barrier(ctx, 7, FULL + 1, FULL + 1);
#elif defined(UNLOADED_SEM)
  togsim_memory_barrier(ctx, 8, SMALL, SMALL);
#elif defined(READ_FIRST)
  togsim_compute(ctx, 0, 0, 0, nullptr, buf, 1, out, 1);
  togsim_memory_barrier(ctx, 7, FULL, FULL);
#elif defined(STORE_FIRST)
  togsim_dma(ctx, 1, 1, 0, 2, small, small_st, 32, 0, buf[0], nullptr, 0, -1);
  togsim_memory_barrier(ctx, 7, FULL, FULL);
#elif defined(PARTIAL_READ)
  togsim_memory_barrier(ctx, 7, SMALL, SMALL);
#elif defined(NOT_ZERO)
  togsim_memory_barrier(ctx, 7, FULL, SMALL);
#elif defined(NO_BYTES)
  togsim_memory_barrier(ctx, 7, 0, 0);
#elif defined(OVER_CONSUME)
  togsim_memory_barrier(ctx, 7, SMALL, SMALL + 1);
#elif defined(PARTIAL_THEN_REST)
  togsim_memory_barrier(ctx, 7, SMALL, SMALL);
  togsim_memory_barrier(ctx, 7, FULL - SMALL, FULL - SMALL);
#elif !defined(NO_WAIT)
  togsim_memory_barrier(ctx, 7, FULL, FULL);
#endif
#if !defined(NO_WAIT) && !defined(READ_FIRST)
  togsim_compute(ctx, 0, 0, 0, nullptr, buf, 1, out, 1);
#endif
#endif
}

extern "C" void togsim_kernel(EmitCtx* ctx, int64_t* shape_args, int32_t n_shape_args) {
  (void)shape_args; (void)n_shape_args;
  int64_t iv[1] = {0};
  togsim_dispatch(ctx, tile, iv, 1, 0, SPAD_PER_LANE);
}

extern "C" const int32_t togsim_runtime_attribute_count = 0;
extern "C" const int32_t togsim_runtime_attribute_rank[1] = {0};
