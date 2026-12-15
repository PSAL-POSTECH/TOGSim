// A one-compute TOG that states its version itself (TOGSIM_HOST: the header only declares it): -DSTATED_VERSION=<v>
// states <v>, -DOLD_SYMBOL ABI 15's togsim_producer_abi_version, -DNO_SYMBOL neither; -DNO_KERNEL renames the entry,
// -DNULL_STRIDES first loads a 4x4 f32 tile with no strides, -DNO_ATTRIBUTE_TABLE drops the attribute table,
// -DCOMPUTE_TYPE=<n> passes <n> as the compute's compute_type (0 otherwise), -DDMA_DIMS=<a>,<b> first loads a tile of
// dims {a, b} (-DSTORE: stores it, -DGATHER: gathers it, one element offset per element of a * b).
#define TOGSIM_HOST
#include "togsim_runtime.h"
#define SPAD_PER_LANE ((64 + 127) / 128)
#if !defined(COMPUTE_TYPE)
#define COMPUTE_TYPE 0
#endif

#if defined(STATED_VERSION)
extern "C" const int32_t togsim_abi_version = STATED_VERSION;
#elif defined(OLD_SYMBOL)
extern "C" const int32_t togsim_producer_abi_version = 15;
#elif !defined(NO_SYMBOL)
extern "C" const int32_t togsim_abi_version = TOGSIM_VERSION;
#endif

static void tile(EmitCtx* ctx, int64_t* iv, int32_t n_iv) {
  (void)iv; (void)n_iv;
  const int64_t out[1] = {1};
#if defined(NULL_STRIDES)
  const int64_t dims[2] = {4, 4};
  togsim_dma(ctx, TOGSIM_DMA_LOAD, 0, 0, 2, dims, nullptr, 32, 1, out[0], nullptr, 0, -1);
  togsim_memory_barrier(ctx, 1, 16 * 4, 16 * 4);
#endif
#if defined(DMA_DIMS)
  const int64_t dims[2] = {DMA_DIMS}, strides[2] = {dims[1], 1}, elements = dims[0] * dims[1];
#if defined(STORE)
  togsim_dma(ctx, TOGSIM_DMA_STORE, 0, 0, 2, dims, strides, 32, 0, out[0], nullptr, 0, -1);
#elif defined(GATHER)
  const int64_t offsets[6] = {};
  togsim_dma(ctx, TOGSIM_DMA_LOAD, 0, 0, 2, dims, strides, 32, 1, out[0], offsets, elements, -1);
  togsim_memory_barrier(ctx, 1, elements * 4, elements * 4);
#else
  togsim_dma(ctx, TOGSIM_DMA_LOAD, 0, 0, 2, dims, strides, 32, 1, out[0], nullptr, 0, -1);
  togsim_memory_barrier(ctx, 1, elements * 4, elements * 4);
#endif
#endif
  togsim_compute(ctx, 0, COMPUTE_TYPE, 0, nullptr, nullptr, 0, out, 1);
}

#if defined(NO_KERNEL)
extern "C" void togsim_entry(EmitCtx* ctx, int64_t* shape_args, int32_t n_shape_args) {
#else
extern "C" void togsim_kernel(EmitCtx* ctx, int64_t* shape_args, int32_t n_shape_args) {
#endif
  (void)shape_args; (void)n_shape_args;
  int64_t iv[1] = {0};
  togsim_dispatch(ctx, tile, iv, 1, 0, SPAD_PER_LANE);
}

#if !defined(NO_ATTRIBUTE_TABLE)
extern "C" const int32_t togsim_runtime_attribute_count = 0;
extern "C" const int32_t togsim_runtime_attribute_rank[1] = {0};
#endif
