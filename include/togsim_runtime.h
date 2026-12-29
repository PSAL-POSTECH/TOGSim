#pragma once
// togsim_runtime.h -- the C ABI between a compiled, shape-parametric tile-operation-graph (TOG)
// (`.so`, MLIR -> EmitC -> C++) and TOGSim, which simulates it: each call is one modeled
// instruction, and the TOG carries no timing model.

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// TOGSim's one version: of togsim.hpp's API and of this C ABI alike. A TOG's TU defines the weak togsim_abi_version
// as TOGSIM_VERSION (TOGSim's TUs, TOGSIM_HOST, only declare it); MAJOR << 16 | MINOR << 8 | PATCH is at least
// 0x10000, so it never equals the integer ABIs 1..17 of before, and LazyTog::open refuses those by name.
#define TOGSIM_VERSION_MAJOR 2
#define TOGSIM_VERSION_MINOR 5
#define TOGSIM_VERSION_PATCH 0
#define TOGSIM_VERSION ((TOGSIM_VERSION_MAJOR << 16) | (TOGSIM_VERSION_MINOR << 8) | TOGSIM_VERSION_PATCH)
#define TOGSIM_VERSION_TEXT_(a, b, c) #a "." #b "." #c
#define TOGSIM_VERSION_TEXT(a, b, c) TOGSIM_VERSION_TEXT_(a, b, c)
#define TOGSIM_VERSION_STRING TOGSIM_VERSION_TEXT(TOGSIM_VERSION_MAJOR, TOGSIM_VERSION_MINOR, TOGSIM_VERSION_PATCH)
#ifdef TOGSIM_HOST
extern const int32_t togsim_abi_version;
#else
__attribute__((weak, used, visibility("default")))
extern const int32_t togsim_abi_version = TOGSIM_VERSION;
#endif

// The TOG also defines, with external linkage, the rank of every runtime attribute it reads, by id: ids 0 to togsim_runtime_attribute_count - 1,
// as many as the TOG has (0: it reads none, and the pointer may be null). Both symbols are required.
//   const int32_t togsim_runtime_attribute_count;
//   const int32_t* togsim_runtime_attribute_rank;   // points at togsim_runtime_attribute_count ranks
#define TOGSIM_MAX_ATTRIBUTE_RANK 8

// Opaque per-invocation context owned by TOGSim. Holds the recorded trace of the work-item
// being run and the tile_id->cycle lookup. Never dereferenced by the TOG.
typedef struct EmitCtx EmitCtx;

// Direction for togsim_dma.
typedef enum {
  TOGSIM_DMA_LOAD   = 0,  // DRAM -> SRAM (MOVIN)
  TOGSIM_DMA_STORE  = 1,  // SRAM -> DRAM (MOVOUT)
  TOGSIM_DMA_SCALAR = 2,  // SRAM -> the memory the core's scalar instructions read (MOVSCALAR)
} togsim_dma_dir;

// The bytes a transfer of `elements` elements of `elem_bits` bits moves, packed and rounded up once per transfer:
// ceil(elements * elem_bits / 8), so 999 or 1000 int4 elements are 500 bytes. What a load adds to its semaphore
// and what a wait counts, in togsim.hpp and in TOGSim alike.
static inline int64_t togsim_bytes(int64_t elements, int32_t elem_bits) {
  return (elements * elem_bits + 7) / 8;
}

// Emit a DMA. `offset` is an ELEMENT offset into tensor `arg_id`: an element `s` elements past it (by `strides`, plus
// its element offset below) is at byte floor((offset + s) * elem_bits / 8) of the tensor, one rounding of its whole
// position; null `strides` => contiguous. A DMA issues in its work-item's call order and does not hold the work-item.
// A load adds togsim_bytes(its elements, elem_bits) to semaphore `sem`, as its data arrives: each DRAM response adds
// the bytes of the elements it delivered. A store ignores `sem`. `element_offsets` (a gather or scatter): one ELEMENT
// offset per element of the tile, row-major over `dims`, added to that element's address; `n_offsets` is the tile's
// element count. Null and 0: a dense tile.
// A TOGSIM_DMA_SCALAR moves no DRAM: it names no tensor (`arg_id` -1, `offset` 0), takes its turn in the DMA engine
// and adds its bytes to `sem` dma_scalar_ready_cycles later.
void togsim_dma(EmitCtx* ctx, int32_t dir, int32_t arg_id,
                uint64_t offset, int32_t ndim, const int64_t* dims,
                const int64_t* strides, int32_t elem_bits,
                uint64_t sem,
                const int64_t* element_offsets, int64_t n_offsets);

// togsim_dma of a tile that states its lane axis, dim `lane_dim` of `dims`: the elements along it lie one on each lane,
// starting again at the first lane after the last, and a lane holds its elements packed. On a machine that states the
// width of a spad word, the DMA engine is taken by the words such a DMA fills or empties, each word whole. -1: none
// stated, as togsim_dma.
void togsim_dma_lanes(EmitCtx* ctx, int32_t dir, int32_t arg_id,
                      uint64_t offset, int32_t ndim, const int64_t* dims,
                      const int64_t* strides, int32_t elem_bits,
                      uint64_t sem,
                      const int64_t* element_offsets, int64_t n_offsets, int32_t lane_dim);

// The record of runtime attribute `id` for the work-item being run, as the functional run left
// it under the work-item's dispatch key: returns its values (row-major), sets *rank and points
// *extents at its rank extents. TOGSim refuses the TOG when it has no such record; it never returns null.
const int64_t* togsim_runtime_attribute(EmitCtx* ctx, int32_t id, int32_t* rank, const int64_t** extents);

// Emit a fixed-size tile compute. Its cost is row `tile_id` of the tile_id->cycle table.
// It holds its work-item until it finishes: the work-item's next instruction issues after its cycles. The core
// runs one compute at a time, so another work-item's compute waits for it; that work-item's DMAs and waits do not.
void togsim_compute(EmitCtx* ctx, uint64_t tile_id);

// A wait on semaphore `sem`: it holds its work-item until `sem` counts at least `bytes`, then takes `consume` from
// it. 1 <= bytes and 0 <= consume <= bytes. A wait whose `bytes` are every byte loaded on `sem` and not yet consumed
// is a full wait: every load on `sem` before it has arrived when it finishes. TOGSim is not told what a call reads,
// so that a call using loaded data comes after a wait for that data is for whoever makes the TOG to see to.
void togsim_memory_barrier(EmitCtx* ctx, uint64_t sem, int64_t bytes, int64_t consume);

// A parallel work-item body, outlined by the compiler: `iv` holds the
// packed parallel loop indices (e.g. the (m,n) output-tile indices). One uniform
// signature => one general dispatcher serves every kernel. The runtime only reads iv.
typedef void (*togsim_tile_fn)(EmitCtx* ctx, int64_t* iv, int32_t n_iv);

// Register one work-item: round-robin it a core of the partition and record `fn`, `iv`, `key` and its spad.
// Its body is not run here: TOGSim runs `fn` later, when it builds the work-item's instructions, bracketed
// with TILE_BEGIN/TILE_END, so the work-item scope is that call. Core
// choice is runtime-owned; the TOG never names num_cores or a core. `key` is
// the work-item's program key in the functional run, under which its runtime attributes are recorded.
// `spad_bytes_per_lane` is the most bytes per lane the work-item holds in the spad at once: what a core gives it
// while it runs, and all TOGSim knows of its spad.
void togsim_dispatch(EmitCtx* ctx, togsim_tile_fn fn,
                     int64_t* iv, int32_t n_iv, int64_t key, int64_t spad_bytes_per_lane);

// A barrier between dispatches: every work-item dispatched before it has ended, and its stores have left the core as
// they have when a kernel ends, before one dispatched after it starts.
void togsim_dispatch_barrier(EmitCtx* ctx);

// Entry point the loader resolves in the TOG `.so`. `shape_args` carries
// the runtime values for the kernel's symbolic dimensions (in a kernel-specific
// order recorded alongside the cached `.so`); `n_shape_args` is their count.
void togsim_kernel(EmitCtx* ctx, int64_t* shape_args, int32_t n_shape_args);

#ifdef __cplusplus
}  // extern "C"
#endif
