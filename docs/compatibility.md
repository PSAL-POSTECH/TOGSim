# Compatibility

What a compiler, a driver or a script may depend on, and how the version numbers move.

## The five things to depend on

A consumer of TOGSim may depend on these five, and on nothing else in this repository:

1. `include/togsim.hpp` ([the API](tog-api.md)) and the [C ABI](tog-abi.md) under it, of one version;
2. the files beside `tog.so`, the two tables and the runtime attribute records
   ([files](tog-abi.md#files-beside-togso), [tables](tog-abi.md#the-cycle-table),
   [records](tog-abi.md#runtime-attributes));
3. the command line and the exit statuses ([Running TOGSim](running.md#running-togsim));
4. the output lines listed in [output-lines.md](output-lines.md#lines-a-script-may-rely-on);
5. the machine config keys listed in [config-keys.md](config-keys.md).

The source layout, the classes under `include/` and `src/`, the numbers in any log line and the
lines that list 4 does not name can change in any commit.

## Version numbers

TOGSim has one version, `MAJOR.MINOR.PATCH`, today 2.0.0, and tags are `vMAJOR.MINOR.PATCH`. The
API of togsim.hpp and the C ABI under it have no number of their own: `TOGSIM_VERSION_MAJOR`,
`_MINOR` and `_PATCH` in `include/togsim_runtime.h` are its only definition.

- **MAJOR** moves when 1 or 2 changes incompatibly.
- **MINOR** moves when 3, 4 or 5 changes.
- **PATCH** changes no contract.

A TOG embeds the version it was built against in `togsim_abi_version`, and a runtime attribute
file the version it was recorded at, both as `MAJOR << 16 | MINOR << 8 | PATCH` (`TOGSIM_VERSION`,
0x20000 for 2.0.0). TOGSim accepts its own MAJOR, no newer than itself, and refuses anything else
at load, naming both versions, instead of simulating it wrongly: a TOG built against 1.1.0 is
refused as `built against version 1.1.0, TOGSim is version 2.0.0; rebuild the TOG`. The encoding
is at least 0x10000, so the integer ABIs 1 to 17 of before 1.0.0 never pass for it: a TOG built
against one is refused as `built against TOG ABI 16, TOGSim is version 2.0.0`
([what changed](tog-api.md#from-the-integer-abis-to-100)).

## Using TOGSim from another repository

A consumer pins this repository as a git submodule by commit, builds it from source, and names it
with one environment variable, `TOGSIM_DIR`: the header is `$TOGSIM_DIR/include/togsim.hpp`
and the binary `$TOGSIM_DIR/build/bin/Simulator`. TOGSim itself reads no environment variable.

The binary finds `build/lib/libramulator.so` by an absolute path recorded at link time. Run it from
the build tree it was built in; a build tree moved to another path does not start.

## Changes in 2.0.0

2.0.0 states how a work-item runs: its instructions issue in call order; a compute and a wait
block the work-item until they are done; loads and stores are asynchronous, each issues and the
work-item goes on; a load's data is read only after a wait on its semaphore; and the two
work-items of a core interleave their issue slots and share its one compute unit
([how a work-item runs](tog-abi.md#how-a-work-item-runs)). In 1.x an instruction issued once the
instructions that wrote the buffers it named had finished, in whatever order that gave, and a
compute did not hold its work-item. In 2.0.0 buffers order nothing: TOGSim uses them only to
refuse a read of a loaded buffer before its wait.

The breaking changes against 1.x, each explained below:

1. **Issue in call order.** A work-item's instructions issue in the order its body calls them. 1.x
   issued them in dataflow order, by the buffers each named.
2. **A compute blocks its work-item** until it finishes. In 1.x the work-item went on.
3. **`Load.after` and `Store.also` are removed** from togsim.hpp.
4. **The synchronous load is removed.** Every load signals a semaphore, and every semaphore a load
   signals is waited before the work-item returns. `Load.sem` has no default, `load_async` is gone,
   and `Semaphore` has no default constructor: only `semaphore(w)` makes one.
5. **`togsim_dma` has a new signature:** one `int64_t buf` in place of `read_bufs, n_read,
   write_bufs, n_write`, and no `is_async`:
   `togsim_dma(ctx, dir, arg_id, offset, ndim, dims, strides, elem_bits, sem, buf, element_offsets, n_offsets)`.
6. **A new refusal, "read before its wait":** a compute or store that reads a loaded buffer before
   the wait on its load's semaphore is refused, exit 1.
7. **`compute_type` other than 0 is refused** at load, exit 1. 1.x accepted 1, 2 and 3 (the typed
   grouping) with a warning. The config key `sa_weight_buffer_depth` is no longer read.
8. **The DMA engine starts DMAs in the order they issued.** 1.x started a waiting load ahead of a
   waiting store.
9. **1.x files are refused.** A TOG built against 1.x and a runtime attribute file
   (`programs.bin`, `attr_<key>_<id>.bin`) recorded at 1.x are refused at load: rebuild the TOG
   against the 2.0.0 header and record the attributes again. The record format is otherwise the
   same.
10. **Output lines.** The `Systolic array [k]` and `Cross-lane unit` lines and their `--result`
    units, the `(GEMM: .., Vector: .., XLU: ..)` split of the `COMP inst_count` line and the
    trace's `sa=` and `compute_type=` fields on `COMP` lines are removed: they reported only the
    typed grouping. The `ASYNC` token of a load's trace lines is removed (every load is
    asynchronous), and so is the `computes held at least once by the core's compute in flight`
    line. The `Vector unit` line counts a compute's cycles once (a compute of 600 cycles was 601
    active cycles) and its final `idle_cycle` is the run's idle cycles (it was always 0):
    active and idle add up to `Total_cycles`. `INST_ISSUED` lines of
    DMAs have no `async` field, a wait is counted in `MEMORY_BAR inst_count`, and the INST_IDs after
    a former synchronous load shift by one.

### Call order, and a compute blocks its work-item

The next instruction of a work-item issues once its compute has finished. Another work-item on
the core is not blocked: its loads, stores and waits issue meanwhile, and its compute waits only
for the core's one compute unit. A TOG written for 1.x runs as written once rebuilt, but a load
called after a compute no longer runs beside it: to overlap a step's loads with the compute
before them, call them before that compute. Every total of a kernel that relied on such overlap
moves; the hand-written kernels' goldens were regenerated, their calls unchanged. A body must call
a buffer's producer before its consumer: nothing reorders them.

### Removed: `Load.after` and `Store.also`

togsim.hpp's `Load.after` and `Store.also` are gone: delete them, call order gives the order they
gave. In the C ABI `togsim_dma` takes one buffer id, `buf` (the buffer a load fills or a store
drains), in place of `read_bufs, n_read, write_bufs, n_write`. A store no longer waits for the
last writer of its buffer: that writer is a compute called before it, which has finished.

### Removed: the synchronous load

2.0.0 has one kind of load: it signals a semaphore, does not hold its work-item, and its data is
ready only through a `wait` on that semaphore, which holds the work-item's next call until the
data has arrived. togsim.hpp's `Load.sem` has no default (a load without `.sem` does not compile),
and `load_async` and `Semaphore()` are gone. A synchronous load `load(w, {.src, .dst})` becomes,
cycle for cycle the same on one work-item:

```text
Semaphore ready = semaphore(w);
load(w, {.src = SRC, .dst = IN, .sem = ready});
wait(w, {.sem = ready});
```

`load_async(w, {.src, .dst})` becomes a `semaphore(w)` and a load with that `.sem`. In the C ABI
`togsim_dma` loses `is_async`: a load always signals `sem`, which a `togsim_memory_barrier` must
wait before the work-item returns, and a store ignores it. TOGSim refuses a read (a compute or a
store) of a loaded buffer before the wait on its load's semaphore:
`[TOGSim] read before its wait: work-item <n> (key <k>) reads buffer <b>, which a load on sem <s>
fills, before a wait on sem <s>`. The log adds each wait's `MEMORY_BAR` lines and counts them in
`MEMORY_BAR inst_count`, so the INST_IDs after a former synchronous load shift by one; a load's
own lines are those an asynchronous load printed (`ASYNC_DMA_ISSUE`, `DRAM_RESP_DONE`), and
`INST_ISSUED` lines of DMAs lose the `async` field. With two work-items on a core, a wait takes an
issue slot the other work-item may have used in that cycle, so an instruction of it can issue a
cycle later.

### Removed: `compute_type` 1, 2 and 3

togsim.hpp always passes `compute_type` 0; the unit table says which units a compute used. The
values 1, 2 and 3 (raw C ABI only, the typed grouping) named the unit in the call instead. A TOG
that passes any `compute_type` other than 0 is refused at load (`... with compute_type <n>: only 0
is accepted ...`, exit 1). The config key `sa_weight_buffer_depth` went with them; a config that
still states it runs and is warned that the key is not read. The output lines that reported the
typed grouping went too: the `Systolic array [k]` and `Cross-lane unit` utilization lines (final
and periodic) and their `units` in the `--result` file, whose active cycles were always 0; the
`(GEMM: 0, Vector: N, XLU: 0)` after `COMP inst_count: N`; and `sa=-1` and `compute_type=0` on a
`COMP` trace line.
Without a unit table the one unit line is `Vector unit`.

### The DMA engine is first in, first out

A core's DMA engine takes the DMAs in the order they issued. 1.x kept loads and stores in two
queues and started a waiting load before a waiting store, so a load could pass a store that issued
before it.
