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
([what changed](#from-the-integer-abis-to-100)).

## Using TOGSim from another repository

A consumer pins this repository as a git submodule by commit, builds it from source, and names it
with one environment variable, `TOGSIM_DIR`: the header is `$TOGSIM_DIR/include/togsim.hpp`
and the binary `$TOGSIM_DIR/build/bin/Simulator`. TOGSim itself reads one environment variable,
`TOGSIM_DRAM_THREADS`: the number of DRAM threads when `--dram_threads` does not give it.

The binary finds `build/lib/libramulator.so` by an absolute path recorded at link time. Run it from
the build tree it was built in; a build tree moved to another path does not start.

## Changes since 2.0.0

- `num_systolic_array_per_core` is retired: a core's arrays are the coprocessor model's `coprocessor.tpu_mxu_units`
  (2 on the `tpuv3` configs and tpuv6e, 4 on tpuv4).
- A key TOGSim does not read is named by the one warning, `is not read by TOGSim`; the `is no longer read by TOGSim
  (removed in 2.0.0)` line for `sa_weight_buffer_depth` and `systolic_array_split` is gone.
- The coprocessor model's block is `coprocessor` (was `cp`); its XLU keys are Coprocessor's names (`tpu_xlu_fold_latency_cycles`, `tpu_xlu_input_entries`,
  `tpu_xlu_issue_width`, `tpu_xlu_bytes_per_cycle`, ...).

## Changes in 2.0.0

2.0.0 states how a work-item runs: its instructions issue in call order; a compute and a wait
block the work-item until they are done; loads and stores are asynchronous, each issues and the
work-item goes on; a load's data is read only after a full wait on its semaphore; and the two
work-items of a core interleave their issue slots and share its one compute unit
([how a work-item runs](tog-abi.md#how-a-work-item-runs)). In 1.x an instruction issued once the
instructions that wrote the buffers it named had finished, in whatever order that gave, and a
compute did not hold its work-item. In 2.0.0 buffers order nothing: TOGSim uses them only to
refuse a read of a loaded buffer before its full wait, and a partial wait on a semaphore of more
than one buffer.

The breaking changes against 1.x, each explained below:

1. **Issue in call order.** A work-item's instructions issue in the order its body calls them. 1.x
   issued them in dataflow order, by the buffers each named.
2. **A compute blocks its work-item** until it finishes. In 1.x the work-item went on.
3. **`Load.after` and `Store.also` are removed** from togsim.hpp.
4. **The synchronous load is removed.** Every load adds its bytes to a semaphore, and its buffer is
   read only after a full wait on that semaphore. `Load.sem` has no default, `load_async` is gone,
   and `Semaphore` has no default constructor: only `semaphore(w)` makes one.
5. **`togsim_dma` has a new signature:** one `int64_t buf` in place of `read_bufs, n_read,
   write_bufs, n_write`, and no `is_async`:
   `togsim_dma(ctx, dir, arg_id, offset, ndim, dims, strides, elem_bits, sem, buf, element_offsets, n_offsets)`.
6. **A new refusal, "read before its wait":** a compute or store that reads a loaded buffer before
   a full wait on its load's semaphore is refused, exit 1.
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
11. **The array split is removed.** A compute takes its cycle table's cycles: 1.x shortened a
    compute tile whose array rows exceed `vpu_num_lanes` by spreading them over
    `num_systolic_array_per_core` arrays (`systolic_array_split: round_robin`, the default). The
    config key `systolic_array_split` is no longer read; `num_systolic_array_per_core` and
    `systolic_array_unit` stay, read by the compiler and the power model and not by TOGSim. A unit
    table is optional on every config, and `[Config/Core]` drops `systolic_arrays_per_core`.
12. **A DMA with a dim of 0 or less is refused** at load, exit 1 (`... DMA <n>, a load of arg_id <a>,
    has dims [0, 64]: a DMA moves at least one element on every dim`). 1.x did not check it, and a wait on
    a load of zero elements never finished. Such a dim is usually a loop that runs past its axis,
    which togsim.hpp's `extent()` turns into 0 or less.
13. **A semaphore counts bytes.** `togsim_memory_barrier(ctx, sem, bytes, consume)` replaces
    `togsim_memory_barrier(ctx, sem, expected)`, and `Wait` gains `.bytes` and `.consume`: a wait
    holds its work-item until its semaphore counts `bytes` and then takes `consume` from it. A wait
    may be partial, a semaphore never waited is warned about instead of refused, and four
    semaphore refusals replace the element-count ones ([below](#a-semaphore-counts-bytes)).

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

2.0.0 has one kind of load: it adds its bytes to a semaphore as its data arrives and does not hold
its work-item, and its buffer is read only after a full `wait` on that semaphore, which holds the
work-item's next call until all of the bytes have arrived. togsim.hpp's `Load.sem` has no default
(a load without `.sem` does not compile), and `load_async` and `Semaphore()` are gone. A synchronous load `load(w, {.src, .dst})` becomes,
cycle for cycle the same on one work-item:

```text
Semaphore ready = semaphore(w);
load(w, {.src = SRC, .dst = IN, .sem = ready});
wait(w, {.sem = ready});
```

`load_async(w, {.src, .dst})` becomes a `semaphore(w)` and a load with that `.sem`. In the C ABI
`togsim_dma` loses `is_async`: a load always adds its bytes to `sem`, and a store ignores it.
TOGSim refuses a read (a compute or a store) of a loaded buffer before a full wait on its load's
semaphore: `[TOGSim] read before its wait: work-item <n> (key <k>) reads buffer <b>, which a load
on sem <s> fills, before a full wait on sem <s>`. The log adds each wait's `MEMORY_BAR` lines and counts them in
`MEMORY_BAR inst_count`, so the INST_IDs after a former synchronous load shift by one; a load's
own lines are those an asynchronous load printed (`ASYNC_DMA_ISSUE`, `DRAM_RESP_DONE`), and
`INST_ISSUED` lines of DMAs lose the `async` field. With two work-items on a core, a wait takes an
issue slot the other work-item may have used in that cycle, so an instruction of it can issue a
cycle later.

### A semaphore counts bytes

In 1.x a load signaled its semaphore with its element count, and `togsim_memory_barrier(ctx, sem,
expected)` waited for every load signaled on `sem` since its last wait, whose element counts had to
sum to `expected`; a second wait with no load between expected the same count again and added no
instruction. togsim.hpp refused a wait with no load since the last one and a work-item that
returned with an unwaited load.

In 2.0.0 a semaphore is a byte counter. A load adds `togsim_bytes(elements, elem_bits)` =
ceil(elements x elem_bits / 8) bytes, rounded once per load, as its responses arrive, and
`togsim_memory_barrier(ctx, sem, bytes, consume)` holds its work-item until `sem` counts `bytes`,
then takes `consume` from it. A 1.x barrier becomes the full wait: `bytes` and `consume` both the
bytes of the loads since the last wait, which is what togsim.hpp's `wait(w, {.sem = s})` passes.
It finishes in the cycle the element-count wait did, so a TOG that only makes full waits runs cycle for
cycle as before. `Wait.bytes` and `Wait.consume` are new, defaulting to the full wait and to
`.bytes`.

The checks change with it, all made as TOGSim builds a work-item (exit 1):

- `wait expects another element count`, `wait on a semaphore never signaled` and `re-wait expects
  another element count` are gone: a wait for more than its semaphore can count is refused as
  `wait never reached: ... sem <s> waits for <b> bytes, and the loads before it add <h> that no
  wait consumed`, and a wait for 0 bytes or fewer, or a `consume` outside 0 to `bytes`, as `wait
  out of range`.
- `unwaited semaphore` is gone: a semaphore that is never waited runs, with one `[warning]` line
  per TOG and semaphore id (`loads on sem <s> that no wait is on: ...`); one waited at least once
  must be at 0 when the work-item ends (`semaphore not 0 at the end`).
- A wait for fewer bytes than the full wait (partial) is allowed on a semaphore whose loads fill one
  buffer (`partial wait on a semaphore of several buffers` otherwise), and reading that buffer still
  needs a full wait.
- togsim.hpp's `a wait on a semaphore no load signaled since its last wait` and `a work-item
  returned with a semaphore whose loads it did not wait` are gone: TOGSim's checks cover them.

A DMA of elements narrower than a byte (`elem_bits` 4, raw C ABI) puts an element `s` elements
past `offset` (by `strides`, plus its gather offset) at byte `floor((offset + s) x elem_bits / 8)`
of the tensor, one rounding of its whole position. 1.x rounded each part on its own: `offset x
(elem_bits / 8)`, 0 for int4; the strided part rounded up, so 64 int4 elements at the start of a
request touched the next request too; and a gather offset toward 0.

### Removed: `compute_type` 1, 2 and 3

togsim.hpp always passes `compute_type` 0; the unit table says which units a compute used. The
values 1, 2 and 3 (raw C ABI only, the typed grouping) named the unit in the call instead. A TOG
that passes any `compute_type` other than 0 is refused at load (`... with compute_type <n>: only 0
is accepted ...`, exit 1). The config key `sa_weight_buffer_depth` went with them; a config that
still states it runs and is warned that the key is no longer read (below). The output lines that reported the
typed grouping went too: the `Systolic array [k]` and `Cross-lane unit` utilization lines (final
and periodic) and their `units` in the `--result` file, whose active cycles were always 0; the
`(GEMM: 0, Vector: N, XLU: 0)` after `COMP inst_count: N`; and `sa=-1` and `compute_type=0` on a
`COMP` trace line.
Without a unit table the one unit line is `Vector unit`.

### Removed: the array split

1.x took a compute tile's array rows from the unit table (the unit `systolic_array_unit` and
`.rows`) and, with `systolic_array_split: round_robin` (the default), spread them over
`min(num_systolic_array_per_core, ceil(rows / vpu_num_lanes))` arrays, which shortened the compute.
2.0.0 has no array: a compute holds its core for its tile's cycle table cycles, whatever the unit
table says, and the unit table only feeds the unit lines and the check that each unit fits the
tile's cycles (`admitted <= capacity_per_cycle x cycles`). A table measured on one array runs
longer than under 1.x on a config with more than one array: the gemm example, which 1.x ran with
the split on, took 2719 cycles there (its computes of 600 cycles and 512 rows on two arrays ran
344) and takes 6206 in 2.0.0, which also counts the in-order issue of 2.0.0.
tpuv6e shipped `systolic_array_split: none`, so its totals do not move; tpuv3 (2 arrays) and tpuv4
(4 arrays) shipped the split on, so a tile of theirs with more rows than lanes now takes its
table's cycles. Bake the arrays into the cycle table: that is what tpuv6e's gem5 does (`cp`
`tpu_mxu_units: 2`).

`systolic_array_split` is gone from every shipped config. A config that still states it runs as
without it, and each removed key it states (`systolic_array_split`, `sa_weight_buffer_depth`) gets
one `[warning]` line: `[TOGSim] config <path>: key <key> is no longer read by TOGSim (removed in
2.0.0)`. It is not refused. `num_systolic_array_per_core` and `systolic_array_unit` stay in the
shipped configs with their 1.x values: the compiler and the power model read them, TOGSim accepts
them without a warning and does not read them. `--unit_table` and a session kernel's `tog_unit_table.tsv` are optional
everywhere: a run without them prints the built-in `Vector unit` line. The refusals that existed
only for the split are gone (`systolic_array_split (on by default) reads each tile's ... rows`,
`systolic_array_split: the unit table has no array unit ...`, a `vpu_num_lanes` missing under the
split), and the over-capacity refusal no longer mentions arrays. `[Config/Core] Core <i>:
core_freq_mhz: <f>` drops `, systolic_arrays_per_core: <n>`. The frontend takes the array unit
from `systolic_array_unit`, as in 1.x: `<unit>.rows`, and none without the key.

### The DMA engine is first in, first out

A core's DMA engine takes the DMAs in the order they issued. 1.x kept loads and stores in two
queues and started a waiting load before a waiting store, so a load could pass a store that issued
before it.

## From 2.0.0-rc1 to 2.0.0-rc2

2.0.0-rc2 replaces `Gather` with `Offsets`; the version stays 2.0.0, so a TOG built against rc1 is
not refused at load and **must be rebuilt**: `togsim_dma` takes one more argument, `index_buf`.

- `Desc.gather` is gone, and `Gather` with it. An indirect DMA gives `Desc.offsets`, an
  `Offsets{.index, .values, .at}`, and no `strides`; a dense one gives `strides` and no `offsets`.
  `strides` now defaults to none, and a `Desc` with both or neither is refused.
- The record names each element's whole position instead of an offset added to a strided place.
  An rc1 gather with strides s, `scale` c and attribute A becomes the record
  V[at, e(i)] = sum over k of s_k x i_k + g(i), g(i) = c x A[at, i_axis] (`axis` >= 0) or
  c x A[at, i] (`axis` -1), of shape `at` extents followed by the tile's dims
  ([the formula](tog-api.md#where-a-dma-element-is)). Every element is at the same position, so
  the same bytes, requests and cycles.
- The record's trailing extents E may be larger than the tile's dims (1 <= dims_k <= E_k): element
  i takes the entry e_E(i) = sum over k of i_k x (E_{k+1} x ... x E_{n-1}), row-major over E, so a
  short tail tile takes the leading corner of the box the full tile has. rc1 required the row to
  have the tile's shape.
- `Offsets.index`, which has no default (an `Offsets` without it does not compile), names the spad
  buffer holding the index the positions were made from. The DMA reads it: a load that fills it needs a full wait before the gather or scatter,
  as before a compute that reads it, and a load whose index is its own buffer is refused.
- `togsim_dma` takes a trailing `int64_t index_buf` (-1: none), refused on a DMA with no element
  offsets. A raw-ABI TOG passes -1 on every dense DMA.

## From 2.0.0-rc2 to 2.0.0-rc5

2.0.0-rc5 adds core-to-core sends and a kernel's inflight, and changes when work-items enter
cores; the version stays 2.0.0. A TOG built against rc2 loads and runs without a rebuild; its
totals change (below).

- `togsim_cores` is the number of cores of the partition; core numbers are 0 to that minus 1.
- `togsim_dispatch_on` places a work-item on a given core (`dispatch<F>(k, core, {...})`, counted
  or keyed).
- `togsim_send` moves spad bytes to other cores, adding them to a core semaphore of each
  (`send(w, {...})`); without a source buffer it is a signal. `togsim_recv` waits on a core
  semaphore of the work-item's core and names the buffers the sends fill (`recv(w, {...})`).
  Core semaphores belong to the kernel ([Sends](tog-abi.md#sends)).
- `togsim_inflight` states how many of a kernel's work-items one core holds at once
  (`inflight(k, n)`), before its first dispatch ([the scratchpad](tog-abi.md#buffers-and-the-scratchpad)).
  A kernel that sends or recvs states it; one that does not keeps the rule of before: two, or
  one when twice the `.spad` does not fit a lane.
- Every core admits up to one work-item per cycle, in its dispatch order. Before, at most two
  entered per cycle across all cores, the lower core numbers first, and one core could take two
  in one cycle: the cycles work-items enter, and so the totals, change.

## From the integer ABIs to 1.0.0

Before 1.0.0 the C ABI had an integer version of its own, 1 to 17. 1.0.0 is the first version
that is both, and it adds `Attribute`, `Gather`, `scalar`, `element`, `extent`, `Tog::attributes`
and the second list of `register_tog`, and removes `Desc.indirect`: an indirect DMA (a gather or
scatter) takes its offsets from a runtime attribute through `Desc.gather`; TOGSim reads no index
dump, and the `indirect_access` path is gone. A TOG that never named `.indirect` builds unchanged;
any TOG must be rebuilt, as one built against an integer ABI is refused at load
([the message](tog-abi.md#what-gets-a-run-refused)).
