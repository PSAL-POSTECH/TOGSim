# The TOG ABI

`include/togsim_runtime.h`, the C ABI of TOGSim 2.5.0 (`TOGSIM_VERSION`), is what TOGSim loads;
[togsim.hpp](tog-api.md) lowers every call to it. This page says what the calls model, the semaphore
and scratchpad rules, the files and tables, and the refusals.

togsim.hpp exports the four symbols TOGSim looks up: `togsim_kernel` (the TOG's `entry`),
`togsim_runtime_attribute_count` and `togsim_runtime_attribute_rank`, a pointer to that many ranks
(from `attributes`, by id; a count of 0 when there are none) and `togsim_abi_version`. TOGSim defines
the calls, `togsim_runtime_attribute` among them.

## How TOGSim runs a TOG

1. TOGSim opens `tog.so`, checks the version, reads the attribute table and calls
   `togsim_kernel` **once**. Each `dispatch` only registers a work-item (its function, a copy of
   its arguments, its key, its spad) and binds it to a core: round-robin, in dispatch order, over the cores
   of the kernel's partition. Then it loads and checks the
   [runtime attribute records](#runtime-attributes).
2. TOGSim then calls each work-item's body to record its instructions. It calls each body **twice**
   over the run: once up front, to check it, and once more when it builds the work-item's
   instructions.
3. The recorded instructions run on the modeled core as [the model](tutorial.md#the-model) says and
   [How a work-item runs](#how-a-work-item-runs) states.

Three rules follow, and nothing checks them:

- **A body must be pure.** It may read only its `Item`, its arguments and its runtime attributes,
  and must make the same calls every time. A counter, a static variable or I/O in a body happens twice.
- **Call order is the program.** A work-item's instructions issue in the order its body calls
  them, so call the producer of a value before its consumer.
- **Loaded data is used after the wait for it.** A call that uses what a load brings in (a compute, a
  store, a gather or scatter whose positions were made from a loaded index) comes after a full wait
  on that load's semaphore. TOGSim knows the call order and each semaphore's bytes, not what a call
  reads, so whoever makes the TOG guarantees this: a compiler on its own representation of the
  kernel, a converter on its rows, a person by reading the body.

## How a work-item runs

- The instructions of a work-item issue in call order, one at a time.
- A compute blocks its work-item: the next instruction issues once the compute has finished. A
  compute of `c` cycles that issues at cycle `t` finishes at `t + c`, and its work-item's next
  instruction can issue at `t + c`, the cycle another work-item's compute can take the unit. A
  compute of 0 cycles finishes when it issues and takes no issue slot.
- A wait blocks its work-item until its semaphore counts its bytes. Bytes taken in at cycle `t - 1`
  (for a load's last ones, `DRAM_RESP_DONE`) finish the wait at `t`, and the next instruction can
  issue at `t`: a wait and a compute that finish at `t` release their work-item at the same point,
  before the instruction of cycle `t` is chosen.
- Loads and stores are asynchronous: each issues and the work-item goes on. A load's data has
  arrived once a full wait on its semaphore has finished; TOGSim does not check that the calls
  using it come after one.
- The two work-items a core keeps in flight take turns: one instruction issues per core per cycle,
  from the first work-item whose next instruction can issue, starting after the work-item that
  issued last. They share the core's one compute unit, so a compute waits for the other
  work-item's compute to finish; a blocked work-item does not hold up the other one's loads,
  stores and waits. [An asynchronous kernel's](running.md#asynchronous-kernels) computes take no unit.
- A work-item ends in the cycle its last instruction finishes, whether or not another instruction
  issued in that cycle; the next work-item dispatched to the core enters in that cycle
  (`TILE_SCHEDULED`) and its first instruction can issue in the next.

## DMAs

```c
void togsim_dma(EmitCtx* ctx, int32_t dir, int32_t arg_id,
                uint64_t offset, int32_t ndim, const int64_t* dims,
                const int64_t* strides, int32_t elem_bits,
                uint64_t sem,
                const int64_t* element_offsets, int64_t n_offsets);
void togsim_dma_lanes(/* the arguments of togsim_dma */, int32_t lane_dim);
```

A DMA's `offset` is **in elements**: an element `s` elements past it (by `strides`, plus its element
offset) is at byte `floor((offset + s) x elem_bits / 8)` of the tensor, rounded down once over the
element's whole position: 64 int4 elements in a row fill 32 bytes, from an odd `offset` 33.
`element_offsets` (a gather or scatter; null and 0 for a dense tile) holds one element offset per
element of the tile, row-major over `dims`, and `n_offsets` is the tile's element count.

`dims` and `strides` describe a data tile inside a larger tensor. A T x T data tile that starts at
row `r`, column `c` of a matrix with `W` columns has `offset = r * W + c`, `dims = {T, T}` and
`strides = {W, 1}`.

`togsim_dma_lanes` is `togsim_dma` of a tile that also states its **lane axis**: the elements along dim `lane_dim` lie one
on each lane of the spad, starting again at the first lane after the last, and each lane holds its elements packed. -1
states none, as `togsim_dma` does; any other value that is no dim of the tile is refused.

### What a DMA costs

A DMA is one DRAM request for every distinct request-sized block its
elements touch. A request is 32 bytes on every shipped config (the log's `[Config/DRAM]` line
states it), so a 64 x 64 x 4-byte data tile is 512 requests. A core's DMA engine sends one
DMA at a time, in the order they issued, at `icnt_injection_ports_per_core` requests per cycle
([an asynchronous kernel's](running.md#asynchronous-kernels) go in the cycles the others leave). A
load counts as finished when its last request is sent, and its wait waits for its last response and
`dma_load_ready_cycles` after it. A store is finished when its last request is
sent; the end of the run (or a `DEVICE_SYNC`) still waits for DRAM to answer and for
`dma_store_ready_cycles` after its requests. Each response of a load counts on its semaphore
`dma_load_ready_cycles` after it arrives.
The engine holds each DMA `dma_load_latency_cycles` (a load) or `dma_store_latency_cycles` (a
store) before its first request, so the DMAs pay it one after another.
`dma_load_ready_cycles` does not hold the engine: it goes on to the next DMA, so loads in flight
together wait theirs at the same time.

**Whole spad words.** The requests a cycle are a width in bytes, 32 x 32 = 1024 on tpuv6e. A DMA that states its lane axis,
on a machine that states the width of a spad word (`vpu_spad_word_bytes_per_lane` x `vpu_num_lanes`, 4 x 128 = 512 bytes on
tpuv6e), takes that width for every word it fills or empties, a word it fills in part like a full one, and sends its
requests evenly over that time. Its words are

    ceil(e x elem_bits / 8 / vpu_spad_word_bytes_per_lane),   e = ceil(dims[lane_dim] / vpu_num_lanes) x the other dims

(`e`: the elements of its fullest lane), so 1024 f32 on each of 24 lanes are 1024 words and hold the engine 512 cycles,
as 1024 on each of all 128 lanes do, where their 3072 requests alone would hold it 96. A DMA whose requests hold more bytes than its words
(elements far apart in DRAM) is held by its requests, and so is every DMA where the lane axis or the word is not stated, every
gather and scatter, and every DMA that repeats elements (a dim of stride 0): no measurement says what a word of those costs.

On one v6e, loads of 8192 to 24576 words, bf16 over 8, 16, 24, 32, 48, 64 and 96 lanes and f32 over 24, all take 0.53
cycles a word, and stores of bf16 over 24 lanes do too (tpu-perf-archive
`runs/v6e/hw/dma/2026-12-29_pallas_fill_width`); the width above makes it 0.50, and the remaining 6% is not modeled. The
time is not the HBM's: whole words at that rate would be 1690 GB/s, above the 1640 it gives. Which part of the chip
between the HBM and the spad spends it is not known.

### The scalar memory

A DMA of `dir` `TOGSIM_DMA_SCALAR` (`MOVSCALAR` in the log) moves the bytes of its elements from the spad to the memory the
core's scalar instructions read, which cannot read the spad. It names no tensor (`arg_id` -1, `offset` 0, null `strides`) and
sends DRAM no request. It takes its turn among the DMAs of its thread of the engine, one cycle, and its bytes count on its
semaphore `dma_scalar_ready_cycles` later; that wait does not hold the engine, so transfers in flight together pay it once.
The time does not grow with the bytes: the v6e's was measured for one transfer of 512.

## Computes

`togsim_compute(ctx, tile_id)` is one compute of the cycle table's row `tile_id`. It blocks its
work-item until it finishes, so the gemm example's accumulate steps run one after another because
they are called one after another. A compute does not say what it reads or writes.

## Waits

A semaphore is a byte counter of its work-item, at 0 when the work-item starts. A load of `n`
elements adds `togsim_bytes(n, elem_bits)` (`include/togsim_runtime.h`: ceil(n x elem_bits / 8),
once per load, so 999 and 1000 int4 elements are both 500 bytes; a gather's `n` is its offset
count) to its semaphore as its data arrives: each response adds the bytes of the elements it
carries, and the load's responses add exactly its bytes. Nothing holds the work-item while the
data is on the way.

`togsim_memory_barrier(ctx, sem, bytes, consume)`, a `wait` (`MEMORY_BAR` in the log), issues
once the loads on `sem` since the wait before it have sent their requests; the work-item's next
instruction issues once `sem` counts `bytes`, and the wait takes `consume` from it. A **full
wait** waits for every byte loaded on `sem` and not yet consumed: it finishes when the data of
those loads has all arrived. To have a load's data before the next call, wait for it right after
the load; loads that share one wait are in flight together, and a load called before a compute
runs beside it.

TOGSim checks each work-item's semaphores as it builds the work-item, and refuses
([the messages](#what-gets-a-run-refused)):

- a wait for more bytes than the loads before it add and no wait consumed (the wait holds the
  work-item's next load, so no more come), a wait for 0 bytes or fewer, and a `consume` outside 0
  to `bytes`;
- a work-item that ends with bytes on a semaphore it waited at least once.

A **partial wait** (fewer bytes than the full wait) finishes once that many bytes have arrived, of
whichever loads on the semaphore. A semaphore that is never waited is not refused: its loads run,
and a `[warning]` line says so once per TOG and semaphore id.

## Barriers between dispatches

Work-items run in parallel: a core takes the next while another is in flight, and nothing orders the two.
`togsim_dispatch_barrier(ctx)` between two dispatches does: a work-item dispatched after it starts only when
every one dispatched before it has ended and their stores are done as at the end of a kernel (the last write
has left the interconnect into a memory partition, `dma_store_ready_cycles` have passed), and no load behind it
enters the DRAM model before those writes are acked. A kernel whose programs all need something done once first
does it in a work-item of its own, with a barrier behind it:

```text
    dispatch<&Tog::prologue>(k, {.spad = 0});
    barrier(k);
    for (int64_t i = 0; i < n; ++i) dispatch<&Tog::program>(k, {.spad = SPAD, .args = {i}});
```

## The scratchpad

TOGSim does not model what the scratchpad holds: no call names a place in it, and no instruction
waits for an instruction of another work-item.

- **A dispatch states its work-item's spad.** `.spad` is the most bytes per lane the work-item
  holds in the scratchpad at once, whatever it holds: the compiler's measure of it (its ELF's
  `.spad` section), not something TOGSim infers from the DMAs. It is printed on the work-item's
  `TILE_SCHEDULED` line.
- The machine's `vpu_spad_size_kb_per_lane` is the spad of one lane. A dispatch whose `.spad` is
  more, or negative, is [refused](#what-gets-a-run-refused) while the TOG is loaded, before
  anything is simulated. Without the key the spad is unlimited.
- A work-item enters a core while its `.spad` fits beside the `.spad` of the work-items in
  flight there; it takes it when it enters and gives it back when it ends. A core keeps two
  work-items in flight when twice the `.spad` fits a lane, else one (`max_dispatch` on the
  `TILE_SCHEDULED` line). No instruction waits for spad.

## Runtime attributes

A runtime attribute is a value the kernel's functional run computed from data and the TOG needs:
an offset, a trip count, a block table, the index tile of a gather. The functional run records
each, per program, as a **record** keyed by the work-item key and the attribute's id; the TOG
declares its attributes (`id`, `rank`) and reads the record of the work-item being run
([the calls](tog-api.md#runtime-attributes)).

### The files

`--attribute_path <dir>` (with `--tog_so`) or the `attribute_path` of a `LAUNCH_KERNEL` names a
directory that holds exactly:

| File | Format (native little-endian) |
|---|---|
| `programs.bin` | `u32 magic 0x50415354` (`TSAP`), `u32 version` (`TOGSIM_VERSION`, 0x20500), `u64 n`, then `n` `u64` keys, ascending: the programs that ran. |
| `attr_<key>_<id>.bin` | `u32 magic 0x41525354` (`TSRA`), `u32 version` (`TOGSIM_VERSION`, 0x20500), `i32 id`, `i32 rank`, `u64 key`, `i64 extents[rank]`, then `i64 values[product of extents]`, row-major. `<key>` and `<id>` are decimal, with no sign and no leading zero. |

A record of extent 0 is present and holds no value: 0 trips is not a missing record. A record no
body reads is allowed (a branch the functional run did not take is not taken in the TOG either).
`programs.bin` is what tells a program that recorded nothing, which is allowed, from one that did
not run.

A gather or scatter is a DMA with `Desc.offsets`: its record holds each tile element's position
([the formula](tog-api.md#where-a-dma-element-is)), and togsim.hpp passes `togsim_dma_lanes` every stride 0,
and the tile's corner of the record's row `at` as `element_offsets`, row-major over `dims`.
`tests/cycles/indirect_store_tog.cpp` and `tests/runtime_attribute/gather_tog.cpp` are worked
examples.

### What TOGSim checks

After `togsim_kernel` has registered the dispatches, before anything is simulated, TOGSim loads
every file and replays each body once, so a record that is read and missing is refused at load
too. Each refusal is `[TOGSim] TOG <so>: <message>` and exits 1; in a session it is the error of
the `LAUNCH_KERNEL`.

| # | Message | Cause |
|---|---|---|
| E1 | `it declares <n> runtime attribute(s) and was launched with no attribute_path` | No path, or `-`, for a TOG with attributes. |
| E2 | `attribute_path <dir> does not open` | The path is no directory. |
| E3 | `<dir> has no programs.bin: the functional run recorded no program` | |
| E4 | `<file>: not a runtime attribute file`, `<file> was recorded at version 1.1.0, TOGSim is version 2.5.0` | Another magic or a file shorter than its header; or a version TOGSim does not accept ([the rule](compatibility.md#version-numbers)), here a file recorded at 1.x: record it again. |
| E5 | `work-item key <k> was dispatched and <dir>/programs.bin does not list it`, `<dir>/programs.bin lists key <k>, which no work-item was dispatched under`, `<dir>/programs.bin lists key <k> out of ascending order or twice` | The keys the run recorded are not the keys the TOG dispatches. |
| E6 | `<file> holds key <k> id <i>` | Its header names another record than its name. |
| E7 | `<file> records attribute <i>, which the TOG does not declare` | |
| E8 | `<file> records attribute <i> at rank <r>, the TOG declares rank <d>` | |
| E9 | `<file> is <b> bytes, its header says <h>`, `<file> records extent <x> on dim <d>` | Its size is not what its extents make, or an extent is negative. |
| E10 | `<file> records key <k>, which programs.bin does not list` | A stale record. |
| E11 | `work-item <n> (key <k>) reads attribute <i>, which <dir> does not record for that key` | |
| E12 | `it declares no runtime attribute and <dir> holds <n> record(s)` | Records for a TOG that reads none. |
| E13 | `<dir>/<name> is neither programs.bin nor attr_<key>_<id>.bin` | |

A TOG that declares no attribute needs no path: none, `-`, a directory that is not there and one
without records are all accepted. The raw C ABI has three more, which togsim.hpp cannot make: `an
attribute read outside a work-item`, `work-item <n> (key <k>) reads attribute <i>, which the TOG
does not declare` and `work-item <n> (key <k>) gives a DMA <n> element offsets for <m> elements`.

## Files beside `tog.so`

TOGSim reads these from the directory of the TOG, by fixed name:

| File | Required | Format | Example |
|---|---|---|---|
| `tog_tensor_bytes.txt` | always | One byte size per tensor argument, whitespace-separated, in `ptr` order. | `16384`<br>`16384` |
| `tog_shape_args.txt` | no | The kernel's shape arguments, read by `shape<N>`. | `2 4` |
| `tog_tensor_shapes.txt` | only if the config sets `tog_tensor_tile` | `rows cols elem_bytes` per tensor argument. | `256 256 4` |

The [runtime attribute records](#runtime-attributes) are not read from beside `tog.so`: their
directory is always named, by `--attribute_path` or the `LAUNCH_KERNEL`.

Tensors are placed in DRAM back to back from address 0 in `ptr` order, each start rounded up to
16 KiB. An empty `tog_tensor_bytes.txt` is fine for a TOG without DMAs; a missing one is refused. A DMA
whose `ptr` the file does not list still runs, addressed from base 0, and TOGSim says so once
per TOG in a `[warning]` line ([tutorial step 6](tutorial.md#6-mistakes-what-togsim-refuses-and-what-it-does-not)).

## Where the numbers in the tables come from

TOGSim does not produce the cycle table or the unit table; it only reads them. Something that
models one core at the level of a single compute has to supply them.

- **In the compiler flow** gem5 does: its model of the core runs each kind of compute tile and
  reports its cycles and, for each hardware unit, what the unit took in. `TPUV6E_MXU.rows`, the
  array unit of the examples, is the name Coprocessor's libtpuv6e.so gives it.
- **By hand**, take the numbers from whatever you trust for your core: an RTL or cycle-accurate
  simulation of one compute tile, or an estimate. Every example in `examples/` uses made-up round
  numbers.

## The cycle table

Two whitespace-separated integers per compute tile, `cycle overlapping`. The row number, from 0,
is the `tile_id`, so a table of `n` rows holds `tile_id` 0 to `n - 1`. The second column is
deprecated and has no effect on timing: write 0.

```text
600	0
150	0
```

`--cycle_table <file>` names it; in a session it is `tog_tile_cycles.tsv` in the kernel's directory.
There is no default table. Give it no header line or comments: the reader takes numbers in pairs
until one fails to parse, so a header leaves it without a row. A table without a row suits a TOG
that has no compute.

## The unit table

Exactly five **tab-separated** fields per line, with no header and no comments. Empty lines are
skipped.

```text
tile_id	unit	unit_of_work	capacity_per_cycle	admitted
```

| Field | Meaning |
|---|---|
| `tile_id` | The compute tile the row describes. |
| `unit` | The name of a hardware unit. Names are yours (`TPUV6E_MXU.rows` for the systolic array in the examples). |
| `unit_of_work` | What the unit counts: `rows`, `cycles`, ... A name; it appears in messages. The same on every row of a unit. |
| `capacity_per_cycle` | How many of those the unit can take in per cycle. An integer above 0, the same on every row of a unit. |
| `admitted` | How many the unit took in during **one** run of the compute tile. |

At most one row per `tile_id` and unit. A compute whose `tile_id` has no rows at all still runs:
it adds nothing to any unit, and TOGSim says so once per TOG in a
`[warning]` line ([tutorial step 6](tutorial.md#6-mistakes-what-togsim-refuses-and-what-it-does-not)). Rows of a `tile_id` that no compute names are ignored.
`--unit_table <file>` names the table; in a session it is `tog_unit_table.tsv` in the kernel's
directory.

The table does not change a compute's cycles, which are the cycle table's; it gives the unit
lines and a check.

**Utilization.** A unit's busy cycles are `admitted / capacity_per_cycle`, summed over the
computes that ran. The final statistics print one line per unit:
`Core [0] : Vpu utilization(%): 4.02, active_cycles: 250, idle_cycles: 5973` is 2 x 50 + 150 busy
cycles of 6223. A unit that comes out above 100% ends the run with an error.

**What a tile's cycles hold.** A unit cannot be busy for longer than the compute runs, so every row
of a compute tile must fit the tile's `cc` cycles:

```text
admitted <= capacity_per_cycle x cc
```

A TOG with a compute whose `tile_id` has a row above that is
[refused](#what-gets-a-run-refused) while it is loaded, before anything is simulated: 128 rows at
1 per cycle do not fit a tile of 100 cycles, and a tile of 0 cycles admits nothing.

A unit table is optional: without one a run prints the built-in `Vector unit` line instead of the
unit lines.

## What gets a run refused

`examples/run.sh mistakes` prints every message of this table. Three kinds of message go to
**stderr**, so capture a log with `2>&1`: lines that start with `togsim:`, `what():` lines, and
`Config file ... does not exist!`.

| Message | Exit | Cause | Fix |
|---|---|---|---|
| `togsim.hpp: no TOG registered: derive the TOG's struct from togsim::Tog<itself>` | 1 | The TOG's struct does not derive from `togsim::Tog<itself>` (generated code: no `register_tog`). | Derive it. |
| `[TOGSim] TOG <so>: work-item 0 (key 0) states 1048577 bytes per lane of spad, and a lane's spad holds 1048576 (vpu_spad_size_kb_per_lane: 1024)` | 1 | A dispatch's `.spad` is more than [a lane's spad](#the-scratchpad). | State what the work-item holds, or raise `vpu_spad_size_kb_per_lane`. |
| `[TOGSim] wait out of range: work-item 0 (key 0) sem 1 waits for 0 bytes and consumes 0: a wait waits for 1 byte or more and consumes 0 to what it waits for` | 1 | A `wait` on a semaphore that no load added to since its bytes were consumed. | Wait on the loads' semaphore, once per round of loads. |
| `[TOGSim] TOG <so>: work-item 0 (key 0) computes tile id 1, which the cycle table does not hold (it has 1 tile ids, 0 to 0)` | 1 | A `togsim_compute` names a `tile_id` at or beyond the number of rows of the cycle table. | Add the row, or fix the `tile_id`. |
| `[TOGSim] --tog_so needs --cycle_table: the TOG's computes take their cycles from it` | 1 | No `--cycle_table`. | Give the table. |
| `[TOGSim] cycle table <file> cannot be opened: the TOG's computes take their cycles from it` | 1 | The path of the cycle table is wrong. | Fix the path. |
| `[TOGSim] TOG <so>: work-item 0 (key 0) computes tile id 0, which the cycle table does not hold (it has no line)` | 1 | The cycle table has a header line, so no row was read. | Remove the header. |
| `[TOGSim] --unit_table <file> line 1: expected 5 tab-separated fields (...), got 1` | 1 | The line is separated by spaces, or is a comment. | Use tabs and nothing else. |
| `[TOGSim] --unit_table <file> line 1: tile_id 'tile_id' is not a non-negative integer` | 1 | The table has a header line. | Remove it. |
| `[TOGSim] <dir>/tog_tensor_bytes.txt is absent: the TOG's tensor arguments have no addresses` | 1 | No `tog_tensor_bytes.txt` beside `tog.so`. | Create it. |
| `togsim: dlopen failed: valid.so: cannot open shared object file: No such file or directory` | 1 | `--tog_so` has no `/` in it, so the loader searches the library path, not the current directory. | Write `./valid.so`. |
| `what():  core_spad_size_kb: a work-item states its spad per lane, so the spad is stated by vpu_spad_size_kb_per_lane (and vpu_num_lanes)` | 134 | The config states the spad by `core_spad_size_kb` alone. | State `vpu_spad_size_kb_per_lane` ([keys](config-keys.md)). |
| `Config file <path>/configs/ramulator2_configs/HBM3_TPUv6e.yaml does not exist!` | 255 | A shipped config was copied out of `configs/`; its `../configs/...` path no longer resolves. | Make the path absolute ([how](machine.md#changing-the-machine)). |
| `what():  Config key num_cores not found` | 134 | The machine config lacks a required key. | Add it ([keys](config-keys.md)). |

A message that starts with `togsim: dlopen failed:` and names an undefined symbol means the TOG
calls a function that neither it nor TOGSim defines.

In a session a refusal is the error of the command that met it, `[TOGSim] Error processing command
<n> (type: LAUNCH_KERNEL): ...`. The spad refusal is always the launch's. A work-item is built
only when it runs, so a broken semaphore contract is the error of the `DEVICE_SYNC` that runs the
kernel.

TOGSim has more refusals than a first TOG runs into; all exit 1. Its raw C ABI checks (version
symbol, `ndim`, a negative `.spad`) are ones a TOG built on togsim.hpp cannot fail
([its refusals](tog-api.md#refusals)), except a `.so` built against another version, the semaphore
checks and a DMA with a dim of 0 or less:

| Message contains | Cause |
|---|---|
| `togsim: refusing TOG <so>: it was built against version 1.1.0, TOGSim is version 2.5.0; rebuild the TOG` | The TOG's `togsim_abi_version` is a version TOGSim does not accept (another MAJOR, a newer MINOR, 2.0.0, whose C ABI carried buffer ids, or 2.1.0, whose attribute table was an array), or (`... built against TOG ABI 16 ...`) an integer ABI of before 1.0.0: it was compiled against another version of the header. |
| `[TOGSim] wait never reached: work-item <n> (key <k>) sem <s> waits for <b> bytes, and the loads before it add <h> that no wait consumed` | The wait asks for more than its semaphore can count: it would hold its work-item forever. |
| `[TOGSim] wait out of range: work-item <n> (key <k>) sem <s> waits for <b> bytes and consumes <c>: ...` | A wait for 0 bytes or fewer, or a `consume` below 0 or above `bytes`. |
| `[TOGSim] semaphore not 0 at the end: work-item <n> (key <k>) sem <s> holds <b> bytes its waits did not consume when the work-item ends` | A semaphore the work-item waited holds bytes when it returns: a load after its last wait, or a wait that consumed less than it waited for. |
| `togsim: refusing TOG <so>: it states no runtime attribute table (togsim_runtime_attribute_count / togsim_runtime_attribute_rank)` | A raw-ABI TOG that does not define the attribute table, or states a count and a null pointer (togsim.hpp always does). |
| `[TOGSim] TOG <so>: work-item 0 (key 0) DMA 0, a load of arg_id 0, has dims [0, 64]: a DMA moves at least one element on every dim` | A load, store or gather/scatter has a dim of 0 or less (DMA `<n>` counts the work-item's DMAs from 0 in call order). It would move nothing, and a wait on it would never finish. A loop that runs past its axis gives togsim.hpp's `extent()` such a dim: check the loop bounds. |
| `[TOGSim] TOG <so>: ...` of [the runtime attribute checks](#what-togsim-checks) | A record that is missing, malformed, stale or not the TOG's. |
| `[Simulator] simulation wedged at cycle <n>: work remains but nothing is in flight` | Work remains and nothing will move it. |
| `--unit_table <file>: cannot open` | The unit table is not there. |
| `unit <name> disagrees with line <n> on unit_of_work/capacity` | Two rows of one unit differ in `unit_of_work` or `capacity_per_cycle`. |
| `second row for tile <id> unit <name>` | Two rows for the same `tile_id` and unit. |
| `TOG <so>: work-item <n> (key <k>) computes tile id <id>, whose unit table row admits 128 rows to TPUV6E_MXU.rows, and the unit takes 100 in the tile's 100 cycles (1 per cycle)` | A row of that compute tile admits more than the unit takes in [the tile's cycles](#the-unit-table). |
| `exceeds capacity`, then `[TOGSim] --unit_table: a unit ...` | During the run a unit took in more than its capacity allows in the cycles it had, in one statistics interval or in the whole run: a check on the sum of the computes that ran, which the tiles that fit their cycles do not reach. |
| `--unit_table is keyed by one TOG's tile_ids` | `--unit_table` was given with `--models_list`. |
| `no tog.so next to <tog_path>`, `cycle table <dir>/tog_tile_cycles.tsv cannot be opened` | A `LAUNCH_KERNEL` whose directory lacks the file. |
| `tog_tensor_tile ...`, `tensor argument <n> is ..., which no tile holds`, `tog_tensor_bytes.txt lists <n> tensors, tog_tensor_shapes.txt <m>` | The config sets `tog_tensor_tile` and the layout files do not fit it. |

## Checklist for a TOG generator

Emit the TOG against togsim.hpp ([generated code](tog-api.md#generated-code)), write
[the files beside it](#files-beside-togso) and both tables, have the functional run write the
[runtime attribute records](#runtime-attributes) when the TOG declares attributes, with a row for every
`node.id + node.count * variant` a compute names and an array-unit row for each compute that uses
the array. Run it once with `--log_level trace`: no `[warning]` line, and the computes, addresses
and issue order as intended.
