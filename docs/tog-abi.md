# The TOG ABI

`include/togsim_runtime.h`, the C ABI of TOGSim 2.0.0 (`TOGSIM_VERSION`), is what TOGSim loads;
[togsim.hpp](tog-api.md) lowers every call to it. This page says what the calls model, the buffer
and scratchpad rules, the files and tables, and the refusals.

togsim.hpp exports the four symbols TOGSim looks up: `togsim_kernel` (the TOG's `entry`),
`togsim_runtime_attribute_count` and `togsim_runtime_attribute_rank[]` (from `attributes`, by id;
a count of 0 when there are none) and `togsim_abi_version`. TOGSim defines
the calls, `togsim_runtime_attribute` among them.

## How TOGSim runs a TOG

1. TOGSim opens `tog.so`, checks the version, reads the attribute table and calls
   `togsim_kernel` **once**. Each `dispatch` only registers a work-item (its function, a copy of
   its arguments, its key, its spad, its kernel's [inflight](#buffers-and-the-scratchpad)) and binds it to a core: round-robin, in dispatch order, over the cores
   of the kernel's partition. Then it loads and checks the
   [runtime attribute records](#runtime-attributes).
2. TOGSim then calls each work-item's body to record its instructions. It calls each body **twice**
   over the run: once up front, to check it, and once more when it builds the work-item's
   instructions.
3. The recorded instructions run on the modeled core as [the model](tutorial.md#the-model) says and
   [How a work-item runs](#how-a-work-item-runs) states.

Two rules follow, and nothing checks them:

- **A body must be pure.** It may read only its `Item`, its arguments and its runtime attributes,
  and must make the same calls every time. A counter, a static variable or I/O in a body happens twice.
- **Call order is the program.** A work-item's instructions issue in the order its body calls
  them, so call a buffer's producer before its consumer.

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
- Loads and stores are asynchronous: each issues and the work-item goes on. A load's data is read
  only after a full wait on its semaphore; TOGSim refuses a read of a loaded buffer before it.
- The work-items a core keeps in flight (up to its kernel's
  [inflight](#buffers-and-the-scratchpad)) take turns: one instruction issues per core per cycle,
  from the first work-item whose next instruction can issue, starting after the work-item that
  issued last. They share the core's one compute unit, so a compute waits for another
  work-item's compute to finish; a blocked work-item does not hold up the others' loads,
  stores and waits.
- A work-item ends in the cycle its last instruction finishes, whether or not another instruction
  issued in that cycle; the next work-item dispatched to the core enters in that cycle
  (`TILE_SCHEDULED`) and its first instruction can issue in the next.
- Each core admits at most one work-item per cycle, in its dispatch order, and every core may
  admit one in the same cycle: a core that has room takes its next work-item in the cycle that
  work-item is its turn, whatever the other cores do.

## DMAs

```c
void togsim_dma(EmitCtx* ctx, int32_t dir, int32_t arg_id,
                uint64_t offset, int32_t ndim, const int64_t* dims,
                const int64_t* strides, int32_t elem_bits,
                uint64_t sem, int64_t buf,
                const int64_t* element_offsets, int64_t n_offsets,
                int64_t index_buf);
```

A DMA's `offset` is **in elements**: an element `s` elements past it (by `strides`, plus its element
offset) is at byte `floor((offset + s) x elem_bits / 8)` of the tensor, rounded down once over the
element's whole position: 64 int4 elements in a row fill 32 bytes, from an odd `offset` 33.
`element_offsets` (a gather or scatter; null and 0 for a dense tile) holds one element offset per
element of the tile, row-major over `dims`, and `n_offsets` is the tile's element count.
`index_buf` (-1: none) is the spad buffer that holds the index a gather's or scatter's offsets were
made from: the DMA reads it, as a compute reads its `read_bufs`, so a load that fills it needs a full
wait before the DMA. TOGSim refuses an `index_buf` on a DMA with no `element_offsets`, and a load
whose `index_buf` is the `buf` it fills.

`dims` and `strides` describe a data tile inside a larger tensor. A T x T data tile that starts at
row `r`, column `c` of a matrix with `W` columns has `offset = r * W + c`, `dims = {T, T}` and
`strides = {W, 1}`.

**What a DMA costs.** A DMA is one DRAM request for every distinct request-sized block its
elements touch. A request is 32 bytes on every shipped config (the log's `[Config/DRAM]` line
states it), so a 64 x 64 x 4-byte data tile is 512 requests. A core's DMA engine sends one
DMA at a time, in the order they issued, at `icnt_injection_ports_per_core` requests per cycle. A
load counts as finished when its last request is sent, and its wait waits for its last response and
`dma_load_ready_cycles` after it. A store is finished when its last request is
sent; the end of the run (or a `DEVICE_SYNC`) still waits for DRAM to answer and for
`dma_store_ready_cycles` after its requests. Each response of a load counts on its semaphore
`dma_load_ready_cycles` after it arrives.
The engine holds each DMA `dma_load_latency_cycles` (a load) or `dma_store_latency_cycles` (a
store) before its first request, so the DMAs pay it one after another.
`dma_load_ready_cycles` does not hold the engine: it goes on to the next DMA, so loads in flight
together wait theirs at the same time.

## Computes

A compute blocks its work-item until it finishes, so the gemm example's accumulate steps run one
after another because they are called one after another; the buffers order nothing. `.reads` and
`.writes` are for the check that no buffer a load fills is read before its full wait, and say what a
compute uses: one buffer in both updates it in place.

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

- a read (a compute or a store) of a buffer a load fills, before a full wait on that load's
  semaphore after the load;
- a **partial wait** (fewer bytes than the full wait) on a semaphore whose loads fill more than one
  buffer; a read of that buffer after only partial waits is refused too;
- a wait for more bytes than the loads before it add and no wait consumed (the wait holds the
  work-item's next load, so no more come), a wait for 0 bytes or fewer, and a `consume` outside 0
  to `bytes`;
- a work-item that ends with bytes on a semaphore it waited at least once.

A semaphore that is never waited is not refused: its loads run, and a `[warning]` line says so
once per TOG and semaphore id.

## Sends

A send moves bytes from one core's scratchpad to the scratchpads of other cores of the partition,
named by core number: 0 to `togsim_cores(ctx) - 1`, the partition's cores in order. Each core has
its own semaphores, **core semaphores**, separate from the semaphores of its work-items: a byte
counter per id, at 0 when the kernel starts, that the sends to that core add to and the recvs on
that core take from. They belong to the kernel: another kernel's core semaphore of the same id is
another counter.

`togsim_dispatch_on(ctx, core, fn, iv, n_iv, key, spad)` is `togsim_dispatch` on the given core
instead of the next one.

`togsim_send(ctx, dst_cores, n_dst, bytes, buf, core_sem, sem)` (`SEND` in the log) reads `bytes`
from buffer `buf` and sends them to every core of `dst_cores`. It issues like a load: it goes into
the core's DMA queue in call order and does not hold the work-item. Its data leaves as
`dram_req_size`-byte packets; one packet goes to all its destinations at once: on booksim the
routers replicate a single-flit packet along the routes to them, and a packet longer than a
flit, or any packet on the simple interconnect, is sent once per destination. Each packet adds its
bytes to core semaphore `core_sem` of each destination as it arrives. With `buf` -1 the send is a
**signal**: it reads no buffer, and one control-size packet adds `bytes` to `core_sem`. Each
destination returns one acknowledgement per send, once all `bytes` of it have arrived there, and
that acknowledgement adds `bytes` to the sender's semaphore `sem`, so `sem` gets `bytes x n_dst`,
`bytes` at a time; the waits on `sem` follow [Waits](#waits). Sends are not ordered: two sends to
one core may arrive in either order, and `buf` may be written again only after a wait on `sem`.

`togsim_recv(ctx, core_sem, bytes, consume, into_bufs, n_into)` (`MEMORY_BAR` in the log) holds
the work-item's next instruction until core semaphore `core_sem` of the core it runs on counts
`bytes`, then takes `consume` from it. `into_bufs` are the buffers the sends fill: the work-item
reads them only after this recv.

TOGSim refuses, while the TOG is loaded:

- a send of fewer than 1 byte, to no core, to a core twice or to a core outside the partition;
- a recv for fewer than 1 byte or with a `consume` outside 0 to `bytes`;
- two work-items of a kernel that recv one core semaphore of one core;
- a recv that waits for more than the kernel sends to its core semaphore, less what the recvs
  before it consume;
- a core semaphore whose recvs do not consume every byte the kernel sends to it;
- a read of an `into_bufs` buffer before the work-item's recv that names it;
- a kernel that sends or recvs and does not state its [inflight](#buffers-and-the-scratchpad).

## Buffers and the scratchpad

Buffer ids name what a call fills, drains, reads or writes; TOGSim uses them only to refuse a read
of a loaded buffer before its full wait, and a partial wait on a semaphore of more than one buffer. A buffer has no size, and it orders nothing: call order does.

- **Buffer ids are local to a work-item.** The same id in two work-items is two unrelated
  buffers: no instruction waits for an instruction of another work-item.
- **A dispatch states its work-item's spad.** `.spad` is the most bytes per lane the work-item
  holds in the scratchpad at once, whatever it holds: the compiler's measure of it (its ELF's
  `.spad` section), not something TOGSim infers from the DMAs. It is printed on the work-item's
  `TILE_SCHEDULED` line.
- The machine's `vpu_spad_size_kb_per_lane` is the spad of one lane. A dispatch whose `.spad` is
  more, or negative, is [refused](#what-gets-a-run-refused) while the TOG is loaded, before
  anything is simulated. Without the key the spad is unlimited.
- **A kernel may state its inflight**, how many of its work-items one core holds at once:
  `togsim_inflight(ctx, n)` in `togsim_kernel` before its first dispatch (`inflight(k, n)` in
  togsim.hpp). A call after a dispatch, a second call and an `n` below 1 are
  [refused](#what-gets-a-run-refused) while the TOG is loaded, and so is an `n` whose `n x .spad`
  is more than a lane's spad. A kernel that does not call it, and neither sends nor recvs, keeps the
  rule of before: two, or one when twice the `.spad` does not fit a lane.
- A work-item enters a core while fewer than its inflight are in flight there and its `.spad`
  fits beside the `.spad` of those; it takes it when it enters and gives it back when it ends
  (`max_dispatch` on the `TILE_SCHEDULED` line is the inflight). No instruction waits for spad.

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
| `programs.bin` | `u32 magic 0x50415354` (`TSAP`), `u32 version` (`TOGSIM_VERSION`, 0x20000), `u64 n`, then `n` `u64` keys, ascending: the programs that ran. |
| `attr_<key>_<id>.bin` | `u32 magic 0x41525354` (`TSRA`), `u32 version` (`TOGSIM_VERSION`, 0x20000), `i32 id`, `i32 rank`, `u64 key`, `i64 extents[rank]`, then `i64 values[product of extents]`, row-major. `<key>` and `<id>` are decimal, with no sign and no leading zero. |

A record of extent 0 is present and holds no value: 0 trips is not a missing record. A record no
body reads is allowed (a branch the functional run did not take is not taken in the TOG either).
`programs.bin` is what tells a program that recorded nothing, which is allowed, from one that did
not run.

A gather or scatter is a DMA with `Desc.offsets`: its record holds each tile element's position
([the formula](tog-api.md#where-a-dma-element-is)), and togsim.hpp passes `togsim_dma` every stride 0,
the tile's corner of the record's row `at` as `element_offsets`, row-major over `dims`, and
`offsets.index` as `index_buf`.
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
| E4 | `<file>: not a runtime attribute file`, `<file> was recorded at version 1.1.0, TOGSim is version 2.0.0` | Another magic or a file shorter than its header; or a version TOGSim does not accept ([the rule](compatibility.md#version-numbers)), here a file recorded at 1.x: record it again. |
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
without records are all accepted. The raw C ABI has four more, which togsim.hpp cannot make: `an
attribute read outside a work-item`, `work-item <n> (key <k>) reads attribute <i>, which the TOG
does not declare`, `work-item <n> (key <k>) gives a DMA <n> element offsets for <m> elements` and
`work-item <n> (key <k>) gives a DMA index buffer <b> and no element offsets`. A load whose index is
its own buffer, which togsim.hpp passes on, is refused with `work-item <n> (key <k>) gives a load
index buffer <b>, the buffer it fills`.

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
`Core [0] : Vpu utilization(%): 4.03, active_cycles: 250, idle_cycles: 5956` is 2 x 50 + 150 busy
cycles of 6206. A unit that comes out above 100% ends the run with an error.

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
| `[TOGSim] TOG <so>: work-item 0 (key 0) states 1048577 bytes per lane of spad, and a lane's spad holds 1048576 (vpu_spad_size_kb_per_lane: 1024)` | 1 | A dispatch's `.spad` is more than [a lane's spad](#buffers-and-the-scratchpad). | State what the work-item holds, or raise `vpu_spad_size_kb_per_lane`. |
| `[TOGSim] read before its wait: work-item 0 (key 0) reads buffer 1, which a load on sem 1 fills, before a full wait on sem 1` | 1 | A compute or a store reads a buffer a load fills before a full wait on that load's semaphore, or a gather or scatter reads its index buffer before one. | Wait for it first. |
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
checks, the inflight checks and a DMA with a dim of 0 or less:

| Message contains | Cause |
|---|---|
| `togsim: refusing TOG <so>: it was built against version 1.1.0, TOGSim is version 2.0.0; rebuild the TOG` | The TOG's `togsim_abi_version` is a version TOGSim does not accept (another MAJOR, or a newer MINOR), or (`... built against TOG ABI 16 ...`) an integer ABI of before 1.0.0: it was compiled against another version of the header. |
| `[TOGSim] read before its wait: work-item <n> (key <k>) reads buffer <b>, which a load on sem <s> fills, before a full wait on sem <s> (it has only a partial wait since)` | A read after a partial wait on that load's semaphore and no full wait. |
| `[TOGSim] wait never reached: work-item <n> (key <k>) sem <s> waits for <b> bytes, and the loads before it add <h> that no wait consumed` | The wait asks for more than its semaphore can count: it would hold its work-item forever. |
| `[TOGSim] wait out of range: work-item <n> (key <k>) sem <s> waits for <b> bytes and consumes <c>: ...` | A wait for 0 bytes or fewer, or a `consume` below 0 or above `bytes`. |
| `[TOGSim] partial wait on a semaphore of several buffers: work-item <n> (key <k>) sem <s> is waited for less than its loads add, and they fill buffers <b>, ...` | A partial wait on a semaphore whose loads fill more than one buffer. |
| `[TOGSim] semaphore not 0 at the end: work-item <n> (key <k>) sem <s> holds <b> bytes its waits did not consume when the work-item ends` | A semaphore the work-item waited holds bytes when it returns: a load after its last wait, or a wait that consumed less than it waited for. |
| `togsim: refusing TOG <so>: it states no runtime attribute table (togsim_runtime_attribute_count / togsim_runtime_attribute_rank)` | A raw-ABI TOG that does not define the attribute table (togsim.hpp always does). |
| `[TOGSim] TOG <so>: work-item 0 (key 0) computes tile id 0 with compute_type 1: only 0 is accepted (1, 2 and 3 were the typed grouping, removed)` | A raw-ABI `togsim_compute` passes a `compute_type` other than 0 (togsim.hpp always passes 0). |
| `[TOGSim] TOG <so>: togsim_inflight after a dispatch: ...`, `[TOGSim] TOG <so>: a second togsim_inflight: ...`, `[TOGSim] TOG <so>: togsim_inflight <n>: a core holds at least 1 work-item` | A kernel states its [inflight](#buffers-and-the-scratchpad) after a dispatch, twice, or below 1. |
| `[TOGSim] TOG <so>: work-item <n> (key <k>) states inflight <i> and <s> bytes per lane of spad, and a lane's spad holds <b> (...)` | `<i>` work-items of `<s>` bytes per lane do not fit a lane's spad. |
| `[TOGSim] TOG <so>: work-item <n> (key <k>) sends <b> bytes to cores [...]: ...`, `... sends to core <c>, and the partition has cores 0 to <m>` | A send of fewer than 1 byte, to no core, to a core twice, or outside the partition ([Sends](#sends)). |
| `[TOGSim] TOG <so>: core sem <s> on core <c> is sent <b> bytes and its recvs consume <r>: ...`, `[TOGSim] TOG <so>: a recv on core <c> waits for <b> bytes of core sem <s>, ...` | The kernel's sends and recvs on a core semaphore do not match. |
| `[TOGSim] TOG <so>: work-items <a> and <b> both recv core sem <s> on core <c>: ...` | Two work-items recv one core semaphore of one core. |
| `[TOGSim] TOG <so>: work-item <n> (key <k>) reads buffer <b> before the recv that fills it` | A read of a recv's `.into` buffer before the recv. |
| `[TOGSim] TOG <so>: work-item <n> (key <k>) sends or recvs and its kernel states no inflight` | A kernel that sends or recvs states its inflight. |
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
