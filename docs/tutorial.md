# Write your first TOG

Each step below is a directory under `examples/` with a TOG source, the files it needs and
`expected.txt`, the output of `examples/run.sh <name>`. Build the simulator first
([Quick start](../README.md#quick-start)). Every run uses
`configs/tpuv6e.yml`, called **tpuv6e** in these pages.

The tests run every example against its `expected.txt` and check that each line quoted in a fenced
block here is still in those files; numbers in tables and prose were copied by hand.

## The model

Three things nest:

```
kernel       one TOG; its entry runs once
  work-item  one dispatch: a body function and its arguments, bound to one core
    instruction  one call in the body: load, store, compute or wait (reading an attribute is none)
```

**What a core can do at once.** The simulator enforces each of these limits:

| Resource of one core | Limit |
|---|---|
| work-items in flight | the kernel's [inflight](tog-abi.md#buffers-and-the-scratchpad), refused when that many `.spad` do not fit a lane's scratchpad; for a kernel that states none, two, or one when twice the spad its dispatch states (`.spad`, bytes per lane) is more than a lane's scratchpad; a work-item enters only while its spad fits beside those in flight |
| instructions issued | one per cycle |
| DMA engine | one DMA at a time, in the order they issued; it sends `icnt_injection_ports_per_core` DRAM requests per cycle (32 on tpuv6e). A load's wait after its data (`dma_load_ready_cycles`) and a store's after its requests (`dma_store_ready_cycles`) do not occupy it. |
| compute | one at a time, for the cycles the cycle table gives it |
| scratchpad (spad) | `vpu_spad_size_kb_per_lane`; a dispatch whose `.spad` is more is refused, and no instruction waits for spad |

All cores share one DRAM and one interconnect.

**What orders the instructions.** Call order. A work-item's instructions issue one at a time, in
the order its body calls them:

- a compute blocks the work-item until it finishes;
- a wait blocks the work-item until its semaphore counts the bytes it waits for: by default every
  byte loaded on it, so until the data of its loads has arrived;
- loads and stores are asynchronous: each issues and the work-item goes on, and a load's data is
  read only after a full wait on its semaphore (TOGSim refuses a read before it);
- the work-items in flight on a core take turns at its issue slot and share its one compute
  unit: while one is blocked, the others' instructions issue.

The hello example of step 1 and the gemm example of step 4, as programs (`|` marks where the
work-item is blocked):

```
hello:   load A, wait | compute | store

gemm:    load A, wait | load B, wait | compute (tile_id 0) |
         load A, wait | load B, wait | compute (tile_id 0) |
         compute (tile_id 1) | store
```

Six terms carry the rest of these pages; the [glossary](glossary.md#glossary) has the others.

| Term | Meaning |
|---|---|
| TOG | A shared object (`tog.so`) whose calls are one kernel's DMAs, computes and barriers. |
| work-item | One `dispatch`: the unit of parallelism. The log calls it a tile: `TILE_SCHEDULED`, `tile=N`. |
| DMA, data tile | A DMA is a transfer between DRAM and a core's scratchpad: a load (`MOVIN` in the log) or a store (`MOVOUT`). The block of a tensor it moves is a data tile. |
| buffer | A small integer id that DMAs fill and drain and computes read and write. It orders nothing (call order does) and has no size; the dispatch states the work-item's spad. |
| compute tile, `tile_id` | A kind of compute: a row of the cycle table. Many `compute` calls can name the same one. |
| cycle table, unit table | Per `tile_id`: how many cycles the compute takes, and what each hardware unit did during it. You supply both. |

## 1. Load, compute, store

`examples/hello/hello_tog.cpp` is a complete TOG:

```cpp
#include "togsim.hpp"
using namespace togsim;

struct Hello : Tog<Hello> {
  static constexpr Buf IN{.id = 1}, OUT{.id = 2};
  static constexpr std::array buffers{IN, OUT};
  static constexpr int64_t SPAD = per_lane(2 * f32(64, 64), 128);
  static constexpr Node STEP{.id = 0, .count = 1};
  static constexpr Desc SRC{.ptr = 0, .type = f32, .offset = 0, .dims = {64, 64}, .strides = {64, 1}};
  static constexpr Desc DST{.ptr = 1, .type = f32, .offset = 0, .dims = {64, 64}, .strides = {64, 1}};

  void entry(Kernel& k) const { dispatch<&Hello::body>(k, {.spad = SPAD}); }

  void body(Item& w) const {
    Semaphore ready = semaphore(w);
    load(w, {.src = SRC, .dst = IN, .sem = ready});
    wait(w, {.sem = ready});
    compute(w, {.node = STEP, .reads = {IN}, .writes = {OUT}});
    store(w, {.src = OUT, .dst = DST});
  }
};
```

Read it from the top down:

- **`buffers`** lists every buffer id a call names: 1 and 2.
- **`SPAD`** is what the dispatch states as `.spad`: the most bytes per lane the work-item holds
  in the scratchpad at once, here IN and OUT, 2 x 16384 bytes over tpuv6e's 128 lanes, 256.
- **`STEP`** is compute node 0 of 1. A compute takes row `id + count * variant` of the cycle
  table; with the default variant 0, row 0.
- **`SRC`, `DST`** are DMA descriptors: tensor argument `ptr` (its line of `tog_tensor_bytes.txt`),
  64 x 64 `f32` elements from element 0, rows 64 apart: one contiguous block.
- **`entry`** runs once and dispatches the one work-item, **`body`**, with its `.spad`: four instructions, a load
  into buffer 1 that adds its bytes to the semaphore `ready`, a wait for them, a compute from 1 into 2, a store of
  2. A load does not hold the work-item; its wait does, until the data has arrived.

[The TOGSim API](tog-api.md#togsim-api-200) lists every call and field.

Three small files stand beside the source:

| File | Contents | Meaning |
|---|---|---|
| `tog_tensor_bytes.txt` | `16384`<br>`16384` | The TOG has two tensor arguments of 16384 bytes each. |
| `tog_tile_cycles.tsv` | `600<TAB>0` | Compute tile 0 takes 600 cycles. |
| `tog_unit_table.tsv` | `0<TAB>TPUV6E_MXU.rows<TAB>rows<TAB>1<TAB>128`<br>`0<TAB>Vpu<TAB>cycles<TAB>1<TAB>100` | During one run of compute tile 0 the `TPUV6E_MXU.rows` unit, the systolic array, took in 128 rows at 1 row per cycle, and the `Vpu` unit was busy for 100 cycles. |

`tog_tensor_bytes.txt` must be in the directory of `tog.so` under that name. The two tables are named on
the command line: `--cycle_table` is always required, `--unit_table` is optional on every config.

```bash
examples/run.sh hello
```

The script echoes each command after `+`. Its first run is the Quick start's run with
`--log_level trace`, filtered to the instructions (the dots are cuts made here):

```text
== hello
+ g++ -std=c++20 -shared -fPIC -O1 -Iinclude examples/hello/hello_tog.cpp -o examples/hello/tog.so
+ build/bin/Simulator --config configs/tpuv6e.yml --tog_so examples/hello/tog.so --cycle_table examples/hello/tog_tile_cycles.tsv --unit_table examples/hello/tog_unit_table.tsv --log_level trace
[trace] [0][Core 0][TILE_SCHEDULED ] spad=256 max_dispatch=2
[trace] [1][Core 0][INST_ISSUED    ][INST_ID=0] MOVIN (addr_name=tag0 dram=0x0000000000000000 rank=2 size=[64,64] stride=[64,1] elem_bits=32 ...
[trace] [44][Core 0][ASYNC_DMA_ISSUE][INST_ID=0] MOVIN (subgraph_id=0 addr_name=tag0 ...
[trace] [45][Core 0][INST_ISSUED    ][INST_ID=1] MEMORY_BAR (addr_name=tag0 ...
[trace] [1010][Core 0][DRAM_RESP_DONE ][INST_ID=0] MOVIN (subgraph_id=0 addr_name=tag0 ...
[trace] [1011][Core 0][INST_FINISHED  ][INST_ID=1] MEMORY_BAR (addr_name=tag0 ...
[trace] [1011][Core 0][INST_ISSUED    ][INST_ID=2] COMP (compute_cycle=600 overlapping_cycle=0 tile=0)
[trace] [1611][Core 0][INST_FINISHED  ][INST_ID=2] COMP (compute_cycle=600 overlapping_cycle=0 tile=0)
[trace] [1611][Core 0][INST_ISSUED    ][INST_ID=3] MOVOUT (addr_name=tag1 dram=0x0000000000004000 rank=2 elem_bits=32 ...
[trace] [1651][Core 0][INST_FINISHED  ][INST_ID=3] MOVOUT (addr_name=tag1 tile=0)
[info] Total execution cycles: 2435
```

Each trace line is `[cycle][Core c][TAG][INST_ID=n] OPCODE (fields)`:

| Cycle | Line | What happened |
|---|---|---|
| 0 | `TILE_SCHEDULED spad=256` | The work-item was handed to core 0, with the 256 bytes per lane its dispatch states. `max_dispatch=2`: twice that fits a lane's 1024 KB, so this core keeps two work-items in flight. |
| 1 | `INST_ISSUED` `MOVIN` | The load starts. The DMA engine holds it 27 cycles (`dma_load_latency_cycles: 27` on tpuv6e), then sends 16384 bytes as 512 DRAM requests of 32 bytes. |
| 44 | `ASYNC_DMA_ISSUE` `MOVIN` | The load has sent its requests and is done; the DMA engine is free. |
| 45 | `INST_ISSUED` `MEMORY_BAR` | The wait issues and holds the work-item. |
| 1010 | `DRAM_RESP_DONE` `MOVIN` | The load's data is in, 842 cycles after its last response arrived (`dma_load_ready_cycles: 842` on tpuv6e). |
| 1011 | `INST_FINISHED` `MEMORY_BAR`, `INST_ISSUED` `COMP` `compute_cycle=600` | The wait finishes and the compute starts in the same cycle, with the 600 cycles of the cycle table. |
| 1611 | `INST_FINISHED` `COMP`, `INST_ISSUED` `MOVOUT` `dram=0x...4000` | The compute finishes, 1011 + 600, and the store starts in the same cycle. Tensor 1 sits at 0x4000, after the 16384 bytes of tensor 0. |
| 1651 | `INST_FINISHED` `MOVOUT` | The last write request was sent: the DMA engine held the store 24 cycles (`dma_store_latency_cycles: 24` on tpuv6e), then sent 512 requests at 32 per cycle. |
| 2435 | `Total execution cycles` | The simulation ends 784 cycles after the store's last request (`dma_store_ready_cycles: 784` on tpuv6e). |

In a trace line `tile=0` is the index of the work-item, not a `tile_id`
([all fields](output-lines.md#trace-lines)). The script's later runs print one instruction's
events, the final statistics ([Reading the output](running.md#reading-the-output)) and a whole log on a
machine without a unit table.

**A kernel of your own.** Copy the example and create the three files. The unit table must be
tab-separated, so `printf` is safer than an editor that turns tabs into spaces:

```bash
mkdir -p my_kernel
cp examples/hello/hello_tog.cpp my_kernel/my_tog.cpp
printf '16384\n16384\n' > my_kernel/tog_tensor_bytes.txt
printf '600\t0\n' > my_kernel/tog_tile_cycles.tsv
printf '0\tTPUV6E_MXU.rows\trows\t1\t128\n0\tVpu\tcycles\t1\t100\n' > my_kernel/tog_unit_table.tsv
g++ -std=c++20 -shared -fPIC -O1 -Iinclude my_kernel/my_tog.cpp -o my_kernel/tog.so
build/bin/Simulator --config configs/tpuv6e.yml \
  --tog_so my_kernel/tog.so --cycle_table my_kernel/tog_tile_cycles.tsv \
  --unit_table my_kernel/tog_unit_table.tsv | tail -n 1
```

```text
[2026-10-12 14:29:13.020] [info] Total execution cycles: 2435
```

Change the 600 in `tog_tile_cycles.tsv` to 1000 and the total becomes 2835.

## 2. Loads and a wait

A load adds its bytes to a semaphore as its data arrives and finishes once its last request is
sent; it does not hold the work-item. A `wait` on the semaphore holds the work-item until the
semaphore counts the bytes it waits for, by default every byte of the loads on it (on tpuv6e, 842
cycles after the last response); the load's readers come after it. Hello waits for its one load right after it; a TOG can also put several
loads in flight and wait for them together.

`examples/async_barrier/async_barrier_tog.cpp` loads two operands under one wait:

```cpp
    Semaphore ab = semaphore(w);
    load(w, {.src = LHS, .dst = A, .sem = ab});
#if defined(WAIT_EACH)
    wait(w, {.sem = ab});
#endif
    load(w, {.src = RHS, .dst = B, .sem = ab});
    wait(w, {.sem = ab});
```

In the log the `wait` is a barrier, `MEMORY_BAR`; the compute after it, which reads buffers 1 and
2, issues once the barrier has finished.

```bash
examples/run.sh async_barrier
```

The first run of four (the dots are cuts made here):

```text
[trace] [1][Core 0][INST_ISSUED    ][INST_ID=0] MOVIN (addr_name=tag0 dram=0x0000000000000000 rank=2 size=[64,64] stride=[64,1] elem_bits=32 ...
[trace] [2][Core 0][INST_ISSUED    ][INST_ID=1] MOVIN (addr_name=tag1 dram=0x0000000000004000 rank=2 size=[64,64] stride=[64,1] elem_bits=32 ...
[trace] [44][Core 0][ASYNC_DMA_ISSUE][INST_ID=0] MOVIN (subgraph_id=0 addr_name=tag0 ...
[trace] [87][Core 0][ASYNC_DMA_ISSUE][INST_ID=1] MOVIN (subgraph_id=0 addr_name=tag1 ...
[trace] [88][Core 0][INST_ISSUED    ][INST_ID=2] MEMORY_BAR (addr_name=tag0 ...
[trace] [1010][Core 0][DRAM_RESP_DONE ][INST_ID=0] MOVIN (subgraph_id=0 addr_name=tag0 ...
[trace] [1052][Core 0][DRAM_RESP_DONE ][INST_ID=1] MOVIN (subgraph_id=0 addr_name=tag1 ...
[trace] [1053][Core 0][INST_FINISHED  ][INST_ID=2] MEMORY_BAR (addr_name=tag0 ...
[trace] [1053][Core 0][INST_ISSUED    ][INST_ID=3] COMP (compute_cycle=600 overlapping_cycle=0 tile=0)
[trace] [1653][Core 0][INST_FINISHED  ][INST_ID=3] COMP (compute_cycle=600 overlapping_cycle=0 tile=0)
...
[info] Total execution cycles: 2477
```

The DMA engine holds each load 27 cycles before its requests, one load after the other, so the
loads have sent their requests at cycles 44 and 87 (`ASYNC_DMA_ISSUE`), and the barrier is
issued at 88. Each load then completes 842 cycles after its last data. That wait does not hold the
engine, so the two loads wait theirs at the same time: `DRAM_RESP_DONE` at 1010 and 1052, 42
cycles apart, not 842. The barrier finishes at 1053, one cycle after the second load completes,
and the compute starts in the same cycle.

**One wait or one per load.** The other three runs rebuild the TOG with `-DWAIT_EACH` (a wait
right after each load, so B is not requested before A has arrived) and with `-DTWO_STEPS` (a first
compute that reads only operand A):

| TOG | One wait for both loads | A wait after each load |
|---|---|---|
| one compute reads both operands | 2477 | 3444 |
| `-DTWO_STEPS`: a first compute reads only A | 3077, first compute at 1053 | 4044, first compute at 2020 |

A wait holds the next call of its work-item until the data of all its loads has arrived: with a
wait after each load, the second load issues only once the first one's data is in, and the two
842-cycle ready latencies no longer overlap.

## 3. Many work-items, on one core, two and four

A real kernel is a loop over data tiles. `examples/tiles/tiles_tog.cpp` dispatches one work-item
per cell of an M x N grid, in ordinary C++ loops:

```cpp
  void entry(Kernel& k) const {
    const auto [M, N] = shape<2>(k, {.kernel = "tiles", .names = "M N", .example = {1, 1}});
    for (int64_t m = 0; m < M; m++)
      for (int64_t n = 0; n < N; n++) dispatch<&Tiles::body>(k, {.spad = SPAD, .args = Cell{.m = m, .n = n, .N = N}});
  }
```

Three things are new:

- **Shape arguments.** `shape<2>` reads the two integers of `tog_shape_args.txt`, a file beside
  `tog.so`. Here it contains `2 4`, so the kernel dispatches eight work-items. The same `tog.so`
  serves another grid when the file changes. Without the file the shape is `.example`.
- **Arguments.** `dispatch` copies the `Cell` (`int64_t` fields, its `.args`) for the body: the only way a body
  knows which work-item it is, here to find its data tile's offset. An offset or a trip count that
  depends on the kernel's data, not on its grid, is not an argument: the functional run records it
  as a [runtime attribute](tog-api.md#runtime-attributes), which the body reads.
- **Cores.** This TOG names no core: TOGSim binds work-items to cores round-robin, in dispatch
  order. `dispatch<F>(k, core, {...})` names one ([Sends](tog-abi.md#sends)).

All eight work-items run compute tile 0, so the cycle table still has one row. They also all use
buffer ids 1 and 2: buffer ids are local to a work-item, so these are sixteen separate buffers.

```bash
examples/run.sh tiles
```

The script runs the kernel on tpuv6e as shipped, which has one core, and on copies of it with
one key changed. The first three:

| Machine | `Total execution cycles` | What the trace shows |
|---|---|---|
| tpuv6e (`num_cores: 1`) | 8187 | Computes are issued at 1011, 1611, 2663, ...: one at a time, each after its work-item's load. |
| `num_cores: 2` | 4815 | Work-items 0, 2, 4, 6 are on core 0 and 1, 3, 5, 7 on core 1. The first computes start at 1011 and 1016. |
| `num_cores: 4` | 3080 | Two work-items per core. The first computes start at 1040 to 1056. |

The run with `num_cores: 2`, where `tile=N` is the work-item's index in dispatch order:

```text
[trace] [0][Core 0][TILE_SCHEDULED ] spad=256 max_dispatch=2
[trace] [0][Core 1][TILE_SCHEDULED ] spad=256 max_dispatch=2
[trace] [1][Core 0][TILE_SCHEDULED ] spad=256 max_dispatch=2
[trace] [1][Core 1][TILE_SCHEDULED ] spad=256 max_dispatch=2
[trace] [1011][Core 0][INST_ISSUED    ][INST_ID=2] COMP (compute_cycle=600 overlapping_cycle=0 tile=0)
[trace] [1016][Core 1][INST_ISSUED    ][INST_ID=6] COMP (compute_cycle=600 overlapping_cycle=0 tile=1)
[trace] [1611][Core 0][INST_ISSUED    ][INST_ID=10] COMP (compute_cycle=600 overlapping_cycle=0 tile=2)
[trace] [1616][Core 1][INST_ISSUED    ][INST_ID=14] COMP (compute_cycle=600 overlapping_cycle=0 tile=3)
...
[info] Total execution cycles: 4815
```

Two things to take from these runs:

- **More cores are not proportionally faster.** Two cores take 4815 cycles and four take 3080,
  against 8187 for one. All cores load through the same DRAM and interconnect: on four
  cores the first computes start at 1040 to 1056, against 1011 on one core.
- **Do not rely on the order of work-items.** On two cores the computes run in the order
  `tile=` 0, 1, 2, 3, 5, 4, 7, 6. A work-item's instructions run in its call order; nothing
  orders instructions across work-items.

The script's last run halves the DRAM channels;
[Machine configuration](machine.md#changing-the-machine) reads them.

## 4. Two kinds of compute and unit rows

`examples/gemm/gemm_tog.cpp` is one work-item of a matrix multiply C = A x B, in K = 2 steps:

```cpp
    for (int64_t k = 0; k < K; k++) {
      load(w, {.src = {.ptr = 0, .type = f32, .offset = k * T, .dims = {T, T}, .strides = {K * T, 1}}, .dst = A,
               .sem = ready});
      wait(w, {.sem = ready});
      load(w, {.src = {.ptr = 1, .type = f32, .offset = k * T * T, .dims = {T, T}, .strides = {T, 1}}, .dst = B,
               .sem = ready});
      wait(w, {.sem = ready});
      compute(w, {.node = MAC, .reads = {A, B, ACC}, .writes = {ACC}});
    }
    compute(w, {.node = EPILOGUE, .reads = {ACC}, .writes = {OUT}});
    store(w, {.src = OUT, .dst = {.ptr = 2, .type = f32, .offset = 0, .dims = {T, T}, .strides = {T, 1}}});
```

**Two kinds of compute and an accumulator.** Each step loads a data tile of A and one of B and
runs compute tile 0, a multiply-accumulate (`MAC`, node 0 of 2). That compute lists `ACC`, buffer 3,
in both `.reads` and `.writes`: it updates the buffer in place. The compute blocks the
work-item, so the next step's loads issue once it has finished. A last compute, `EPILOGUE`, compute
tile 1, turns the accumulator into the output buffer 4, which is stored. The loads here take data tiles
out of larger tensors: A is 64 x 128 elements, so a data tile of A has `strides = {128, 1}` and
step `k` starts at element offset `k * 64`.

Two `tile_id`s mean two rows in the cycle table and rows for both in the unit table:

| File | Contents |
|---|---|
| `tog_tile_cycles.tsv` | `600<TAB>0`<br>`150<TAB>0` |
| `tog_unit_table.tsv` | `0<TAB>TPUV6E_MXU.rows<TAB>rows<TAB>1<TAB>512`<br>`0<TAB>Vpu<TAB>cycles<TAB>1<TAB>50`<br>`1<TAB>Vpu<TAB>cycles<TAB>1<TAB>150` |

**Unit rows.** A row says what one hardware unit did during one run of a compute tile: here
compute tile 0 pushes 512 rows through the unit named `TPUV6E_MXU.rows`, the systolic array, at one
row per cycle, and `Vpu`, the vector unit, is busy for 50 cycles. The rows feed the utilization
lines and are checked against the tile's cycles ([the unit table](tog-abi.md#the-unit-table)); they
do not change how long a compute takes, which is the cycle table's.

```bash
examples/run.sh gemm
```

The script runs it with that table, with `tog_units_128_rows.tsv` (128 rows of the array) and with
no unit table. Every run takes 6206 cycles, each compute its table cycles:

```text
[trace] [2006][Core 0][INST_ISSUED    ][INST_ID=4] COMP (compute_cycle=600 overlapping_cycle=0 tile=0)
[trace] [4632][Core 0][INST_ISSUED    ][INST_ID=9] COMP (compute_cycle=600 overlapping_cycle=0 tile=0)
[trace] [5232][Core 0][INST_ISSUED    ][INST_ID=10] COMP (compute_cycle=150 overlapping_cycle=0 tile=0)
[info] Core [0] : TPUV6E_MXU.rows utilization(%): 16.50, active_cycles: 1024, idle_cycles: 5182
[info] Core [0] : Vpu utilization(%): 4.03, active_cycles: 250, idle_cycles: 5956
[info] Total execution cycles: 6206
```

All three lines say `tile=0`, the third too although it runs `tile_id` 1: `tile=N` in the log is
the work-item, and this TOG has one. Tell computes apart by `compute_cycle`. The array unit was
busy 2 x 512 cycles; with the 128-row table it is 2 x 128, and without a unit table the one unit
line is `Vector unit`.

## 5. Several kernels: session mode

`--models_list <file>` runs a command stream instead of one TOG. Each `LAUNCH_KERNEL` line
names the `tog.so` of a kernel, and TOGSim reads the kernel's other files from the same directory
under fixed names: `tog_tensor_bytes.txt`, `tog_tile_cycles.tsv` and `tog_unit_table.tsv`. `examples/session/`
has two kernel directories, `k0/` and `k1/`, both built from the hello TOG but with different
tables. `examples/session/commands.txt`:

```text
# command_type,kernel_id,device_index,stream_index,tog_path,attribute_path,timestamp
LAUNCH_KERNEL,0,0,0,examples/session/k0/tog.so,-,0
DEVICE_SYNC,0,0,0,-,-,0
LAUNCH_KERNEL,1,0,0,examples/session/k1/tog.so,-,0
DEVICE_SYNC,0,0,0,-,-,0
```

A relative `tog_path` is relative to where you run the Simulator. `stream_index` is the partition
the kernel runs on. `DEVICE_SYNC` runs the simulation until everything launched so far is done.
`examples/session/commands_two_partitions.txt` sends kernel 1 to partition 1, with no
`DEVICE_SYNC` in between:

```text
# command_type,kernel_id,device_index,stream_index,tog_path,attribute_path,timestamp
LAUNCH_KERNEL,0,0,0,examples/session/k0/tog.so,-,0
LAUNCH_KERNEL,1,0,1,examples/session/k1/tog.so,-,0
DEVICE_SYNC,0,0,0,-,-,0
```

```bash
examples/run.sh session
```

```text
+ build/bin/Simulator --config configs/tpuv6e.yml --models_list examples/session/commands.txt --log_level trace
[info] [Scheduler 0] Enqueued kernel_id: 0, tog_path: examples/session/k0/tog.so, operation: kernel, request_time_cycles: 0
[trace] [1011][Core 0][INST_ISSUED    ][INST_ID=2] COMP (compute_cycle=600 overlapping_cycle=0 tile=0)
[info] [Scheduler 0] Enqueued kernel_id: 1, tog_path: examples/session/k1/tog.so, operation: kernel, request_time_cycles: 0
[trace] [3444][Core 0][INST_ISSUED    ][INST_ID=6] COMP (compute_cycle=900 overlapping_cycle=0 tile=0)
[info] Total execution cycles: 5168
# examples/session/two_partitions.gen.yml: configs/tpuv6e.yml with num_cores: 2, num_partition: 2, partition: {core_0: 0, core_1: 1}
+ build/bin/Simulator --config examples/session/two_partitions.gen.yml --models_list examples/session/commands_two_partitions.txt --log_level trace
[info] [Scheduler 0] Enqueued kernel_id: 0, tog_path: examples/session/k0/tog.so, operation: kernel, request_time_cycles: 0
[info] [Scheduler 1] Enqueued kernel_id: 1, tog_path: examples/session/k1/tog.so, operation: kernel, request_time_cycles: 0
[trace] [1014][Core 0][INST_ISSUED    ][INST_ID=2] COMP (compute_cycle=600 overlapping_cycle=0 tile=0)
[trace] [1016][Core 1][INST_ISSUED    ][INST_ID=6] COMP (compute_cycle=900 overlapping_cycle=0 tile=0)
[info] Total execution cycles: 2740
```

- **First run, one partition**, on tpuv6e. Kernel 1 starts after kernel 0 is done, and each
  kernel's compute takes its own cycle table's cycles: 600 for `k0`, 900 for `k1`.
- **Second run, two partitions.** A copy of tpuv6e with two cores, one in each partition
  (`num_partition: 2` and its `partition` map), and the kernels run side by side: 2740 cycles, each
  compute as in the first run.

In a session the total is followed by one more line, `Wall-clock time for simulation`.

## 6. Mistakes: what TOGSim refuses, and what it does not

`examples/mistakes/` holds two valid TOGs that a `-D<NAME>` flag breaks one way each; the script
also feeds a valid TOG wrong inputs and wrong machines.

```bash
examples/run.sh mistakes
```

**Refused.** A refused run exits non-zero with a line that names the cause, before anything is
simulated. For example:

```text
+ g++ -std=c++20 -shared -fPIC -O1 -Iinclude -DTILE_PAST_TABLE examples/mistakes/refused_tog.cpp -o examples/mistakes/TILE_PAST_TABLE.so
+ build/bin/Simulator --config configs/tpuv6e.yml --tog_so examples/mistakes/TILE_PAST_TABLE.so --cycle_table examples/mistakes/tog_tile_cycles.tsv --unit_table examples/mistakes/tog_unit_table.tsv
[error] [TOGSim] TOG examples/mistakes/TILE_PAST_TABLE.so: work-item 0 (key 0) computes tile id 1, which the cycle table does not hold (it has 1 tile ids, 0 to 0)
exit 1
```

The script prints 15 refusals; the [refusal table](tog-abi.md#what-gets-a-run-refused) lists each with its
cause and its fix.

**Said, but not refused.** Two mistakes still run to the end with exit 0, and TOGSim names them in
one `[warning]` line while it loads the TOG. The valid TOG of `examples/mistakes/silent_tog.cpp`
takes 2435 cycles.

| Mistake | Total | What happens | The warning |
|---|---|---|---|
| `TENSOR_PAST_LIST`: a `.ptr` `tog_tensor_bytes.txt` has no line for | 2435 | The tensor is placed at address 0, on top of tensor 0: `dram=0x0000000000000000` on the store's trace line. | `its DMAs name arg_id 2, and tog_tensor_bytes.txt lists 2 tensor(s): those DMAs are addressed from base 0` |
| a unit table whose rows are all for `tile_id` 1, while the TOG computes `tile_id` 0 | 2435 | The compute adds nothing to any unit: `TPUV6E_MXU.rows utilization(%): 0.00`. | `the unit table has no rows for tile ids 0, which its computes name: those computes add nothing to the units` |

```text
+ build/bin/Simulator --config configs/tpuv6e.yml --tog_so examples/mistakes/TENSOR_PAST_LIST.so --cycle_table examples/mistakes/tog_tile_cycles.tsv --unit_table examples/mistakes/tog_unit_table.tsv --log_level trace
[warning] [TOGSim] TOG examples/mistakes/TENSOR_PAST_LIST.so: its DMAs name arg_id 2, and tog_tensor_bytes.txt lists 2 tensor(s): those DMAs are addressed from base 0
```

**Valid, with another meaning.** `CONSUMER_FIRST` calls the store before the compute that writes
its buffer: the store issues in its call order, at cycle 1011, before that compute, and nothing
names it.

```text
+ build/bin/Simulator --config configs/tpuv6e.yml --tog_so examples/mistakes/CONSUMER_FIRST.so --cycle_table examples/mistakes/tog_tile_cycles.tsv --unit_table examples/mistakes/tog_unit_table.tsv --log_level trace
[trace] [1][Core 0][INST_ISSUED    ][INST_ID=0] MOVIN (addr_name=tag0 dram=0x0000000000000000 rank=2 size=[64,64] stride=[64,1] elem_bits=32 indirect=false tag_id=[0x0000000000000000,0x0000000000000000])
[trace] [45][Core 0][INST_ISSUED    ][INST_ID=1] MEMORY_BAR (addr_name=tag0 tag_id=[0x0000000000000000,0x0000000000000000] tag_idx=[0] tag_stride=[1] tile=0)
[trace] [1011][Core 0][INST_ISSUED    ][INST_ID=2] MOVOUT (addr_name=tag1 dram=0x0000000000004000 rank=2 elem_bits=32 indirect=false tag=0x0000000000000000 stride=[64,1] size=[64,64] tag_idx=[0] tile=0)
[trace] [1012][Core 0][INST_ISSUED    ][INST_ID=3] COMP (compute_cycle=600 overlapping_cycle=0 tile=0)
[info] Core [0] : DMA active_cycles: 32, DMA idle_cycles: 1803, DRAM BW: 31.000 GB/s (1024 responses)
[info] Total execution cycles: 1835
```

So when you bring up a new TOG, read its log once at `--log_level trace`: check that it has no
`[warning]` line, that every compute is there with the cycles you expect, that each DMA has the
address and strides you meant, and that the instructions are called in the order the data flows.
