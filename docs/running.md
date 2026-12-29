# Running TOGSim and reading its output

## Running TOGSim

```text
build/bin/Simulator --config <yml> --tog_so <so> --cycle_table <tsv> [--unit_table <tsv>] [--attribute_path <dir>] [--result <json>] [--log_level <level>] [--dram_threads <n>]
build/bin/Simulator --config <yml> --models_list <file> [--result <json>] [--log_level <level>] [--dram_threads <n>]
```

| Flag | Meaning |
|---|---|
| `--config <yml>` | The machine config. Required. |
| `--tog_so <so>` | Simulate one TOG, as kernel 0 on partition 0. The path needs a `/` in it. |
| `--cycle_table <tsv>` | The cycle table of that TOG. Required. |
| `--unit_table <tsv>` | The unit table of that TOG. Optional: without it the one unit line is the built-in `Vector unit`. |
| `--attribute_path <dir>` | The [runtime attribute records](tog-abi.md#runtime-attributes) of that TOG. Required when the TOG declares attributes; refused with `--models_list`, where each `LAUNCH_KERNEL` names its own. |
| `--models_list <file>` | Simulate a command stream (a file or a FIFO) instead of one TOG. |
| `--result <json>` | Write the run's results to `<json>` when it ends: the values of the end-of-run lines, as data a program reads instead of the lines ([the file](output-lines.md#the-result-file)). A path that cannot be written is refused, exit 1. |
| `--log_level <level>` | `info` (the default), `debug` or `trace`. Any other value is treated as `info`. |
| `--dram_threads <n>` | Simulate the Ramulator2 DRAM channels on `<n>` threads ([below](#threads)). 2 by default (1 on one processor), or what `TOGSIM_DRAM_THREADS` states; anything but a count of 1 or more is refused, exit 1. |
| `--commands` | Print the commands a stream may hold, on one line, and exit: for a program that writes streams to ask what this build takes. |
| `--help`, `-h` | Print the options. |

If both `--tog_so` and `--models_list` are given, the TOG is simulated and the stream ignored.

**The command stream.** One command per line, seven comma-separated fields:
`command_type,kernel_id,device_index,stream_index,tog_path,attribute_path,timestamp`. Empty lines
and lines that start with `#` are skipped.

| Field | `LAUNCH_KERNEL` | `DEVICE_SYNC` |
|---|---|---|
| `kernel_id` | A number that labels the kernel in the log. | any number |
| `device_index` | Unused; appears in the log. | Unused; appears in the log. |
| `stream_index` | The partition the kernel runs on. | any number |
| `tog_path` | A path into the kernel's directory, such as `k0/tog.so`. Only its directory part is used, and it must have one: write `./tog.so`, not `tog.so`. | any text |
| `attribute_path` | The directory of the kernel's [runtime attribute records](tog-abi.md#runtime-attributes); `-` for none. Required when its TOG declares attributes. | any text |
| `timestamp` | The core cycle at which the kernel arrives; 0 means now. | any number |

`LAUNCH_KERNEL` loads `tog.so`, `tog_tile_cycles.tsv` and `tog_unit_table.tsv` from the kernel's directory;
the first two are required, and the third is read when it is there.
`LAUNCH_KERNEL_ASYNC` and `JOIN_KERNEL` run a kernel [beside others](#asynchronous-kernels).
`DEVICE_SYNC` simulates until all launched work is done. At the end of the file the simulation runs
to completion as well. The kernels' unit tables are joined into one: a later table may add units,
and a unit two tables name must agree. An empty table adds nothing, so a kernel without computes may
come first; `--unit_table` is refused in this mode. A line with another
field count or an unknown command is reported and skipped.

<a id="asynchronous-kernels"></a>**Asynchronous kernels.** The kernels of a stream run one after another. A kernel launched
asynchronously runs beside them, such as one that brings data into the scratchpad ahead of the kernel that uses it:

```
LAUNCH_KERNEL_ASYNC,7,0,0,k7/tog.so,-,0
LAUNCH_KERNEL,8,0,0,k8/tog.so,-,0
JOIN_KERNEL,7,0,0,-,-,0
LAUNCH_KERNEL,9,0,0,k9/tog.so,-,0
```

`LAUNCH_KERNEL_ASYNC` takes the fields of `LAUNCH_KERNEL`. Kernel 7 starts once what is queued ahead of it on its stream has
ended and its timestamp has come, and kernel 8 starts with it. `JOIN_KERNEL` names an asynchronous kernel by its
`kernel_id`: what is queued behind it waits until that kernel has ended, so kernel 9 starts after both. Several
asynchronous kernels may be under way at once. One without a `JOIN_KERNEL` holds only the next `DEVICE_SYNC`.

An asynchronous kernel shares its core with the kernel beside it: the DMA engine, DRAM, the turns to issue and the
scratchpad, which its work-items' `.spad` must fit beside the others'. Its work-items take no
[dispatch slot](machine.md). The DMA engine has two threads, thread 0 for the DMAs of the kernels `LAUNCH_KERNEL` launches
and thread 1 for those of the asynchronous ones. Each sends its DMAs one at a time, in the order they issued. Thread 0 goes
first: thread 1 sends only in the cycles in which thread 0 has nothing to send. So a kernel's DMA is sent as fast as it is
without an asynchronous kernel, whose requests go in the cycles left.

The rule follows measurements of prefetch copies on a v6e, which XLA marks `dma_priority: 1`, a field no fusion carries:

- a fusion's load of 25.7 MB with a copy of 16.8 MB issued immediately before it takes 18.98 us, and 18.31 to 18.36 us
  without one; an equal share of the bandwidth for the copy would add about 11 us;
- a projection of 50.3 MB with about 19 MB of copies queued takes 34.1 us at all five sequence lengths measured, and the
  copies get 3 to 7% of the bandwidth meanwhile;
- a load of 4 to 512 KiB right behind a copy of 1 to 22 MiB takes at most 0.23 us longer (tpu-perf-archive,
  `dma_behind_copy`).

The order is that of the DMA engine alone. DRAM serves the requests an asynchronous kernel has already sent beside a
kernel's, so a kernel whose loads leave cycles between them takes longer beside one, as it does on the v6e: there a
load issued after a copy has been running waits for what the copy has already sent, up to about 3.1 us, and only a
kernel that keeps more loads in flight than that keeps its time. TOGSim's wait is shorter than the device's (0.35 us
against about 1.9 us for a load 2.9 us after a 22 MiB copy), since its DMA engine sends little faster than DRAM serves.

The computes of an asynchronous kernel, which prepare its DMAs, take no compute unit: they wait for each other and not for
the kernel's beside them, whose computes do not wait for them. Their cycles count for the asynchronous kernel alone, not as
active cycles of the `Vector unit` line. On a v6e too a copy is under way while fusions run.

An asynchronous kernel's completion is logged and written to the result file as any kernel's is. Refused, exit 1:

- a `JOIN_KERNEL` whose `kernel_id` no `LAUNCH_KERNEL_ASYNC` before it on the stream has;
- a `LAUNCH_KERNEL_ASYNC` with the `kernel_id` of an asynchronous kernel of the stream that neither a `JOIN_KERNEL` nor a
  `DEVICE_SYNC` between the two waits for;
- a `LAUNCH_KERNEL_ASYNC` of a TOG with a work-item whose `.spad` is more than a lane's scratchpad, as with
  `LAUNCH_KERNEL`.

**Exit status.**

| Status | When |
|---|---|
| 0 | The simulation finished (also `--help`). |
| 1 | A refusal of [the tables above](tog-abi.md#what-gets-a-run-refused), an unknown flag, no `--config`, a config that cannot be read, neither `--tog_so` nor `--models_list`, a `LAUNCH_KERNEL` or a `LAUNCH_KERNEL_ASYNC` that fails, a `JOIN_KERNEL` of no asynchronous launch. |
| 134 | The machine config lacks a required key or has a value TOGSim does not implement. The process aborts with `what():  <reason>` on stderr. |
| 136 | `--models_list` names a file that cannot be opened. |
| 255 | `ramulator_config_path` names a file that does not exist. |

## Reading the output

Everything goes to stdout as `[date time] [level] text`, with two kinds of exception. Three
messages go to stderr without a prefix: the loader's `togsim:` lines, the `what():` line of an
abort, and Ramulator2's `Config file ... does not exist!`. And Ramulator2, BookSim2 and the cache
model print their statistics to stdout as bare lines.

A log has four parts: the command line and the config, echoed; one `[Config/...]` line per
component; periodic statistics while the simulation runs; and the final statistics, which end
with the total. [docs/output-lines.md](output-lines.md) walks through a whole log line by
line. The final statistics of the hello TOG on tpuv6e (the third run of `examples/run.sh hello`):

```text
[info] ===== Instructions count =====
[info] Core [0] : MOVIN    inst_count: 1
[info] Core [0] : MOVOUT   inst_count: 1
[info] Core [0] : COMP     inst_count: 1
[info] Core [0] : MEMORY_BAR inst_count: 1
[info] ========= Core stat =========
[info] Core [0] : TPUV6E_MXU.rows utilization(%): 5.25, active_cycles: 128, idle_cycles: 2308
[info] Core [0] : Vpu utilization(%): 4.11, active_cycles: 100, idle_cycles: 2336
[info] Core [0] : DMA active_cycles: 32, DMA idle_cycles: 2404, DRAM BW: 23.000 GB/s (1024 responses)
[info] Core [0] : NUMA local memory: 1024 requests, remote memory: 0 requests
[info] Core [0] : Total_cycles: 2436
[info] Total execution cycles: 2436
```

- **`Total execution cycles`** is the result: the cycles of the core clock (`core_freq_mhz`) until
  all work was done. Divide by `core_freq_mhz` for microseconds. It is the last line of a
  `--tog_so` log; a session prints one more line after it, `Wall-clock time for simulation`. A
  `--tog_so` run also prints the same number earlier, as `[TOGSim] Total cycles`.
- **`Instructions count`** is what each core ran: loads, stores, transfers, computes, barriers. A compute of
  zero cycles is not counted; it is reported as `skipped inst_count`.
- **`<unit> utilization(%)`**: one line per unit of the unit table. 128 rows at 1 per cycle are 128
  active cycles of 2436, or 5.25%. With more than one core each core prints its block, and a
  `Total : <unit> utilization(%)` line per unit follows.
- **`DMA active_cycles`** are the cycles the core's DMA engine spent sending requests: 2 DMAs of
  512 requests at 32 per cycle. The cycles it holds a DMA (`dma_load_latency_cycles`, `dma_store_latency_cycles`) count as
  idle, and so do the cycles a load waits after its data (`dma_load_ready_cycles`) and a store
  after its requests (`dma_store_ready_cycles`), which do not hold the engine. **`DRAM BW`** is the bytes DRAM answered (32 x 1024 here) over the run, in
  GB/s, cut to a whole number.
- **`NUMA local / remote`** counts requests that went to a DRAM channel of the core's own
  partition or to another's (`dram_num_partitions`).

**Warnings.** A `[warning]` line before the simulation starts names something that still runs and
is probably a mistake: a compute whose `tile_id` has no unit-table rows, a DMA whose `arg_id`
`tog_tensor_bytes.txt` does not list. Each is printed once per TOG. Grep a log for `\[warning\]` before you trust its
total.

**Without a unit table** the one unit line is the built-in
`Vector unit`, the cycles the core's computes ran; the last run of `examples/run.sh gemm` shows
it.

**The trace.** `--log_level trace` adds one line per event of every instruction. To follow one
instruction, grep for its id:

```bash
build/bin/Simulator --config configs/tpuv6e.yml \
  --tog_so examples/hello/tog.so --cycle_table examples/hello/tog_tile_cycles.tsv \
  --unit_table examples/hello/tog_unit_table.tsv --log_level trace | grep -F 'INST_ID=0]'
```

```text
[2026-10-12 14:29:13.216] [trace] [2][Core 0][INST_ISSUED    ][INST_ID=0] MOVIN (addr_name=tag0 dram=0x0000000000000000 rank=2 size=[64,64] stride=[64,1] elem_bits=32 indirect=false tag_id=[0x0000000000000000,0x0000000000000000])
[2026-10-12 14:29:13.218] [trace] [2][Core 0][L2CACHE_STAT   ][INST_ID=0] dram=0x0000000000000000 cacheable=false
[2026-10-12 14:29:13.216] [trace] [2][Core 0][DRAM_NUMA      ][INST_ID=0] core_id=0 subgraph_id=0 numa_id=0 addr_name=tag0 is_write=false
[2026-10-12 14:29:13.218] [trace] [18][Core 0][ASYNC_DMA_ISSUE][INST_ID=0] MOVIN (subgraph_id=0 addr_name=tag0 tag_id=[0x0000000000000000,0x0000000000000000] tag_idx=[0] tag_stride=[1] tile=0)
[2026-10-12 14:29:13.219] [trace] [87][Core 0][DRAM_RESP_FIRST][INST_ID=0] MOVIN (subgraph_id=0 addr_name=tag0 tag_id=[0x0000000000000000,0x0000000000000000] tag_idx=[0] tag_stride=[1] tile=0)
[2026-10-12 14:29:13.221] [trace] [1011][Core 0][DRAM_RESP_DONE ][INST_ID=0] MOVIN (subgraph_id=0 addr_name=tag0 tag_id=[0x0000000000000000,0x0000000000000000] tag_idx=[0] tag_stride=[1] tile=0)
```

| Tag | Meaning |
|---|---|
| `TILE_SCHEDULED` | A work-item was handed to a core: `spad`, the bytes per lane its dispatch states, and `max_dispatch`, how many work-items that core keeps in flight (1 or 2). |
| `INST_ISSUED`, `INST_FINISHED` | An instruction started, finished. On a `COMP` line `compute_cycle` is its cycles (the cycle table's), and `tile=N` the work-item index. |
| `DMA_LATENCY` | The DMA engine took a DMA and holds it `cycles` before its first request (`dma_load_latency_cycles`, `dma_store_latency_cycles`); no line when that is 0, as on tpuv6e. |
| `ASYNC_DMA_ISSUE` | A load has sent all its requests. |
| `DRAM_RESP_FIRST`, `DRAM_RESP_DONE` | The first response of a DMA arrived; a load completed: all its data arrived, and `dma_load_ready_cycles` after that. |
| `DRAM_NUMA`, `L2CACHE_STAT` | Where a DMA goes: its DRAM partition, and (with the L2 data cache) whether its address is cacheable. |

`INST_ID` numbers instructions in the order TOGSim created them. The opcodes are `MOVIN`,
`MOVOUT`, `MOVSCALAR`, `COMP` and `MEMORY_BAR`. [docs/output-lines.md](output-lines.md) explains every
field of a trace line, the periodic and DRAM statistics, why a log is long, and which lines a
script may rely on.

## Troubleshooting

A run that ends with a message: look the message up in the
[refusal tables](tog-abi.md#what-gets-a-run-refused). The symptoms below come without one.

| Symptom | Likely cause |
|---|---|
| The log shows only `[TOGSim] the TOG failed to load or simulate`, or the run ends with `Aborted` and no reason | The reason went to stderr. Add `2>&1`. |
| The total is too small | A consumer called before its producer, or null `strides` ([tutorial step 6](tutorial.md#6-mistakes-what-togsim-refuses-and-what-it-does-not)). |
| A unit's utilization is lower than expected | The unit table has no rows for that `tile_id`. Look for the `[warning]` line that says so. |
| The second kernel of a session behaves like the first | Its body function is not `static`. |
| A changed config key has no effect | A key TOGSim does not read is ignored after a `[warning]` line: `is not read by TOGSim`. Compare with the echo at the top of the log. |
| A DMA goes to a wrong address | `offset` is in elements, not bytes; an `arg_id` past `tog_tensor_bytes.txt` is placed at address 0, with a `[warning]` line. Read `dram=` on its trace line. |
| The log is thousands of lines | Read it through `tail -n 1` or `grep`. Most of a short log is Ramulator2's dump per DRAM channel, which no key turns off ([why](output-lines.md#periodic-and-final-statistics)). |
| The binary does not start after the build tree was moved | It finds `build/lib/libramulator.so` by an absolute path. Build where you run. |

## Known limitations

Behaviour of the simulator that a user runs into. Each was reproduced with this tree.

- **The spad is what a dispatch states.** TOGSim checks `.spad` against a lane's spad and admits
  work-items by it, and nothing else: a `.spad` smaller than what the work-item really holds is
  not seen ([the rule](tog-abi.md#the-scratchpad)).
- **An unreadable `--models_list` file ends in exit 136**, not in a clean refusal: the log says
  `[TOGSim] Failed to open trace file: <path>` and the process dies printing the statistics of a
  run of zero cycles.
- **Null `strides` are not "contiguous".** The header comment says so, but the DMA becomes a
  single DRAM request ([tutorial step 6](tutorial.md#6-mistakes-what-togsim-refuses-and-what-it-does-not)).
- **A non-static body function in a session** makes a later kernel run the first kernel's body. A
  session whose second kernel has two computes in its body ran one compute for it.
- **The spad between kernels is not modelled**: data a kernel leaves on the chip for the next one
  counts in neither's `.spad` unless the emitter states it there.
- **`--help` describes `--models_list` as `Path for the trace file (.trace)`**, and a failed open
  says `Failed to open trace file`. The file is the command stream.
- **The log calls a work-item a tile** (`TILE_SCHEDULED`, `tile=N`), and the type of a body is
  `togsim_tile_fn`.

## Threads

A run takes most of its time in the DRAM model, and no DRAM channel reads or writes another's state within
a cycle. `--dram_threads <n>` splits the channels of every DRAM cycle over `<n>` threads. The cycles, the
statistics and every other line are those of a run on one thread, but for the line that says how many the
run took, `[Config/DRAM] 32 channels simulated on 4 thread(s)`.

- The default is 2, or 1 when the process may run on one processor only. Two threads cost a caller that
  runs one Simulator per processor nothing measurable (PTB's GEMM validation, 4 at once on 4 processors: 61.0
  and 58.4 s against 61.6 and 57.4 s on one thread), while 4 cost it 15% (70.0 and 67.9 s). The environment
  variable `TOGSIM_DRAM_THREADS` states the count for a caller that does not build the command line;
  `--dram_threads` wins over it.
- The threads wait for each cycle by spinning, so each occupies a processor for the whole run. A kernel run
  alone gains from more: `--dram_threads 4` where 4 processors are free. A container limited with `--cpus`
  still shows every processor of its host.
- More threads than channels are not started. With `dram_type: simple` the option does nothing.
- A `--log_level trace` run stays on one thread, since its lines are in channel order.
- The gain ends where the rest of the cycle, which stays on one thread, takes over: on tpuv6e's 32 channels,
  2 threads ran five kernels 1.6 to 1.8 times as fast as 1, 4 threads 2.3 to 2.9 times, and 8 no faster than 4.
