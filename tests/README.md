# Tests

`tests/run.py` runs every case of every `tests/*/cases.py` against a built tree and prints one
`PASS` or `FAIL` line per case. It needs `g++` with C++20 (g++ 10 or newer), `python3` (standard library only) and the default
build target.

```bash
python3 tests/run.py                 # every case, against build/
python3 tests/run.py -k examples/    # the cases whose id contains a string
python3 tests/run.py --list          # the case ids, with one line per directory
```

It exits 0 when all cases pass, 1 if a case failed, and 2 if it could not run (no build, or a `-k`
that selects nothing). A failing case says what it expected, what it saw and where its log is.

`--workdir <dir>` keeps every case's files (the TOG, its tables, the machine config, `sim.log`) in
`<dir>/<case id>/`. That makes any case an example to rerun by hand: the first line of its
`sim.log` is its command line.

## What the cases pin

| Directory | What its cases pin |
|---|---|
| `tests/abi/` | A TOG built against another version (1.0.0 and 1.1.0, 2.0.0, 2.1.0, 2.6.0, 3.0.0, the integer ABIs 16 and 17) is refused; the same TOG at this version, at 2.2.0 or at 2.3.0 runs. On the raw C ABI, a TOG without `togsim_kernel` or without the runtime attribute table, or with a null one of one attribute, is refused, a DMA with null strides runs unstrided, and a load, store or gather with a dim of 0 or less is refused, exit 1. |
| `tests/async_launch/` | `LAUNCH_KERNEL_ASYNC` and `JOIN_KERNEL`: an asynchronous kernel runs beside the kernels queued behind it, starts once what is ahead of it has ended or at its timestamp, and holds what is behind its `JOIN_KERNEL` until it has ended; without one it holds the `DEVICE_SYNC` only. It takes no dispatch slot, and its spad must fit. Two asynchronous kernels overlap. A kernel's DMAs go before those of an asynchronous one, which are sent in the cycles the kernel's leave: a 4 MiB load beside a 4 MiB asynchronous one is sent as it is alone, and one beside a kernel that only computes has ended by its join. The DMAs of two asynchronous kernels go one after the other. An asynchronous kernel's computes take no compute unit: beside a kernel that computes, both keep their cycles. A `kernel_id` launches again once it was joined or synchronized. Refused, exit 1: a `JOIN_KERNEL` of no asynchronous launch on its stream, an asynchronous launch with the `kernel_id` of one still under way, and one whose spad no lane holds. `--commands` lists the commands. |
| `tests/barrier/` | A barrier between dispatches holds the programs behind it until the prologue has ended and its stores are done; without it they start beside the prologue. |
| `tests/blocking/` | A compute blocks its work-item until it finishes: a compute of `c` cycles issued at `t` lets its work-item's next instruction issue at `t + c`, so a load after it issues in the cycle it ends (raw ABI and togsim.hpp), a load before it runs beside it, a store of its output follows it, two computes in a row run back to back with no cycle between, and a compute of 0 cycles blocks nothing (the load after it issues in its cycle). Another work-item on the core is not blocked: its load and wait run while the compute does, and its compute takes the compute unit when that compute ends. A work-item ends in the cycle its last compute does, though another issued in it, and the next work-item enters then. Issue cycles and totals are pinned. |
| `tests/configs/` | Every shipped config runs a small TOG, with its unit table and without one, to the same total. Every one follows tpuv6e's convention: an `isa` with exactly one `pytorchsim_*` entry and one `zvl<N>b` entry, `cp`, `address_map`, and no `systolic_array_split`. |
| `tests/cycle_table/` | A run without a cycle table, or with a `tile_id` the table does not hold, is refused. |
| `tests/cycles/` | `Total execution cycles` of hand-written TOGs on tpuv6e, as goldens: a barrier over two loads (the TOG of `tests/semaphore/`), loads and stores in pieces, an indirect store, and a state stored each trip whose computes take their table cycles. A core runs one compute at a time (two independent computes of one load, the compiler's gemm 512 TOG on one and two work-items, with goldens), and two cores run side by side. |
| `tests/dram_interleave/` | With `dram_channel_interleave_bytes` 256 or 1024 the requests of a block of that many bytes are on one channel, without the key the first KB is on 32; no two requests share a place in DRAM. The replies of a load spread over the core's ports at 1024 as at 32. A load that starts before address 0 ends. A value that is no power of two of at least one request (0, 16, 300) is refused, exit 134. |
| `tests/dram_threads/` | A run with `--dram_threads` 2, 3 or 4 logs what the run on one thread logs, line for line, for gemm and attention and for a traced gemm, and says how many threads it took (a traced run takes one); without the flag a run takes 2 threads, or 1 on one processor; no more threads than channels are started; `TOGSIM_DRAM_THREADS` states the count and the flag wins over it; a count of 0, a negative one and an environment value that is no count are refused, exit 1. |
| `tests/examples/` | `examples/run.sh <name>` prints `examples/<name>/expected.txt`; the fenced blocks of the READMEs and of `docs/` quote only lines of those files and of the examples' sources; every row of the README's refusal table is a refusal the mistakes example prints. |
| `tests/issue_order/` | The DMA engine starts DMAs in the order they issued: a store issued before a load starts first, and a load issued before a store. A wait issues only once its loads have sent their requests, so until then the issue slot goes to another work-item. Two work-items take turns at the slot. Issue cycles and each DMA's last-request cycle are pinned. |
| `tests/kernel_order/` | Three kernels of one stream, each loading what the one before stored, on one core and on two, and the three as one kernel with barriers between: no load of an address enters the memory partition before the store to it, nor the DRAM model before the store's write is acked, and a kernel's completion line is not before its last store did. Two kernels that end with a compute each log their completion before the `DEVICE_SYNC` after them returns. |
| `tests/kernels/` | Each kernel of [`kernels/`](../docs/kernels.md) at its example shape: its `MOVIN`/`MOVOUT`/`COMP`/`MEMORY_BAR` counts and its `Total execution cycles`, as goldens; that gemm, conv and attention read their shape arguments; that conv, at a stride, a dilation and symmetric or asymmetric pads (a 1x1 at stride 2, a 7x7 at stride 2 with pad 3 over 3 channels among them), moves exactly the input, weight and output elements a convolution of that shape reads and writes, read from the address, size and stride of every DMA; each kernel at a shape none of its tiles divides (and conv short on every axis, and with 112 output columns in tiles of 32): no DMA ends past its tensor, every element is moved as often as the shape says, the computes name the tile ids of the short variants and no other, and the counts and the total are goldens; the shape arguments a kernel refuses (exit `1`). No run that checks instruction counts logs a warn-level line: the tables and `tog_tensor_bytes.txt` cover every tile id and `arg_id` the kernel names. |
| `tests/outputs/` | The shape of the lines a run logs, against golden files. |
| `tests/placement/` | A session's tensors sit at the addresses `tog_tensor_addrs.txt` gives beside `tog.so`: every request lands in its tensor's range and a kernel reads the addresses the one before it wrote; without the file they are laid out from 0 as before, and each run says which. A file whose line count or bytes disagree with `tog_tensor_bytes.txt`, or a malformed line, is refused; a tiled footprint that reaches another tensor is warned once. `--version` prints the version. |
| `tests/result/` | `--result <json>` holds each value its end-of-run line prints (units with and without a unit table, the DMA, the DRAM channels and their combination, the total), and in a session each kernel's completion and the wall clock; no `--result`, no file; a path that cannot be written is refused, exit 1. |
| `tests/runtime_attribute/` | A TOG reads the records of its work-item's key: a scalar DMA offset per key, 3000 attributes in one work-item, a trip count and a block table (from the scalar or from the record's extent), a key that recorded 0 trips and issues nothing, and gathers whose requests are exactly the 32-byte blocks of the recorded positions, the blocks 2.0.0-rc1's gathers moved (a row gather with the trip as `at`, an element gather), plus their index loads, also from records larger than the tiles. A record of another shape is refused. Every loader check (no path, a path that does not open, no `programs.bin`, another version (a file recorded at 1.1.0 among them), keys dispatched and listed that differ, a header of another record, an undeclared id, another rank, another size, a negative extent, a stale key, a missing record, a foreign file) and every togsim.hpp misuse is refused by its message, exit 1, with `--tog_so` and in a session; a TOG without attributes ignores a path without records and refuses one with records; a declaration that breaks a rule does not compile, or is refused at load through `register_tog`. |
| `tests/scalar_transfer/` | A transfer from the spad to the scalar memory counts on its semaphore `dma_scalar_ready_cycles` after the DMA engine took it, three in flight together at once. |
| `tests/semaphore/` | A semaphore counts bytes. A full wait waits for every load of its semaphore; a partial wait finishes once its bytes arrived, after the first response and before the wait for the rest, which finishes where the one full wait does (raw ABI and togsim.hpp's `.bytes` and default); a wait that consumes nothing leaves its bytes to a second wait, which finishes when it issues; int4 is counted packed (999 and 1000 elements are 500 bytes). Refused, exit 1: a wait never reached (on a semaphore with too few bytes, with none, or with fewer than a wait before it left), a wait for 0 bytes, a consume above the bytes, a waited semaphore not 0 at the end, and with `--models_list` at the `DEVICE_SYNC` with a spad size and without. A semaphore never waited runs and is warned about once. |
| `tests/session/` | `--models_list` with two kernels, on one partition and on two. A kernel launched behind another with no `DEVICE_SYNC` between is run whole. A kernel with an empty unit table may come first, and a later table may add a unit. |
| `tests/spad_capacity/` | A dispatch whose `.spad` is more than a lane's spad (`vpu_spad_size_kb_per_lane`) is refused while its TOG is loaded, with `--tog_so` and with `--models_list` (the first kernel or the second): one byte over, a later work-item, a negative one, one byte over tpuv6e's 1024 KB as shipped; one that fills the lane to the byte runs. Two work-items are in flight when twice the `.spad` fits and one at a time when it does not, by a byte. No instruction waits for spad: work-items moving more bytes than the lane trace as without a limit. No spad key refuses nothing; `core_spad_size_kb` is refused alone and may only restate the lanes. |
| `tests/spad_word/` | A DMA that states its lane axis holds the DMA engine for the spad words it fills or empties, each one whole: the same cycles over 1 to 128 lanes, loaded or stored; two bf16 or four i8 of a lane in a word, two words for an f64; a lane axis longer than the lanes; the stated dim, not the first. Without the lane axis or without `vpu_spad_word_bytes_per_lane` it is held by its requests, and so is a DMA of elements far apart in DRAM. A lane dim that is no dim of the tile, and a word without lanes or of 0 bytes, are refused. |
| `tests/unit_capacity/` | A compute tile whose unit table rows admit more than a unit takes in the tile's cycles is refused while its TOG is loaded, with `--tog_so` and with `--models_list` (the first kernel or the second): one more than the tile holds, for the array unit (at 100 and 512 rows), for a vector unit alone and beside the array, and for a unit of capacity 12; the tile filled exactly runs. 128 rows in 100 cycles are refused at five timings and statistics intervals, and a tile of 0 cycles admits nothing. A tile that no compute names is not measured. |
| `tests/unit/` | Tensor tiling and DMA addresses, without the simulator; the threads the DRAM channels run on: every part runs once a round, and what a part throws reaches the caller. |
| `tests/warnings/` | What still runs and is said once in a `[warning]` line: a `tile_id` without unit-table rows, an `arg_id` beyond `tog_tensor_bytes.txt`, a config key TOGSim does not read; the keys the compiler reads (`isa`, `systolic_array_unit`, ...) are named in none. |

`tests/examples/` does not check the numbers that the documents state in their other tables or in
prose; those were copied from the `expected.txt` files by hand.

## Adding a test

A test is a function in the `cases.py` of the directory it belongs to, or of a new directory, next
to the hand-written TOG (`*_tog.cpp`) it runs. `tests/lib/togtest.py` compiles the TOG, writes
the tables and the machine config, runs the simulator and reads its log. A new directory with one
case, running a copy of the hello TOG:

```bash
mkdir -p tests/mine
cp examples/hello/hello_tog.cpp tests/mine/my_tog.cpp
cat > tests/mine/cases.py <<'PY'
"""One line that says what these cases pin; tests/run.py --list prints it."""
from togtest import Case


def one_compute_runs_600_cycles(t):
    run = t.simulate(t.tog("my_tog.cpp", tensors=(16384, 16384)), t.machine(), cycles=[600],
                     units=[(0, "TPUV6E_MXU.rows", "rows", 1, 128)])
    run.expect_total_cycles(840)


CASES = [Case("one_compute_runs_600_cycles", one_compute_runs_600_cycles)]
PY
python3 tests/run.py -k mine/
```

```text
PASS mine/one_compute_runs_600_cycles (0.3s)
ALL PASS (1 cases in 0.3s)
```

`t.machine()` is tpuv6e; `t.machine(num_cores=2)` changes a key. `run.computes()`, `run.events()`
and `run.expect_refused(...)` read the rest of the log; `tests/cycles/cases.py` and
`tests/semaphore/cases.py` are short models to copy from.
