# TOGSim

TOGSim tells you how many cycles a kernel takes on a modeled accelerator. Its input is a
tile-operation-graph (TOG): a small shared object whose function calls are the kernel's memory
transfers, computes and waits. A compiler emits a TOG, or you write one by hand in C++. TOGSim
loads it, simulates those calls on a machine you describe in a YAML file (cores, DRAM, an
interconnect), and reports the total cycles, how busy each unit was and
how much DRAM bandwidth the kernel used.

A TOG moves no data and contains no timing. What one compute costs comes from a table you supply.
A work-item's calls issue in the order it makes them, one instruction per core per cycle, the
work-items of a core taking turns. A compute holds the work-item until it is done, and a wait
until its semaphore has counted the bytes it waits for; loads and stores go on in the background,
and a core's DMA engine starts them in the order they issued.

```
  a compiler, or you by hand
            |
            v
  tog.so            the TOG: calls only
  tog_tensor_bytes.txt   bytes of each tensor argument  --+
  tog_tile_cycles.tsv    cycles of each kind of compute   +-->  build/bin/Simulator  -->  Total execution cycles: N
  tog_unit_table.tsv     what each unit did per compute --+            ^                  per-core unit utilization
                                                                  |                  DMA and DRAM bandwidth
                                                   machine config (configs/*.yml)
```

## Quick start

TOGSim builds on Ubuntu 22.04 with GCC 11, `conan` 1.x and `cmake` 3.16 or newer, and needs
network access while it builds. On another system, work in a container
(`docker run --rm -it -v "$PWD":"$PWD" -w "$PWD" ubuntu:22.04 bash`); the directory is mounted at
its own path because the build tree records absolute paths.

```bash
apt-get update
apt-get install -y --no-install-recommends g++ make git python3 python3-pip ca-certificates
python3 -m pip install conan==1.56.0 cmake==3.26.4
```

```bash
git clone --recursive https://github.com/PSAL-POSTECH/TOGSim.git
cd TOGSim
```

```bash
conan profile new default --detect --force
conan profile update settings.compiler.libcxx=libstdc++ default
mkdir -p build && cd build
conan install .. --build=missing
cmake ..
make -j"$(nproc)"
cd ..
```

The build has succeeded when `build/bin/Simulator` exists. Now compile a TOG with plain `g++` and
simulate it:

```bash
g++ -std=c++20 -shared -fPIC -O1 -Iinclude examples/hello/hello_tog.cpp -o examples/hello/tog.so
build/bin/Simulator --config configs/tpuv6e.yml \
  --tog_so examples/hello/tog.so --cycle_table examples/hello/tog_tile_cycles.tsv \
  --unit_table examples/hello/tog_unit_table.tsv | tail -n 1
```

```text
[2026-10-12 14:29:12.768] [info] Total execution cycles: 2435
```

The kernel took 2435 cycles of the core clock on that machine.

## A whole TOG

`examples/hello/hello_tog.cpp`, the TOG of the Quick start:

```cpp
// The smallest TOG: one work-item loads a 64x64 f32 tile of tensor 0 into IN, computes OUT from it (tile 0 of the
// cycle table), and stores OUT to tensor 1. Each call is one modeled instruction, issued in call order. Its
// dispatch states its spad: IN and OUT, 2 x 16384 bytes over tpuv6e's 128 lanes.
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

- **`entry`** runs once and dispatches each work-item, the unit of parallelism: a body bound to
  one core.
- **Call order is the order.** A work-item's instructions issue in call order. A compute and a
  wait block the work-item until they are done; a load and a store issue and the work-item goes
  on, and a load's data is read only after a full wait on its semaphore. A buffer is an id and nothing
  else.
- **A dispatch states its spad.** `.spad` is the most bytes per lane its work-item holds in the
  scratchpad at once; it is all TOGSim knows of the spad.

Three files go with it:

| File | Contents | Meaning |
|---|---|---|
| `tog_tensor_bytes.txt`, beside `tog.so` | `16384`<br>`16384` | The byte size of each tensor argument. |
| `tog_tile_cycles.tsv`, `--cycle_table` | `600<TAB>0` | Row 0 (`STEP`, node 0) takes 600 cycles. |
| `tog_unit_table.tsv`, `--unit_table` | `0<TAB>TPUV6E_MXU.rows<TAB>rows<TAB>1<TAB>128`<br>`0<TAB>Vpu<TAB>cycles<TAB>1<TAB>100` | What each hardware unit did during one run of row 0. |

[docs/tutorial.md](docs/tutorial.md) reads this TOG and its trace line by line, then builds up to
loads waited together, many work-items, two kinds of compute and sessions.

## Writing a TOG

A TOG is C++20 against one header, `include/togsim.hpp` (TOGSim 2.0.0), which lowers each call
to the C ABI of `include/togsim_runtime.h` that TOGSim loads. A body is called twice, so it
must make the same calls every time, and must call a buffer's producer before its consumer.
[docs/tog-api.md](docs/tog-api.md) lists every call and type; [docs/tog-abi.md](docs/tog-abi.md)
holds what each call models, the files, the tables and every refusal.

## Examples

`examples/run.sh [name]...` builds and simulates the examples and prints the lines of each log that
matter; `examples/<name>/expected.txt` is that output.

| Example | What it shows | Total cycles |
|---|---|---|
| `hello` | One load, its wait, one compute, one store. | 2435 |
| `async_barrier` | Two loads and the one wait for both. | 2477 |
| `tiles` | Eight work-items on one, two and four cores. | 8187, 4815, 3080 |
| `gemm` | Two kinds of compute and the unit table. | 6206 |
| `session` | Two kernels from a command stream, on one partition and on two. | 5168, 2740 |
| `mistakes` | What TOGSim refuses, what it warns about, and what it does not notice. | |

## Running

```text
build/bin/Simulator --config <yml> --tog_so <so> --cycle_table <tsv> [--unit_table <tsv>] [--result <json>] [--log_level <level>] [--dram_threads <n>]
build/bin/Simulator --config <yml> --models_list <file> [--result <json>] [--log_level <level>] [--dram_threads <n>]
```

The first form simulates one TOG; the second a command stream that launches several. The
result is the last line of the log, `Total execution cycles: N` (and, with `--result`, a JSON file of the end-of-run values); the lines above it give the
utilization of each unit per core and the DMA and DRAM bandwidth. `--log_level trace` prints when
each instruction was issued and finished. A refused run exits non-zero with a line that names the
cause.

The machine is the YAML file given to `--config`. `configs/` ships 7 of them, and
`examples/minimal.yml` is one that depends on no other file.

## Documentation

| Page | What it holds |
|---|---|
| [docs/tutorial.md](docs/tutorial.md) | The model, and the six examples step by step. |
| [docs/tog-api.md](docs/tog-api.md) | The API of `include/togsim.hpp`: every call and type. |
| [docs/tog-abi.md](docs/tog-abi.md) | The C ABI under it: what each call models, the files, the tables, the refusals. |
| [docs/running.md](docs/running.md) | The command line, the command stream, how to read the output, troubleshooting and known limitations. |
| [docs/machine.md](docs/machine.md), [docs/config-keys.md](docs/config-keys.md) | The knobs of a machine config, and how to change and sweep them. Every machine config key. |
| [docs/output-lines.md](docs/output-lines.md) | A whole log line by line, and the lines a script may rely on. |
| [docs/compatibility.md](docs/compatibility.md) | What a compiler or a script may depend on, how another repository pins TOGSim, and what changed between versions. |
| [docs/kernels.md](docs/kernels.md), [docs/frontend.md](docs/frontend.md) | The kernel library: fourteen hand-written kernels, their shape arguments and their tiles. The optional frontend layer: ACS, an analytic cycle model, and the ONNX frontend. |
| [docs/glossary.md](docs/glossary.md) | The terms. |

## Testing

```bash
python3 tests/run.py
```

It simulates hand-written TOGs against `build/` and ends with `ALL PASS (N cases in ...)`.
[tests/README.md](tests/README.md) says what each directory pins and how to add a case.

## License

MIT; see [LICENSE](LICENSE). The submodules carry their own terms: `extern/ramulator2` in its
`LICENSE` file, `extern/booksim` in the header of each source file.
