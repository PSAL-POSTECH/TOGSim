# TOGSim API 2.0.0

Every TOG, hand-written or compiler-emitted, includes `include/togsim.hpp`, which lowers each call to
C ABI of `include/togsim_runtime.h` ([The TOG ABI](tog-abi.md#the-tog-abi)). A TOG is C++20 with
no API macros and no `extern "C"`; build it with
`g++ -std=c++20 -shared -fPIC -I<TOGSim>/include my_tog.cpp -o tog.so`. The API and the
C ABI have one version, 2.0.0 ([version numbers](compatibility.md#version-numbers)), defined once
as `TOGSIM_VERSION_MAJOR`, `_MINOR`, `_PATCH` in `togsim_runtime.h`; togsim.hpp derives
`togsim::API_MAJOR`, `API_MINOR`, `API_PATCH` (2, 0, 0), `togsim::API_VERSION` (`"2.0.0"`) and
`togsim::VERSION` (the encoded `TOGSIM_VERSION`, `0x20000`) from it.

## A TOG

A TOG is one struct that derives from `togsim::Tog<itself>`, with a `static constexpr std::array
buffers{...}`, an optional `static constexpr std::array attributes{...}` and a
`void entry(Kernel&) const`.
[`examples/hello/hello_tog.cpp`](tutorial.md#1-load-compute-store) is a complete one.

- `buffers` lists every buffer id a call names.
- `attributes` lists every [runtime attribute](#runtime-attributes) a work-item reads.
- `entry` runs once and dispatches the work-items. A work-item function is a member
  `void f(Item&) const` or `void f(Item&, const Args&) const`, or, in generated code, a free
  function `void f(Item&)` or `void f(Item&, Args)`. Members run on a fresh `X{}`, so a member
  holds nothing across calls.
- A `Kernel` can only shape, state its inflight and dispatch. An `Item` can load, store, compute and wait, and read
  the runtime attributes the functional run recorded for its key; nothing else reaches it.
- One TOG per `.so`, in one `.cpp`: the header defines the ABI's symbols, so a second `.cpp` that
  includes it does not link.
- TOGSim calls a work-item body twice, so it must be pure, and its calls issue in the order it
  makes them ([how a work-item runs](tog-abi.md#how-a-work-item-runs)).

## Types

| Type | Fields | What it is |
|---|---|---|
| `Elem` | `.bits`, `.kind` | An element type: `u8 i8 i16 f16 bf16 i32 f32 i64 f64`. The ABI sees only `bits`; `kind` tells f16 from bf16 and i32 from f32. `f32(64, 64)` is the bytes of 64 x 64 of them. |
| `Buf` | `.id` | A buffer: an id below 1024 that a call fills, drains, reads or writes. It orders nothing (call order does) and has no size. A list of buffers is written `{A, B}`. |
| `Dims` | | One to four extents or strides: `{64, 64}`, or `Dims(64, 64)`, the form generated code builds. |
| `Desc` | `.ptr`, `.type`, `.offset`, `.dims`, `.strides`, `.offsets` | A DMA descriptor: `dims` elements of `type` from kernel argument `ptr` (its line of `tog_tensor_bytes.txt`), from `offset` elements in, placed by exactly one of `strides` (a dense tile, one stride per dim) and `offsets` (a gather or scatter); both default to none. [Where each element is](#where-a-dma-element-is). |
| `Attribute` | `.id`, `.rank` | A [runtime attribute](#runtime-attributes): an `int64_t` scalar (`rank` 0) or array the functional run recorded per work-item key. Its extents are in each record, not here. |
| `Offsets` | `.index`, `.values`, `.at` | The positions of a gather or scatter, one per tile element (of a box at least the tile): `values` is the [runtime attribute](#runtime-attributes) the functional run recorded them in, `at` (default none) the leading coordinates of the row this DMA takes, e.g. `Dims(j)` for the `j`-th call in a loop. `index` has no default (an `Offsets` without it does not compile) and is the spad buffer holding the index the positions were made from: the DMA reads it, so a load that fills it needs a full wait before the DMA. |
| `Node` | `.id`, `.count` | A compute node: node `id` of the kernel's `count`. |
| `Semaphore` | | A byte counter, owned by the `Item` that made it: its loads add their bytes as their data arrives, its waits take bytes from it. It starts at 0. Only `semaphore(w)` makes one. |
| `Args` | your own | A work-item's arguments: a struct of `int64_t` fields only, copied into the ABI's `iv`. |
| `Counted<Args>` | `.spad`, `.args` | A dispatch under the kernel's next key, 0, 1, ... `.spad` is the most bytes per lane its work-item holds in the [scratchpad](tog-abi.md#buffers-and-the-scratchpad) at once. `Counted<void>` has `.spad` only. |
| `Keyed<Args>` | `.key`, `.spad`, `.args` | A dispatch that names its own key. The key names the work-item in messages and selects its [runtime attribute records](tog-abi.md#runtime-attributes); it does not choose a core. `Keyed<void>` has `.key` and `.spad`. A TOG with attributes dispatches only so. `.key` and `.spad` have no default: a dispatch without either does not compile. |
| `Kernel` | | What `entry` gets; `shape`, `inflight` and `dispatch` take it. Not copyable. |
| `Item` | | One run of one work-item body. Not copyable. |

## Calls

| Call | Lowers to | What it does |
|---|---|---|
| `load(w, {.src, .dst, .sem})` | `togsim_dma` | DRAM to spad: `src` into buffer `dst`, adding its [bytes](#loads-and-waits) to `.sem` (no default) as its data arrives. It issues and the work-item goes on: the next call issues while its data is on the way. `dst` is read only after a full wait on `.sem`. |
| `send(w, {.src, .bytes, .to, .at, .sem})` | `togsim_send` | spad to the spads of the cores `.to` (core numbers 0 to `cores(k) - 1`): `.bytes` of buffer `src` (without `.src`, a signal of `.bytes`), adding them to core semaphore `.at` (a `CoreSem{.id}`) of each core in `.to` as they arrive, and `.bytes` x the number of cores to `.sem` as they are acknowledged. It issues like a load. ([Sends](tog-abi.md#sends)) |
| `recv(w, {.sem, .bytes, .consume, .into})` | `togsim_recv` | Holds the work-item until core semaphore `.sem` of its core counts `.bytes`, then takes `.consume` (default `.bytes`). The buffers `.into` (default `{}`) are read only after it. |
| `cores(k)`, `cores(w)` | `togsim_cores` | The number of cores of the partition. |
| `dispatch<F>(k, core, {.spad, .args})`, `dispatch<F>(k, core, {.key, .spad, .args})` | `togsim_dispatch_on` | `dispatch<F>(k, {...})` on core `core` of the partition. |
| `Semaphore s = semaphore(w)` | | A new semaphore at 0, ABI sem id 1, 2, ... in the work-item's creation order. |
| `wait(w, {.sem, .bytes, .consume})` | `togsim_memory_barrier` | Blocks the work-item until `.sem` counts `.bytes`, then takes `.consume` from it. `.bytes` defaults to every byte loaded on `.sem` and not yet consumed (the full wait), `.consume` to `.bytes`. |
| `compute(w, {.node, .variant, .reads, .writes})` | `togsim_compute` | One compute at [row](#rows-node-and-variant) `node.id + node.count * variant` of the cycle and unit tables. `.variant` defaults to 0, `.reads` and `.writes` to `{}`. It blocks the work-item: the next call issues once it has finished. |
| `store(w, {.src, .dst})` | `togsim_dma` | Spad to DRAM: buffer `src` into `dst`. It issues and the work-item goes on; a compute called before it has finished by then. |
| `dispatch<&X::f>(k, {.spad = n, .args = Args{...}})`, `{.spad = n}` | `togsim_dispatch` | One work-item stating `n` bytes per lane of spad, under the next key: 0, 1, ... A negative `n` is refused. |
| `dispatch<&X::f>(k, {.key = key, .spad = n, .args = Args{...}})`, `{.key = key, .spad = n}` | `togsim_dispatch` | One work-item under `key`. A kernel uses keyed or counted dispatch, not both. |
| `inflight(k, n)` | `togsim_inflight` | The kernel's inflight: one core holds at most `n` of its work-items at once. Called in `entry` before the first dispatch, at most once; `n` is at least 1 and `n x .spad` fits a lane's spad, else TOGSim refuses the TOG. Without it a core holds two, or one when twice the `.spad` does not fit ([the scratchpad](tog-abi.md#buffers-and-the-scratchpad)). |
| `per_lane(bytes, lanes)` | | `bytes` spread over `lanes` lanes, rounded up: a `.spad` from a byte count. |
| `shape<N>(k, {.kernel, .names, .example, .extents})` | | The kernel's `N` shape arguments from `tog_shape_args.txt`, else `example`, as a `std::array<int64_t, N>`. The first `.extents` (default `N`) must be at least 1, the rest at least 0. `.kernel` and `.names` name them in messages. |
| `extent({.dim, .at, .tile})` | | What is left of a `tile`-long step at `at` on an axis `dim` long. |
| `short_axis({.axis, .extent, .tile})` | | Bit `axis` of a variant: set when the step is short of its tile. |
| `int64_t v = scalar(w, A)` | `togsim_runtime_attribute` | The value of scalar attribute `A` (rank 0) recorded for `w`'s key. |
| `int64_t v = element(w, A, i, ...)` | `togsim_runtime_attribute` | Element `i, ...` of array attribute `A`: one index per rank, each in `[0, extent)`. |
| `int64_t n = extent(w, A, d)` | `togsim_runtime_attribute` | Extent `d` (`0 <= d < rank`) of `A` as `w`'s record has it. |
| `static const bool tog = register_tog<entry>({A, B})` | | Generated code only, in place of `Tog<X>`: registers the free function `void entry(Kernel&)` and checks the buffer list. `register_tog<entry>({A, B}, {ATTR0, ATTR1})` registers an attribute list too. |

## Where a DMA element is

A tile has dims D = (D_0, ..., D_{n-1}). Its element with coordinates i = (i_0, ..., i_{n-1}),
0 <= i_k < D_k, has the row-major number e(i) = sum over k of i_k x (D_{k+1} x ... x D_{n-1}), and
its position pos(i), in elements of `type` from the start of tensor `ptr`, is:

- dense (`strides` s, one per dim): pos(i) = `offset` + sum over k of s_k x i_k;
- indirect (`offsets`): pos(i) = `offset` + V[at, e_E(i)], where V is the record of
  `offsets.values` for the work-item's key, E = (E_0, ..., E_{n-1}) its last n extents, e_E(i) =
  sum over k of i_k x (E_{k+1} x ... x E_{n-1}) the row-major number of i over E, and V[at, e] the
  entry e of the row at the leading coordinates `at`. When dims = E, e_E is e.

The element is at byte floor(pos(i) x bits / 8) of the tensor ([DMAs](tog-abi.md#dmas)).
For `offsets` the record has rank `at.n + dims.n`, each `at` coordinate is within its extent, and
1 <= D_k <= E_k on every dim; a record of any other shape is refused. A record has one shape per key
and id, so a tile whose dims are run-time values smaller than the static tile (a loop's short tail)
takes the leading corner of its row's box.

An embedding lookup gathers rows `ids[0..127]` of a `[vocab, 64]` f32 table: a 128 x 64 tile, the
functional run recording V[64 r + c] = 64 ids[r] + c (a `[128, 64]` record), the ids loaded into
the spad as `IDS` and fully waited before the gather:

```text
static constexpr Attribute ROWS{.id = 0, .rank = 2};
    load(w, {.src = {.ptr = 1, .type = i32, .offset = 0, .dims = {128}, .strides = {1}}, .dst = IDS, .sem = s});
    wait(w, {.sem = s});
    load(w, {.src = {.ptr = 0, .type = f32, .offset = 0, .dims = {128, 64},
                     .offsets = Offsets{.index = IDS, .values = ROWS}},
             .dst = TABLE_ROWS, .sem = s});
```

## Rows: Node and variant

Variant 0 is the node's ordinary row. Hand-written kernels use the others for short last tiles, one
`short_axis` bit per axis ([kernels](kernels.md#the-kernel-library)); a compiler uses them for
gem5's calls: call `c` of node `t` is row `t + count * c`.

## Loads and waits

A semaphore counts bytes. A load of `n` elements of `type` moves `togsim_bytes(n, type.bits)` =
ceil(n x bits / 8) bytes, rounded once per load (a gather's `n` is its tile's element count), and adds them
to its semaphore as its data arrives: each DRAM response adds the bytes of its elements, and the
load's responses add exactly its bytes. `wait(w, {.sem = s})` is the full wait: it waits for
every byte loaded on `s` and not yet consumed and consumes them, so a load right before its own
wait has its data before the next call, and loads that share one wait are in flight together.
Later loads may add to `s` again ([example](tutorial.md#2-loads-and-a-wait)).

- **A buffer a load fills is read only after a full wait** on that load's semaphore, called after
  the load: a wait whose `.bytes` are every byte loaded on the semaphore and not yet consumed. A
  gather or scatter reads its `offsets.index`, as a compute reads its `.reads`.
- **A partial wait**, `.bytes` less than that, holds the work-item only until that many bytes have
  arrived. It is allowed on a semaphore whose loads all fill one buffer, and that buffer is read
  only after a later full wait.
- **`.consume`** is 0 to `.bytes`. A wait that consumes less leaves the rest to the next wait on the
  semaphore, which may then have no load before it.
- **At its end a work-item's waited semaphores are at 0:** every byte loaded on a semaphore it waited
  is consumed. A semaphore that is never waited is not refused, and TOGSim warns about it once.
- A wait for more bytes than the semaphore can still count, or for none, is refused. A work-item
  makes up to 64 semaphores.

TOGSim checks these as it builds each work-item, before the work-item runs
([the refusals](tog-abi.md#what-gets-a-run-refused)); togsim.hpp computes the defaults.

## Runtime attributes

A work-item can read values the kernel's functional run computed from data: a DMA offset read from
a tensor, a trip count, a block table, the index tile of a gather. The run records them per
program as int64 **records**, keyed by the work-item's dispatch key and the attribute's id; TOGSim
loads them before it simulates ([files and checks](tog-abi.md#runtime-attributes)).

- Declare each as `Attribute{.id, .rank}` in `attributes` (generated code: the second list of
  `register_tog`). Ids are exactly 0 to n - 1, each once, at most 64; ranks are 0 to 8.
- A TOG with attributes dispatches every work-item with `.key`, the key the run recorded it under;
  a gridless one uses `{.key = 0}`.
- Read them with `scalar`, `element` and `extent`, which are free functions because generated code
  cannot call methods. A record of extent 0 is present and has no element; a loop to its extent
  runs no trip.
- A gather or scatter names the attribute in `Desc.offsets.values`: the record holds each tile
  element's position ([where a DMA element is](#where-a-dma-element-is)), its row `at` a box at
  least the tile's dims.
- Reads are pure: a body that reads a record calls the same calls every time.

The array walk of `tests/runtime_attribute/array_loop_tog.cpp`, a trip count and a block table per
work-item:

```text
static constexpr Attribute N{.id = 0, .rank = 0}, BLOCKS{.id = 1, .rank = 1};
static constexpr std::array attributes{N, BLOCKS};
    const int64_t trips = scalar(w, N);
    for (int64_t j = 0; j < trips; ++j) {
      const int64_t block = element(w, BLOCKS, j);
      load(w, {.src = {.ptr = 0, .type = f32, .offset = block * T * T, .dims = {T, T}, .strides = {T, 1}}, .dst = IN,
               .sem = ready});
      wait(w, {.sem = ready});
```

## Generated code

Generated code uses the same types and calls. EmitC has no base classes and no designated
initializers for run-time values, so a compiler registers a free entry function and builds
run-time structs with parenthesized initialization, in field order.

PyTorchSim's generator does not emit TOGs for this ABI yet, so this page quotes none of its
output. Its work-item and entry are free
functions, `static void tog_work_item(togsim::Item&, WorkItemArgs)` and
`static void tog_entry(togsim::Kernel&)`, and its keys are program ids. Lines of the forms
generated code takes, written for this page, not taken from a compiler's output:

```text
static const togsim::Buf BUF1 = {.id = 1};
static const togsim::Node NODE1 = {.id = 1, .count = 3};
static const togsim::Attribute ATTR0 = {.id = 0, .rank = 0};
  togsim::Semaphore v30 = togsim::semaphore(v1);
  togsim::Desc v34 = togsim::Desc(0, togsim::f32, v31, v32, v33);
  togsim::load(v1, togsim::Load(v34, BUF1, v30));
  togsim::wait(v1, togsim::Wait(v30, v35, 0));
  togsim::wait(v1, togsim::Wait(v30));
  togsim::compute(v1, {.node = NODE1, .variant = 1, .reads = {BUF0, BUF1}, .writes = {BUF0}});
  int64_t v12 = togsim::scalar(v1, ATTR0);
  togsim::Desc v40 = togsim::Desc(1, togsim::f32, v38, v32, togsim::Dims(), togsim::Offsets(BUF2, ATTR1, togsim::Dims(v20)));
static const bool tog = togsim::register_tog<tog_entry>({BUF0, BUF1}, {ATTR0, ATTR1});
```

## Refusals

At run time a broken rule prints `togsim.hpp: <message>` on stderr (`kernel <name>: ...` from
`shape`) and exits 1 before anything is simulated. Messages that explain themselves are not listed:

| Message | Cause |
|---|---|
| `two TOGs registered in one .so` | Two TOG structs, or a struct and a `register_tog`. |
| `a dispatch with a negative .spad` | A `.spad` below 0. |
| `a semaphore this work-item did not make with semaphore()` | A `Semaphore` another work-item made. |
| `a work-item without arguments was dispatched with some`, `a work-item was dispatched with other arguments` | The work-item and its `Args` disagree. |
| `a TOG with runtime attributes dispatches without .key` | A counted `dispatch` in a TOG that declares attributes. |
| `runtime attribute <id> is not declared` | A read of an id the list does not hold, or of another rank than the list gives it. |
| `scalar(w, a) of attribute <id> of rank <r>` | `scalar` of an array. |
| `element(w, a, i...) of attribute <id>: <k> indices for rank <r>` | Another count of indices than the rank. |
| `element(w, a, i...) of attribute <id>: index <v> on dim <d> outside its extent <x>` | An index past the record's extent. |
| `extent(w, a, d) of attribute <id>: dim <d> outside rank <r>` | |
| `a DMA gives both strides and offsets`, `a DMA gives neither strides nor offsets` | A `Desc` gives `strides` and `offsets`, or neither. |
| `a DMA gives another count of strides than of dims` | |
| `offsets on attribute <id> of rank <r>: <k> indices at and a <n>-dim tile` | `at` and the tile do not make up the record's rank. |
| `offsets on attribute <id> at [<at>]: index <v> on dim <d> outside its extent <x>` | `at` past the record's extent. |
| `offsets on attribute <id> at [<at>]: its row holds [<x>] positions, fewer than a [<y>] tile on dim <k>` | A dim of the tile is larger than the record's extent E_k. |
| `offsets on attribute <id> of a [<y>] tile: a dim of 0 or less` | |

A rule broken at compile time stops the build; these messages need a word:

| Message | Cause |
|---|---|
| `a TOG struct has a member void entry(togsim::Kernel&) const` | `entry` missing, or with another signature. |
| `non-constant condition for static assertion`, quoting the broken rule's `fail_("...")` line | A `buffers` entry has an id outside 0..1023 or a duplicate id. |
| `no matching function for call to 'dispatch<...>(togsim::{anonymous}::Kernel&, <brace-enclosed initializer list>)'` | A dispatch without `.spad` (or a keyed one without `.key`). |
| `a work-item's arguments are a struct of int64_t fields` | `Args` is not an aggregate, or its size or alignment is not that of `int64_t` fields (an `int32_t` field, say). Field types are not checked: a lone `double` passes. |
| `non-constant condition for static assertion`, quoting `fail_("an attribute id outside 0..63")`, `fail_("attribute ids are not 0..n-1 once each")` or `fail_("an attribute of rank outside 0..8")` | An `attributes` entry breaks a [declaration rule](#runtime-attributes). Through `register_tog` the same rules are checked when the `.so` is loaded, and print `togsim.hpp: <rule>`. |

TOGSim refuses some runs itself: [what gets a run refused](tog-abi.md#what-gets-a-run-refused), and
[a record that is missing or not the TOG's](tog-abi.md#what-togsim-checks).
