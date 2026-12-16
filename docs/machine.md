# Machine configuration

A machine config is a flat YAML file. `examples/minimal.yml` has every required key and depends on
no other file:

```yaml
num_cores: 1
core_freq_mhz: 1000
core_stats_print_period_cycles: 0

dram_type: simple
dram_channels: 1
dram_latency: 10
dram_stats_print_period_cycles: 0

icnt_type: simple
icnt_freq_mhz: 1000
icnt_latency_cycles: 1
```

`configs/` ships 7 machines, named after the TPU they model, with `_booksim`
for the BookSim2 interconnect and `_8x8`, `_32x32` for the small arrays. `tpuv6e.yml` has
128 lanes, one core and the simple interconnect. [docs/config-keys.md](config-keys.md) lists every key with its
default, and all 7 configs.

## The knobs

| Question | Keys | Effect |
|---|---|---|
| How many cores, and how are kernels spread over them? | `num_cores`; `num_partition`, `partition: {core_<i>: <id>}` | A kernel's work-items go round-robin over the cores of its partition. All cores are in partition 0 unless `partition` says otherwise. |
| How fast is the core clock? | `core_freq_mhz` | Totals are in cycles of this clock. DRAM and the interconnect tick at their own `dram_freq_mhz` and `icnt_freq_mhz`. |
| How large is the scratchpad? | `vpu_spad_size_kb_per_lane` (none: unlimited) | Refuses a dispatch whose `.spad` is more, and a kernel's inflight whose spads do not fit; for a kernel that states no inflight, decides whether one or two work-items are in flight. |
| Which DRAM model? | `dram_type`: `ramulator2` with `ramulator_config_path`, or `simple` with `dram_latency`; `dram_channels` | Ramulator2 models the device its file describes. `simple` answers every request after a fixed latency, optionally under a bandwidth cap. |
| Is there an L2 cache in front of DRAM? | `l2d_type`: `nocache` (default) or `datacache` with `l2d_config` | A TOG marks no address cacheable. The totals of the hello, tiles, gemm and async_barrier examples on tpuv6e are the same with either value. |
| Which interconnect between cores and DRAM? | `icnt_type`: `simple` with `icnt_latency_cycles`, or `booksim2` with `booksim_config_path`; `icnt_injection_ports_per_core` (default 1) | The ports per core are how many DRAM requests a core can send per cycle. |
| How chatty is the log? | `core_stats_print_period_cycles`, `dram_stats_print_period_cycles` | 0 turns the periodic blocks off. They do not change the timing. |

A key TOGSim does not read is named in a `[warning]` line.

**The array is not a key.** TOGSim models no systolic array: what a compute costs comes from the
cycle table, and what its units did from the unit table. `vpu_num_lanes` is read by the frontend,
which takes it as `SA`; TOGSim only checks `core_spad_size_kb` against it. To model another array,
supply the two tables for it. The arrays are the coprocessor model's `coprocessor.tpu_mxu_units`, and
`systolic_array_unit` is read by the compiler and the power model, not by TOGSim ([config-keys.md](config-keys.md#read-by-the-compiler-not-by-togsim)).

## Changing the machine

The shipped configs name their Ramulator2 and BookSim2 files relative to themselves
(`../configs/ramulator2_configs/...`), so a copy made elsewhere exits 255. Make that path absolute
while you change a key:

```bash
g++ -std=c++20 -shared -fPIC -O1 -Iinclude examples/tiles/tiles_tog.cpp -o examples/tiles/tog.so
sed -e "s#: \.\./configs/#: $PWD/configs/#" -e 's/^num_cores: .*/num_cores: 2/' \
  configs/tpuv6e.yml > build/two_cores.yml
build/bin/Simulator --config build/two_cores.yml --tog_so examples/tiles/tog.so \
  --cycle_table examples/tiles/tog_tile_cycles.tsv --unit_table examples/tiles/tog_unit_table.tsv | tail -n 1
```

```text
[2026-10-12 14:29:13.593] [info] Total execution cycles: 4815
```

The `sed` changes a key the base config has. A key it lacks is appended instead:
`echo 'dram_num_partitions: 2' >> build/my.yml`.

**Sweeping a knob** is the same command in a loop. The tiles kernel on one, two and four cores:

```bash
for n in 1 2 4; do
  sed -e "s#: \.\./configs/#: $PWD/configs/#" -e "s/^num_cores: .*/num_cores: $n/" \
    configs/tpuv6e.yml > build/cores_$n.yml
  build/bin/Simulator --config build/cores_$n.yml --tog_so examples/tiles/tog.so \
    --cycle_table examples/tiles/tog_tile_cycles.tsv --unit_table examples/tiles/tog_unit_table.tsv \
    | awk -v n=$n '/Total execution cycles/ { print "num_cores", n, $NF }'
done
```

```text
num_cores 1 8187
num_cores 2 4815
num_cores 4 3080
```

Before and after, for the knobs the examples turn (all on tpuv6e, one key changed):

| Example | Key changed | Before | After | What the trace shows |
|---|---|---|---|---|
| tiles (8 work-items) | `num_cores: 1` to `2` | 8187 | 4815 | Four work-items per core. |
| tiles | `num_cores: 1` to `4` | 8187 | 3080 | Two work-items per core. |
| tiles | `dram_channels: 32` to `16` | 8187 | 8239 | The first two computes start as before, at 1011 and 1611; the third at 2779 instead of 2663. |

`examples/run.sh` makes these copies with its `machine` function and prints one
`# <copy>: <base> with <key>` line for each.
