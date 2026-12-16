# Examples

Hand-written TOGs that the [tutorial](../docs/tutorial.md) walks through, one step
each, written against `include/togsim.hpp` (TOGSim 2.0.0). Build TOGSim first, then from the
repository root:

```bash
examples/run.sh            # every example
examples/run.sh hello      # one of them
```

`run.sh` echoes each command it runs after `+` and prints the result lines of each log without
their timestamp. `<name>/expected.txt` is that output, and `tests/examples/` checks it on every
test run.

| Directory | What it shows | `Total execution cycles` of its first run |
|---|---|---|
| `hello/` | The smallest TOG: one load, its wait, one compute, one store, and the three files a run needs. Its last run prints a whole log. | 2435 |
| `async_barrier/` | Two loads and the one wait for both. `-DWAIT_EACH` waits for each load before the next, `-DTWO_STEPS` a variant where the two forms differ. | 2477 |
| `tiles/` | A kernel that dispatches a grid of work-items from `tog_shape_args.txt`: on one, two and four cores, and with half the DRAM channels. | 8187 |
| `gemm/` | A GEMM-like work-item: two kinds of compute, an accumulator, and the unit table's rows, with and without a unit table. | 6206 |
| `session/` | Two kernels launched from a command stream (`--models_list`), on one partition and on two. | 5168 |
| `mistakes/` | What TOGSim and togsim.hpp refuse, with the message of each of 15 refusals; two mistakes TOGSim only warns about; a consumer called before its producer. | 2435 |
| `send/` | Core-to-core sends on four cores: core 0 sends one slice to cores 1-3, then every core sends its slice to the other three, once as one multicast send and once as three unicast sends; each on a simple interconnect and on a booksim line of four routers. | 241 |
| `minimal.yml` | A machine config that needs no other file. | |

To add an example, add a directory with its sources and inputs, a function of the directory's name
in `run.sh`, and that name to the `EXAMPLES` list at the top of `run.sh`; then pin its output with
`examples/run.sh <name> > examples/<name>/expected.txt`.

Building leaves `*.so` and `*.gen.*` files beside the sources; they are ignored by git.
