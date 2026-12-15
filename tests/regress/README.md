# Cycle regression

The `regress` workflow (`.github/workflows/regress.yml`) runs on every push to `main` and by hand
(`workflow_dispatch`). It simulates each point of `golden.tsv` with the Simulator built from the
commit and compares its `Total execution cycles` with the golden. A point is one kernel's TOG with its
measured tile cycles, run on `configs/tpuv6e.yml` with `--dram_threads 8`. The job fails if any
point's cycles differ from its golden, or a point fails to compile or run, has no result, or has a
result but no golden; the run summary lists those points, the cycles and sim/golden of every point,
and the geomean of sim/golden per suite and over all points.

| File | What it is |
|---|---|
| `golden.tsv` | One line per point: `<suite>/<point>`, a tab, its total cycles. |
| `inputs.tar.xz`, `inputs.tar.xz.sha256` | The points: `inputs/<suite>/<point>/` with `tog.cpp`, `tog_rows.txt`, `tog_tile_cycles.tsv`, `empty_units.tsv` and `tog_tensor_bytes.txt`. |
| `run.sh` | Checks the sha256, unpacks the points, simulates those given (all of `golden.tsv` without any) and writes one result line per point. |
| `compare.py` | Reads the result lines, prints the table and the geomeans, exits 1 on a change or a failure. |

## Running it

After a build (`build/bin/Simulator`), on 8 cores:

```bash
tests/regress/run.sh /tmp/regress helion146/add_256x1024_16x1024 helion146/rms_norm_256x1024_256
python3 tests/regress/compare.py /tmp/regress
```

Without point names `run.sh` runs all of `golden.tsv`, `nproc / 8` points at a time. It unpacks the
points to `<out>/inputs/`; `REGRESS_INPUTS` names an unpacked inputs directory to use instead, `SIM`
another Simulator, `REGRESS_THREADS` the `--dram_threads` (cycles do not depend on it). In
`compare.py`, a point of `golden.tsv` without a result counts as missing, and a result without a line
in `golden.tsv` fails too.

## When a change is meant to move cycles

Update `golden.tsv` in the same pull request as the change: rerun the points the change moves (or all),
and write each new total into its line. The `regress` run on `main` after the merge then passes. To add
or replace points, rebuild `inputs.tar.xz` (`tar --sort=name --mtime=@0 --owner=0 --group=0
--numeric-owner -cf - inputs | xz -9e -T1`), rewrite `inputs.tar.xz.sha256` (`sha256sum inputs.tar.xz`)
and give every point its line in `golden.tsv`, in one pull request.
