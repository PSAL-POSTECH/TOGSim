#!/usr/bin/env python3
"""compare.py <results> [--golden golden.tsv] [--summary <markdown file>]: check run.sh's results against the golden.

<results> is a directory searched for result.txt files (run.sh's <out>, or the CI artifacts merged). Prints one row per
point of the golden (point, golden cycles, simulated cycles, sim/golden, wall seconds), then per suite the number of
points, of changed ones and of failed ones and the geomean of sim/golden, then the overall geomean. --summary appends
the same as markdown (CI passes $GITHUB_STEP_SUMMARY). Exits 1 if a point's cycles differ from its golden, or a point
failed to run, has no result, or has a result but no golden; the points are listed last."""
import argparse
import math
import pathlib
import sys
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent


def read_golden(path):
    golden = {}
    for line in path.read_text().splitlines():
        if line.strip():
            point, cycles = line.split("\t")
            golden[point] = int(cycles)
    return golden


def read_results(root):
    """point -> (rc, cycles or None, sim_s) from every '<point> rc=.. T_sim_cycles=.. sim_s=..' line."""
    results = {}
    for f in sorted(pathlib.Path(root).rglob("result.txt")):
        for line in f.read_text().splitlines():
            point, *fields = line.split()
            kv = dict(field.split("=", 1) for field in fields)
            cycles = kv.get("T_sim_cycles", "NA")
            results[point] = (kv.get("rc", "NA"), int(cycles) if cycles.isdigit() else None, kv.get("sim_s", "NA"))
    return results


def geomean(ratios):
    return math.exp(sum(math.log(r) for r in ratios) / len(ratios)) if ratios else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--golden", type=pathlib.Path, default=HERE / "golden.tsv")
    ap.add_argument("--summary", type=pathlib.Path)
    args = ap.parse_args()
    golden, results = read_golden(args.golden), read_results(args.results)

    rows, bad = [], []
    for point, want in golden.items():
        rc, got, sim_s = results.get(point, ("missing", None, "-"))
        if got is not None and rc == "0":
            ratio = got / want
            status = "ok" if got == want else "CHANGED"
        else:
            ratio, status = None, "FAILED" if rc != "missing" else "MISSING"
        rows.append((point, want, got, ratio, sim_s, status, rc))
        if status != "ok":
            bad.append(f"{point} {status} (golden {want}, sim {got if got is not None else 'NA'}, rc={rc})")
    for point in sorted(set(results) - set(golden)):
        got = results[point][1]
        bad.append(f"{point} NO_GOLDEN (sim {got if got is not None else 'NA'}, rc={results[point][0]})")

    suites = defaultdict(list)
    for row in rows:
        suites[row[0].split("/", 1)[0]].append(row)
    suite_rows = [(suite, len(rs), sum(r[5] == "CHANGED" for r in rs), sum(r[5] in ("FAILED", "MISSING") for r in rs),
                   geomean([r[3] for r in rs if r[3] is not None])) for suite, rs in suites.items()]
    overall = geomean([r[3] for r in rows if r[3] is not None])
    measured = sum(r[3] is not None for r in rows)

    fmt = lambda v: "NA" if v is None else str(v)
    width = max(len(r[0]) for r in rows)
    print(f"{'point':<{width}}  {'golden':>12}  {'sim':>12}  {'sim/golden':>10}  {'sim_s':>6}  status")
    for point, want, got, ratio, sim_s, status, _ in rows:
        print(f"{point:<{width}}  {want:>12}  {fmt(got):>12}  {fmt(ratio and f'{ratio:.6f}'):>10}  {sim_s:>6}  {status}")
    print()
    print(f"{'suite':<12}  {'points':>6}  {'changed':>7}  {'failed':>6}  geomean sim/golden")
    for suite, n, changed, failed, gm in suite_rows:
        print(f"{suite:<12}  {n:>6}  {changed:>7}  {failed:>6}  {gm:.6f}")
    print(f"\noverall geomean sim/golden: {overall:.6f} over {measured} of {len(rows)} points")
    if bad:
        print(f"\n{len(bad)} point(s) changed or failed:")
        print("\n".join(f"  {b}" for b in bad))
    else:
        print(f"\nALL {len(rows)} points match the golden")

    if args.summary:
        md = ["## Cycle regression", "",
              f"**{'ALL ' + str(len(rows)) + ' points match the golden' if not bad else str(len(bad)) + ' point(s) changed or failed'}**"
              f" — overall geomean sim/golden {overall:.6f} over {measured} of {len(rows)} points", "",
              "| suite | points | changed | failed | geomean sim/golden |", "|---|---:|---:|---:|---:|",
              *[f"| {s} | {n} | {c} | {f} | {gm:.6f} |" for s, n, c, f, gm in suite_rows], ""]
        if bad:
            md += ["### Changed or failed", "", *[f"- `{b}`" for b in bad], ""]
        md += ["<details><summary>Every point</summary>", "",
               "| point | golden | sim | sim/golden | sim_s | status |", "|---|---:|---:|---:|---:|---|",
               *[f"| {p} | {w} | {fmt(g)} | {fmt(r and f'{r:.6f}')} | {s} | {st} |" for p, w, g, r, s, st, _ in rows],
               "", "</details>", ""]
        with args.summary.open("a") as f:
            f.write("\n".join(md))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
