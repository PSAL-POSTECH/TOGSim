#!/bin/bash
# tests/regress/run.sh <out> [<suite>/<point> ...]: simulate regression points with this tree's Simulator.
#
# The points are inputs.tar.xz beside this script, unpacked (after its sha256 is checked) to <out>/inputs/; each is
# <suite>/<point>/ (tog.cpp, tog_rows.txt, tog_tile_cycles.tsv, empty_units.tsv, tog_tensor_bytes.txt). Its TOG is
# compiled against include/ and run on configs/tpuv6e.yml; the result is one line in
# <out>/results/<suite>/<point>/result.txt:
#   <suite>/<point> rc=<exit status or COMPILE_FAIL> T_sim_cycles=<cycles or NA> sim_s=<wall seconds>
# and the same line on stdout. Work files go to <out>/work/<suite>/<point>/ and are removed when the point ran (kept
# when it did not, with the compiler's errors and the simulator's log, for a local rerun).
# Without points, every point of golden.tsv runs. compare.py checks the results against golden.tsv.
#
# Environment: REGRESS_INPUTS (an unpacked inputs directory to use instead), SIM (the Simulator), REGRESS_THREADS
# (--dram_threads, 8), REGRESS_JOBS (points run at once, nproc / REGRESS_THREADS).
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
export REPO
export SIM=${SIM:-$REPO/build/bin/Simulator}
export THREADS=${REGRESS_THREADS:-8}
JOBS=${REGRESS_JOBS:-$(( $(nproc) / THREADS ))}; (( JOBS > 0 )) || JOBS=1
OUT=${1:?usage: run.sh <out> [<suite>/<point> ...]}; shift
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); export OUT
[ -x "$SIM" ] || { echo "run.sh: no Simulator at $SIM: build first" >&2; exit 2; }
if [ -n "${REGRESS_INPUTS:-}" ]; then
  INPUTS=$REGRESS_INPUTS
else
  (cd "$REPO/tests/regress" && sha256sum --quiet -c inputs.tar.xz.sha256) || { echo "run.sh: inputs.tar.xz fails its sha256" >&2; exit 2; }
  rm -rf "$OUT/inputs"; tar -xJf "$REPO/tests/regress/inputs.tar.xz" -C "$OUT"; INPUTS=$OUT/inputs
fi
[ -d "$INPUTS" ] || { echo "run.sh: no inputs directory $INPUTS" >&2; exit 2; }
export INPUTS

run_point() {
  p=$1; i=$INPUTS/$p; w=$OUT/work/$p; r=$OUT/results/$p
  mkdir -p "$w" "$r"
  # A TOG names its row file inputs/<suite>/<point>/tog_rows.txt; point it at this inputs directory.
  sed -E "s#\"[^\"]*/$p/tog_rows\.txt\"#\"$i/tog_rows.txt\"#" "$i/tog.cpp" > "$w/tog.cpp"
  if ! g++ -std=c++20 -shared -fPIC -O1 -I"$REPO/include" "$w/tog.cpp" -o "$w/tog.so" 2> "$w/compile.err"; then
    echo "$p rc=COMPILE_FAIL T_sim_cycles=NA sim_s=0" | tee "$r/result.txt"; return
  fi
  cp -f "$i/tog_tensor_bytes.txt" "$w/"   # read beside the .so
  t0=$(date +%s)
  # The config names the ramulator config relative to build/.
  (cd "$REPO/build" && LD_LIBRARY_PATH="$(dirname "$SIM")/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$SIM" --dram_threads "$THREADS" --config "$REPO/configs/tpuv6e.yml" --tog_so "$w/tog.so" \
    --cycle_table "$i/tog_tile_cycles.tsv" --unit_table "$i/empty_units.tsv" > "$w/sim.log" 2>&1)
  rc=$?; s=$(( $(date +%s) - t0 ))
  c=$(grep -a "Total execution cycles" "$w/sim.log" | awk '{print $NF}')
  echo "$p rc=$rc T_sim_cycles=${c:-NA} sim_s=$s" | tee "$r/result.txt"
  [ "$rc" = 0 ] && [ -n "$c" ] && rm -rf "$w"
}
export -f run_point

if [ $# -gt 0 ]; then printf '%s\n' "$@"; else cut -f1 "$REPO/tests/regress/golden.tsv"; fi |
  xargs -P "$JOBS" -I{} bash -c 'run_point "$1"' _ {}
