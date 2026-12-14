"""systolic_array_split with a segment TOG: a compute's TPUV6E_MXU.rows rows are spread over the arrays of its core, and
what the split refuses, most of it before any TOG is loaded: a unit table or a config it cannot read."""
from pathlib import Path

from togtest import MIB, Case, read_table

CYCLES_DIR = Path(__file__).resolve().parents[1] / "cycles"
TOG = CYCLES_DIR / "state_stored_each_trip_tog.cpp"
GEMM512 = CYCLES_DIR / "gemm512_tog.cpp"
MATMUL_TILE = 5
GEMM512_CYCLES = [183, 16, 6, 14, 51, 1589]
GEMM512_UNITS = read_table(CYCLES_DIR / "gemm512_units.tsv")
UNITS = [(0, "TPUV6E_MXU.rows", "rows", 1, 512), (0, "Vpu", "cycles", 1, 50)]
REFUSED = {
    "refused.unit_table_without_array_unit": dict(
        saying="systolic_array_split: the unit table has no array unit TPUV6E_MXU.rows", exit=1, units=UNITS[1:]),
    "refused.array_unit_named_without_split": dict(
        saying="systolic_array_unit: MSA is ignored without systolic_array_split: round_robin", exit=134,
        systolic_array_split="none", systolic_array_unit="MSA"),
    "refused.split_without_array_unit": dict(
        saying="systolic_array_split: round_robin (the default) needs systolic_array_unit", exit=134,
        systolic_array_unit=None),
    "refused.array_unit_empty": dict(
        saying='systolic_array_unit: "" is not a name', exit=134, systolic_array_unit='""'),
    "refused.array_unit_null": dict(
        saying="systolic_array_unit: ~ is not a name", exit=134, systolic_array_unit="~"),
    "refused.split_without_unit_table": dict(
        saying="give --unit_table, or set systolic_array_split: none", exit=1, units=None),
    "refused.spread_exceeds_one_array": dict(
        saying="computes tile id 0, whose unit table row admits 128 rows to TPUV6E_MXU.rows, and the unit "
               "takes 100 in the tile's 100 cycles (1 per cycle)", exit=1, num_systolic_array_per_core=4, cycles=100,
        units=[(0, "TPUV6E_MXU.rows", "rows", 1, 128), (0, "Vpu", "cycles", 1, 50)]),
}


def replay(t, cycles=600, units=UNITS, **machine):
    """A segment TOG of tests/cycles/ (compute_type 0, two work-items of four computes) on tpuv6e (2 arrays
    per core, 128 lanes) with `machine` set: its one tile runs `cycles`, `units` is the unit table."""
    return t.simulate(t.tog(TOG, tensors=(MIB, MIB)), t.machine(**machine), [cycles], units)


def computes_split_over_two_arrays(t):
    """The control of the refusals: every compute states 344 = 600 - 512 + 512/2 cycles (Core::split_compute_cycles)."""
    run = replay(t).expect_ok()
    seen = [c.cycles for c in run.computes()]
    if seen != [344] * 8:
        run.fail(f"expected the eight computes to run 344 cycles each (600 - 512 + 512/2), got {seen}")


def empty_unit_table_runs(t):
    """An empty unit table names no unit, so nothing is split: every compute runs its 600 cycles."""
    run = replay(t, units=[]).expect_ok()
    if [c.cycles for c in run.computes()] != [600] * 8:
        run.fail(f"expected the eight computes to run 600 cycles each, got {[c.cycles for c in run.computes()]}")


def refused(saying, exit, **given):
    """The run is refused with `saying` and that exit status: 1, or 134 when the config is rejected (an abort)."""
    return lambda t: replay(t, **given).expect_refused(saying, exit)


def gemm512(t, cycles=GEMM512_CYCLES, units=GEMM512_UNITS, **machine):
    """tests/cycles/gemm512_tog.cpp, one work-item, on tpuv6e (2 arrays per core, 128 lanes) with `machine` set;
    `cycles` are those of tiles 0-5, `units` the unit table (tile 5: 1024 TPUV6E_MXU.rows rows, 201 Vpu cycles)."""
    return t.simulate(t.tog(GEMM512, shape=(1, 1)), t.machine(**machine), cycles, units)


def admitted(tile, unit, count, units=GEMM512_UNITS):
    """`units` (GEMM512_UNITS) with the admitted count of (tile, unit) set to `count`."""
    hit = [r for r in units if r[:2] == [str(tile), unit]]
    assert len(hit) == 1, f"gemm512_units.tsv has {len(hit)} rows for tile {tile} unit {unit}"
    return [r[:4] + [str(count)] if r is hit[0] else r for r in units]


def matmul_cycles(cycles):
    return GEMM512_CYCLES[:MATMUL_TILE] + [cycles]


GEMM512_SPLIT = {
    "matmul_over_two_arrays": dict(
        matmul=1077, why="1589 - 1024 + 1024/2"),
    "one_subtile_is_not_split": dict(
        matmul=1589, why="128 rows are one subtile, N_eff 1", units=admitted(MATMUL_TILE, "TPUV6E_MXU.rows", 128)),
    "vector_unit_bounds_the_split": dict(
        matmul=1265, why="1589 - 1024 + 700, Vpu 700 > 1024/2", units=admitted(MATMUL_TILE, "Vpu", 700)),
    "shorter_matmul_over_two_arrays": dict(
        matmul=588, why="1100 - 1024 + 1024/2", cycles=matmul_cycles(1100)),
}
OVER_ONE_ARRAY = dict(
    saying="computes tile id 5, whose unit table row admits 128 rows to TPUV6E_MXU.rows, and the unit takes 100 in the "
           "tile's 100 cycles (1 per cycle)",
    exit=1, num_systolic_array_per_core=4, cycles=matmul_cycles(100),
    units=admitted(MATMUL_TILE, "TPUV6E_MXU.rows", 128, admitted(MATMUL_TILE, "Vpu", 100)))
GEMM512_REFUSED = {
    "refused.spread_exceeds_one_array": OVER_ONE_ARRAY,
    "refused.spread_exceeds_one_array.icnt_32_ports_at_1751_mhz": dict(
        OVER_ONE_ARRAY, icnt_injection_ports_per_core=32, core_freq_mhz=1751),
    "refused.spread_exceeds_one_array.icnt_32_ports_at_1751_mhz_statistics_every_100_cycles": dict(
        OVER_ONE_ARRAY, icnt_injection_ports_per_core=32, core_freq_mhz=1751, core_stats_print_period_cycles=100),
    "refused.spread_exceeds_one_array.statistics_every_10000_cycles": dict(
        OVER_ONE_ARRAY, core_stats_print_period_cycles=10000),
}


def gemm512_split(matmul, why, **given):
    """The matmul (tile 5) states `matmul` as its compute_cycle: cc - B_sys + max(B_sys / N_eff, the other units' B),
    B_sys the TPUV6E_MXU.rows rows, N_eff = min(arrays, ceil(rows / lanes)) (Core::split_compute_cycles); tiles 0-4
    admit no array rows and keep their cycles."""
    def case(t):
        run = gemm512(t, **given).expect_ok()
        cycles = given.get("cycles", GEMM512_CYCLES)
        expected = sorted(set(cycles[:MATMUL_TILE]) | {matmul})
        seen = sorted({c.cycles for c in run.computes()})
        if seen != expected:
            run.fail(f"expected the computes to run {expected} cycles (the matmul {matmul}: {why}), got {seen}")
    return case


def gemm512_refused(saying, exit, **given):
    """The TOG is refused with `saying` and that exit status while it is loaded: no instruction is traced."""
    def case(t):
        run = gemm512(t, **given).expect_refused(saying, exit)
        if run.events():
            run.fail("expected the refusal before anything was simulated, found instruction trace lines")
    return case


CASES = [Case("computes_split_over_two_arrays", computes_split_over_two_arrays),
         Case("empty_unit_table_runs", empty_unit_table_runs)] + [
    Case(name, refused(**how)) for name, how in REFUSED.items()] + [
    Case(f"gemm512.{name}", gemm512_split(**how)) for name, how in GEMM512_SPLIT.items()] + [
    Case(f"gemm512.{name}", gemm512_refused(**how)) for name, how in GEMM512_REFUSED.items()]
