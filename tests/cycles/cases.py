"""Total execution cycles of fixed hand-written TOGs on tpuv6e: the number TOGSim exists to report, as goldens.
A golden moves only with a deliberate change to the timing model, a shipped config or a submodule; say which.
A core runs one compute at a time, and two cores run side by side."""
from pathlib import Path

from togtest import Case, read_table

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent
GEMM512_CYCLES = [183, 16, 6, 14, 51, 1589]
GEMM512_UNITS = read_table(HERE / "gemm512_units.tsv")
GOLDEN = {
    "two_async_loads_and_a_barrier": dict(
        total=901, tog="semaphore/barrier_waits_both_loads_tog.cpp", cycles=[200],
        machine=dict(systolic_array_split="none")),
    "piecewise_loads_and_stores": dict(
        total=2053, tog="cycles/piecewise_fill_tog.cpp", cycles=[200], machine=dict(systolic_array_split="none")),
    "indirect_store_with_offsets_0": dict(
        total=647, tog="cycles/indirect_store_tog.cpp", cycles=[200],
        machine=dict(systolic_array_split="none"), records={(0, 0): [0] * 64, (1, 0): [0] * 64}),
    "computes_split_over_two_arrays": dict(
        total=2993, tog="cycles/state_stored_each_trip_tog.cpp", cycles=[600], compute=344,
        units=[(0, "TPUV6E_MXU.rows", "rows", 1, 512), (0, "Vpu", "cycles", 1, 50)], machine=dict()),
}


def golden(total, tog, cycles, machine, units=None, compute=None, records=None):
    """The TOG (a segment TOG of this or another directory) replays to `total` cycles; with `compute`, every compute states
    that many cycles (600 - 512 + 512/2 under the default systolic_array_split, for a compute_type 0 tile); `records`
    are its runtime attributes."""
    def case(t):
        run = t.simulate(t.tog(TESTS / tog), t.machine(**machine), cycles, units,
                         attributes=None if records is None else t.attributes(records))
        run.expect_total_cycles(total)
        seen = sorted({c.cycles for c in run.computes()})
        if compute is not None and seen != [compute]:
            run.fail(f"expected every compute to run {compute} cycles, got {seen}")
    return case


def gemm512(t, grid=(1, 1), cycles=GEMM512_CYCLES, units=GEMM512_UNITS, **machine):
    """The gemm512 TOG as a `grid` of work-items on tpuv6e (2 arrays per core, 128 lanes) with `machine` set;
    `cycles` are those of tiles 0-5, `units` the unit table (tile 5: 1024 TPUV6E_MXU.rows rows, 201 Vpu cycles)."""
    return t.simulate(t.tog(HERE / "gemm512_tog.cpp", shape=grid), t.machine(**machine), cycles, units)


def two_computes_one_load(t, cycles, **machine):
    """Two work-items, each one load feeding two independent computes: tile 0 `cycles`, tile 1 100; no array split."""
    return t.simulate(t.tog(HERE / "two_computes_one_load_tog.cpp"), t.machine(systolic_array_split="none", **machine),
                      cycles=[cycles, 100])


def expect_one_compute_per_core(run):
    """The run finished, computes ran, and no two compute windows of one core overlap."""
    run.expect_ok()
    ran = sorted(c for c in run.computes() if c.cycles > 0)
    clash = [(a, b) for a, b in zip(ran, ran[1:]) if a.core == b.core and b.start < a.finish]
    if not run.computes() or clash:
        run.fail(f"expected the computes of a core one at a time, got {len(run.computes())} computes, "
                 f"{len(clash)} overlapping{f', e.g. {clash[0][0]} and {clash[0][1]}' if clash else ''}")
    return ran


def one_compute_per_core(total, run, **how):
    """`run`(t, **how) computes one at a time per core and replays to `total` cycles, a golden."""
    def case(t):
        replayed = run(t, **how)
        expect_one_compute_per_core(replayed)
        replayed.expect_total_cycles(total)
    return case


def two_cores_run_side_by_side(t):
    """On two cores each core still runs one compute at a time, and the two cores' windows overlap."""
    run = two_computes_one_load(t, 300, num_cores=2)
    ran = expect_one_compute_per_core(run)
    cores = sorted({c.core for c in ran})
    side_by_side = any(a.core != b.core and a.start < b.finish and b.start < a.finish for a in ran for b in ran)
    if cores != [0, 1] or not side_by_side:
        run.fail(f"expected computes on cores [0, 1] with overlapping windows, got cores {cores}, "
                 f"cross-core overlap {side_by_side}")


ONE_COMPUTE_PER_CORE = {
    "gemm512_one_work_item": dict(total=12597, run=gemm512, systolic_array_split="none"),
    "gemm512_two_work_items": dict(total=16450, run=gemm512, grid=(2, 1), systolic_array_split="none"),
    "independent_computes_of_one_load": dict(total=300864, run=two_computes_one_load, cycles=150000),
}

CASES = [Case(name, golden(**how)) for name, how in GOLDEN.items()] + [
    Case(f"one_compute_per_core.{name}", one_compute_per_core(**how)) for name, how in ONE_COMPUTE_PER_CORE.items()] + [
    Case("one_compute_per_core.two_cores_run_side_by_side", two_cores_run_side_by_side)]
