"""A compute blocks its work-item until it finishes: a compute issued at t with c cycles lets its work-item's next
instruction issue at t+c, the cycle another work-item's compute could take the unit. A load after it issues the cycle
it ends, a load before it runs beside it, a store of its output follows it, two computes in a row run back to back
with no cycle between, and a compute of 0 cycles blocks nothing. Another work-item on the core is not blocked: its
load issues while the compute runs, and its compute waits only for the core's one compute unit. A work-item ends in
the cycle its last instruction finishes, whether or not another issued in it, and the next one enters then. A buffer
id outside 0..1023 is refused."""
from togtest import Case

RAW, API = "blocking_tog.cpp", "blocking_api_tog.cpp"


def replay(t, tog, *defines):
    """`tog` on tpuv6e: tile 0 computes 500 cycles, tile 1 200, tile 2 none."""
    tensors = (1024,) if tog == RAW else (4096,)
    return t.simulate(t.tog(tog, defines, tensors=tensors), t.machine(),
                      cycles=[500, 200, 0])


def issued(run, opcode):
    """The cycle of every INST_ISSUED line of `opcode`, in log order."""
    return [e.cycle for e in run.events() if e.tag == "INST_ISSUED" and e.opcode == opcode]


def expect(run, what, seen, wanted):
    if seen != wanted:
        run.fail(f"expected {what} {wanted}, got {seen}")


def finished(run, opcode):
    """The cycle of every INST_FINISHED line of `opcode`, in log order."""
    return [e.cycle for e in run.events() if e.tag == "INST_FINISHED" and e.opcode == opcode]


def load_after_a_compute_waits_for_it(t):
    """The load after compute 0 (500 cycles) issues 500 cycles after it, the cycle it ends."""
    run = replay(t, RAW).expect_ok()
    [c], [l] = issued(run, "COMP"), issued(run, "MOVIN")
    expect(run, "the load to issue 500 cycles after the compute, at", l, c + 500)


def load_before_a_compute_overlaps_it(t):
    """The compute issues the cycle after the load before it, and the wait after the compute issues the cycle the
    compute ends."""
    run = replay(t, RAW, "LOAD_FIRST").expect_ok()
    [l], [c] = issued(run, "MOVIN"), issued(run, "COMP")
    expect(run, "the compute to issue the cycle after the load, at", c, l + 1)
    expect(run, "the wait to issue at", issued(run, "MEMORY_BAR"), [c + 500])


def two_computes_run_back_to_back(t):
    """Compute 1 (200) issues the cycle compute 0 ends, with no cycle between them, and the load the cycle compute 1
    ends."""
    run = replay(t, RAW, "TWO").expect_ok()
    [c0, c1], [l] = issued(run, "COMP"), issued(run, "MOVIN")
    expect(run, "the second compute and the load to issue at", [c1, l], [c0 + 500, c0 + 700])


def a_zero_cycle_compute_blocks_nothing(t):
    """Compute 2 (0 cycles) finishes at issue and takes no issue slot: the load issues the cycle after its work-item
    enters, as the first instruction of a work-item does."""
    run = replay(t, RAW, "ZERO").expect_ok()
    [(e, _, _)] = run.core_lines("TILE_SCHEDULED")
    expect(run, "the load to issue at", issued(run, "MOVIN"), [e + 1])


def another_work_item_is_not_blocked(t):
    """Work-item 1's load issues the cycle after work-item 0's compute 0 and its wait finishes while compute 0 runs;
    its compute 1 takes the compute unit the cycle compute 0 ends."""
    run = replay(t, RAW, "TWO_ITEMS").expect_ok()
    [c0, c1], [l] = issued(run, "COMP"), issued(run, "MOVIN")
    expect(run, "the load to issue the cycle after compute 0, at", l, c0 + 1)
    [w] = finished(run, "MEMORY_BAR")
    if not c0 < w < c0 + 500:
        run.fail(f"expected the wait to finish while compute 0 runs ({c0}..{c0 + 500}), got {w}")
    expect(run, "compute 1 to issue at", c1, c0 + 500)


def api_store_follows_the_compute(t):
    """Through togsim.hpp: the load issues the cycle the compute ends, and the store the cycle the load's wait finishes."""
    run = replay(t, API).expect_ok()
    [c], [l], [s] = issued(run, "COMP"), issued(run, "MOVIN"), issued(run, "MOVOUT")
    [w] = finished(run, "MEMORY_BAR")
    expect(run, "the load to issue at", l, c + 500)
    expect(run, "the store to issue the cycle the wait finishes, at", s, w)


def api_load_before_the_compute(t):
    """The load runs beside the compute, which issues the cycle after it; the store of the compute's output issues
    the cycle after the compute ends and the wait issues."""
    run = replay(t, API, "LOAD_FIRST").expect_ok()
    [l], [c], [s] = issued(run, "MOVIN"), issued(run, "COMP"), issued(run, "MOVOUT")
    expect(run, "the compute and the store to issue at", [c, s], [l + 1, c + 501])


def a_finished_work_item_ends_in_the_cycle_its_last_compute_does(t):
    """Compute 1 of work-item 1 takes the unit the cycle compute 0 (500) of work-item 0 ends. Work-item 0 ends in
    that cycle though an instruction issued in it, so work-item 2 enters then and its load issues the cycle after."""
    run = replay(t, RAW, "THREE_ITEMS").expect_ok()
    [c0, c1] = issued(run, "COMP")
    enters = [c for c, _, _ in run.core_lines("TILE_SCHEDULED")]
    expect(run, "compute 1 to issue at", c1, c0 + 500)
    expect(run, "work-item 2 to enter at", enters[2], c0 + 500)
    expect(run, "its load to issue at", issued(run, "MOVIN"), [c0 + 501])


CASES = [Case("load_after_a_compute_waits_for_it", load_after_a_compute_waits_for_it),
         Case("load_before_a_compute_overlaps_it", load_before_a_compute_overlaps_it),
         Case("two_computes_run_back_to_back", two_computes_run_back_to_back),
         Case("a_zero_cycle_compute_blocks_nothing", a_zero_cycle_compute_blocks_nothing),
         Case("another_work_item_is_not_blocked", another_work_item_is_not_blocked),
         Case("api_store_follows_the_compute", api_store_follows_the_compute),
         Case("api_load_before_the_compute", api_load_before_the_compute),
         Case("a_finished_work_item_ends_in_the_cycle_its_last_compute_does",
              a_finished_work_item_ends_in_the_cycle_its_last_compute_does),
         Case("refused.id_out_of_range",
              lambda t: replay(t, API, "OUT_OF_RANGE").expect_refused("togsim.hpp: a buffer id outside 0..1023",
                                                                      exit=1))]
