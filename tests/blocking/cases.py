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


def load_after_a_compute_waits_for_it(t):
    """Compute 0 (500 cycles) issues at 2; the load after it issues at 502, the cycle it ends; 647 cycles."""
    run = replay(t, RAW).expect_ok()
    expect(run, "the compute and the load to issue at", issued(run, "COMP") + issued(run, "MOVIN"), [2, 502])
    expect(run, "Total execution cycles:", run.total_cycles(), 647)


def load_before_a_compute_overlaps_it(t):
    """The load issues at 2 and the compute at 3: the load's data arrives while the compute runs (to 503), and the
    wait after the compute issues at 503 and finishes at once; 503 cycles."""
    run = replay(t, RAW, "LOAD_FIRST").expect_ok()
    expect(run, "the load and the compute to issue at", issued(run, "MOVIN") + issued(run, "COMP"), [2, 3])
    expect(run, "the wait to issue at", issued(run, "MEMORY_BAR"), [503])
    expect(run, "Total execution cycles:", run.total_cycles(), 503)


def two_computes_run_back_to_back(t):
    """Compute 1 (200) issues at 502, the cycle compute 0 ends, with no cycle between them, and the load at 702, the
    cycle compute 1 ends; 805 cycles."""
    run = replay(t, RAW, "TWO").expect_ok()
    expect(run, "the computes and the load to issue at", issued(run, "COMP") + issued(run, "MOVIN"), [2, 502, 702])
    expect(run, "Total execution cycles:", run.total_cycles(), 805)


def a_zero_cycle_compute_blocks_nothing(t):
    """Compute 2 (0 cycles) finishes at issue and takes no issue slot: the load issues in its cycle, 2, and the run is
    the load's alone, 105 cycles."""
    run = replay(t, RAW, "ZERO").expect_ok()
    expect(run, "the load to issue at", issued(run, "MOVIN"), [2])
    expect(run, "Total execution cycles:", run.total_cycles(), 105)


def another_work_item_is_not_blocked(t):
    """Work-item 0's compute 0 issues at 2 and runs to 502; work-item 1's load issues at 3 and its wait finishes at 106,
    both beside it; its compute 1, after the wait, takes the compute unit at 502, when compute 0 ends; 702 cycles."""
    run = replay(t, RAW, "TWO_ITEMS").expect_ok()
    expect(run, "the computes to issue at", issued(run, "COMP"), [2, 502])
    expect(run, "the load to issue at", issued(run, "MOVIN"), [3])
    expect(run, "the wait to finish at", [e.cycle for e in run.events()
                                          if e.tag == "INST_FINISHED" and e.opcode == "MEMORY_BAR"], [106])
    expect(run, "Total execution cycles:", run.total_cycles(), 702)


def api_store_follows_the_compute(t):
    """Through togsim.hpp: the compute, then the load @502 and its wait, then the store @647; 706 cycles."""
    run = replay(t, API).expect_ok()
    expect(run, "the load and store to issue at", issued(run, "MOVIN") + issued(run, "MOVOUT"), [502, 647])
    expect(run, "Total execution cycles:", run.total_cycles(), 706)


def api_load_before_the_compute(t):
    """The load @2 runs beside the compute (@3 to 503); the store of the compute's output issues at 504, after the
    compute and the wait (@503); 604 cycles."""
    run = replay(t, API, "LOAD_FIRST").expect_ok()
    expect(run, "the load and store to issue at", issued(run, "MOVIN") + issued(run, "MOVOUT"), [2, 504])
    expect(run, "Total execution cycles:", run.total_cycles(), 604)


def a_finished_work_item_ends_in_the_cycle_its_last_compute_does(t):
    """Work-items 0 and 1 enter at 1. Compute 0 (500) issues at 2; compute 1 (200) of work-item 1 takes the unit at
    502, when compute 0 ends. Work-item 0 ends in that cycle though an instruction issued in it, so work-item 2 enters
    at 502 and its load issues at 503."""
    run = replay(t, RAW, "THREE_ITEMS").expect_ok()
    expect(run, "the work-items to enter at", [c for c, _, _ in run.core_lines("TILE_SCHEDULED")], [1, 1, 502])
    expect(run, "the computes to issue at", issued(run, "COMP"), [2, 502])
    expect(run, "the load to issue at", issued(run, "MOVIN"), [503])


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
