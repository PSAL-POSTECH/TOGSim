"""A compute blocks its work-item until it finishes: a load after it issues the cycle after it ends, a load before it
runs beside it, a store of its output follows it, two computes in a row run back to back, and a compute of 0 cycles
blocks nothing. Another work-item on the core is not blocked: its load issues while the compute runs, and its compute
waits only for the core's one compute unit. A buffer id outside 0..1023 is refused."""
from togtest import Case

RAW, API = "blocking_tog.cpp", "blocking_api_tog.cpp"


def replay(t, tog, *defines):
    """`tog` on tpuv6e without the array split: tile 0 computes 500 cycles, tile 1 200, tile 2 none."""
    tensors = (1024,) if tog == RAW else (4096,)
    return t.simulate(t.tog(tog, defines, tensors=tensors), t.machine(systolic_array_split="none"),
                      cycles=[500, 200, 0])


def issued(run, opcode):
    """The cycle of every INST_ISSUED line of `opcode`, in log order."""
    return [e.cycle for e in run.events() if e.tag == "INST_ISSUED" and e.opcode == opcode]


def expect(run, what, seen, wanted):
    if seen != wanted:
        run.fail(f"expected {what} {wanted}, got {seen}")


def load_after_a_compute_waits_for_it(t):
    """Compute 0 (500 cycles) issues at 2; the load after it issues at 503, the cycle after it ends; 665 cycles."""
    run = replay(t, RAW).expect_ok()
    expect(run, "the compute and the load to issue at", issued(run, "COMP") + issued(run, "MOVIN"), [2, 503])
    expect(run, "Total execution cycles:", run.total_cycles(), 665)


def load_before_a_compute_overlaps_it(t):
    """The load issues at 2 and the compute at 3: the load's data arrives while the compute runs (to 503), and the
    wait after the compute issues at 504 and finishes at once; 505 cycles."""
    run = replay(t, RAW, "LOAD_FIRST").expect_ok()
    expect(run, "the load and the compute to issue at", issued(run, "MOVIN") + issued(run, "COMP"), [2, 3])
    expect(run, "the wait to issue at", issued(run, "MEMORY_BAR"), [504])
    expect(run, "Total execution cycles:", run.total_cycles(), 505)


def two_computes_run_back_to_back(t):
    """Compute 1 (200) issues at 503, the cycle after compute 0 ends, and the load at 704, the cycle after compute 1
    ends; 821 cycles."""
    run = replay(t, RAW, "TWO").expect_ok()
    expect(run, "the computes and the load to issue at", issued(run, "COMP") + issued(run, "MOVIN"), [2, 503, 704])
    expect(run, "Total execution cycles:", run.total_cycles(), 821)


def a_zero_cycle_compute_blocks_nothing(t):
    """Compute 2 (0 cycles) finishes at issue and takes no issue slot: the load issues in its cycle, 2, and the run is
    the load's alone, 119 cycles."""
    run = replay(t, RAW, "ZERO").expect_ok()
    expect(run, "the load to issue at", issued(run, "MOVIN"), [2])
    expect(run, "Total execution cycles:", run.total_cycles(), 119)


def another_work_item_is_not_blocked(t):
    """Work-item 0's compute 0 issues at 2 and runs to 502; work-item 1's load issues at 3 and its wait finishes at 120,
    both beside it; its compute 1, after the wait, takes the compute unit at 502, when compute 0 ends; 703 cycles."""
    run = replay(t, RAW, "TWO_ITEMS").expect_ok()
    expect(run, "the computes to issue at", issued(run, "COMP"), [2, 502])
    expect(run, "the load to issue at", issued(run, "MOVIN"), [3])
    expect(run, "the wait to finish at", [e.cycle for e in run.events()
                                          if e.tag == "INST_FINISHED" and e.opcode == "MEMORY_BAR"], [120])
    expect(run, "Total execution cycles:", run.total_cycles(), 703)


def api_store_follows_the_compute(t):
    """Through togsim.hpp: the compute, then the load @503 and its wait, then the store @665; 738 cycles."""
    run = replay(t, API).expect_ok()
    expect(run, "the load and store to issue at", issued(run, "MOVIN") + issued(run, "MOVOUT"), [503, 665])
    expect(run, "Total execution cycles:", run.total_cycles(), 738)


def api_load_before_the_compute(t):
    """The load @2 runs beside the compute (@3 to 503); the store of the compute's output issues at 505, after the
    compute and the wait (@504); 578 cycles."""
    run = replay(t, API, "LOAD_FIRST").expect_ok()
    expect(run, "the load and store to issue at", issued(run, "MOVIN") + issued(run, "MOVOUT"), [2, 505])
    expect(run, "Total execution cycles:", run.total_cycles(), 578)


CASES = [Case("load_after_a_compute_waits_for_it", load_after_a_compute_waits_for_it),
         Case("load_before_a_compute_overlaps_it", load_before_a_compute_overlaps_it),
         Case("two_computes_run_back_to_back", two_computes_run_back_to_back),
         Case("a_zero_cycle_compute_blocks_nothing", a_zero_cycle_compute_blocks_nothing),
         Case("another_work_item_is_not_blocked", another_work_item_is_not_blocked),
         Case("api_store_follows_the_compute", api_store_follows_the_compute),
         Case("api_load_before_the_compute", api_load_before_the_compute),
         Case("refused.id_out_of_range",
              lambda t: replay(t, API, "OUT_OF_RANGE").expect_refused("togsim.hpp: a buffer id outside 0..1023",
                                                                      exit=1))]
