"""dma_load_latency_cycles and dma_store_latency_cycles: the cycles the DMA engine holds a DMA before its first
request, so the DMAs pay them one after another. dma_load_ready_cycles and dma_store_ready_cycles: the cycles a DMA
waits after its last data, not holding the engine, so DMAs in flight together wait at once. Each case runs a TOG with
a key and without it, on the simple DRAM, and states the difference in core cycles."""
import re
from pathlib import Path

from togtest import MIB, Case, write_table

TESTS = Path(__file__).resolve().parents[1]
WORK_ITEM = TESTS / "spad_capacity" / "work_item_tog.cpp"
BARRIER = TESTS / "semaphore" / "barrier_waits_both_loads_tog.cpp"
CHAIN = TESTS / "kernel_order" / "chain_tog.cpp"
L = 1000
LOAD_READ = "L(1); C()"
LOAD_COMPUTE_STORE = "L(1); C(); S(2)"
SIMPLE_DRAM = dict(dram_type="simple", dram_latency=100, ramulator_config_path=None)


def keys(load=None, store=None):
    return dict(dma_load_latency_cycles=load, dma_store_latency_cycles=store, **SIMPLE_DRAM)


def work_item(t, body, **machine):
    """One work-item of work_item_tog.cpp, the calls `body` over a 16 KB load and a 16 KB result (256 bytes on each
    of tpuv6e's 128 lanes), compute 200."""
    tog = t.tog(WORK_ITEM, (f"BODY={body}", "SIZES=0,16384,16384", "ITEMS=1", "SPAD=256"),
                tensors=(256 * MIB, 256 * MIB))
    return t.simulate(tog, t.machine(**machine), cycles=[200]).expect_ok()


def barrier(t, **machine):
    """The semaphore TOG: two loads, one barrier on both, one compute."""
    return t.simulate(t.tog(BARRIER), t.machine(**machine), cycles=[200]).expect_ok()


def grows_by(run, base, cycles):
    if run.total_cycles() - base.total_cycles() != cycles:
        run.fail(f"expected the total to grow by {cycles}: {base.total_cycles()} -> {run.total_cycles()}")


def zero_is_absent(t):
    """Both keys at 0 give the trace lines and total of no key. Breaks if a latency of 0 still holds the engine."""
    for replay in (lambda **k: work_item(t, LOAD_COMPUTE_STORE, **k), lambda **k: barrier(t, **k)):
        base, zero = replay(**SIMPLE_DRAM), replay(**keys(0, 0))
        seen = lambda run: [(e.cycle, e.tag, e.inst) for e in run.events()]
        if seen(zero) != seen(base) or zero.total_cycles() != base.total_cycles():
            zero.fail(f"expected the keys at 0 to change nothing: total {base.total_cycles()} -> {zero.total_cycles()}")


def dma_cycles(run):
    """(active, idle) of the last `DMA active_cycles` line, the run's totals."""
    return tuple(map(int, re.findall(r"DMA active_cycles: (\d+), DMA idle_cycles: (\d+)", run.log)[-1]))


def one_load(t):
    """A load, its wait and its reader: the wait and the run finish exactly L later, and the hold counts as DMA idle,
    not active."""
    base, run = work_item(t, LOAD_READ, **SIMPLE_DRAM), work_item(t, LOAD_READ, **keys(load=L))
    grows_by(run, base, L)
    (active, idle), (base_active, base_idle) = dma_cycles(run), dma_cycles(base)
    if (active, idle) != (base_active, base_idle + L):
        run.fail(f"expected DMA active {base_active} and idle {base_idle + L}, got {active} and {idle}")
    if run.when("INST_FINISHED", 1) != base.when("INST_FINISHED", 1) + L:
        run.fail(f"expected the load's wait to finish @{base.when('INST_FINISHED', 1) + L}, "
                 f"got @{run.when('INST_FINISHED', 1)}")


def async_loads_take_turns(t):
    """Two async loads on one barrier: the first sends its requests L later, the second 2L later, and the run grows by
    2L. Breaks if the holds of DMAs in flight overlap."""
    base, run = barrier(t, **SIMPLE_DRAM), barrier(t, **keys(load=L))
    grows_by(run, base, 2 * L)
    for inst, k in ((0, 1), (1, 2)):
        if run.when("ASYNC_DMA_ISSUE", inst) != base.when("ASYNC_DMA_ISSUE", inst) + k * L:
            run.fail(f"expected load {inst}'s ASYNC_DMA_ISSUE {k * L} after @{base.when('ASYNC_DMA_ISSUE', inst)}, "
                     f"got @{run.when('ASYNC_DMA_ISSUE', inst)}")


def store_takes_its_turn(t):
    """A load, its wait, a compute and a store: only the store key set, the store and the run finish L later."""
    base, run = work_item(t, LOAD_COMPUTE_STORE, **SIMPLE_DRAM), work_item(t, LOAD_COMPUTE_STORE, **keys(store=L))
    grows_by(run, base, L)
    if (run.when("INST_FINISHED", 1), run.when("INST_FINISHED", 3)) != (base.when("INST_FINISHED", 1),
                                                                         base.when("INST_FINISHED", 3) + L):
        run.fail("expected the load's wait to stay and the store to finish L later")


def latency_longer_than_the_wedge_guard(t):
    """A hold of 150000 cycles, past the wedge guard's 100000 frozen cycles: the run is not declared wedged."""
    grows_by(work_item(t, LOAD_READ, **keys(load=150000)), work_item(t, LOAD_READ, **SIMPLE_DRAM), 150000)


def ready(load=None, store=None):
    return dict(dma_load_ready_cycles=load, dma_store_ready_cycles=store, **SIMPLE_DRAM)


def ready_zero_is_absent(t):
    """Both ready keys at 0 give the trace lines and total of no key."""
    for replay in (lambda **k: work_item(t, LOAD_COMPUTE_STORE, **k), lambda **k: barrier(t, **k)):
        base, zero = replay(**SIMPLE_DRAM), replay(**ready(0, 0))
        seen = lambda run: [(e.cycle, e.tag, e.inst) for e in run.events()]
        if seen(zero) != seen(base) or zero.total_cycles() != base.total_cycles():
            zero.fail(f"expected the keys at 0 to change nothing: total {base.total_cycles()} -> {zero.total_cycles()}")


def one_load_ready(t):
    """A load, its wait and its reader: the wait and the run finish exactly L later."""
    base, run = work_item(t, LOAD_READ, **SIMPLE_DRAM), work_item(t, LOAD_READ, **ready(load=L))
    grows_by(run, base, L)
    if run.when("INST_FINISHED", 1) != base.when("INST_FINISHED", 1) + L:
        run.fail(f"expected the load's wait to finish @{base.when('INST_FINISHED', 1) + L}, "
                 f"got @{run.when('INST_FINISHED', 1)}")


def async_loads_wait_together(t):
    """Two async loads on one barrier: both send their requests as before, and the run grows by L, not 2L. Breaks if
    a load's ready latency holds the engine."""
    base, run = barrier(t, **SIMPLE_DRAM), barrier(t, **ready(load=L))
    grows_by(run, base, L)
    for inst in (0, 1):
        if run.when("ASYNC_DMA_ISSUE", inst) != base.when("ASYNC_DMA_ISSUE", inst):
            run.fail(f"expected load {inst}'s ASYNC_DMA_ISSUE to stay @{base.when('ASYNC_DMA_ISSUE', inst)}, "
                     f"got @{run.when('ASYNC_DMA_ISSUE', inst)}")


def store_ready_holds_the_kernels_end(t):
    """The kernel chain of kernel_order, three work-items and a store each: the store ready key moves no event of the
    first kernel, whose end comes at least L after its last store's requests are out, and the next starts after that."""
    def chain(store):
        lines = []
        for k in range(2):
            home = t.tog(CHAIN, (f"IN={k}",), tensors=(MIB,) * 3, into=f"{store}k{k}").parent
            write_table(home / "tog_tile_cycles.tsv", [(600, 0)])
            write_table(home / "tog_unit_table.tsv", [(0, "TPUV6E_MXU.rows", "rows", 1, 256),
                                                      (0, "Vpu", "cycles", 1, 100)])
            lines.append(f"LAUNCH_KERNEL,{k},0,0,{home}/kernel,{home}/attributes,0\n")
        stream = t.work_dir / f"commands{store}.txt"
        stream.write_text("".join(lines) + "DEVICE_SYNC,0,0,0,-,-,0\n")
        run = t.execute("Simulator", ["--config", t.machine(**ready(store=store)), "--models_list", stream,
                                      "--log_level", "trace"]).expect_ok()
        ends = [int(c) for c in re.findall(r"Kernel \d+ has completed .* finished at cycle (\d+)", run.log)]
        starts = [int(c) for c in re.findall(r"execution summary - Started at: (\d+)", run.log)]
        return run, starts, ends
    base, _, base_ends = chain(0)
    run, starts, ends = chain(L)
    first = lambda r, end: [(e.cycle, e.tag, e.inst) for e in r.events() if e.cycle < end]
    if first(run, base_ends[0]) != first(base, base_ends[0]):
        run.fail(f"expected kernel 0's events to stay as without the key, up to its end @{base_ends[0]}")
    out = max(e.cycle for e in run.events() if e.tag == "INST_FINISHED" and e.opcode == "MOVOUT" and e.cycle < ends[0])
    if not out + L <= ends[0] <= out + L + 2 or not ends[0] <= starts[1] <= ends[0] + 2:
        run.fail(f"expected kernel 0 to end {L} after its last store @{out} and kernel 1 to start then; got ends {ends}, "
                 f"starts {starts}")


def store_ready_waits_at_the_end(t):
    """A load, its wait, a compute and a store: only the store ready key set, the store finishes as before and the
    run L after it."""
    base = work_item(t, LOAD_COMPUTE_STORE, **SIMPLE_DRAM)
    run = work_item(t, LOAD_COMPUTE_STORE, **ready(store=L))
    if run.when("INST_FINISHED", 3) != base.when("INST_FINISHED", 3):
        run.fail(f"expected the store to finish @{base.when('INST_FINISHED', 3)}, got @{run.when('INST_FINISHED', 3)}")
    if run.total_cycles() < run.when("INST_FINISHED", 3) + L:
        run.fail(f"expected the run to end at least L after the store: store @{run.when('INST_FINISHED', 3)}, "
                 f"total {run.total_cycles()}")


CASES = [
    Case("zero_is_absent", zero_is_absent),
    Case("one_load", one_load),
    Case("async_loads_take_turns", async_loads_take_turns),
    Case("store_takes_its_turn", store_takes_its_turn),
    Case("latency_longer_than_the_wedge_guard", latency_longer_than_the_wedge_guard),
    Case("ready_zero_is_absent", ready_zero_is_absent),
    Case("one_load_ready", one_load_ready),
    Case("async_loads_wait_together", async_loads_wait_together),
    Case("store_ready_waits_at_the_end", store_ready_waits_at_the_end),
    Case("store_ready_holds_the_kernels_end", store_ready_holds_the_kernels_end),
]
