"""The DMA engine starts DMAs in the order they issued: a store issued before a load starts before it, and a load
issued before a store starts before it. A wait issues only once its loads have sent their requests, so until then
the core's issue slot goes to another work-item. The work-items of a core take turns: the slot goes first to the one
after the work-item that issued last. Issue cycles and the cycles of each DMA's last request are pinned, counted from the run's first issue."""
from togtest import Case

TOG = "issue_order_tog.cpp"
TENSORS = (16384,) * 4


def replay(t, variant):
    """`variant` on tpuv6e without DMA holds: a DMA sends its 512 requests at 32 a cycle, so it holds the engine 16
    cycles."""
    return t.simulate(t.tog(TOG, (variant,), tensors=TENSORS), t.machine(), cycles=[300]).expect_ok()


def start(run):
    """The cycle of the run's first INST_ISSUED line: every cycle below is counted from it."""
    return min(e.cycle for e in run.events() if e.tag == "INST_ISSUED")


def issued(run):
    """(cycle, INST_ID, opcode) of every INST_ISSUED line, in log order, counted from the first."""
    s = start(run)
    return [(e.cycle - s, e.inst, e.opcode) for e in run.events() if e.tag == "INST_ISSUED"]


def sent(run):
    """{INST_ID: cycle} of each DMA's last request, counted from the first issue: a load's ASYNC_DMA_ISSUE line, a
    store's INST_FINISHED line."""
    s = start(run)
    return {e.inst: e.cycle - s for e in run.events()
            if (e.tag, e.opcode) in (("ASYNC_DMA_ISSUE", "MOVIN"), ("INST_FINISHED", "MOVOUT"))}


def expect(run, what, seen, wanted):
    if seen != wanted:
        run.fail(f"expected {what} {wanted}, got {seen}")


def a_store_issued_before_a_load_starts_first(t):
    """Load A (#0) @0, store OUT (#1) @1, load B (#2) @2: the store waits behind A and B behind the store, so their
    last requests go at 16, 32 and 48 (a load first would send B at 32). The wait issues at 49, after B's."""
    run = replay(t, "STORE_THEN_LOAD")
    expect(run, "the instructions to issue at", issued(run),
           [(0, 0, "MOVIN"), (1, 1, "MOVOUT"), (2, 2, "MOVIN"), (49, 3, "MEMORY_BAR")])
    expect(run, "the DMAs' last requests at", sent(run), {0: 16, 1: 32, 2: 48})


def a_load_issued_before_a_store_starts_first(t):
    """Store OUT (#0) @0, load A (#1) @1, store OUT2 (#2) @2: their last requests go at 16, 32 and 48. The wait issues
    at 33, after A's."""
    run = replay(t, "LOAD_THEN_STORE")
    expect(run, "the instructions to issue at", issued(run),
           [(0, 0, "MOVOUT"), (1, 1, "MOVIN"), (2, 2, "MOVOUT"), (33, 3, "MEMORY_BAR")])
    expect(run, "the DMAs' last requests at", sent(run), {0: 16, 1: 32, 2: 48})


def a_wait_issues_once_its_loads_sent_their_requests(t):
    """Work-item 0's load (#0) issues at 0. Its wait (#1) is not issued at 1, as its load has sent no request yet, so
    work-item 1's load (#3) takes the slot at 1. Each wait issues the cycle after its load's last request, #1 at 17 and
    #4 at 33."""
    run = replay(t, "TWO_ITEMS")
    expect(run, "the DMAs' last requests at", sent(run), {0: 16, 3: 32})
    expect(run, "the loads and waits to issue at", [i for i in issued(run) if i[2] != "COMP"],
           [(0, 0, "MOVIN"), (1, 3, "MOVIN"), (17, 1, "MEMORY_BAR"), (33, 4, "MEMORY_BAR")])


def two_work_items_take_turns(t):
    """Each work-item runs two computes of 300 cycles. Work-item 0's first (#0) issues at 0. At 300 the unit is free
    and both heads can issue: the turn is work-item 1's, as work-item 0 issued last, so its first (#2) issues; at 600
    work-item 0's second (#1), at 900 work-item 1's second (#3)."""
    run = replay(t, "TAKE_TURNS")
    expect(run, "the computes to issue at", issued(run),
           [(0, 0, "COMP"), (300, 2, "COMP"), (600, 1, "COMP"), (900, 3, "COMP")])


CASES = [Case("a_store_issued_before_a_load_starts_first", a_store_issued_before_a_load_starts_first),
         Case("a_load_issued_before_a_store_starts_first", a_load_issued_before_a_store_starts_first),
         Case("a_wait_issues_once_its_loads_sent_their_requests", a_wait_issues_once_its_loads_sent_their_requests),
         Case("two_work_items_take_turns", two_work_items_take_turns)]
