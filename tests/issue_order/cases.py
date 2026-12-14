"""The DMA engine starts DMAs in the order they issued: a store issued before a load starts before it, and a load
issued before a store starts before it. A wait issues only once its loads have sent their requests, so until then
the core's issue slot goes to another work-item. The work-items of a core take turns: the slot goes first to the one
after the work-item that issued last. Issue cycles and the cycles of each DMA's last request are pinned."""
from togtest import Case

TOG = "issue_order_tog.cpp"
TENSORS = (16384,) * 4


def replay(t, variant):
    """`variant` on tpuv6e without DMA holds: a DMA sends its 512 requests at 32 a cycle, so it holds the engine 16
    cycles."""
    return t.simulate(t.tog(TOG, (variant,), tensors=TENSORS), t.machine(), cycles=[300]).expect_ok()


def issued(run):
    """(cycle, INST_ID, opcode) of every INST_ISSUED line, in log order."""
    return [(e.cycle, e.inst, e.opcode) for e in run.events() if e.tag == "INST_ISSUED"]


def sent(run):
    """{INST_ID: cycle} of each DMA's last request: a load's ASYNC_DMA_ISSUE line, a store's INST_FINISHED line."""
    return {e.inst: e.cycle for e in run.events()
            if (e.tag, e.opcode) in (("ASYNC_DMA_ISSUE", "MOVIN"), ("INST_FINISHED", "MOVOUT"))}


def expect(run, what, seen, wanted):
    if seen != wanted:
        run.fail(f"expected {what} {wanted}, got {seen}")


def a_store_issued_before_a_load_starts_first(t):
    """Load A (#0) @2, store OUT (#1) @3, load B (#2) @4: the store waits behind A and B behind the store, so their
    last requests go at 18, 34 and 50 (a load first would send B at 34). The wait issues at 51, after B's."""
    run = replay(t, "STORE_THEN_LOAD")
    expect(run, "the instructions to issue at", issued(run),
           [(2, 0, "MOVIN"), (3, 1, "MOVOUT"), (4, 2, "MOVIN"), (51, 3, "MEMORY_BAR")])
    expect(run, "the DMAs' last requests at", sent(run), {0: 18, 1: 34, 2: 50})


def a_load_issued_before_a_store_starts_first(t):
    """Store OUT (#0) @2, load A (#1) @3, store OUT2 (#2) @4: their last requests go at 18, 34 and 50. The wait issues
    at 35, after A's."""
    run = replay(t, "LOAD_THEN_STORE")
    expect(run, "the instructions to issue at", issued(run),
           [(2, 0, "MOVOUT"), (3, 1, "MOVIN"), (4, 2, "MOVOUT"), (35, 3, "MEMORY_BAR")])
    expect(run, "the DMAs' last requests at", sent(run), {0: 18, 1: 34, 2: 50})


def a_wait_issues_once_its_loads_sent_their_requests(t):
    """Work-item 0's load (#0) issues at 2. Its wait (#1) is not issued at 3, as its load has sent no request yet, so
    work-item 1's load (#3) takes the slot at 3. Each wait issues the cycle after its load's last request, #1 at 19 and
    #4 at 35."""
    run = replay(t, "TWO_ITEMS")
    expect(run, "the DMAs' last requests at", sent(run), {0: 18, 3: 34})
    expect(run, "the loads and waits to issue at", [i for i in issued(run) if i[2] != "COMP"],
           [(2, 0, "MOVIN"), (3, 3, "MOVIN"), (19, 1, "MEMORY_BAR"), (35, 4, "MEMORY_BAR")])


def two_work_items_take_turns(t):
    """Both work-items enter at 1 and each runs two computes of 300 cycles. Work-item 0's first (#0) issues at 2. At
    302 the unit is free and both heads can issue: the turn is work-item 1's, as work-item 0 issued last, so its first
    (#2) issues; at 602 work-item 0's second (#1), at 902 work-item 1's second (#3)."""
    run = replay(t, "TAKE_TURNS")
    expect(run, "the computes to issue at", issued(run),
           [(2, 0, "COMP"), (302, 2, "COMP"), (602, 1, "COMP"), (902, 3, "COMP")])


CASES = [Case("a_store_issued_before_a_load_starts_first", a_store_issued_before_a_load_starts_first),
         Case("a_load_issued_before_a_store_starts_first", a_load_issued_before_a_store_starts_first),
         Case("a_wait_issues_once_its_loads_sent_their_requests", a_wait_issues_once_its_loads_sent_their_requests),
         Case("two_work_items_take_turns", two_work_items_take_turns)]
