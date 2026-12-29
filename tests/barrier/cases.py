"""A barrier between dispatches holds those behind it until the work-items before it have ended and their stores are
done, as the next kernel of a stream waits for them. tests/kernel_order/ checks what the DRAM sees of it."""
from togtest import Case

READY = 800
STORE = "store(w, {.dst = {.ptr = 0, .type = f32, .offset = 0, .dims = {128}, .strides = {1}}}); (void)s"


def programs_behind_a_barrier_wait_for_the_stores_before_it(t):
    """The prologue stores: the first compute behind the barrier issues once the store's ready latency has passed, and
    without the barrier beside the store."""
    def first(*defines):
        tog = t.tog("prologue_tog.cpp", (f"PROLOGUE={STORE}", *defines))
        run = t.simulate(tog, t.machine(dma_store_ready_cycles=READY), cycles=[100]).expect_ok()
        issued = {op: min(e.cycle for e in run.events() if e.tag == "INST_ISSUED" and e.opcode == op)
                  for op in ("MOVOUT", "COMP")}
        return run, issued["COMP"] - issued["MOVOUT"]
    run, behind = first("BARRIER")
    if behind < READY:
        run.fail(f"expected the first compute at least {READY} cycles after the store, got {behind}")
    run, beside = first()
    if beside >= READY:
        run.fail(f"expected the first compute beside the store without a barrier, got it {beside} cycles after")


CASES = [Case("programs_behind_a_barrier_wait_for_the_stores_before_it",
              programs_behind_a_barrier_wait_for_the_stores_before_it)]
