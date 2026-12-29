"""A transfer from the spad to the scalar memory sends DRAM nothing and counts on its semaphore dma_scalar_ready_cycles
after the DMA engine took it; transfers in flight together wait theirs at once."""
from togtest import Case

READY = 630
ONE = "transfer(w, {.from = SCRATCHPAD, .to = SCALAR, .bytes = 512, .sem = s});"


def programs_start_after_the_transfers(t):
    """A prologue of `n` transfers and their wait, a barrier, two programs of one 100-cycle compute each. The first
    transfer issues at 2, and its wait lets the prologue end READY + 1 cycles later; the programs enter two cycles after
    that. Three transfers in flight issue one a cycle and end two cycles later than one, not 2 x READY."""
    for n in (1, 3):
        tog = t.tog("../barrier/prologue_tog.cpp", (f"PROLOGUE={ONE * n} wait(w, {{.sem = s}})", "BARRIER"))
        run = t.simulate(tog, t.machine(dma_scalar_ready_cycles=READY), cycles=[100]).expect_ok()
        issued = {op: [e.cycle for e in run.events() if e.tag == "INST_ISSUED" and e.opcode == op]
                  for op in ("MOVSCALAR", "COMP")}
        end = run.when("INST_FINISHED", n)
        for what, seen, wanted in (("transfers to issue at", issued["MOVSCALAR"], list(range(2, 2 + n))),
                                   ("wait to finish at", end, 2 + n - 1 + READY + 1),
                                   ("computes to issue at", issued["COMP"], [end + 3, end + 3 + 100])):
            if seen != wanted:
                run.fail(f"expected the {what} {wanted}, got {seen}")
        run.expect_no_warning("arg_id")


CASES = [Case("programs_start_after_the_transfers", programs_start_after_the_transfers)]
