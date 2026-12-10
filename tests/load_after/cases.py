"""A load waits for the writers of the buffers in its `after`; without them it depends on nothing."""
from togtest import Case

TOG = "load_after_tog.cpp"


def replay(t, *defines):
    """The TOG on tpuv6e without the array split, its one compute tile 500 cycles."""
    return t.simulate(t.tog(TOG, defines, tensors=(1024,)), t.machine(systolic_array_split="none"), cycles=[500])


def load_starts_after_the_compute_it_follows(t):
    run = replay(t).expect_ok()
    compute_done, load_issued = run.when("INST_FINISHED", 0), run.when("INST_ISSUED", 1)
    if load_issued < compute_done:
        run.fail(f"expected the load to issue after the compute it follows finished: "
                 f"compute finishes @{compute_done}, load issues @{load_issued}")


def load_without_after_does_not_wait(t):
    run = replay(t, "NO_AFTER").expect_ok()
    compute_done, load_issued = run.when("INST_FINISHED", 0), run.when("INST_ISSUED", 1)
    if load_issued >= compute_done:
        run.fail(f"expected the load without `after` to issue while the compute runs: "
                 f"compute finishes @{compute_done}, load issues @{load_issued}")


CASES = [Case("load_starts_after_the_compute_it_follows", load_starts_after_the_compute_it_follows),
         Case("load_without_after_does_not_wait", load_without_after_does_not_wait)]
