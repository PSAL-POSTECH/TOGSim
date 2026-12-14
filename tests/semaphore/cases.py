"""A barrier waits every load signaled on its semaphore, and a re-wait adds no instruction, so what reads a buffer
written in place after its wait follows that write; a TOG that breaks the semaphore contract is refused."""
from togtest import Case, write_table

TOG = "barrier_waits_both_loads_tog.cpp"
REFUSED = {
    "refused.wait_with_wrong_count": dict(define="WRONG_COUNT", saying="wait expects another element count"),
    "refused.wait_on_unsignaled_semaphore": dict(define="UNSIGNALED_SEM", saying="wait on a semaphore never signaled"),
    "refused.semaphore_never_waited": dict(define="NO_WAIT", saying="unwaited semaphore"),
    "refused.read_before_wait": dict(define="READ_FIRST", saying="read before its wait: work-item 0 (key 0) reads "
                                                                 "buffer 1, which a load on sem 7 fills, before a wait "
                                                                 "on sem 7"),
}


def replay(t, *defines):
    """The TOG on tpuv6e without the array split (it brings no unit table), its one compute tile 200 cycles."""
    return t.simulate(t.tog(TOG, defines), t.machine(systolic_array_split="none"), cycles=[200])


def barrier_waits_both_loads(t):
    """The second load still arrives first (else the scenario is lost), and the barrier ends after both."""
    run = replay(t).expect_ok()
    big, small = run.when("DRAM_RESP_DONE", 0), run.when("DRAM_RESP_DONE", 1)
    barrier, compute = run.when("INST_FINISHED", 2), run.when("INST_FINISHED", 3)
    seen = f"strided load arrives @{big}, small load @{small}, barrier finishes @{barrier}, compute @{compute}"
    if not small < big:
        run.fail(f"expected the small load to arrive before the strided one (the scenario): {seen}")
    if barrier < max(big, small):
        run.fail(f"expected the barrier to finish after both loads arrived: {seen}")


def rewait(t, *defines):
    """The re-wait TOG on tpuv6e without the array split: the in-place compute (tile 0) 2000 cycles."""
    return t.simulate(t.tog("rewait_follows_inplace_write_tog.cpp", defines),
                      t.machine(systolic_array_split="none"), cycles=[2000])


def rewait_follows_inplace_write(t):
    """The store that reads the buffer after the re-wait issues no earlier than the in-place write finishes."""
    run = rewait(t).expect_ok()
    written, read = run.when("INST_FINISHED", 2), run.when("INST_ISSUED", 3)
    if read < written:
        run.fail(f"expected the store after the re-wait to issue after the in-place write finished @{written}, "
                 f"it issued @{read}")


def rewait_with_wrong_count(t):
    rewait(t, "WRONG_COUNT").expect_refused("re-wait expects another element count", exit=1)


def session_wrong_count_refused_at_sync(t):
    """--models_list: a work-item is built only when it runs, so the contract it breaks is the error of the
    DEVICE_SYNC that runs the kernel, with or without a spad size."""
    home = t.tog(TOG, ("WRONG_COUNT",), into="k").parent
    write_table(home / "tog_tile_cycles.tsv", [(200, 0)])
    stream = t.work_dir / "commands.txt"
    stream.write_text(f"LAUNCH_KERNEL,0,0,0,{home}/kernel,{home}/attributes,0\nDEVICE_SYNC,0,0,0,-,-,0\n")
    for spad in ({}, dict(vpu_spad_size_kb_per_lane=None)):
        machine = t.machine(systolic_array_split="none", **spad)
        run = t.execute("Simulator", ["--config", machine, "--models_list", stream, "--log_level", "trace"])
        run.expect_refused("Error processing command 0 (type: DEVICE_SYNC): [TOGSim] wait expects another element "
                           "count", exit=1)


def refused(define, saying):
    return lambda t: replay(t, define).expect_refused(saying, exit=1)


CASES = [Case("barrier_waits_both_loads", barrier_waits_both_loads),
         Case("rewait_follows_inplace_write", rewait_follows_inplace_write),
         Case("refused.rewait_with_wrong_count", rewait_with_wrong_count)] + [
    Case(name, refused(**how)) for name, how in REFUSED.items()] + [
    Case("session.refused.wait_with_wrong_count", session_wrong_count_refused_at_sync)]
