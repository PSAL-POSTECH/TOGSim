"""A semaphore counts the bytes its loads delivered: a full wait waits for every load on it, a partial wait for part of
their bytes, a wait that consumes nothing leaves its bytes to the next; int4 is counted packed; a TOG that breaks the
semaphore contract is refused (a read before a full wait among them), with `--models_list` at the `DEVICE_SYNC` with a
spad size and without; a semaphore never waited is warned about and runs."""
from togtest import Case, write_table

TOG = "barrier_waits_both_loads_tog.cpp"
FULL, SMALL = 256 * 16 * 4 + 16 * 4, 16 * 4
REFUSED = {
    "refused.wait_never_reached": dict(
        define="NEVER_REACHED", saying=f"wait never reached: work-item 0 (key 0) sem 7 waits for {FULL + 1} bytes, and "
                                       f"the loads before it add {FULL} that no wait consumed"),
    "refused.wait_on_unloaded_semaphore": dict(
        define="UNLOADED_SEM", saying=f"wait never reached: work-item 0 (key 0) sem 8 waits for {SMALL} bytes, and the "
                                      "loads before it add 0"),
    "refused.read_before_wait": dict(
        define="READ_FIRST", saying="read before its wait: work-item 0 (key 0) reads buffer 1, which a load on sem 7 "
                                    "fills, before a full wait on sem 7"),
    "refused.store_before_wait": dict(
        define="STORE_FIRST", saying="read before its wait: work-item 0 (key 0) reads buffer 1, which a load on sem 7 "
                                     "fills, before a full wait on sem 7"),
    "refused.read_after_partial_wait": dict(
        define="PARTIAL_READ", saying="read before its wait: work-item 0 (key 0) reads buffer 1, which a load on sem 7 "
                                      "fills, before a full wait on sem 7 (it has only a partial wait since)"),
    "refused.semaphore_not_0_at_the_end": dict(
        define="NOT_ZERO", saying=f"semaphore not 0 at the end: work-item 0 (key 0) sem 7 holds {FULL - SMALL} bytes "
                                  "its waits did not consume"),
    "refused.wait_for_no_bytes": dict(
        define="NO_BYTES", saying="wait out of range: work-item 0 (key 0) sem 7 waits for 0 bytes and consumes 0"),
    "refused.wait_consumes_more_than_it_waits_for": dict(
        define="OVER_CONSUME", saying=f"wait out of range: work-item 0 (key 0) sem 7 waits for {SMALL} bytes and "
                                      f"consumes {SMALL + 1}"),
    "refused.partial_wait_on_two_buffers": dict(
        define=("PARTIAL_THEN_REST", "TWO_BUFFERS"),
        saying="partial wait on a semaphore of several buffers: work-item 0 (key 0) sem 7 is waited for less than its "
               "loads add, and they fill buffers 1, 3"),
}


def replay(t, *defines):
    """The TOG on tpuv6e (it brings no unit table), its one compute tile 200 cycles."""
    return t.simulate(t.tog(TOG, defines), t.machine(), cycles=[200])


def barrier_waits_both_loads(t):
    """The second load still arrives first (else the scenario is lost), and the full wait ends after both."""
    run = replay(t).expect_ok()
    big, small = run.when("DRAM_RESP_DONE", 0), run.when("DRAM_RESP_DONE", 1)
    barrier, compute = run.when("INST_FINISHED", 2), run.when("INST_FINISHED", 3)
    seen = f"strided load arrives @{big}, small load @{small}, barrier finishes @{barrier}, compute @{compute}"
    if not small < big:
        run.fail(f"expected the small load to arrive before the strided one (the scenario): {seen}")
    if barrier < max(big, small):
        run.fail(f"expected the barrier to finish after both loads arrived: {seen}")


def partial_wait_then_the_rest(t):
    """A partial wait for the small load's bytes finishes once that many bytes arrived, after the first response and
    before the wait for the rest, which finishes where the one full wait does: the run's total is the same."""
    full = replay(t).expect_ok()
    run = replay(t, "PARTIAL_THEN_REST").expect_ok()
    first = min(run.when("DRAM_RESP_FIRST", 0), run.when("DRAM_RESP_FIRST", 1))
    partial, rest = run.when("INST_FINISHED", 2), run.when("INST_FINISHED", 3)
    seen = f"first response @{first}, partial wait finishes @{partial}, the rest @{rest}"
    if not first < partial < rest:
        run.fail(f"expected the partial wait to finish after the first response and before the rest: {seen}")
    if rest != full.when("INST_FINISHED", 2) or run.total_cycles() != full.total_cycles():
        run.fail(f"expected the wait for the rest to finish @{full.when('INST_FINISHED', 2)} as the one full wait does, "
                 f"total {full.total_cycles()}: {seen}, total {run.total_cycles()}")


def semaphore_never_waited_warns(t):
    """Loads that no wait is on still run, and TOGSim says so once."""
    replay(t, "NO_WAIT").expect_warned_once("loads or sends on sem 7 that no wait is on: a work-item ends without waiting")


def int4(t, elements, wait_bytes=None):
    defines = (f"INT4={elements}",) + ((f"WAIT_BYTES={wait_bytes}",) if wait_bytes else ())
    return replay(t, *defines)


def int4_bytes_are_packed(t):
    """999 and 1000 int4 elements are 500 bytes each: a full wait for 500 runs, one for 501 is never reached."""
    int4(t, 1000, 500).expect_ok()
    int4(t, 999, 500).expect_ok()
    int4(t, 999, 501).expect_refused("wait never reached: work-item 0 (key 0) sem 7 waits for 501 bytes, and the loads "
                                     "before it add 500", exit=1)


def consume_later(t, *defines):
    """The consume-later TOG on tpuv6e: the in-place compute (tile 0) 2000 cycles."""
    return t.simulate(t.tog("consume_later_tog.cpp", defines), t.machine(), cycles=[2000])


def wait_consuming_nothing_leaves_its_bytes(t):
    """The second wait, with no load since the first, finishes when it issues, after the in-place write; the store
    that reads the buffer after it issues no earlier than the write finishes."""
    run = consume_later(t).expect_ok()
    written, issued, finished = run.when("INST_FINISHED", 2), run.when("INST_ISSUED", 3), run.when("INST_FINISHED", 3)
    read = run.when("INST_ISSUED", 4)
    if not written <= issued == finished <= read:
        run.fail(f"expected the second wait to finish when it issues, after the write @{written} and before the store: "
                 f"issued @{issued}, finished @{finished}, store issued @{read}")


def second_wait_never_reached(t):
    consume_later(t, f"SECOND_WAIT_BYTES={8 * 16 * 4 + 1}").expect_refused(
        f"wait never reached: work-item 0 (key 0) sem 3 waits for {8 * 16 * 4 + 1} bytes, and the loads before it add "
        f"{8 * 16 * 4}", exit=1)


def wait_past_what_a_wait_consumed(t):
    """The first wait consumes half the bytes, so the second, asking for all of them again, is never reached."""
    consume_later(t, f"FIRST_CONSUME={4 * 16 * 4}").expect_refused(
        f"wait never reached: work-item 0 (key 0) sem 3 waits for {8 * 16 * 4} bytes, and the loads before it add "
        f"{4 * 16 * 4} that no wait consumed", exit=1)


def halves(t, *defines):
    """togsim.hpp's partial wait: two 64x64 f32 loads on one semaphore, the compute (tile 0) 200 cycles."""
    return t.simulate(t.tog("streamed_halves_tog.cpp", defines), t.machine(), cycles=[200])


def api_partial_then_default(t):
    """wait(w, {.sem, .bytes = half}) then wait(w, {.sem}): the second waits for the rest, so the read after it runs."""
    halves(t).expect_ok()


def api_read_after_partial(t):
    halves(t, "READ_AFTER_PARTIAL").expect_refused(
        "before a full wait on sem 1 (it has only a partial wait since)", exit=1)


def api_partial_on_two_buffers(t):
    halves(t, "SHARED_OUT").expect_refused(
        "partial wait on a semaphore of several buffers: work-item 0 (key 0) sem 1", exit=1)


def session_never_reached_refused_at_sync(t):
    """--models_list: a work-item is built only when it runs, so the contract it breaks is the error of the
    DEVICE_SYNC that runs the kernel, with or without a spad size."""
    home = t.tog(TOG, ("NEVER_REACHED",), into="k").parent
    write_table(home / "tog_tile_cycles.tsv", [(200, 0)])
    stream = t.work_dir / "commands.txt"
    stream.write_text(f"LAUNCH_KERNEL,0,0,0,{home}/kernel,{home}/attributes,0\nDEVICE_SYNC,0,0,0,-,-,0\n")
    for spad in ({}, dict(vpu_spad_size_kb_per_lane=None)):
        machine = t.machine(**spad)
        run = t.execute("Simulator", ["--config", machine, "--models_list", stream, "--log_level", "trace"])
        run.expect_refused("Error processing command 0 (type: DEVICE_SYNC): [TOGSim] wait never reached", exit=1)


def refused(define, saying):
    defines = define if isinstance(define, tuple) else (define,)
    return lambda t: replay(t, *defines).expect_refused(saying, exit=1)


CASES = [Case("barrier_waits_both_loads", barrier_waits_both_loads),
         Case("partial_wait_then_the_rest", partial_wait_then_the_rest),
         Case("semaphore_never_waited_warns", semaphore_never_waited_warns),
         Case("int4_bytes_are_packed", int4_bytes_are_packed),
         Case("wait_consuming_nothing_leaves_its_bytes", wait_consuming_nothing_leaves_its_bytes),
         Case("refused.second_wait_never_reached", second_wait_never_reached),
         Case("refused.wait_past_what_a_wait_consumed", wait_past_what_a_wait_consumed),
         Case("api.partial_then_default", api_partial_then_default),
         Case("api.refused.read_after_partial", api_read_after_partial),
         Case("api.refused.partial_on_two_buffers", api_partial_on_two_buffers)] + [
    Case(name, refused(**how)) for name, how in REFUSED.items()] + [
    Case("session.refused.wait_never_reached", session_never_reached_refused_at_sync)]
