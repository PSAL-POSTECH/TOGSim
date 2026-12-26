"""COPY_START and COPY_DONE of a command stream: a copy runs beside the kernels queued behind it, until one waits."""
import re

from togtest import MIB, Case, spad_per_lane, write_table

CYCLES = 600   # a compute's
SYNC = "DEVICE_SYNC,0,0,0,-,-,0"


def node(t, name, *defines):
    """<work dir>/<name>/ holding copy_tog.cpp built with `defines`: a kernel with COMPUTE, else a copy."""
    home = t.tog("copy_tog.cpp", defines, tensors=(4 * MIB, 4 * MIB), into=name).parent
    write_table(home / "tog_tile_cycles.tsv", [(CYCLES, 0)])
    return home


def line(command, kernel_id, home=None, stream=0, at=0):
    return f"{command},{kernel_id},0,{stream},{home}/kernel,-,{at}" if home else f"{command},{kernel_id},0,{stream},-,-,0"


def session(t, lines, **keys):
    """The command stream `lines` and a DEVICE_SYNC, on tpuv6e with `keys`, at --log_level trace."""
    stream = t.work_dir / "commands.txt"
    stream.write_text("".join(f"{said}\n" for said in (*lines, SYNC)))
    return t.execute("Simulator", ["--config", t.machine(**keys), "--models_list", stream, "--log_level", "trace"])


def ended(run):
    """Kernel id -> (the cycle it started, the cycle it ended), of a session that finished."""
    run.expect_ok()
    end = {int(k): int(c) for k, c in re.findall(r"Kernel (\d+) has completed .* finished at cycle (\d+)", run.log)}
    start = {int(k): int(c) for k, c in re.findall(r"Kernel (\d+) execution summary - Started at: (\d+)", run.log)}
    return {k: (start[k], end[k]) for k in end}


def runs_beside(t):
    """A copy started ahead of a kernel overlaps it, and both take the cycles each takes alone: the run is as long as
    the longer one, and shorter than the two in turn."""
    copy, kernel = node(t, "copy"), node(t, "kernel", "COMPUTE", "ITEMS=8")
    alone = session(t, [line("LAUNCH_KERNEL", 0, copy)]).expect_ok().total_cycles()
    in_turn = session(t, [line("LAUNCH_KERNEL", 0, copy), line("LAUNCH_KERNEL", 1, kernel)]).expect_ok().total_cycles()
    run = session(t, [line("COPY_START", 0, copy), line("LAUNCH_KERNEL", 1, kernel)])
    at = ended(run)
    if not at[0][0] <= at[1][0] + 1 or not at[1][0] < at[0][1]:
        run.fail(f"expected the copy to start with the kernel and overlap it, got (start, end) {at}")
    if at[1][1] - at[1][0] > 8 * CYCLES + 10:
        run.fail(f"expected the kernel's eight computes back to back beside the copy, got (start, end) {at}")
    if not max(alone, 8 * CYCLES) <= run.total_cycles() <= in_turn - min(alone, 8 * CYCLES) // 2:
        run.fail(f"expected about the longer of the copy ({alone}) and the kernel ({8 * CYCLES}), and less than the two "
                 f"in turn ({in_turn}); got {run.total_cycles()}")


def done_holds_what_is_behind_it(t):
    """A kernel ahead of COPY_DONE starts beside the copy; the one behind it starts once the copy has ended."""
    copy, kernel = node(t, "copy", "ITEMS=8"), node(t, "kernel", "COMPUTE")
    run = session(t, [line("COPY_START", 0, copy), line("LAUNCH_KERNEL", 1, kernel), line("COPY_DONE", 0),
                      line("LAUNCH_KERNEL", 2, kernel)])
    at = ended(run)
    if not at[1][1] < at[0][1] <= at[2][0] <= at[0][1] + 2:
        run.fail(f"expected kernel 1 to end before the copy and kernel 2 to start as it ends, got (start, end) {at}")


def done_after_the_copy_ended_holds_nothing(t):
    """A copy that ended beside the kernel ahead of COPY_DONE costs the kernel behind it no cycle."""
    copy, kernel = node(t, "copy", "ROWS=1"), node(t, "kernel", "COMPUTE", "ITEMS=8")
    behind = [line("LAUNCH_KERNEL", 1, kernel), line("COPY_DONE", 0), line("LAUNCH_KERNEL", 2, kernel)]
    run = session(t, [line("COPY_START", 0, copy), *behind])
    at = ended(run)
    if not at[0][1] < at[1][1] <= at[2][0] <= at[1][1] + 2:
        run.fail(f"expected the copy to end before kernel 1 and kernel 2 to follow kernel 1, got (start, end) {at}")


def without_done_only_the_sync_waits(t):
    """No COPY_DONE: both kernels run beside the copy, and the DEVICE_SYNC returns once it has ended."""
    copy, kernel = node(t, "copy", "ITEMS=8"), node(t, "kernel", "COMPUTE")
    run = session(t, [line("COPY_START", 0, copy), line("LAUNCH_KERNEL", 1, kernel), line("LAUNCH_KERNEL", 2, kernel)])
    at = ended(run)
    if not at[2][1] < at[0][1]:
        run.fail(f"expected both kernels to end before the copy, got (start, end) {at}")
    if not run.log.index("Kernel 0 has completed") < run.log.index("Device synchronization completed"):
        run.fail("expected the copy's completion before the DEVICE_SYNC returns")


def starts_after_what_is_ahead(t):
    """A copy starts once the kernel queued ahead of it has ended, not beside it."""
    copy, kernel = node(t, "copy"), node(t, "kernel", "COMPUTE")
    run = session(t, [line("LAUNCH_KERNEL", 1, kernel), line("COPY_START", 0, copy)])
    at = ended(run)
    if not at[1][1] <= at[0][0] <= at[1][1] + 2:
        run.fail(f"expected the copy to start as kernel 1 ends, got (start, end) {at}")


def starts_at_its_timestamp(t):
    """A copy with a timestamp starts at that cycle and holds what is behind it until then."""
    copy, kernel = node(t, "copy"), node(t, "kernel", "COMPUTE")
    run = session(t, [line("COPY_START", 0, copy, at=5000), line("LAUNCH_KERNEL", 1, kernel)])
    at = ended(run)
    if not (5000 <= at[0][0] <= 5002 and 5000 <= at[1][0] <= 5002):
        run.fail(f"expected the copy and the kernel behind it to start at cycle 5000, got (start, end) {at}")


def takes_no_dispatch_slot(t):
    """Two work-items of a kernel enter beside a copy's one, all three before any ends: a copy leaves the kernel both of
    its slots. Its spad must still fit: in a lane that holds two of the three, the copy's enters once a kernel's has
    left."""
    copy, kernel = node(t, "copy", "ITEMS=1"), node(t, "kernel", "COMPUTE", "ITEMS=2")
    lines = [line("COPY_START", 0, copy), line("LAUNCH_KERNEL", 1, kernel)]
    for kb, wanted in ((3, "beside"), (2, "after")):
        run = session(t, lines, **spad_per_lane(kb)).expect_ok()
        entered = [cycle for cycle, _, _ in run.core_lines("TILE_SCHEDULED")]
        first_end = min(c.finish for c in run.computes())
        if len(entered) != 3 or (max(entered) < first_end) != (wanted == "beside"):
            run.fail(f"at {kb} KB a lane, expected the third work-item {wanted} the first compute, which ends at "
                     f"{first_end}; they entered at {entered}")


def two_copies_at_once(t):
    """Two copies started in a row overlap, and COPY_DONE of the first does not wait for the second."""
    small, large, kernel = node(t, "small"), node(t, "large", "ITEMS=8"), node(t, "kernel", "COMPUTE")
    run = session(t, [line("COPY_START", 0, small), line("COPY_START", 1, large), line("COPY_DONE", 0),
                      line("LAUNCH_KERNEL", 2, kernel)])
    at = ended(run)
    if not (at[1][0] < at[0][1] <= at[2][0] < at[1][1]):
        run.fail(f"expected copy 1 to start before copy 0 ends, and kernel 2 between their ends; got (start, end) {at}")


def sent(run):
    """The cycle of each load's last request, in the order the loads issued."""
    run.expect_ok()
    last = {e.inst: e.cycle for e in run.events() if e.tag == "ASYNC_DMA_ISSUE"}
    return [last[e.inst] for e in run.events() if e.tag == "INST_ISSUED" and e.opcode == "MOVIN"]


def a_kernels_dmas_take_turns_with_a_copys(t):
    """A copy's load of 4096 cycles of requests beside a kernel's load and store of 256 each: the kernel's load goes
    every other cycle, so its last request goes 510 cycles after its first, and the copy's load ends 512 later than
    alone."""
    copy, kernel = node(t, "copy", "ROWS=1024"), node(t, "kernel", "ROWS=64")
    alone, = sent(session(t, [line("COPY_START", 0, copy)]))
    run = session(t, [line("COPY_START", 0, copy), line("LAUNCH_KERNEL", 1, kernel)])
    wanted = [alone - 4096 + 511, alone + 512]
    if sorted(sent(run)) != wanted:
        run.fail(f"expected the last requests of the kernel's load and of the copy's at {wanted}, got {sorted(sent(run))}")


def two_copies_loads_go_in_turn(t):
    """The loads of two copies are of one thread: the second sends its first request after the first's last."""
    large, small = node(t, "large", "ROWS=1024"), node(t, "small", "ROWS=64")
    run = session(t, [line("COPY_START", 0, large), line("COPY_START", 1, small)])
    first, second = sent(run)
    if second != first + 256:
        run.fail(f"expected the second copy's last request 256 cycles after the first's at {first}, got {second}")


def done_of_no_copy_refused(t):
    """COPY_DONE of an id no COPY_START queued: a kernel's, or a copy's of another stream."""
    copy, kernel = node(t, "copy"), node(t, "kernel", "COMPUTE")
    session(t, [line("LAUNCH_KERNEL", 1, kernel), line("COPY_DONE", 1)]).expect_refused(
        "COPY_DONE names 1, which no COPY_START before it on stream 0 queued", exit=1)
    session(t, [line("COPY_START", 0, copy, stream=1), line("COPY_DONE", 0)], num_cores=2, num_partition=2,
            partition="{core_0: 0, core_1: 1}").expect_refused(
        "COPY_DONE names 0, which no COPY_START before it on stream 0 queued", exit=1)


def commands_are_listed(t):
    """--commands prints the commands a stream may hold, on one line."""
    run = t.execute("Simulator", ["--commands"]).expect_ok()
    if run.log.split() != ["LAUNCH_KERNEL", "COPY_START", "COPY_DONE", "DEVICE_SYNC"]:
        run.fail(f"expected the four commands, got {run.log!r}")


CASES = [Case(f.__name__, f) for f in (
    runs_beside, done_holds_what_is_behind_it, done_after_the_copy_ended_holds_nothing, without_done_only_the_sync_waits,
    starts_after_what_is_ahead, starts_at_its_timestamp, takes_no_dispatch_slot, two_copies_at_once,
    a_kernels_dmas_take_turns_with_a_copys, two_copies_loads_go_in_turn,
    commands_are_listed)] + [Case("refused.done_of_no_copy", done_of_no_copy_refused)]
