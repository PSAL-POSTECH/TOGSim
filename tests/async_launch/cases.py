"""LAUNCH_KERNEL_ASYNC and JOIN_KERNEL of a command stream: a kernel runs beside those queued behind it, until a join."""
import re

from togtest import MIB, Case, spad_per_lane, write_table

CYCLES = 600
SYNC = "DEVICE_SYNC,0,0,0,-,-,0"


def node(t, name, *defines):
    """<work dir>/<name>/ holding kernel_tog.cpp built with `defines`: computes with COMPUTE, else loads and stores."""
    home = t.tog("kernel_tog.cpp", defines, tensors=(4 * MIB, 4 * MIB), into=name).parent
    write_table(home / "tog_tile_cycles.tsv", [(CYCLES, 0)])
    return home


def launch(kernel_id, home, stream=0, at=0, command="LAUNCH_KERNEL"):
    return f"{command},{kernel_id},0,{stream},{home}/kernel,-,{at}"


def launch_async(kernel_id, home, stream=0, at=0):
    return launch(kernel_id, home, stream, at, "LAUNCH_KERNEL_ASYNC")


def join(kernel_id, stream=0):
    return f"JOIN_KERNEL,{kernel_id},0,{stream},-,-,0"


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
    """An asynchronous kernel ahead of another overlaps it, and both take the cycles each takes alone: the run is as long
    as the longer one, and shorter than the two in turn."""
    moves, computes = node(t, "moves"), node(t, "computes", "COMPUTE", "ITEMS=8")
    alone = session(t, [launch(0, moves)]).expect_ok().total_cycles()
    in_turn = session(t, [launch(0, moves), launch(1, computes)]).expect_ok().total_cycles()
    run = session(t, [launch_async(0, moves), launch(1, computes)])
    at = ended(run)
    if not at[0][0] <= at[1][0] + 1 or not at[1][0] < at[0][1]:
        run.fail(f"expected kernel 0 to start with kernel 1 and overlap it, got (start, end) {at}")
    if at[1][1] - at[1][0] > 8 * CYCLES + 10:
        run.fail(f"expected kernel 1's eight computes back to back beside kernel 0, got (start, end) {at}")
    if not max(alone, 8 * CYCLES) <= run.total_cycles() <= in_turn - min(alone, 8 * CYCLES) // 2:
        run.fail(f"expected about the longer of kernel 0 ({alone}) and kernel 1 ({8 * CYCLES}), and less than the two in "
                 f"turn ({in_turn}); got {run.total_cycles()}")


def join_holds_what_is_behind_it(t):
    """A kernel ahead of JOIN_KERNEL starts beside the asynchronous one; the one behind it starts once that has ended."""
    moves, computes = node(t, "moves", "ITEMS=8"), node(t, "computes", "COMPUTE")
    run = session(t, [launch_async(0, moves), launch(1, computes), join(0), launch(2, computes)])
    at = ended(run)
    if not at[1][1] < at[0][1] <= at[2][0] <= at[0][1] + 2:
        run.fail(f"expected kernel 1 to end before kernel 0 and kernel 2 to start as 0 ends, got (start, end) {at}")


def join_after_the_kernel_ended_holds_nothing(t):
    """An asynchronous kernel that ended beside the kernel ahead of its join costs the kernel behind it no cycle."""
    moves, computes = node(t, "moves", "ROWS=1"), node(t, "computes", "COMPUTE", "ITEMS=8")
    run = session(t, [launch_async(0, moves), launch(1, computes), join(0), launch(2, computes)])
    at = ended(run)
    if not at[0][1] < at[1][1] <= at[2][0] <= at[1][1] + 2:
        run.fail(f"expected kernel 0 to end before kernel 1 and kernel 2 to follow kernel 1, got (start, end) {at}")


def without_a_join_only_the_sync_waits(t):
    """No JOIN_KERNEL: both kernels run beside the asynchronous one, and the DEVICE_SYNC returns once it has ended."""
    moves, computes = node(t, "moves", "ITEMS=8"), node(t, "computes", "COMPUTE")
    run = session(t, [launch_async(0, moves), launch(1, computes), launch(2, computes)])
    at = ended(run)
    if not at[2][1] < at[0][1]:
        run.fail(f"expected kernels 1 and 2 to end before kernel 0, got (start, end) {at}")
    if not run.log.index("Kernel 0 has completed") < run.log.index("Device synchronization completed"):
        run.fail("expected kernel 0's completion before the DEVICE_SYNC returns")


def starts_after_what_is_ahead(t):
    """An asynchronous kernel starts once the kernel queued ahead of it has ended, not beside it."""
    moves, computes = node(t, "moves"), node(t, "computes", "COMPUTE")
    run = session(t, [launch(1, computes), launch_async(0, moves)])
    at = ended(run)
    if not at[1][1] <= at[0][0] <= at[1][1] + 2:
        run.fail(f"expected kernel 0 to start as kernel 1 ends, got (start, end) {at}")


def starts_at_its_timestamp(t):
    """An asynchronous kernel with a timestamp starts at that cycle and holds what is behind it until then."""
    moves, computes = node(t, "moves"), node(t, "computes", "COMPUTE")
    run = session(t, [launch_async(0, moves, at=5000), launch(1, computes)])
    at = ended(run)
    if not (5000 <= at[0][0] <= 5002 and 5000 <= at[1][0] <= 5002):
        run.fail(f"expected both kernels to start at cycle 5000, got (start, end) {at}")


def takes_no_dispatch_slot(t):
    """Two work-items of a kernel enter beside an asynchronous one's, all three before any ends: it leaves the kernel both
    slots. Its spad must still fit: in a lane that holds two of the three, the third enters once one has left."""
    moves, computes = node(t, "moves", "ITEMS=1"), node(t, "computes", "COMPUTE", "ITEMS=2")
    lines = [launch_async(0, moves), launch(1, computes)]
    for kb, wanted in ((3, "beside"), (2, "after")):
        run = session(t, lines, **spad_per_lane(kb)).expect_ok()
        entered = [cycle for cycle, _, _ in run.core_lines("TILE_SCHEDULED")]
        first_end = min(c.finish for c in run.computes())
        if len(entered) != 3 or (max(entered) < first_end) != (wanted == "beside"):
            run.fail(f"at {kb} KB a lane, expected the third work-item {wanted} the first compute, which ends at "
                     f"{first_end}; they entered at {entered}")


def two_at_once(t):
    """Two asynchronous kernels in a row overlap, and the join of the first does not wait for the second."""
    small, large, computes = node(t, "small"), node(t, "large", "ITEMS=8"), node(t, "computes", "COMPUTE")
    run = session(t, [launch_async(0, small), launch_async(1, large), join(0), launch(2, computes)])
    at = ended(run)
    if not at[1][0] < at[0][1] <= at[2][0] < at[1][1]:
        run.fail(f"expected kernel 1 to start before 0 ends, and kernel 2 between their ends; got (start, end) {at}")


def sent(run):
    """The cycle of each load's last request, in the order the loads issued."""
    run.expect_ok()
    last = {e.inst: e.cycle for e in run.events() if e.tag == "ASYNC_DMA_ISSUE"}
    return [last[e.inst] for e in run.events() if e.tag == "INST_ISSUED" and e.opcode == "MOVIN"]


def a_kernels_dmas_go_first(t):
    """An asynchronous load of 4096 cycles of requests beside a kernel's load and store of 256 each: the kernel's load is
    sent as it is alone, in 256 cycles in a row, and the other ends 512 later than alone, having sent in the cycles the
    kernel's DMAs left."""
    large, small = node(t, "large", "ROWS=1024"), node(t, "small", "ROWS=64")
    (alone,), (kernels,) = (sent(session(t, [line])) for line in (launch_async(0, large), launch(1, small)))
    run = session(t, [launch_async(0, large), launch(1, small)])
    wanted = [kernels, alone + 512]
    if sorted(sent(run)) != wanted:
        run.fail(f"expected the last requests of kernel 1's load and of kernel 0's at {wanted}, got {sorted(sent(run))}")


def a_large_load_keeps_its_cycles(t):
    """A kernel's load of 4 MiB beside an asynchronous load of 4 MiB launched ahead of it is sent as it is alone, and the
    other's 4096 cycles of requests all go after it. The kernel ends within 1% of its cycles alone: the requests behind
    its own are in DRAM beside its last ones."""
    loads = node(t, "loads", "ROWS=1024", "LOADS_ONLY")
    alone = session(t, [launch(1, loads)])
    run = session(t, [launch_async(0, loads), launch(1, loads)])
    (_, end), (last,) = ended(alone)[1], sent(alone)
    if sorted(sent(run)) != [last, last + 4096]:
        run.fail(f"expected the last requests of kernel 1's load and of kernel 0's at {[last, last + 4096]}, got "
                 f"{sorted(sent(run))}")
    if not end <= ended(run)[1][1] <= end * 1.01:
        run.fail(f"expected kernel 1 to end within 1% of the cycle it ends at alone, {end}; got {ended(run)[1][1]}")


def a_copy_goes_in_the_idle_cycles(t):
    """An asynchronous load of 4 MiB beside a kernel that loads 4 MiB and one that computes: it is sent while the second
    has no DMA, so it has ended by its join. The computing kernels take their cycles without it, and the join holds none."""
    loads, computes = node(t, "loads", "ROWS=1024", "LOADS_ONLY"), node(t, "computes", "COMPUTE", "ITEMS=16")
    at = ended(run := session(t, [launch_async(0, loads), launch(1, loads), launch(2, computes), join(0),
                                  launch(3, computes)]))
    if not at[2][0] < at[0][1] < at[2][1] <= at[3][0] <= at[2][1] + 2:
        run.fail(f"expected kernel 0 to end while kernel 2 computes and kernel 3 to follow 2, got (start, end) {at}")
    alone = ended(session(t, [launch(2, computes)]))[2]
    if not at[2][1] - at[2][0] == at[3][1] - at[3][0] == alone[1] - alone[0]:
        run.fail(f"expected kernels 2 and 3 to take {alone[1] - alone[0]} cycles, as alone; got (start, end) {at}")


def computes_take_no_unit(t):
    """An asynchronous kernel of four computes, each ahead of a load, beside a kernel of eight computes: the loads are sent
    as they are alone, the kernel ends as it does alone, and the unit's active cycles are the kernel's computes alone."""
    copies, computes = node(t, "copies", "ADDRESSES", "LOADS_ONLY", "ITEMS=4"), node(t, "computes", "COMPUTE", "ITEMS=8")
    copy, kernel = session(t, [launch_async(0, copies)]), session(t, [launch(1, computes)])
    run = session(t, [launch_async(0, copies), launch(1, computes)])
    if any(abs(a - b) > 8 for a, b in zip(sent(run), sent(copy), strict=True)):
        run.fail(f"expected kernel 0's loads sent at {sent(copy)}, as alone, got {sent(run)}")
    if abs(ended(run)[1][1] - ended(kernel)[1][1]) > 8:
        run.fail(f"expected kernel 1 to end at {ended(kernel)[1][1]}, as alone, got {ended(run)[1][1]}")
    active, idle = map(int, re.search(r"active cycle: (\d+), idle_cycle: (\d+)", run.log).groups())
    if active != 8 * CYCLES or active + idle != run.total_cycles():
        run.fail(f"expected {8 * CYCLES} active cycles of {run.total_cycles()}, got {active} and {idle} idle")


def loads_of_two_go_in_turn(t):
    """The loads of two asynchronous kernels are of one thread: the second sends its first request after the first's
    last."""
    large, small = node(t, "large", "ROWS=1024"), node(t, "small", "ROWS=64")
    run = session(t, [launch_async(0, large), launch_async(1, small)])
    first, second = sent(run)
    if second != first + 256:
        run.fail(f"expected kernel 1's last request 256 cycles after kernel 0's at {first}, got {second}")


def kernel_id_launches_again(t):
    """A joined kernel_id launches again, and the second join waits for the second kernel; so does one behind a sync."""
    moves, computes = node(t, "moves"), node(t, "computes", "COMPUTE")
    run = session(t, [launch_async(0, moves), join(0), launch_async(0, moves), join(0), launch(1, computes), SYNC,
                      launch_async(0, moves)]).expect_ok()
    done = [int(k) for k in re.findall(r"Kernel (\d+) has completed", run.log)]
    if done != [0, 0, 1, 0]:
        run.fail(f"expected kernels 0, 0, 1 and 0 to end in this order, got {done}")


def join_of_no_async_launch_refused(t):
    """JOIN_KERNEL of an id no LAUNCH_KERNEL_ASYNC queued: a LAUNCH_KERNEL's, or an asynchronous one of another stream."""
    moves, computes = node(t, "moves"), node(t, "computes", "COMPUTE")
    session(t, [launch(1, computes), join(1)]).expect_refused(
        "(type: JOIN_KERNEL): kernel_id 1 names no asynchronous launch before the join on stream 0", exit=1)
    session(t, [launch_async(0, moves, stream=1), join(0)], num_cores=2, num_partition=2,
            partition="{core_0: 0, core_1: 1}").expect_refused(
        "(type: JOIN_KERNEL): kernel_id 0 names no asynchronous launch before the join on stream 0", exit=1)


def kernel_id_under_way_refused(t):
    """A second LAUNCH_KERNEL_ASYNC with the kernel_id of one under way, and of one still queued behind a kernel."""
    moves, computes = node(t, "moves"), node(t, "computes", "COMPUTE")
    for ahead in ([], [launch(1, computes)], [launch_async(0, moves), join(0)]):
        session(t, [*ahead, launch_async(0, moves), launch_async(0, moves)]).expect_refused(
            "(type: LAUNCH_KERNEL_ASYNC): kernel_id 0 is that of an asynchronous kernel still under way on stream 0",
            exit=1)


def spad_no_lane_holds_refused(t):
    """An asynchronous kernel stating a byte more than a lane holds is refused at its launch; one that fills it runs."""
    fits, over = node(t, "fits"), node(t, "over", "SPAD=1025")
    session(t, [launch_async(0, fits), join(0)], **spad_per_lane(1)).expect_ok()
    run = session(t, [launch_async(0, over), join(0)], **spad_per_lane(1))
    run.expect_refused("states 1025 bytes per lane of spad, and a lane's spad holds 1024", exit=1)
    run.expect_refused("(type: LAUNCH_KERNEL_ASYNC)", exit=1)


def commands_are_listed(t):
    """--commands prints the commands a stream may hold, on one line."""
    run = t.execute("Simulator", ["--commands"]).expect_ok()
    if run.log != "LAUNCH_KERNEL LAUNCH_KERNEL_ASYNC JOIN_KERNEL DEVICE_SYNC\n":
        run.fail(f"expected the four commands, got {run.log!r}")


CASES = [Case(f.__name__, f) for f in (
    runs_beside, join_holds_what_is_behind_it, join_after_the_kernel_ended_holds_nothing,
    without_a_join_only_the_sync_waits, starts_after_what_is_ahead, starts_at_its_timestamp, takes_no_dispatch_slot,
    two_at_once, a_kernels_dmas_go_first, a_large_load_keeps_its_cycles, a_copy_goes_in_the_idle_cycles,
    computes_take_no_unit, loads_of_two_go_in_turn, kernel_id_launches_again, commands_are_listed)] + [
    Case("refused.join_of_no_async_launch", join_of_no_async_launch_refused),
    Case("refused.kernel_id_under_way", kernel_id_under_way_refused),
    Case("refused.spad_no_lane_holds", spad_no_lane_holds_refused)]
