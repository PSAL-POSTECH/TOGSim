"""Tensors a graph keeps in the scratchpad: what a kernel reads in another lane than holds it moves before it starts."""
import re

from togtest import MIB, Case, write_table

CYCLES, RATE, LATENCY = 600, 2 * 1024, 97   # a compute's; tpuv6e's two cross-lane units and a 16-bit tile through one
MOVED = re.compile(r"/k(\d+)/tog\.so: (\d+) bytes of tensors kept in the scratchpad move to other lanes, (\d+) cycles")
SYNC = "DEVICE_SYNC,0,0,0,-,-,0"


def run(t, *kernels, sync=False, without=None, copies=()):
    """A session of `kernels`, each the macros of kept_tog.cpp it is built with, a DEVICE_SYNC after each or only at the
    end, on tpuv6e, or on it without the coprocessor keys that start with `without`; those of `copies` as COPY_START."""
    machine = t.machine()
    if without:
        machine.write_text("".join(l for l in machine.read_text().splitlines(True) if not l.strip().startswith(without)))
    lines = []
    for i, defines in enumerate(kernels):
        home = t.tog("kept_tog.cpp", defines.split(), tensors=(MIB, MIB), into=f"k{i}").parent
        write_table(home / "tog_tile_cycles.tsv", [(CYCLES, 0)])
        command = "COPY_START" if i in copies else "LAUNCH_KERNEL"
        lines += [f"{command},{i},0,0,{home}/kernel,{home}/attributes,0"] + [SYNC] * sync
    stream = t.work_dir / "commands.txt"
    stream.write_text("".join(f"{line}\n" for line in lines + [SYNC]))
    return t.execute("Simulator", ["--config", machine, "--models_list", stream, "--log_level", "trace"])


def expect_moves(ran, moves):
    """Kernel -> bytes: each kernel of `moves` says it, its cycles are the units' for them, its first compute starts
    that much after the compute before it, and no other kernel moves anything."""
    ran.expect_ok()
    got = {int(k): (int(b), int(c)) for k, b, c in MOVED.findall(ran.log)}
    want = {k: (b, -(-b // RATE) + LATENCY) for k, b in moves.items()}
    if got != want:
        ran.fail(f"expected the moves (kernel: bytes, cycles) {want}, got {got}")
    computes = sorted(ran.computes(), key=lambda c: c.start)
    for k, (_, cycles) in want.items():
        gap = computes[k].start - computes[k - 1].finish
        if not cycles <= gap <= cycles + 10:
            ran.fail(f"expected kernel {k}'s compute {cycles} cycles after the one before it, got {gap}")


def moves(want, *kernels, **kw):
    def case(t):
        expect_moves(run(t, *kernels, **kw), want)
    return case


def no_units_refused(t):
    """A machine whose coprocessor block states no cross-lane unit cannot move them: the launch is refused."""
    run(t, "STORE_ROWS", "LOAD_COLUMNS", without="tpu_xlu_").expect_refused(
        "states no tpu_xlu_units and tpu_xlu_bytes_per_cycle", exit=1)


def the_move_is_the_kernels_time(t):
    """The kernel that moves them has started: its summary counts the move and its compute."""
    ran = run(t, "STORE_ROWS", "LOAD_COLUMNS").expect_ok()
    took = int(re.search(r"Kernel 1 execution summary - Started at: \d+ cycles, Total compute time: (\d+)", ran.log)[1])
    if not CYCLES + 105 <= took <= CYCLES + 105 + 10:
        ran.fail(f"expected kernel 1 to take its move's 105 cycles and its compute's {CYCLES}, got {took}")


def a_copy_moves_them_too(t):
    """A copy (COPY_START) that reads them in other lanes waits for its move as a kernel does."""
    expect_moves(run(t, "STORE_ROWS", "LOAD_COLUMNS", copies=(1,)), {1: COLUMNS})


# 128 x 64 elements of 2 bytes: every one but the 64 where row and column are one lane; and 127 lanes more take each.
COLUMNS, ALL = (128 * 64 - 64) * 2, 127 * 128 * 64 * 2

CASES = [
    Case("same_lanes_move_nothing", moves({}, "STORE_ROWS", "LOAD_ROWS")),
    Case("other_lanes_move_each_element", moves({1: COLUMNS}, "STORE_ROWS", "LOAD_COLUMNS")),
    Case("other_lanes_after_a_sync", moves({1: COLUMNS}, "STORE_ROWS", "LOAD_COLUMNS", sync=True)),
    Case("every_lane_takes_it_from_one", moves({1: ALL}, "STORE_ROWS", "LOAD_ALL")),
    Case("two_work_items_move_it_once", moves({1: COLUMNS}, "STORE_ROWS", "LOAD_COLUMNS ITEMS=2")),
    Case("each_reader_moves_its_own", moves({1: COLUMNS, 2: COLUMNS}, "STORE_ROWS", "LOAD_COLUMNS", "LOAD_COLUMNS")),
    Case("the_last_store_holds_it", moves({}, "STORE_ROWS", "STORE_ROWS LOAD_ROWS", "LOAD_ROWS")),
    Case("what_no_kernel_stored_lies_as_its_first_reader_takes_it",
         moves({2: COLUMNS}, "LOAD_ROWS", "LOAD_ROWS", "LOAD_COLUMNS")),
    Case("what_came_from_dram_has_no_lane", moves({}, "STORE_ROWS", "DRAM_LOAD", "LOAD_COLUMNS")),
    Case("no_units_refused", no_units_refused),
    Case("the_move_is_the_kernels_time", the_move_is_the_kernels_time),
    Case("a_copy_moves_them_too", a_copy_moves_them_too),
]
