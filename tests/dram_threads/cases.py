"""--dram_threads N (else TOGSIM_DRAM_THREADS, else 4 or the processors when fewer) simulates the Ramulator2 DRAM
channels on N threads: the run logs what one thread logs, line for line, at any count; a count that is not 1 or
more is refused."""
import os
import re
from pathlib import Path

from togtest import Case

KERNELS = Path(__file__).resolve().parents[2] / "kernels"
# The example shapes of tests/kernels/: tensors, tile cycles, the tiles' TPUV6E_MXU.rows rows.
SHAPES = {
    "gemm": dict(tensors=(131072, 262144, 131072), cycles=[128, 8230], rows={1: 8192}),
    "attention": dict(tensors=(262144, 262144, 262144, 262144), cycles=[526, 21, 8, 8, 14, 16, 16, 526, 16],
                      rows={0: 512, 7: 512}),
}
THREADS = re.compile(r"\[Config/DRAM\] (\d+) channels simulated on (\d+) thread\(s\)$", re.M)
# What differs between two runs of one command: the time stamps, and these lines.
VARIES = ("[TOGSim] Command line:", "Wall-clock time for simulation:", "channels simulated on")


def replay(t, kernel, *more, log_level="info", env=None, **machine):
    """`kernel` at its example shape on tpuv6e with `machine`'s keys; `more` is appended to the command line."""
    shape = SHAPES[kernel]
    units = [row for i, c in enumerate(shape["cycles"])
             for row in ((i, "TPUV6E_MXU.rows", "rows", 1, shape["rows"].get(i, 0)),
                         (i, "Vpu", "cycles", 1, 0 if i in shape["rows"] else c))]
    tog = t.tog(KERNELS / f"{kernel}_tog.cpp", tensors=shape["tensors"])
    args = ["--config", t.machine(**machine), "--tog_so", tog,
            "--cycle_table", t.table("cycles", [(c, 0) for c in shape["cycles"]]), "--unit_table", t.table("units", units)]
    return t.execute("Simulator", [*args, "--log_level", log_level, *more], env=env)


def lines(run):
    """The log without its time stamps and the lines of VARIES."""
    return [line for line in re.sub(r"^\[[0-9-]+ [0-9:.]+\] ", "", run.log, flags=re.M).splitlines()
            if not any(v in line for v in VARIES)]


def threads(run):
    """(channels, threads) of the line that says them, None without it."""
    m = THREADS.search(run.log)
    return m and (int(m[1]), int(m[2]))


def expect_same(run, one):
    """`run` finished and logged what `one` did."""
    run.expect_ok()
    got, expected = lines(run), lines(one)
    if got != expected:
        at = next((i for i, (a, b) in enumerate(zip(got, expected)) if a != b), min(len(got), len(expected)))
        run.fail(f"expected the log of the run on one thread ({one.log_path}), {len(expected)} lines; got "
                 f"{len(got)}, the first that differs is line {at + 1}: {got[at] if at < len(got) else 'none'!r}")


def same_log(kernel, level):
    def case(t):
        one = replay(t, kernel, "--dram_threads", 1, log_level=level).expect_ok()
        if threads(one) != (32, 1):
            one.fail(f"expected --dram_threads 1 to say 32 channels on 1 thread, got {threads(one)}")
        for n in (2, 3):
            run = replay(t, kernel, "--dram_threads", n, log_level=level)
            expect_same(run, one)
            said = (32, 1 if level == "trace" else n)
            if threads(run) != said:
                run.fail(f"expected {said} as (channels, threads) of a --log_level {level} run, got {threads(run)}")
    return case


def default(t):
    """Without the flag and the variable: 4 threads, or the processors of this process when fewer."""
    one = replay(t, "gemm", "--dram_threads", 1).expect_ok()
    run = replay(t, "gemm")
    expect_same(run, one)
    n = min(4, len(os.sched_getaffinity(0)))
    if threads(run) != (32, n):
        run.fail(f"expected the default to be {n} threads, got {threads(run)}")


def no_more_threads_than_channels(t):
    one = replay(t, "gemm", "--dram_threads", 1, dram_channels=2).expect_ok()
    run = replay(t, "gemm", "--dram_threads", 8, dram_channels=2)
    expect_same(run, one)
    if threads(run) != (2, 2):
        run.fail(f"expected 2 channels on 2 threads, got {threads(run)}")


def environment(t):
    one = replay(t, "gemm", "--dram_threads", 1).expect_ok()
    run = replay(t, "gemm", env={"TOGSIM_DRAM_THREADS": "2"})
    expect_same(run, one)
    if threads(run) != (32, 2):
        run.fail(f"expected TOGSIM_DRAM_THREADS=2 to run on 2 threads, got {threads(run)}")
    run = replay(t, "gemm", "--dram_threads", 1, env={"TOGSIM_DRAM_THREADS": "2"}).expect_ok()
    if threads(run) != (32, 1):
        run.fail(f"expected --dram_threads 1 to win over TOGSIM_DRAM_THREADS=2, got {threads(run)}")


def refused(more, env, name):
    def case(t):
        replay(t, "gemm", *more, env=env).expect_refused(f"{name} needs a count of threads, 1 or more", exit=1)
    return case


CASES = [
    Case("gemm_logs_the_same", same_log("gemm", "info")),
    Case("attention_logs_the_same", same_log("attention", "info")),
    Case("a_traced_run_logs_the_same", same_log("gemm", "trace")),
    Case("the_default_is_4_or_the_processors", default),
    Case("no_more_threads_than_channels", no_more_threads_than_channels),
    Case("the_environment_states_it_and_the_flag_wins", environment),
    Case("zero_threads_is_refused", refused(("--dram_threads", 0), None, "--dram_threads")),
    Case("negative_threads_are_refused", refused(("--dram_threads", -1), None, "--dram_threads")),
    Case("an_environment_that_is_no_count_is_refused", refused((), {"TOGSIM_DRAM_THREADS": "many"},
                                                               "TOGSIM_DRAM_THREADS")),
]
