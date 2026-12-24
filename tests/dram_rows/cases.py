"""Loads of 4 KB that each open other DRAM rows, on tpuv6e as shipped, against the time a v6e took for them: the
median of three passes in tpu-perf-archive, runs/v6e/dma_pattern (its points str:<stride>:<loads> and strand:1024)."""
import re

from togtest import REPO, TPUV6E, Case

GB = 1 << 30
MACHINE = REPO / "configs" / TPUV6E
CORE_MHZ = float(re.search(r"^core_freq_mhz: *([0-9.]+)", MACHINE.read_text(), re.M)[1])


def no_slower(t, loads, measured_us, stride=None):
    """The loads, `stride` bytes apart or, without it, scattered over 4 GB, take at most 1.2 times `measured_us`."""
    defines = (f"LOADS={loads}",) + (() if stride is None else (f"STRIDE={stride}ull",))
    tog = t.tog("scattered_loads_tog.cpp", defines, tensors=(4 * GB,))
    run = t.simulate(tog, MACHINE, cycles=[200], log_level="info").expect_ok()
    us = run.total_cycles() / CORE_MHZ
    if us > 1.2 * measured_us:
        run.fail(f"expected at most 1.2 x {measured_us} us, the v6e's; got {us:.3f} us")


def strided(loads, mb, measured_us):
    """Breaks if the address mapper leaves loads a power of two apart on a few banks."""
    return Case(f"{loads}_loads_{mb}_mb_apart", lambda t: no_slower(t, loads, measured_us, mb << 20))


def at_random(t):
    """Breaks if a channel's controller sees too few requests to work on other banks while a row opens."""
    no_slower(t, 1024, 4.174)


CASES = [
    strided(256, 1, 1.807),
    strided(256, 16, 1.811),
    strided(1024, 1, 3.854),
    strided(1024, 4, 3.898),
    Case("1024_loads_at_random", at_random),
]
