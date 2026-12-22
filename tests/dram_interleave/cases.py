"""dram_channel_interleave_bytes: the consecutive bytes one DRAM channel holds. The requests of a 16 KB load, read from
the trace: a block stays on one channel, no two requests share a place in DRAM, and a value that is no power of two of
at least one request is refused, exit 134."""
import re
from collections import defaultdict
from pathlib import Path

from togtest import MIB, Case

WORK_ITEM = Path(__file__).resolve().parents[1] / "spad_capacity" / "work_item_tog.cpp"
TO_MEMORY = re.compile(r"\[REQ_TO_MEM *\] MOVIN dram=0x([0-9a-f]+) channel=(\d+)$", re.M)
TO_DRAM = re.compile(r"\[REQ_TO_DRAM *\] MOVIN dram=0x([0-9a-f]+) channel=(\d+)$", re.M)


def load(t, interleave, body="L(1); C({1}, {})"):
    """One 16 KB load on tpuv6e with the interleave `interleave` (None: the key left out)."""
    tog = t.tog(WORK_ITEM, ("BODY=" + body, "SIZES=0,16384", "ITEMS=1", "SPAD=128"), tensors=(256 * MIB,) * 2)
    return t.simulate(tog, t.machine(dram_channel_interleave_bytes=interleave), cycles=[200])


def requests(run, pattern):
    return [(int(addr, 16), int(channel)) for addr, channel in pattern.findall(run.log)]


def block_stays_on_a_channel(t):
    """At 256 and 1024 bytes each block's requests are on one channel; without the key, and at one request, the
    requests of the first 1 KB are on 32 channels. Every request keeps a DRAM place of its own."""
    for interleave, held in ((None, 32), (32, 32), (256, 256), (1024, 1024)):
        run = load(t, interleave).expect_ok()
        sent, placed = requests(run, TO_MEMORY), requests(run, TO_DRAM)
        blocks = defaultdict(set)
        for addr, channel in sent:
            blocks[addr // held].add(channel)
        split = [b for b, channels in blocks.items() if len(channels) != 1]
        first = {channel for addr, channel in sent if addr < 1024}
        if len(sent) != 512 or split or len(first) != 1024 // held or len(set(placed)) != 512:
            run.fail(f"expected at {interleave}: 512 requests, no block of {held} bytes on two channels, the first KB "
                     f"on {1024 // held} channels and 512 places in DRAM; got {len(sent)}, blocks {split[:3]}, "
                     f"{len(first)} channels and {len(set(placed))} places")


def replies_spread_over_the_core_ports(t):
    """The 512 replies of the load return over the ports of the channels that send them, whatever the interleave: at
    1024 bytes (16 channels) the load ends within 100 cycles of the load at one request (32 channels). On one port,
    one a cycle, they would take 512."""
    one, wide = (load(t, interleave).expect_ok() for interleave in (32, 1024))
    if wide.total_cycles() - one.total_cycles() > 100:
        wide.fail(f"expected at 1024 at most 100 cycles more than at 32, got {wide.total_cycles()} against "
                  f"{one.total_cycles()}")


def ends_before_address_0(t):
    """A load that starts 4 KB before address 0, as a masked one may, ends in the cycles of the load at 0. Breaks if
    the address mapper never returns for a negative row."""
    at_0, before = load(t, 256).expect_ok(), load(t, 256, "at -= 4096; L(1); C({1}, {})").expect_ok()
    if abs(before.total_cycles() - at_0.total_cycles()) > 100:
        before.fail(f"expected within 100 cycles of {at_0.total_cycles()}, got {before.total_cycles()}")


def refused(interleave):
    def case(t):
        load(t, interleave).expect_refused(f"dram_channel_interleave_bytes {interleave} is not a power of two", exit=134)
    return case


CASES = [
    Case("block_stays_on_a_channel", block_stays_on_a_channel),
    Case("replies_spread_over_the_core_ports", replies_spread_over_the_core_ports),
    Case("ends_before_address_0", ends_before_address_0),
    Case("refuses_0", refused(0)),
    Case("refuses_16", refused(16)),
    Case("refuses_300", refused(300)),
]
