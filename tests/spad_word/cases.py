"""vpu_spad_word_bytes_per_lane and a DMA's lane dim: the DMA engine is taken by the spad words a tile fills or
empties, each word whole, two of tpuv6e's 512 B a cycle, and by its DRAM requests alone where either is not stated.
Each case moves one tile and reads how many cycles the engine was active."""
import re

from togtest import MIB, Case

WORD = "vpu_spad_word_bytes_per_lane"


def active(t, tile, elem="f32", load=1, **machine):
    """The cycles the DMA engine sends one tile in."""
    tog = t.tog("tile_tog.cpp", (f"TILE={tile}", f"ELEM={elem}", f"LOAD={load}"), tensors=(4 * MIB,))
    run = t.simulate(tog, t.machine(dram_type="simple", dram_latency=100, ramulator_config_path=None, **machine),
                     cycles=[1]).expect_ok()
    return int(re.findall(r"DMA active_cycles: (\d+)", run.log)[-1]), run


def expect(t, cycles, tile, **how):
    got, run = active(t, tile, **how)
    if got != cycles:
        run.fail(f"expected the engine active {cycles} cycles for {tile} {how}, got {got}")


def dense(lanes, rows, lane_dim=".lane_dim = 0"):
    """A tile of `rows` elements on each of `lanes` lanes, contiguous in DRAM."""
    return f".dims = {{{lanes}, {rows}}}, .strides = {{{rows}, 1}}" + (f", {lane_dim}" if lane_dim else "")


def words_whatever_they_hold(t):
    """1024 words take 512 cycles over 1, 8, 24, 96 and 128 lanes, loaded or stored."""
    for lanes in (1, 8, 24, 96, 128):
        for load in (1, 0):
            expect(t, 512, dense(lanes, 1024), load=load)


def narrow_elements_share_a_word(t):
    """A lane's part of a word is 4 bytes: 2 bf16 or 4 i8 of a lane share one, an f64 takes two, and a last word that
    is part full counts whole."""
    for elem, rows, cycles in (("bf16", 1024, 256), ("i8", 1024, 128), ("f64", 1024, 1024), ("bf16", 1021, 256)):
        expect(t, cycles, dense(24, rows), elem=elem)


def the_lanes_wrap(t):
    """200 elements along the lane dim lie on 128 lanes and then 72: two words for each of the other dim."""
    expect(t, 512, dense(200, 512))


def the_lane_dim_is_the_stated_one(t):
    """512 x 24 in DRAM order, its lanes along dim 1: 512 words, not 4 rows of 24."""
    expect(t, 256, dense(512, 24, ".lane_dim = 1"))
    expect(t, 48, dense(512, 24, ".lane_dim = 0"))


def full_words_keep_their_cycles(t):
    """A tile over all 128 lanes takes the same cycles with and without its lane dim: its words are its bytes."""
    expect(t, 512, dense(128, 1024))
    expect(t, 512, dense(128, 1024, None))


def not_stated_counts_requests(t):
    """Without a lane dim, or on a machine without the key, 24 x 1024 f32 is 3072 requests at 32 a cycle."""
    expect(t, 96, dense(24, 1024, None))
    expect(t, 96, dense(24, 1024), **{WORD: None})


def sparse_requests_hold_the_engine(t):
    """128 elements each in a DRAM block of its own: 128 requests take 4 cycles, though their one word takes one."""
    expect(t, 4, ".dims = {128}, .strides = {16}, .lane_dim = 0")


def copies_count_requests(t):
    """A row of 1024 f32 repeated on 24 lanes, or 24 elements each repeated 1024 times, is what it reads of the DRAM."""
    expect(t, 4, ".dims = {24, 1024}, .strides = {0, 1}, .lane_dim = 0")
    expect(t, 1, ".dims = {24, 1024}, .strides = {1, 0}, .lane_dim = 0")


def the_raw_abi_counts_the_same(t):
    """togsim_dma_lanes on the raw C ABI: 8 x 64 f32 over 8 lanes is 64 words, 32 cycles; -1 states no lane dim, and a
    gather counts its requests."""
    for lane_dim, more, cycles in ((0, (), 32), (-1, (), 2), (0, ("INDIRECT",), 2)):
        tog = t.tog("raw_tog.cpp", (f"LANE_DIM={lane_dim}", *more), tensors=(MIB,))
        run = t.simulate(tog, t.machine(dram_type="simple", dram_latency=100, ramulator_config_path=None),
                         cycles=[1]).expect_ok()
        got = int(re.findall(r"DMA active_cycles: (\d+)", run.log)[-1])
        if got != cycles:
            run.fail(f"expected lane dim {lane_dim} {more} active {cycles} cycles, got {got}")


def a_lane_dim_outside_the_tile_is_refused(t):
    """togsim.hpp and TOGSim each refuse a lane dim that is no dim of the tile."""
    machine = t.machine()
    t.simulate(t.tog("tile_tog.cpp", (f"TILE={dense(8, 8, '.lane_dim = 2')}", "ELEM=f32", "LOAD=1"), tensors=(MIB,)),
               machine, cycles=[1]).expect_refused("togsim.hpp: a DMA's lane dim is not one of its dims")
    t.simulate(t.tog("raw_tog.cpp", ("LANE_DIM=2",), tensors=(MIB,)), machine, cycles=[1]).expect_refused(
        "gives a DMA of 2 dims the lane dim 2")


def a_word_needs_its_lanes(t):
    """The key without vpu_num_lanes, or at 0, aborts naming both."""
    tog = t.tog("tile_tog.cpp", (f"TILE={dense(8, 8)}", "ELEM=f32", "LOAD=1"), tensors=(MIB,))
    for keys in ({"vpu_num_lanes": None}, {WORD: 0}):
        t.simulate(tog, t.machine(**keys), cycles=[1]).expect_refused("is no word of the spad", exit=134)


CASES = [Case(f.__name__, f) for f in (
    words_whatever_they_hold, narrow_elements_share_a_word, the_lanes_wrap, the_lane_dim_is_the_stated_one,
    full_words_keep_their_cycles, not_stated_counts_requests, sparse_requests_hold_the_engine, copies_count_requests,
    the_raw_abi_counts_the_same, a_lane_dim_outside_the_tile_is_refused, a_word_needs_its_lanes)]
