"""A TOG built against another version (a 1.x among them, a newer MINOR of this MAJOR, 2.0.0, whose C ABI carried
buffer ids, and 2.1.0, whose attribute table was an array), or against an integer TOG ABI of before the one version,
is refused naming both; the same TOG at this version replays. Raw C ABI breaks that togsim.hpp cannot write: no
togsim_kernel, no runtime attribute table or a null one of one attribute is refused, a load with no strides replays unstrided. A load, store or gather with a dim of 0 or less (which togsim.hpp's
extent() can also yield) is refused."""
from togtest import VERSION, Case, Failure

REBUILD = f"TOGSim is version {VERSION}; rebuild the TOG"
REFUSED = {
    "refused.integer_abi_16": dict(
        define="STATED_VERSION=16", saying=f"it was built against TOG ABI 16, {REBUILD}"),
    "refused.integer_abi_17": dict(
        define="STATED_VERSION=17", saying=f"it was built against TOG ABI 17, {REBUILD}"),
    "refused.next_major": dict(
        define="STATED_VERSION=0x30000", saying=f"it was built against version 3.0.0, {REBUILD}"),
    "refused.newer_minor": dict(
        define="STATED_VERSION=0x20600", saying=f"it was built against version 2.6.0, {REBUILD}"),
    "refused.attribute_array_abi_2_1_0": dict(
        define="STATED_VERSION=0x20100", saying=f"it was built against version 2.1.0, {REBUILD}"),
    "refused.buffer_id_abi_2_0_0": dict(
        define="STATED_VERSION=0x20000", saying=f"it was built against version 2.0.0, {REBUILD}"),
    "refused.previous_major_1_1_0": dict(
        define="STATED_VERSION=0x10100", saying=f"it was built against version 1.1.0, {REBUILD}"),
    "refused.previous_major_1_0_0": dict(
        define="STATED_VERSION=0x10000", saying=f"it was built against version 1.0.0, {REBUILD}"),
    "refused.symbol_of_abi_15": dict(
        define="OLD_SYMBOL", saying="it was built against TOG ABI 15 (it embeds togsim_producer_abi_version, the "
                                    f"symbol of ABI 15 and earlier), {REBUILD}"),
    "refused.no_version_symbol": dict(
        define="NO_SYMBOL", saying=f"it embeds no togsim_abi_version (built without togsim_runtime.h); TOGSim "
                                   f"is version {VERSION}"),
    "refused.no_attribute_table": dict(
        define="NO_ATTRIBUTE_TABLE", saying="it states no runtime attribute table (togsim_runtime_attribute_count / "
                                            "togsim_runtime_attribute_rank)"),
    "refused.null_attribute_table": dict(
        define="NULL_ATTRIBUTE_TABLE", saying="it states no runtime attribute table (togsim_runtime_attribute_count / "
                                              "togsim_runtime_attribute_rank)"),
}


def replay(t, *defines):
    """versioned_tog.cpp on tpuv6e, its one compute tile 100 cycles."""
    return t.simulate(t.tog("versioned_tog.cpp", defines, tensors=()), t.machine(),
                      cycles=[100])


def this_version_replays(t):
    """The control: with the header's version the TOG runs its compute, so the refusals below are the version's."""
    run = replay(t).expect_ok()
    if [c.cycles for c in run.computes()] != [100]:
        run.fail(f"expected the TOG's one compute of 100 cycles to finish, got {run.computes()}")


def previous_minor_replays(t):
    """A TOG built against 2.2.0 or 2.3.0, whose C ABI this version only adds to, runs as one built against this version."""
    now = replay(t).expect_ok().total_cycles()
    for version, stated in (("2.2.0", "0x20200"), ("2.3.0", "0x20300")):
        if replay(t, f"STATED_VERSION={stated}").expect_ok().total_cycles() != now:
            raise Failure(f"expected a TOG of {version} to take the cycles of one of this version")


def refused(define, saying):
    """The loader refuses the TOG on stderr with `saying`, and TOGSim exits 1."""
    return lambda t: replay(t, define).expect_refused(f"togsim: refusing TOG {t.work_dir}/tog.so: {saying}", exit=1)


def no_kernel_refused(t):
    """A TOG whose entry point has another name is refused when TOGSim looks up togsim_kernel."""
    tog = t.work_dir / "tog.so"
    replay(t, "NO_KERNEL").expect_refused(f"togsim: dlsym togsim_kernel failed: {tog}: undefined symbol: togsim_kernel",
                                          exit=1)


def empty_dma_refused(defines, saying):
    """A DMA with a dim of 0 or less moves nothing: refused while the TOG is loaded, exit 1, before anything is
    simulated, naming the work-item, the DMA and its dims."""
    def case(t):
        run = replay(t, *defines).expect_refused(
            f"[TOGSim] TOG {t.work_dir}/tog.so: work-item 0 (key 0) DMA 0, {saying}: a DMA moves at least one "
            "element on every dim", exit=1)
        if run.events():
            run.fail("expected the refusal before anything was simulated, found instruction trace lines")
    return case


EMPTY_DMAS = {
    "refused.load_of_zero_elements": (("DMA_DIMS=0,64",), "a load of arg_id 0, has dims [0, 64]"),
    "refused.store_of_a_negative_dim": (("DMA_DIMS=4,-1", "STORE"), "a store of arg_id 0, has dims [4, -1]"),
    "refused.gather_of_negative_dims": (("DMA_DIMS=-2,-3", "GATHER"), "a load of arg_id 0, has dims [-2, -3]"),
}


def null_strides_replay_unstrided(t):
    """A load given no strides is not refused and says nothing: it replays with an empty stride list."""
    run = replay(t, "NULL_STRIDES").expect_ok()
    strides = [e.fields.get("stride") for e in run.events() if e.opcode == "MOVIN" and e.tag == "INST_ISSUED"]
    if strides != ["[]"]:
        run.fail(f"expected one load with stride=[], got {strides}")


CASES = [Case("this_version_replays", this_version_replays),
         Case("previous_minor_replays", previous_minor_replays)] + [
    Case(name, refused(**how)) for name, how in REFUSED.items()] + [
    Case("refused.no_kernel_symbol", no_kernel_refused)] + [
    Case(name, empty_dma_refused(*how)) for name, how in EMPTY_DMAS.items()] + [
    Case("null_strides_replay_unstrided", null_strides_replay_unstrided)]
