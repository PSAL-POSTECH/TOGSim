"""A TOG built against another version (a 1.x among them: 2.0.0 is a new MAJOR), or against an integer TOG ABI of
before the one version, is refused naming both; the same TOG at this version replays. Raw C ABI breaks that togsim.hpp cannot write: no togsim_kernel or no
runtime attribute table is refused, a compute_type other than 0 (the removed typed grouping's 1, 2 and 3) is refused,
a load with no strides replays unstrided. A load, store or gather with a dim of 0 or less (which togsim.hpp's
extent() can also yield) is refused."""
from togtest import VERSION, Case, write_table

REBUILD = f"TOGSim is version {VERSION}; rebuild the TOG"
REFUSED = {
    "refused.integer_abi_16": dict(
        define="STATED_VERSION=16", saying=f"it was built against TOG ABI 16, {REBUILD}"),
    "refused.integer_abi_17": dict(
        define="STATED_VERSION=17", saying=f"it was built against TOG ABI 17, {REBUILD}"),
    "refused.next_major": dict(
        define="STATED_VERSION=0x30000", saying=f"it was built against version 3.0.0, {REBUILD}"),
    "refused.newer_minor": dict(
        define="STATED_VERSION=0x20100", saying=f"it was built against version 2.1.0, {REBUILD}"),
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


def refused(define, saying):
    """The loader refuses the TOG on stderr with `saying`, and TOGSim exits 1."""
    return lambda t: replay(t, define).expect_refused(f"togsim: refusing TOG {t.work_dir}/tog.so: {saying}", exit=1)


def no_kernel_refused(t):
    """A TOG whose entry point has another name is refused when TOGSim looks up togsim_kernel."""
    tog = t.work_dir / "tog.so"
    replay(t, "NO_KERNEL").expect_refused(f"togsim: dlsym togsim_kernel failed: {tog}: undefined symbol: togsim_kernel",
                                          exit=1)


def compute_type_refused(n):
    """A compute passing compute_type `n` is refused while the TOG is loaded, exit 1, before anything is simulated."""
    def case(t):
        run = replay(t, f"COMPUTE_TYPE={n}").expect_refused(
            f"[TOGSim] TOG {t.work_dir}/tog.so: work-item 0 (key 0) computes tile id 0 with compute_type {n}: only 0 is "
            "accepted", exit=1)
        if run.events():
            run.fail("expected the refusal before anything was simulated, found instruction trace lines")
    return case


def session_compute_type_refused(t):
    """--models_list: the same refusal, as the error of the command that loads the kernel."""
    home = t.tog("versioned_tog.cpp", ("COMPUTE_TYPE=1",), tensors=(), into="k").parent
    write_table(home / "tog_tile_cycles.tsv", [(100, 0)])
    stream = t.work_dir / "commands.txt"
    stream.write_text(f"LAUNCH_KERNEL,0,0,0,{home}/kernel,{home}/attributes,0\nDEVICE_SYNC,0,0,0,-,-,0\n")
    run = t.execute("Simulator", ["--config", t.machine(), "--models_list", stream,
                                  "--log_level", "trace"])
    run.expect_refused(f"[TOGSim] TOG {home}/tog.so: work-item 0 (key 0) computes tile id 0 with compute_type 1: only "
                       "0 is accepted", exit=1)
    if run.events():
        run.fail("expected the refusal before anything was simulated, found instruction trace lines")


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


CASES = [Case("this_version_replays", this_version_replays)] + [
    Case(name, refused(**how)) for name, how in REFUSED.items()] + [
    Case("refused.no_kernel_symbol", no_kernel_refused)] + [
    Case(f"refused.compute_type_{n}", compute_type_refused(n)) for n in (1, 2, 3)] + [
    Case("session.refused.compute_type_1", session_compute_type_refused)] + [
    Case(name, empty_dma_refused(*how)) for name, how in EMPTY_DMAS.items()] + [
    Case("null_strides_replay_unstrided", null_strides_replay_unstrided)]
