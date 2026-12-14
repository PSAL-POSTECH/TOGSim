"""A TOG built against another version, or against an integer TOG ABI of before the one version, is refused naming
both; the same TOG at this version replays. Raw C ABI breaks that togsim.hpp cannot write: no togsim_kernel or no
runtime attribute table is refused, a compute_type other than 0 (the removed typed grouping's 1, 2 and 3) is refused,
a load with no strides replays unstrided."""
from togtest import VERSION, Case, write_table

REBUILD = f"TOGSim is version {VERSION}; rebuild the TOG"
REFUSED = {
    "refused.integer_abi_16": dict(
        define="STATED_VERSION=16", saying=f"it was built against TOG ABI 16, {REBUILD}"),
    "refused.integer_abi_17": dict(
        define="STATED_VERSION=17", saying=f"it was built against TOG ABI 17, {REBUILD}"),
    "refused.next_major": dict(
        define="STATED_VERSION=0x20000", saying=f"it was built against version 2.0.0, {REBUILD}"),
    "refused.newer_minor": dict(
        define="STATED_VERSION=0x10200", saying=f"it was built against version 1.2.0, {REBUILD}"),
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
    """versioned_tog.cpp on tpuv6e without the array split, its one compute tile 100 cycles."""
    return t.simulate(t.tog("versioned_tog.cpp", defines, tensors=()), t.machine(systolic_array_split="none"),
                      cycles=[100])


def this_version_replays(t):
    """The control: with the header's version the TOG runs its compute, so the refusals below are the version's."""
    run = replay(t).expect_ok()
    if [c.cycles for c in run.computes()] != [100]:
        run.fail(f"expected the TOG's one compute of 100 cycles to finish, got {run.computes()}")


def an_older_minor_replays(t):
    """A TOG built against 1.0.0, before tog_tensor_addrs.txt, replays on this MINOR as on its own."""
    run = replay(t, "STATED_VERSION=0x10000").expect_ok()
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
    run = t.execute("Simulator", ["--config", t.machine(systolic_array_split="none"), "--models_list", stream,
                                  "--log_level", "trace"])
    run.expect_refused(f"[TOGSim] TOG {home}/tog.so: work-item 0 (key 0) computes tile id 0 with compute_type 1: only "
                       "0 is accepted", exit=1)
    if run.events():
        run.fail("expected the refusal before anything was simulated, found instruction trace lines")


def null_strides_replay_unstrided(t):
    """A load given no strides is not refused and says nothing: it replays with an empty stride list."""
    run = replay(t, "NULL_STRIDES").expect_ok()
    strides = [e.fields.get("stride") for e in run.events() if e.opcode == "MOVIN" and e.tag == "INST_ISSUED"]
    if strides != ["[]"]:
        run.fail(f"expected one load with stride=[], got {strides}")


CASES = [Case("this_version_replays", this_version_replays),
         Case("an_older_minor_replays", an_older_minor_replays)] + [
    Case(name, refused(**how)) for name, how in REFUSED.items()] + [
    Case("refused.no_kernel_symbol", no_kernel_refused)] + [
    Case(f"refused.compute_type_{n}", compute_type_refused(n)) for n in (1, 2, 3)] + [
    Case("session.refused.compute_type_1", session_compute_type_refused),
    Case("null_strides_replay_unstrided", null_strides_replay_unstrided)]
