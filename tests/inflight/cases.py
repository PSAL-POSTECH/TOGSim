"""A kernel's inflight (togsim_inflight, togsim.hpp's inflight) is how many of its work-items one core holds at once;
unstated, two, or one when twice the spad does not fit; each core admits one work-item a cycle; a call after a
dispatch, a second call, one below 1 and an inflight whose spads do not fit the lane are refused while the TOG is
loaded."""
from togtest import MIB, Case, spad_per_lane

RAW, API = "inflight_tog.cpp", "inflight_api_tog.cpp"
SPAD = 256
TIMEOUT_S = 60


def replay(t, before="(void)0", after="(void)0", items=4, spad=SPAD, cores=1):
    so = t.tog(RAW, (f"BEFORE={before}", f"AFTER={after}", f"ITEMS={items}", f"SPAD={spad}"),
               tensors=(256 * MIB, 256 * MIB))
    return t.simulate(so, t.machine(num_cores=cores, **spad_per_lane(1)), cycles=[200], timeout=TIMEOUT_S)


def entries(run):
    return [cycle for cycle, _, _ in run.core_lines("TILE_SCHEDULED")]


def expect_scheduled(run, items, inflight, spad=SPAD):
    run.expect_ok()
    if run.scheduled() != [(spad, inflight)] * items:
        run.fail(f"expected {items} work-items scheduled as (spad, max_dispatch) = ({spad}, {inflight}), got "
                 f"{run.scheduled()}")
    return entries(run)


def store_done(run, item):
    return run.when("INST_FINISHED", 4 * item + 3)


def one_resident_at_inflight_1(t):
    run = replay(t, before="togsim_inflight(ctx, 1)", items=3)
    entered = expect_scheduled(run, 3, 1)
    for k in (1, 2):
        if entered[k] < store_done(run, k - 1):
            run.fail(f"expected work-item {k} to enter after work-item {k - 1}'s store finished "
                     f"@{store_done(run, k - 1)}, it entered @{entered[k]}")


def three_resident_at_inflight_3(t):
    run = replay(t, before="togsim_inflight(ctx, 3)", items=4)
    entered = expect_scheduled(run, 4, 3)
    first = store_done(run, 0)
    if entered[:3] != [0, 1, 2] or entered[3] < first:
        run.fail(f"expected three work-items to enter @[0, 1, 2] and the fourth after work-item 0's store finished "
                 f"@{first}, they entered @{entered}")


def unstated_is_two_when_twice_fits(t):
    run = replay(t, items=3)
    entered = expect_scheduled(run, 3, 2)
    if entered[:2] != [0, 1] or entered[2] < store_done(run, 0):
        run.fail(f"expected two work-items to enter @[0, 1] and the third after work-item 0's store finished, they "
                 f"entered @{entered}")


def every_core_admits_each_cycle(t):
    run = replay(t, before="togsim_inflight(ctx, 2)", items=4, cores=2)
    expect_scheduled(run, 4, 2)
    entered = sorted((cycle, core) for cycle, core, _ in run.core_lines("TILE_SCHEDULED"))
    if entered != [(0, 0), (0, 1), (1, 0), (1, 1)]:
        run.fail(f"expected each of two cores to admit a work-item @0 and another @1, got (cycle, core) {entered}")


def api_three_resident(t):
    so = t.tog(API, tensors=(MIB,))
    run = t.simulate(so, t.machine(**spad_per_lane(1)), cycles=[200], timeout=TIMEOUT_S)
    entered = expect_scheduled(run, 4, 3)
    if entered[:3] != [0, 1, 2]:
        run.fail(f"expected three work-items to enter @[0, 1, 2], they entered @{entered}")


def inflight_times_spad_fills_the_lane_runs(t):
    expect_scheduled(replay(t, before="togsim_inflight(ctx, 2)", items=2, spad=512), 2, 2, spad=512)


def expect_refused_before_the_run(t, run, saying):
    run.expect_refused(f"TOG {t.work_dir / 'tog.so'}: {saying}", exit=1)
    if run.events():
        run.fail("expected the refusal before anything was simulated, found instruction trace lines")


def after_a_dispatch_refused(t):
    expect_refused_before_the_run(t, replay(t, after="togsim_inflight(ctx, 2)"), "togsim_inflight after a dispatch")


def second_call_refused(t):
    expect_refused_before_the_run(t, replay(t, before="togsim_inflight(ctx, 2); togsim_inflight(ctx, 2)"),
                                  "a second togsim_inflight")


def below_one_refused(t):
    expect_refused_before_the_run(t, replay(t, before="togsim_inflight(ctx, 0)"),
                                  "togsim_inflight 0: a core holds at least 1 work-item")


def spads_over_the_lane_refused(t):
    expect_refused_before_the_run(t, replay(t, before="togsim_inflight(ctx, 3)", spad=512),
                                  "work-item 0 (key 0) states inflight 3 and 512 bytes per lane of spad, and a lane's "
                                  "spad holds 1024 (vpu_spad_size_kb_per_lane: 1)")


CASES = [
    Case("one_resident_at_inflight_1", one_resident_at_inflight_1),
    Case("three_resident_at_inflight_3", three_resident_at_inflight_3),
    Case("unstated_is_two_when_twice_fits", unstated_is_two_when_twice_fits),
    Case("every_core_admits_each_cycle", every_core_admits_each_cycle),
    Case("api_three_resident", api_three_resident),
    Case("inflight_times_spad_fills_the_lane_runs", inflight_times_spad_fills_the_lane_runs),
    Case("refused.after_a_dispatch", after_a_dispatch_refused),
    Case("refused.second_call", second_call_refused),
    Case("refused.below_one", below_one_refused),
    Case("refused.spads_over_the_lane", spads_over_the_lane_refused),
]
