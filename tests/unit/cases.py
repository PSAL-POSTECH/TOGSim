"""TensorTiling, the DRAM addresses of a MOVIN and the bytes its responses deliver, checked without the simulator by
build/bin/tensor_tiling_test; the threads the DRAM channels run on, by build/bin/channel_threads_test."""
from togtest import Case

CHECKS = ["row_major_is_pitched_runs", "tiled_is_one_run", "footprint_pads_to_whole_tiles", "responses_add_up_to_the_load",
          "int4_packs_into_its_request"]


THREADS = ["every_part_runs_once_a_round", "a_thrown_exception_reaches_the_caller"]


def check(binary, name):
    """The named check of the unit test `binary` prints its `ok` line and exits 0."""
    def case(t):
        run = t.execute(binary, [name])
        if run.rc != 0 or not run.log.startswith("ok "):
            run.fail(f"expected {binary} {name} to print ok and exit 0, got exit {run.rc}: "
                     f"{run.log.strip() or 'no output'}")
    return case


CASES = [Case(f"tensor_tiling.{name}", check("tensor_tiling_test", name)) for name in CHECKS] + \
        [Case(f"channel_threads.{name}", check("channel_threads_test", name)) for name in THREADS]
