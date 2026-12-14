"""Every machine config under configs/ follows tpuv6e's convention, loads as it is shipped and replays a small TOG
to its Total line."""
import yaml

from togtest import MIB, REPO, Case, Failure

CONFIGS = REPO / "configs"
SHIPPED = [
    "tpuv3_booksim",
    "tpuv3",
    "tpuv3_half",
    "tpuv4",
    "tpuv6e",
    "tpuv3_32x32",
    "tpuv3_8x8",
]


def units(name):
    """The unit table of the TOG on configs/<name>.yml: 256 rows of the array unit named after its pytorchsim_* entry
    (TPUV6E_MXU for pytorchsim_tpuv6e), and 100 cycles of the Vpu."""
    isa = yaml.safe_load((CONFIGS / f"{name}.yml").read_text())["isa"]
    accel = next(str(entry) for entry in isa if str(entry).startswith("pytorchsim_"))
    return [(0, f"{accel[len('pytorchsim_'):].upper()}_MXU.rows", "rows", 1, 256), (0, "Vpu", "cycles", 1, 100)]


REMOVED = ("systolic_array_split",)   # no array split


def every_config_is_listed(t):
    """SHIPPED is configs/*.yml: a config added without a case, or one renamed or removed, fails here by name."""
    on_disk = sorted(p.stem for p in CONFIGS.glob("*.yml"))
    if on_disk != sorted(SHIPPED):
        raise Failure(f"expected configs/*.yml to be the {len(SHIPPED)} listed in tests/configs/cases.py; "
                      f"not listed: {sorted(set(on_disk) - set(SHIPPED))}, not in configs/: "
                      f"{sorted(set(SHIPPED) - set(on_disk))}")


def breaks_convention(config):
    """What the config `config` (a parsed YAML mapping) lacks of the convention: an isa list with exactly one
    pytorchsim_* and one zvl<N>b entry, vcix and a non-empty address_map as mappings, and no systolic_array_split.
    Empty when it follows it."""
    isa = config.get("isa")
    accel = [entry for entry in isa if str(entry).startswith("pytorchsim_")] if isinstance(isa, list) else []
    lacks = [] if len(accel) == 1 else [f"an isa list with exactly one pytorchsim_* entry (isa: {isa})"]
    entries = [str(entry) for entry in isa] if isinstance(isa, list) else []
    zvl = [entry for entry in entries if entry[:3] == "zvl" and entry[-1:] == "b" and entry[3:-1].isdigit()]
    if isinstance(isa, list) and len(zvl) != 1:
        lacks.append(f"exactly one zvl<N>b entry in isa, the vector length (isa: {isa})")
    lacks += [key for key in ("vcix", "address_map") if key not in config]
    lacks += [f"{key} as a mapping ({key}: {config[key]!r})" for key in ("vcix", "address_map")
              if key in config and not isinstance(config[key], dict)]
    if config.get("address_map") == {}:
        lacks.append("address_map with its addresses (address_map: {})")
    lacks += [f"no {key}, which TOGSim does not read ({key}: {config[key]!r})" for key in REMOVED if key in config]
    return lacks


def follows_convention(name):
    """configs/<name>.yml, read with PyYAML, states what breaks_convention asks for."""
    def case(t):
        lacks = breaks_convention(yaml.safe_load((CONFIGS / f"{name}.yml").read_text()))
        if lacks:
            raise Failure(f"expected configs/{name}.yml to follow tpuv6e's convention, it lacks: {'; '.join(lacks)}")
    return case


def convention_names_what_is_missing(t):
    """The check reads something: tpuv6e with each key taken away, a second pytorchsim_* entry, or a removed key
    stated, is named."""
    v6e = yaml.safe_load((CONFIGS / "tpuv6e.yml").read_text())
    for key in ("isa", "vcix", "address_map"):
        lacks = breaks_convention({k: v for k, v in v6e.items() if k != key})
        if len(lacks) != 1 or key not in lacks[0]:
            raise Failure(f"expected tpuv6e without {key} to be named as lacking it alone, got {lacks}")
    for what, broken in (
            ("an isa with two pytorchsim_* entries", {"isa": v6e["isa"] + ["pytorchsim_tpuv4"]}),
            ("an isa without zvl<N>b", {"isa": [e for e in v6e["isa"] if not e.startswith("zvl")]}),
            ("vcix: null", {"vcix": None}), ("an empty address_map", {"address_map": {}}),
            *((f"{key} stated", {key: 2}) for key in REMOVED)):
        if not breaks_convention({**v6e, **broken}):
            raise Failure(f"expected {what} to break the convention, it did not")


def loads_and_runs(name):
    """configs/<name>.yml replays the TOG with a unit table to exit 0, a Total line, both computes finished and no
    warning of a key TOGSim does not read; without a unit table it runs too, to the same total."""
    def case(t):
        tog, config = t.tog("load_compute_store_tog.cpp", tensors=(MIB, MIB)), CONFIGS / f"{name}.yml"
        run = t.simulate(tog, config, cycles=[600], units=units(name)).expect_ok()
        run.total_cycles()
        run.expect_no_warning("is not read by TOGSim")
        run.expect_no_warning("is no longer read by TOGSim")
        if len(run.computes()) != 2:
            run.fail(f"expected the computes of both work-items to finish, got {run.computes()}")
        bare = t.simulate(tog, config, cycles=[600]).expect_ok()
        if bare.total_cycles() != run.total_cycles():
            bare.fail(f"expected the run without a unit table to take {run.total_cycles()} cycles, as with one")
    return case


CASES = [Case("every_config_is_listed", every_config_is_listed),
         Case("convention_names_what_is_missing", convention_names_what_is_missing)] + [
    Case(name, loads_and_runs(name)) for name in SHIPPED] + [
    Case(f"{name}.follows_convention", follows_convention(name)) for name in SHIPPED]
