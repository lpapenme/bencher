"""Guards benchmark-registry.json against drift from the services.

The registry is the only thing the front door advertises (BencherServer/main.py
reads it to build one stub per (host, port)), and it is what get_benchmark_metadata
serves to clients. Nothing at runtime validates it, so a wrong entry would
otherwise surface only inside a family service at RPC time, or as wrong metadata
handed to a client.

Each service now declares its own benchmarks, dimensionality and type, so these
tests can cross-check the two against each other statically. The schema test
also enforces the metadata rules BencherServer/README.md documents: feasibility
bounds that make sense, and reference points set on all objectives or none.
"""
import re

import pytest
from benchmarks import STOCHASTIC
from conftest import REPO_ROOT, declared_specs, dispatch_names, registry_by_port, rel

# Ports the front door knows how to override via env vars
# (BencherServer/src/bencherserver/main.py:20-42).
KNOWN_PORTS = {50053, 50054, 50055, 50056, 50057, 50058, 50059, 50060, 50061}

VALID_TYPES = {
    "purely_continuous", "purely_binary", "purely_categorical",
    "purely_ordinal_real", "purely_ordinal_int", "purely_integer", "mixed",
}

# port -> (service main.py, dispatch variables to read)
# Only families whose names are statically enumerable. IOH (prefix matching) and
# BO4Mob (regex) are checked separately below.
STATIC_FAMILIES = {
    50053: ("LassoBenchmarks/src/lassobenchmarks/main.py", {"BENCHMARKS"}),
    # Refactored to the declarative BENCHMARKS mapping. As each remaining
    # service follows, switch its entry here; once every service has, this table
    # collapses to a single variable name and dispatch_names' fallbacks for
    # `in [...]` / `== "..."` comparisons become dead code.
    50054: ("NoDependencyBenchmark/src/nodependencybenchmark/main.py", {"BENCHMARKS"}),
    50055: ("MaxSATBenchmarks/src/maxsatbenchmarks/main.py", {"BENCHMARKS"}),
    50056: ("EboBenchmarks/src/ebobenchmarks/main.py", {"BENCHMARKS"}),
    50057: ("MujocoBenchmarks/src/mujocobenchmarks/main.py", {"BENCHMARKS"}),
    50058: ("SVMBenchmarks/src/svmbenchmarks/main.py", {"BENCHMARKS"}),
    50061: ("BoTorchBenchmarks/src/botorchbenchmarks/main.py", {"BENCHMARKS"}),
}

IOH_PORT = 50059
IOH_PREFIXES = ("bbob-", "pbo-", "graph-")
BO4MOB_PORT = 50060
BO4MOB_MAIN = "BO4MobBenchmark/src/bo4mobbenchmark/main.py"


def test_registry_entries_have_the_expected_schema(registry):
    """Required keys on every entry: port, dimensions, type, objectives.

    objectives is required so a multi-objective benchmark cannot silently
    inherit the single-f0 default; constraints and stochastic are optional and
    default to empty and false (see BencherServer's metadata_from_registry_entry).
    """
    required = {"port", "dimensions", "type", "objectives"}
    optional = {"constraints", "stochastic"}
    bad = []
    for name, props in registry.items():
        keys = set(props)
        if missing := required - keys:
            bad.append(f"{name}: missing required keys {sorted(missing)}")
        if unexpected := keys - required - optional:
            bad.append(f"{name}: unexpected keys {sorted(unexpected)}")
        if missing:
            continue  # the checks below read the required keys
        if props["port"] not in KNOWN_PORTS:
            bad.append(f"{name}: port {props['port']} has no env-var override mapping")
        elif props["type"] not in VALID_TYPES:
            bad.append(f"{name}: unknown type {props['type']!r}")
        elif not (props["dimensions"] is None or
                  (isinstance(props["dimensions"], int) and props["dimensions"] > 0)):
            bad.append(f"{name}: dimensions must be a positive int or null, "
                       f"got {props['dimensions']!r}")
        elif "stochastic" in props and not isinstance(props["stochastic"], bool):
            bad.append(f"{name}: stochastic must be a bool, "
                       f"got {props['stochastic']!r}")
        bad += [f"{name}: {p}" for p in _objective_problems(props["objectives"])]
        bad += [f"{name}: {p}" for p in _constraint_problems(props.get("constraints", []))]
    assert not bad, "malformed registry entries:\n" + "\n".join(bad)


def _is_number(value) -> bool:
    """int or float, but not bool (which isinstance(..., int) would accept)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _duplicate_names(entries: list) -> list[str]:
    """Names used by more than one entry. Entries without a name are skipped:
    the callers already report those."""
    names = [e["name"] for e in entries if isinstance(e, dict) and "name" in e]
    return sorted({n for n in names if names.count(n) > 1})


def _objective_problems(objectives) -> list[str]:
    """Why an entry's objectives are malformed; empty when they are fine.

    A hypervolume reference point is one vector over all objectives, so a
    reference_point_coordinate on some objectives but not others has no meaning.
    """
    if not isinstance(objectives, list) or not objectives:
        return ["objectives must be a non-empty list"]
    problems = []
    for entry in objectives:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            problems.append(f"objective {entry!r} needs a string name")
            continue
        if set(entry) - {"name", "reference_point_coordinate"}:
            problems.append(f"objective {entry['name']!r} has unexpected keys "
                            f"{sorted(set(entry) - {'name', 'reference_point_coordinate'})}")
        if "reference_point_coordinate" in entry and not _is_number(entry["reference_point_coordinate"]):
            problems.append(f"objective {entry['name']!r} reference_point_coordinate must be a number")
    if duplicates := _duplicate_names(objectives):
        problems.append(f"duplicate objective names {duplicates}")
    with_reference = [isinstance(e, dict) and "reference_point_coordinate" in e for e in objectives]
    if any(with_reference) and not all(with_reference):
        problems.append("reference_point_coordinate must be set on every objective or on none")
    return problems


def _constraint_problems(constraints) -> list[str]:
    """Why an entry's constraints are malformed; empty when they are fine.

    A constraint is feasible when lower <= c <= upper, so one with neither
    bound would always be feasible. An equality constraint sets both bounds
    (lower == upper, or a tolerance band), as the proto's ConstraintSpec says.
    """
    if not isinstance(constraints, list):
        return ["constraints must be a list"]
    problems = []
    for entry in constraints:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            problems.append(f"constraint {entry!r} needs a string name")
            continue
        label = f"constraint {entry['name']!r}"
        if set(entry) - {"name", "type", "lower", "upper"}:
            problems.append(f"{label} has unexpected keys "
                            f"{sorted(set(entry) - {'name', 'type', 'lower', 'upper'})}")
        if entry.get("type") not in ("inequality", "equality"):
            problems.append(f"{label} type must be 'inequality' or 'equality', "
                            f"got {entry.get('type')!r}")
        bounds = {b: entry[b] for b in ("lower", "upper") if b in entry}
        if any(not _is_number(v) for v in bounds.values()):
            problems.append(f"{label} bounds must be numbers, got {bounds!r}")
            continue
        if not bounds:
            problems.append(f"{label} has no bounds, so it is always feasible")
        elif len(bounds) == 2 and bounds["lower"] > bounds["upper"]:
            problems.append(f"{label} has lower {bounds['lower']} > upper {bounds['upper']}")
        if entry.get("type") == "equality" and len(bounds) != 2:
            problems.append(f"{label} is an equality constraint, so it needs "
                            "both lower and upper")
    if duplicates := _duplicate_names(constraints):
        problems.append(f"duplicate constraint names {duplicates}")
    return problems


@pytest.mark.parametrize("objectives, expected", [
    ([{"name": "f0"}], None),
    ([{"name": "f0", "reference_point_coordinate": 1.0}, {"name": "f1", "reference_point_coordinate": 2}], None),
    ([], "non-empty"),
    ([{"name": "f0"}, {"name": "f0"}], "duplicate objective names"),
    ([{"name": "f0", "reference_point_coordinate": 1.0}, {"name": "f1"}], "every objective or on none"),
    ([{"name": "f0", "reference_point_coordinate": True}], "must be a number"),
    ([{"name": "f0", "weight": 1}], "unexpected keys"),
])
def test_objective_rules(objectives, expected):
    """The registry holds no multi-objective benchmark yet, so pin the rules here."""
    problems = _objective_problems(objectives)
    if expected is None:
        assert problems == []
    else:
        assert any(expected in p for p in problems), problems


@pytest.mark.parametrize("constraints, expected", [
    ([{"name": "g0", "type": "inequality", "upper": 0.0}], None),
    ([{"name": "g0", "type": "inequality", "lower": 5, "upper": 10}], None),
    ([{"name": "h0", "type": "equality", "lower": 0.0, "upper": 0.0}], None),
    ([{"name": "g0", "type": "inequality"}], "always feasible"),
    ([{"name": "g0", "type": "inequality", "lower": 2, "upper": 1}], "lower 2 > upper 1"),
    ([{"name": "h0", "type": "equality", "upper": 0.0}], "needs both lower and upper"),
    ([{"name": "g0", "type": "less_than", "upper": 0.0}], "type must be"),
    ([{"name": "g0", "type": "inequality", "upper": "0"}], "must be numbers"),
    ([{"name": "g0", "type": "inequality", "upper": 0.0}] * 2, "duplicate constraint names"),
])
def test_constraint_rules(constraints, expected):
    """No registry entry has an equality or two-sided constraint yet, so pin the rules here."""
    problems = _constraint_problems(constraints)
    if expected is None:
        assert problems == []
    else:
        assert any(expected in p for p in problems), problems


@pytest.mark.parametrize("port", sorted(STATIC_FAMILIES), ids=lambda p: str(p))
def test_registry_matches_what_the_service_dispatches(port, registry):
    """Every advertised name must be served, and every served name advertised."""
    main_rel, variables = STATIC_FAMILIES[port]
    served = dispatch_names(REPO_ROOT / main_rel, variables)
    listed = registry_by_port(registry).get(port, set())

    advertised_but_unserved = listed - served
    served_but_unadvertised = served - listed
    assert not advertised_but_unserved, (
        f"{main_rel} does not serve {sorted(advertised_but_unserved)}, "
        f"but the registry advertises them on port {port}")
    assert not served_but_unadvertised, (
        f"{main_rel} serves {sorted(served_but_unadvertised)}, "
        f"but they are missing from the registry (clients cannot reach them)")


def test_ioh_names_use_a_known_prefix(registry):
    """IOH dispatches by prefix at runtime, so only the prefix is checkable here.

    The exact name->problem check lives in IOHBenchmarks' own tests, where `ioh`
    is installed.
    """
    listed = registry_by_port(registry).get(IOH_PORT, set())
    assert listed, "no IOH benchmarks registered"
    bad = sorted(n for n in listed if not n.startswith(IOH_PREFIXES))
    assert not bad, f"IOH names must start with one of {IOH_PREFIXES}: {bad}"


def test_bo4mob_names_match_the_service_networks(registry):
    """BO4Mob templates 420 names from 5 networks, so check the networks.

    Every advertised name must belong to a declared network and carry that
    network's dimensionality (the OD-pair count of its CSV template).
    """
    networks = declared_specs(REPO_ROOT / BO4MOB_MAIN, "NETWORKS")
    assert networks, f"{BO4MOB_MAIN} declares no NETWORKS"

    listed = {n: registry[n] for n in registry_by_port(registry).get(BO4MOB_PORT, set())}
    assert listed, "no BO4Mob benchmarks registered"

    problems = []
    for name, entry in sorted(listed.items()):
        network = name.split("_")[0]
        if network not in networks:
            problems.append(f"{name}: network {network!r} is not declared by the service")
            continue
        expected = networks[network].get("dimensions")
        if expected is not None and entry["dimensions"] != expected:
            problems.append(f"{name}: registry says {entry['dimensions']} dims, "
                            f"the {network} template has {expected}")
    assert not problems, "BO4Mob registry drift:\n" + "\n".join(problems[:10])


def test_every_bo4mob_network_is_represented_in_the_registry(registry):
    """A declared network with no registry entries is unreachable."""
    networks = declared_specs(REPO_ROOT / BO4MOB_MAIN, "NETWORKS")
    listed = registry_by_port(registry).get(BO4MOB_PORT, set())
    missing = sorted(n for n in networks
                     if not any(name.startswith(f"{n}_") for name in listed))
    assert not missing, f"networks the service serves but the registry omits: {missing}"


def test_every_known_port_is_represented(registry):
    """A service with no registry entries is unreachable through the front door."""
    present = set(registry_by_port(registry))
    missing = KNOWN_PORTS - present
    assert not missing, f"ports with no registered benchmarks: {sorted(missing)}"


def test_readme_table_agrees_with_the_registry(registry):
    """README's benchmark table duplicates the registry; keep the two in step.

    Only names and dimensions are cross-checked -- the table also carries source
    and noisiness columns that have no registry counterpart. Rows whose name ends
    in `_*` are templated families (the BO4Mob networks): every registry entry
    with that prefix must carry the stated dimensionality.
    """
    readme = (REPO_ROOT / "README.md").read_text()
    rows = re.findall(r"^\|\s*([A-Za-z0-9_.*-]+)\s*\|\s*(\d+|any)\s*\|",
                      readme, re.MULTILINE)
    assert rows, "no parseable benchmark table in README.md"

    mismatches = []
    for name, dims in rows:
        expected_any = dims == "any"
        if name.endswith("_*"):
            prefix = name[:-1]
            matching = {n: p for n, p in registry.items() if n.startswith(prefix)}
            if not matching:
                mismatches.append(f"README lists {name!r}, but no registry entry "
                                  f"starts with {prefix!r}")
                continue
            wrong = {n: p["dimensions"] for n, p in matching.items()
                     if p["dimensions"] != (None if expected_any else int(dims))}
            if wrong:
                sample = sorted(wrong.items())[:3]
                mismatches.append(f"{name}: README says {dims} dims, but "
                                  f"{len(wrong)} registry entries differ, e.g. {sample}")
            continue

        if name not in registry:
            mismatches.append(f"README lists {name!r}, which is not in the registry")
            continue
        actual = registry[name]["dimensions"]
        if expected_any and actual is not None:
            mismatches.append(f"{name}: README says any-dimensional, registry says {actual}")
        elif not expected_any and actual != int(dims):
            mismatches.append(f"{name}: README says {dims} dims, registry says {actual}")

    assert not mismatches, "README/registry drift:\n" + "\n".join(mismatches)


# Services that declare dimensionality and type alongside their dispatch. The
# registry records both for every benchmark but no runtime code reads either, so
# without this check they are free to drift from what the service actually wants.
DECLARING_FAMILIES = {
    port: main_rel for port, (main_rel, variables) in STATIC_FAMILIES.items()
    if "BENCHMARKS" in variables
}


@pytest.mark.parametrize("port", sorted(DECLARING_FAMILIES), ids=lambda p: str(p))
def test_declared_dimensions_and_type_match_the_registry(port, registry):
    specs = declared_specs(REPO_ROOT / DECLARING_FAMILIES[port])
    assert specs, f"{DECLARING_FAMILIES[port]} declares no BENCHMARKS specs"

    mismatches = []
    for name, fields in specs.items():
        entry = registry.get(name)
        if entry is None:
            mismatches.append(f"{name}: declared by the service, absent from the registry")
            continue
        for field in ("dimensions", "type"):
            if field in fields and fields[field] != entry[field]:
                mismatches.append(
                    f"{name}: service declares {field}={fields[field]!r}, "
                    f"registry says {entry[field]!r}")
    assert not mismatches, "service/registry drift:\n" + "\n".join(mismatches)


CHECKED = "&#x2611"   # README's "noisy" tick
UNCHECKED = "&#x2612"


def test_readme_noisy_column_matches_the_declared_stochastic_set():
    """README's Noisy column is what users rely on when reporting results.

    It is maintained by hand and had drifted: `pestcontrol` and `rover` were
    marked clean despite returning a different value on every call. The test
    suite's STOCHASTIC set decides which benchmarks may carry a golden, so the
    two must agree.
    """
    readme = (REPO_ROOT / "README.md").read_text()
    rows = re.findall(
        r"^\|\s*([A-Za-z0-9_.*-]+)\s*\|\s*(?:\d+|any)\s*\|[^|]*\|[^|]*\|\s*(&#x261[12]);\s*\|",
        readme, re.MULTILINE)
    assert rows, "no parseable Noisy column in README.md"

    marked_noisy = {name for name, mark in rows if mark == CHECKED}
    listed = {name for name, _ in rows}

    missing = sorted((STOCHASTIC & listed) - marked_noisy)
    spurious = sorted(marked_noisy - STOCHASTIC)
    assert not missing, (
        f"README marks these clean but the tests treat them as stochastic: {missing}")
    assert not spurious, (
        f"README marks these noisy but the tests expect them deterministic "
        f"(so they may carry a golden): {spurious}")
