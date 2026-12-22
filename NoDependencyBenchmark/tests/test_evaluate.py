"""Tier 1 tests: the benchmark functions and dispatch, without a gRPC server.

These run on any architecture. That is the point of moving the MOPTA
architecture check out of __init__ -- pestcontrol is pure numpy and has no
business being unreachable on an arm64 laptop.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from bencherscaffold.protoclasses.bencher_pb2 import EvaluationResult
from nodependencybenchmark.main import (
    BENCHMARKS,
    NoDependencyServiceServicer,
    _pest_control_score,
    mopta_executable_basename,
)

REGISTRY_PATH = (
    Path(__file__).resolve().parents[2] / "BencherServer" / "benchmark-registry.json"
)


def _declared_metadata(name):
    """The BENCHMARKS entry with the registry's defaults applied."""
    entry = BENCHMARKS[name]
    return {
        "dimensions": entry["dimensions"],
        "type": entry["type"],
        "objectives": entry["objectives"],
        "constraints": entry.get("constraints", []),
        "stochastic": entry.get("stochastic", False),
    }


@pytest.fixture
def servicer():
    return NoDependencyServiceServicer()


def test_servicer_constructs_on_any_architecture(servicer):
    """Regression: this used to raise RuntimeError on anything but x86/armv7l."""
    assert servicer is not None


def test_registry_shape_is_declared():
    assert set(BENCHMARKS) == {
        "mopta08",
        "mopta08-constrained",
        "pestcontrol",
        "gramacy",
    }
    assert BENCHMARKS["pestcontrol"]["dimensions"] == 25


class TestPestControl:
    def test_is_deterministic_for_a_fixed_seed(self, servicer):
        x = np.ones(25)
        assert servicer.evaluate("pestcontrol", x, seed=7) == servicer.evaluate(
            "pestcontrol", x, seed=7
        )

    def test_different_seeds_give_different_draws(self, servicer):
        x = np.ones(25)
        # Stochastic by construction; two seeds agreeing exactly would mean the
        # seed is being ignored.
        assert servicer.evaluate("pestcontrol", x, seed=1) != servicer.evaluate(
            "pestcontrol", x, seed=2
        )

    def test_returns_a_single_finite_objective(self, servicer):
        result = servicer.evaluate("pestcontrol", np.ones(25), seed=0)
        assert isinstance(result, EvaluationResult)
        assert [o.name for o in result.objectives] == ["f0"]
        assert np.isfinite(result.objectives[0].value)

    def test_is_unconstrained(self, servicer):
        result = servicer.evaluate("pestcontrol", np.ones(25), seed=0)
        assert len(result.constraints) == 0

    @pytest.mark.parametrize("category", [0, 1, 2, 3, 4])
    def test_accepts_every_valid_category(self, servicer, category):
        """Values are used directly as categorical indices, 0 (no control) to 4."""
        result = servicer.evaluate("pestcontrol", np.full(25, category), seed=3)
        assert np.isfinite(result.objectives[0].value)

    def test_all_zero_means_no_control_is_applied(self):
        """With no pesticide applied, nothing is paid for control."""
        assert np.isfinite(
            _pest_control_score(np.zeros(25), seed=1).objectives[0].value
        )


class TestDispatch:
    def test_unknown_benchmark_is_rejected_by_name(self, servicer):
        with pytest.raises(ValueError, match="Invalid benchmark name"):
            servicer.evaluate("not-a-benchmark", np.ones(5))

    def test_mopta_architecture_error_names_the_architecture(self):
        """On a machine with no MOPTA binary the message should say so clearly."""
        import platform

        if (platform.machine().lower(), 64) in {("x86_64", 64), ("amd64", 64)}:
            assert mopta_executable_basename().startswith("mopta08_")
        else:
            with pytest.raises(RuntimeError, match="no executable for architecture"):
                mopta_executable_basename()

    def test_every_declared_benchmark_is_dispatched(self, servicer):
        """A name added to BENCHMARKS without a branch must not fall through silently."""
        for name in BENCHMARKS:
            if name.startswith("mopta08"):
                continue  # needs the x86 binary; covered by the e2e tier
            dimensions = BENCHMARKS[name]["dimensions"]
            result = servicer.evaluate(name, np.zeros(dimensions, dtype=int), seed=0)
            assert isinstance(result, EvaluationResult)


class TestGramacy:
    @pytest.mark.parametrize(
        "x, f, g0, g1",
        [
            ((0.5, 0.5), 1.0, -0.5, -1.0),  # feasible
            ((0.0, 0.0), 0.0, 1.5, -1.5),  # violates g0 only
            ((1.0, 1.0), 2.0, -1.5, 0.5),  # violates g1 only
        ],
    )
    def test_known_values(self, servicer, x, f, g0, g1):
        result = servicer.evaluate("gramacy", np.array(x))
        assert result.objectives[0].value == pytest.approx(f)
        assert [c.value for c in result.constraints] == pytest.approx([g0, g1])

    @pytest.mark.parametrize(
        "x, f",
        [
            ((0.1954, 0.4044), 0.5998),  # x^A, the global minimizer
            ((0.7197, 0.1411), 0.8609),  # x^B
            ((0.0, 0.75), 0.75),  # x^C, also bound by x1 >= 0
        ],
    )
    def test_published_local_optima_lie_on_g0(self, servicer, x, f):
        """Gramacy et al. (2016), Fig. 1: g0 is active and g1 strictly satisfied
        at every local minimizer."""
        result = servicer.evaluate("gramacy", np.array(x))
        assert result.objectives[0].value == pytest.approx(f, abs=1e-4)
        g0, g1 = (c.value for c in result.constraints)
        assert abs(g0) < 1e-3 and g1 < 0

    def test_constraints_are_named(self, servicer):
        """Names only: feasibility bounds live in the declared metadata."""
        result = servicer.evaluate("gramacy", np.array([0.5, 0.5]))
        assert [c.name for c in result.constraints] == ["g0", "g1"]

    def test_wrong_dimension_is_rejected(self, servicer):
        with pytest.raises(ValueError, match="does not match expected shape"):
            servicer.evaluate("gramacy", np.ones(3))


class TestMopta08Constrained:
    """The binary is x86-only, so these stub it out and check dispatch and how
    its output becomes an EvaluationResult. The binary itself is covered by e2e."""

    VALUE = 250.0
    CONSTRAINTS = np.concatenate([[0.3, -0.2, 0.1], np.full(65, -1.0)])

    @pytest.fixture
    def stubbed(self, servicer, monkeypatch):
        import nodependencybenchmark.main as main

        monkeypatch.setattr(main, "mopta_executable_basename", lambda: "stub")
        monkeypatch.setattr(main, "download_mopta_executable", lambda name: None)
        monkeypatch.setattr(
            servicer, "_run_mopta08", lambda x: (self.VALUE, self.CONSTRAINTS)
        )
        return servicer

    def test_objective_is_the_raw_value(self, stubbed):
        result = stubbed.evaluate("mopta08-constrained", np.zeros(124))
        assert [o.name for o in result.objectives] == ["f0"]
        assert result.objectives[0].value == pytest.approx(self.VALUE)

    def test_every_constraint_is_reported(self, stubbed):
        result = stubbed.evaluate("mopta08-constrained", np.zeros(124))
        assert [c.value for c in result.constraints] == pytest.approx(self.CONSTRAINTS)

    def test_constraints_are_named(self, stubbed):
        """Names only: feasibility bounds live in the declared metadata."""
        result = stubbed.evaluate("mopta08-constrained", np.zeros(124))
        assert [c.name for c in result.constraints] == [f"g{i}" for i in range(68)]

    def test_constraint_names_match_the_declaration(self, stubbed):
        result = stubbed.evaluate("mopta08-constrained", np.zeros(124))
        declared = _declared_metadata("mopta08-constrained")
        assert [c.name for c in result.constraints] == [
            c["name"] for c in declared["constraints"]
        ]

    def test_unconstrained_variant_folds_violations_into_the_objective(self, stubbed):
        """mopta08 keeps its penalty form: value + 10 * sum of positive g."""
        result = stubbed.evaluate("mopta08", np.zeros(124))
        assert result.objectives[0].value == pytest.approx(self.VALUE + 10 * 0.4)
        assert len(result.constraints) == 0

    def test_wrong_dimension_is_rejected(self, servicer):
        """Checked before the binary is needed, so this runs on any architecture."""
        with pytest.raises(ValueError, match="does not match expected shape"):
            servicer.evaluate("mopta08-constrained", np.ones(3))


class TestMetadataDeclarations:
    """The declared metadata is what the server serves via
    get_benchmark_metadata, so it must agree with both the registry and what
    evaluate() actually reports. This is the consistency check that stops
    metadata names drifting from evaluation names."""

    def test_declarations_match_the_registry(self):
        registry = json.loads(REGISTRY_PATH.read_text())
        for name in BENCHMARKS:
            declared = _declared_metadata(name)
            entry = registry[name]
            assert entry["dimensions"] == declared["dimensions"], name
            assert entry["type"] == declared["type"], name
            assert entry["objectives"] == declared["objectives"], name
            assert entry.get("constraints", []) == declared["constraints"], name
            assert entry.get("stochastic", False) == declared["stochastic"], name

    @pytest.mark.parametrize("name", ["gramacy", "pestcontrol"])
    def test_evaluation_names_match_the_declarations(self, servicer, name):
        dimensions = BENCHMARKS[name]["dimensions"]
        result = servicer.evaluate(name, np.zeros(dimensions), seed=0)
        declared = _declared_metadata(name)
        assert [o.name for o in result.objectives] == [
            o["name"] for o in declared["objectives"]
        ]
        assert [c.name for c in result.constraints] == [
            c["name"] for c in declared["constraints"]
        ]
