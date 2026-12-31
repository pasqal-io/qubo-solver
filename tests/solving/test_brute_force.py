# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

from __future__ import annotations

import itertools

import numpy as np
import pytest
import pytest_check as check

from qubosolver import Candidate, Instance, solving
from qubosolver.solving.classical.brute_force import _LARGE_INSTANCE_SIZE

# Smallest size that triggers the no-time_limit warning.
_WARNED_SIZE = _LARGE_INSTANCE_SIZE + 1


def _reference_sorted(instance: Instance) -> list[Candidate]:
    """All candidate solutions sorted by ascending cost, by exhaustive search."""
    solutions = [
        Candidate(bitstring=b, cost=instance.cost(b))
        for b in np.asarray(list(itertools.product([0, 1], repeat=instance.size)), dtype=np.int8)
    ]
    solutions.sort(key=lambda s: s.cost)
    return solutions


def sample_qubo() -> Instance:
    return Instance(
        np.asarray(
            [
                [0.0, -2.0, 1.0, 1.0],
                [-2.0, 0.0, -2.0, 1.0],
                [1.0, -2.0, 0.0, -2.0],
                [1.0, 1.0, -2.0, 0.0],
            ]
        )
    )


def test_returns_global_optimum() -> None:
    instance = sample_qubo()
    optimum = _reference_sorted(instance)[0]

    solution = solving.brute_force.solve(instance, top_k=1)

    check.equal(len(solution), 1)
    check.equal(solution[0].cost, optimum.cost)
    # optimum may be degenerate; assert on cost, not the exact bitstring.
    best = solution[0].bitstring
    check.equal(instance.cost(best), optimum.cost)


def test_top_k_sorted_matches_reference() -> None:
    instance = sample_qubo()
    reference_costs = [s.cost for s in _reference_sorted(instance)[:3]]

    solution = solving.brute_force.solve(instance, top_k=3)

    check.equal(len(solution), 3)
    costs = solution.costs.tolist()
    # Sorted ascending and equal to the three lowest reference costs.
    check.equal(costs, sorted(costs))
    check.equal(costs, reference_costs)


def test_top_k_capped_at_2_to_the_n() -> None:
    # A 2-variable QUBO has only 4 assignments; asking for more returns 4.
    Q = np.asarray([[1.0, -1.0], [-1.0, 1.0]])

    solution = solving.brute_force.solve(Instance(Q), top_k=100)

    check.equal(len(solution), 4)


def test_probabilities_are_normalised() -> None:
    solution = solving.brute_force.solve(sample_qubo(), top_k=3)

    check.almost_equal(solution.probabilities.sum().item(), 1.0)


def test_empty_instance_returns_zero_length_solution() -> None:
    instance = Instance(np.zeros((0, 0)))
    solution = solving.brute_force.solve(instance)

    check.is_true(solution.check_consistency(instance=instance, raise_on_failure=True))
    check.equal(len(solution), 1)
    check.equal(solution[0].string, "")
    check.equal(solution[0].cost, 0.0)
    check.equal(solution[0].count, 1)
    check.equal(solution.probabilities[0], 1.0)


@pytest.mark.parametrize("size", [0, 4])
def test_zero_top_k_returns_empty_solution(size: int) -> None:
    instance = sample_qubo() if size else Instance(np.zeros((0, 0)))

    solution = solving.brute_force.solve(instance, top_k=0)

    check.is_true(solution.check_consistency(instance=instance, raise_on_failure=True))
    check.equal(len(solution), 0)
    check.equal(solution.bitstrings.shape, (0, size))


def test_time_limit_returns_best_so_far_without_enumerating_all() -> None:
    # 24 variables => ~1.6e7 assignments. A tiny budget must return promptly with
    # the requested number of bitstrings rather than hang or exhaust memory.
    instance = Instance(
        np.asarray(np.random.default_rng(26).standard_normal((24, 24)), dtype=np.float64),
        symmetrize=True,
    )

    solution = solving.brute_force.solve(instance, top_k=2, time_limit=0.05)

    check.equal(len(solution), 2)
    # Costs are consistent with the instance (sanity: finite, correctly evaluated).
    for b in solution.bitstrings:
        check.is_true(np.isfinite(instance.cost(b)))


def test_zero_time_limit_stops_early() -> None:
    size = 20
    instance = Instance(
        np.asarray(np.random.default_rng(27).standard_normal((size, size)), dtype=np.float64),
        symmetrize=True,
    )

    solution = solving.brute_force.solve(instance, top_k=None, time_limit=0.0)

    check.less(len(solution), 2**size)


def test_large_instance_with_no_time_limit_logs_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Just above the threshold; enumerating it with top_k=1 still completes
    # quickly enough for a test.
    instance = Instance(
        np.asarray(
            np.random.default_rng(1).standard_normal((_WARNED_SIZE, _WARNED_SIZE)), dtype=np.float64
        ),
        symmetrize=True,
    )

    with caplog.at_level("WARNING", logger="qubosolver.solving.classical.brute_force"):
        solving.brute_force.solve(instance, top_k=1, time_limit=float("inf"))

    check.is_true(any("time_limit" in record.message for record in caplog.records))


def test_large_instance_with_finite_time_limit_does_not_log_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    instance = Instance(
        np.asarray(
            np.random.default_rng(1).standard_normal((_WARNED_SIZE, _WARNED_SIZE)), dtype=np.float64
        ),
        symmetrize=True,
    )

    with caplog.at_level("WARNING", logger="qubosolver.solving.classical.brute_force"):
        solving.brute_force.solve(instance, top_k=1, time_limit=5.0)

    check.equal(len(caplog.records), 0)


def test_small_instance_with_no_time_limit_does_not_log_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING", logger="qubosolver.solving.classical.brute_force"):
        solving.brute_force.solve(sample_qubo(), top_k=1, time_limit=float("inf"))

    check.equal(len(caplog.records), 0)


@pytest.mark.parametrize("top_k", [-1, -3])
def test_negative_top_k_raises(top_k: int) -> None:
    instance = Instance(np.asarray([[-1.0, 0.5], [0.5, -2.0]]))

    with pytest.raises(ValueError, match="top_k"):
        solving.brute_force.solve(instance, top_k=top_k)
