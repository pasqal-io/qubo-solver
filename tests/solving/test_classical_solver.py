# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
import pytest
import pytest_check as check

from qubosolver import Instance, Solution, bitstrings, solving

if TYPE_CHECKING:
    from types import ModuleType


def test_random() -> None:
    Q = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    instance = Instance(matrix=Q)

    # Solve the QUBO problem.
    solution = solving.random_sampling.solve(instance, num_samples=3)

    # Assert that the solution is an instance of Solution.
    check.is_instance(solution, Solution)
    check.equal(solution.num_variables, 2)  # two variables
    check.less_equal(len(solution), 3)
    check.is_true(solution.check_consistency(instance=instance, raise_on_failure=True))


@pytest.mark.parametrize("solve_module", [solving.tabu_search, solving.simulated_annealing])
def test_time_limit(simple_qubo_instance: Instance, solve_module: ModuleType) -> None:
    # Use a very large iteration limit so that the solver is stopped
    # by the time limit rather than by max_iter.
    start_time = time.perf_counter()
    solution = solve_module.solve(simple_qubo_instance, max_iter=100_000_000, time_limit=0.01)
    elapsed_time = time.perf_counter() - start_time

    # Check that a valid solution is returned and that the solver
    # stops well before reaching the large iteration limit.
    assert isinstance(solution, Solution)
    assert elapsed_time < 1.0


@pytest.mark.parametrize(
    "solve_module",
    [
        solving.random_sampling,
        solving.tabu_search,
        solving.simulated_annealing,
        solving.trivial_solution_search,
        pytest.param(solving.cplex, marks=pytest.mark.extras),
        solving.brute_force,
        solving.iterative_bitflip_local_search,
    ],
    ids=[
        "random_sampling",
        "tabu_search",
        "simulated_annealing",
        "trivial_solution_search",
        "cplex",
        "brute_force",
        "iterative_bitflip_local_search",
    ],
)
def test_classical_solve_empty_instance(solve_module: ModuleType) -> None:
    instance = Instance()

    solution = solve_module.solve(instance)

    assert isinstance(solution, Solution)
    check.is_true(solution.check_consistency(instance=instance, raise_on_failure=True))
    check.equal(len(solution), 1)
    check.equal(solution[0].string, "")
    check.equal(solution[0].cost, 0.0)
    check.equal(solution[0].count, 1)
    check.equal(solution.probabilities[0], 1.0)


@pytest.mark.parametrize(
    "solve_module",
    [solving.tabu_search, solving.iterative_bitflip_local_search, solving.simulated_annealing],
)
def test_zero_variable_instance_sums_start_counts(solve_module: ModuleType) -> None:
    """On a zero-variable instance, the single empty bitstring carries every start's count."""
    instance = Instance()
    starts = Solution(
        bitstrings=np.zeros((2, 0), dtype=np.int8), counts=np.asarray([2, 3], dtype=np.int64)
    )

    solution = solve_module.solve(instance, starts=starts)

    np.testing.assert_array_equal(solution.bitstrings, np.zeros((1, 0), dtype=np.int8), strict=True)
    np.testing.assert_array_equal(solution.counts, np.asarray([5], dtype=np.int64), strict=True)
    check.is_true(solution.check_consistency(instance=instance, raise_on_failure=True))


@pytest.mark.parametrize(
    "solve_module",
    [solving.tabu_search, solving.iterative_bitflip_local_search, solving.simulated_annealing],
)
def test_zero_start_counts_give_zero_counts(solve_module: ModuleType) -> None:
    """Starts weighted zero are still searched, and their results weigh zero."""
    instance = Instance(np.asarray([[-1.0, 0.5], [0.5, -2.0]]))
    rows = bitstrings.from_strings(["00", "11"])
    starts = Solution(bitstrings=rows, counts=np.zeros(2, dtype=np.int64))

    solution = solve_module.solve(instance, starts=starts)

    check.greater(len(solution), 0)
    np.testing.assert_array_equal(
        solution.counts, np.zeros(len(solution), dtype=np.int64), strict=True
    )
    np.testing.assert_array_equal(solution.probabilities, np.zeros(len(solution)), strict=True)
    check.is_true(solution.check_consistency(instance=instance, raise_on_failure=True))


@pytest.mark.parametrize(
    "solve_module",
    [solving.tabu_search, solving.iterative_bitflip_local_search, solving.simulated_annealing],
)
@pytest.mark.parametrize("counts", [[-1, 2], [0.5, 0.5]])
def test_invalid_start_counts_raise(solve_module: ModuleType, counts: list[float]) -> None:
    """Start counts are weights: they must be non-negative integers."""
    instance = Instance(np.asarray([[-1.0, 0.5], [0.5, -2.0]]))
    rows = bitstrings.from_strings(["00", "11"])
    # Float counts are one of the invalid inputs under test.
    starts = Solution(bitstrings=rows, counts=np.asarray(counts))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="counts"):
        solve_module.solve(instance, starts=starts)


@pytest.mark.parametrize(
    "solve_module",
    [solving.tabu_search, solving.iterative_bitflip_local_search, solving.simulated_annealing],
)
def test_bare_bitstrings_as_starts_raise(solve_module: ModuleType) -> None:
    """Starts must be a Solution, not bare bitstrings."""
    instance = Instance(np.asarray([[-1.0, 0.5], [0.5, -2.0]]))
    rows = bitstrings.from_strings(["00", "11"])

    with pytest.raises(TypeError, match="starts must be a Solution"):
        solve_module.solve(instance, starts=rows)


@pytest.mark.parametrize(
    "solve_module",
    [solving.tabu_search, solving.iterative_bitflip_local_search, solving.simulated_annealing],
)
def test_start_counts_length_mismatch_raises(solve_module: ModuleType) -> None:
    """Starts must have exactly one count per bitstring."""
    instance = Instance(np.asarray([[-1.0, 0.5], [0.5, -2.0]]))
    rows = bitstrings.from_strings(["00", "11"])
    starts = Solution(bitstrings=rows, counts=np.ones(3, dtype=np.int64))

    with pytest.raises(ValueError, match="2 bitstrings but counts of shape"):
        solve_module.solve(instance, starts=starts)


@pytest.mark.parametrize(
    "solve_module",
    [solving.tabu_search, solving.iterative_bitflip_local_search, solving.simulated_annealing],
)
@pytest.mark.parametrize("value", [2, -1, 0.5])
def test_non_binary_start_bitstrings_raise(solve_module: ModuleType, value: float) -> None:
    instance = Instance(np.asarray([[-1.0, 2.0], [2.0, -1.0]]))
    bits = np.full((1, 2), value)
    starts = Solution(bitstrings=bits).count_once()

    with pytest.raises(ValueError, match="0 and 1"):
        solve_module.solve(instance, starts=starts)


@pytest.mark.parametrize(
    "solve_module",
    [solving.tabu_search, solving.iterative_bitflip_local_search, solving.simulated_annealing],
)
def test_empty_starts_return_a_new_solution(solve_module: ModuleType) -> None:
    instance = Instance(np.asarray([[-1.0, 2.0], [2.0, -1.0]]))
    starts = Solution.empty(2)

    solution = solve_module.solve(instance, starts=starts)

    check.is_not(solution, starts)
    check.equal(solution.bitstrings.shape, (0, 2))


@pytest.mark.parametrize(
    "solve_module",
    [solving.tabu_search, solving.iterative_bitflip_local_search, solving.simulated_annealing],
)
def test_two_dimensional_start_counts_raise(solve_module: ModuleType) -> None:
    instance = Instance(np.asarray([[-1.0, 2.0], [2.0, -1.0]]))
    starts = Solution.zeros(2)
    starts.counts = np.asarray([[1]], dtype=np.int64)

    with pytest.raises(ValueError, match="counts"):
        solve_module.solve(instance, starts=starts)


@pytest.mark.parametrize(
    "solve_module",
    [solving.tabu_search, solving.iterative_bitflip_local_search, solving.simulated_annealing],
)
def test_missing_start_counts_array_raises(solve_module: ModuleType) -> None:
    instance = Instance(np.asarray([[-1.0, 2.0], [2.0, -1.0]]))
    starts = Solution.zeros(2)
    starts.counts = None  # type: ignore[assignment]

    with pytest.raises(TypeError, match="counts"):
        solve_module.solve(instance, starts=starts)


@pytest.mark.parametrize(
    "solve_module",
    [solving.tabu_search, solving.iterative_bitflip_local_search, solving.simulated_annealing],
)
def test_negative_number_of_starts_raises(solve_module: ModuleType) -> None:
    instance = Instance(np.asarray([[-1.0, 2.0], [2.0, -1.0]]))

    with pytest.raises(ValueError, match="num_candidates"):
        solve_module.solve(instance, starts=-1)


@pytest.mark.parametrize(
    "solve_module",
    [solving.tabu_search, solving.iterative_bitflip_local_search, solving.simulated_annealing],
)
def test_negative_max_iter_raises(solve_module: ModuleType) -> None:
    instance = Instance(np.asarray([[-1.0, 2.0], [2.0, -1.0]]))

    with pytest.raises(ValueError, match="max_iter"):
        solve_module.solve(instance, starts=1, max_iter=-1)


@pytest.mark.parametrize(
    "solve_module",
    [solving.tabu_search, solving.iterative_bitflip_local_search, solving.simulated_annealing],
)
def test_non_int8_start_bitstrings_raise(solve_module: ModuleType) -> None:
    instance = Instance(np.asarray([[-1.0, 2.0], [2.0, -1.0]]))
    bits = np.ones((1, 2), dtype=np.int64)
    starts = Solution(bitstrings=bits).count_once()  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="dtype int8"):
        solve_module.solve(instance, starts=starts)
