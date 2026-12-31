# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import pytest_check as check
import qoolqit
from qoolqit.devices.device import AnalogDevice, AnalogDeviceWithDMM
from qoolqit.register import Register

from qubosolver import Candidate, Instance, LocalEmulator, Solution, solving
from qubosolver.utils import analysis

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence


def gather_optimal_solutions(data: Iterable[Candidate]) -> list[Candidate]:
    min_cost = min(d.cost for d in data)
    return [d for d in data if np.allclose(d.cost, min_cost)]


def probability_based_ojective(
    solution: Solution,
) -> float:
    optimal_solutions = gather_optimal_solutions(solution)
    check.is_not(optimal_solutions, [])
    min_cost = optimal_solutions[0].cost
    optimal = np.isclose(solution.costs, min_cost)
    total_prob = float(solution.probabilities[optimal].sum())
    # Weight in % of cost
    w = math.copysign(0.5, min_cost)
    weighted_cost = min_cost * (1.0 + w * (1.0 - total_prob))

    optimal_bitstrings = [s.string for s in optimal_solutions]
    print(
        f"Best bitstrings: {optimal_bitstrings}, cost: {min_cost}, "
        f"total probability: {total_prob}, weighted cost: {weighted_cost} "
    )

    return weighted_cost


@pytest.mark.duration(2)
@pytest.mark.parametrize("seed", [44445, 1218, 990])
@pytest.mark.parametrize("use_probability_based_objective", [True, False])
def test_equilateral_triangular_qubo(seed: int, *, use_probability_based_objective: bool) -> None:
    rng = np.random.default_rng(seed)

    spacing = 1.1

    # Set a Register and compute the associated QUBO
    # Equilateral triangle centered on origin
    vertices = spacing * np.asarray(
        [
            [0.0, 1.0 / np.sqrt(3.0)],
            [-0.5, -0.5 / np.sqrt(3.0)],
            [0.5, -0.5 / np.sqrt(3.0)],
        ]
    )
    register = Register.from_coordinates(vertices)
    # Choose scaling factor so that coefficients and costs are in a human readable range (~10)
    Q = 10.0 * np.asarray(register.interaction_matrix(), dtype=np.float64)
    # Choose diagonal coefficients so that the solutions are 011, 101 and 110
    Q = Q - 2.5 * np.eye(3) * Q[0, 1]

    instance = Instance(Q)

    bf_solution = solving.brute_force.solve(instance, top_k=None)
    # Get all bitstrings with minimum cost
    expected_optimal_solutions = gather_optimal_solutions(bf_solution)
    check.is_not(expected_optimal_solutions, [])

    print(f"\nExpected Minimum cost: {expected_optimal_solutions[0].cost}")
    print(f"All expected optimal bitstrings: {[s.string for s in expected_optimal_solutions]}")
    print(f"Number of expected optimal solutions: {len(expected_optimal_solutions)}\n")

    config = solving.drive_bayesian_search.Config(num_evaluations=11)
    if use_probability_based_objective:
        config.objective_fn = probability_based_ojective

    qubo_solution, _ = solving.drive_bayesian_search.solve(
        instance,
        register,
        backend=LocalEmulator(rng=rng),
        device=AnalogDevice(),
        dmm=False,
        config=config,
        rng=rng,
    )
    print(f"{analysis.to_dataframe([qubo_solution])}")

    check.is_true(qubo_solution.check_consistency(instance=instance, raise_on_failure=True))
    optimal_solutions = gather_optimal_solutions(qubo_solution)
    check.is_not(optimal_solutions, [])

    min_cost = optimal_solutions[0].cost
    check.almost_equal(min_cost, expected_optimal_solutions[0].cost)

    expected_optimal_bitstrings = [s.string for s in expected_optimal_solutions]
    for solution in optimal_solutions:
        check.is_in(solution.string, expected_optimal_bitstrings)

    if use_probability_based_objective:
        optimal = np.isclose(qubo_solution.costs, min_cost)
        total_optimal_probability = float(qubo_solution.probabilities[optimal].sum())
        check.greater(total_optimal_probability, 0.3)

    print(f"\nMinimum cost: {min_cost}")
    print(f"All optimal bitstrings: {[s.string for s in optimal_solutions]}")
    print(f"Number of optimal solutions: {len(optimal_solutions)}\n")


@pytest.mark.duration(4)
@pytest.mark.parametrize("seed", [600, 6983, 5674])
@pytest.mark.parametrize("use_probability_based_objective", [True, False])
def test_triangular_qubo(seed: int, *, use_probability_based_objective: bool) -> None:
    rng = np.random.default_rng(seed)

    spacing = 1.5

    # Set a Register and compute the associated QUBO
    vertices = spacing * np.asarray(
        [
            [0.0, 0.5],
            [-0.8, -0.4],
            [0.2, -0.15],
        ]
    )
    register = Register.from_coordinates(vertices)

    # Choose scaling factor so that coefficients and costs are in a human readable range (~10)
    Q = 400.0 * np.asarray(register.interaction_matrix(), dtype=np.float64)
    # Choose diagonal coefficients so that the solution is 110
    Q = Q - 2.5 * np.eye(3) * Q[0, 1]

    instance = Instance(Q)

    bf_solution = solving.brute_force.solve(instance, top_k=None)

    # Get all bitstrings with minimum cost
    expected_optimal_solutions = gather_optimal_solutions(bf_solution)
    check.is_not(expected_optimal_solutions, [])

    print(f"\nExpected Minimum cost: {expected_optimal_solutions[0].cost}")
    print(f"All expected optimal bitstrings: {[s.bitstring for s in expected_optimal_solutions]}")
    print(f"Number of expected optimal solutions: {len(expected_optimal_solutions)}\n")

    config = solving.drive_bayesian_search.Config(num_evaluations=20)
    if use_probability_based_objective:
        config.objective_fn = probability_based_ojective

    qubo_solution, _ = solving.drive_bayesian_search.solve(
        instance,
        register,
        backend=LocalEmulator(num_shots=500, rng=rng),
        device=AnalogDevice(),
        dmm=False,
        config=config,
        rng=rng,
    )
    print(f"{analysis.to_dataframe([qubo_solution])}")

    check.is_true(qubo_solution.check_consistency(instance=instance, raise_on_failure=True))
    optimal_solutions = gather_optimal_solutions(qubo_solution)
    check.is_not(optimal_solutions, [])

    min_cost = optimal_solutions[0].cost
    check.almost_equal(min_cost, expected_optimal_solutions[0].cost)

    expected_optimal_bitstrings = [s.string for s in expected_optimal_solutions]
    for solution in optimal_solutions:
        check.is_in(solution.string, expected_optimal_bitstrings)

    if use_probability_based_objective:
        optimal = np.isclose(qubo_solution.costs, min_cost)
        total_optimal_probability = float(qubo_solution.probabilities[optimal].sum())
        check.greater(total_optimal_probability, 0.1)

    print(f"\nMinimum cost: {min_cost}")
    print(f"All optimal bitstrings: {[s.string for s in optimal_solutions]}")
    print(f"Number of optimal solutions: {len(optimal_solutions)}\n")


@pytest.mark.parametrize("raise_exception", [True, False])
def test_errors(*, raise_exception: bool) -> None:

    # Set a Register and compute the associated QUBO
    vertices = np.asarray(
        [
            [0.0, 0.5],
            [-0.8, -0.4],
            [0.2, -0.15],
        ]
    )
    register = Register.from_coordinates(vertices)
    Q = np.asarray(register.interaction_matrix(), dtype=np.float64) - np.eye(3)
    instance = Instance(Q)

    def error(_solution: Solution) -> float:
        if raise_exception:
            msg = "Error occurred"
            raise RuntimeError(msg)
        return float("inf")

    mock_error = MagicMock(wraps=error)

    config = solving.drive_bayesian_search.Config(
        num_evaluations=11,
        objective_fn=mock_error,
    )

    _, _ = solving.drive_bayesian_search.solve(
        instance,
        register,
        backend=LocalEmulator(),
        device=AnalogDeviceWithDMM(),
        config=config,
    )
    check.equal(mock_error.call_count, 11)


def test_callback_fn() -> None:
    """`_callback_fn` is private/experimental: set it by attribute after construction."""
    # Set a Register and compute the associated QUBO
    vertices = np.asarray(
        [
            [0.0, 0.5],
            [-0.8, -0.4],
            [0.2, -0.15],
        ]
    )
    register = Register.from_coordinates(vertices)
    Q = np.asarray(register.interaction_matrix(), dtype=np.float64) - np.eye(3)

    device = AnalogDeviceWithDMM()
    backend = LocalEmulator()

    seen: list[solving.drive_bayesian_search._CallbackInfo] = []

    def callback(info: solving.drive_bayesian_search._CallbackInfo) -> None:
        seen.append(info)

    bs_config = solving.drive_bayesian_search.Config(num_evaluations=11)
    bs_config._callback_fn = callback

    solving.drive_bayesian_search.solve(
        Instance(Q),
        register,
        backend=backend,
        device=device,
        config=bs_config,
    )

    check.equal(len(seen), 11)
    check.is_instance(seen[0], solving.drive_bayesian_search._CallbackInfo)


def test_returns_the_best_evaluation() -> None:
    """The solution is the best one of the search, without running its drive again."""
    register = Register.from_coordinates(np.asarray([[0.0, 0.5], [-0.8, -0.4], [0.2, -0.15]]))
    Q = np.asarray(register.interaction_matrix(), dtype=np.float64) - np.eye(3)
    rng = np.random.default_rng(1119185901)
    backend = MagicMock(wraps=LocalEmulator(rng=rng))

    costs: list[float] = []
    config = solving.drive_bayesian_search.Config(num_evaluations=11)
    config._callback_fn = lambda info: costs.append(info.cost_eval)

    solution, _ = solving.drive_bayesian_search.solve(
        Instance(Q), register, backend=backend, device=AnalogDeviceWithDMM(), config=config, rng=rng
    )

    check.equal(backend.run.call_count, 11)
    check.equal(solution.costs[0], min(costs))


@pytest.mark.duration(2)
def test_solve_is_reproducible_with_rng() -> None:
    register = Register.from_coordinates(np.asarray([[0.0, 0.5], [-0.8, -0.4], [0.2, -0.15]]))
    Q = np.asarray(register.interaction_matrix(), dtype=np.float64) - np.eye(3)

    def solve() -> tuple[Solution, list[float]]:
        rng = np.random.default_rng(2993580156)
        costs: list[float] = []
        config = solving.drive_bayesian_search.Config(
            num_evaluations=12, objective_fn=lambda s: float(np.average(s.costs, weights=s.counts))
        )
        config._callback_fn = lambda info: costs.append(info.cost_eval)
        solution, _ = solving.drive_bayesian_search.solve(
            Instance(Q),
            register,
            backend=LocalEmulator(rng=rng),
            device=AnalogDeviceWithDMM(),
            config=config,
            rng=rng,
        )
        return solution, costs

    first, first_costs = solve()
    second, second_costs = solve()

    check.equal(first_costs, second_costs)
    np.testing.assert_array_equal(first.bitstrings, second.bitstrings, strict=True)
    np.testing.assert_array_equal(first.counts, second.counts, strict=True)


def _solve_with_fake_evaluations(
    costs: Sequence[float | Exception],
) -> tuple[int, list[float]]:
    """Run `solve` with fake evaluations: evaluation `i` costs `costs[i]`, or raises it.

    Returns:
        The index of the evaluation returned by `solve`, and the costs given to the optimizer,
            where a penalty replaces the cost of each failed evaluation.
    """
    register = Register.from_coordinates(np.asarray([[-0.5, 0.0], [0.5, 0.0]]))

    # skopt needs at least 11 evaluations: the extra ones cost too much to be the best.
    num_evaluations = 11
    extra_costs = [1e6] * (num_evaluations - len(costs))

    # Replaces the objective: returns the next cost, or raises it if it's an exception.
    objective_fn = MagicMock(side_effect=[*costs, *extra_costs])
    config = solving.drive_bayesian_search.Config(
        num_evaluations=num_evaluations,
        objective_fn=objective_fn,
    )

    # Records the cost given to the optimizer after each evaluation, penalties included.
    optimizer_costs: list[float] = []
    config._callback_fn = lambda info: optimizer_costs.append(info.cost_eval)

    # Replaces the simulations: evaluation `i` samples `solutions[i]`.
    solutions = [Solution.zeros(2) for _ in range(num_evaluations)]

    simulation = "qubosolver.solving.drive_bayesian_search._run_simulation"
    with patch(simulation, side_effect=solutions):
        solution, _ = solving.drive_bayesian_search.solve(
            Instance(np.asarray([[-1.0, 0.5], [0.5, -1.0]])),
            register,
            AnalogDeviceWithDMM(),
            LocalEmulator(),
            config=config,
            rng=np.random.default_rng(4215696112),
        )
    # The solutions are all equal: find the returned one by identity.
    best_index = next(i for i, s in enumerate(solutions) if s is solution)
    return best_index, optimizer_costs[: len(costs)]


def test_penalty_is_the_worst_cost_so_far() -> None:
    best_index, optimizer_costs = _solve_with_fake_evaluations(
        [math.inf, -10.0, math.nan, -12.0, -8.0, RuntimeError(), -7.0]
    )
    check.equal(optimizer_costs, [0.0, -10.0, -10.0, -12.0, -8.0, -8.0, -7.0])
    check.equal(best_index, 3)


def test_evaluation_with_a_failed_objective_is_not_returned() -> None:
    """The penalty of a failed evaluation doesn't compete with the actual costs."""
    # The successful evaluations cost more than the penalty of the first one, which failed.
    best_index, optimizer_costs = _solve_with_fake_evaluations([RuntimeError(), 3e4, 2e4])
    check.equal(optimizer_costs, [0.0, 3e4, 2e4])
    check.equal(best_index, 2)


def test_warns_when_the_first_evaluation_fails(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="qubosolver.solving.hybrid.drive_bayesian_search"):
        _solve_with_fake_evaluations([math.nan, -1.0])
    check.is_in("The first evaluation failed", caplog.text)


def test_later_failure_does_not_warn_about_the_first_evaluation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="qubosolver.solving.hybrid.drive_bayesian_search"):
        _solve_with_fake_evaluations([-1.0, math.nan])
    check.is_in("Using the penalty cost -1.0", caplog.text)
    check.is_not_in("The first evaluation failed", caplog.text)


def test_failed_simulation() -> None:

    # Set a Register and compute the associated QUBO
    vertices = np.asarray(
        [
            [0.0, 0.5],
            [-0.8, -0.4],
            [0.2, -0.15],
        ]
    )
    register = Register.from_coordinates(vertices)
    Q = np.asarray(register.interaction_matrix(), dtype=np.float64) - np.eye(3)

    config = solving.drive_bayesian_search.Config(
        num_evaluations=11,
    )

    with patch("qoolqit.QuantumProgram.compile_to", side_effect=RuntimeError()):
        _, _ = solving.drive_bayesian_search.solve(
            Instance(Q),
            register,
            backend=LocalEmulator(),
            device=AnalogDeviceWithDMM(),
            config=config,
        )


def test_failed_simulation_2() -> None:

    # Set a Register and compute the associated QUBO
    vertices = np.asarray(
        [
            [0.0, 0.5],
            [-0.8, -0.4],
            [0.2, -0.15],
        ]
    )
    register = Register.from_coordinates(vertices)
    Q = np.asarray(register.interaction_matrix(), dtype=np.float64) - np.eye(3)

    config = solving.drive_bayesian_search.Config(
        num_evaluations=11,
    )
    with patch(
        "qubosolver.solving.drive_bayesian_search._run_simulation",
        return_value=Solution(),
    ):
        solution, _ = solving.drive_bayesian_search.solve(
            Instance(Q),
            register,
            backend=LocalEmulator(),
            device=AnalogDeviceWithDMM(),
            config=config,
        )
        check.is_false(solution)


@pytest.mark.duration(4)
def test_dmm_labels_are_ints() -> None:

    vertices = np.asarray([[0.0, 0.0], [1.0, 0.0]])
    register = qoolqit.Register.from_coordinates(vertices)
    Q = np.asarray(register.interaction_matrix(), dtype=np.float64) + np.diag([-1.0, -2.0])
    instance = Instance(Q)

    check.is_instance(register.qubits_ids[0], int)

    device = qoolqit.AnalogDeviceWithDMM()
    _, drive = solving.drive_bayesian_search.solve(
        instance, register, dmm=True, device=device, backend=LocalEmulator()
    )

    assert drive.dmm is not None
    for k, v in drive.dmm.weights.items():
        check.is_instance(k, int)
        check.is_instance(v, float)
    # check that compilation doesn't throw
    qoolqit.QuantumProgram(register, drive).compile_to(
        device, profile="max_energy", device_max_duration_ratio=0.999
    )


def test_dmm_requested_on_device_without_dmm(caplog: pytest.LogCaptureFixture) -> None:
    register = Register.from_coordinates(np.asarray([[0.0, 0.0], [1.0, 0.0]]))
    Q = np.asarray(register.interaction_matrix(), dtype=np.float64) - np.eye(2)

    with caplog.at_level(logging.WARNING, logger="qubosolver.solving.hybrid.drive_bayesian_search"):
        _, drive = solving.drive_bayesian_search.solve(
            Instance(Q),
            register,
            backend=LocalEmulator(),
            device=AnalogDevice(),
            dmm=True,
            config=solving.drive_bayesian_search.Config(num_evaluations=11),
        )

    check.is_none(drive.dmm)
    check.is_in("does not support a DMM channel", caplog.text)
