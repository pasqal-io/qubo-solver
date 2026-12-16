# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

from __future__ import annotations

import logging
import re

import numpy as np
import pytest
import pytest_check as check
import qoolqit
from qoolqit import AnalogDevice, DigitalAnalogDevice

from qubosolver import (
    Candidate,
    Instance,
    LocalEmulator,
    Solution,
    drive_shaping,
    embedding,
    solving,
)
from qubosolver.utils import analysis
from qubosolver.utils._random import manual_seed


def gather_optimal_solutions(
    solution: Solution,
) -> list[Candidate]:
    min_cost = solution[0].cost
    return [s for s in solution if np.allclose(s.cost, min_cost)]


@pytest.mark.usefixtures("restore_rng_state")
@pytest.mark.parametrize("seed", [4548, 33671, 195530])
@pytest.mark.parametrize("device_type", [DigitalAnalogDevice, AnalogDevice])
@pytest.mark.parametrize("constant_diagonal", [True, False], ids=["cst_diag", "var_diag"])
@pytest.mark.parametrize("diagonal_scale", [-0.9, -3.0, -1.5, -6.0])
def test_with_perfect_embedding(
    seed: int,
    device_type: type[DigitalAnalogDevice | AnalogDevice],
    *,
    constant_diagonal: bool,
    diagonal_scale: float,
) -> None:

    manual_seed(seed)

    sqrt3 = np.sqrt(3.0)
    vertices = np.asarray(
        [
            [0.0, 0.0],
            [-1.0, 0.0],
            [-1.5, -0.5 * sqrt3],
            [-0.5, -0.5 * sqrt3],
        ],
    )
    register = qoolqit.Register.from_coordinates(vertices)
    diagonal = np.ones(4) if constant_diagonal else np.asarray([1.0, 1.25, 0.2, 1.167])
    Q = np.asarray(register.interaction_matrix(), dtype=np.float64) + diagonal_scale * np.diag(
        diagonal
    )
    Q /= Q.max()
    instance = Instance(matrix=Q)

    # Get all bitstrings with minimum cost
    bf_solution = solving.brute_force.solve(instance, top_k=10)
    expected_optimal_solutions = gather_optimal_solutions(bf_solution)
    check.is_not(expected_optimal_solutions, [])

    print(f"\nExpected Minimum cost: {expected_optimal_solutions[0].cost}")
    print(f"All expected optimal bitstrings: {[s.string for s in expected_optimal_solutions]}")
    print(f"Number of expected optimal solutions: {len(expected_optimal_solutions)}\n")

    device = device_type()
    register = embedding.greedy_layout.embed_for_device(instance, device)
    drive = drive_shaping.proportional_diagonal.build_drive(
        instance, register, device=device, dmm=device_type is DigitalAnalogDevice, kappa=0.5
    )
    program = solving.analog_quantum_sampling.compile(
        register, drive, device, default_sequence_duration=6000
    )
    quantum_solution = Solution.from_results(LocalEmulator().run(program).results(), instance)

    print(f"{analysis.to_dataframe([quantum_solution])}")

    print(f"Register: {register.qubits}")
    print(f"Distances: {register.distances()}")

    optimal_solutions = gather_optimal_solutions(quantum_solution)
    check.is_not(optimal_solutions, [])

    min_cost = optimal_solutions[0].cost

    print(f"\nMinimum cost: {min_cost}")
    print(f"All optimal bitstrings: {[s.bitstring for s in optimal_solutions]}")
    print(f"Number of optimal solutions: {len(optimal_solutions)}\n")

    if not constant_diagonal and device_type == AnalogDevice:
        pytest.skip(
            "AnalogDevice has no DMM, and cannot solve Qubos with variable diagonal coefficients"
        )

    check.almost_equal(min_cost, expected_optimal_solutions[0].cost)
    expected_optimal_bitstrings = [s.string for s in expected_optimal_solutions]
    for solution in optimal_solutions:
        check.is_in(solution.string, expected_optimal_bitstrings)

    optimal = np.isclose(quantum_solution.costs, min_cost)
    cumulated_probability = float(quantum_solution.probabilities[optimal].sum())
    check.greater(cumulated_probability, 0.5)


def test_too_high_diagonal(caplog: pytest.LogCaptureFixture) -> None:

    device = qoolqit.AnalogDeviceWithDMM()
    specs = device.specs
    eps = 0.001
    d = specs["min_distance"]
    assert d is not None
    d += eps
    D = specs["max_radial_distance"]
    assert D is not None
    D -= eps

    # Build a register that cannot be scaled
    register = qoolqit.Register.from_coordinates(
        [
            [0.0, 0.0],
            [d, 0.0],
            [D, 0.0],
        ]
    )
    Q = np.asarray(register.interaction_matrix(), dtype=np.float64) + np.diag(np.full(3, -50.0))
    instance = Instance(Q)

    with caplog.at_level(logging.INFO, logger="qubosolver.drive_shaping.proportional_diagonal"):
        _ = drive_shaping.proportional_diagonal.build_drive(instance, register, device=device)

    # Since the register cannot be rescaled, limits are the one of the device
    max_amplitude = specs["max_amplitude"]
    max_detuning = specs["max_abs_detuning"]
    assert max_amplitude is not None
    assert max_detuning is not None

    amplitude_match = re.search(
        r"The proportional-diagonal drive amplitude \(([^)]+)\) exceeds the maximum amplitude "
        r"compilable on the device for this register \(([^)]+)\); clamping to it\.",
        caplog.text,
    )
    assert amplitude_match is not None
    check.almost_equal(float(amplitude_match.group(2)), max_amplitude, rel=1e-2)

    detuning_match = re.search(
        r"The proportional-diagonal detuning \(([^)]+)\) exceeds the maximum detuning "
        r"compilable on the device for this amplitude \(([^)]+)\); "
        r"scaling the detuning down\.",
        caplog.text,
    )
    assert detuning_match is not None
    check.almost_equal(float(detuning_match.group(2)), max_detuning, rel=1e-2)


def test_dmm_labels_are_ints() -> None:

    vertices = np.asarray([[0.0, 0.0], [1.0, 0.0]])
    register = qoolqit.Register.from_coordinates(vertices)
    Q = np.asarray(register.interaction_matrix(), dtype=np.float64) + np.diag([-1.0, -2.0])
    instance = Instance(Q)

    check.is_instance(register.qubits_ids[0], int)

    device = qoolqit.AnalogDeviceWithDMM()
    drive = drive_shaping.proportional_diagonal.build_drive(
        instance, register, dmm=True, device=device
    )

    assert drive.dmm is not None
    for k, v in drive.dmm.weights.items():
        check.is_instance(k, int)
        check.is_instance(v, float)
    # check that compilation doesn't throw
    qoolqit.QuantumProgram(register, drive).compile_to(
        device, profile="max_energy", device_max_duration_ratio=0.999
    )


def test_too_small_kappa(caplog: pytest.LogCaptureFixture) -> None:
    register = qoolqit.Register.from_coordinates(np.asarray([[0.0, 0.0], [1.0, 0.0]]))
    Q = np.asarray(register.interaction_matrix(), dtype=np.float64) + np.diag([-1.0, -2.0])

    with caplog.at_level(logging.WARNING, logger="qubosolver.drive_shaping.proportional_diagonal"):
        drive_shaping.proportional_diagonal.build_drive(
            Instance(Q), register, dmm=False, device=AnalogDevice(), kappa=0.01
        )

    check.is_in("proportional_diagonal_kappa is too small (0.01)", caplog.text)


def test_device_without_max_amplitude() -> None:
    register = qoolqit.Register.from_coordinates(np.asarray([[0.0, 0.0], [1.0, 0.0]]))
    Q = np.asarray(register.interaction_matrix(), dtype=np.float64) + np.diag([-1.0, -2.0])
    drive = drive_shaping.proportional_diagonal.build_drive(
        Instance(Q), register, dmm=False, device=qoolqit.MockDevice()
    )
    check.is_instance(drive, qoolqit.Drive)


def test_dmm_on_device_without_dmm(caplog: pytest.LogCaptureFixture) -> None:
    register = qoolqit.Register.from_coordinates(np.asarray([[0.0, 0.0], [1.0, 0.0]]))
    Q = np.asarray(register.interaction_matrix(), dtype=np.float64) + np.diag([-1.0, -2.0])

    with caplog.at_level(logging.WARNING, logger="qubosolver.drive_shaping.proportional_diagonal"):
        drive = drive_shaping.proportional_diagonal.build_drive(
            Instance(Q), register, dmm=True, device=AnalogDevice()
        )

    check.is_in("does not support a DMM channel", caplog.text)
    check.is_none(drive.dmm)
