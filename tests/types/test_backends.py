# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

from __future__ import annotations

import logging
import random
import warnings
from typing import TYPE_CHECKING, Literal
from unittest.mock import MagicMock, patch

import numpy as np
import pulser
import pytest
import pytest_check as check
import qoolqit
from mock.connection import MockConnection
from pulser.backends import (
    MPSBackend,
    QutipBackendV2,
    RemoteEmuFreeBackend,
    RemoteMPSBackend,
    RemoteSVBackend,
    SVBackend,
)
from qoolqit.execution import LocalEmulator as QoolqitLocalEmulator

from qubosolver import (
    Instance,
    LocalEmulator,
    RemoteEmulator,
    Solution,
    drive_shaping,
    embedding,
    solving,
)
from qubosolver.types.backends import _select_emulator_name
from qubosolver.utils._example_connection import ExampleConnection
from qubosolver.utils._random import temporary_global_seed

if TYPE_CHECKING:
    from qoolqit.execution import EmulatorName

    from qubosolver.types import protocols


def _quantum_solve(
    instance: Instance,
    backend: protocols.Backend,
    *,
    steps_per_round: int,
    rng: np.random.Generator,
) -> Solution:
    """Run the default quantum pipeline (BLaDE, local energy scale) on `backend`."""
    device = qoolqit.AnalogDeviceWithDMM()
    config = embedding.blade.Config(device=device, steps_per_round=steps_per_round)
    register = embedding.blade.embed(instance, config=config, rng=rng)
    drive = drive_shaping.local_energy_scale.build_drive(instance, register, device=device)
    program = solving.analog_quantum_sampling.compile(register, drive, device)
    return Solution.from_results(backend.run(program).results(), instance)


def make_sequence(register: pulser.Register, device: qoolqit.Device) -> pulser.Sequence:
    """Create a simple pulse sequence for testing purposes."""
    sequence = pulser.Sequence(register, device._device)
    sequence.declare_channel("rydberg", "rydberg_global")
    sequence.add(
        pulser.Pulse.ConstantPulse(200, 1.0, 0.0, 0.0),
        "rydberg",
    )
    return sequence


def dummy_pulser_register(n: int) -> pulser.Register:
    """Create a dummy pulser register with n qubits arranged in a line."""
    qubits = {f"q{i}": (float(i), 0.0) for i in range(n)}
    return pulser.Register(qubits)


def mock_connection_and_results() -> tuple[MockConnection, pulser.backend.RemoteResults]:
    """Create a mock connection and results for testing remote emulators."""
    mock_results = MagicMock(spec=pulser.backend.Results)
    mock_connection = MockConnection(mock_results)

    device = qoolqit.MockDevice()
    sequence = make_sequence(dummy_pulser_register(2), device)
    remote_results = mock_connection.submit(sequence)

    return mock_connection, remote_results


def attach_bitstring(
    results: pulser.backend.Results | pulser.backend.RemoteResults, size: int
) -> None:
    r = {
        f"{'0' * size}": 10,
    }
    if isinstance(results, pulser.backend.Results):
        results.final_bitstrings = r  # type: ignore[misc]
    else:
        results._results_seq[0].final_bitstrings = r


@pytest.mark.parametrize(
    ("n_qubits", "expected_name"),
    [
        (1, "qutip"),
        (14, "qutip"),
        (15, "emu_sv"),
        (25, "emu_sv"),
        (26, "emu_mps"),
    ],
)
def test_select_emulator_name(n_qubits: int, expected_name: EmulatorName) -> None:
    """Test that `_select_emulator_name` follows the qubit thresholds."""
    check.equal(_select_emulator_name(n_qubits), expected_name)


@pytest.mark.parametrize(
    ("backend_type", "remote", "size", "expected_type", "optimal_name"),
    [
        # "auto" selects the optimal emulator, and never warns.
        ("auto", False, 2, QutipBackendV2, "qutip"),
        ("auto", False, 20, SVBackend, "emu_sv"),
        ("auto", False, 30, MPSBackend, "emu_mps"),
        ("auto", True, 2, RemoteEmuFreeBackend, "qutip"),
        ("auto", True, 20, RemoteSVBackend, "emu_sv"),
        ("auto", True, 30, RemoteMPSBackend, "emu_mps"),
        # Explicit names are used as is, with a warning when suboptimal.
        ("qutip", False, 2, QutipBackendV2, "qutip"),
        ("emu_sv", False, 2, SVBackend, "qutip"),
        ("emu_mps", True, 30, RemoteMPSBackend, "emu_mps"),
        ("qutip", True, 20, RemoteEmuFreeBackend, "emu_sv"),
    ],
)
def test_emulator_selection(
    backend_type: EmulatorName | Literal["auto"],
    *,
    remote: bool,
    size: int,
    expected_type: type,
    optimal_name: EmulatorName,
) -> None:
    """Test that the emulators run the expected backend, and warn when it is suboptimal."""
    # With only 2 BLaDE steps per round, some random initial positions violate the device
    # distance ratio, so seed it.
    rng = np.random.default_rng(4203573563)
    Q = np.ones((size, size)) + np.diag(np.full((size,), -3.0))
    instance = Instance(Q)

    results: pulser.backend.Results | pulser.backend.RemoteResults
    backend: LocalEmulator | RemoteEmulator
    if remote:
        connection, results = mock_connection_and_results()
        backend = RemoteEmulator(backend_type=backend_type, connection=connection)
    else:
        results = MagicMock(spec=pulser.backend.Results)
        backend = LocalEmulator(backend_type=backend_type)
    attach_bitstring(results, size)

    # Backend selection doesn't depend on embedding quality; keep BLaDE cheap.
    with (
        patch.object(expected_type, "run", return_value=results) as mock_run,
        warnings.catch_warnings(record=True) as warning_list,
    ):
        warnings.simplefilter("always")
        _quantum_solve(instance, backend, steps_per_round=2, rng=rng)
    mock_run.assert_called_once()

    messages = [str(w.message) for w in warning_list if "Consider using" in str(w.message)]
    if backend_type in ("auto", optimal_name):
        check.equal(messages, [])
    else:
        assert len(messages) == 1
        check.is_in(f"Using emulator {backend_type!r} for {size} qubits.", messages[0])
        check.is_in(f"Consider using {optimal_name!r}", messages[0])
        check.equal("Fees may apply" in messages[0], remote)


@pytest.mark.parametrize(
    ("size", "expected_name"),
    [
        (2, "qutip"),
        (20, "emu_sv"),
        (30, "emu_mps"),
    ],
)
def test_auto_emulator_logs_selection(
    size: int, expected_name: EmulatorName, caplog: pytest.LogCaptureFixture
) -> None:
    """Test that `LocalEmulator` logs the emulator selected by "auto" at INFO level."""
    program = MagicMock()
    program.register.n_qubits = size
    with (
        patch.object(QoolqitLocalEmulator, "run") as mock_run,
        caplog.at_level(logging.INFO, logger="qubosolver.types.backends"),
    ):
        LocalEmulator().run(program)
    mock_run.assert_called_once_with(program)
    check.is_in(f"Selected emulator {expected_name!r} for {size} qubits.", caplog.messages)


def test_emulator_creates_emulators_lazily() -> None:
    """Test that qoolqit emulators are created on first use only, and then reused."""
    check.equal(LocalEmulator()._emulators, {})

    emulator = LocalEmulator(backend_type="emu_sv")
    check.equal(list(emulator._emulators), ["emu_sv"])
    check.is_(emulator._get_emulator("emu_sv"), emulator._emulators["emu_sv"])
    check.equal(list(emulator._emulators), ["emu_sv"])


@pytest.fixture
def two_atom_program() -> qoolqit.QuantumProgram:
    device = qoolqit.AnalogDevice()
    max_duration = device.specs["max_duration"]
    max_amplitude = device.specs["max_amplitude"]
    assert max_duration is not None
    assert max_amplitude is not None
    # A short pulse leaves the atoms in a superposition of several bitstrings.
    register = qoolqit.Register.from_coordinates(np.asarray([[-0.55, 0.0], [0.55, 0.0]]))
    drive = qoolqit.Drive(
        amplitude=qoolqit.ConstantWaveform(0.05 * max_duration, 0.5 * max_amplitude)
    )
    return solving.analog_quantum_sampling.compile(register, drive, device)


# Every emulator is tested on the same small register, whichever one is recommended for it.
@pytest.mark.filterwarnings("ignore:Using emulator")
@pytest.mark.parametrize("backend_type", ["qutip", "emu_sv", "emu_mps"])
def test_local_emulator_is_reproducible_with_rng(
    backend_type: EmulatorName, two_atom_program: qoolqit.QuantumProgram
) -> None:
    def run() -> dict[str, int]:
        rng = np.random.default_rng(1270065168)
        emulator = LocalEmulator(backend_type=backend_type, num_shots=1000, rng=rng)
        return dict(emulator.run(two_atom_program).results().final_bitstrings)

    first = run()
    check.greater(len(first), 1)
    second = run()
    check.equal(second, first)


@pytest.mark.filterwarnings("ignore:Using emulator")
@pytest.mark.parametrize("backend_type", ["qutip", "emu_sv", "emu_mps"])
def test_local_emulator_runs_advance_rng(
    backend_type: EmulatorName, two_atom_program: qoolqit.QuantumProgram
) -> None:
    rng = np.random.default_rng(2099734157)
    initial_state = rng.bit_generator.state

    emulator = LocalEmulator(backend_type=backend_type, num_shots=1000, rng=rng)
    first_counts = emulator.run(two_atom_program).results().final_bitstrings
    state_after_first = rng.bit_generator.state

    check.not_equal(state_after_first, initial_state)

    second_counts = emulator.run(two_atom_program).results().final_bitstrings
    state_after_second = rng.bit_generator.state

    check.not_equal(state_after_second, initial_state)
    check.not_equal(state_after_second, state_after_first)
    check.not_equal(second_counts, first_counts)


def test_local_emulator_with_rng_restores_the_global_rngs(
    two_atom_program: qoolqit.QuantumProgram,
) -> None:
    py_state = random.getstate()
    np_state = np.random.get_state()  # noqa: NPY002 (tests the global RNG)

    LocalEmulator(rng=np.random.default_rng(2759299742)).run(two_atom_program)

    check.equal(random.getstate(), py_state)
    np.testing.assert_equal(np.random.get_state(), np_state)  # noqa: NPY002 (tests the global RNG)


def test_emulator_invalid_name() -> None:
    """Test that `LocalEmulator` rejects unknown emulator names."""
    with pytest.raises(ValueError, match="must be a backend type or one of"):
        LocalEmulator(backend_type="invalid")  # type: ignore[arg-type]


@pytest.mark.parametrize("backend_type", ["auto", "qutip"])
def test_emulator_invalid_connection(backend_type: EmulatorName | Literal["auto"]) -> None:
    """Test that `RemoteEmulator` rejects invalid connections early, even with "auto"."""
    with pytest.raises(TypeError, match="RemoteConnection"):
        RemoteEmulator(backend_type=backend_type, connection=object())  # type: ignore[arg-type]


def test_example_connection_is_reproducible_with_rng(
    two_atom_program: qoolqit.QuantumProgram,
) -> None:
    def run() -> dict[str, int]:
        connection = ExampleConnection(rng=np.random.default_rng(2981941027))
        emulator = RemoteEmulator(connection=connection, num_shots=1000)
        return dict(emulator.run(two_atom_program).results().final_bitstrings)

    first = run()
    check.greater(len(first), 1)
    second = run()
    check.equal(second, first)


def test_example_connection_runs_advance_rng(two_atom_program: qoolqit.QuantumProgram) -> None:
    rng = np.random.default_rng(1029734121)
    initial_state = rng.bit_generator.state

    emulator = RemoteEmulator(connection=ExampleConnection(rng=rng), num_shots=1000)
    first_counts = emulator.run(two_atom_program).results().final_bitstrings
    state_after_first = rng.bit_generator.state

    check.not_equal(state_after_first, initial_state)

    second_counts = emulator.run(two_atom_program).results().final_bitstrings
    state_after_second = rng.bit_generator.state

    check.not_equal(state_after_second, initial_state)
    check.not_equal(state_after_second, state_after_first)
    check.not_equal(second_counts, first_counts)


def test_example_connection_with_rng_restores_the_global_rngs(
    two_atom_program: qoolqit.QuantumProgram,
) -> None:
    connection = ExampleConnection(rng=np.random.default_rng(2388940609))
    emulator = RemoteEmulator(connection=connection)
    py_state = random.getstate()
    np_state = np.random.get_state()  # noqa: NPY002 (tests the global RNG)

    emulator.run(two_atom_program).results()

    check.equal(random.getstate(), py_state)
    np.testing.assert_equal(np.random.get_state(), np_state)  # noqa: NPY002 (tests the global RNG)


def test_example_connection_follows_the_global_rng_by_default(
    two_atom_program: qoolqit.QuantumProgram,
) -> None:
    """Test that without `rng`, the runs are controlled by the global RNG."""
    emulator = RemoteEmulator(connection=ExampleConnection(), num_shots=1000)

    def run() -> dict[str, int]:
        with temporary_global_seed(133680334):
            return dict(emulator.run(two_atom_program).results().final_bitstrings)

    first = run()
    check.greater(len(first), 1)
    second = run()
    check.equal(second, first)
