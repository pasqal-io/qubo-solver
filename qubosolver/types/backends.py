# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""Local and remote quantum emulators with automatic emulator selection.

This module provides `LocalEmulator` and `RemoteEmulator`, wrappers of
`qoolqit.execution.LocalEmulator` and `qoolqit.execution.RemoteEmulator` that can select
the optimal emulator from the quantum register size:
- Small problems (< 15 qubits): "qutip"
- Medium problems (15-25 qubits): "emu_sv"
- Large problems (≥ 26 qubits): "emu_mps"

References:
- SVBackend performance benchmarks: https://pasqal-io.github.io/emulators/latest/emu_sv/benchmarks/performance/
- MPSBackend performance benchmarks: https://pasqal-io.github.io/emulators/latest/emu_mps/benchmarks/
- Backend selection methodology: https://arxiv.org/pdf/2510.09813
"""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from qoolqit.execution import EmulatorName
from qoolqit.execution import LocalEmulator as QoolqitLocalEmulator
from qoolqit.execution import RemoteEmulator as QoolqitRemoteEmulator
from qoolqit.execution.backends import PulserRemoteBackend

from qubosolver.utils._random import temporary_global_seed

if TYPE_CHECKING:
    import qoolqit
    from pulser.backend.remote import RemoteConnection
    from qoolqit.execution import Job, Results

logger = logging.getLogger(__name__)

# Thresholds for automatic emulator selection based on number of qubits
_MPS_THRESHOLD = 26  # Use MPS-based emulators for problems with ≥26 qubits
_SV_THRESHOLD = 15  # Use state-vector emulators for problems with ≥15 qubits


def _select_emulator_name(n_qubits: int) -> EmulatorName:
    """Select the appropriate emulator name based on the number of qubits.

    Args:
        n_qubits: Number of qubits in the quantum register.

    Returns:
        The emulator name appropriate for the given problem size.
            `"qutip"` becomes intractable beyond 15 qubits.
    """
    if n_qubits >= _MPS_THRESHOLD:
        return "emu_mps"
    if n_qubits >= _SV_THRESHOLD:
        return "emu_sv"
    return "qutip"


def _resolve_emulator_name(
    backend_type: EmulatorName | Literal["auto"], n_qubits: int, *, remote: bool
) -> EmulatorName:
    """Return the emulator name to run a program of `n_qubits` qubits on.

    With `"auto"`, select the optimal emulator and log it. With an explicit name, return it,
    and warn when it is suboptimal.

    Args:
        backend_type: `"auto"` for automatic selection, or an emulator name.
        n_qubits: Number of qubits in the quantum register.
        remote: Whether the emulator runs remotely, to mention fees in the warning.

    Returns:
        The emulator name.
    """
    optimal_name = _select_emulator_name(n_qubits)
    if backend_type == "auto":
        logger.info("Selected emulator %r for %d qubits.", optimal_name, n_qubits)
        return optimal_name
    if backend_type != optimal_name:
        warning_msg = (
            f"Using emulator {backend_type!r} for {n_qubits} qubits. "
            f"Consider using {optimal_name!r} which is recommended "
            f"for this problem size."
        )
        if remote:
            warning_msg += " Note: Fees may apply for remote execution."
        # Points at the caller of `LocalEmulator.run` / `RemoteEmulator.run`.
        warnings.warn(warning_msg, UserWarning, stacklevel=3)
    return backend_type


class LocalEmulator:
    """Local quantum emulator with automatic emulator selection.

    This class is a convenience wrapper around [`qoolqit.execution.LocalEmulator`][], which
    adds the `"auto"` emulator name. `"auto"` selects the optimal emulator from the register
    size of each program run:

    - Small problems (< 15 qubits): `"qutip"`
    - Medium problems (15-25 qubits): `"emu_sv"`
    - Large problems (≥ 26 qubits): `"emu_mps"`

    With an explicit emulator name, a warning is emitted when it is suboptimal for the
    program's register size.

    Args:
        backend_type: `"auto"` (default) for automatic selection, or an emulator name of
            [`qoolqit.execution.LocalEmulator`][].
        rng: Random number generator making the runs reproducible. Each run advances it, so
            successive runs differ. By default, runs follow the global RNGs of the emulators
            (NumPy, `random` and torch).
        **kwargs: Forwarded to [`qoolqit.execution.LocalEmulator`][] (e.g. `emulation_config`,
            `num_shots`). With `"auto"`, they are given to every selected emulator, so they
            must suit all of them, and invalid ones are only detected at the first `run`.

    Note:
        The emulators only draw from global RNGs. With an `rng`, `run` seeds these during the
        run, then restores them, so seeded runs are not thread-safe: use separate processes to
        run them in parallel. Noisy `"qutip"` runs that simulate quantum jumps with
        `qutip.mcsolve` are not reproducible, even with an `rng`: see
        [Pulser issue #1213](https://github.com/pasqal-io/Pulser/issues/1213).

    Example:
        ```python
        from qubosolver import LocalEmulator
        emulator = LocalEmulator(num_shots=1000)
        # Emulator will be automatically selected based on problem size
        sv_emulator = LocalEmulator(backend_type="emu_sv", num_shots=1000)
        ```
    """

    def __init__(
        self,
        *,
        backend_type: EmulatorName | Literal["auto"] = "auto",
        rng: np.random.Generator | None = None,
        **kwargs: Any,  # noqa: ANN401 (forwarded to qoolqit.execution.LocalEmulator)
    ) -> None:
        """Create a local emulator."""
        self._backend_type = backend_type
        # Converts a seed to a generator once, so that successive runs differ.
        self._rng = None if rng is None else np.random.default_rng(rng)
        self._kwargs = kwargs
        # One emulator per name, created on first use.
        self._emulators: dict[EmulatorName, QoolqitLocalEmulator] = {}
        # With an explicit name, create the emulator now to validate the arguments early.
        # With "auto", it is only known at `run`.
        if backend_type != "auto":
            self._get_emulator(backend_type)

    def _get_emulator(self, name: EmulatorName) -> QoolqitLocalEmulator:
        """Return the qoolqit emulator named `name`, creating it on first use."""
        if name not in self._emulators:
            self._emulators[name] = QoolqitLocalEmulator(backend_type=name, **self._kwargs)
        return self._emulators[name]

    def run(self, program: qoolqit.QuantumProgram) -> Job[Results]:
        """Run the quantum program on the selected emulator.

        Args:
            program: The compiled quantum program to run.

        Returns:
            A `Job` handler, to retrieve the results,
                see [`qoolqit.execution.LocalEmulator.run`][].
        """
        name = _resolve_emulator_name(self._backend_type, program.register.n_qubits, remote=False)
        emulator = self._get_emulator(name)
        if self._rng is None:
            return emulator.run(program)
        # This relies on `run` being synchronous: the simulation is over when it returns.
        with temporary_global_seed(self._rng):
            return emulator.run(program)


class RemoteEmulator:
    """Remote quantum emulator, with optional automatic emulator selection.

    Works like [`LocalEmulator`][qubosolver.LocalEmulator], but wraps
    [`qoolqit.execution.RemoteEmulator`][]: programs are submitted through a `connection`,
    and `run` returns as soon as the job is submitted.

    Fees may apply for remote execution: the default `"qutip"` is the free engine, but with
    `"auto"`, programs of 15 qubits or more run on paid engines.

    Args:
        backend_type: An emulator name of [`qoolqit.execution.RemoteEmulator`][] (default
            `"qutip"`), or `"auto"` for automatic selection.
        connection: Connection to submit the programs to the remote emulators.
        **kwargs: Forwarded to [`qoolqit.execution.RemoteEmulator`][] (e.g.
            `emulation_config`, `num_shots`). With `"auto"`, they are given to every selected
            emulator, so they must suit all of them, and invalid ones are only detected at the
            first `run`.

    Example:
        ```python
        from pasqal_cloud import PasqalCloudConnection
        from qubosolver import RemoteEmulator
        connection = PasqalCloudConnection(username=..., password=..., project_id=...)
        emulator = RemoteEmulator(backend_type="qutip", connection=connection, num_shots=1000)
        ```
    """

    def __init__(
        self,
        *,
        backend_type: EmulatorName | Literal["auto"] = "qutip",
        connection: RemoteConnection,
        **kwargs: Any,  # noqa: ANN401 (forwarded to qoolqit.execution.RemoteEmulator)
    ) -> None:
        """Create a remote emulator."""
        self._backend_type = backend_type
        # Early validation, even with "auto" where emulators are only created at `run`.
        self._connection = PulserRemoteBackend.validate_connection(connection)
        self._kwargs = kwargs
        # One emulator per name, created on first use.
        self._emulators: dict[EmulatorName, QoolqitRemoteEmulator] = {}
        # With an explicit name, create the emulator now to validate the arguments early.
        # With "auto", it is only known at `run`.
        if backend_type != "auto":
            self._get_emulator(backend_type)

    def _get_emulator(self, name: EmulatorName) -> QoolqitRemoteEmulator:
        """Return the qoolqit emulator named `name`, creating it on first use."""
        if name not in self._emulators:
            self._emulators[name] = QoolqitRemoteEmulator(
                backend_type=name, connection=self._connection, **self._kwargs
            )
        return self._emulators[name]

    def run(self, program: qoolqit.QuantumProgram) -> Job[Results]:
        """Submit the quantum program to the selected emulator.

        `run` returns as soon as the job is submitted, the job runs remotely.

        Args:
            program: The compiled quantum program to run.

        Returns:
            A `Job` handler, to check the status and retrieve the results,
                see [`qoolqit.execution.RemoteEmulator.run`][].
        """
        name = _resolve_emulator_name(self._backend_type, program.register.n_qubits, remote=True)
        return self._get_emulator(name).run(program)
