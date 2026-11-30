# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""Local and remote quantum emulator with automatic emulator selection.

This module provides `Emulator`, a wrapper of `qoolqit.execution.Emulator` that can select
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
from functools import partial
from typing import TYPE_CHECKING, Literal

from qoolqit.execution import Emulator as QoolqitEmulator
from qoolqit.execution import EmulatorName
from qoolqit.execution.backends import PulserRemoteBackend

if TYPE_CHECKING:
    import qoolqit
    from pulser.backend.remote import RemoteConnection
    from qoolqit.execution import EmulationConfig, Job, Results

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


class Emulator:
    """Quantum emulator, local or remote, with automatic emulator selection.

    This class is a convenience wrapper around [`qoolqit.execution.Emulator`][], which adds the
    `"auto"` emulator name. `"auto"` selects the optimal emulator from the register size of
    each program run:

    - Small problems (< 15 qubits): `"qutip"`
    - Medium problems (15-25 qubits): `"emu_sv"`
    - Large problems (≥ 26 qubits): `"emu_mps"`

    With an explicit emulator name, a warning is emitted when it is suboptimal for the
    program's register size.

    Args:
        emulator_name: `"auto"` (default) for automatic selection, or the name of an emulator
            of [`qoolqit.execution.Emulator`][]. With `"auto"`, an invalid `emulation_config`
            or `num_shots` is only detected at the first `run`.
        connection: Optional connection to run on remote emulators. If None, the emulator
            runs locally. Fees may apply for remote execution: with `"auto"`, programs of 15
            qubits or more run on paid engines.
        emulation_config: Optional emulation config, see [`qoolqit.execution.Emulator`][].
            With `"auto"`, the same config is given to every selected emulator, so it must
            suit all of them.
        num_shots: Number of bitstrings sampled from the final quantum state,
            see [`qoolqit.execution.Emulator`][].

    Example:
        ```python
        from qubosolver import Emulator
        emulator = Emulator(num_shots=1000)
        # Emulator will be automatically selected based on problem size
        sv_emulator = Emulator(emulator_name="emu_sv", num_shots=1000)
        ```
    """

    def __init__(
        self,
        *,
        emulator_name: EmulatorName | Literal["auto"] = "auto",
        connection: RemoteConnection | None = None,
        emulation_config: EmulationConfig | None = None,
        num_shots: int | None = None,
    ) -> None:
        """Create an emulator named `emulator_name`."""
        if connection is not None:
            # Early validation, even with "auto" where emulators are only created at `run`.
            PulserRemoteBackend.validate_connection(connection)
        self._emulator_name = emulator_name
        self._make_emulator = partial(
            QoolqitEmulator,
            connection=connection,
            emulation_config=emulation_config,
            num_shots=num_shots,
        )
        self._remote = connection is not None
        # One emulator per name, created on first use.
        self._emulators: dict[EmulatorName, QoolqitEmulator] = {}
        # With an explicit name, create the emulator now to validate the arguments early.
        # With "auto", it is only known at `run`.
        if emulator_name != "auto":
            self._get_emulator(emulator_name)

    def _get_emulator(self, name: EmulatorName) -> QoolqitEmulator:
        """Return the qoolqit emulator named `name`, creating it on first use."""
        if name not in self._emulators:
            self._emulators[name] = self._make_emulator(emulator_name=name)
        return self._emulators[name]

    def run(self, program: qoolqit.QuantumProgram) -> Job[Results]:
        """Run the quantum program on the selected emulator.

        Args:
            program: The compiled quantum program to run.

        Returns:
            A `Job` handler, to check the status and retrieve the results,
                see [`qoolqit.execution.Emulator.run`][].
        """
        n_qubits = program.register.n_qubits
        optimal_name = _select_emulator_name(n_qubits)
        if self._emulator_name == "auto":
            name = optimal_name
            logger.info("Selected emulator %r for %d qubits.", name, n_qubits)
        else:
            name = self._emulator_name
            if name != optimal_name:
                warning_msg = (
                    f"Using emulator {name!r} for {n_qubits} qubits. "
                    f"Consider using {optimal_name!r} which is recommended "
                    f"for this problem size."
                )
                if self._remote:
                    warning_msg += " Note: Fees may apply for remote execution."
                warnings.warn(warning_msg, UserWarning, stacklevel=2)
        return self._get_emulator(name).run(program)
