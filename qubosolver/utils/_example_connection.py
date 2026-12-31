# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""Private wrapper of qoolqit's `ExampleConnection` that can be made reproducible."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from qoolqit.execution.example_connection import ExampleConnection as QoolqitExampleConnection

from qubosolver.utils._random import temporary_global_seed

if TYPE_CHECKING:
    from pulser.backend.remote import RemoteResults


class ExampleConnection(QoolqitExampleConnection):
    """Example connection running programs locally with QuTiP, without credentials.

    This class only adds an `rng` to
    [`qoolqit.execution.example_connection.ExampleConnection`][], to make the runs
    reproducible. A real connection has no equivalent.

    Args:
        rng: Random number generator making the runs reproducible. Each run advances it, so
            successive runs differ. By default, runs follow NumPy's global RNG.

    Note:
        With an `rng`, runs have the same limitations as those of
        [`LocalEmulator`][qubosolver.LocalEmulator]: they are not thread-safe.

    Example:
        ```python
        import numpy as np
        from qubosolver import RemoteEmulator
        from qubosolver.utils._example_connection import ExampleConnection
        connection = ExampleConnection(rng=np.random.default_rng(2575081757))
        emulator = RemoteEmulator(connection=connection, num_shots=1000)
        ```
    """

    def __init__(self, *, rng: np.random.Generator | None = None) -> None:
        """Create a connection with no submitted batch."""
        super().__init__()
        # Converts a seed to a generator once, so that successive runs differ.
        self._rng = None if rng is None else np.random.default_rng(rng)

    def submit(
        self,
        *args: Any,  # noqa: ANN401 (forwarded to qoolqit's ExampleConnection)
        **kwargs: Any,  # noqa: ANN401 (forwarded to qoolqit's ExampleConnection)
    ) -> RemoteResults:
        """Emulate a sequence, see `qoolqit`'s `ExampleConnection.submit`."""
        if self._rng is None:
            return super().submit(*args, **kwargs)
        # This relies on `submit` being synchronous: the simulation is over when it returns.
        with temporary_global_seed(self._rng):
            return super().submit(*args, **kwargs)
