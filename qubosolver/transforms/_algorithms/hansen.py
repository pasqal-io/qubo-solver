# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""Hansen bounds of the variables of a QUBO instance, for variable fixing.

See the design notes in ``hansen.md``, next to this module.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from qubosolver import Instance


# Not compared: == on arrays is element-wise, and its truth value ambiguous.
@dataclasses.dataclass(frozen=True, eq=False)
class HansenBounds:
    """Computed Hansen bounds of the variables of an instance, with their magnitudes.

    The magnitudes are the sums of the absolute values of the terms summed in the
    bounds. The exact bounds are within the margins, ``rtol * magnitude``, of the computed
    ones. Any fixing policy can be derived from them, e.g. ``lower > lower_margin``
    proves that a variable is 0 in every optimal solution, and
    ``(lower == 0) & (upper == 0)`` holds exactly for the zero rows.

    The bounds read row ``i`` only, as if the matrix ``Q`` were exactly symmetric.
    An [`Instance`][qubosolver.Instance] is only symmetric up to [`numpy.allclose`][],
    and the coefficient of ``x_i x_j`` in the objective is ``Q_ij + Q_ji``: an
    asymmetry larger than the margins can make the bounds wrong. Build the instance
    with ``symmetrize=True`` to make it exactly symmetric.

    Build it with [`from_instance`][], so that all the arrays come from the same
    matrix.
    """

    lower: NDArray[np.float64]
    """Computed lower bounds ``c_i + 2 * sum(min(0, Q_ij))``."""
    upper: NDArray[np.float64]
    """Computed upper bounds ``c_i + 2 * sum(max(0, Q_ij))``."""
    lower_magnitude: NDArray[np.float64]
    """Sums of the absolute values of the terms of `lower`, possibly infinite."""
    upper_magnitude: NDArray[np.float64]
    """Sums of the absolute values of the terms of `upper`, possibly infinite."""

    def __post_init__(self) -> None:
        """Store read-only copies of the arrays, so that the cached margins stay consistent.

        The arrays passed in stay writable, and changing them does not change the bounds.
        """
        for field in dataclasses.fields(self):
            # The dataclass is frozen.
            object.__setattr__(self, field.name, self._read_only(getattr(self, field.name)))

    @classmethod
    def from_instance(cls, instance: Instance) -> HansenBounds:
        """Compute the Hansen bounds of the variables of `instance`, with their magnitudes.

        See [`hansen_fixing`][qubosolver.transforms.variable_fixing.hansen_fixing].
        """
        diagonal = instance.matrix.diagonal()
        off_diagonal = instance.matrix.copy()
        np.fill_diagonal(off_diagonal, 0)
        negative = np.minimum(off_diagonal, 0).sum(axis=1)
        positive = np.maximum(off_diagonal, 0).sum(axis=1)
        abs_diagonal = np.abs(diagonal)
        return cls(
            lower=diagonal + 2 * negative,
            upper=diagonal + 2 * positive,
            lower_magnitude=abs_diagonal - 2 * negative,
            upper_magnitude=abs_diagonal + 2 * positive,
        )

    @functools.cached_property
    def rtol(self) -> float:
        """Relative bound on the rounding error of a sum of ``n`` terms: ``n * eps``."""
        return len(self.lower) * float(np.finfo(self.lower.dtype).eps)

    @functools.cached_property
    def lower_margin(self) -> NDArray[np.float64]:
        """Bounds on the rounding errors of `lower`, read-only.

        Strict comparisons with it refuse exact ties, e.g. a zero row, whose
        margins are 0.
        """
        return self._read_only(self.rtol * self.lower_magnitude)

    @functools.cached_property
    def upper_margin(self) -> NDArray[np.float64]:
        """Bounds on the rounding errors of `upper`, read-only.

        Strict comparisons with it refuse exact ties, e.g. a zero row, whose
        margins are 0.
        """
        return self._read_only(self.rtol * self.upper_magnitude)

    @staticmethod
    def _read_only(array: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return a read-only copy of `array`."""
        copy = np.array(array)
        copy.setflags(write=False)
        return copy
