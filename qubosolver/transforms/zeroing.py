# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""Zeroing fallback for QUBO negative off-diagonal coefficients.

Bit-flip preprocessing (see
[`transforms.negative_bitflip`][qubosolver.transforms.negative_bitflip]) removes as much negative
off-diagonal weight as possible, but some negative coefficients may remain when
the problem is not fully bipartisable. Quantum (Rydberg) solvers cannot embed
such coefficients, so this module offers a last-resort approximation:
[`apply`][] sets every remaining negative
off-diagonal coefficient to zero and records which positions were zeroed in a
zeroing [`Instance`][qubosolver.transforms.zeroing.Instance]. With ``absorb=True``,
each removed coefficient is instead absorbed into the diagonal of both of its variables,
which keeps the objective exact whenever the two variables take the same value.

```python
from qubosolver.transforms import negative_bitflip, zeroing

reduced_instance = negative_bitflip.apply(instance, time_limit_s=60.0)
# drop any negative coefficient bit flips could not remove
zeroed_instance = zeroing.apply(reduced_instance)
print(zeroed_instance.zeroed_edges)       # (N, 2) array of zeroed (i, j) index pairs
```
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import numpy as np

import qubosolver
from qubosolver._io import utils as io_utils
from qubosolver.types import Solution

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from qubosolver._io.utils import Stream


class Instance(qubosolver.Instance):
    """A QUBO [`Instance`][qubosolver.Instance] recording zeroing history.

    Records *which* off-diagonal coefficients were set to zero by
    [`apply`][qubosolver.transforms.zeroing.apply] by keeping the matrix of the
    removed negative coefficients ([`negative_matrix`][]) rather than a single
    flag.  Because the QUBO matrix is symmetric, each zeroed interaction appears
    twice in [`negative_matrix`][] but once in
    [`zeroed_edges`][].
    """

    def __init__(self, parent_instance: qubosolver.Instance) -> None:
        """Initialize from a QUBO instance, before any zeroing.

        Args:
            parent_instance: The QUBO instance to extend with zeroing state.
        """
        super().__init__(parent_instance.matrix.copy())
        self._parent_instance = copy.deepcopy(parent_instance)
        self.negative_matrix: NDArray[np.float64] = np.zeros_like(self._matrix)
        """Matrix of removed negative coefficients: same (symmetric) shape as the
        QUBO matrix, holding the original values at zeroed positions and 0 elsewhere."""

    def lift(self, solution: Solution, *, recursive: bool = True) -> Solution:
        """Map a solution of this instance back onto the original problem.

        Undoes this transform with the module-level
        [`lift`][qubosolver.transforms.zeroing.lift] (recomputing costs against the
        pre-zeroing matrix), then, if `recursive`, lifts the result through the parent
        instance with
        [`qubosolver.Instance.lift`][].

        Args:
            solution: Solution obtained by solving this instance.
            recursive: If true (default), undo the whole chain of transforms. If false,
                undo only this transform, as the module-level
                [`lift`][qubosolver.transforms.zeroing.lift] does.

        Returns:
            A new solution for the original problem, or for the direct parent if
                `recursive` is false.
        """
        # In a method body, `lift` is the module-level function, not this method.
        parent_solution = lift(solution, self)
        if not recursive:
            return parent_solution
        return self._parent_instance.lift(parent_solution)

    def _write_body(self, f: Stream[bytes]) -> None:
        """Write the matrix, removed-coefficients matrix, and parent instance to `f`."""
        super()._write_body(f)

        io_utils.save_array(f, self.negative_matrix)

        self._parent_instance.save(f)

    @classmethod
    def _read_body(cls, f: Stream[bytes]) -> Instance:
        """Read back a zeroing instance written by [`_write_body`][]."""
        instance = Instance(qubosolver.Instance._read_body(f))

        instance.negative_matrix = io_utils.load_array(f)

        instance._parent_instance = qubosolver.Instance.load(f)
        return instance

    @property
    def zeroed_edges(self) -> NDArray[np.int64]:
        """The zeroed interactions as an ``(N, 2)`` array of ``(i, j)`` index pairs.

        Each symmetric pair is reported once (``i < j``); ``N`` is the number of
        zeroed off-diagonal interactions.
        """
        upper = np.triu(self.negative_matrix != 0, k=1)
        return np.argwhere(upper).astype(np.int64)


def apply(instance: qubosolver.Instance, *, absorb: bool = False) -> Instance:
    """Set remaining negative off-diagonal coefficients to zero.

    Approximates the QUBO by dropping any negative off-diagonal coefficient that
    bit flips could not remove, so a quantum solver can embed it.

    With ``absorb=True``, each removed ``Q_ij < 0`` is added to both ``Q_ii`` and
    ``Q_jj`` instead of being discarded.  Since
    ``2 Q_ij x_i x_j = Q_ij (x_i + x_j) - Q_ij (x_i - x_j)^2``, absorption keeps the
    first term: it is exact when ``x_i == x_j`` and lowers the cost by ``|Q_ij|``
    otherwise.  Returns a
    [`Instance`][qubosolver.transforms.zeroing.Instance] whose
    [`negative_matrix`][qubosolver.transforms.zeroing.Instance.negative_matrix]
    holds the removed coefficients (an all-zero matrix when nothing was zeroed).

    Args:
        instance: The QUBO instance to zero.
        absorb: If true, absorb each removed coefficient into the diagonal
            instead of discarding it.

    Returns:
        A zeroing instance.
    """
    zeroed_instance = Instance(instance)

    Q = instance.matrix
    n = Q.shape[0]
    offdiag_mask = ~np.eye(n, dtype=bool)
    negative_mask = offdiag_mask & (Q < 0)

    zeroed_instance.negative_matrix[negative_mask] = Q[negative_mask]
    zeroed_instance._matrix[negative_mask] = 0.0
    if absorb:
        # negative_matrix is symmetric, so each row sum adds Q_ij once per endpoint.
        diagonal = np.diag_indices(n)
        zeroed_instance._matrix[diagonal] += zeroed_instance.negative_matrix.sum(axis=1)

    return zeroed_instance


def lift(zeroed_solution: Solution, zeroed_instance: Instance) -> Solution:
    """Map a solution of the zeroed QUBO back onto the pre-zeroing problem.

    Zeroing only drops coefficients; it does not rename or remove variables, so
    the bitstrings themselves are kept.  Costs are recomputed against the
    pre-zeroing matrix (``_parent_instance``) so they reflect the true, non-
    approximated objective rather than the zeroed one, and the candidates are
    re-sorted by that cost, since the order on the zeroed matrix may differ.
    When nothing was zeroed, returns a deep copy of `zeroed_solution` unchanged.

    Args:
        zeroed_solution: Solution obtained on the zeroed QUBO.
        zeroed_instance: The zeroed instance produced by [`apply`][].

    Returns:
        A new solution with costs evaluated against the pre-zeroing matrix,
            sorted by ascending cost.
    """
    if not zeroed_instance.zeroed_edges.size:
        return copy.deepcopy(zeroed_solution)

    solution = Solution()
    solution.bitstrings = zeroed_solution.bitstrings
    solution.counts = zeroed_solution.counts
    solution.probabilities = zeroed_solution.probabilities
    solution._compute_costs(zeroed_instance._parent_instance.matrix)._sort_by_cost()

    return solution
