# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""Variable-fixing transforms for QUBO problem reduction.

Variable fixing eliminates variables from a QUBO instance before solving by
proving, from the structure of the objective matrix alone, that certain
variables can be fixed to 0 or 1 while keeping an optimal solution, up to
rounding errors.  Reducing the problem size
this way can significantly cut the resources required by the solver.

Typical usage:

```python
from qubosolver.transforms import variable_fixing
from qubosolver.solving import brute_force

reduced_instance = variable_fixing.apply_recursively(instance)
reduced_solution = brute_force.solve(reduced_instance)
solution = variable_fixing.lift(reduced_solution, reduced_instance)
```
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

import qubosolver
from qubosolver._io import utils as io_utils
from qubosolver.types import Solution

from ._algorithms.hansen import HansenBounds

if TYPE_CHECKING:
    from qubosolver._io.utils import Stream
    from qubosolver.types import Candidate

logger = logging.getLogger(__name__)

# TODO(abussy-pasqal): Using `type` statement when Python >= 3.12
Rule = Callable[[qubosolver.Instance], dict[int, int]]
"""A function that inspects a QUBO instance and returns the variables it can fix,
as a mapping from variable index, in ``range(instance.size)``, to the value (0 or 1)
it is fixed to.

To restrict what a rule fixes, wrap it, e.g. to only fix variables to 0:
``lambda instance: {i: v for i, v in hansen_fixing(instance).items() if v == 0}``.
To pass options, bind them, e.g. to also fix ties:
``functools.partial(hansen_fixing, strategy="aggressive")``."""


# TODO(abussy-pasqal): Settle at review the strategy names, e.g. "strict" / "permissive",
#  and the default strategy. Then update the docs that name them or describe the default:
#  the `Rule` and `hansen_fixing` docstrings here, the "Strategies" section of
#  `_algorithms/hansen.md`, and the variable fixing section of
#  `docs/user_guide/classical/transforms.md`, which says what the default keeps.
def hansen_fixing(
    instance: qubosolver.Instance,
    *,
    strategy: Literal["conservative", "aggressive"] = "conservative",
) -> dict[int, int]:
    """Identify variables that can be fixed using Hansen's bounding criterion.

    For each variable *i*, computes a lower bound
    ``c_i + 2 * sum(min(0, Q_ij))`` and an upper bound
    ``c_i + 2 * sum(max(0, Q_ij))`` from the diagonal and off-diagonal
    elements of the QUBO matrix. Both are computed up to a margin against
    rounding errors of ``rtol * magnitude``, where ``rtol = n * eps`` (``n`` the
    instance size and ``eps`` the machine epsilon of float64) and ``magnitude``
    the sum of the absolute values of the terms summed in that bound. The fixed
    variables do not change when the matrix is scaled by a power of 2, barring
    overflow and underflow.

    The bounds assume the matrix is exactly symmetric, but an
    [`Instance`][qubosolver.Instance] is only symmetric up to
    [`numpy.allclose`][]. An asymmetry larger than the margins can make both
    strategies fix a variable wrongly, so build the instance with
    ``symmetrize=True`` unless the matrix is exactly symmetric.

    The ``"conservative"`` strategy only fixes the variables with a single
    proven value: to 0 when the lower bound is positive (being 1 cannot improve
    the objective) and to 1 when the upper bound is negative (being 1 can only
    improve it), both strictly and by the margin. Barring overflow and
    underflow, every optimal solution of the instance is preserved.

    The ``"aggressive"`` strategy also fixes ties: a variable whose lower bound
    is 0, within the margin, is fixed to 0, and one whose upper bound is 0 to 1
    (0 wins if both are, which only happens on a zero row). Were the bound exactly 0, the other
    value could not improve the objective; within the margin, fixing it
    increases the optimum by at most about twice the margin. So an optimal
    solution is preserved up to rounding errors, but not necessarily all of
    them.

    These costs add up over the fixed variables. With [`apply_recursively`][],
    each reduction also rounds the diagonal, which the margins of the next
    rounds do not cover: over several rounds, both strategies only preserve an
    optimal solution up to rounding errors. Use it as a [`Rule`][] with
    ``functools.partial(hansen_fixing, strategy="aggressive")``.

    Args:
        instance: The QUBO instance to analyze.
        strategy: ``"conservative"`` (default) to only fix the variables whose
            value is the same in every optimal solution, ``"aggressive"`` to
            also fix ties.

    Returns:
        Mapping of variable index to fixed value (``0`` or ``1``).
            Variables that cannot be fixed are omitted.

    Raises:
        ValueError: If `strategy` is unknown.
    """
    if strategy not in ("conservative", "aggressive"):
        msg = f"Unknown Hansen fixing strategy {strategy!r}."
        raise ValueError(msg)

    bounds = HansenBounds.from_instance(instance)
    lower, upper = bounds.lower, bounds.upper
    lower_margin, upper_margin = bounds.lower_margin, bounds.upper_margin
    zeros = lower > lower_margin
    ones = upper < -upper_margin
    if strategy == "aggressive":
        # A bound within the margin of 0 cannot be told from 0. An infinite margin,
        # from an overflow, would make any bound near 0.
        near_0 = np.isfinite(lower_margin) & (np.abs(lower) <= lower_margin)
        near_1 = np.isfinite(upper_margin) & (np.abs(upper) <= upper_margin)
        zeros = zeros | near_0
        # Tie-break, e.g. on a zero row, where both values are optimal: 0 wins.
        ones = (ones | near_1) & ~zeros
    # A variable flagged both ways is left unfixed. In theory, this cannot happen:
    # conservative flags need lower > 0 > upper, but lower <= upper, and aggressive
    # ones exclude zeros above. This guards against future changes.
    fixed = np.flatnonzero(zeros ^ ones)
    return dict(zip(fixed.tolist(), ones[fixed].astype(int).tolist(), strict=True))


class Instance(qubosolver.Instance):
    """A QUBO instance with variable-fixing history.

    Wraps a parent [`qubosolver.Instance`][] and
    tracks which variables were fixed (and to which value) so the original
    solution can be reconstructed: the module-level
    [`lift`][qubosolver.transforms.variable_fixing.lift] undoes this transform only,
    the method [`lift`][qubosolver.transforms.variable_fixing.Instance.lift] undoes the
    whole chain of transforms.
    """

    def __init__(self, parent_instance: qubosolver.Instance) -> None:
        """Initialize from a parent QUBO instance.

        Args:
            parent_instance: The original (unreduced) QUBO instance.
                A deep copy is kept internally for later reconstruction.
        """
        super().__init__(
            parent_instance.matrix.copy(),
        )
        self._parent_instance = copy.deepcopy(parent_instance)
        self._fixed_history: list[dict[int, int]] = []

    @property
    def fixed_history(self) -> list[dict[int, int]]:
        """Fixation history: one dict per rule application that fixed variables.

        Each dict maps original index → fixed value, in the order the rules were
        applied: [`apply`][] adds one dict per rule that fixes at least one
        variable. Indices refer to the variables of the parent instance, not of
        the reduced one, and each dict is sorted by index.

        A fresh copy on each access: mutating it does not change the history.
        """
        return copy.deepcopy(self._fixed_history)

    @property
    def fixed_variables(self) -> dict[int, int]:
        """All fixed variables, merged over [`fixed_history`][], as original index → fixed value.

        A fresh dict on each access: mutating it does not change the history.
        """
        return {i: v for fixed in self._fixed_history for i, v in fixed.items()}

    def _remaining_variables(self) -> list[int]:
        """Original indices of the variables not fixed yet, in increasing order.

        Reduction never reorders variables, so reduced variable *i* is the *i*-th entry.
        """
        fixed = self.fixed_variables
        return [i for i in range(self._parent_instance.size) if i not in fixed]

    def lift(self, solution: Solution, *, recursive: bool = True) -> Solution:
        """Map a solution of this instance back onto the original problem.

        Undoes this transform with the module-level
        [`lift`][qubosolver.transforms.variable_fixing.lift] (reinserting the fixed variables),
        then, if `recursive`, lifts the result through the parent instance with
        [`qubosolver.Instance.lift`][].

        Args:
            solution: Solution obtained by solving this instance.
            recursive: If true (default), undo the whole chain of transforms. If false,
                undo only this transform, as the module-level
                [`lift`][qubosolver.transforms.variable_fixing.lift] does.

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
        """Write the parent matrix, fixation history, and parent instance to `f`."""
        super()._write_body(f)
        io_utils.save_string(f, json.dumps(self._fixed_history))
        self._parent_instance.save(f)

    @classmethod
    def _read_body(cls, f: Stream[bytes]) -> Instance:
        """Read back a variable-fixing instance written by [`_write_body`][]."""

        def decode_int_keys(obj: dict) -> dict:
            return {int(k): v for k, v in obj.items()}

        instance = Instance(qubosolver.Instance._read_body(f))
        instance._fixed_history = json.loads(io_utils.load_string(f), object_hook=decode_int_keys)
        instance._parent_instance = qubosolver.Instance.load(f)
        return instance


def _reduce_qubo(
    instance: qubosolver.Instance,
    fixed_indices: dict[int, int],
    *,
    inplace: bool = False,
) -> Instance:
    """Reduce the QUBO matrix by fixing a set of variables.

    For each variable fixed to 1, its interaction terms are folded into the
    diagonal of the remaining variables before its row and column are removed.
    Variables fixed to 0 are removed without any adjustment.

    Args:
        instance: The QUBO instance to reduce.
        fixed_indices: Mapping of variable index to fixed value (``0`` or ``1``).
        inplace: If ``False`` (default), wraps *qubo* in a new
            `Instance` before modifying it.

    Returns:
        The (possibly new) instance with the reduced matrix and
        *fixed_indices*, translated to original indices, appended to its
        fixation history.

    Raises:
        ValueError: If an index of *fixed_indices* is outside ``range(instance.size)``.
    """
    if out_of_range := sorted(i for i in fixed_indices if not 0 <= i < instance.size):
        msg = f"Fixed indices {out_of_range} are outside range({instance.size}) of the instance."
        raise ValueError(msg)

    if not inplace:
        instance = Instance(instance)

    instance = instance.variable_fixing

    if not fixed_indices:
        return instance

    remaining = instance._remaining_variables()
    kept = np.asarray([i for i in range(instance.size) if i not in fixed_indices], dtype=np.int64)
    fixed_to_1 = np.asarray([i for i, v in fixed_indices.items() if v == 1], dtype=np.int64)

    rows = instance.matrix[kept]
    reduced = rows[:, kept]
    folded = 2 * rows[:, fixed_to_1].sum(axis=1)
    np.fill_diagonal(reduced, reduced.diagonal() + folded)
    instance._matrix = reduced

    instance._fixed_history.append(
        dict(sorted((remaining[i], v) for i, v in fixed_indices.items()))
    )
    return instance


def apply(
    instance: qubosolver.Instance,
    fixation_rules: Sequence[Rule] = (hansen_fixing,),
    *,
    inplace: bool = False,
) -> Instance:
    """Apply each fixation rule once and reduce the QUBO matrix accordingly.

    Each rule in `fixation_rules` is called in order; variables it identifies
    are immediately fixed and the matrix is reduced before the next rule runs.

    Args:
        instance: The QUBO instance to reduce.
        fixation_rules: Ordered sequence of [`Rule`][] callables.
        inplace: If ``False`` (default), wraps `instance` in a new
            variable-fixing [`Instance`][] before modifying it.

    Returns:
        The reduced instance with updated fixation history.

    Raises:
        ValueError: If a rule returns an index outside ``range(instance.size)``.
    """
    if not inplace:
        instance = Instance(instance)

    instance = instance.variable_fixing

    for rule in fixation_rules:
        fixed = rule(instance)
        _reduce_qubo(instance, fixed, inplace=True)

    if instance.size == 0:
        logger.info("Variable fixing reduced the instance to zero variables.")

    return instance


def apply_recursively(
    instance: qubosolver.Instance,
    fixation_rules: Sequence[Rule] = (hansen_fixing,),
    *,
    inplace: bool = False,
) -> Instance:
    """Apply fixation rules repeatedly until no further variables can be fixed.

    Calls [`apply`][] in a loop; stops when a full pass over all rules
    fixes no additional variables.

    Args:
        instance: The QUBO instance to reduce.
        fixation_rules: Ordered sequence of [`Rule`][] callables.
        inplace: If ``False`` (default), wraps `instance` in a new
            variable-fixing [`Instance`][] before modifying it.

    Returns:
        The fully reduced instance.

    Raises:
        ValueError: If a rule returns an index outside ``range(instance.size)``.
    """
    if not inplace:
        instance = Instance(instance)

    instance = instance.variable_fixing

    while True:
        prev_n_fixations = len(instance._fixed_history)
        apply(instance, fixation_rules, inplace=True)
        n_fixations = len(instance._fixed_history)
        assert n_fixations >= prev_n_fixations  # nosec B101
        if n_fixations == prev_n_fixations:
            return instance


def lift(reduced_solution: Solution, reduced_instance: Instance) -> Solution:
    """Reconstruct the full solution by reinserting fixed variables.

    Writes the fixed variables of `reduced_instance` at their original
    positions in each bitstring, fills the remaining positions, in order,
    with the reduced bitstring, and recomputes costs against the original
    (unreduced) QUBO matrix.

    If no variables were fixed, returns a deep copy of `reduced_solution`
    unchanged.

    Args:
        reduced_solution: Solution obtained from solving the reduced QUBO.
        reduced_instance: The reduced instance carrying the fixation
            history and a reference to the original instance.

    Returns:
        A new solution with full-length
            bitstrings and costs evaluated against the original QUBO matrix.
            Counts and probabilities are carried over from `reduced_solution`.
    """
    if not reduced_solution:
        return Solution()

    fixed = reduced_instance.fixed_variables
    parent_size = reduced_instance._parent_instance.size
    assert len(fixed) + reduced_solution.num_variables == parent_size  # nosec B101

    if not fixed:
        return copy.deepcopy(reduced_solution)

    full = np.zeros((len(reduced_solution), parent_size), dtype=np.int8)
    full[:, list(fixed)] = np.asarray([list(fixed.values())], dtype=np.int8)
    full[:, reduced_instance._remaining_variables()] = reduced_solution.bitstrings

    return Solution(
        bitstrings=full,
        counts=reduced_solution.counts,
        probabilities=reduced_solution.probabilities,
    )._compute_costs(reduced_instance._parent_instance.matrix)


def apply_candidate(
    instance: qubosolver.Instance,
    candidate: Candidate,
    variables: Sequence[int],
    *,
    inplace: bool = False,
) -> Instance:
    """Fix `variables` to the bits of `candidate` and reduce the QUBO matrix accordingly.

    Unlike [`Rule`][]s, the fixation is given rather than inferred from the instance,
    and need not preserve optimality: the instance is conditioned on the candidate.

    The candidate's bit *i* is the value of variable `variables[i]` of `instance`,
    as for a sub-instance built with [`qubosolver.Instance.subinstance`][].
    Choosing which candidate to fix is the caller's decision: `solution[0]` is the
    best one of a solution sorted by cost (e.g. from `Solution.from_results`).

    Args:
        instance: The QUBO instance to reduce.
        candidate: The candidate whose bits are fixed.
        variables: Distinct variable indices of `instance`, in the order of the
            candidate's bits.
        inplace: If ``False`` (default), wraps `instance` in a new
            variable-fixing [`Instance`][] before modifying it.

    Returns:
        The reduced instance with updated fixation history.

    Raises:
        ValueError: If the candidate's width differs from `len(variables)`, or
            if `variables` contains duplicates or out-of-range indices.
    """
    if len(candidate.bitstring) != len(variables):
        msg = (
            f"Candidate has {len(candidate.bitstring)} bits but {len(variables)} variables "
            "were given."
        )
        raise ValueError(msg)
    if len(set(variables)) != len(variables):
        msg = f"Variables must be distinct, got {variables}."
        raise ValueError(msg)

    fixation = dict(zip(variables, candidate.bitstring.tolist(), strict=True))
    return _reduce_qubo(instance, fixation, inplace=inplace)
