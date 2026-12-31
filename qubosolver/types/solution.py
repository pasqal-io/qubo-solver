# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""QUBO solution containers.

Defines [`Solution`][qubosolver.types.solution.Solution], a collection of candidate
bitstrings together with their costs, sample counts, and probabilities, and
[`Candidate`][qubosolver.types.solution.Candidate], a single candidate
extracted from it.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, overload

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from typing import Self

    from numpy.typing import NDArray
    from pulser.backend.results import Results

    from qubosolver._io.utils import FileLike

    from .instance import Instance


from qubosolver._io import utils as io_utils

from . import bitstring, bitstrings

logger = logging.getLogger(__name__)


def _pack_rows_uint64(rows: NDArray[np.int8]) -> NDArray[np.uint64]:
    """Pack each row of a 0/1 matrix into ``uint64`` words.

    Rows are bit-packed, zero-padded to whole words and reinterpreted as ``uint64``.
    The word values depend on bit and byte order, so they are only meaningful for
    equality: two rows are equal iff their words are equal.

    Args:
        rows: ``(m, n)`` array of 0/1 values.

    Returns:
        ``(m, ceil(n / 64))`` array of ``uint64`` words.
    """
    packed = np.packbits(rows, axis=1)
    pad = -packed.shape[1] % 8  # bytes missing to reach whole uint64 words
    if pad:
        packed = np.pad(packed, ((0, 0), (0, pad)))
    return np.ascontiguousarray(packed).view(np.uint64)


def _unique_rows(rows: NDArray[np.int8]) -> tuple[NDArray[np.intp], int]:
    """Group identical rows of a 0/1 matrix.

    Faster than ``np.unique(rows, axis=0)``, which sorts a structured dtype with one field
    per column: rows are packed into ``uint64`` words first, then grouped by hashing with
    ``pd.factorize``, one word at a time.

    Args:
        rows: ``(m, n)`` array of 0/1 values.

    Returns:
        ``(inverse, n_groups)``: ``inverse[i]`` is the group of row ``i``, in
        ``range(n_groups)``. Groups are numbered in order of first appearance.
    """
    m, n = rows.shape
    if n == 0:
        # Zero-width rows are all identical.
        return np.zeros(m, dtype=np.intp), min(m, 1)
    words = _pack_rows_uint64(rows)
    # `pd.factorize` hashes instead of sorting, and numbers its codes in order of first
    # appearance, which is the group numbering we want.
    inverse, uniques = pd.factorize(words[:, 0])
    for k in range(1, words.shape[1]):
        # Refine the groups with the next word: rows stay together iff they share both
        # their current group and this word. Both codes are < m, so the pair is exactly
        # encoded by one integer.
        codes, _ = pd.factorize(words[:, k])
        inverse, uniques = pd.factorize(inverse * m + codes)
    return inverse, len(uniques)


@dataclass
class Candidate:
    r"""A single candidate solution extracted from a [`Solution`][].

    Instances are normally obtained via [`Solution.__getitem__`][] rather
    than constructed directly.

    Attributes:
        bitstring: Binary vector of shape ``(n,)`` with values in
            $\\{0, 1\\}^n$ (``int8``).
        cost: Objective value $x^T Q x$.  Defaults to $+\\infty$ when
            constructed without one.
        count: Number of times this bitstring was sampled.  Defaults
            to ``0`` when constructed without one.

    The sampling probability of a candidate depends on the whole solution:
    read it from [`Solution.probabilities`][qubosolver.Solution.probabilities].
    """

    bitstring: NDArray[np.int8]
    cost: float = float("inf")
    count: int = 0

    @property
    def string(self) -> str:
        """The bitstring represented as a plain ``"0"``/``"1"`` character string."""
        return bitstring.to_string(self.bitstring)


@dataclass
class Solution:
    r"""A collection of candidate solutions for a QUBO problem.

    Stores all bitstrings returned by a solver together with their associated
    metadata (costs, sample counts, probabilities).

    Attributes:
        bitstrings:
            ``int8`` array of shape ``(num_candidates, num_variables)``
                containing candidate binary vectors (values in $\\{0, 1\\}$).
        costs:
            Float array of shape ``(num_candidates,)`` with the QUBO objective
                $x^T Q x$ for each bitstring.
        counts:
            ``int64`` array of shape ``(num_candidates,)`` with the number of
                times each bitstring was sampled.
    """

    bitstrings: NDArray[np.int8] = field(default_factory=lambda: np.zeros((0, 0), dtype=np.int8))
    costs: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    counts: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def probabilities(self) -> NDArray[np.float64]:
        """Empirical sampling probability of each candidate.

        Computed from `counts` on each access, as each count divided by their
        sum, so it always matches them. All zeros when the counts sum to zero,
        and empty when there are no counts.
        """
        total = self.counts.sum()
        if total == 0:
            return np.zeros(self.counts.shape)
        return self.counts / total

    @overload
    def __getitem__(self, idx: int | np.integer[Any]) -> Candidate: ...

    @overload
    def __getitem__(
        self, idx: slice | list[int] | NDArray[np.bool_] | NDArray[np.integer[Any]]
    ) -> Self: ...

    def __getitem__(
        self,
        idx: int
        | np.integer[Any]
        | slice
        | list[int]
        | NDArray[np.bool_]
        | NDArray[np.integer[Any]],
    ) -> Candidate | Self:
        """Return one candidate, or a new solution with a subset of the candidates.

        An integer index returns the candidate at that position as a
        [`Candidate`][]. A slice, a boolean mask, or a list or array of
        integers returns a new [`Solution`][] holding the selected candidates,
        with every field indexed like a NumPy array. The new solution may share memory with this
        one, like a NumPy slice.

        `probabilities` are computed from the selected `counts`, so they sum
        to 1 over the selected candidates. A slice with a positive step or a boolean mask
        keeps the candidates in their current order. A negative step or an
        integer array can reorder candidates, and an integer array can repeat
        them. Call [`update`][qubosolver.types.solution.Solution.update] to
        sort the result again, and
        [`deduplicate`][qubosolver.types.solution.Solution.deduplicate] to
        merge repeated candidates.

        Example:
            ```python
            best = solution[0]  # Candidate
            top_3 = solution[:3]  # Solution, probabilities over the 3 candidates
            low_cost = solution[solution.costs < threshold]  # Solution
            picked = solution[np.asarray([2, 0], dtype=np.intp)]  # Solution, unsorted
            ```

        Args:
            idx: Zero-based index, slice, boolean mask of length
                ``len(self)``, or list or 1-D array of zero-based indices.

        Returns:
            The candidate at `idx`, or a new solution of the same class
                holding the selected candidates.
        """
        if isinstance(idx, int | np.integer):
            candidate = Candidate(self.bitstrings[idx])
            if self.costs.size > 0:
                candidate.cost = float(self.costs[idx])
            if self.counts.size > 0:
                candidate.count = int(self.counts[idx])
            return candidate

        return type(self)(
            bitstrings=self.bitstrings[idx],
            costs=self.costs[idx] if self.costs.size > 0 else self.costs,
            counts=self.counts[idx] if self.counts.size > 0 else self.counts,
        )

    def __len__(self) -> int:
        """Return the number of candidates."""
        return int(self.bitstrings.shape[0])

    def __iter__(self) -> Iterator[Candidate]:
        """Iterate over all candidates in index order, yielding [`Candidate`][] objects.

        Yields:
            Same as [`__getitem__`][] for each index ``0 … len(self)-1``.
        """
        for i in range(len(self)):
            yield self[i]

    def copy(self) -> Self:
        """Return a deep copy of this solution."""
        return copy.deepcopy(self)

    @property
    def num_variables(self) -> int:
        """Return the number of variables per bitstring."""
        return int(self.bitstrings.shape[1])

    def _compute_costs(self, matrix: NDArray[np.float64]) -> Self:
        """Compute and store the QUBO objective $x^T Q x$ for every bitstring.

        Casts `bitstrings` to the dtype of `matrix` before calling the
        batched cost kernel to avoid dtype mismatches.  The result overwrites
        `costs` in-place.

        Args:
            matrix: QUBO coefficient matrix ``Q`` of shape ``(n, n)``.

        Returns:
            The same [`Solution`][] instance, allowing method chaining.
        """
        dtype = matrix.dtype
        # Import here to avoid circular imports
        from qubosolver.utils import _costs  # noqa: PLC0415 (import cycle)

        self.costs = _costs.batched_quadratic_cost(self.bitstrings.astype(dtype), matrix)
        return self

    def _sort_by_cost(self) -> Self:
        """Sort all fields in-place by ascending cost.

        Reorders `bitstrings`, `costs` and `counts` so that the lowest-cost candidate appears first.

        Returns:
            The same [`Solution`][] instance, allowing method chaining.

        Note:
            `costs` must be populated (via `_compute_costs`) before
            calling this method; with empty `costs`, every row is dropped.
        """
        sorted_indices = np.argsort(self.costs, kind="stable")
        self.bitstrings = self.bitstrings[sorted_indices]
        self.costs = self.costs[sorted_indices]
        if self.counts.size > 0:
            self.counts = self.counts[sorted_indices]
        return self

    def count_once(self) -> Self:
        """Set every count to 1 in-place, overwriting any existing counts.

        `probabilities` become uniform. Use it to give
        counts to a solution built from bare bitstrings before
        [`update`][qubosolver.types.solution.Solution.update], or to make each
        candidate count as a single vote before
        [`deduplicate`][qubosolver.types.solution.Solution.deduplicate].

        Example:
            ```python
            # Bare bitstrings: count each candidate once.
            solution = Solution(bitstrings=bits).count_once().update(instance)

            # Merge, each candidate counting as a single vote.
            merged = Solution.concat([a, b]).count_once().deduplicate()
            ```

        Returns:
            The same [`Solution`][] instance, allowing method chaining.
        """
        self.counts = np.ones(len(self), dtype=np.int64)
        return self

    def update(self, instance: Instance) -> Self:
        """Make this solution consistent with `instance`, in-place.

        Evaluates the cost of every bitstring on `instance` and sorts the
        candidates by ascending cost (stable, so ties keep their order).
        Afterwards the solution passes
        [`check_consistency`][qubosolver.types.solution.Solution.check_consistency]
        for `instance`.

        Use it to finish a solution built from raw bitstrings, or to evaluate
        an existing solution on another instance.

        Example:
            ```python
            # Bitstrings with sampled counts.
            solution = Solution(bitstrings=bits, counts=counts).update(instance)

            # Bare bitstrings: count each candidate once.
            solution = Solution(bitstrings=bits).count_once().update(instance)
            ```

        Args:
            instance: The QUBO instance to evaluate the bitstrings on.

        Returns:
            The same [`Solution`][] instance, allowing method chaining.

        Raises:
            ValueError: If `counts` does not have one entry per candidate
                (e.g. a solution built from bare bitstrings: call
                [`count_once`][qubosolver.types.solution.Solution.count_once]
                first).
        """
        if self.counts.size != len(self):
            msg = (
                f"Solution has {len(self)} candidates but {self.counts.size} counts: "
                "call `count_once()` first to count each candidate once."
            )
            raise ValueError(msg)
        return self._compute_costs(instance.matrix)._sort_by_cost()

    def deduplicate(self, *, update: bool = True) -> Self:
        """Collapse duplicate bitstrings in-place, summing their counts.

        Rows sharing the same bitstring are merged into a single row:
        `counts` are summed and the minimum `cost` is kept.

        Merged rows keep the order in which their bitstrings first appear, and
        the sort by cost is stable, so equal-cost rows stay in that order.
        Ties are therefore broken by input order rather than lexicographically,
        which would systematically favor bitstrings with leading zeros (e.g.
        when only ``solution[0]`` or the top-k rows are kept).

        Args:
            update: When ``True`` (default), sort the result by cost before
                returning. Pass ``False`` to skip it.

        Returns:
            The same [`Solution`][] instance, allowing method chaining.

        Raises:
            AssertionError: If this solution is non-empty and `costs` or
                `counts` is not populated (checked
                via [`check_consistency(full=False)`][check_consistency]).

        Warning:
            With ``update=False``, `bitstrings` is left unsorted by cost.
            Most (if not all) algorithms expect a consistent solution (see
            [`check_consistency`][qubosolver.types.solution.Solution.check_consistency]),
            so only pass ``update=False`` if you will restore consistency
            before the solution is used further, e.g. with
            [`update`][qubosolver.types.solution.Solution.update].

        Note:
            Rows sharing a bitstring are expected to also share the same
            `cost`, since they represent the same candidate — but this
            is not checked. The minimum of their `costs` is kept as a
            conservative choice in case that expectation doesn't hold.
            Use ``solution.check_consistency(instance=instance, full=True)``
            (see [`check_consistency`][qubosolver.types.solution.Solution.check_consistency])
            to check the result against that instance — this check is
            expensive, so prefer it in tests / debugging rather than
            on every call.
        """
        if not self:
            return self

        self.check_consistency(raise_on_failure=True, full=False)

        m = len(self.bitstrings)
        # `inverse` maps each of the `m` current rows to its row in the deduplicated
        # solution, which has `n` rows, one per distinct bitstring, in order of first
        # appearance. It can be seen as a surjective map [0, m - 1] -> [0, n - 1], so
        # m >= n.
        inverse, n = _unique_rows(self.bitstrings)

        # Each row's position is its index; a group's position is its earliest row's.
        current_positions = np.arange(m)
        positions = np.full(n, m, dtype=np.intp)
        np.minimum.at(positions, inverse, current_positions)
        self.bitstrings = self.bitstrings[positions]

        counts = np.zeros(n, dtype=np.int64)
        np.add.at(counts, inverse, self.counts)
        self.counts = counts

        costs = np.full(n, np.inf, dtype=self.costs.dtype)
        np.minimum.at(costs, inverse, self.costs)
        self.costs = costs

        if update:
            self._sort_by_cost()

        return self

    @classmethod
    def concat(cls, solutions: Iterable[Solution]) -> Self:
        """Concatenate several solutions into a new one, without deduplication.

        Concatenates `bitstrings`, `costs` and `counts` from every solution
        in `solutions`. Duplicate
        bitstrings, if any, are kept as separate rows — call
        `deduplicate` on the result to collapse them.

        Args:
            solutions: Solutions to concatenate, all with the same number of
                variables. Empty solutions (no bitstrings) are skipped. Each
                remaining solution must have
                `costs` and `counts` populated (checked
                via [`check_consistency(full=False)`][check_consistency], which raises
                `AssertionError` otherwise).

        Returns:
            A new [`Solution`][] containing every candidate from every
                solution, sorted by ascending cost. When every solution is empty,
                an empty solution with their number of variables, or
                `Solution()` when `solutions` is empty.

        Raises:
            ValueError: If the solutions, empty ones included, do not all have
                the same number of variables.

        Example:
            ```python
            # Chain with deduplicate() to merge
            merged = Solution.concat([a, b]).deduplicate()

            # Merge with each candidate counting as a single vote
            merged = Solution.concat([a, b]).count_once().deduplicate()
            ```
        """
        solutions = list(solutions)
        if not solutions:
            return cls()

        widths = {solution.num_variables for solution in solutions}
        if len(widths) > 1:
            msg = f"Solutions have different numbers of variables: {sorted(widths)}."
            raise ValueError(msg)

        non_empty = [solution for solution in solutions if solution]
        if not non_empty:
            return cls.empty(solutions[0].num_variables)

        for s in non_empty:
            s.check_consistency(instance=None, raise_on_failure=True, full=False)

        return cls(
            bitstrings=np.concatenate([s.bitstrings for s in non_empty], axis=0),
            costs=np.concatenate([s.costs for s in non_empty], axis=0),
            counts=np.concatenate([s.counts for s in non_empty], axis=0),
        )._sort_by_cost()

    @classmethod
    def from_results(cls, results: Results, instance: Instance) -> Self:
        """Build a [`Solution`][] from Pulser quantum-simulation results.

        Args:
            results: Pulser results object
                whose ``final_bitstrings`` attribute is a ``dict[str, int]``.
            instance: The QUBO instance whose matrix is used to compute
                `costs`.

        Returns:
            A new solution with all three fields populated, sorted by
                ascending cost.

        Note:
            When ``final_bitstrings`` is empty (no samples recorded), the
            result is [`empty`][qubosolver.types.solution.Solution.empty], with
            bitstrings of shape ``(0, instance.size)``.
        """
        counter = results.final_bitstrings
        if not counter:
            return cls.empty(instance.size)
        bitstrings = np.asarray(
            [list(map(int, list(b))) for b in list(counter.keys())], dtype=np.int8
        )
        counts = np.asarray(list(map(int, list(counter.values()))), dtype=np.int64)

        return cls(bitstrings=bitstrings, counts=counts).update(instance)

    def save(self, file_like: FileLike[bytes]) -> None:
        """Serialize this solution to `file_like`.

        Args:
            file_like: Destination — a file path (`str` or `os.PathLike`),
                or a binary-writable `typing.IO` stream.

        Example:
            ```python
            from pathlib import Path

            with Path("solution.bin").open("wb") as f:
                solution.save(f)
            ```
        """
        with io_utils.open(file_like, "wb") as f:
            io_utils.save_header(f)
            # Bits are packed 8 per byte; the width is saved since packing pads it.
            io_utils.save(f, ">I", self.bitstrings.shape[1])
            io_utils.save_array(f, np.packbits(self.bitstrings, axis=1))
            for array in (self.costs, self.counts):
                io_utils.save_array(f, array)

    @classmethod
    def load(cls, file_like: FileLike[bytes]) -> Self:
        """Deserialize a [`Solution`][] previously saved with [`save`][].

        Args:
            file_like: Source — a file path (`str` or `os.PathLike`),
                or a binary-readable `typing.IO` stream. Must contain
                data written by [`save`][].

        Returns:
            A new solution with the array fields deserialized from `file_like`.

        Raises:
            ValueError: If the stream is not a qubosolver file.

        Note:
            Pickled payloads are refused, to prevent arbitrary code execution from
            untrusted files.

        Example:
            ```python
            from pathlib import Path

            with Path("solution.bin").open("rb") as f:
                solution = Solution.load(f)
            ```
        """
        with io_utils.open(file_like, "rb") as f:
            io_utils.load_header(f)
            width = io_utils.load(f, ">I")
            packed = io_utils.load_array(f)
            costs = io_utils.load_array(f)
            counts = io_utils.load_array(f)
        bitstrings = np.unpackbits(packed, axis=1, count=width).astype(np.int8)

        return cls(bitstrings=bitstrings, costs=costs, counts=counts)

    def check_consistency(
        self,
        *,
        instance: Instance | None = None,
        raise_on_failure: bool = False,
        full: bool = True,
        rtol: float = 1e-5,
        atol: float = 1e-8,
    ) -> bool:
        """Check internal consistency of this solution against a QUBO instance.

        Recomputes costs from `bitstrings` and `instance.matrix` and checks
        for duplicate rows, so this can be slow on large solutions — prefer
        calling it in tests / debugging rather than on every solver result.
        Pass ``full=False`` to restrict this to the O(1) dtype and shape checks
        when calling on a hot path.

        Verifies that:

        * `bitstrings` is 2-D with `len(self)` rows and ``instance.size``
          columns (when `instance` is given; otherwise any number of columns).
        * `bitstrings` has dtype ``int8``.
        * `costs` and `counts` each have exactly `len(self)` elements (i.e. none of them is empty).
        * `costs` matches $x^T Q x$ for every bitstring, computed from
          ``instance.matrix`` (when `instance` is given; otherwise this
          check is skipped).
        * `costs` is sorted in non-decreasing order.
        * `counts` are non-negative integers.
        * `bitstrings` contains no duplicate rows.
        * `bitstrings` entries are all ``0`` or ``1``.

        Args:
            instance: The QUBO instance this solution is expected to solve.
            raise_on_failure: When ``True``, raise an `AssertionError` on the first
                failing check instead of returning ``False``.
            full: When ``True`` (default), run every check listed above.
                When ``False``, only check the bitstrings dtype and the array
                shapes (constant-time) and skip the rest (cost recomputation,
                sortedness, duplicate/binary/count checks), which scale
                with the number of solutions.
            rtol: Relative tolerance forwarded to `numpy.allclose` when
                comparing `costs` against $x^T Q x$.
            atol: Absolute tolerance forwarded to `numpy.allclose` when
                comparing `costs` against $x^T Q x$.

        Returns:
            ``True`` if all checks pass, ``False`` otherwise (unless
                `raise_on_failure` is ``True``, in which case an exception is raised).
        """
        num_solutions = len(self)
        num_bits = instance.size if instance is not None else None

        def check(condition: bool, message: str) -> bool:  # noqa: FBT001 (assert-like helper)
            if condition:
                return True
            logger.warning(message)
            if raise_on_failure:
                raise AssertionError(message)
            return False

        # With full=False, only the constant-time dtype and shape checks.
        problems = bitstrings._problems(
            self.bitstrings, num_bits=num_bits, count=num_solutions, full=full
        )
        valid = check(not problems, " ".join(problems))

        expected_shapes = (
            ("costs", self.costs, (num_solutions,)),
            ("counts", self.counts, (num_solutions,)),
        )
        for name, array, expected_shape in expected_shapes:
            valid &= check(
                tuple(array.shape) == expected_shape,
                f"{name} has shape {tuple(array.shape)}, expected {expected_shape}",
            )

        if not valid:
            return False

        if not full:
            return valid

        from qubosolver.utils import _costs  # noqa: PLC0415 (import cycle)

        if instance is not None:
            expected_costs = _costs.batched_quadratic_cost(
                self.bitstrings.astype(instance.matrix.dtype), instance.matrix
            )

            valid &= check(
                np.allclose(
                    self.costs, expected_costs.astype(self.costs.dtype), rtol=rtol, atol=atol
                ),
                f"costs {self.costs.tolist()} does not match x^T Q x "
                f"{expected_costs.tolist()} for the corresponding bitstrings",
            )

        valid &= check(
            bool(np.all(self.costs[:-1] <= self.costs[1:])),
            f"costs {self.costs.tolist()} is not sorted in non-decreasing order",
        )

        if num_solutions == 0:
            return valid

        num_unique_bitstrings = np.unique(self.bitstrings, axis=0).shape[0]
        valid &= check(
            num_unique_bitstrings == num_solutions,
            f"bitstrings contains {num_solutions - num_unique_bitstrings} duplicate row(s)",
        )

        valid &= check(
            bool(np.all(self.counts == self.counts.round())),
            f"counts {self.counts.tolist()} contains non-integer values",
        )
        valid &= check(
            bool(np.all(self.counts >= 0)),
            f"counts {self.counts.tolist()} contains negative entries",
        )

        return valid

    @classmethod
    def zeros(cls, num_variables: int, *, count: int = 1) -> Self:
        """Build a single all-zero candidate solution of zero cost.

        Args:
            num_variables: Number of variables in the bitstring.
            count: Number of samples to attribute to this candidate.

        Returns:
            A `Solution` holding one all-zero candidate.
        """
        return cls(
            bitstrings=np.zeros((1, num_variables), dtype=np.int8),
            counts=np.asarray([count], dtype=np.int64),
            costs=np.asarray([0.0]),
        )

    @classmethod
    def empty(cls, num_variables: int) -> Self:
        """Build a solution with no candidates.

        Unlike the default `Solution()`, whose bitstrings have shape
        ``(0, 0)``, the bitstrings keep the number of variables.

        Args:
            num_variables: Number of variables in each bitstring.

        Returns:
            A `Solution` with bitstrings of shape ``(0, num_variables)`` and empty
                costs and counts.
        """
        return cls(bitstrings=np.zeros((0, num_variables), dtype=np.int8))

    @classmethod
    def random(
        cls, num_variables: int, num_candidates: int = 1, *, rng: np.random.Generator | None = None
    ) -> Self:
        """Build a solution of independent uniformly random bitstrings.

        Each bitstring counts once, so the result can be used directly as
        solver starts. Costs are not set, and the same
        bitstring can be drawn more than once. Chain
        [`update`][qubosolver.types.solution.Solution.update] and
        [`deduplicate`][qubosolver.types.solution.Solution.deduplicate] to get
        a consistent solution.

        Example:
            ```python
            starts = Solution.random(instance.size, 5, rng=np.random.default_rng(15))
            solution = Solution.random(instance.size, 5).update(instance).deduplicate()
            ```

        Args:
            num_variables: Number of variables in each bitstring.
            num_candidates: Number of bitstrings.
            rng: NumPy random number generator controlling the sampling.

        Returns:
            A `Solution` holding `num_candidates` random bitstrings, each
                counted once.

        Raises:
            ValueError: If `num_candidates` is negative.
        """
        if num_candidates < 0:
            msg = f"num_candidates must be >= 0, got {num_candidates}."
            raise ValueError(msg)
        return cls(bitstrings=bitstrings.rand(num_variables, num_candidates, rng=rng)).count_once()
