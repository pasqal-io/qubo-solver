# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

from __future__ import annotations

import io
from unittest.mock import Mock

import numpy as np
import pytest
import pytest_check as check
from pulser.backend.remote import Results

from qubosolver import Instance, Solution, bitstrings, numpy_rng
from qubosolver.types.solution import _unique_rows


@pytest.fixture
def instance() -> Instance:
    Q = np.asarray([[1.0, -1.0], [-1.0, 2.0]])
    return Instance(matrix=Q)


def _assert_valid(solution: Solution, instance: Instance) -> None:
    check.is_true(solution.check_consistency(instance=instance))
    check.is_true(solution.check_consistency(instance=instance, raise_on_failure=True))


def _assert_invalid(solution: Solution, instance: Instance) -> None:
    check.is_false(solution.check_consistency(instance=instance))
    with pytest.raises(AssertionError):
        solution.check_consistency(instance=instance, raise_on_failure=True)


def test_valid_solution_passes(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0]),
        counts=np.asarray([3, 1], dtype=np.int64),
        probabilities=np.asarray([0.75, 0.25]),
    )
    _assert_valid(solution, instance)


def test_empty_solution_against_empty_qubo_is_valid() -> None:
    _assert_valid(Solution(), Instance())


def test_empty_solution_against_non_empty_qubo_is_invalid(instance: Instance) -> None:
    _assert_invalid(Solution(), instance)


def test_single_zero_width_bitstring_against_empty_qubo_is_valid() -> None:
    # Regression test: check_consistency's duplicate-row check used to call
    # `unique` on the bitstring rows unconditionally, which raised on
    # zero-width arrays.
    solution = Solution(
        bitstrings=np.asarray([[]], dtype=np.int8),
        costs=np.asarray([0.0]),
        counts=np.asarray([1], dtype=np.int64),
        probabilities=np.asarray([1.0]),
    )
    _assert_valid(solution, Instance())


def test_repeated_zero_width_bitstrings_is_invalid() -> None:
    # A width-0 bitstring is the single empty tuple: two rows of it are
    # necessarily duplicates of each other, so this must still be flagged as
    # invalid rather than crashing (see test above) or being reported valid.
    solution = Solution(
        bitstrings=np.asarray([[], []], dtype=np.int8),
        costs=np.asarray([0.0, 0.0]),
        counts=np.asarray([1, 1], dtype=np.int64),
        probabilities=np.asarray([0.5, 0.5]),
    )
    _assert_invalid(solution, Instance())

    # deduplicate() has its own `np.unique(self.bitstrings, axis=0, ...)` call
    # (separate from check_consistency's), which hits the same zero-width
    # crash unless also guarded -- collapsing the two duplicate rows above
    # should leave a single, valid, zero-width row with counts summed.
    solution.deduplicate()
    _assert_valid(solution, Instance())
    assert len(solution) == 1

    s0 = solution[0]
    check.equal(s0.string, "")
    check.equal(s0.cost, 0.0)
    check.equal(s0.count, 2)
    check.almost_equal(s0.probability, 1.0)


def test_wrong_bitstring_width_is_invalid(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0, 1], [0, 1, 0]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0]),
        counts=np.asarray([1, 1], dtype=np.int64),
        probabilities=np.asarray([0.5, 0.5]),
    )
    _assert_invalid(solution, instance)


@pytest.mark.parametrize("missing", ["costs", "counts", "probabilities"])
def test_missing_field_is_invalid(instance: Instance, missing: str) -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0]),
        counts=np.asarray([1, 1], dtype=np.int64),
        probabilities=np.asarray([0.5, 0.5]),
    )
    setattr(solution, missing, np.array([], dtype=getattr(solution, missing).dtype))
    _assert_invalid(solution, instance)


def test_wrong_costs_is_invalid(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1]], dtype=np.int8),
        costs=np.asarray([1.0, 999.0]),
        counts=np.asarray([1, 1], dtype=np.int64),
        probabilities=np.asarray([0.5, 0.5]),
    )
    _assert_invalid(solution, instance)


def test_tiny_cost_error_on_zero_cost_bitstring_is_tolerated() -> None:
    """A float rounding error must be judged the same way at cost 0 as elsewhere.

    Solvers that accumulate costs incrementally (e.g.
    [`simulated_annealing`][qubosolver.solving.classical.simulated_annealing])
    report costs a few ULPs off the exact ``x^T Q x``. `check_consistency`
    absorbs that via `numpy.allclose`'s relative tolerance -- except on a
    bitstring whose true cost is exactly ``0.0``, where only `atol` applies.
    Callers that expect such errors must be able to raise `atol` explicitly
    so the very same absolute error is tolerated there too.
    """
    # x = [1, 1] costs 1 - 1 - 1 + 1 = 0 exactly; x = [1, 0] costs 1.
    Q = np.asarray([[1.0, -1.0], [-1.0, 1.0]])
    zero_cost_instance = Instance(matrix=Q)
    two_bitstrings = np.asarray([[1, 1], [1, 0]], dtype=np.int8)
    error = 1e-6

    def solution_with_costs(costs: list[float]) -> Solution:
        return Solution(
            bitstrings=two_bitstrings,
            costs=np.asarray(costs, dtype=np.float64),
            counts=np.asarray([1, 1], dtype=np.int64),
            probabilities=np.asarray([0.5, 0.5]),
        )

    # The same absolute error is tolerated on the cost-1.0 bitstring ...
    check.is_true(
        solution_with_costs([0.0, 1.0 - error]).check_consistency(instance=zero_cost_instance)
    )
    # ... so it must equally be tolerated on the cost-0.0 one, given a large enough atol.
    check.is_true(
        solution_with_costs([0.0 - error, 1.0]).check_consistency(
            instance=zero_cost_instance, atol=1e-5
        )
    )


def test_unsorted_costs_is_invalid(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[0, 1], [1, 0]], dtype=np.int8),
        costs=np.asarray([2.0, 1.0]),
        counts=np.asarray([1, 1], dtype=np.int64),
        probabilities=np.asarray([0.5, 0.5]),
    )
    _assert_invalid(solution, instance)


def test_duplicate_bitstrings_is_invalid(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [1, 0]], dtype=np.int8),
        costs=np.asarray([1.0, 1.0]),
        counts=np.asarray([1, 1], dtype=np.int64),
        probabilities=np.asarray([0.5, 0.5]),
    )
    _assert_invalid(solution, instance)


def test_non_positive_counts_is_invalid(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0]),
        counts=np.asarray([0, 1], dtype=np.int64),
        probabilities=np.asarray([0.0, 1.0]),
    )
    _assert_invalid(solution, instance)


def test_probabilities_inconsistent_with_counts_is_invalid(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0]),
        counts=np.asarray([3, 1], dtype=np.int64),
        probabilities=np.asarray([0.5, 0.5]),
    )
    _assert_invalid(solution, instance)


def test_non_binary_bitstrings_is_invalid(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0]),
        counts=np.asarray([1, 1], dtype=np.int64),
        probabilities=np.asarray([0.5, 0.5]),
    )
    solution.bitstrings[0, 0] = 2
    _assert_invalid(solution, instance)


def test_non_integer_counts_is_invalid(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0]),
        counts=np.asarray([1, 1], dtype=np.int64),
        probabilities=np.asarray([0.5, 0.5]),
    )
    solution.counts = np.array([1.5, 1.5])
    _assert_invalid(solution, instance)


def test_deduplicate_sums_counts_for_duplicate_bitstrings(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1], [1, 0]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0, 1.0]),
        counts=np.asarray([2, 1, 3], dtype=np.int64),
        probabilities=np.asarray([1 / 3, 1 / 6, 1 / 2]),
    )
    solution.deduplicate()
    _assert_valid(solution, instance)
    assert len(solution) == 2

    s0 = solution[0]
    check.equal(s0.string, "10")
    check.equal(s0.cost, 1.0)
    check.equal(s0.count, 5)
    check.almost_equal(s0.probability, 5 / 6)

    s1 = solution[1]
    check.equal(s1.string, "01")
    check.equal(s1.cost, 2.0)
    check.equal(s1.count, 1)
    check.almost_equal(s1.probability, 1 / 6)


def test_deduplicate_update_false_skips_sort_and_probabilities() -> None:
    solution = Solution(
        bitstrings=np.asarray([[0, 1], [1, 0], [1, 0]], dtype=np.int8),
        costs=np.asarray([2.0, 1.0, 1.0]),
        counts=np.asarray([1, 2, 3], dtype=np.int64),
        probabilities=np.asarray([1 / 6, 1 / 3, 1 / 2]),
    )
    solution.deduplicate(update=False)
    assert len(solution) == 2

    # Merged, but left in original row order (not re-sorted by cost) and with
    # stale probabilities (not recomputed from the merged counts).
    s0 = solution[0]
    check.equal(s0.string, "01")
    check.equal(s0.cost, 2.0)
    check.equal(s0.count, 1)
    check.almost_equal(s0.probability, 1 / 6)

    s1 = solution[1]
    check.equal(s1.string, "10")
    check.equal(s1.cost, 1.0)
    check.equal(s1.count, 5)


@pytest.mark.parametrize("update", [True, False])
def test_deduplicate_keeps_first_appearance_order_for_ties(update: bool) -> None:
    # 17 distinct, equal-cost bitstrings in random order, each
    # repeated twice, all copies placed after the first ones. Merged rows must
    # keep the first-appearance order rather than np.unique's lexicographic one.
    # More than 16 rows, because a non-stable argsort only reorders ties above
    # that size.
    distinct = [
        [1, 1, 1, 0, 1],
        [1, 1, 0, 1, 1],
        [1, 0, 1, 1, 1],
        [1, 1, 0, 1, 0],
        [0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 1, 0],
        [0, 1, 0, 1, 0],
        [0, 0, 1, 1, 1],
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 1, 0],
        [0, 1, 0, 0, 1],
        [0, 0, 0, 1, 1],
        [0, 1, 1, 0, 1],
    ]
    rows = distinct + distinct
    solution = Solution(
        bitstrings=np.asarray(rows, dtype=np.int8),
        costs=np.zeros(len(rows)),
        counts=np.ones(len(rows), dtype=np.int64),
        probabilities=np.full(len(rows), 1.0 / len(rows)),
    )
    solution.deduplicate(update=update)

    np.testing.assert_allclose(
        solution.bitstrings, np.asarray(distinct, dtype=np.int8), rtol=0, strict=True
    )
    np.testing.assert_allclose(
        solution.counts, np.full(len(distinct), 2, dtype=np.int64), rtol=0, strict=True
    )


def test_deduplicate_keeps_minimum_cost_for_duplicate_bitstrings() -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [1, 0], [1, 0]], dtype=np.int8),
        costs=np.asarray([3.0, 1.0, 2.0]),
        counts=np.asarray([1, 1, 1], dtype=np.int64),
        probabilities=np.asarray([1 / 3, 1 / 3, 1 / 3]),
    )
    solution.deduplicate()
    assert len(solution) == 1

    s0 = solution[0]
    check.equal(s0.string, "10")
    check.equal(s0.cost, 1.0)
    check.equal(s0.count, 3)


def test_deduplicate_no_duplicates_is_noop(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0]),
        counts=np.asarray([3, 1], dtype=np.int64),
        probabilities=np.asarray([0.75, 0.25]),
    )
    solution.deduplicate()
    _assert_valid(solution, instance)
    assert len(solution) == 2

    s0 = solution[0]
    check.equal(s0.string, "10")
    check.equal(s0.cost, 1.0)
    check.equal(s0.count, 3)
    check.equal(s0.probability, 0.75)

    s1 = solution[1]
    check.equal(s1.string, "01")
    check.equal(s1.cost, 2.0)
    check.equal(s1.count, 1)
    check.equal(s1.probability, 0.25)


@pytest.mark.parametrize("n", [0, 1, 8, 63, 64, 65, 128])
def test_unique_rows_groups_identical_rows(n: int) -> None:
    # Widths around multiples of 64 bits exercise packing with and without padding.
    rng = numpy_rng(2113719029)
    distinct = bitstrings.rand(n, 5, rng=rng)
    rows = distinct[rng.integers(0, 5, 20)]

    inverse, n_groups = _unique_rows(rows)

    # Reference: number each distinct row by order of first appearance.
    labels: dict[bytes, int] = {}
    expected = [labels.setdefault(row.tobytes(), len(labels)) for row in rows]
    check.equal(inverse.tolist(), expected)
    check.equal(n_groups, len(labels))
    check.equal(inverse.dtype, np.intp)


@pytest.mark.parametrize("n", [0, 1, 64, 65])
def test_unique_rows_no_rows_has_no_groups(n: int) -> None:
    inverse, n_groups = _unique_rows(np.empty((0, n), dtype=np.int8))

    check.equal(inverse.shape, (0,))
    check.equal(inverse.dtype, np.intp)
    check.equal(n_groups, 0)


def test_deduplicate_empty_solution_is_noop() -> None:
    solution = Solution()
    solution.deduplicate()
    _assert_valid(solution, Instance())
    check.is_false(solution)


def test_deduplicate_missing_counts_is_invalid() -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1], [1, 0]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0, 1.0]),
    )
    with pytest.raises(AssertionError):
        solution.deduplicate()


def test_deduplicate_missing_costs_is_invalid() -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1], [1, 0]], dtype=np.int8),
        counts=np.asarray([2, 1, 3], dtype=np.int64),
    )
    with pytest.raises(AssertionError):
        solution.deduplicate()


def test_concat_disjoint_bitstrings_concatenates(instance: Instance) -> None:
    a = Solution(
        bitstrings=np.asarray([[1, 0]], dtype=np.int8),
        costs=np.asarray([1.0]),
        counts=np.asarray([3], dtype=np.int64),
        probabilities=np.asarray([1.0]),
    )
    b = Solution(
        bitstrings=np.asarray([[0, 1]], dtype=np.int8),
        costs=np.asarray([2.0]),
        counts=np.asarray([1], dtype=np.int64),
        probabilities=np.asarray([1.0]),
    )
    concatenated = Solution.concat([a, b]).deduplicate()
    _assert_valid(concatenated, instance)
    assert len(concatenated) == 2

    s0 = concatenated[0]
    check.equal(s0.string, "10")
    check.equal(s0.cost, 1.0)
    check.equal(s0.count, 3)
    check.equal(s0.probability, 0.75)

    s1 = concatenated[1]
    check.equal(s1.string, "01")
    check.equal(s1.cost, 2.0)
    check.equal(s1.count, 1)
    check.equal(s1.probability, 0.25)


def test_concat_three_solutions(instance: Instance) -> None:
    a = Solution(
        bitstrings=np.asarray([[1, 0]], dtype=np.int8),
        costs=np.asarray([1.0]),
        counts=np.asarray([3], dtype=np.int64),
        probabilities=np.asarray([1.0]),
    )
    b = Solution(
        bitstrings=np.asarray([[0, 1]], dtype=np.int8),
        costs=np.asarray([2.0]),
        counts=np.asarray([1], dtype=np.int64),
        probabilities=np.asarray([1.0]),
    )
    c = Solution(
        bitstrings=np.asarray([[1, 0]], dtype=np.int8),
        costs=np.asarray([1.0]),
        counts=np.asarray([2], dtype=np.int64),
        probabilities=np.asarray([1.0]),
    )
    concatenated = Solution.concat([a, b, c]).deduplicate()
    _assert_valid(concatenated, instance)
    assert len(concatenated) == 2

    s0 = concatenated[0]
    check.equal(s0.string, "10")
    check.equal(s0.cost, 1.0)
    check.equal(s0.count, 5)
    check.almost_equal(s0.probability, 5 / 6)

    s1 = concatenated[1]
    check.equal(s1.string, "01")
    check.equal(s1.cost, 2.0)
    check.equal(s1.count, 1)
    check.almost_equal(s1.probability, 1 / 6)


def test_concat_keeps_duplicate_bitstrings_as_separate_rows(instance: Instance) -> None:
    a = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0]),
        counts=np.asarray([3, 1], dtype=np.int64),
        probabilities=np.asarray([0.75, 0.25]),
    )
    b = Solution(
        bitstrings=np.asarray([[1, 0]], dtype=np.int8),
        costs=np.asarray([1.0]),
        counts=np.asarray([2], dtype=np.int64),
        probabilities=np.asarray([1.0]),
    )
    concatenated = Solution.concat([a, b])
    check.equal(len(concatenated), 3)
    _assert_invalid(concatenated, instance)


def test_concat_then_deduplicate_sums_counts_for_overlapping_bitstrings(
    instance: Instance,
) -> None:
    a = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0]),
        counts=np.asarray([3, 1], dtype=np.int64),
        probabilities=np.asarray([0.75, 0.25]),
    )
    b = Solution(
        bitstrings=np.asarray([[1, 0]], dtype=np.int8),
        costs=np.asarray([1.0]),
        counts=np.asarray([2], dtype=np.int64),
        probabilities=np.asarray([1.0]),
    )
    merged = Solution.concat([a, b]).deduplicate()
    _assert_valid(merged, instance)
    assert len(merged) == 2

    s0 = merged[0]
    check.equal(s0.string, "10")
    check.equal(s0.cost, 1.0)
    check.equal(s0.count, 5)
    check.almost_equal(s0.probability, 5 / 6)

    s1 = merged[1]
    check.equal(s1.string, "01")
    check.equal(s1.cost, 2.0)
    check.equal(s1.count, 1)
    check.almost_equal(s1.probability, 1 / 6)


def test_count_once_after_concat_counts_each_candidate_once(instance: Instance) -> None:
    a = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0]),
        counts=np.asarray([3, 7], dtype=np.int64),
        probabilities=np.asarray([3 / 10, 7 / 10]),
    )
    b = Solution(
        bitstrings=np.asarray([[1, 0]], dtype=np.int8),
        costs=np.asarray([1.0]),
        counts=np.asarray([99], dtype=np.int64),
        probabilities=np.asarray([1.0]),
    )
    merged = Solution.concat([a, b]).count_once().deduplicate()
    _assert_valid(merged, instance)
    assert len(merged) == 2

    s0 = merged[0]
    check.equal(s0.string, "10")
    check.equal(s0.count, 2)
    check.almost_equal(s0.probability, 2 / 3)

    s1 = merged[1]
    check.equal(s1.string, "01")
    check.equal(s1.count, 1)
    check.almost_equal(s1.probability, 1 / 3)


def test_concat_without_counts_is_invalid() -> None:
    a = Solution(bitstrings=np.asarray([[1, 0]], dtype=np.int8), costs=np.asarray([1.0]))
    b = Solution(bitstrings=np.asarray([[0, 1]], dtype=np.int8), costs=np.asarray([2.0]))
    with pytest.raises(AssertionError):
        Solution.concat([a, b])


def test_concat_accepts_generator(instance: Instance) -> None:
    a = Solution(
        bitstrings=np.asarray([[1, 0]], dtype=np.int8),
        costs=np.asarray([1.0]),
        counts=np.asarray([3], dtype=np.int64),
        probabilities=np.asarray([1.0]),
    )
    b = Solution(
        bitstrings=np.asarray([[0, 1]], dtype=np.int8),
        costs=np.asarray([2.0]),
        counts=np.asarray([1], dtype=np.int64),
        probabilities=np.asarray([1.0]),
    )
    concatenated = Solution.concat(s for s in (a, b)).deduplicate()
    _assert_valid(concatenated, instance)
    assert len(concatenated) == 2

    s0 = concatenated[0]
    check.equal(s0.string, "10")
    check.equal(s0.cost, 1.0)
    check.equal(s0.count, 3)
    check.equal(s0.probability, 0.75)

    s1 = concatenated[1]
    check.equal(s1.string, "01")
    check.equal(s1.cost, 2.0)
    check.equal(s1.count, 1)
    check.equal(s1.probability, 0.25)


def test_concat_both_empty_is_empty() -> None:
    concatenated = Solution.concat([Solution(), Solution()])
    _assert_valid(concatenated, Instance())
    check.equal(len(concatenated), 0)


def test_concat_empty_sequence_is_empty() -> None:
    concatenated = Solution.concat([])
    _assert_valid(concatenated, Instance())
    check.equal(len(concatenated), 0)


@pytest.mark.parametrize("empty_first", [True, False])
def test_concat_one_empty_returns_other(instance: Instance, empty_first: bool) -> None:
    nonempty = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0]),
        counts=np.asarray([3, 1], dtype=np.int64),
        probabilities=np.asarray([0.75, 0.25]),
    )
    a, b = (Solution(), nonempty) if empty_first else (nonempty, Solution())
    concatenated = Solution.concat([a, b])
    _assert_valid(concatenated, instance)
    assert len(concatenated) == 2

    s0 = concatenated[0]
    check.equal(s0.string, "10")
    check.equal(s0.cost, 1.0)
    check.equal(s0.count, 3)
    check.equal(s0.probability, 0.75)

    s1 = concatenated[1]
    check.equal(s1.string, "01")
    check.equal(s1.cost, 2.0)
    check.equal(s1.count, 1)
    check.equal(s1.probability, 0.25)


def test_concat_mixed_populated_and_empty_costs_raises() -> None:
    a = Solution(
        bitstrings=np.asarray([[1, 0]], dtype=np.int8),
        counts=np.asarray([2], dtype=np.int64),
    )
    b = Solution(
        bitstrings=np.asarray([[0, 1]], dtype=np.int8),
        costs=np.asarray([1.5]),
        counts=np.asarray([3], dtype=np.int64),
    )
    with pytest.raises(AssertionError):
        Solution.concat([a, b])


def test_slice_keeps_selected_rows_in_a_new_solution() -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1], [0, 0]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0, 3.0]),
        counts=np.asarray([3, 1, 4], dtype=np.int64),
        probabilities=np.asarray([3 / 8, 1 / 8, 4 / 8]),
    )
    sliced = solution[:1]

    check.is_not(sliced, solution)
    check.equal(len(solution), 3)
    check.equal(len(sliced), 1)

    s0 = sliced[0]
    check.equal(s0.string, "10")
    check.equal(s0.cost, 1.0)
    check.equal(s0.count, 3)
    check.equal(s0.probability, 3 / 8)


def test_slice_does_not_renormalize_probabilities() -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1], [0, 0]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0, 3.0]),
        counts=np.asarray([3, 1, 4], dtype=np.int64),
        probabilities=np.asarray([3 / 8, 1 / 8, 4 / 8]),
    )
    sliced = solution[:2]
    np.testing.assert_allclose(sliced.probabilities, np.asarray([3 / 8, 1 / 8]), strict=True)


def test_slice_with_negative_step_reverses_rows() -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1], [0, 0]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0, 3.0]),
        counts=np.asarray([3, 1, 4], dtype=np.int64),
        probabilities=np.asarray([3 / 8, 1 / 8, 4 / 8]),
    )
    reversed_solution = solution[::-1]
    np.testing.assert_array_equal(reversed_solution.costs, np.asarray([3.0, 2.0, 1.0]), strict=True)
    np.testing.assert_array_equal(
        reversed_solution.counts, np.asarray([4, 1, 3], dtype=np.int64), strict=True
    )


def test_slice_beyond_len_keeps_everything() -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1], [0, 0]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0, 3.0]),
        counts=np.asarray([3, 1, 4], dtype=np.int64),
        probabilities=np.asarray([3 / 8, 1 / 8, 4 / 8]),
    )
    sliced = solution[:10]
    np.testing.assert_array_equal(sliced.counts, solution.counts, strict=True)


def test_slice_empty_solution() -> None:
    sliced = Solution()[:1]
    _assert_valid(sliced, Instance())
    check.is_false(sliced)


def test_slice_bare_solution_keeps_only_bitstrings() -> None:
    solution = Solution(bitstrings=np.asarray([[1, 0], [0, 1], [0, 0]], dtype=np.int8))
    sliced = solution[1:]
    np.testing.assert_array_equal(
        sliced.bitstrings, np.asarray([[0, 1], [0, 0]], dtype=np.int8), strict=True
    )
    check.equal(sliced.costs.size, 0)
    check.equal(sliced.counts.size, 0)
    check.equal(sliced.probabilities.size, 0)


def test_boolean_mask_selects_rows_in_order() -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1], [0, 0]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0, 3.0]),
        counts=np.asarray([3, 1, 4], dtype=np.int64),
        probabilities=np.asarray([3 / 8, 1 / 8, 4 / 8]),
    )
    selected = solution[solution.costs != 2.0]

    np.testing.assert_array_equal(
        selected.bitstrings, np.asarray([[1, 0], [0, 0]], dtype=np.int8), strict=True
    )
    np.testing.assert_array_equal(selected.costs, np.asarray([1.0, 3.0]), strict=True)
    np.testing.assert_array_equal(selected.counts, np.asarray([3, 4], dtype=np.int64), strict=True)
    np.testing.assert_allclose(selected.probabilities, np.asarray([3 / 8, 4 / 8]), strict=True)


def test_integer_array_index_reorders_and_repeats_rows() -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1], [0, 0]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0, 3.0]),
        counts=np.asarray([3, 1, 4], dtype=np.int64),
        probabilities=np.asarray([3 / 8, 1 / 8, 4 / 8]),
    )
    selected = solution[np.asarray([2, 0, 2], dtype=np.intp)]

    np.testing.assert_array_equal(
        selected.bitstrings, np.asarray([[0, 0], [1, 0], [0, 0]], dtype=np.int8), strict=True
    )
    np.testing.assert_array_equal(selected.costs, np.asarray([3.0, 1.0, 3.0]), strict=True)
    np.testing.assert_array_equal(
        selected.counts, np.asarray([4, 3, 4], dtype=np.int64), strict=True
    )
    np.testing.assert_allclose(
        selected.probabilities, np.asarray([4 / 8, 3 / 8, 4 / 8]), strict=True
    )


def test_int_index_on_bare_solution_returns_default_candidate() -> None:
    solution = Solution(bitstrings=np.asarray([[1, 0]], dtype=np.int8))
    candidate = solution[0]
    check.equal(candidate.string, "10")
    check.equal(candidate.count, 0)
    check.equal(candidate.cost, float("inf"))
    check.equal(candidate.probability, 0.0)


def test_compute_costs_mutates_in_place(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[0, 1], [1, 0]], dtype=np.int8),
        counts=np.asarray([1, 3], dtype=np.int64),
    )
    result = solution._compute_costs(instance.matrix)
    check.is_(result, solution)
    np.testing.assert_allclose(solution.costs, np.asarray([2.0, 1.0]), strict=True)


def test_sort_by_cost_mutates_in_place() -> None:
    solution = Solution(
        bitstrings=np.asarray([[0, 1], [1, 0]], dtype=np.int8),
        costs=np.asarray([2.0, 1.0]),
        counts=np.asarray([1, 3], dtype=np.int64),
        probabilities=np.asarray([0.25, 0.75]),
    )
    result = solution._sort_by_cost()
    check.is_(result, solution)
    np.testing.assert_allclose(solution.costs, np.asarray([1.0, 2.0]), strict=True)
    np.testing.assert_allclose(
        solution.bitstrings, np.asarray([[1, 0], [0, 1]], dtype=np.int8), rtol=0, strict=True
    )


def test_compute_probabilities_mutates_in_place() -> None:
    solution = Solution(
        bitstrings=np.asarray([[0, 1], [1, 0]], dtype=np.int8),
        costs=np.asarray([2.0, 1.0]),
        counts=np.asarray([1, 3], dtype=np.int64),
    )
    result = solution._compute_probabilities()
    check.is_(result, solution)
    np.testing.assert_allclose(solution.probabilities, np.asarray([0.25, 0.75]), strict=True)


def test_update_mutates_in_place(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[0, 1], [1, 0]], dtype=np.int8),
        counts=np.asarray([1, 3], dtype=np.int64),
    )
    result = solution.update(instance)
    check.is_(result, solution)
    np.testing.assert_allclose(
        solution.bitstrings, np.asarray([[1, 0], [0, 1]], dtype=np.int8), rtol=0, strict=True
    )
    np.testing.assert_allclose(solution.costs, np.asarray([1.0, 2.0]), strict=True)
    np.testing.assert_allclose(
        solution.counts, np.asarray([3, 1], dtype=np.int64), rtol=0, strict=True
    )
    np.testing.assert_allclose(solution.probabilities, np.asarray([0.75, 0.25]), strict=True)


def test_update_computes_costs_sorts_and_computes_probabilities(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[0, 1], [1, 0]], dtype=np.int8),
        counts=np.asarray([1, 3], dtype=np.int64),
    )
    solution.update(instance)
    _assert_valid(solution, instance)

    s0 = solution[0]
    check.equal(s0.string, "10")
    check.equal(s0.cost, 1.0)
    check.equal(s0.count, 3)
    check.equal(s0.probability, 0.75)

    s1 = solution[1]
    check.equal(s1.string, "01")
    check.equal(s1.cost, 2.0)
    check.equal(s1.count, 1)
    check.equal(s1.probability, 0.25)


def test_count_once_sets_unit_counts_and_uniform_probabilities_only() -> None:
    bits = np.asarray([[0, 1], [1, 0], [1, 1]], dtype=np.int8)
    costs = np.asarray([3.0, 1.0, 2.0])
    solution = Solution(bitstrings=bits.copy(), costs=costs.copy())

    result = solution.count_once()

    check.is_(result, solution)
    np.testing.assert_array_equal(
        solution.counts, np.asarray([1, 1, 1], dtype=np.int64), strict=True
    )
    np.testing.assert_allclose(solution.probabilities, np.full(3, 1 / 3), strict=True)
    # Neither sorts by cost nor touches the bitstrings and costs.
    np.testing.assert_array_equal(solution.bitstrings, bits, strict=True)
    np.testing.assert_array_equal(solution.costs, costs, strict=True)


def test_count_once_then_update_on_bare_bitstrings(instance: Instance) -> None:
    solution = Solution(bitstrings=np.asarray([[0, 1], [1, 0]], dtype=np.int8))
    result = solution.count_once().update(instance)
    check.is_(result, solution)
    _assert_valid(solution, instance)
    np.testing.assert_allclose(
        solution.bitstrings, np.asarray([[1, 0], [0, 1]], dtype=np.int8), rtol=0, strict=True
    )
    np.testing.assert_allclose(solution.costs, np.asarray([1.0, 2.0]), strict=True)
    np.testing.assert_allclose(
        solution.counts, np.asarray([1, 1], dtype=np.int64), rtol=0, strict=True
    )
    np.testing.assert_allclose(solution.probabilities, np.asarray([0.5, 0.5]), strict=True)


def test_update_without_counts_raises(instance: Instance) -> None:
    solution = Solution(bitstrings=np.asarray([[0, 1], [1, 0]], dtype=np.int8))
    with pytest.raises(ValueError, match="count_once"):
        solution.update(instance)


def test_update_with_counts_of_wrong_length_raises(instance: Instance) -> None:
    solution = Solution(
        bitstrings=np.asarray([[0, 1], [1, 0]], dtype=np.int8),
        counts=np.asarray([1], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="2 candidates but 1 counts"):
        solution.update(instance)


def test_count_once_overwrites_existing_counts() -> None:
    solution = Solution(
        bitstrings=np.asarray([[0, 1], [1, 0]], dtype=np.int8),
        counts=np.asarray([1, 3], dtype=np.int64),
    )
    result = solution.count_once()
    check.is_(result, solution)
    np.testing.assert_allclose(
        solution.counts, np.asarray([1, 1], dtype=np.int64), rtol=0, strict=True
    )
    np.testing.assert_allclose(solution.probabilities, np.asarray([0.5, 0.5]), strict=True)


def test_count_once_then_update_on_empty_solution(instance: Instance) -> None:
    solution = Solution(bitstrings=np.zeros((0, 2), dtype=np.int8))
    solution.count_once().update(instance)
    check.equal(len(solution), 0)
    check.equal(solution.counts.size, 0)
    check.equal(solution.probabilities.size, 0)


def test_copy_is_independent_of_original() -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0]),
        counts=np.asarray([3, 1], dtype=np.int64),
        probabilities=np.asarray([0.75, 0.25]),
    )
    cloned = solution.copy()

    cloned.bitstrings[0, 0] = 0
    cloned.costs[0] = 999.0
    cloned.counts[0] = 42
    cloned.probabilities[0] = 0.1

    check.equal(solution[0].string, "10")
    check.equal(solution[0].cost, 1.0)
    check.equal(solution[0].count, 3)
    check.equal(solution[0].probability, 0.75)


def test_getitem_without_costs_or_probabilities_uses_candidate_defaults() -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0]], dtype=np.int8),
        counts=np.asarray([3], dtype=np.int64),
    )

    s0 = solution[0]
    check.equal(s0.string, "10")
    check.equal(s0.count, 3)
    check.equal(s0.cost, float("inf"))
    check.equal(s0.probability, 0.0)


def test_save_load() -> None:
    solution = Solution(
        bitstrings=np.asarray([[1, 0], [0, 1]], dtype=np.int8),
        costs=np.asarray([1.0, 2.0]),
        counts=np.asarray([3, 1], dtype=np.int64),
        probabilities=np.asarray([0.75, 0.25]),
    )

    buffer = io.BytesIO()
    solution.save(buffer)
    buffer.seek(0)

    loaded = Solution.load(buffer)
    check.is_true(np.array_equal(loaded.bitstrings, solution.bitstrings))
    check.is_true(np.allclose(loaded.costs, solution.costs))
    check.is_true(np.array_equal(loaded.counts, solution.counts))
    check.is_true(np.allclose(loaded.probabilities, solution.probabilities))


def test_load_rejects_a_stream_that_is_not_a_qubosolver_file() -> None:
    buffer = io.BytesIO(b"not a qubosolver file at all")

    with pytest.raises(ValueError, match="Not a qubosolver file"):
        Solution.load(buffer)


def test_default_constructed_solutions_do_not_share_tensors() -> None:
    """Each `Solution()` must get its own zero tensors, not one shared across instances.

    Regression test: a bare `zeros(...)` call as a dataclass default is evaluated
    once at class-definition time, so every default-constructed `Solution` would
    share (and could corrupt) the same underlying tensor objects.
    """
    a = Solution()
    b = Solution()

    check.is_not(a.bitstrings, b.bitstrings)
    check.is_not(a.costs, b.costs)
    check.is_not(a.counts, b.counts)
    check.is_not(a.probabilities, b.probabilities)


def test_mutating_one_default_constructed_solution_does_not_affect_another() -> None:
    a = Solution()
    b = Solution()

    a.costs.resize(1, refcheck=False)
    a.costs[0] = 999.0
    a.counts.resize(1, refcheck=False)
    a.counts[0] = 42

    check.equal(b.costs.size, 0)
    check.equal(b.counts.size, 0)


def test_zeros_default_count() -> None:
    solution = Solution.zeros(3)
    assert len(solution) == 1

    s0 = solution[0]
    check.equal(s0.string, "000")
    check.equal(s0.cost, 0.0)
    check.equal(s0.count, 1)
    check.almost_equal(s0.probability, 1.0)


def test_zeros_custom_count() -> None:
    solution = Solution.zeros(2, count=5)
    assert len(solution) == 1

    s0 = solution[0]
    check.equal(s0.string, "00")
    check.equal(s0.count, 5)


def test_zeros_is_valid_against_matching_instance() -> None:
    Q = np.asarray([[1.0, -1.0], [-1.0, 2.0]])
    instance = Instance(matrix=Q)
    _assert_valid(Solution.zeros(2), instance)


def test_zeros_length_zero() -> None:
    solution = Solution.zeros(0)
    _assert_valid(solution, Instance())
    assert len(solution) == 1
    check.equal(solution[0].string, "")


def test_random_counts_each_bitstring_once() -> None:
    solution = Solution.random(3, 4, rng=numpy_rng(4712))

    expected = bitstrings.rand(3, 4, rng=numpy_rng(4712))
    np.testing.assert_array_equal(solution.bitstrings, expected, strict=True)
    np.testing.assert_array_equal(solution.counts, np.ones(4, dtype=np.int64), strict=True)
    check.equal(solution.costs.size, 0)
    check.equal(solution.probabilities.size, 0)


def test_random_then_update_and_deduplicate_is_valid(instance: Instance) -> None:
    solution = Solution.random(instance.size, 6, rng=numpy_rng(8093))
    solution.update(instance).deduplicate()
    _assert_valid(solution, instance)


def test_concat_mixed_populated_and_empty_counts_raises() -> None:
    a = Solution(
        bitstrings=np.asarray([[1, 0]], dtype=np.int8),
        costs=np.asarray([1.0]),
    )
    b = Solution(
        bitstrings=np.asarray([[0, 1]], dtype=np.int8),
        costs=np.asarray([1.5]),
        counts=np.asarray([3], dtype=np.int64),
    )
    with pytest.raises(AssertionError):
        Solution.concat([a, b])


def test_parse_results() -> None:
    # Mock results object
    mock_result = Mock(spec=Results)
    mock_result.final_bitstrings = {"001": 10, "110": 5, "010": 3}

    solution = Solution.from_results(mock_result, Instance(np.zeros((3, 3))))

    expected_bitstrings = np.asarray([[0, 0, 1], [1, 1, 0], [0, 1, 0]], dtype=np.int8)
    expected_counts = np.asarray([10, 5, 3], dtype=np.int64)

    np.testing.assert_allclose(solution.bitstrings, expected_bitstrings, rtol=0, strict=True)
    np.testing.assert_allclose(solution.counts, expected_counts, rtol=0, strict=True)


def test_parse_results_empty_final_bitstrings() -> None:
    # Mock results with empty final_bitstrings
    mock_result = Mock(spec=Results)
    mock_result.final_bitstrings = {}

    solution = Solution.from_results(mock_result, Instance())

    check.equal(solution.bitstrings.shape, (0, 0))
    check.equal(solution.bitstrings.dtype, np.int8)
    check.equal(solution.counts.shape, (0,))
    check.equal(solution.counts.dtype, np.int64)


def test_parse_results_binary_string_conversion() -> None:
    # Mock results with binary string keys
    mock_result = Mock(spec=Results)
    mock_result.final_bitstrings = {"0101": 8, "1010": 12, "1111": 4}

    solution = Solution.from_results(mock_result, Instance(np.zeros((4, 4))))

    expected_bitstrings = np.asarray([[0, 1, 0, 1], [1, 0, 1, 0], [1, 1, 1, 1]], dtype=np.int8)
    expected_counts = np.asarray([8, 12, 4], dtype=np.int64)

    np.testing.assert_allclose(solution.bitstrings, expected_bitstrings, rtol=0, strict=True)
    np.testing.assert_allclose(solution.counts, expected_counts, rtol=0, strict=True)


def test_parse_results_single_bitstring() -> None:
    # Mock results with single bitstring
    mock_result = Mock(spec=Results)
    mock_result.final_bitstrings = {"101": 25}

    solution = Solution.from_results(mock_result, Instance(np.zeros((3, 3))))

    expected_bitstrings = np.asarray([[1, 0, 1]], dtype=np.int8)
    expected_counts = np.asarray([25], dtype=np.int64)

    np.testing.assert_allclose(solution.bitstrings, expected_bitstrings, rtol=0, strict=True)
    np.testing.assert_allclose(solution.counts, expected_counts, rtol=0, strict=True)


def test_parse_results_string_counts_to_integer_tensor() -> None:
    # Mock results with string count values
    mock_result = Mock(spec=Results)
    mock_result.final_bitstrings = {"101": "15", "010": "8", "111": "12"}

    solution = Solution.from_results(mock_result, Instance(np.zeros((3, 3))))

    expected_bitstrings = np.asarray([[1, 0, 1], [0, 1, 0], [1, 1, 1]], dtype=np.int8)
    expected_counts = np.asarray([15, 8, 12], dtype=np.int64)

    np.testing.assert_allclose(solution.bitstrings, expected_bitstrings, rtol=0, strict=True)
    np.testing.assert_allclose(solution.counts, expected_counts, rtol=0, strict=True)
