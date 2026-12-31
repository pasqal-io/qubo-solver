# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import pytest_check as check

from qubosolver import Instance, Solution, analysis, bitstrings, solving

if TYPE_CHECKING:
    from numpy.typing import NDArray

instance = Instance(
    np.asarray(
        [
            [-2.0, 1.0, 0.0, -1.0, 0.0, 0.0],
            [1.0, -3.0, 2.0, 0.0, 0.0, -1.0],
            [0.0, 2.0, -1.0, 1.0, -2.0, 0.0],
            [-1.0, 0.0, 1.0, -2.0, 1.0, 0.0],
            [0.0, 0.0, -2.0, 1.0, -1.0, 2.0],
            [0.0, -1.0, 0.0, 0.0, 2.0, -2.0],
        ]
    )
)


def test_tabu_search_costs_match_bitstrings() -> None:
    """Every reported cost must correspond to x^T Q x of its own bitstring."""
    start = Solution(bitstrings=np.zeros((3, instance.size), dtype=np.int8)).count_once()

    solution = solving.tabu_search.solve(instance, starts=start, max_iter=200)

    true_solution = solution.copy()._compute_costs(instance.matrix)

    np.testing.assert_allclose(solution.costs, true_solution.costs, strict=True)
    np.testing.assert_allclose(
        solution.costs, np.sort(solution.costs), atol=0.0, rtol=0.0, strict=True
    )


def test_tabu_search_stays_consistent_across_refresh_boundary() -> None:
    """The incrementally tracked `QX`/`f_current` are periodically recomputed exactly.

    See `_REFRESH_EVERY` in `tabu_search.py`; this bounds rounding drift. Run past several
    refreshes and check the result is still fully internally consistent.
    """
    start = Solution(bitstrings=np.zeros((3, instance.size), dtype=np.int8)).count_once()

    solution = solving.tabu_search.solve(instance, starts=start, max_iter=300)

    check.is_true(solution.check_consistency(instance=instance, raise_on_failure=True))


def test_tabu_search_runs_start_from_given_bitstrings() -> None:
    """Each row of ``start`` must seed its own independent run.

    Regression test for the bug where all parallel runs were seeded from a
    single repeated start rather than from the caller-provided batch: with
    one run per start and zero iterations, the result must equal the inputs
    (after dedup and cost sort), not a repetition of a single start.
    """
    start = Solution(
        bitstrings=bitstrings.from_strings(["000000", "111111", "101010", "000000"])
    ).count_once()

    solution = solving.tabu_search.solve(instance, starts=start, max_iter=0)

    expected_bitstrings = bitstrings.from_strings(["101010", "111111", "000000"])
    expected_counts = np.asarray([1, 1, 2], dtype=np.int64)

    check.equal(len(solution), 3)
    np.testing.assert_allclose(solution.bitstrings, expected_bitstrings, rtol=0, strict=True)
    np.testing.assert_allclose(solution.counts, expected_counts, rtol=0, strict=True)


def test_tabu_search_is_deterministic_given_same_start() -> None:
    start = Solution(bitstrings=bitstrings.from_strings(["000000", "111111"])).count_once()

    solution_a = solving.tabu_search.solve(instance, starts=start, max_iter=100)
    solution_b = solving.tabu_search.solve(instance, starts=start, max_iter=100)

    np.testing.assert_allclose(solution_a.bitstrings, solution_b.bitstrings, rtol=0, strict=True)
    np.testing.assert_allclose(solution_a.costs, solution_b.costs, strict=True)


def test_int_starts_generates_that_many_random_runs() -> None:
    """Passing an int for `starts` must generate that many uniformly random bitstrings.

    Each generated bitstring is one independent run.
    """
    n_starts = 5

    solution = solving.tabu_search.solve(instance, starts=n_starts, max_iter=50)

    check.is_true(solution.check_consistency(instance=instance, raise_on_failure=True))
    check.less_equal(len(solution), n_starts)


def test_default_starts_is_one_random_start() -> None:
    """Omitting `starts` must default to a single uniformly random start."""
    solution = solving.tabu_search.solve(instance, max_iter=50)

    check.is_true(solution.check_consistency(instance=instance, raise_on_failure=True))
    check.equal(len(solution), 1)


def test_int_starts_are_reproducible_with_rng() -> None:
    """With an int `starts`, the same seed must give the same result.

    With no iteration, the result holds the random starts themselves, which 10
    variables make very unlikely to match without a shared seed.
    """
    seed = 850433863
    zeros = Instance(np.zeros((10, 10)))

    first = solving.tabu_search.solve(zeros, starts=5, max_iter=0, rng=np.random.default_rng(seed))
    second = solving.tabu_search.solve(zeros, starts=5, max_iter=0, rng=np.random.default_rng(seed))

    np.testing.assert_array_equal(first.bitstrings, second.bitstrings, strict=True)


def test_rng_with_explicit_starts_logs_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Passing `rng` along with explicit starts must warn that `rng` is ignored."""
    starts = Solution.zeros(instance.size)

    with caplog.at_level("WARNING", logger="qubosolver.solving.classical.tabu_search"):
        solving.tabu_search.solve(instance, starts=starts, max_iter=50, rng=np.random.default_rng())

    check.is_in("rng is ignored", caplog.text)


def test_tabu_search_never_lets_f_current_go_inf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`f_current` must always hold a real cost, never the `inf` sentinel.

    Invariant: `f_current` is the cost of the run's current `X`, so it is
    finite at every iteration -- and hence so is `f_candidates = f_current
    + dE` wherever a move is allowed, since `dE` is finite too.

    The sentinel can leak in because a run with no allowed move (every bit
    tabu, none meeting aspiration) has an all-`inf` masked row, whose
    minimum is that sentinel rather than a cost. `f_current` is persistent
    state, so assigning it there poisons every later iteration and also
    disables aspiration (`inf < f_best` is never true), leaving the run
    unable to search or to recover. Hence `f_current` is read from the
    unmasked candidate costs, not from the masked array.

    Checked by spying on the masking call: `f_candidates` must be finite
    wherever moves are allowed.

    Reaching an all-tabu row needs ``n <= tabu_tenure``, so a run can make
    every bit tabu before any tenure expires; any symmetric 2x2 does it.
    """
    n = 2
    small_instance = Instance(matrix=np.asarray([[-3.0, 1.0], [1.0, -3.0]]))
    starts = Solution.zeros(n)

    real_where = np.where
    saw_all_tabu_iteration = False
    saw_inf_at_allowed_move = False

    def spying_where(
        condition: NDArray[np.bool_], x: NDArray[np.float64], y: float
    ) -> NDArray[np.float64]:
        nonlocal saw_all_tabu_iteration, saw_inf_at_allowed_move
        saw_inf_at_allowed_move |= bool(np.isinf(x[condition]).any())
        saw_all_tabu_iteration |= not condition.any()
        return real_where(condition, x, y)

    monkeypatch.setattr(np, "where", spying_where)

    solving.tabu_search.solve(
        small_instance,
        starts=starts,
        max_iter=50,
        tabu_tenure=7,
        max_no_improve=1000,
    )

    check.is_true(
        saw_all_tabu_iteration,
        "no all-tabu iteration was observed, so the invariant below went untested: "
        "either this spy no longer intercepts the masking call, or this instance no "
        "longer reaches an all-tabu row. Fix the test, not the assertion.",
    )
    check.is_false(
        saw_inf_at_allowed_move,
        "`f_candidates` was `inf` at an allowed move, so `f_current` is carrying the "
        "masking sentinel instead of a real cost",
    )


def test_tabu_search_empty_starts_returns_empty_solution() -> None:
    """An empty `starts` must return an empty solution."""
    solution = solving.tabu_search.solve(instance, starts=Solution.empty(instance.size))

    check.equal(len(solution), 0)


def test_tabu_search_start_counts_weigh_like_repeated_starts() -> None:
    """A start with count ``c`` must weigh its result like ``c`` copies of that start."""
    rows = bitstrings.from_strings(["000000", "111111"])
    weighted = Solution(bitstrings=rows, counts=np.asarray([3, 1], dtype=np.int64))
    repeated = Solution(bitstrings=rows[[0, 0, 0, 1]]).count_once()

    weighted_solution = solving.tabu_search.solve(instance, starts=weighted)
    repeated_solution = solving.tabu_search.solve(instance, starts=repeated)

    np.testing.assert_array_equal(
        weighted_solution.bitstrings, repeated_solution.bitstrings, strict=True
    )
    np.testing.assert_array_equal(weighted_solution.counts, repeated_solution.counts, strict=True)


def test_tabu_search_raises_on_starts_length_mismatch() -> None:
    """`starts` bitstrings shorter or longer than `instance.size` must raise, not crash."""
    short_start = Solution.zeros(instance.size - 1)
    long_start = Solution.zeros(instance.size + 1)

    with pytest.raises(ValueError, match=r"bitstrings must have \d+ bits"):
        solving.tabu_search.solve(instance, starts=short_start)

    with pytest.raises(ValueError, match=r"bitstrings must have \d+ bits"):
        solving.tabu_search.solve(instance, starts=long_start)


def test_tabu_search_raises_on_starts_without_counts() -> None:
    starts = Solution(bitstrings=np.zeros((2, instance.size), dtype=np.int8))

    with pytest.raises(ValueError, match="count_once"):
        solving.tabu_search.solve(instance, starts=starts)


def test_tabu_search_still_finds_optimum_when_all_moves_become_tabu() -> None:
    """A run that hits an all-tabu row must keep searching afterwards.

    Requirement: encountering an iteration with no allowed move is normal
    and recoverable -- the run gives up that one move, not the search. On an
    instance small enough to solve exactly, it must still reach the optimum.

    This is the black-box counterpart of
    `test_tabu_search_never_lets_f_current_go_inf`: the same defect (the
    masking sentinel reaching persistent `f_current` state) seen through
    search quality rather than by spying on internals. Note that no
    assertion comparing a reported cost against its own bitstring can catch
    it -- a run carrying the sentinel can never beat `f_best`, so the best
    cost and bitstring stay mutually consistent and merely stop improving.
    Lost search progress is the only externally visible symptom.

    Two preconditions are load-bearing and neither is self-evident:

    - ``n <= tabu_tenure``, so a run can make every bit tabu before any
      tenure expires and an all-tabu row is actually reached.
    - `max_iter` well below ~500. A run carrying the sentinel is eventually
      rescued by an expiring tenure and does find the optimum, which would
      make this test pass for the wrong reason.

    `Q` was selected by search over random symmetric matrices -- only ~1 in
    120 makes the difference observable at this horizon -- so it is not
    interchangeable with an arbitrary matrix of the same size.
    """
    instance = Instance(
        np.asarray([
                [-0.9875382781028748, 0.628231406211853, -0.10774004459381104, 1.2844055891036987],
                [0.628231406211853, -0.45010146498680115, 0.5505266189575195, -0.4758329391479492],
                [-0.10774004459381104, 0.5505266189575195, 0.4487120509147644, -0.22096946835517883],  # noqa: E501
                [1.2844055891036987, -0.4758329391479492, -0.22096946835517883, -0.5388421416282654],  # noqa: E501
            ])
    )  # fmt: skip

    solution = solving.tabu_search.solve(
        instance,
        starts=Solution.zeros(instance.size),
        max_iter=100,
        tabu_tenure=7,
        max_no_improve=1000,
    )

    optimum = solving.brute_force.solve(instance)

    check.almost_equal(solution[0].cost, optimum[0].cost)

    print(f"\n{analysis.to_dataframe([optimum, solution], labels=['optimum', 'solution'])}")


def test_tabu_search_zero_time_limit_returns_start() -> None:
    instance = Instance(matrix=np.asarray([[-3.0, 1.0], [1.0, -3.0]]))
    starts = Solution.zeros(2)
    solution = solving.tabu_search.solve(instance, starts=starts, time_limit=0.0)
    check.equal(solution[0].string, "00")


def test_tabu_search_zero_max_iter_merges_duplicate_starts_and_sums_counts() -> None:
    """With no iteration, duplicate starts merge and their counts add up."""
    rows = bitstrings.from_strings(["000000", "111111", "000000"])
    starts = Solution(bitstrings=rows, counts=np.asarray([2, 3, 5], dtype=np.int64))

    solution = solving.tabu_search.solve(instance, starts=starts, max_iter=0)

    solution.check_consistency(instance=instance, raise_on_failure=True)
    check.equal(len(solution), 2)
    check.equal(solution.counts.sum().item(), 10)
    np.testing.assert_array_equal(starts.counts, np.asarray([2, 3, 5], dtype=np.int64), strict=True)
