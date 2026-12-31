# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

from __future__ import annotations

import inspect
from typing import assert_type, get_overloads

import numpy as np
import pytest
import pytest_check as check

from qubosolver import Dataset, Instance, Solution, bitstring, solving
from qubosolver.solving.classical.simulated_annealing import (
    _Data,
    _from_key,
    _item_energy,
    _shrink,
    _to_key,
    solve,
)

instance_symmetric = Instance(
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

instance_small = Instance(
    np.asarray(
        [
            [1.0, 3.0, -1.0, 0.5],
            [3.0, -2.0, 1.0, 0.0],
            [-1.0, 1.0, 0.5, -1.5],
            [0.5, 0.0, -1.5, -1.0],
        ]
    )
)

instances = [instance_symmetric, instance_small]
instance_ids = ["6var", "4var"]

vectorized_params = [
    pytest.param(True, id="vectorized"),
    pytest.param(False, id="sequential"),
]

# The non-vectorized path does one Python-level numpy call per (start, iteration)
# pair, so its wall-clock cost scales with n_starts * max_iter regardless of
# instance size; skip it once that product gets large enough to slow the suite.
_MAX_SEQUENTIAL_WORK = 2000


def skip_if_sequential_too_slow(*, vectorized: bool, n_starts: int, max_iter: int) -> None:
    if not vectorized and n_starts * max_iter > _MAX_SEQUENTIAL_WORK:
        pytest.skip("n_starts * max_iter too large for the non-vectorized path")


def test_to_key_from_key_round_trip() -> None:
    """_from_key must reconstruct the exact bitstring given to _to_key."""
    bits = bitstring.from_string("10110")

    key = _to_key(bits)
    restored = _from_key(key)

    np.testing.assert_allclose(restored, bits, rtol=0, strict=True)


def test_to_key_distinguishes_different_bitstrings() -> None:
    """Different bitstrings must map to different keys."""
    a = _to_key(bitstring.from_string("100"))
    b = _to_key(bitstring.from_string("001"))

    check.not_equal(a, b)


def test_to_key_equal_for_equal_bitstrings() -> None:
    """Two tensors with the same values must map to the same key."""
    a = _to_key(bitstring.from_string("101"))
    b = _to_key(bitstring.from_string("101"))

    check.equal(a, b)


def test_item_energy_reads_data_energy() -> None:
    """_item_energy must extract the energy field of the (key, _Data) pair."""
    item = (b"\x00", _Data(energy=-3.5, count=2))

    check.equal(_item_energy(item), -3.5)


def test_shrink_keeps_top_k_lowest_energy() -> None:
    """_shrink must retain only the top_k lowest-energy entries."""
    visited_solutions = {
        b"a": _Data(energy=3.0, count=1),
        b"b": _Data(energy=1.0, count=1),
        b"c": _Data(energy=2.0, count=1),
        b"d": _Data(energy=0.5, count=1),
    }

    _shrink(visited_solutions, top_k=2)

    check.equal(set(visited_solutions.keys()), {b"d", b"b"})


def test_shrink_mutates_in_place() -> None:
    """_shrink must mutate the passed-in dict rather than returning a new one."""
    visited_solutions = {
        b"a": _Data(energy=3.0, count=1),
        b"b": _Data(energy=1.0, count=1),
    }
    original = visited_solutions

    _shrink(visited_solutions, top_k=1)

    check.is_(visited_solutions, original)
    check.equal(len(visited_solutions), 1)


def test_shrink_noop_when_already_within_top_k() -> None:
    """_shrink must not drop entries when the dict already fits within top_k."""
    visited_solutions = {
        b"a": _Data(energy=3.0, count=1),
        b"b": _Data(energy=1.0, count=1),
    }

    _shrink(visited_solutions, top_k=5)

    check.equal(set(visited_solutions.keys()), {b"a", b"b"})


@pytest.mark.parametrize("instance", instances, ids=instance_ids)
@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_costs_match_bitstrings(
    instance: Instance, *, vectorized: bool
) -> None:
    """Every reported cost must correspond to x^T Q x of its own bitstring."""
    skip_if_sequential_too_slow(vectorized=vectorized, n_starts=1, max_iter=3000)
    start = Solution.zeros(instance.size)
    rng = np.random.default_rng(0)

    solution = solving.simulated_annealing.solve(
        instance,
        starts=start,
        top_k=5,
        max_iter=3000,
        initial_temp=4.0,
        final_temp=0.05,
        rng=rng,
        vectorized=vectorized,
    )

    true_solution = solution.copy()._compute_costs(instance.matrix)

    np.testing.assert_allclose(solution.costs, true_solution.costs, strict=True)
    np.testing.assert_allclose(
        solution.costs, np.sort(solution.costs), atol=0.0, rtol=0.0, strict=True
    )


@pytest.mark.duration(6)
@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_energy_does_not_drift_on_large_batch(*, vectorized: bool) -> None:
    """On a large batch/instance, accumulated rounding error must not make costs drift.

    Reported costs must not drift from the true `x^T Q x`, for either path: both
    `_run_sequential` and `_run_vectorized` periodically recompute it exactly (see
    `_REFRESH_EVERY`), and recompute it once more from the final bitstrings before
    returning.
    """
    rng = np.random.default_rng(64548)
    dataset = Dataset.from_random(1, 100, rng=rng)
    instance, _ = dataset[0]
    starts = Solution.random(instance.size, 400, rng=rng)

    solution = solving.simulated_annealing.solve(
        instance, starts=starts, max_iter=1000, vectorized=vectorized, rng=rng
    )
    check.is_true(solution.check_consistency(instance=instance, raise_on_failure=False))


@pytest.mark.parametrize("instance", instances, ids=instance_ids)
@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_solution_is_internally_consistent(
    instance: Instance, *, vectorized: bool
) -> None:
    """The returned Solution must pass the full consistency check.

    Checks shapes, costs, sortedness, no duplicate bitstrings, non-negative integer counts,
    and probabilities matching normalised counts.
    """
    skip_if_sequential_too_slow(vectorized=vectorized, n_starts=1, max_iter=3000)
    start = Solution.zeros(instance.size)
    rng = np.random.default_rng(0)

    solution = solving.simulated_annealing.solve(
        instance,
        starts=start,
        top_k=5,
        max_iter=3000,
        initial_temp=4.0,
        final_temp=0.05,
        rng=rng,
        vectorized=vectorized,
    )

    check.is_true(solution.check_consistency(instance=instance, raise_on_failure=True))


@pytest.mark.parametrize("instance", instances, ids=instance_ids)
@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_counts_sum_to_visits(instance: Instance, *, vectorized: bool) -> None:
    """Counts must be strictly positive integers.

    Their total must be at least the number of returned bitstrings.
    """
    start = Solution.zeros(instance.size)
    rng = np.random.default_rng(0)

    solution = solving.simulated_annealing.solve(
        instance,
        starts=start,
        top_k=3,
        max_iter=500,
        initial_temp=4.0,
        final_temp=0.05,
        rng=rng,
        vectorized=vectorized,
    )

    check.is_true(np.all(solution.counts > 0).item())
    check.greater_equal(solution.counts.sum().item(), len(solution))


@pytest.mark.parametrize("instance", instances, ids=instance_ids)
@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_respects_top_k(instance: Instance, *, vectorized: bool) -> None:
    """The number of returned solutions never exceeds top_k."""
    start = Solution.zeros(instance.size)
    rng = np.random.default_rng(0)

    solution = solving.simulated_annealing.solve(
        instance,
        starts=start,
        top_k=2,
        max_iter=500,
        initial_temp=4.0,
        final_temp=0.05,
        rng=rng,
        vectorized=vectorized,
    )

    check.is_in(len(solution), [1, 2])


@pytest.mark.parametrize("instance", instances, ids=instance_ids)
@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_deterministic_with_seeded_rng(
    instance: Instance, *, vectorized: bool
) -> None:
    """Two runs with the same seed must produce identical solutions."""
    start = Solution.zeros(instance.size)

    solution_a = solving.simulated_annealing.solve(
        instance,
        starts=start,
        top_k=4,
        max_iter=500,
        initial_temp=4.0,
        final_temp=0.05,
        rng=np.random.default_rng(565111),
        vectorized=vectorized,
    )
    solution_b = solving.simulated_annealing.solve(
        instance,
        starts=start,
        top_k=4,
        max_iter=500,
        initial_temp=4.0,
        final_temp=0.05,
        rng=np.random.default_rng(565111),
        vectorized=vectorized,
    )

    np.testing.assert_allclose(solution_a.bitstrings, solution_b.bitstrings, rtol=0, strict=True)
    np.testing.assert_allclose(solution_a.costs, solution_b.costs, atol=0.0, rtol=0.0, strict=True)
    np.testing.assert_allclose(solution_a.counts, solution_b.counts, rtol=0, strict=True)
    np.testing.assert_allclose(
        solution_a.probabilities, solution_b.probabilities, atol=0.0, rtol=0.0, strict=True
    )


@pytest.mark.parametrize("instance", instances, ids=instance_ids)
@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_zero_max_iter_returns_start(
    instance: Instance, *, vectorized: bool
) -> None:
    """With max_iter=0, only the starting bitstring is returned."""
    start = Solution.zeros(instance.size)
    rng = np.random.default_rng(0)

    solution = solving.simulated_annealing.solve(
        instance,
        starts=start,
        top_k=5,
        max_iter=0,
        initial_temp=4.0,
        final_temp=0.05,
        rng=rng,
        vectorized=vectorized,
    )

    check.equal(len(solution), 1)
    check.equal(solution[0].string, start[0].string)
    check.equal(solution[0].count, 1)


@pytest.mark.parametrize("instance", instances, ids=instance_ids)
@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_zero_time_limit_returns_start(
    instance: Instance, *, vectorized: bool
) -> None:
    """An exhausted time budget stops the loop before any iteration runs."""
    start = Solution.zeros(instance.size)
    rng = np.random.default_rng(0)

    solution = solving.simulated_annealing.solve(
        instance,
        starts=start,
        top_k=5,
        max_iter=1000,
        initial_temp=4.0,
        final_temp=0.05,
        time_limit=0.0,
        rng=rng,
        vectorized=vectorized,
    )

    check.equal(len(solution), 1)
    check.equal(solution[0].string, start[0].string)


@pytest.mark.parametrize("instance", instances, ids=instance_ids)
@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_explicit_cooling_rate_used(
    instance: Instance, *, vectorized: bool
) -> None:
    """When cooling_rate is provided, final_temp is ignored.

    No error is raised even if final_temp is invalid (<= 0).
    """
    start = Solution.zeros(instance.size)
    rng = np.random.default_rng(0)

    solution = solving.simulated_annealing.solve(
        instance,
        starts=start,
        top_k=3,
        max_iter=200,
        initial_temp=4.0,
        final_temp=-1.0,
        cooling_rate=0.9,
        rng=rng,
        vectorized=vectorized,
    )

    check.is_true(solution.check_consistency(instance=instance, raise_on_failure=True))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"top_k": 0}, "top_k"),
        ({"top_k": -1}, "top_k"),
        ({"initial_temp": 0.0}, "initial_temp"),
        ({"initial_temp": -1.0}, "initial_temp"),
        ({"final_temp": 0.0}, "final_temp"),
        ({"final_temp": -1.0}, "final_temp"),
        ({"cooling_rate": 0.0}, "cooling_rate"),
        ({"cooling_rate": 1.0}, "cooling_rate"),
        ({"cooling_rate": -0.5}, "cooling_rate"),
        ({"cooling_rate": 1.5}, "cooling_rate"),
        ({"stats": "bogus"}, "stats"),
        ({"max_iter": -1}, "max_iter"),
        ({"initial_temp": float("nan")}, "initial_temp"),
        ({"final_temp": float("nan")}, "final_temp"),
        ({"initial_temp": 1.0, "final_temp": 2.0}, "final_temp"),
    ],
)
def test_simulated_annealing_raises_on_invalid_arguments(kwargs: dict, match: str) -> None:
    start = Solution.zeros(instance_symmetric.size)

    rng = np.random.default_rng(658)
    with pytest.raises(ValueError, match=match):
        solving.simulated_annealing.solve(instance_symmetric, starts=start, rng=rng, **kwargs)


def test_simulated_annealing_raises_on_starts_length_mismatch() -> None:
    """`starts` bitstrings shorter or longer than `instance.size` must raise, not crash."""
    short_start = Solution.zeros(instance_symmetric.size - 1)
    long_start = Solution.zeros(instance_symmetric.size + 1)

    with pytest.raises(ValueError, match=r"bitstrings must have \d+ bits"):
        solving.simulated_annealing.solve(instance_symmetric, starts=short_start)

    with pytest.raises(ValueError, match=r"bitstrings must have \d+ bits"):
        solving.simulated_annealing.solve(instance_symmetric, starts=long_start)


def test_simulated_annealing_raises_on_starts_without_counts() -> None:
    starts = Solution(bitstrings=np.zeros((2, instance_symmetric.size), dtype=np.int8))

    with pytest.raises(ValueError, match="count_once"):
        solving.simulated_annealing.solve(instance_symmetric, starts=starts)


@pytest.mark.parametrize("instance", instances, ids=instance_ids)
@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_merge_false_returns_one_solution_per_start(
    instance: Instance, *, vectorized: bool
) -> None:
    """With merge=False, one Solution must be returned per row of `start`.

    They are returned in the same order, none of them merged with the others.
    """
    start = Solution(bitstrings=np.zeros((3, instance.size), dtype=np.int8)).count_once()
    rng = np.random.default_rng(0)

    solutions = solving.simulated_annealing.solve(
        instance,
        starts=start,
        merge=False,
        top_k=2,
        max_iter=100,
        initial_temp=4.0,
        final_temp=0.05,
        rng=rng,
        vectorized=vectorized,
    )

    check.equal(len(solutions), 3)
    for solution in solutions:
        check.is_true(solution.check_consistency(instance=instance, raise_on_failure=True))


@pytest.mark.parametrize("instance", instances, ids=instance_ids)
@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_merge_true_matches_manual_concat_and_deduplicate(
    instance: Instance, *, vectorized: bool
) -> None:
    """merge=True (the default) must be equivalent to manually merging the per-start results.

    Equivalent to merging the merge=False per-start results via
    Solution.concat(...).deduplicate(), as documented on the function.
    """
    start = Solution.random(instance.size, 4, rng=np.random.default_rng(574))
    top_k = 3

    merged_solution = solving.simulated_annealing.solve(
        instance,
        starts=start,
        top_k=top_k,
        max_iter=200,
        initial_temp=4.0,
        final_temp=0.05,
        rng=np.random.default_rng(7874),
        vectorized=vectorized,
    )
    solutions = solving.simulated_annealing.solve(
        instance,
        starts=start,
        merge=False,
        top_k=top_k,
        max_iter=200,
        initial_temp=4.0,
        final_temp=0.05,
        rng=np.random.default_rng(7874),
        vectorized=vectorized,
    )
    manually_merged = Solution.concat(solutions).deduplicate()

    check.is_true(merged_solution.check_consistency(instance=instance, raise_on_failure=True))
    np.testing.assert_allclose(
        merged_solution.bitstrings, manually_merged.bitstrings, rtol=0, strict=True
    )
    np.testing.assert_allclose(
        merged_solution.costs, manually_merged.costs, atol=0.0, rtol=0.0, strict=True
    )
    np.testing.assert_allclose(merged_solution.counts, manually_merged.counts, rtol=0, strict=True)


@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_int_starts_generates_that_many_random_runs(
    *, vectorized: bool
) -> None:
    """Passing an int for `starts` must generate that many uniformly random bitstrings.

    They are generated from `rng`, giving the same result as pre-generating them with
    Solution.random from the same rng and passing them explicitly.
    """
    n_starts = 3

    rng_int = np.random.default_rng(5821)
    solution = solving.simulated_annealing.solve(
        instance_symmetric,
        starts=n_starts,
        merge=False,
        top_k=2,
        max_iter=50,
        rng=rng_int,
        vectorized=vectorized,
    )

    rng_explicit = np.random.default_rng(5821)
    expected_starts = Solution.random(instance_symmetric.size, n_starts, rng=rng_explicit)
    expected = solving.simulated_annealing.solve(
        instance_symmetric,
        starts=expected_starts,
        merge=False,
        top_k=2,
        max_iter=50,
        rng=rng_explicit,
        vectorized=vectorized,
    )

    check.equal(len(solution), n_starts)
    for actual, exp in zip(solution, expected, strict=True):
        np.testing.assert_allclose(actual.bitstrings, exp.bitstrings, rtol=0, strict=True)
        np.testing.assert_allclose(actual.costs, exp.costs, atol=0.0, rtol=0.0, strict=True)


@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_default_starts_is_one_random_start(*, vectorized: bool) -> None:
    """Omitting `starts` must default to a single uniformly random start.

    This produces exactly one run's worth of results.
    """
    solution = solving.simulated_annealing.solve(
        instance_symmetric,
        merge=False,
        top_k=1,
        max_iter=50,
        rng=np.random.default_rng(0),
        vectorized=vectorized,
    )

    check.equal(len(solution), 1)
    check.is_true(solution[0].check_consistency(instance=instance_symmetric, raise_on_failure=True))


def test_simulated_annealing_empty_start_merge_false_returns_empty_list() -> None:
    """An empty batch of starts must produce an empty list when merge=False.

    No runs are performed.
    """
    start = Solution.empty(instance_symmetric.size)

    solutions = solving.simulated_annealing.solve(
        instance_symmetric, starts=start, merge=False, rng=np.random.default_rng(0)
    )

    check.equal(solutions, [])


def test_simulated_annealing_empty_start_merge_true_returns_empty_solution() -> None:
    """An empty batch of starts must produce an empty Solution when merge=True (default).

    No runs are performed.
    """
    start = Solution.empty(instance_symmetric.size)

    rng = np.random.default_rng(0)
    solution = solving.simulated_annealing.solve(instance_symmetric, starts=start, rng=rng)

    check.is_false(solution)


def test_simulated_annealing_zero_variables_merge_false_keeps_start_counts() -> None:
    """On a zero-variable instance, each start gives one empty bitstring with its count."""
    starts = Solution(
        bitstrings=np.zeros((2, 0), dtype=np.int8), counts=np.asarray([2, 3], dtype=np.int64)
    )

    runs = solving.simulated_annealing.solve(Instance(), starts=starts, merge=False)

    check.equal(len(runs), 2)
    for run, count in zip(runs, (2, 3), strict=True):
        np.testing.assert_array_equal(run.bitstrings, np.zeros((1, 0), dtype=np.int8), strict=True)
        np.testing.assert_array_equal(run.counts, np.asarray([count], dtype=np.int64), strict=True)


@pytest.mark.parametrize("instance", instances, ids=instance_ids)
@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_stats_per_run_sets_single_run_counts_to_one(
    instance: Instance, *, vectorized: bool
) -> None:
    """With a single run (one start), stats='per_run' must set every count to 1.

    Every returned bitstring's count is set to 1, regardless of how many iterations were
    actually spent at it. With multiple runs merged together, counts are not
    uniformly 1 -- see
    test_simulated_annealing_stats_per_run_merged_counts_reflect_run_agreement.
    """
    start = Solution.zeros(instance.size)
    rng = np.random.default_rng(0)

    solution = solving.simulated_annealing.solve(
        instance,
        starts=start,
        top_k=3,
        max_iter=500,
        initial_temp=4.0,
        final_temp=0.05,
        rng=rng,
        stats="per_run",
        vectorized=vectorized,
    )
    expected_counts = np.zeros(len(solution), dtype=np.int64) + 1
    np.testing.assert_allclose(solution.counts, expected_counts, rtol=0, strict=True)


@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_stats_per_run_merged_counts_reflect_run_agreement(
    *,
    vectorized: bool,
) -> None:
    """With stats='per_run', top_k=1, and merge=True (default), each run contributes one count.

    Each run contributes a single bitstring with count 1; after merging, a bitstring's
    count is the number of runs that converged on it -- neither always 1 nor uniform
    across bitstrings.
    """
    skip_if_sequential_too_slow(vectorized=vectorized, n_starts=8, max_iter=300)
    start = Solution.random(instance_symmetric.size, 8, rng=np.random.default_rng(11))

    solution = solving.simulated_annealing.solve(
        instance_symmetric,
        starts=start,
        top_k=1,
        max_iter=300,
        initial_temp=4.0,
        final_temp=0.05,
        rng=np.random.default_rng(0),
        stats="per_run",
        vectorized=vectorized,
    )

    check.equal(solution.counts.sum().item(), 8)
    check.is_true(np.all(solution.counts >= 1).item())


@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_stats_per_run_top_k_one_merge_true_matches_manual_equivalent(
    *,
    vectorized: bool,
) -> None:
    """merge=True, top_k=1, stats='per_run' must be equivalent to a manual condensed run.

    Equivalent to running with merge=False, top_k>1, stats='full' (the default), then per
    start keeping only the best bitstring (solution[:1] -- each per-start Solution
    is already sorted by cost, so its first row is its best), concatenating
    with count_once() (each surviving bitstring counts as a single vote,
    matching stats='per_run'), and deduplicating.

    This also shows how to get the condensed, single-best-per-run result that
    most other optimization libraries return by default, while still running
    with stats='full' to keep the complete per-run results available if
    needed.
    """
    skip_if_sequential_too_slow(vectorized=vectorized, n_starts=8, max_iter=300)
    start = Solution.random(instance_symmetric.size, 8, rng=np.random.default_rng(1350))

    per_run_solution = solving.simulated_annealing.solve(
        instance_symmetric,
        starts=start,
        max_iter=300,
        initial_temp=4.0,
        final_temp=0.05,
        rng=np.random.default_rng(0),
        vectorized=vectorized,
    )

    solutions = solving.simulated_annealing.solve(
        instance_symmetric,
        starts=start,
        merge=False,
        top_k=3,
        max_iter=300,
        initial_temp=4.0,
        final_temp=0.05,
        rng=np.random.default_rng(0),
        stats="full",
        vectorized=vectorized,
    )
    best_per_run = [solution[:1] for solution in solutions]
    manually_equivalent = Solution.concat(best_per_run).count_once().deduplicate()

    np.testing.assert_allclose(
        per_run_solution.bitstrings, manually_equivalent.bitstrings, rtol=0, strict=True
    )
    np.testing.assert_allclose(
        per_run_solution.costs, manually_equivalent.costs, atol=0.0, rtol=0.0, strict=True
    )
    np.testing.assert_allclose(
        per_run_solution.counts, manually_equivalent.counts, rtol=0, strict=True
    )
    np.testing.assert_allclose(
        per_run_solution.probabilities,
        manually_equivalent.probabilities,
        atol=0.0,
        rtol=0.0,
        strict=True,
    )


@pytest.mark.parametrize("instance", instances, ids=instance_ids)
@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_stats_per_run_is_default(
    instance: Instance, *, vectorized: bool
) -> None:
    """Omitting stats must be equivalent to passing stats='per_run' explicitly."""
    start = Solution.zeros(instance.size)

    default_solution = solving.simulated_annealing.solve(
        instance,
        starts=start,
        top_k=3,
        max_iter=500,
        initial_temp=4.0,
        final_temp=0.05,
        rng=np.random.default_rng(23),
        vectorized=vectorized,
    )
    explicit_per_run_solution = solving.simulated_annealing.solve(
        instance,
        starts=start,
        top_k=3,
        max_iter=500,
        initial_temp=4.0,
        final_temp=0.05,
        rng=np.random.default_rng(23),
        stats="per_run",
        vectorized=vectorized,
    )

    np.testing.assert_allclose(
        default_solution.counts, explicit_per_run_solution.counts, rtol=0, strict=True
    )


def test_simulated_annealing_stats_per_run_top_k_above_one_logs_info(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """stats='per_run' with top_k > 1 must emit an info-level log about merged counts.

    The log notes that merged counts won't simply be 1 per run.
    """
    start = Solution.zeros(instance_symmetric.size)

    with caplog.at_level("INFO", logger="qubosolver.solving.classical.simulated_annealing"):
        solving.simulated_annealing.solve(
            instance_symmetric,
            starts=start,
            top_k=2,
            max_iter=50,
            initial_temp=4.0,
            final_temp=0.05,
            rng=np.random.default_rng(0),
            stats="per_run",
        )

    check.is_true(any("per_run" in record.message for record in caplog.records))


def test_simulated_annealing_stats_per_run_top_k_one_does_not_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """stats='per_run' with top_k=1 (the intended, unambiguous usage) must not log.

    It must not emit the top_k > 1 caveat log.
    """
    start = Solution.zeros(instance_symmetric.size)

    with caplog.at_level("INFO", logger="qubosolver.solving.classical.simulated_annealing"):
        solving.simulated_annealing.solve(
            instance_symmetric,
            starts=start,
            top_k=1,
            max_iter=50,
            initial_temp=4.0,
            final_temp=0.05,
            rng=np.random.default_rng(12),
            stats="per_run",
        )

    check.equal(caplog.records, [])


def test_simulated_annealing_overloads_match_implementation_signature() -> None:
    """Every @overload stub of simulated_annealing must match the real implementation exactly.

    Each stub must declare exactly the same parameters, with the same defaults, as the
    real implementation, so adding/removing/renaming a parameter -- or changing its
    default -- on only one of the three cannot silently drift from the others.

    `merge` is exempted from the default-value check: it intentionally has
    no default in the merge=False overload (it must be passed explicitly to
    select that overload), unlike the impl and the merge=True overload
    where it defaults to True.
    """
    impl_params = inspect.signature(solve).parameters
    overloads = get_overloads(solve)

    check.greater(len(overloads), 0)
    for overload_func in overloads:
        overload_params = inspect.signature(overload_func).parameters
        check.equal(overload_params.keys(), impl_params.keys())

        for name, impl_param in impl_params.items():
            if name == "merge":
                continue
            overload_param = overload_params[name]
            # rng's default is a single Generator built once at import time
            # and shared by every caller that omits it; comparing by identity
            # verifies all three signatures point at that same instance
            # rather than each constructing their own (which would silently
            # break the "one shared default rng" invariant).
            if name == "rng":
                check.is_(overload_param.default, impl_param.default)
            else:
                check.equal(overload_param.default, impl_param.default)


def test_simulated_annealing_overload_return_types_are_statically_correct() -> None:
    """Static-typing check (evaluated by mypy, not at runtime) on merge's return type.

    merge=True (default) must be inferred as Solution, and merge=False as list[Solution].
    This function's body never actually executes assertions at runtime --
    assert_type is a no-op there -- its only purpose is to be type-checked.
    """
    start = Solution.zeros(instance_symmetric.size)

    default_result = solving.simulated_annealing.solve(instance_symmetric, starts=start)
    assert_type(default_result, Solution)

    explicit_merge_result = solving.simulated_annealing.solve(
        instance_symmetric, starts=start, merge=True
    )
    assert_type(explicit_merge_result, Solution)

    unmerged_result = solving.simulated_annealing.solve(
        instance_symmetric, starts=start, merge=False
    )
    assert_type(unmerged_result, list[Solution])


@pytest.mark.parametrize("instance", instances, ids=instance_ids)
def test_simulated_annealing_full_stats_counts_iterations(instance: Instance) -> None:
    """With `stats="full"`, counts are the number of iterations spent at each bitstring."""
    solution = solving.simulated_annealing.solve(
        instance,
        starts=Solution.zeros(instance.size),
        max_iter=500,
        rng=np.random.default_rng(1916666555),
        stats="full",
        vectorized=False,
    )
    check.greater(solution.counts.sum().item(), 1)


@pytest.mark.parametrize("vectorized", vectorized_params)
def test_simulated_annealing_start_counts_scale_run_counts(*, vectorized: bool) -> None:
    """A start with count ``c`` must stand for ``c`` runs.

    The counts of its run are multiplied by ``c``.
    """
    start_counts = np.asarray([3, 1], dtype=np.int64)
    starts = Solution(
        bitstrings=np.zeros((2, instance_small.size), dtype=np.int8), counts=start_counts
    )

    solutions = solving.simulated_annealing.solve(
        instance_small,
        starts=starts,
        merge=False,
        top_k=1,
        max_iter=50,
        rng=np.random.default_rng(0),
        vectorized=vectorized,
    )
    merged = solving.simulated_annealing.solve(
        instance_small,
        starts=starts,
        top_k=1,
        max_iter=50,
        rng=np.random.default_rng(0),
        vectorized=vectorized,
    )

    run_counts = np.concatenate([solution.counts for solution in solutions])
    np.testing.assert_array_equal(run_counts, start_counts, strict=True)
    check.equal(merged.counts.sum().item(), 4)
