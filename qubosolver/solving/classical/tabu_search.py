# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""Tabu Search solver for QUBO problems.

A single-neighborhood tabu search that
explores bit-flip moves in parallel across multiple starting points.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from qubosolver.types import Instance, Solution
from qubosolver.utils._costs import _flip_deltas

logger = logging.getLogger(__name__)


# How often the incremental QX/f_current tracking is refreshed by an exact
# recompute. Bounds the rounding drift accumulated by the incremental update
# without materially adding to the per-iteration cost.
_REFRESH_EVERY = 128


def _resolve_starts(
    instance: Instance,
    starts: Solution | int,
    rng: np.random.Generator | None,
) -> Solution:
    """Return the starting points of a tabu search on `instance`.

    Args:
        instance: The QUBO instance the search runs on.
        starts: Either a [`Solution`][] whose bitstrings are the starting
            points, or an ``int`` giving the number of uniformly random
            starts to draw with `rng`.
        rng: NumPy random number generator drawing the random starts.
            Ignored, with a warning, when `starts` is a [`Solution`][].

    Returns:
        `starts` itself when it is a [`Solution`][], else the random starts.

    Raises:
        ValueError: If `starts` bitstrings do not have length `instance.size`.
        ValueError: If `starts` is a non-empty [`Solution`][] without counts.
    """
    if isinstance(starts, int):
        return Solution.random(instance.size, starts, rng=rng)

    if rng is not None:
        logger.warning("tabu_search: rng is ignored when starts are given explicitly.")

    if not starts:
        return starts

    if starts.num_variables != instance.size:
        msg = (
            f"starts has bitstrings of length {starts.num_variables}, "
            f"but instance.size is {instance.size}."
        )
        raise ValueError(msg)

    if starts.counts.size != len(starts):
        msg = "starts has no counts: call count_once() to count each start once."
        raise ValueError(msg)

    return starts


def solve(  # noqa: PLR0913
    instance: Instance,
    *,
    starts: Solution | int = 1,
    max_iter: int = 100,
    tabu_tenure: int = 7,
    max_no_improve: int = 20,
    time_limit: float = float("inf"),
    rng: np.random.Generator | None = None,
) -> Solution:
    """Perform Tabu Search on a QUBO instance to find low-cost bitstrings.

    Runs one independent search per row of `starts`, each exploring
    single-bit-flip neighbors from its own starting point.  A tabu list
    prevents revisiting recently flipped bits; aspiration overrides the tabu
    restriction whenever a move yields a new global best.  All independent
    runs share the same stopping criteria and are deduplicated before being
    returned.

    Args:
        instance: The QUBO instance providing the cost matrix.
        starts: Either a [`Solution`][] whose bitstrings are the starting
            points, one independent run per row, or an ``int`` giving the
            number of uniformly random starts to generate with `rng`. Each
            start weighs its result by its count; its costs are ignored.
        max_iter: Maximum number of search iterations.
        tabu_tenure: Number of iterations a bit-flip move stays tabu.
        max_no_improve: Maximum consecutive iterations without improvement
            before a run is considered stagnated.  Search stops early when
            **all** independent runs have stagnated.
        time_limit: Wall-clock time budget in seconds. Defaults to
            ``float('inf')`` (no limit).
        rng: NumPy random number generator drawing the random starts
            when `starts` is an ``int``.

    Returns:
        Deduplicated best bitstrings found across all runs, together with their objective
            values and occurrence counts, sorted by ascending cost.

    Raises:
        ValueError: If `starts` bitstrings do not have length `instance.size`.
        ValueError: If `starts` is a [`Solution`][] without counts.
    """
    starts = _resolve_starts(instance, starts, rng)
    if not starts:
        return Solution()

    if instance.size == 0:
        return Solution.zeros(0, count=int(starts.counts.sum()))

    Q = instance.matrix
    n = starts.num_variables
    n_bitstrings = len(starts)

    # Repeat x0 for each parallel run
    X = starts.bitstrings.astype(Q.dtype)
    QX = X @ Q
    f_current = (X * QX).sum(axis=1)
    x_best = X.copy()
    f_best = f_current.copy()

    # Tabu list per run and bit
    tabu_list = np.zeros((n_bitstrings, n), dtype=np.int64)
    iter_since_last_improve = np.zeros(n_bitstrings, dtype=np.int64)

    deadline = time.perf_counter() + time_limit
    rows = np.arange(n_bitstrings)
    cols = np.arange(n)
    diagonal = Q.diagonal()
    dE_buffer = np.empty_like(QX)

    for iteration in range(max_iter):
        if time.perf_counter() >= deadline:
            break

        # `f_current` and `QX` are accumulated incrementally below, so each
        # step adds a rounding error that leaves them a few ULPs off the true
        # x^T Q x. Recomputing them exactly every _REFRESH_EVERY iterations
        # keeps that error from growing unbounded, at the cost of one extra
        # matmul amortized over many iterations.
        if iteration % _REFRESH_EVERY == 0:
            QX = X @ Q
            f_current = (X * QX).sum(axis=1)

        # Tabu tenure counts down to 0 every iteration, regardless of whether
        # a move is made; a bit is tabu while its counter is still positive.
        tabu_list -= 1
        np.maximum(tabu_list, 0, out=tabu_list)

        # Delta of each candidate one-bit-flip move, for every run at once;
        # avoids recomputing the full x^T Q x per candidate.
        dE = _flip_deltas(Q, X, QX, diagonal=diagonal, out=dE_buffer)
        f_candidates = f_current[:, np.newaxis] + dE

        # Tabu and aspiration
        tabu_mask = tabu_list > 0
        aspiration_mask = f_candidates < f_best[:, np.newaxis]
        allowed = (~tabu_mask) | aspiration_mask

        # Mask out disallowed moves
        f_masked = np.where(allowed, f_candidates, np.inf)

        # Pick best move per run
        best_moves = np.argmin(f_masked, axis=1)
        move_mask = cols[np.newaxis, :] == best_moves[:, np.newaxis]

        # Apply the best move
        xi = X[rows, best_moves]
        step = 1.0 - 2.0 * xi
        X[rows, best_moves] = xi + step
        QX += step[:, np.newaxis] * Q[best_moves, :]
        # Read the new cost from `f_candidates`, not from the tabu-masked
        # `f_masked`: when every move of a run is disallowed, `f_masked` is
        # all-`inf` for that row and its minimum is the `inf` sentinel, not a
        # real cost. `f_current` is persistent state, so assigning that
        # sentinel here would make every later `f_current + dE` `inf` too --
        # including at allowed positions -- which also disables aspiration
        # (`inf < f_best` is never true) and stops the run searching.
        f_current = f_candidates[rows, best_moves]
        tabu_list[move_mask] = tabu_tenure

        # Update best solutions
        improved = f_current < f_best
        x_best[improved] = X[improved]
        f_best[improved] = f_current[improved]
        iter_since_last_improve += 1
        iter_since_last_improve[improved] = 0

        # Early stop if all stagnated
        if np.all(iter_since_last_improve >= max_no_improve):
            break

    # `f_best` was accumulated incrementally, drifting from the true x^T Q x
    # by up to _REFRESH_EVERY steps of rounding error. `deduplicate` picks the
    # row to keep per bitstring based on that drifted cost, so skip its own
    # recompute (`update=False`) and instead recompute exactly via `update`
    # right after.
    solution = Solution(
        bitstrings=np.asarray(x_best, dtype=np.int8),
        costs=f_best,
        counts=starts.counts,
    )
    return solution.deduplicate(update=False).update(instance)
