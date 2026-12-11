# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

r"""Simulated Annealing solver for QUBO problems.

Implements a bit-flip annealer that minimizes the quadratic objective
$E(x) = x^T Q x$ over binary vectors $x \\in \\{0,1\\}^n$, run independently from
each of a batch of starting points and merged into a single solution.
"""

from __future__ import annotations

import heapq
import logging
import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, overload

import numpy as np

from qubosolver import Instance, Solution, numpy_rng
from qubosolver.solving.classical._starts import check_starts
from qubosolver.utils._costs import _flip_deltas, batched_quadratic_cost

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclass
class _Data:
    energy: float = float("inf")
    count: int = 0


def _to_key(bits: NDArray[np.int8]) -> bytes:
    return bits.tobytes()


def _from_key(key: bytes) -> NDArray[np.int8]:
    # Bitstring is always int8, so this round-trips exactly through
    # the same bytes produced by _to_key.
    return np.frombuffer(key, dtype=np.int8)


def _item_energy(item: tuple[bytes, _Data]) -> float:
    return item[1].energy


def _shrink(visited_solutions: dict[bytes, _Data], *, top_k: int) -> None:
    # Mutates visited_solutions in place (no return value) so callers keep
    # their reference valid instead of having to reassign it.
    kept = heapq.nsmallest(top_k, visited_solutions.items(), key=_item_energy)
    visited_solutions.clear()
    visited_solutions.update(kept)


@dataclass
class _Config:
    """The annealing parameters of [`solve`][], validated on construction.

    Attributes:
        top_k: See [`solve`][].
        max_iter: See [`solve`][].
        initial_temp: See [`solve`][].
        final_temp: See [`solve`][].
        cooling_rate: See [`solve`][].
        time_limit: See [`solve`][].
        stats: See [`solve`][].
        alpha: Geometric cooling factor applied at each step: `cooling_rate`
            when given, otherwise derived so that the temperature goes from
            `initial_temp` to `final_temp` in `max_iter` steps.

    Raises:
        ValueError: If ``top_k < 1``.
        ValueError: If ``max_iter < 0``.
        ValueError: If `initial_temp` is not ``> 0`` (including NaN).
        ValueError: If `cooling_rate` is ``None`` and `final_temp` is not
            ``> 0`` (including NaN), or ``final_temp > initial_temp``.
        ValueError: If `cooling_rate` is provided but not in ``(0, 1)``.
        ValueError: If `stats` is not ``"per_run"`` or ``"full"``.
    """

    top_k: int
    max_iter: int
    initial_temp: float
    final_temp: float
    cooling_rate: float | None
    time_limit: float
    stats: Literal["per_run", "full"]
    alpha: float = field(init=False)

    def __post_init__(self) -> None:  # noqa: C901 (flat list of independent checks)
        if self.top_k <= 0:
            msg = "top_k must be >= 1."
            raise ValueError(msg)
        if self.max_iter < 0:
            msg = "max_iter must be >= 0."
            raise ValueError(msg)
        # Written as `not x > 0` so that NaN fails too.
        if not self.initial_temp > 0:
            msg = "initial_temp must be > 0."
            raise ValueError(msg)
        if self.cooling_rate is None and not self.final_temp > 0:
            msg = "final_temp must be > 0 when cooling_rate is None."
            raise ValueError(msg)
        if self.cooling_rate is None and self.final_temp > self.initial_temp:
            msg = "final_temp must be <= initial_temp when cooling_rate is None."
            raise ValueError(msg)
        if self.cooling_rate is not None and not (0.0 < self.cooling_rate < 1.0):
            msg = "cooling_rate (alpha) must be in (0, 1)."
            raise ValueError(msg)
        if self.stats not in ("per_run", "full"):
            msg = f"stats must be 'per_run' or 'full', got {self.stats!r}."
            raise ValueError(msg)
        if self.stats == "per_run" and self.top_k > 1:
            logger.info(
                "stats='per_run' with top_k=%s: per-run counts are set to 1, but merging "
                "sums them across runs, so merged counts are not simply 1 per run.",
                self.top_k,
            )

        if self.max_iter <= 1:
            self.alpha = 1.0
        elif self.cooling_rate is not None:
            self.alpha = self.cooling_rate
        else:
            ratio = self.final_temp / self.initial_temp
            self.alpha = float(ratio ** (1.0 / (self.max_iter - 1)))


# How often the vectorized runner recomputes `energy` and `QX` exactly instead
# of accumulating them incrementally. Small enough that rounding error stays
# well below the tolerance of `Solution.check_consistency`, large enough that
# the extra matmul stays negligible against the per-iteration cost.
_REFRESH_EVERY = 128


@overload
def solve(
    instance: Instance,
    *,
    starts: Solution | int = 1,
    merge: Literal[True] = True,
    top_k: int = 1,
    max_iter: int = 1000,
    initial_temp: float = 5.0,
    final_temp: float = 1e-3,
    cooling_rate: float | None = None,
    time_limit: float = float("inf"),
    rng: np.random.Generator | None = None,
    stats: Literal["per_run", "full"] = "per_run",
    vectorized: bool = True,
) -> Solution: ...


@overload
def solve(
    instance: Instance,
    *,
    starts: Solution | int = 1,
    merge: Literal[False],
    top_k: int = 1,
    max_iter: int = 1000,
    initial_temp: float = 5.0,
    final_temp: float = 1e-3,
    cooling_rate: float | None = None,
    time_limit: float = float("inf"),
    rng: np.random.Generator | None = None,
    stats: Literal["per_run", "full"] = "per_run",
    vectorized: bool = True,
) -> list[Solution]: ...


def solve(  # noqa: PLR0913
    instance: Instance,
    *,
    starts: Solution | int = 1,
    merge: bool = True,
    top_k: int = 1,
    max_iter: int = 1000,
    initial_temp: float = 5.0,
    final_temp: float = 1e-3,
    cooling_rate: float | None = None,
    time_limit: float = float("inf"),
    rng: np.random.Generator | None = None,
    stats: Literal["per_run", "full"] = "per_run",
    vectorized: bool = True,
) -> Solution | list[Solution]:
    r"""Run Simulated Annealing on a QUBO instance from each of a batch of starting points.

    For each starting bitstring, at each of `max_iter` steps a random bit is
    proposed for flipping.  The flip is always accepted when it reduces the
    energy; otherwise it is accepted with probability $\\exp(-\\Delta E / T)$.

    Up to `top_k` unique lowest-energy bitstrings encountered during each run
    are retained, along with how many iterations were spent at each one
    (whether or not the proposed flip at that iteration was accepted). The
    runs are independent.  By default (``merge=True``) the per-start results
    are merged into a single [`Solution`][]. Pass ``merge=False`` to instead
    get back the unmerged, one-per-start list.

    Example:
        Running from explicit bitstrings requires wrapping them in a
        [`Solution`][] with counts:

        ```python
        starts = Solution(bitstrings=start_bitstrings).count_once()
        solution = solving.simulated_annealing.solve(instance, starts=starts)
        ```

        The defaults (``stats="per_run"``, ``merge=True``, ``top_k=1``)
        post-process the output of a sampler: each shot is refined to the
        minimum its bitstring falls into, and the counts of the result
        still sum to the number of shots:

        ```python
        refined = solving.simulated_annealing.solve(instance, starts=sampled)
        ```

        To count how many distinct starts converge to each minimum instead,
        give each start a count of ``1``:

        ```python
        starts = sampled.copy().count_once()
        basins = solving.simulated_annealing.solve(instance, starts=starts)
        ```

        To inspect where each run spent its iterations, use
        ``stats="full"`` with starts counted once. ``merge=False`` returns
        one [`Solution`][] per start, while ``merge=True`` sums the
        iterations over all the runs:

        ```python
        starts = sampled.copy().count_once()
        runs = solving.simulated_annealing.solve(instance, starts=starts, stats="full", merge=False)
        ```

    Args:
        instance: The QUBO instance to solve.  Its coefficient matrix is
            symmetrised internally as ``(Q + Qᵀ) / 2``.
        starts: Either a [`Solution`][] whose bitstrings are the starting
            points, one independent run per row, or an ``int`` giving the
            number of uniformly random starts to generate with `rng`. A start
            with count ``c`` stands for ``c`` runs: a single run is
            performed and its counts are multiplied by ``c``, as if all
            ``c`` runs ended the same way. Its costs are ignored.
        merge: When ``True`` (default), merge the per-start results into a
            single [`Solution`][]. When ``False``, return the unmerged list of one
            [`Solution`][] per starting point (same order as `starts`).
        top_k: Maximum number of unique best solutions to keep per run,
            ordered by ascending energy.
        max_iter: Number of bit-flip proposals to perform.
        initial_temp: Starting temperature $T_0$.  Higher values increase the
            probability of accepting uphill moves early in the search.
        final_temp: Target temperature $T_f$ at the end of the schedule, used
            to derive the cooling rate when `cooling_rate` is ``None``.
            Ignored when `cooling_rate` is provided explicitly.
        cooling_rate: Geometric cooling factor $\\alpha \\in (0, 1)$ such that
            $T \\leftarrow \\alpha T$ at each step.  When ``None`` (default),
            $\\alpha$ is derived automatically from `initial_temp`,
            `final_temp`, and `max_iter` so that the temperature reaches
            `final_temp` after `max_iter` steps.
        time_limit: Wall-clock budget in seconds.  The algorithm stops early
            when either `max_iter` steps or the time limit is reached,
            whichever comes first.  Defaults to ``float("inf")`` (no limit).
            With ``vectorized=True`` this is a single budget for the whole
            batch of starts, which all stop at the same iteration; with
            ``vectorized=False`` each start gets its own budget.
        rng: NumPy random number generator drawing the random starts when
            `starts` is an ``int``, and used for bit selection and
            acceptance sampling.  When ``None`` (default), a new generator is
            created; pass an explicit generator for reproducibility across
            calls.  Note that `vectorized` changes the order in which draws
            are consumed, so a given seed produces the same result only for a
            fixed value of `vectorized`.
        stats: What the counts of each run measure, before they are
            multiplied by the count ``c`` of its start. When ``"per_run"``
            (default), each retained bitstring counts once, so merged
            counts tell how many runs retained each bitstring. When
            ``"full"``, they count the iterations spent at each bitstring,
            so weighted starts give iterations times ``c``, which can be
            surprising: count the starts once instead (see the examples,
            [`count_once`][Solution.count_once] works in-place).
        vectorized: When ``True`` (default), step every start forward together
            so each iteration costs a handful of batched array operations
            regardless of how many starts there are -- markedly faster for
            large batches. When ``False``, anneal the starts one at a time;
            this is the reference implementation, kept for comparison. The two
            run the same algorithm but differ in `time_limit` scope and in RNG
            draw order (see `time_limit` and `rng`).

    Returns:
        When ``merge=True``, a single [`Solution`][] merging every start's
            results.  When ``merge=False``, one [`Solution`][] per starting
            point (same order as `starts`).  Either way, each [`Solution`][]
            contains up to `top_k` unique bitstrings sorted by ascending energy,
            with their costs and counts (see `stats`).

    Raises:
        ValueError: If ``top_k < 1``.
        ValueError: If ``max_iter < 0``.
        ValueError: If `initial_temp` is not ``> 0`` (including NaN).
        ValueError: If ``cooling_rate`` is ``None`` and `final_temp` is not
            ``> 0`` (including NaN), or ``final_temp > initial_temp``.
        ValueError: If ``cooling_rate`` is provided but not in ``(0, 1)``.
        ValueError: If `stats` is not ``"per_run"`` or ``"full"``.
        TypeError: If `starts` has any other type.
        ValueError: If `starts` is a negative ``int``.
        ValueError: If `starts` bitstrings are not a 2-D ``int8`` array of 0s
            and 1s of length `instance.size`.
        ValueError: If `starts` does not have one non-negative integer count per start.
    """
    config = _Config(
        top_k=top_k,
        max_iter=max_iter,
        initial_temp=initial_temp,
        final_temp=final_temp,
        cooling_rate=cooling_rate,
        time_limit=time_limit,
        stats=stats,
    )
    if rng is None:
        rng = numpy_rng()

    if isinstance(starts, int | np.integer):
        starts = Solution.random(instance.size, int(starts), rng=rng)
    else:
        starts = check_starts(instance, starts)
    if not starts:
        return starts.copy() if merge else []

    if instance.size == 0:
        if merge:
            return Solution.zeros(0, count=int(starts.counts.sum()))
        return [Solution.zeros(0, count=int(count)) for count in starts.counts]

    runner = _run_vectorized if vectorized else _run_sequential
    solutions = runner(instance, starts.bitstrings, config=config, rng=rng)

    for run_solution, count in zip(solutions, starts.counts, strict=True):
        run_solution.counts = run_solution.counts * count

    if merge:
        return Solution.concat(solutions).deduplicate()

    return solutions


def _run_sequential(
    instance: Instance,
    starts: NDArray[np.int8],
    *,
    config: _Config,
    rng: np.random.Generator,
) -> list[Solution]:
    """Anneal each start in turn, one scalar bit-flip proposal at a time.

    The original, run-at-a-time implementation, kept as the reference
    behaviour that [`_run_vectorized`][] is checked against. It is
    `O(len(starts) * max_iter)` in Python-level numpy calls, so prefer the
    vectorized path for large batches.

    Unlike the vectorized path, `time_limit` here is consumed per run: each
    start gets its own fresh deadline.

    Args:
        instance: The QUBO instance to solve; its coefficient matrix must
            already be symmetric.
        starts: Batch of initial bitstrings of shape ``(k, n)``.
        config: The annealing parameters. `time_limit` is a wall-clock
            budget in seconds, per run.
        rng: Generator used for bit selection and acceptance sampling.

    Returns:
        One [`Solution`][] per row of `starts`, in the same order, each
            sorted by ascending cost.
    """
    Q = instance.matrix
    n = Q.shape[0]
    solutions: list[Solution] = []

    for b in starts:
        bits: NDArray[np.int8] = b.astype(np.int8)  # int8, so `_to_key` gives 1 byte per bit

        Qx = Q @ bits.astype(Q.dtype)
        energy = float(bits.astype(Q.dtype).dot(Qx))

        temperature: float = config.initial_temp

        visited_solutions: dict[bytes, _Data] = {}
        visited_solutions[_to_key(bits)] = _Data(energy, 1)

        deadline = time.perf_counter() + config.time_limit
        visits = 1

        for _ in range(config.max_iter):
            if time.perf_counter() >= deadline:
                break

            # See the matching comment in `_run_vectorized`: `energy` and `Qx`
            # are accumulated incrementally, so periodically recomputing them
            # exactly from `bits` keeps rounding error from growing unbounded.
            if visits % _REFRESH_EVERY == 0:
                Qx = Q @ bits.astype(Q.dtype)
                energy = float(bits.astype(Q.dtype).dot(Qx))

            i = int(rng.integers(0, n))
            xi = int(bits[i])

            # ΔE = (1 - 2xi) * (Q_ii + 2*(Qx_i - Q_ii*xi))
            Qii = float(Q[i, i])
            Qx_i = float(Qx[i])
            dE = (1 - 2 * xi) * (Qii + 2.0 * (Qx_i - Qii * xi))

            accept = (dE <= 0.0) or (rng.random() < math.exp(-dE / temperature))
            if accept:
                new_xi = 1 - xi
                diff = float(new_xi - xi)
                bits[i] = new_xi
                energy += dE
                Qx += diff * Q[:, i]

            key = _to_key(bits)
            sol = visited_solutions.setdefault(key, _Data(energy, 0))
            sol.count += 1
            visits += 1

            # Most inserts are one-off bitstrings that will never make the
            # top_k cut, so the dict keeps growing between shrinks regardless
            # of top_k. The "+100" gives it room to grow before paying for a
            # shrink; "2 *" just keeps that room proportional once top_k is
            # itself large (e.g. top_k=1000).
            limit = max(2 * config.top_k, config.top_k + 100)
            if len(visited_solutions) >= limit:
                _shrink(visited_solutions, top_k=config.top_k)

            temperature *= config.alpha
            temperature = max(temperature, 1e-12)

        _shrink(visited_solutions, top_k=config.top_k)

        counts = np.asarray([s.count for s in visited_solutions.values()], dtype=np.int64)
        if config.stats == "per_run":
            counts[:] = 1

        unique_bits = np.stack([_from_key(key) for key in visited_solutions])
        solution = Solution(
            bitstrings=np.asarray(unique_bits, dtype=np.int8),
            costs=np.asarray([s.energy for s in visited_solutions.values()], dtype=np.float64),
            counts=counts,
        )

        # `costs` was accumulated incrementally, drifting from the true x^T Q x
        # by up to _REFRESH_EVERY steps of rounding error; recompute it exactly
        # now that the hot loop is done.
        solutions.append(solution.update(instance))

    return solutions


def _run_vectorized(
    instance: Instance,
    starts: NDArray[np.int8],
    *,
    config: _Config,
    rng: np.random.Generator,
) -> list[Solution]:
    """Anneal every start simultaneously, one batched bit-flip proposal per step.

    All runs are stepped forward together: each iteration proposes one flip per
    run, evaluates every candidate delta in a single matmul, and accepts or
    rejects per run via a boolean mask. The number of Python-level numpy calls
    is therefore proportional to `max_iter` alone rather than to
    ``len(starts) * max_iter``, so the cost is nearly flat in the number of
    starts. The runs remain statistically independent -- only their bookkeeping
    is shared.

    Two differences from [`_run_sequential`][] follow from batching:

    - `time_limit` is a single budget for the whole batch, checked once per
      iteration, so all runs stop at the same iteration.
    - Random draws are batched across runs, so a given seed does not reproduce
      the sequential path's draw order.

    Args:
        instance: See [`_run_sequential`][].
        starts: See [`_run_sequential`][].
        config: The annealing parameters. `time_limit` is a wall-clock
            budget in seconds, for the whole batch.
        rng: See [`_run_sequential`][].

    Returns:
        One [`Solution`][] per row of `starts`, in the same order, each
            sorted by ascending cost.
    """
    Q = instance.matrix
    n = Q.shape[0]
    n_runs = starts.shape[0]

    X = starts.astype(Q.dtype)
    QX = X @ Q
    energy = batched_quadratic_cost(X, Q)
    diagonal = Q.diagonal()
    dE_buffer = np.empty_like(QX)

    # Preallocated for the worst case (every iteration runs) and sliced down to
    # however many actually did; each iteration writes the post-move state of
    # every run at index `visits`, with index 0 holding the starting state.
    visited_bits = np.empty((config.max_iter + 1, n_runs, n), dtype=np.int8)
    visited_energy = np.empty((config.max_iter + 1, n_runs), dtype=energy.dtype)
    visited_bits[0] = X.astype(np.int8)
    visited_energy[0] = energy

    temperature: float = config.initial_temp
    rows = np.arange(n_runs)
    deadline = time.perf_counter() + config.time_limit
    visits = 1

    for _ in range(config.max_iter):
        if time.perf_counter() >= deadline:
            break

        # `energy` and `QX` are accumulated incrementally, so each step adds a
        # rounding error that leaves the reported costs a few ULPs off the true
        # x^T Q x. Recomputing them exactly every _REFRESH_EVERY steps keeps
        # that error from becoming visible, at the cost of one extra matmul
        # amortized over many iterations. `X` itself never needs this: each
        # accepted flip moves it by an exact +1/-1, so it stays exact with no
        # drift to correct.
        if visits % _REFRESH_EVERY == 0:
            QX = X @ Q
            energy = batched_quadratic_cost(X, Q)

        idx = rng.integers(0, n, n_runs)
        dE = _flip_deltas(Q, X, QX, diagonal=diagonal, out=dE_buffer)[rows, idx]

        # Clamping the exponent at 0 only affects runs already accepted by
        # `dE <= 0`, and avoids overflow warnings for large negative `dE`.
        accept = (dE <= 0.0) | (
            rng.random(n_runs, dtype=X.dtype) < np.exp(np.minimum(-dE / temperature, 0.0))
        )

        # Flipping x -> 1 - x moves the bit by +1 or -1; zeroing that step on
        # the rejected runs leaves them untouched without branching per run.
        xi = X[rows, idx]
        step = (1.0 - 2.0 * xi) * accept.astype(X.dtype)
        X[rows, idx] = xi + step
        energy = energy + np.abs(step) * dE
        QX = QX + step[:, np.newaxis] * Q[idx, :]

        visited_bits[visits] = X.astype(np.int8)
        visited_energy[visits] = energy
        visits += 1

        temperature *= config.alpha
        temperature = max(temperature, 1e-12)

    # (visits, n_runs, n) and (visits, n_runs): one entry per recorded state.
    visited_bits = visited_bits[:visits]
    visited_energy = visited_energy[:visits]

    solutions: list[Solution] = []
    for r in range(n_runs):
        # Every recorded state starts as its own candidate counting a single
        # visit; `deduplicate` then collapses repeats of the same bitstring,
        # summing those visits into its count and keeping its energy. Since it
        # leaves the result sorted by ascending cost, slicing reduces it to
        # the top_k lowest-energy ones. This loop runs once per run rather than
        # once per iteration, so it stays off the hot path.
        solution = Solution(
            bitstrings=np.asarray(visited_bits[:, r, :], dtype=np.int8),
            costs=visited_energy[:, r],
            counts=np.ones(visits, dtype=np.int64),
        )
        # `costs` was accumulated incrementally, drifting from the true x^T Q x
        # by up to _REFRESH_EVERY steps of rounding error. `deduplicate` picks
        # the row to keep per bitstring based on that drifted cost, so skip its
        # own recompute (`update=False`) and instead recompute exactly via
        # `update` right after, before slicing selects on it.
        solution = solution.deduplicate(update=False).update(instance)[: config.top_k]

        if config.stats == "per_run":
            solution.count_once()

        solutions.append(solution)

    return solutions
