# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""Uniform random bitstring sampler for QUBO instances."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qubosolver.types import Instance, Solution

if TYPE_CHECKING:
    import numpy as np


def solve(
    instance: Instance,
    *,
    max_bitstrings: int = 1,
    rng: np.random.Generator | None = None,
) -> Solution:
    """Sample uniformly random bitstring solutions for a QUBO instance.

    Draws `max_bitstrings` independent binary vectors uniformly at random,
    deduplicates them (identical samples are merged and their draw count is
    accumulated in `counts`), evaluates the QUBO cost of each unique
    bitstring.

    Note:
        Because of deduplication, the returned solution may contain fewer than
        `max_bitstrings` bitstrings when the same random vector is drawn more
        than once.

    Args:
        instance: The QUBO instance whose coefficient matrix is used to
            evaluate bitstring costs.
        max_bitstrings: Number of random bitstrings to draw before
            deduplication.  The returned solution may contain fewer unique
            bitstrings.
        rng: NumPy random number generator controlling the sampling.

    Returns:
        A solution with unique bitstrings, their QUBO costs, draw counts, and probabilities.
    """
    solution = Solution.random(max_bitstrings, instance.size, rng=rng)
    return solution.count_once().update(instance).deduplicate()
