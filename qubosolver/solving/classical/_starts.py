# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""Validation of the explicit starting points shared by the iterative solvers."""

from __future__ import annotations

import numpy as np

from qubosolver.types import Instance, Solution


def check_starts(instance: Instance, starts: Solution) -> Solution:
    """Validate explicit starting points for a search on `instance`.

    Args:
        instance: The QUBO instance the search runs on.
        starts: The starting points. Each start is searched once and its
            count weighs its result.

    Returns:
        `starts` itself.

    Raises:
        TypeError: If `starts` is not a [`Solution`][].
        ValueError: If `starts` bitstrings do not have length `instance.size`.
        ValueError: If `starts` does not have one count per start.
        ValueError: If `starts` counts are not non-negative integers.
    """
    if not isinstance(starts, Solution):
        msg = (
            f"starts must be a Solution, got {type(starts).__name__}: "
            "wrap bitstrings with Solution(bitstrings=...).count_once()."
        )
        raise TypeError(msg)

    if starts.num_variables != instance.size:
        msg = (
            f"starts has bitstrings of length {starts.num_variables}, "
            f"but instance.size is {instance.size}."
        )
        raise ValueError(msg)

    if starts.counts.size == 0 and len(starts) > 0:
        msg = "starts has no counts: call count_once() to count each start once."
        raise ValueError(msg)

    if starts.counts.size != len(starts):
        msg = f"starts has {len(starts)} bitstrings but {starts.counts.size} counts."
        raise ValueError(msg)

    if not np.issubdtype(starts.counts.dtype, np.integer):
        msg = f"starts counts must be integers, got dtype {starts.counts.dtype}."
        raise ValueError(msg)

    if np.any(starts.counts < 0):
        msg = "starts counts must be non-negative."
        raise ValueError(msg)

    return starts
