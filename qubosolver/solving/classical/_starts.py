# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""Validation of the explicit starting points shared by the iterative solvers."""

from __future__ import annotations

import numpy as np

from qubosolver.types import Instance, Solution, bitstrings


def check_starts(instance: Instance, starts: Solution) -> Solution:
    """Validate explicit starting points for a search on `instance`.

    Args:
        instance: The QUBO instance the search runs on.
        starts: The starting points. Each start is searched once and its
            count weighs its result.

    Returns:
        `starts` itself.

    Raises:
        TypeError: If `starts` is not a [`Solution`][], or its counts are not
            a NumPy array.
        ValueError: If `starts` bitstrings are not a 2-D ``int8`` array of 0s
            and 1s of length `instance.size`.
        ValueError: If `starts` does not have one count per start.
        ValueError: If `starts` counts are not non-negative integers.
    """
    if not isinstance(starts, Solution):
        msg = (
            f"starts must be a Solution, got {type(starts).__name__}: "
            "wrap bitstrings with Solution(bitstrings=...).count_once()."
        )
        raise TypeError(msg)

    problems = bitstrings._problems(starts.bitstrings, num_bits=instance.size)
    if problems:
        msg = "Invalid starts: " + " ".join(problems)
        raise ValueError(msg)

    if not isinstance(starts.counts, np.ndarray):  # noqa: TID251 (runtime check)
        msg = f"starts counts must be a NumPy array, got {type(starts.counts).__name__}."
        raise TypeError(msg)

    if starts.counts.size == 0 and len(starts) > 0:
        msg = "starts has no counts: call count_once() to count each start once."
        raise ValueError(msg)

    if starts.counts.shape != (len(starts),):
        msg = f"starts has {len(starts)} bitstrings but counts of shape {starts.counts.shape}."
        raise ValueError(msg)

    if not np.issubdtype(starts.counts.dtype, np.integer):
        msg = f"starts counts must be integers, got dtype {starts.counts.dtype}."
        raise ValueError(msg)

    if np.any(starts.counts < 0):
        msg = "starts counts must be non-negative."
        raise ValueError(msg)

    return starts
