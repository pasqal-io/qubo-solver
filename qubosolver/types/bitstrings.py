# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""Batch bitstring utilities for QUBO solvers.

A batch of bitstrings is a 2-D ``int8`` array of shape
``(count, num_bits)``, where each row is an individual bitstring.
This module provides converters for creating and manipulating batches of bitstrings.

Typical usage:

    bs = bitstrings.from_strings(["1010", "0110", "1100"])
    ss = bitstrings.to_strings(bs)          # ["1010", "0110", "1100"]
    f  = bitstrings.round([[1.0, 0.0, 0.9999999]])  # from a MIP solver's output

See also [`qubosolver.bitstring`][qubosolver.bitstring] for single-bitstring operations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .random import numpy_rng

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


def from_strings(strings: Sequence[str]) -> NDArray[np.int8]:
    """Creates a 2-D bitstrings array from a sequence of '0'/'1' strings.

    Args:
        strings: A sequence of strings, each consisting of '0' and '1' characters.
            All strings must have the same length.

    Returns:
        A 2-D ``int8`` array of shape ``(len(strings), len(strings[0]))``, possibly empty.

    Raises:
        ValueError: If the strings have differing lengths.
    """
    if len(strings) == 0:
        return np.zeros((0, 0), dtype=np.int8)
    lengths = {len(s) for s in strings}
    if len(lengths) != 1:
        msg = f"All bitstrings must have the same length, got lengths: {sorted(lengths)}"
        raise ValueError(msg)
    return np.asarray([[int(c) for c in s] for s in strings], dtype=np.int8)


def round(  # noqa: A001 (public API, mirrors builtins.round)
    data: Any,  # noqa: ANN401 (array-like input forwarded to np.asarray)
    *,
    atol: float = 1e-6,
) -> NDArray[np.int8]:
    """Rounds near-integral float values to a 2-D bitstrings array.

    Args:
        data: Input data (numpy array, nested list, etc.) of floats, each
            within *atol* of 0 or 1. Nested sequences must not be ragged.
        atol: Maximum absolute distance from 0 or 1 tolerated before raising.

    Returns:
        A 2-D ``int8`` array of shape ``(count, num_bits)``.

    Raises:
        ValueError: If any value is further than *atol* from both 0 and 1, or if
            the input is a ragged nested sequence.
    """
    values = np.asarray(data, dtype=np.float64)
    bits = np.round(values)
    invalid = ((bits != 0) & (bits != 1)) | (np.abs(values - bits) > atol)
    if bool(invalid.any()):
        msg = (
            f"Expected values within {atol} of 0 or 1, got "
            f"{values[invalid].tolist()} in {values.tolist()}"
        )
        raise ValueError(msg)
    if bits.shape == (0,):
        # `np.asarray([])` is 1-D: keep empty bitstrings 2-D.
        bits = bits.reshape(0, 0)
    return bits.astype(np.int8)


def to_strings(bitstrings: NDArray[np.int8]) -> list[str]:
    """Converts a 2-D bitstrings array into a list of '0'/'1' strings.

    Args:
        bitstrings: A 2-D ``int8`` array of shape ``(n, m)`` containing 0s and 1s.

    Returns:
        A list of *n* strings, each of length *m*, representing each row of the array.
    """
    return ["".join(str(b) for b in row.tolist()) for row in bitstrings]


def rand(num_bits: int, count: int, *, rng: np.random.Generator | None = None) -> NDArray[np.int8]:
    """Creates a 2-D bitstrings array with independent uniformly random bits.

    Note:
        The argument order is reversed with respect to the array layout:
        `rand(num_bits, count)` returns an array of shape ``(count, num_bits)``.

    Args:
        num_bits: Number of bits in each bitstring (columns).
        count: Number of bitstrings (rows).
        rng: NumPy random number generator controlling the sampling.

    Returns:
        A 2-D ``int8`` array of shape ``(count, num_bits)`` containing 0s and 1s.
    """
    rng = rng or numpy_rng()
    return rng.integers(0, 2, (count, num_bits), dtype=np.int8)


# Number of invalid values listed by `_non_binary_problems`.
_MAX_SHOWN_VALUES = 5


def _non_binary_problems(array: NDArray[np.int8], name: str) -> list[str]:
    """Describe the entries of `array` that are neither 0 nor 1.

    Args:
        array: The array to check, of any shape.
        name: How to call `array` in the message.

    Returns:
        One message giving the number of invalid entries and the first few of
            them as ``{position: value}``, or an empty list if there are none.
            Positions are plain indices for a 1-D array, and index tuples otherwise.
    """
    is_binary = (array == 0) | (array == 1)
    if is_binary.all():
        return []
    positions = np.argwhere(~is_binary)
    entries = []
    # Show the first few only, so the message stays short for large arrays.
    for pos in positions[:_MAX_SHOWN_VALUES]:
        index = tuple(pos.tolist())
        key = index[0] if len(index) == 1 else index
        entries.append(f"{key}: {array[index]}")
    if len(positions) > _MAX_SHOWN_VALUES:
        entries.append("...")
    shown = ", ".join(entries)
    message = (
        f"{name} must contain only 0 and 1, got {len(positions)} invalid value(s) "
        f"{{position: value}}: {{{shown}}}."
    )
    return [message]


def _problems(
    bitstrings: NDArray[np.int8],
    *,
    num_bits: int | None = None,
    count: int | None = None,
    full: bool = True,
) -> list[str]:
    """List what makes `bitstrings` differ from a 2-D ``int8`` array of 0s and 1s.

    Runs every check and never raises: the caller decides whether to raise,
    log, or return ``False``.

    Example:
        ```python
        problems = bitstrings._problems(x, num_bits=instance.size)
        if problems:
            raise ValueError(" ".join(problems))
        ```

    Args:
        bitstrings: The array to check, one bitstring per row.
        num_bits: Expected number of bits per bitstring (columns), or ``None``
            to accept any.
        count: Expected number of bitstrings (rows), or ``None`` to accept any.
        full: When ``True`` (default), run every check. When ``False``, only
            run the constant-time checks (dtype and shape) and skip the 0/1
            check, which reads every entry.

    Returns:
        One message per failed check, empty if `bitstrings` is valid.
    """
    problems = []
    if bitstrings.dtype != np.int8:
        problems.append(f"bitstrings must have dtype int8, got {bitstrings.dtype}.")
    if bitstrings.ndim != 2:  # noqa: PLR2004 (a batch is 2-D)
        problems.append(f"bitstrings must be 2-D, got shape {bitstrings.shape}.")
    # The numbers of bits and of bitstrings are only meaningful for a 2-D array.
    else:
        actual_count, actual_num_bits = bitstrings.shape
        if count is not None and actual_count != count:
            problems.append(f"bitstrings must have {count} rows, got {actual_count}.")
        if num_bits is not None and actual_num_bits != num_bits:
            problems.append(f"bitstrings must have {num_bits} bits, got {actual_num_bits}.")
    if full:
        problems += _non_binary_problems(bitstrings, "bitstrings")
    return problems
