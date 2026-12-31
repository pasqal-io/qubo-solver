# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

from __future__ import annotations

import random

import numpy as np
import pytest
import pytest_check as check

from qubosolver.utils import _random
from qubosolver.utils._random import temporary_global_seed


def draw_from_global_rngs() -> tuple[float, float]:
    return random.random(), np.random.rand()  # noqa: NPY002, S311 (tests the global RNGs, not cryptographic)


def test_temporary_global_seed_is_reproducible_and_restores_state() -> None:
    py_state = random.getstate()
    np_state = np.random.get_state()  # noqa: NPY002 (tests the global RNG)

    with temporary_global_seed(2):
        first = draw_from_global_rngs()
    with temporary_global_seed(2):
        second = draw_from_global_rngs()

    check.equal(first, second)
    check.equal(random.getstate(), py_state)
    np.testing.assert_equal(np.random.get_state(), np_state)  # noqa: NPY002 (tests the global RNG)


def test_temporary_global_seed_restores_state_on_error() -> None:
    py_state = random.getstate()
    np_state = np.random.get_state()  # noqa: NPY002 (tests the global RNG)

    msg = "failed"
    with pytest.raises(RuntimeError, match=msg), temporary_global_seed(2):
        raise RuntimeError(msg)

    check.equal(random.getstate(), py_state)
    np.testing.assert_equal(np.random.get_state(), np_state)  # noqa: NPY002 (tests the global RNG)


def test_temporary_global_seed_advances_the_generator() -> None:
    rng = np.random.default_rng(1565103897)
    with temporary_global_seed(rng):
        first = draw_from_global_rngs()
    with temporary_global_seed(rng):
        second = draw_from_global_rngs()
    rng = np.random.default_rng(1565103897)
    with temporary_global_seed(rng):
        replayed = draw_from_global_rngs()

    check.not_equal(first, second)
    check.equal(replayed, first)


def test_temporary_global_seed_works_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_random, "torch", None)
    with temporary_global_seed(2):
        first = draw_from_global_rngs()
    with temporary_global_seed(2):
        second = draw_from_global_rngs()
    check.equal(first, second)


def test_temporary_global_seed_restores_torch_state() -> None:
    torch = pytest.importorskip("torch")
    before = torch.get_rng_state()

    with temporary_global_seed(2):
        torch.rand(3)

    torch.testing.assert_close(torch.get_rng_state(), before)
