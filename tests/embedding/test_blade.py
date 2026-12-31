# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
import pytest_check as check
import qoolqit

from qubosolver import Instance
from qubosolver.embedding import blade

if TYPE_CHECKING:
    from numpy.typing import NDArray


def test_empty_embedding() -> None:
    instance = Instance(np.zeros((0, 0)))
    with pytest.raises(ValueError, match="empty instance"):
        blade.embed(instance)


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_single_atom_embedding(value: float) -> None:
    instance = Instance(np.full((1, 1), value, dtype=np.float64))
    register = blade.embed(instance)
    check.equal(len(register), 1)


def test_single_atom_embedding_for_device() -> None:
    instance = Instance(np.asarray([[-1.0]]))
    register = blade.embed_for_device(instance, qoolqit.AnalogDeviceWithDMM())
    check.equal(len(register), 1)


def test_embed_rejects_diagonal_instance() -> None:
    instance = Instance(np.asarray(np.diag([-1.0, -2.0, -3.0]), dtype=np.float64))
    with pytest.raises(ValueError, match="trivial_solution_search"):
        blade.embed(instance)


def test_embed_for_device_rejects_diagonal_instance() -> None:
    instance = Instance(np.asarray(np.diag([-1.0, -2.0, -3.0]), dtype=np.float64))
    with pytest.raises(ValueError, match="trivial_solution_search"):
        blade.embed_for_device(instance, qoolqit.AnalogDeviceWithDMM())


def captured_starting_positions(
    monkeypatch: pytest.MonkeyPatch,
    instance: Instance,
    config: blade.Config,
    starting_positions: NDArray[np.float64] | Literal["mds", "random"] = "mds",
) -> NDArray[np.float64] | None:
    captured = {}
    real_blade = blade.Blade

    def fake_blade(config: blade.BladeConfig) -> blade.Blade:
        captured["config"] = config
        return real_blade(config)

    monkeypatch.setattr(blade, "Blade", fake_blade)
    blade.embed(instance, config=config, starting_positions=starting_positions)
    return captured["config"].starting_positions


INSTANCE = Instance(np.asarray([[1.0, 2.0, 3.0], [2.0, 1.0, 4.0], [3.0, 4.0, 1.0]]))


def test_starts_from_mds_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    positions = captured_starting_positions(monkeypatch, INSTANCE, blade.Config(steps_per_round=10))
    assert positions is not None
    check.equal(positions.shape, (3, 2))


def test_starts_from_random_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    config = blade.Config(steps_per_round=10)
    # BLaDE draws random positions when they are not set.
    check.is_none(captured_starting_positions(monkeypatch, INSTANCE, config, "random"))


def test_unknown_starting_positions_raise() -> None:
    with pytest.raises(ValueError, match="Unknown starting positions 'invalid'"):
        blade.embed(INSTANCE, starting_positions="invalid")  # type: ignore[arg-type]


def test_starts_from_explicit_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    starting_positions = np.arange(6.0).reshape(3, 2)
    config = blade.Config(steps_per_round=10)
    positions = captured_starting_positions(monkeypatch, INSTANCE, config, starting_positions)
    assert positions is not None
    np.testing.assert_array_equal(positions, starting_positions, strict=True)


def test_config_rejects_starting_positions() -> None:
    config = blade.Config()
    with pytest.raises(AttributeError, match="pass it to `embed`"):
        config.starting_positions = np.zeros((3, 2))  # type: ignore[assignment]
    with pytest.raises(TypeError, match="starting_positions"):
        blade.Config(starting_positions=np.zeros((3, 2)))  # type: ignore[call-arg]


def test_tuned_defaults() -> None:
    config = blade.Config()
    check.equal(config.dimensions, (6, 5, 4, 3, 2, 2, 2))
    for progress in (0.0, 0.5, 1.0):
        check.equal(config.compute_weight_relative_threshold(progress), 0.1)
        check.equal(config.compute_regulation_cursor(progress), 0.5)


def test_negative_off_diagonal_raises() -> None:
    instance = Instance(np.asarray([[1.0, -1.0], [-1.0, 1.0]]))
    with pytest.raises(ValueError, match="negative off-diagonal"):
        blade.embed(instance)


def test_embed_for_device_is_reproducible_with_rng() -> None:
    device = qoolqit.AnalogDeviceWithDMM()
    # The global RNG is not seeded: `rng` must control the MDS initialization too.
    first = blade.embed_for_device(INSTANCE, device, rng=np.random.default_rng(3636094891))
    second = blade.embed_for_device(INSTANCE, device, rng=np.random.default_rng(3636094891))
    np.testing.assert_equal(first.qubits, second.qubits)


def test_embed_for_device_advances_rng() -> None:
    rng = np.random.default_rng(4223685511)
    before = rng.bit_generator.state
    blade.embed_for_device(INSTANCE, qoolqit.AnalogDeviceWithDMM(), rng=rng)
    check.not_equal(rng.bit_generator.state, before)
