# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""BLaDE (Balanced Layout and Distance Embedding) adapter for QUBO instances.

This module is a thin wrapper around [`qoolqit.embedding.Blade`][] that
exposes a single [`embed`] entry point accepting an
[`Instance`][] and returning a [`qoolqit.Register`][] ready for use
in a quantum program.

BLaDE maps the QUBO coefficient matrix onto a 2-D (or higher-dimensional)
set of atom positions so that the physical interaction strengths
(∝ 1/‖rᵢ - rⱼ‖⁶) are as proportional to the QUBO edge weights as possible.
It does so by iteratively refining coordinates across multiple dimensional
reduction rounds.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Literal

import numpy as np
import qoolqit
from qoolqit.embedding import Blade, BladeConfig

from qubosolver.embedding._algorithms.mds import embed_mds
from qubosolver.transforms.negative_bitflip import _has_negative_offdiagonal
from qubosolver.utils._random import temporary_global_seed

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from qubosolver import Instance

logger = logging.getLogger(__name__)


def _constant_weight_relative_threshold(_: float) -> float:
    return 0.1


def _constant_regulation_cursor(_: float) -> float:
    return 0.5


@dataclass
class Config(BladeConfig):
    """[`qoolqit.embedding.BladeConfig`][] with defaults tuned for QUBOs.

    They were tuned on a benchmark of native QUBO instances, starting from an MDS of the
    QUBO: BLaDE explores the dimensions `(6, 5, 4, 3, 2, 2, 2)`, with a constant weight
    relative threshold of `0.1` and a constant regulation cursor of `0.5`.

    Unlike in qoolqit, `starting_positions` is an argument of [`embed`][], not of the config.

    Warning:
        `max_min_dist_ratio` is an advanced parameter: set it manually (or via
        the `device` constructor argument) with care, since a bad value can
        produce a register that the target device cannot realize.
    """

    dimensions: tuple[int, ...] = (6, 5, 4, 3, 2, 2, 2)
    compute_weight_relative_threshold: Callable[[float], float] = (
        _constant_weight_relative_threshold
    )
    compute_regulation_cursor: Callable[[float], float] = _constant_regulation_cursor
    # Hides the inherited field: it depends on the instance, so it is an argument of `embed`.
    starting_positions: None = field(default=None, init=False, repr=False)

    def __setattr__(self, name: str, value: object) -> None:
        """Reject `starting_positions`, which is an argument of `embed`."""
        if name == "starting_positions":
            msg = "`starting_positions` is not part of the config: pass it to `embed` instead."
            raise AttributeError(msg)
        super().__setattr__(name, value)

    def _to_qoolqit(self) -> BladeConfig:
        """Return the equivalent [`qoolqit.embedding.BladeConfig`][].

        `starting_positions` can be set on it, unlike on this config.
        """
        return BladeConfig(**{f.name: getattr(self, f.name) for f in fields(BladeConfig)})


def embed(
    instance: Instance,
    *,
    config: Config | None = None,
    starting_positions: NDArray[np.float64] | Literal["mds", "random"] = "mds",
    rng: np.random.Generator | None = None,
) -> qoolqit.Register:
    """Embed a QUBO instance using the BLaDE algorithm.

    Runs the BLaDE optimization on the QUBO coefficient matrix. Atom
    labels are assigned as integer indices (``0``, ``1``, …)
    matching the variable ordering of the QUBO matrix.

    Warning:
        A poorly chosen `config` can produce a register that is incompatible
        with a target device. See [`Config`][].

    Note:
        BLaDE only draws from NumPy's global RNG. It is seeded from `rng` during the embedding,
        then restored, so embeddings are not thread-safe.

    Args:
        instance: The QUBO instance to embed.
        config: BLaDE configuration controlling the optimization (number of
            steps per round, dimension sequence, maximum allowed ratio of
            radial to minimum distance, etc.).
        starting_positions: Where BLaDE starts from:

            - `"mds"` (default): a multi-dimensional scaling (MDS) of the QUBO.
            - `"random"`: random positions.
            - An array of positions, with one row per variable and at most
              `config.dimensions[0]` columns. Missing dimensions are filled with random values.
        rng: Random number generator controlling the MDS initialization and BLaDE. Each call
            advances it, so successive calls can give different registers. Defaults to a new,
            unseeded generator.

    Returns:
        A register mapping each atom label to its 2-D position, with atom positions
            determined by BLaDE.

    Raises:
        ValueError: If `starting_positions` is an unknown string.
        ValueError: If `instance` has no variables (``size == 0``), since a
            register must contain at least one qubit.
        ValueError: If the QUBO coefficient matrix has negative off-diagonal
            coefficients, since BLaDE cannot embed such instances.
        ValueError: If `instance` is diagonal with at least 2 variables: there is
            no coupling to reproduce, and its optimum should be read off the diagonal with
            [`trivial_solution_search.solve`][qubosolver.solving.classical.trivial_solution_search.solve].
    """
    if isinstance(starting_positions, str) and starting_positions not in ("mds", "random"):
        msg = f"Unknown starting positions {starting_positions!r}."
        raise ValueError(msg)

    config = config or Config()
    logger.debug("embed: instance size=%d, config=%r", instance.size, config)
    if not instance:
        msg = "Cannot embed an empty instance (size=0): nothing to place."
        raise ValueError(msg)

    if _has_negative_offdiagonal(instance.matrix):
        msg = "QUBOs with negative off-diagonal coefficients cannot be embedded."
        raise ValueError(msg)

    if instance.size == 1:
        # A single atom has no off-diagonal term to place it relative to,
        # so it is placed at the origin without running the algorithm.
        return qoolqit.Register.from_coordinates(np.zeros((1, 2)))

    if instance.is_diagonal():
        msg = (
            "Cannot embed a diagonal instance: there is no coupling to reproduce. Its optimum is "
            "read off the diagonal: use `solving.trivial_solution_search.solve`."
        )
        raise ValueError(msg)

    qubo = instance.matrix

    rng = np.random.default_rng(rng)
    blade_config = config._to_qoolqit()
    if not isinstance(starting_positions, str):
        blade_config.starting_positions = starting_positions
    elif starting_positions == "mds":
        blade_config.starting_positions = embed_mds(qubo, rng=rng)
    # Otherwise, "random": BLaDE draws the positions itself when they are not set.

    _blade = Blade(blade_config)
    with temporary_global_seed(rng, skip_torch=True):
        graph = _blade.embed(qubo)
    return qoolqit.Register.from_graph(graph)


def embed_for_device(
    instance: Instance,
    device: qoolqit.Device,
    *,
    starting_positions: NDArray[np.float64] | Literal["mds", "random"] = "mds",
    rng: np.random.Generator | None = None,
) -> qoolqit.Register:
    """Embed a QUBO instance using the BLaDE algorithm, sized for *device*.

    Convenience wrapper around `embed` that derives `Config.max_min_dist_ratio`
    from *device* via `Config`'s `device` constructor argument.

    Args:
        instance: The QUBO instance to embed.
        device: Target quantum device the resulting register must fit.
        starting_positions: Where BLaDE starts from, see [`embed`][].
        rng: Random number generator controlling the MDS initialization and BLaDE. Each call
            advances it, so successive calls can give different registers. Defaults to a new,
            unseeded generator.

    Returns:
        A register mapping each atom label to its 2-D position, with atom positions
            determined by BLaDE.

    To also tune device-independent parameters (e.g. `dimensions` or
    `steps_per_round`), pass them directly to `Config` alongside `device`:

    Example:
        ```python
        config = Config(device=device, steps_per_round=100)
        register = embed(instance, config=config)
        ```
    """
    logger.debug("embed_for_device: instance size=%d, device=%r", instance.size, device)
    config = Config(device=device)
    return embed(instance, config=config, starting_positions=starting_positions, rng=rng)
