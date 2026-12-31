# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""Multi-dimensional scaling (MDS) of a QUBO, used as a warm start for BLaDE."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from qoolqit.embedding.algorithms.blade._helpers import normalized_best_dist
from scipy.sparse.csgraph import shortest_path
from sklearn.manifold import smacof

if TYPE_CHECKING:
    from numpy.typing import NDArray


def reduce_distances_by_shortest_paths(
    distances: NDArray[np.float64], *, infinite_only: bool = False
) -> NDArray[np.float64]:
    """Return shortest-path distances.

    Args:
        distances: A square symmetric array of pairwise distances.
        infinite_only: If True, only infinite distances are replaced.

    Returns:
        A square symmetric array of finite pairwise distances. Disconnected pairs
        are set to twice the largest finite distance.
    """
    processed = shortest_path(distances, directed=False)

    if infinite_only:
        finite = ~np.isinf(distances)
        processed[finite] = distances[finite]

    infinite = np.isinf(processed)
    processed[infinite] = 2 * processed[~infinite].max()

    return np.asarray(processed)


def embed_mds(
    matrix: NDArray[np.float64],
    max_iter: int = 3000,
    *,
    shortest_path_infinite_only: bool = False,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Compute 2D positions for a QUBO with multi-dimensional scaling.

    Args:
        matrix: A square symmetric QUBO matrix with non-negative off-diagonal terms.
        max_iter: Maximum number of SMACOF iterations.
        shortest_path_infinite_only: If True, shortest paths only replace the distances
            of zero interactions. If False, they replace every distance.
        rng: Random number generator drawing the SMACOF starts. Defaults to a new,
            unseeded generator.

    Returns:
        An array of shape ``(n, 2)`` with the position of each variable.
    """
    # The diagonal is irrelevant here, and a negative one would emit NaN warnings.
    matrix = matrix.copy()
    np.fill_diagonal(matrix, 0)
    distances = normalized_best_dist(matrix, format="sym")
    distances = reduce_distances_by_shortest_paths(
        distances, infinite_only=shortest_path_infinite_only
    )
    rng = np.random.default_rng(rng)
    # smacof takes a legacy `RandomState`: this one draws from the stream of `rng`.
    random_state = np.random.RandomState(rng.bit_generator)
    coords, _ = smacof(
        distances,
        n_components=2,
        n_init=4,
        max_iter=max_iter,
        eps=1e-9,
        random_state=random_state,
    )
    return np.asarray(coords)
