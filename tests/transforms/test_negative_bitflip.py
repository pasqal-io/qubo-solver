# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

from __future__ import annotations

import io
import itertools
from typing import Literal

import numpy as np
import pytest
import pytest_check as check

from qubosolver import Instance, bitstring, bitstrings, solving, transforms
from qubosolver.transforms.negative_bitflip import (
    _apply_bitflips,
    _bitflip_qubo,
    _compute_negative_weight_metrics,
    _has_negative_offdiagonal,
    _solve_bitflip,
    _transform_qubo_with_bitflips,
)
from qubosolver.utils._costs import quadratic_cost


def bipartisable_negative_qubo() -> tuple[Instance, Instance]:
    """QUBO where bit flips can remove all negative off-diagonal coefficients."""
    instance = Instance(
        np.asarray(
            [
                [0.0, -2.0, -1.0, 1.0],
                [-2.0, 0.0, 1.0, -1.0],
                [-1.0, 1.0, 0.0, -2.0],
                [1.0, -1.0, -2.0, 0.0],
            ]
        )
    )
    flipped_instance = Instance(
        np.asarray(
            [
                [-2.0, 2.0, 1.0, 1.0],
                [2.0, -6.0, 1.0, 1.0],
                [1.0, 1.0, -6.0, 2.0],
                [1.0, 1.0, 2.0, -2.0],
            ]
        )
    )
    return instance, flipped_instance


def non_bipartisable_negative_qubo() -> tuple[Instance, Instance]:
    """QUBO where bit flips reduce but do not remove all negative coefficients."""
    instance = Instance(
        np.asarray(
            [
                [0.0, -2.0, 1.0, 1.0],
                [-2.0, 0.0, -2.0, 1.0],
                [1.0, -2.0, 0.0, -2.0],
                [1.0, 1.0, -2.0, 0.0],
            ]
        )
    )
    flipped_instance = Instance(
        np.asarray(
            [
                [-2.0, 2.0, 1.0, -1.0],
                [2.0, -8.0, 2.0, 1.0],
                [1.0, 2.0, -2.0, 2.0],
                [-1.0, 1.0, 2.0, -2.0],
            ]
        )
    )
    return instance, flipped_instance


def test_has_negative_offdiagonal_detects_negative_interactions() -> None:
    Q = np.asarray(
        [
            [0.0, -1.0],
            [-1.0, 0.0],
        ]
    )

    check.is_true(_has_negative_offdiagonal(Q))


def test_has_negative_offdiagonal_ignores_negative_diagonal() -> None:
    Q = np.asarray(
        [
            [-3.0, 1.0],
            [1.0, -2.0],
        ]
    )

    check.is_false(_has_negative_offdiagonal(Q))


def test_bitflip_preprocessing_removes_all_negative_coefficients() -> None:
    instance, expected_flipped_instance = bipartisable_negative_qubo()
    # f and 1 - f are equally optimal; which one the search returns depends
    # on the random starts, so seed them to pin the expected orientation.
    rng = np.random.default_rng(4284000990)
    flipped_instance = transforms.negative_bitflip.apply(instance, rng=rng)

    check.is_instance(flipped_instance, transforms.negative_bitflip.Instance)
    np.testing.assert_allclose(
        flipped_instance.matrix, expected_flipped_instance.matrix, strict=True
    )
    check.is_true(flipped_instance.flips.any())
    check.is_false(_has_negative_offdiagonal(flipped_instance.matrix))


def test_bitflip_preprocessing_can_leave_negative_coefficients() -> None:
    instance, expected_flipped_instance = non_bipartisable_negative_qubo()
    # Several flip vectors are equally optimal; seed the random starts to pin
    # the expected one.
    rng = np.random.default_rng(4039706482)
    flipped_instance = transforms.negative_bitflip.apply(instance, rng=rng)

    check.is_instance(flipped_instance, transforms.negative_bitflip.Instance)
    np.testing.assert_allclose(
        flipped_instance.matrix, expected_flipped_instance.matrix, strict=True
    )
    check.is_true(flipped_instance.flips.any())
    check.is_true(_has_negative_offdiagonal(flipped_instance.matrix))


def test_bitflip_apply_is_noop_without_negative_coefficients() -> None:
    instance = Instance(np.asarray([[1.0, 2.0], [2.0, 1.0]]))

    flipped_instance = transforms.negative_bitflip.apply(instance)

    check.is_false(flipped_instance.flips.any())
    check.equal(flipped_instance._offset, 0.0)
    np.testing.assert_allclose(flipped_instance.matrix, instance.matrix, strict=True)


def test_init_preserves_the_parent_instance_type() -> None:
    # __init__ deep-copies parent_instance into _parent_instance; if that
    # parent is itself a transform subclass (e.g. zeroing.Instance), the copy
    # must keep that concrete type, not collapse to the base
    # qubosolver.Instance.
    instance, _ = bipartisable_negative_qubo()
    zeroed_parent = transforms.zeroing.apply(instance)

    wrapped = transforms.negative_bitflip.Instance(zeroed_parent)

    check.is_instance(wrapped._parent_instance, transforms.zeroing.Instance)


def test_bitflip_lift_restores_original_variables() -> None:
    instance, _ = bipartisable_negative_qubo()
    solution = solving.brute_force.solve(instance)

    flipped_instance = transforms.negative_bitflip.apply(instance)
    flipped_solution = solving.brute_force.solve(flipped_instance)

    restored = transforms.negative_bitflip.lift(flipped_solution, flipped_instance)

    np.testing.assert_allclose(restored[0].bitstring, solution[0].bitstring, rtol=0, strict=True)
    check.almost_equal(restored[0].cost, solution[0].cost)


def test_transform_qubo_with_bitflips_preserves_objective() -> None:
    # The whole scheme rests on this identity: for every assignment y of the
    # flipped QUBO, cost_original(x) == cost_flipped(y) + offset, where x is y
    # with the flipped variables complemented (x_i = 1 - y_i when flips_i = 1).
    Q, _ = bipartisable_negative_qubo()
    n = Q.size
    flips = bitstring.from_string("1001")

    Q_flipped, offset = _transform_qubo_with_bitflips(Q.matrix, flips)

    for bits in itertools.product([0, 1], repeat=n):
        y = np.asarray(bits, dtype=np.int8)
        x = np.abs(y - flips)  # undo the flips: y -> x
        cost_original = quadratic_cost(x, Q.matrix)
        cost_flipped = quadratic_cost(y, Q_flipped) + offset
        check.almost_equal(cost_flipped, cost_original)


def test_apply_bitflips_is_batched_xor_and_involutive() -> None:
    flips = bitstring.from_string("1001")
    # Multiple rows with non-trivial overlap with the flip vector: some bits set
    # where flips are set (cancel), some not (stay/appear).
    batch = bitstrings.from_strings(["1100", "0101", "1011"])
    expected = bitstrings.from_strings(["0101", "1100", "0010"])

    flipped = _apply_bitflips(batch, flips)

    # Per-row XOR against the flip vector (broadcast over the batch).
    np.testing.assert_allclose(flipped, expected, rtol=0, strict=True)
    # Applying the same flips twice restores the original batch (involution).
    np.testing.assert_allclose(_apply_bitflips(flipped, flips), batch, rtol=0, strict=True)


def test_apply_bitflips_empty_batch_is_noop() -> None:
    flips = bitstring.from_string("1001")
    empty = np.zeros((0, 4), dtype=np.int8)

    np.testing.assert_allclose(_apply_bitflips(empty, flips), empty, rtol=0, strict=True)


def test_metrics_reflect_the_original_matrix_not_the_flipped_one() -> None:
    # neg_count_before/neg_weight_before must be computed against the original
    # QUBO, not the already-flipped one, or "before" and "after" both describe
    # the flipped matrix and reduction percentages become meaningless.
    instance, _ = non_bipartisable_negative_qubo()
    flipped_instance = transforms.negative_bitflip.apply(instance)

    n = instance.size
    expected_before_count = 0
    expected_before_weight = 0.0
    expected_after_count = 0
    expected_after_weight = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            q_before = instance.matrix[i, j].item()
            if q_before < 0:
                expected_before_count += 1
                expected_before_weight += abs(q_before)
            q_after = flipped_instance.matrix[i, j].item()
            if q_after < 0:
                expected_after_count += 1
                expected_after_weight += abs(q_after)

    check.equal(flipped_instance._metrics["neg_count_before"], expected_before_count)
    check.almost_equal(flipped_instance._metrics["neg_weight_before"], expected_before_weight)
    check.equal(flipped_instance._metrics["neg_count_after"], expected_after_count)
    check.almost_equal(flipped_instance._metrics["neg_weight_after"], expected_after_weight)
    # For this fixture, bit-flip preprocessing only reduces, it does not remove.
    check.greater(expected_before_count, expected_after_count)


def test_bitflip_lift_restores_original_variables_for_a_batch() -> None:
    instance, _ = bipartisable_negative_qubo()
    solution = solving.brute_force.solve(instance, top_k=4)
    solution._sort_by_cost()

    flipped_instance = transforms.negative_bitflip.apply(instance)
    flipped_solution = solving.brute_force.solve(flipped_instance, top_k=4)

    restored = transforms.negative_bitflip.lift(flipped_solution, flipped_instance)
    restored._sort_by_cost()

    np.testing.assert_allclose(restored.costs, solution.costs, strict=True)
    np.testing.assert_allclose(restored[0].bitstring, solution[0].bitstring, rtol=0, strict=True)

    # Every restored bitstring must be exactly the flip-undo of its
    # corresponding flipped-QUBO bitstring, and evaluate to the same cost on
    # the original matrix.
    for i in range(len(restored)):
        x = np.abs(flipped_solution[i].bitstring - flipped_instance.flips)
        np.testing.assert_allclose(restored[i].bitstring, x, rtol=0, strict=True)
        check.almost_equal(restored[i].cost, instance.cost(restored[i].bitstring))


def test_save_load_roundtrips_bitflip_state() -> None:
    # save/load must persist the bit-flip specific state (flips, metrics,
    # offset, parent instance), not just the matrix inherited from
    # the base Instance.save/load.
    instance, _ = non_bipartisable_negative_qubo()
    flipped_instance = transforms.negative_bitflip.apply(instance)

    buffer = io.BytesIO()
    flipped_instance.save(buffer)
    buffer.seek(0)
    loaded_instance = transforms.negative_bitflip.Instance.load(buffer)

    check.is_instance(loaded_instance, transforms.negative_bitflip.Instance)
    np.testing.assert_allclose(loaded_instance.matrix, flipped_instance.matrix, strict=True)
    np.testing.assert_allclose(loaded_instance.flips, flipped_instance.flips, rtol=0, strict=True)
    check.equal(loaded_instance._offset, flipped_instance._offset)
    check.equal(loaded_instance._metrics, flipped_instance._metrics)
    np.testing.assert_allclose(
        loaded_instance._parent_instance.matrix,
        flipped_instance._parent_instance.matrix,
        strict=True,
    )


def test_load_of_saved_bitflip_instance_can_be_lifted() -> None:
    # A round-tripped instance must remain usable end-to-end: lift() needs
    # _parent_instance and flips to be restored correctly.
    instance, _ = bipartisable_negative_qubo()
    flipped_instance = transforms.negative_bitflip.apply(instance)
    flipped_solution = solving.brute_force.solve(flipped_instance)

    buffer = io.BytesIO()
    flipped_instance.save(buffer)
    buffer.seek(0)
    loaded_instance = transforms.negative_bitflip.Instance.load(buffer)

    restored_solution = transforms.negative_bitflip.lift(flipped_solution, loaded_instance)
    expected_solution = transforms.negative_bitflip.lift(flipped_solution, flipped_instance)

    for restored, expected in zip(restored_solution, expected_solution, strict=True):
        check.equal(restored.string, expected.string)
        check.equal(restored.count, expected.count)
        check.almost_equal(restored.cost, expected.cost)


def test_base_instance_load_dispatches_to_negative_bitflip_instance() -> None:
    # The generic Instance.load() entry point must dispatch on the tag
    # written by save(), not on the class it's called through, so loading a
    # negative_bitflip.Instance via the base Instance.load() must still
    # return the full subclass (with its flip state), not collapse to a
    # plain base Instance.
    instance, _ = non_bipartisable_negative_qubo()
    flipped_instance = transforms.negative_bitflip.apply(instance)

    buffer = io.BytesIO()
    flipped_instance.save(buffer)
    buffer.seek(0)
    loaded = Instance.load(buffer)

    check.is_instance(loaded, transforms.negative_bitflip.Instance)
    np.testing.assert_allclose(loaded.matrix, flipped_instance.matrix, strict=True)
    np.testing.assert_allclose(
        loaded.negative_bitflip.flips, flipped_instance.flips, rtol=0, strict=True
    )


def test_negative_bitflip_load_rejects_a_stream_saved_as_a_different_type() -> None:
    # negative_bitflip.Instance.load(f) must reject a stream that was saved
    # as a plain (or otherwise unrelated) Instance, instead of silently
    # returning the wrong type.
    instance, _ = non_bipartisable_negative_qubo()

    buffer = io.BytesIO()
    instance.save(buffer)
    buffer.seek(0)

    with pytest.raises(TypeError):
        transforms.negative_bitflip.Instance.load(buffer)


@pytest.mark.parametrize("method", ["local_search", "tabu_search"])
def test_heuristic_methods_match_brute_force_negative_weight(
    method: Literal["local_search", "tabu_search"],
) -> None:
    instance, _ = non_bipartisable_negative_qubo()

    flipped_instance = transforms.negative_bitflip.apply(instance, method=method)
    expected = solving.brute_force.solve(_bitflip_qubo(instance))[0]
    expected_metrics = _compute_negative_weight_metrics(instance.matrix, expected.bitstring)

    check.equal(flipped_instance._metrics["neg_weight_after"], expected_metrics["neg_weight_after"])
    check.equal(flipped_instance._metrics["objective_value"], expected.cost)


def test_metrics_skip_zero_edges_and_handle_no_negative_coefficient() -> None:
    Q = np.asarray([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [1.0, 2.0, 0.0]])
    metrics = _compute_negative_weight_metrics(Q, np.zeros(3, dtype=np.int8))
    check.equal(metrics["n_edges"], 2)
    check.equal(metrics["neg_count_before"], 0)
    check.equal(metrics["neg_count_reduction_pct"], 0.0)
    check.equal(metrics["neg_weight_reduction_pct"], 0.0)


@pytest.mark.parametrize("has_negative_offdiagonal", [False, True])
def test_apply_rejects_unknown_method(*, has_negative_offdiagonal: bool) -> None:
    # Without negative off-diagonal coefficients, `apply` returns early: the
    # method must be rejected before that.
    if has_negative_offdiagonal:
        instance, _ = bipartisable_negative_qubo()
    else:
        instance = Instance(np.asarray([[1.0, 0.0], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="Unknown bit-flip method 'dummy'"):
        transforms.negative_bitflip.apply(instance, method="dummy")  # type: ignore[arg-type]


def test_solve_bitflip_returns_trivial_solution() -> None:
    instance, _ = bipartisable_negative_qubo()
    # Every off-diagonal coefficient is below `atol`, so no flip is needed.
    solution = _solve_bitflip(instance, method="local_search", time_limit=1.0, atol=10.0, rng=None)
    check.equal(solution[0].string, "0000")


def test_lift_without_flips_returns_an_equal_copy() -> None:
    instance = Instance(np.asarray([[-1.0, 2.0], [2.0, -1.0]]))
    flipped_instance = transforms.negative_bitflip.apply(instance)
    check.is_false(bool(np.any(flipped_instance.flips != 0)))
    solution = solving.brute_force.solve(flipped_instance)

    restored = transforms.negative_bitflip.lift(solution, flipped_instance)

    check.is_not(restored, solution)
    np.testing.assert_allclose(restored.bitstrings, solution.bitstrings, rtol=0, strict=True)
    np.testing.assert_allclose(restored.costs, solution.costs, strict=True)


def test_lift_does_not_share_counts_with_its_input() -> None:
    instance = Instance(np.asarray([[-1.0, -2.0], [-2.0, -1.0]]))
    rng = np.random.default_rng(511691559)
    flipped_instance = transforms.negative_bitflip.apply(instance, rng=rng)
    flipped_solution = solving.brute_force.solve(flipped_instance)

    solution = transforms.negative_bitflip.lift(flipped_solution, flipped_instance)

    check.is_true(np.any(flipped_instance.flips != 0))
    check.is_false(np.shares_memory(solution.counts, flipped_solution.counts))
