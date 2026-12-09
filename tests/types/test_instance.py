# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

# tests/test_qubo_instance.py
from __future__ import annotations

import io
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
import pytest_check as check

from qubosolver import Instance, Solution, bitstrings, solving, transforms
from qubosolver._io import utils as io_utils
from qubosolver.types._enums import _DensityType
from qubosolver.types.instance import _calculate_density, _classify_density

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_valid_qubo_passes_without_error() -> None:
    # A 5x5 QUBO with all coefficients >= 0 (identity matrix)
    coeffs = np.eye(5)
    qi = Instance(coeffs)
    assert qi.size == 5
    # Verify that the matrix is stored correctly
    assert qi.matrix.shape == (5, 5)


def test_non_symmetric_matrix_raises() -> None:
    coeffs = np.asarray([[1.0, 2.0], [0.0, 3.0]])
    with pytest.raises(ValueError, match="symmetric"):
        Instance(coeffs)


def test_symmetrize_uses_symmetrized_matrix() -> None:
    coeffs = np.asarray([[1.0, 2.0], [0.0, 3.0]])
    qi = Instance(coeffs, symmetrize=True)
    np.testing.assert_allclose(qi.matrix, np.asarray([[1.0, 1.0], [1.0, 3.0]]), strict=True)
    # The original matrix is left untouched.
    np.testing.assert_allclose(coeffs, np.asarray([[1.0, 2.0], [0.0, 3.0]]), strict=True)


def test_symmetrize_keeps_symmetric_matrix_unchanged() -> None:
    coeffs = np.asarray([[1.0, 2.0], [2.0, 3.0]])
    np.testing.assert_allclose(Instance(coeffs, symmetrize=True).matrix, coeffs, strict=True)


def test_len_matches_size() -> None:
    qi = Instance(np.eye(5))
    check.equal(len(qi), 5)
    check.is_true(bool(qi))


def test_copy_is_independent_of_original() -> None:
    instance = Instance(np.eye(2))
    cloned = instance.copy()

    cloned.matrix[0, 0] = 5.0

    np.testing.assert_array_equal(instance.matrix, np.eye(2), strict=True)


def test_copy_keeps_the_subclass_and_its_state() -> None:
    parent = Instance(np.asarray([[-1.0, 2.0], [2.0, -3.0]]))
    zeroed = transforms.zeroing.Instance(parent)
    cloned = zeroed.copy()

    check.is_instance(cloned, transforms.zeroing.Instance)
    check.is_not(cloned._parent_instance, zeroed._parent_instance)
    np.testing.assert_array_equal(cloned.matrix, zeroed.matrix, strict=True)


def test_len_zero_is_falsy() -> None:
    qi = Instance(np.zeros((0, 0)))
    check.equal(len(qi), 0)
    check.is_false(bool(qi))


@pytest.mark.parametrize("size", [0, 1])
def test_max_off_diag_no_off_diag_entries(size: int) -> None:
    qi = Instance(np.zeros((size, size)))
    with pytest.raises(RuntimeError, match="undefined"):
        _ = qi._max_off_diag


def test_is_diagonal() -> None:
    check.is_true(Instance().is_diagonal())
    check.is_true(Instance(np.asarray([[-1.0]])).is_diagonal())
    check.is_true(Instance(np.asarray([[-1.0, 0.0], [0.0, 2.0]])).is_diagonal())
    check.is_false(Instance(np.asarray([[-1.0, 1e-3], [1e-3, 2.0]])).is_diagonal())


def test_is_trivial() -> None:
    check.is_true(Instance(np.asarray([[1.0, 2.0], [2.0, 1.0]])).is_trivial())
    check.is_true(Instance(np.asarray([[-1.0, -2.0], [-2.0, -1.0]])).is_trivial())
    check.is_true(Instance(np.asarray([[-1.0, 0.0], [0.0, 2.0]])).is_trivial())
    check.is_false(Instance(np.asarray([[-1.0, 2.0], [2.0, -1.0]])).is_trivial())


def test_trivial_solution_search_reads_off_the_optimum() -> None:
    Q = np.asarray([[1.0, 2.0], [2.0, 1.0]])
    solution = solving.trivial_solution_search.solve(Instance(Q))
    assert len(solution) == 1
    check.equal(solution[0].string, "00")

    Q = np.asarray([[0.0, 1.0], [1.0, 0.0]])
    solution = solving.trivial_solution_search.solve(Instance(Q))
    assert len(solution) == 1
    check.equal(solution[0].string, "00")

    Q = np.asarray([[-1.0, -2.0], [-2.0, -1.0]])
    solution = solving.trivial_solution_search.solve(Instance(Q))
    assert len(solution) == 1
    check.equal(solution[0].string, "11")

    Q = np.asarray([[0.0, -1.0], [-1.0, 0.0]])
    solution = solving.trivial_solution_search.solve(Instance(Q))
    assert len(solution) == 1
    check.equal(solution[0].string, "11")

    Q = np.asarray([[-1.0, 0.0], [0.0, 2.0]])
    solution = solving.trivial_solution_search.solve(Instance(Q))
    assert len(solution) == 1
    check.equal(solution[0].string, "10")

    Q = np.asarray([[-1.0, 2.0], [2.0, -1.0]])
    solution = solving.trivial_solution_search.solve(Instance(Q))
    check.is_false(solution)


def test_variable_fixing_property_raises_for_plain_instance() -> None:
    instance = Instance()
    check.is_not_instance(instance, transforms.variable_fixing.Instance)
    with pytest.raises(TypeError):
        _ = instance.variable_fixing


def test_variable_fixing_property_returns_self_for_variable_fixing_instance() -> None:
    instance = transforms.variable_fixing.Instance(Instance())
    check.is_instance(instance, transforms.variable_fixing.Instance)
    check.is_(instance, instance.variable_fixing)


def test_zeroing_property_raises_for_plain_instance() -> None:
    instance = Instance()
    check.is_not_instance(instance, transforms.zeroing.Instance)
    with pytest.raises(TypeError):
        _ = instance.zeroing


def test_zeroing_property_returns_self_for_zeroing_instance() -> None:
    instance = transforms.zeroing.Instance(Instance())
    check.is_instance(instance, transforms.zeroing.Instance)
    check.is_(instance, instance.zeroing)


def test_negative_bitflip_property_raises_for_plain_instance() -> None:
    instance = Instance()
    check.is_not_instance(instance, transforms.negative_bitflip.Instance)
    with pytest.raises(TypeError):
        _ = instance.negative_bitflip


def test_negative_bitflip_property_returns_self_for_negative_bitflip_instance() -> None:
    instance = transforms.negative_bitflip.Instance(Instance())
    check.is_instance(instance, transforms.negative_bitflip.Instance)
    check.is_(instance, instance.negative_bitflip)


def test_save_load(simple_qubo_instance: Instance, tmp_path: Path) -> None:
    file_path = tmp_path / "qubo_instance_test.bin"
    simple_qubo_instance.save(file_path)
    assert file_path.exists()
    loaded_instance = Instance.load(file_path)
    assert np.allclose(loaded_instance.matrix, simple_qubo_instance.matrix)


@pytest.mark.parametrize(
    "make_instance",
    [
        lambda parent: parent,
        transforms.variable_fixing.Instance,
        transforms.zeroing.Instance,
        transforms.negative_bitflip.Instance,
    ],
    ids=["Instance", "variable_fixing", "zeroing", "negative_bitflip"],
)
def test_base_instance_load_dispatches_to_the_saved_type(
    make_instance: Callable[[Instance], Instance], simple_qubo_instance: Instance
) -> None:
    # The generic Instance.load() entry point must dispatch on the tag written
    # by save(), not on the class it's called through, so it must return
    # whichever concrete subclass was actually saved.
    instance = make_instance(simple_qubo_instance)

    buffer = io.BytesIO()
    instance.save(buffer)
    buffer.seek(0)
    loaded = Instance.load(buffer)

    check.equal(type(loaded), type(instance))
    np.testing.assert_allclose(loaded.matrix, instance.matrix, strict=True)


def test_subclass_load_rejects_a_stream_saved_as_a_different_type(
    simple_qubo_instance: Instance,
) -> None:
    # variable_fixing.Instance.load(f) must reject a stream that was saved as
    # a plain (or otherwise unrelated) Instance, instead of silently
    # returning the wrong type.
    buffer = io.BytesIO()
    simple_qubo_instance.save(buffer)
    buffer.seek(0)

    with pytest.raises(TypeError):
        transforms.variable_fixing.Instance.load(buffer)


def test_load_raises_on_unrecognized_tag() -> None:
    buffer = io.BytesIO()
    io_utils.save_header(buffer)
    io_utils.save_string(buffer, "not.a.registered.Instance.subclass")
    buffer.seek(0)

    with pytest.raises(ValueError, match="unrecognized type tag"):
        Instance.load(buffer)


def test_load_rejects_a_stream_that_is_not_a_qubosolver_file() -> None:
    # A foreign or corrupt file must fail on the magic bytes, before any of its
    # bytes are interpreted as a type tag or a payload length.
    buffer = io.BytesIO(b"not a qubosolver file at all")

    with pytest.raises(ValueError, match="Not a qubosolver file"):
        Instance.load(buffer)


def _assert_same_solution(actual: Solution, expected: Solution) -> None:
    np.testing.assert_allclose(actual.bitstrings, expected.bitstrings, rtol=0, strict=True)
    np.testing.assert_allclose(actual.costs, expected.costs, strict=True)
    np.testing.assert_allclose(actual.counts, expected.counts, rtol=0, strict=True)
    np.testing.assert_allclose(actual.probabilities, expected.probabilities, strict=True)


def _chainable_instance() -> Instance:
    """QUBO on which each of variable fixing, bit flips and zeroing changes something.

    Variable 4 has a large positive diagonal and no coupling, so variable fixing
    fixes it to 0; the 4 others are not bipartisable, so bit flips remove some
    negative coefficients but zeroing is still needed for the rest.
    """
    return Instance(
        np.asarray(
            [
                [0.0, -2.0, 1.0, 1.0, 0.0],
                [-2.0, 0.0, -2.0, 1.0, 0.0],
                [1.0, -2.0, 0.0, -2.0, 0.0],
                [1.0, 1.0, -2.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 5.0],
            ]
        )
    )


def test_lift_of_plain_instance_returns_a_copy() -> None:
    instance = _chainable_instance()
    solution = Solution(
        bitstrings=bitstrings.from_strings(["10000", "01100"]),
        counts=np.asarray([3, 2], dtype=np.int64),
    )._compute_costs(instance.matrix)

    lifted = instance.lift(solution)

    check.is_not(lifted, solution)
    _assert_same_solution(lifted, solution)


@pytest.mark.parametrize("strategy", ["drop", "absorb"])
def test_lift_undoes_a_chain_of_transforms_down_to_the_root(
    strategy: Literal["drop", "absorb"],
) -> None:
    root = _chainable_instance()
    reduced = transforms.variable_fixing.apply_recursively(root)
    flipped = transforms.negative_bitflip.apply(reduced)
    chained = transforms.zeroing.apply(flipped, strategy=strategy)
    # Every transform of the chain must change something for the test to be meaningful.
    assert reduced.fixed_variables  # nosec B101
    assert flipped.flips.any()  # nosec B101
    assert chained.zeroed_edges.size  # nosec B101

    solution = solving.brute_force.solve(chained)
    lifted = chained.lift(solution)

    unzeroed = transforms.zeroing.lift(solution, chained)
    unflipped = transforms.negative_bitflip.lift(unzeroed, flipped)
    expected = transforms.variable_fixing.lift(unflipped, reduced)
    _assert_same_solution(lifted, expected)
    check.equal(lifted.num_variables, root.size)
    root_costs = [root.cost(b) for b in lifted.bitstrings]
    np.testing.assert_allclose(lifted.costs, root_costs, strict=True)


@pytest.mark.parametrize("strategy", ["drop", "absorb"])
def test_lift_non_recursive_undoes_one_transform_at_a_time(
    strategy: Literal["drop", "absorb"],
) -> None:
    root = _chainable_instance()
    reduced = transforms.variable_fixing.apply_recursively(root)
    flipped = transforms.negative_bitflip.apply(reduced)
    chained = transforms.zeroing.apply(flipped, strategy=strategy)
    solution = solving.brute_force.solve(chained)

    unzeroed = chained.lift(solution, recursive=False)
    expected_unzeroed = transforms.zeroing.lift(solution, chained)
    _assert_same_solution(unzeroed, expected_unzeroed)

    unflipped = flipped.lift(unzeroed, recursive=False)
    expected_unflipped = transforms.negative_bitflip.lift(unzeroed, flipped)
    _assert_same_solution(unflipped, expected_unflipped)

    unreduced = reduced.lift(unflipped, recursive=False)
    expected_unreduced = chained.lift(solution)
    _assert_same_solution(unreduced, expected_unreduced)


def test_subclass_without_lift_override_is_rejected_and_not_registered() -> None:
    registry_before = dict(Instance._registry)

    with pytest.raises(TypeError, match=r"must override Instance\.lift"):

        class _NoLift(Instance):
            pass

    check.equal(Instance._registry, registry_before)


def test_subclass_inheriting_a_lift_override_is_accepted() -> None:
    class _InheritsLift(transforms.variable_fixing.Instance):
        pass

    check.is_(Instance._registry.pop(_InheritsLift._tag()), _InheritsLift)


@pytest.mark.parametrize("strategy", ["drop", "absorb"])
def test_lift_of_a_loaded_chain_matches_the_original_chain(
    strategy: Literal["drop", "absorb"],
) -> None:
    # The recursion goes through `_parent_instance`, which `load` must restore
    # with its own transform type at every level of the chain.
    root = _chainable_instance()
    reduced = transforms.variable_fixing.apply_recursively(root)
    flipped = transforms.negative_bitflip.apply(reduced)
    chained = transforms.zeroing.apply(flipped, strategy=strategy)
    buffer = io.BytesIO()
    chained.save(buffer)
    buffer.seek(0)
    loaded = Instance.load(buffer)

    solution = solving.brute_force.solve(chained)
    lifted_from_loaded = loaded.lift(solution)
    lifted_from_original = chained.lift(solution)
    _assert_same_solution(lifted_from_loaded, lifted_from_original)


@pytest.mark.parametrize(
    ("density", "expected"),
    [
        (0.0, _DensityType.SPARSE),
        (0.29, _DensityType.SPARSE),
        (0.3, _DensityType.MEDIUM),
        (0.69, _DensityType.MEDIUM),
        (0.7, _DensityType.HIGH),
        (1.0, _DensityType.HIGH),
    ],
)
def test_classify_density(density: float, expected: _DensityType) -> None:
    check.equal(_classify_density(density), expected)


@pytest.mark.parametrize("density", [-0.1, 1.1])
def test_classify_density_out_of_range_raises(density: float) -> None:
    with pytest.raises(ValueError, match="outside the defined thresholds"):
        _classify_density(density)


def test_calculate_density() -> None:
    check.equal(_calculate_density(np.zeros((0, 0))), 0.0)
    check.equal(_calculate_density(np.asarray([[1.0, 0.0], [0.0, 1.0]])), 0.5)


def _subinstance_qubo() -> Instance:
    return Instance(
        np.asarray(
            [
                [-1.0, 2.0, 3.0],
                [2.0, -4.0, 5.0],
                [3.0, 5.0, -6.0],
            ]
        )
    )


def test_subinstance_keeps_the_given_variable_order() -> None:
    sub = _subinstance_qubo().subinstance([2, 0])

    np.testing.assert_allclose(sub.matrix, np.asarray([[-6.0, 3.0], [3.0, -1.0]]), strict=True)


def test_subinstance_is_an_independent_copy() -> None:
    instance = _subinstance_qubo()
    sub = instance.subinstance([0, 1, 2])

    sub.matrix.fill(0.0)
    check.equal(instance.matrix[0, 0].item(), -1.0)


def test_subinstance_is_a_plain_instance_on_subclasses() -> None:
    reduced = transforms.variable_fixing.Instance(_subinstance_qubo())
    sub = reduced.subinstance([1])

    check.is_true(type(sub) is Instance)
    np.testing.assert_allclose(sub.matrix, np.asarray([[-4.0]]), strict=True)


def test_subinstance_of_no_variables_is_empty() -> None:
    check.equal(_subinstance_qubo().subinstance([]).size, 0)


@pytest.mark.parametrize(
    ("variables", "match"),
    [([0, 0], "distinct"), ([3], "range"), ([-1], "range")],
)
def test_subinstance_rejects_invalid_variables(variables: list[int], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _subinstance_qubo().subinstance(variables)
