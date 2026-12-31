# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

from __future__ import annotations

import functools
import io
import itertools
import logging
from typing import Literal

import numpy as np
import pytest
import pytest_check as check

from qubosolver import (
    Candidate,
    Instance,
    Solution,
    bitstring,
    bitstrings,
    solving,
    transforms,
)
from qubosolver.transforms._algorithms.hansen import HansenBounds
from qubosolver.transforms.variable_fixing import hansen_fixing


def fully_fixable_qubo() -> Instance:
    """QUBO where recursive Hansen fixing eliminates every variable."""
    return Instance(
        np.asarray(
            [
                [1.0, 2.0],
                [2.0, 2.0],
            ]
        )
    )


def bipartisable_negative_qubo_for_bitflip() -> Instance:
    """QUBO where bit flips can remove all negative off-diagonal coefficients."""
    return Instance(
        np.asarray(
            [
                [0.0, -2.0, -1.0, 1.0],
                [-2.0, 0.0, 1.0, -1.0],
                [-1.0, 1.0, 0.0, -2.0],
                [1.0, -1.0, -2.0, 0.0],
            ]
        )
    )


def fixable_qubo() -> Instance:
    """QUBO where recursive Hansen fixing stabilizes with 2 of 5 variables left."""
    return Instance(
        np.asarray(
            [
                [1.0, 19.7365809, 19.7365809, 5.42015853, 5.42015853],
                [19.7365809, -10.0, 20.67626392, 0.17675796, 0.85604541],
                [19.7365809, 20.67626392, -10.0, 0.85604541, 0.17675796],
                [5.42015853, 0.17675796, 0.85604541, -10.0, 0.32306662],
                [5.42015853, 0.85604541, 0.17675796, 0.32306662, -10.0],
            ]
        )
    )


def unfixable_qubo() -> Instance:
    """QUBO where Hansen's criterion cannot fix any variable."""
    return Instance(
        np.asarray(
            [
                [1.0, -3.0, 3.0],
                [-3.0, 1.0, -3.0],
                [3.0, -3.0, 1.0],
            ]
        )
    )


def near_tie_qubo() -> Instance:
    """QUBO whose variable 0 has an upper Hansen bound of almost exactly 0."""
    Q = np.asarray(
        [
            [
                -7502.08154296875,
                809.0555419921875,
                712.5992431640625,
                876.0499267578125,
                214.60260009765625,
                546.004150390625,
                592.7294311523438,
            ],
            [809.0555419921875, -10000.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [712.5992431640625, 0.0, -10000.0, 0.0, 0.0, 0.0, 0.0],
            [876.0499267578125, 0.0, 0.0, -10000.0, 0.0, 0.0, 0.0],
            [214.60260009765625, 0.0, 0.0, 0.0, -10000.0, 0.0, 0.0],
            [546.004150390625, 0.0, 0.0, 0.0, 0.0, -10000.0, 0.0],
            [592.7294311523438, 0.0, 0.0, 0.0, 0.0, 0.0, -10000.0],
        ]
    )
    return Instance(Q)


def random_instance(n: int, seed: int, *, integer: bool) -> Instance:
    """Seeded sparse QUBO; integer coefficients make Hansen bounds hit exact ties."""
    rng = np.random.default_rng(seed)
    if integer:
        Q = rng.integers(-3, 4, (n, n))
        diag = rng.integers(-6, 7, n)
    else:
        Q = rng.standard_normal((n, n))
        diag = 4 * rng.standard_normal(n)
    Q = Q * (rng.random((n, n)) < 2 / n)  # ~4 neighbours per variable
    np.fill_diagonal(Q, diag)
    return Instance(np.asarray(Q, dtype=np.float64), symmetrize=True)


def reference_apply(
    instance: Instance, fixed: dict[int, int] | None = None
) -> transforms.variable_fixing.Instance:
    """Loop-based oracle, in Python floats, for `apply` with Hansen's rule.

    Fixes the variables of `fixed` instead, if given. The reduced matrix is the
    block of the remaining variables, whose diagonal absorbs twice their
    interactions with the variables fixed to 1.
    """
    Q = instance.matrix.tolist()
    if fixed is None:
        fixed = {}
        for i, row in enumerate(Q):
            others = [q for j, q in enumerate(row) if j != i]
            if row[i] + 2 * sum(min(0.0, q) for q in others) > 0:
                fixed[i] = 0
            elif row[i] + 2 * sum(max(0.0, q) for q in others) < 0:
                fixed[i] = 1

    ones = [k for k, v in fixed.items() if v == 1]
    remaining = [i for i in range(len(Q)) if i not in fixed]
    reduced = transforms.variable_fixing.Instance(instance)
    reduced._matrix = np.asarray(
        [
            [Q[i][j] + (2 * sum(Q[i][k] for k in ones) if i == j else 0.0) for j in remaining]
            for i in remaining
        ],
        dtype=np.float64,
    ).reshape(len(remaining), len(remaining))  # (0, 0), not (0,), when all are fixed
    if fixed:
        reduced._fixed_history.append(dict(sorted(fixed.items())))
    return reduced


def random_fixation(n: int, n_fixed: int, seed: int) -> dict[int, int]:
    rng = np.random.default_rng(seed)
    variables = rng.permutation(n)[:n_fixed].tolist()
    values = bitstring.rand(n_fixed, rng=rng).tolist()
    return dict(zip(variables, values, strict=True))


def test_hansen_fixing_identifies_fixed_variables() -> None:
    instance = fixable_qubo()
    fixed = hansen_fixing(instance)

    check.equal(fixed, {0: 0})


def test_hansen_fixing_is_empty_when_nothing_can_be_fixed() -> None:
    fixed = hansen_fixing(unfixable_qubo())
    check.equal(fixed, {})


def test_hansen_fixing_does_not_fix_exact_ties() -> None:
    # Variable 0 has an all-zero row: both bounds are exactly 0, so it is left
    # unfixed although either value is optimal.
    instance = Instance(np.asarray([[0.0, 0.0], [0.0, -1.0]]))

    check.equal(hansen_fixing(instance), {1: 1})


@pytest.mark.parametrize(
    ("ulps", "sign", "expected"),
    [
        pytest.param(0, 1.0, {}, id="tie-to_0"),
        pytest.param(0, -1.0, {}, id="tie-to_1"),
        # The margin is n * eps * magnitude = 2 * eps * ~2.
        pytest.param(2, 1.0, {}, id="within-margin-to_0"),
        pytest.param(2, -1.0, {}, id="within-margin-to_1"),
        pytest.param(8, 1.0, {0: 0}, id="beyond-margin-to_0"),
        pytest.param(8, -1.0, {0: 1}, id="beyond-margin-to_1"),
    ],
)
def test_hansen_fixing_relative_margin(ulps: int, sign: float, expected: dict[int, int]) -> None:
    # Variable 0 has a bound of exactly sign * ulps * eps, for a magnitude of ~2.
    # Variable 1 is an exact tie, never fixed.
    diagonal = 1.0 + ulps * np.finfo(np.float64).eps
    instance = Instance(sign * np.asarray([[diagonal, -0.5], [-0.5, 1.0]], dtype=np.float64))

    check.equal(hansen_fixing(instance), expected)


@pytest.mark.parametrize("strategy", ["conservative", "aggressive"])
@pytest.mark.parametrize("scale", [2.0**-40, 2.0**40])
@pytest.mark.parametrize("integer", [True, False], ids=["integer", "float"])
@pytest.mark.parametrize("seed", [633965010, 1610731958, 2402977655])
def test_hansen_fixing_is_scale_invariant(
    seed: int, *, integer: bool, scale: float, strategy: Literal["conservative", "aggressive"]
) -> None:
    # Scaling by a power of 2 is exact, so the bounds and margins scale exactly.
    instance = random_instance(40, seed, integer=integer)
    scaled = Instance(scale * instance.matrix)

    fixed = hansen_fixing(instance, strategy=strategy)
    check.not_equal(fixed, {})
    check.equal(hansen_fixing(scaled, strategy=strategy), fixed)


@pytest.mark.parametrize(
    ("strategy", "expected_fixed_0"),
    [
        ("conservative", None),
        ("aggressive", 0),
    ],
)
def test_hansen_fixing_of_a_lower_tie_needs_a_symmetrized_instance(
    strategy: Literal["conservative", "aggressive"],
    expected_fixed_0: int | None,
) -> None:
    # Instance accepts this matrix, symmetric only up to np.allclose, but the bounds
    # read row 0 alone: with 2 * Q_01, they give a lower tie, fixed to 0 by aggressive
    # only. The optimum is (1, 1), of cost -1e-5. Symmetrizing the instance gives a
    # lower bound of -1e-5 < 0, and makes the bounds right.
    Q = np.asarray([[2.0, -1.0], [-1.0 - 1e-5, 0.0]])
    unsymmetrized = Instance(Q)
    unsymmetrized_fixed = hansen_fixing(unsymmetrized, strategy=strategy)
    check.equal(unsymmetrized_fixed.get(0), expected_fixed_0)

    instance = Instance(Q, symmetrize=True)
    fixed = hansen_fixing(instance, strategy=strategy)

    check.not_equal(fixed.get(0), 0)
    reduced = transforms.variable_fixing.apply(instance, rules=(lambda _: fixed,))
    reduced_solution = solving.brute_force.solve(reduced)
    solution = reduced.lift(reduced_solution)
    bf_solution = solving.brute_force.solve(instance)
    check.equal(solution[0].cost, bf_solution[0].cost)


@pytest.mark.parametrize("strategy", ["conservative", "aggressive"])
def test_hansen_fixing_of_a_positive_lower_bound_needs_a_symmetrized_instance(
    strategy: Literal["conservative", "aggressive"],
) -> None:
    # Instance accepts this matrix, symmetric only up to np.allclose, but the bounds
    # read row 0 alone: with 2 * Q_01 = 0, they give a lower bound of 1e-9 > 0, fixed
    # to 0 by both strategies. The optimum is (1, 1). Symmetrizing the instance makes
    # the bounds right.
    Q = np.asarray([[1e-9, 0.0], [-1e-8, -1.0]])
    unsymmetrized = Instance(Q)
    unsymmetrized_fixed = hansen_fixing(unsymmetrized, strategy=strategy)
    check.equal(unsymmetrized_fixed.get(0), 0)

    instance = Instance(Q, symmetrize=True)
    fixed = hansen_fixing(instance, strategy=strategy)

    check.not_equal(fixed.get(0), 0)
    reduced = transforms.variable_fixing.apply(instance, rules=(lambda _: fixed,))
    reduced_solution = solving.brute_force.solve(reduced)
    solution = reduced.lift(reduced_solution)
    bf_solution = solving.brute_force.solve(instance)
    check.equal(solution[0].cost, bf_solution[0].cost)


@pytest.mark.parametrize(("diagonal", "expected"), [(-1.0, {0: 1}), (0.0, {}), (1.0, {0: 0})])
def test_hansen_fixing_of_a_single_variable(diagonal: float, expected: dict[int, int]) -> None:
    instance = Instance(np.asarray([[diagonal]], dtype=np.float64))

    check.equal(hansen_fixing(instance), expected)


def test_hansen_fixing_of_an_empty_instance() -> None:
    check.equal(hansen_fixing(Instance()), {})
    check.equal(hansen_fixing(Instance(), strategy="aggressive"), {})


@pytest.mark.parametrize(
    ("matrix", "expected"),
    [
        # Zero row: both bounds are 0, fixed to 0.
        pytest.param([[0.0, 0.0], [0.0, -1.0]], {0: 0, 1: 1}, id="zero-row"),
        pytest.param([[0.0]], {0: 0}, id="single-zero"),
        # The lower bound of variable 0 is 2 - 2 * 1 = 0, by cancellation.
        pytest.param([[2.0, -1.0], [-1.0, 1.0]], {0: 0}, id="lower-tie"),
        # The upper bound of variable 0 is -2 + 2 * 1 = 0: fixing it to 0 would
        # exclude the optimum (1, 0).
        pytest.param([[-2.0, 1.0], [1.0, 0.0]], {0: 1, 1: 0}, id="upper-tie"),
        # Inexact decimals: 0.3 - 2 * 0.1 - 2 * 0.05 is not 0, but its computed
        # value, about -5.6e-17, is within the margin, about 4e-16, of 0.
        pytest.param(
            [[0.3, -0.1, -0.05], [-0.1, 1.0, 0.0], [-0.05, 0.0, 1.0]],
            {0: 0, 1: 0, 2: 0},
            id="near-tie",
        ),
        # The mirror image: the upper bound of variable 0, about 5.6e-17, is within
        # the margin, about 4e-16, of 0.
        pytest.param(
            [[-0.3, 0.1, 0.05], [0.1, -1.0, 0.0], [0.05, 0.0, -1.0]],
            {0: 1, 1: 1, 2: 1},
            id="near-upper-tie",
        ),
    ],
)
def test_hansen_fixing_aggressive_fixes_ties(
    matrix: list[list[float]], expected: dict[int, int]
) -> None:
    instance = Instance(np.asarray(matrix, dtype=np.float64))

    fixed = hansen_fixing(instance, strategy="aggressive")

    check.equal(fixed, expected)
    check.equal(list(fixed), sorted(fixed))
    # Conservative fixing is the restriction of aggressive fixing to the non-ties.
    check.is_true(hansen_fixing(instance).items() <= fixed.items())


def test_hansen_fixing_rejects_an_unknown_strategy() -> None:
    with pytest.raises(ValueError, match="Unknown Hansen fixing strategy 'greedy'"):
        hansen_fixing(fixable_qubo(), strategy="greedy")  # type: ignore[arg-type]


def test_hansen_fixing_aggressive_handles_overflowing_bounds() -> None:
    # The computed lower bound of variable 0 is 1e308 - 2e308 = -inf, within the
    # infinite margin of 0, but its exact value -1e308 is not a tie. Variable 1
    # is an exact upper tie.
    instance = Instance(np.asarray([[1e308, -1e308], [-1e308, 0.0]]))

    with np.errstate(over="ignore"):
        check.equal(hansen_fixing(instance), {})
        check.equal(hansen_fixing(instance, strategy="aggressive"), {1: 1})


def test_hansen_fixing_aggressive_handles_overflowing_upper_bounds() -> None:
    # The mirror image: the computed upper bound of variable 0 is -1e308 + 2e308 =
    # inf, within the infinite margin of 0, but its exact value 1e308 is not a tie.
    # Variable 1 is an exact lower tie.
    instance = Instance(np.asarray([[-1e308, 1e308], [1e308, 0.0]]))

    with np.errstate(over="ignore"):
        check.equal(hansen_fixing(instance), {})
        check.equal(hansen_fixing(instance, strategy="aggressive"), {1: 0})


def test_hansen_fixing_aggressive_ignores_an_exact_tie_with_an_infinite_margin() -> None:
    # The lower bounds are exactly 1.5e308 - 1.5e308 = 0, but their magnitudes,
    # 3e308, overflow: the margins are infinite, so the ties are not fixed.
    instance = Instance(np.asarray([[1.5e308, -0.75e308], [-0.75e308, 1.5e308]]))

    with np.errstate(over="ignore"):
        bounds = HansenBounds.from_instance(instance)
        check.equal(bounds.lower.tolist(), [0.0, 0.0])
        check.is_true(np.isinf(bounds.lower_margin).all())
        check.equal(hansen_fixing(instance, strategy="aggressive"), {})


def test_hansen_bounds_margins_are_rtol_times_the_sums_of_absolute_terms() -> None:
    # Each margin is rtol = n * eps times the magnitude of its bound, the sum of the
    # absolute values of its terms: |c_i| + 2 * |sum_j min(0, Q_ij)| for the lower
    # bound, and |c_i| + 2 * sum_j max(0, Q_ij) for the upper one. Row 1 has a
    # negative diagonal, so its magnitudes need |c_i|, not c_i.
    instance = Instance(np.asarray([[1.0, -2.0, 3.0], [-2.0, -4.0, 1.0], [3.0, 1.0, 2.0]]))

    bounds = HansenBounds.from_instance(instance)

    rtol = 3 * float(np.finfo(bounds.lower.dtype).eps)
    check.equal(bounds.rtol, rtol)
    check.equal(bounds.lower.tolist(), [-3.0, -8.0, 2.0])
    check.equal(bounds.upper.tolist(), [7.0, -2.0, 10.0])
    check.equal(bounds.lower_magnitude.tolist(), [5.0, 8.0, 2.0])
    check.equal(bounds.upper_magnitude.tolist(), [7.0, 6.0, 10.0])
    check.equal(bounds.lower_margin.tolist(), [5 * rtol, 8 * rtol, 2 * rtol])
    check.equal(bounds.upper_margin.tolist(), [7 * rtol, 6 * rtol, 10 * rtol])


@pytest.mark.parametrize("seed", [633965010, 1610731958, 2402977655])
def test_hansen_fixing_aggressive_fixes_every_exact_tie(seed: int) -> None:
    # Integer coefficients make the bounds exact, so every exact tie is found.
    # The seeds are arbitrary: they give 5 to 8 ties each, and about 99% of seeds
    # give at least one. The check below guards against a seed giving none, which
    # would make the test vacuous.
    instance = random_instance(40, seed, integer=True)
    bounds = HansenBounds.from_instance(instance)
    ties_0 = bounds.lower == 0
    ties_1 = (bounds.upper == 0) & ~ties_0
    check.is_true(ties_0.any() or ties_1.any())

    fixed = hansen_fixing(instance, strategy="aggressive")

    for i in np.flatnonzero(ties_0).tolist():
        check.equal(fixed.get(i), 0)
    for i in np.flatnonzero(ties_1).tolist():
        check.equal(fixed.get(i), 1)


def test_hansen_bounds_are_read_only() -> None:
    bounds = HansenBounds.from_instance(fixable_qubo())

    for array in (
        bounds.lower,
        bounds.upper,
        bounds.lower_magnitude,
        bounds.upper_magnitude,
        bounds.lower_margin,
        bounds.upper_margin,
    ):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0.0


def test_hansen_bounds_copy_the_arrays_passed_in() -> None:
    arrays = [np.zeros(2) for _ in range(4)]

    bounds = HansenBounds(*arrays)
    for array in arrays:
        array[0] = 1.0

    check.is_false(bounds.lower.flags.writeable)
    for field in (bounds.lower, bounds.upper, bounds.lower_magnitude, bounds.upper_magnitude):
        check.equal(field.tolist(), [0.0, 0.0])


def test_apply_recursively_aggressive_solves_a_chain_of_ties() -> None:
    # Variable 0 is a lower tie, fixed to 0, and variable 1 an upper tie, fixed to
    # 1; variable 2 is then left alone with diagonal 1 + 2 * -2 = -3, fixed to 1.
    instance = Instance(np.asarray([[0.0, 0.0, 3.0], [0.0, 0.0, -2.0], [3.0, -2.0, 1.0]]))

    rule = functools.partial(hansen_fixing, strategy="aggressive")
    reduced = transforms.variable_fixing.apply_recursively(instance, rules=(rule,))

    check.equal(reduced.size, 0)
    check.equal(hansen_fixing(instance), {})


@pytest.mark.parametrize("seed", [2881004017])
def test_apply_recursively_aggressive_keeps_an_optimum(seed: int) -> None:
    rng = np.random.default_rng(seed)
    rule = functools.partial(hansen_fixing, strategy="aggressive")
    for _ in range(300):
        size = int(rng.integers(1, 7))  # Number of variables, small enough to brute-force.
        scale = float(rng.choice([1.0, 0.1]))  # 0.1: inexact coefficients
        Q = scale * rng.integers(-2, 3, (size, size)).astype(np.float64)
        instance = Instance(Q, symmetrize=True)

        reduced = transforms.variable_fixing.apply_recursively(instance, rules=(rule,))
        reduced_solution = solving.brute_force.solve(reduced)
        solution = reduced.lift(reduced_solution)
        bf_solution = solving.brute_force.solve(instance)

        check.almost_equal(solution[0].cost, bf_solution[0].cost, rel=0, abs=1e-12)


@pytest.mark.parametrize("integer", [True, False], ids=["integer", "float"])
@pytest.mark.parametrize("seed", [633965010, 1610731958, 2402977655])
@pytest.mark.parametrize("n", [7, 40])
def test_hansen_fixing_matches_reference(n: int, seed: int, *, integer: bool) -> None:
    instance = random_instance(n, seed, integer=integer)

    reduced = transforms.variable_fixing.apply(instance)
    expected = reference_apply(instance)

    check.equal(reduced.fixed_history, expected.fixed_history)
    np.testing.assert_allclose(reduced.matrix, expected.matrix, strict=True)

    fixed = hansen_fixing(instance)
    # Plain ints, in increasing order: the dict ends up JSON-encoded in the history.
    check.equal(list(fixed), sorted(fixed))
    check.is_true(all(type(i) is int and type(v) is int for i, v in fixed.items()))


def test_apply_keeps_the_optimum_of_a_near_tie() -> None:
    # The upper bound of variable 0 is exactly 2**-12: fixing it to 1 would exclude
    # the optimum.
    reduced = transforms.variable_fixing.apply(near_tie_qubo())

    check.equal(reduced.fixed_history, [{1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}])
    np.testing.assert_allclose(
        reduced.matrix, np.asarray([[2.0**-12]]), rtol=0, atol=0, strict=True
    )


def test_apply_recursively_finds_the_optimum_of_a_near_tie() -> None:
    instance = near_tie_qubo()

    reduced = transforms.variable_fixing.apply_recursively(instance)

    check.equal(reduced.fixed_history, [{1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}, {0: 0}])
    reduced_solution = solving.trivial_solution_search.solve(reduced)
    solution = transforms.variable_fixing.lift(reduced_solution, reduced)
    check.equal(solution[0].string, "0111111")


@pytest.mark.parametrize("seed", [1275482418, 2816271258, 1667717451])
@pytest.mark.parametrize("n_fixed", [0, 1, 5, 12])
def test_reduce_qubo_matches_reference(n_fixed: int, seed: int) -> None:
    instance = random_instance(12, seed, integer=False)
    original = instance.matrix.copy()
    fixed = random_fixation(12, n_fixed, seed)

    reduced = transforms.variable_fixing._reduce_qubo(instance, fixed)
    expected = reference_apply(instance, fixed)

    np.testing.assert_allclose(reduced.matrix, expected.matrix, strict=True)
    check.equal(reduced.fixed_history, expected.fixed_history)
    np.testing.assert_allclose(
        instance.matrix, original, strict=True
    )  # not inplace: input untouched


@pytest.mark.parametrize("seed", [399497325, 1357894654, 2608074856])
def test_reduce_qubo_preserves_costs_up_to_a_constant(seed: int) -> None:
    # The reduced cost of x equals the original cost of x lifted, minus the
    # cost of the fixed variables alone, which does not depend on x.
    instance = random_instance(8, seed, integer=False)
    reduced = transforms.variable_fixing._reduce_qubo(instance, random_fixation(8, 4, seed))

    all_bitstrings = np.asarray(list(itertools.product([0, 1], repeat=reduced.size)), dtype=np.int8)
    reduced_solution = Solution(bitstrings=all_bitstrings).count_once().update(reduced)
    lifted = transforms.variable_fixing.lift(reduced_solution, reduced)

    # The original and reduced costs differ by the same offset for every bitstring.
    offsets = lifted.costs - reduced_solution.costs
    expected_offsets = np.full_like(offsets, offsets[0])
    np.testing.assert_allclose(offsets, expected_offsets, strict=True)


def test_init_preserves_the_parent_instance_type() -> None:
    # __init__ deep-copies parent_instance into _parent_instance; if that
    # parent is itself a transform subclass (e.g. negative_bitflip.Instance),
    # the copy must keep that concrete type, not collapse to the base
    # qubosolver.Instance.
    instance = bipartisable_negative_qubo_for_bitflip()
    flipped_parent = transforms.negative_bitflip.apply(instance)

    wrapped = transforms.variable_fixing.Instance(flipped_parent)

    check.is_instance(wrapped._parent_instance, transforms.negative_bitflip.Instance)


def test_apply_reduces_matrix_and_records_fixed_history() -> None:
    instance = fixable_qubo()
    expected_fixed = hansen_fixing(instance)

    reduced = transforms.variable_fixing.apply(instance)

    check.is_instance(reduced, transforms.variable_fixing.Instance)
    check.equal(reduced.fixed_history, [expected_fixed])
    check.equal(len(reduced.fixed_variables), len(expected_fixed))
    check.equal(reduced.size, instance.size - len(expected_fixed))


def test_apply_is_noop_when_nothing_can_be_fixed() -> None:
    instance = unfixable_qubo()
    reduced = transforms.variable_fixing.apply(instance)

    check.equal(reduced.size, instance.size)
    check.equal(reduced.fixed_variables, {})
    np.testing.assert_allclose(reduced.matrix, instance.matrix, strict=True)


def test_apply_logs_when_instance_is_reduced_to_zero_variables(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO):
        reduced = transforms.variable_fixing.apply(fully_fixable_qubo())

    check.equal(reduced.size, 0)
    check.is_in("Variable fixing reduced the instance to zero variables.", caplog.text)


def test_apply_does_not_log_when_variables_remain(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO):
        reduced = transforms.variable_fixing.apply(fixable_qubo())

    check.not_equal(reduced.size, 0)
    check.is_not_in("Variable fixing reduced the instance to zero variables.", caplog.text)


def test_apply_recursively_fixes_until_stable() -> None:
    instance = fixable_qubo()
    reduced = transforms.variable_fixing.apply_recursively(instance)
    fixed_variables = reduced.fixed_variables

    # A further in-place pass finds nothing new: the recursion already ran
    # to a fixed point.
    transforms.variable_fixing.apply(reduced, inplace=True)
    check.equal(reduced.fixed_variables, fixed_variables)


def test_apply_recursively_with_a_wrapped_rule_only_fixes_to_zero() -> None:
    def zeros_only(instance: Instance) -> dict[int, int]:
        return {i: v for i, v in hansen_fixing(instance).items() if v == 0}

    check.equal(
        transforms.variable_fixing.apply_recursively(fixable_qubo()).fixed_history,
        [{0: 0}, {3: 1, 4: 1}],
    )
    reduced = transforms.variable_fixing.apply_recursively(fixable_qubo(), rules=(zeros_only,))
    check.equal(reduced.fixed_history, [{0: 0}])


def test_lift_reinserts_fixed_variables_and_recomputes_costs() -> None:
    instance = fixable_qubo()
    reduced = transforms.variable_fixing.apply_recursively(instance)

    reduced_solution = solving.brute_force.solve(reduced)
    restored_solution = transforms.variable_fixing.lift(reduced_solution, reduced)

    for restored in restored_solution:
        check.equal(len(restored.bitstring), instance.size)
        expected_cost = instance.cost(restored.bitstring)
        check.almost_equal(restored.cost, expected_cost)


def test_lift_is_a_copy_when_nothing_fixed() -> None:
    instance = unfixable_qubo()
    reduced = transforms.variable_fixing.apply(instance)

    sol = Solution(
        bitstrings=bitstrings.from_strings(["101"]), counts=np.asarray([1], dtype=np.int64)
    )
    sol.update(instance)
    restored = transforms.variable_fixing.lift(sol, reduced)

    np.testing.assert_allclose(restored.bitstrings, sol.bitstrings, rtol=0, strict=True)


def test_lift_when_every_variable_gets_fixed() -> None:
    # Recursive fixing can eliminate every variable, leaving a reduced
    # instance of size 0. lift() must still reinsert all fixed bits and
    # recompute a cost against the original (full-size) instance.
    instance = fully_fixable_qubo()
    reduced = transforms.variable_fixing.apply_recursively(instance)
    check.equal(reduced.size, 0)

    reduced_solution = solving.trivial_solution_search.solve(reduced)
    check.equal(len(reduced_solution), 1)
    check.equal(reduced_solution[0].string, "")
    check.equal(reduced_solution[0].cost, 0.0)
    check.equal(reduced_solution[0].count, 1)
    check.equal(reduced_solution.probabilities[0], 1.0)
    check.is_true(reduced_solution.check_consistency(instance=reduced, raise_on_failure=True))

    restored = transforms.variable_fixing.lift(reduced_solution, reduced)

    check.equal(len(restored), 1)
    check.equal(len(restored[0].string), instance.size)
    check.is_true(restored.check_consistency(instance=instance, raise_on_failure=True))


def test_lift_is_noop_on_already_empty_instance_with_trivial_solution() -> None:
    # An instance that is already size 0 needs no fixing at all
    # (fixed_history stays empty), so lift() must take the "nothing fixed"
    # early-return path and hand back reduced_solution unchanged (deep-copied)
    # -- here a single zero-length bitstring, since trivial_solution_search
    # vacuously satisfies its "all coeffs >= 0" case on an empty matrix.
    instance = Instance()
    reduced = transforms.variable_fixing.apply_recursively(instance)
    check.equal(reduced.size, 0)
    check.equal(reduced.fixed_history, [])

    reduced_solution = solving.trivial_solution_search.solve(reduced)
    check.equal(len(reduced_solution), 1)
    check.equal(reduced_solution[0].string, "")
    check.is_true(reduced_solution.check_consistency(instance=reduced, raise_on_failure=True))

    restored = transforms.variable_fixing.lift(reduced_solution, reduced)

    check.equal(len(restored), 1)
    check.equal(restored[0].string, "")
    check.is_true(restored.check_consistency(instance=instance, raise_on_failure=True))


def test_lift_is_noop_on_already_empty_instance_with_empty_solution() -> None:
    # Same already-size-0 instance, but this time the solution being lifted
    # is itself empty (no candidates at all). lift() must still take the
    # "nothing fixed" early-return path and hand back an empty solution
    # unchanged, not a fabricated single bitstring.
    instance = Instance()
    reduced = transforms.variable_fixing.apply_recursively(instance)
    check.equal(reduced.size, 0)
    check.equal(reduced.fixed_history, [])

    restored = transforms.variable_fixing.lift(Solution(), reduced)

    check.equal(len(restored), 0)
    check.is_false(bool(restored))
    check.is_true(restored.check_consistency(instance=instance, raise_on_failure=True))


def test_lift_of_empty_solution_stays_empty_even_when_variables_were_fixed() -> None:
    # Regression test: lift() used `reduced_solution.bitstrings.tolist() or
    # [[]]` to guess whether the reduced instance has 0 columns. That
    # fallback also (wrongly) triggers when reduced_solution simply has 0
    # rows, silently fabricating a fake all-zero-bits row instead of
    # propagating an empty solution. A solver finding no candidates must lift
    # to an empty solution, not a made-up one.
    instance = fixable_qubo()
    reduced = transforms.variable_fixing.apply_recursively(instance)
    check.greater(len(reduced.fixed_variables), 0)

    restored = transforms.variable_fixing.lift(Solution(), reduced)

    check.equal(len(restored), 0)
    check.is_false(bool(restored))


def test_lift_reinserts_correctly_with_partial_fixation() -> None:
    # fixable_qubo() stabilizes with 2 of 5 variables left unfixed (see its
    # docstring): this exercises the "some but not all variables fixed" path,
    # distinct from the all-fixed and none-fixed extremes covered above.
    instance = fixable_qubo()
    reduced = transforms.variable_fixing.apply_recursively(instance)
    check.equal(reduced.size, 2)

    reduced_solution = solving.brute_force.solve(reduced)
    restored = transforms.variable_fixing.lift(reduced_solution, reduced)

    check.is_true(restored.check_consistency(instance=instance, raise_on_failure=True))
    for restored_item in restored:
        check.equal(len(restored_item.string), instance.size)
        check.almost_equal(restored_item.cost, instance.cost(restored_item.bitstring))


def test_apply_does_not_alias_the_parent_instance() -> None:
    # _parent_instance must be an independent copy: mutating the caller's
    # instance after apply() must not change what lift() evaluates costs
    # against.
    instance = fixable_qubo()
    reduced = transforms.variable_fixing.apply_recursively(instance)

    instance._matrix.fill(0.0)

    reduced_solution = solving.brute_force.solve(reduced)
    restored_solution = transforms.variable_fixing.lift(reduced_solution, reduced)

    for restored in restored_solution:
        check.not_equal(restored.cost, 0.0)


def test_save_load_roundtrips_variable_fixing_state() -> None:
    # save/load must persist the fixing-specific state (fixed_history,
    # parent instance), not just the matrix inherited from the base
    # Instance.save/load.
    instance = fixable_qubo()
    reduced = transforms.variable_fixing.apply_recursively(instance)

    buffer = io.BytesIO()
    reduced.save(buffer)
    buffer.seek(0)
    loaded = transforms.variable_fixing.Instance.load(buffer)

    check.is_instance(loaded, transforms.variable_fixing.Instance)
    np.testing.assert_allclose(loaded.matrix, reduced.matrix, strict=True)
    check.equal(loaded.fixed_history, reduced.fixed_history)
    np.testing.assert_allclose(
        loaded._parent_instance.matrix, reduced._parent_instance.matrix, strict=True
    )


def test_base_instance_load_dispatches_to_variable_fixing_instance() -> None:
    # The generic Instance.load() entry point must dispatch on the tag
    # written by save(), not on the class it's called through, so loading a
    # variable_fixing.Instance via the base Instance.load() must still return
    # the full subclass (with its fixing-specific state), not collapse to a
    # plain base Instance.
    instance = fixable_qubo()
    reduced = transforms.variable_fixing.apply_recursively(instance)

    buffer = io.BytesIO()
    reduced.save(buffer)
    buffer.seek(0)
    loaded = Instance.load(buffer)

    check.is_instance(loaded, transforms.variable_fixing.Instance)
    np.testing.assert_allclose(loaded.matrix, reduced.matrix, strict=True)
    check.equal(loaded.variable_fixing.fixed_history, reduced.fixed_history)
    np.testing.assert_allclose(
        loaded.variable_fixing._parent_instance.matrix, reduced._parent_instance.matrix, strict=True
    )


def test_load_of_saved_variable_fixing_instance_can_be_lifted() -> None:
    # A round-tripped instance must remain usable end-to-end: lift() needs
    # _parent_instance and fixed_history to be restored correctly.
    instance = fixable_qubo()
    reduced = transforms.variable_fixing.apply_recursively(instance)
    reduced_solution = solving.brute_force.solve(reduced)

    buffer = io.BytesIO()
    reduced.save(buffer)
    buffer.seek(0)
    loaded = transforms.variable_fixing.Instance.load(buffer)

    restored = transforms.variable_fixing.lift(reduced_solution, loaded)
    expected = transforms.variable_fixing.lift(reduced_solution, reduced)

    np.testing.assert_allclose(restored.bitstrings, expected.bitstrings, rtol=0, strict=True)
    np.testing.assert_allclose(restored.costs, expected.costs, strict=True)
    np.testing.assert_allclose(restored.counts, expected.counts, rtol=0, strict=True)
    np.testing.assert_allclose(restored.probabilities, expected.probabilities, strict=True)


def test_save_load_roundtrips_variable_fixing_over_negative_bitflip_parent() -> None:
    # variable_fixing.Instance.save/load dispatches on the parent's actual
    # type (via type(...).save / _load_by_tag), so a parent that is itself a
    # richer subclass (e.g. negative_bitflip.Instance) must round-trip with
    # its own state (flips, offset, metrics) intact, not collapse to
    # a plain base Instance.
    instance = bipartisable_negative_qubo_for_bitflip()
    flipped_parent = transforms.negative_bitflip.apply(instance)
    reduced = transforms.variable_fixing.apply(flipped_parent)

    buffer = io.BytesIO()
    reduced.save(buffer)
    buffer.seek(0)
    loaded = transforms.variable_fixing.Instance.load(buffer)

    assert isinstance(loaded._parent_instance, transforms.negative_bitflip.Instance)
    np.testing.assert_allclose(loaded._parent_instance.matrix, flipped_parent.matrix, strict=True)
    np.testing.assert_allclose(
        loaded._parent_instance.flips, flipped_parent.flips, rtol=0, strict=True
    )
    check.equal(loaded._parent_instance._offset, flipped_parent._offset)


def test_apply_recursively_inplace() -> None:
    instance = transforms.variable_fixing.Instance(fixable_qubo())
    reduced = transforms.variable_fixing.apply_recursively(instance, inplace=True)
    check.is_(reduced, instance)
    check.equal(reduced.size, 2)


def test_fixed_history_uses_original_indices_over_several_rounds() -> None:
    # fixable_qubo(): round 1 fixes original 0; round 2 fixes reduced 2, 3, i.e.
    # original 3, 4 once variable 0 is gone.
    instance = fixable_qubo()
    reduced = transforms.variable_fixing.apply_recursively(instance)

    check.equal(reduced.fixed_history, [{0: 0}, {3: 1, 4: 1}])
    check.equal(reduced.size, 2)


@pytest.mark.parametrize(
    "fixed",
    [{-1: 0}, {5: 1}, {0: 0, 5: 1}],
    ids=["negative", "too-large", "mixed"],
)
def test_apply_rejects_out_of_range_indices(fixed: dict[int, int]) -> None:
    instance = transforms.variable_fixing.Instance(fixable_qubo())
    matrix = instance.matrix.copy()

    with pytest.raises(ValueError, match="outside range"):
        transforms.variable_fixing.apply(instance, rules=(lambda _: fixed,), inplace=True)
    np.testing.assert_allclose(instance.matrix, matrix, strict=True)
    check.equal(instance.fixed_history, [])


def test_apply_recursively_rejects_only_out_of_range_indices() -> None:
    # Used to loop forever: each pass appended an empty dict to the history.
    with pytest.raises(ValueError, match="outside range"):
        transforms.variable_fixing.apply_recursively(fixable_qubo(), rules=(lambda _: {7: 1},))


def test_fixed_history_is_a_copy() -> None:
    reduced = transforms.variable_fixing.apply_recursively(fixable_qubo())

    history = reduced.fixed_history
    history[0][1] = 1
    history.append({2: 0})
    check.equal(reduced.fixed_history, [{0: 0}, {3: 1, 4: 1}])


def test_fixed_variables_is_the_union_and_a_copy() -> None:
    reduced = transforms.variable_fixing.apply_recursively(fixable_qubo())

    fixed = reduced.fixed_variables
    check.equal(fixed, {0: 0, 3: 1, 4: 1})

    fixed[1] = 1
    check.equal(reduced.fixed_variables, {0: 0, 3: 1, 4: 1})
    check.equal(reduced.fixed_history, [{0: 0}, {3: 1, 4: 1}])


def test_lift_fills_remaining_positions_in_order() -> None:
    reduced = transforms.variable_fixing.apply_recursively(fixable_qubo())
    reduced_solution = (
        Solution(bitstrings=bitstrings.from_strings(["01", "10"])).count_once().update(reduced)
    )

    restored = transforms.variable_fixing.lift(reduced_solution, reduced)

    check.equal(bitstrings.to_strings(restored.bitstrings), ["00111", "01011"])


def test_apply_candidate_fixation_is_restored_by_lift() -> None:
    instance = unfixable_qubo()
    reduced = transforms.variable_fixing.apply_candidate(
        instance, Candidate(bitstring.from_string("10")), [2, 0]
    )
    check.equal(reduced.fixed_history, [{0: 0, 2: 1}])
    check.equal(list(reduced.fixed_history[0]), [0, 2])  # sorted by index
    check.equal(reduced.size, 1)

    reduced_solution = (
        Solution(bitstrings=bitstrings.from_strings(["1"])).count_once().update(reduced)
    )
    restored = transforms.variable_fixing.lift(reduced_solution, reduced)
    check.equal(restored[0].string, "011")
    check.almost_equal(restored[0].cost, instance.cost(restored[0].bitstring))


def test_apply_candidate_rejects_width_mismatch() -> None:
    with pytest.raises(ValueError, match="bits"):
        transforms.variable_fixing.apply_candidate(
            unfixable_qubo(), Candidate(bitstring.from_string("1")), [0, 1]
        )


def test_apply_candidate_rejects_duplicate_variables() -> None:
    with pytest.raises(ValueError, match="distinct"):
        transforms.variable_fixing.apply_candidate(
            unfixable_qubo(), Candidate(bitstring.from_string("10")), [1, 1]
        )


def test_apply_candidate_rejects_out_of_range_variables() -> None:
    with pytest.raises(ValueError, match="range"):
        transforms.variable_fixing.apply_candidate(
            unfixable_qubo(), Candidate(bitstring.from_string("10")), [0, 3]
        )


def test_lift_does_not_share_counts_with_its_input() -> None:
    instance = Instance(np.asarray([[1.0, 0.0], [0.0, -1.0]]))
    reduced_instance = transforms.variable_fixing.apply(instance)
    reduced_solution = solving.brute_force.solve(reduced_instance)

    solution = transforms.variable_fixing.lift(reduced_solution, reduced_instance)

    check.is_true(reduced_instance.fixed_variables)
    check.is_false(np.shares_memory(solution.counts, reduced_solution.counts))
