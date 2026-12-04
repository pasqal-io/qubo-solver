# Hansen fixing: design notes

`hansen_fixing` (in `variable_fixing.py`) decides which variables to fix from the bounds computed
by `HansenBounds` (in `hansen.py`). This note explains why the bounds need a margin, how the two
strategies handle ties, and what they guarantee.

## Problem

Minimise `xᵀ Q x` over `x ∈ {0, 1}ⁿ`, with `Q` symmetric. For variable `i`, write:

- `d = Q_ii`, its diagonal term;
- `N` and `P`, the sums of the negative and positive off-diagonal terms of its row.

Setting `x_i` from 0 to 1 changes the objective by `d + 2 Σ_{j≠i} Q_ij x_j`. Whatever the other
variables are, this change lies between the lower bound `ℓ = d + 2N` and the upper bound
`u = d + 2P`. Hence Hansen's criterion:

| bound | effect of setting `x_i` to 1 | fixing | optimal solutions kept |
|---|---|---|---|
| `ℓ > 0` | always increases the objective | `x_i = 0` | all |
| `u < 0` | always decreases the objective | `x_i = 1` | all |
| `ℓ = 0` | never decreases the objective | `x_i = 0` | at least one |
| `u = 0` | never increases the objective | `x_i = 1` | at least one |

The last two rows are **ties**. They are common in integer data, where many bounds cancel to
exactly 0, and fixing them can reduce an instance much further.

## Computed bounds and margins

In floating point, the computed bounds `L` and `U` differ from the exact `ℓ` and `u`. Each bound
takes at most `n` roundings, and doubling is exact, so its rounding error is at most about
`n · eps / 2` times the sum of the absolute values of its terms¹. So with:

- `rtol = n · eps`;
- the magnitudes `|d| − 2N` for `L` and `|d| + 2P` for `U`;
- the margins `m₀ = rtol · (|d| − 2N)` for `L` and `m₁ = rtol · (|d| + 2P)` for `U`;

we get `|L − ℓ| ≤ m₀` and `|U − u| ≤ m₁`, barring overflow and underflow: the factor 2 also
covers the rounding of the magnitudes and margins themselves. Comparing a bound with its margin,
rather than with 0, makes the decision robust to rounding errors. The margins scale with the
matrix, so the fixed variables do not change when the matrix is scaled by a power of 2, which is
exact, barring overflow and underflow. Other factors round the bounds and margins, and can move a
bound across its margin.

The margins only cover rounding errors, not an asymmetric matrix. An `Instance` is only symmetric
up to `np.allclose`, i.e. `|Q_ij − Q_ji|` up to about `10⁻⁸ + 10⁻⁵ |Q_ji|`, while the bounds read
row `i` alone: they use `2 Q_ij` where the objective has `Q_ij + Q_ji`. Such an asymmetry is far
larger than the margins, and can make both strategies fix a variable wrongly. For example, both
fix `x_0 = 0` on `[[1e-9, 0], [-1e-8, -1]]`, whose optimum is `(1, 1)`. So the instance should be
exactly symmetric: unless the matrix is, build it with `Instance(Q, symmetrize=True)`, which
stores `(Q + Qᵀ) / 2`, exactly symmetric and with the same objective. Symmetrizing in
`HansenBounds` instead was considered, but reading the transpose made the bounds about 2.6 times
slower at `n = 4000`.

`HansenBounds.from_instance(instance)` computes `lower` (`L`), `upper` (`U`), `lower_magnitude`
and `upper_magnitude`, and caches `rtol`, `lower_margin` (`m₀`) and `upper_margin` (`m₁`):

- **All arrays are read-only**, so that the cached margins stay consistent with the bounds.
- **The dataclass is frozen with `eq=False`**, since `==` on arrays is element-wise.
- **A margin can be infinite** when a magnitude overflows. An infinite margin would make every
  bound look like a tie, so tie detection ignores infinite margins.

¹ `eps` is the machine epsilon of float64, `np.finfo(np.float64).eps`: the gap between 1 and the
next float, `2⁻⁵² ≈ 2.2 × 10⁻¹⁶`. One rounding has a relative error of at most `eps / 2`, so
`n` roundings have at most about `n · eps / 2` (Higham's `γₙ`), half of `rtol`. numpy's pairwise
summation has a smaller error still.

## Strategies

`hansen_fixing(instance, *, strategy=...)` implements two rules:

| strategy | fixes to 0 | fixes to 1 |
|---|---|---|
| `"conservative"` (default) | `L > m₀` | `U < −m₁` |
| `"aggressive"` | `L > m₀` or `\|L\| ≤ m₀` (finite `m₀`) | `U < −m₁` or `\|U\| ≤ m₁` (finite `m₁`), if not fixed to 0 |

- **Conservative** only fixes a bound that is nonzero beyond its margin: `L > m₀` gives `ℓ > 0`,
  and `U < −m₁` gives `u < 0`. Every optimal solution is kept, barring overflow and underflow.
- **Aggressive** also fixes the bounds within their margin of 0, which may be ties. When
  `|L| ≤ m₀`, the exact bound is `ℓ ≥ L − m₀ ≥ −2m₀`, so fixing `x_i = 0` increases the optimum by
  at most `2m₀`. Likewise, fixing `x_i = 1` when `|U| ≤ m₁` costs at most `2m₁`. Exact ties cost
  nothing. Tie detection ignores infinite margins, and 0 wins when both bounds would fix the
  variable, which only happens on a zero row, where both values are optimal.

**A third rule, "more likely", is not implemented.** It would fix to 0 if `L ≥ 0` and to 1 if
`U ≤ 0`, following the computed sign. Its worst-case cost is about `m` instead of `2m`, and it
needs no margins at all. It loses nothing on integer data, where ties are exact².

² Integer sums are exact only while `2n · max|Q| ≤ 2⁵³`.

## Guarantees

The guarantees above hold for a single round, barring overflow and underflow. Beyond that:

- **The costs of aggressive fixing add up** over the fixed variables.
- **`apply_recursively` adds the rounding of the reductions.** Fixing `x_k = 1` folds `2 Q_ik` into
  the diagonal of each remaining variable `i`, with a rounding error that the margins of the next
  rounds do not see. When the fold cancels, the error can exceed those margins. For example, with
  `Q = [[0.02, −0.42, −0.08, 0.49], [−0.42, −10, 0, 0], [−0.08, 0, −10, 0], [0.49, 0, 0, −10]]`, the
  first round fixes variables 1 to 3 to 1, and leaves `x_0` with a computed diagonal of
  `−1.73 × 10⁻¹⁷`, whose exact value is `+1.04 × 10⁻¹⁷`. Even the conservative strategy then fixes `x_0 = 1`, which
  misses the optimum by `10⁻¹⁷`. Plain Hansen fixing did the same.

So over several rounds, both strategies fix variables exactly only up to the precision of
float64 on the coefficients involved. Tracking the rounding errors of the reductions, or folding exactly, was considered and
judged not worth its complexity.

## Alternatives considered

- **Exact tie detection**, summing the bounds exactly, either with `math.fsum` per row or with a
  vectorized numpy sum split on an exact power-of-two grid. Exactness is overkill: the margin
  already bounds the cost of fixing a near-tie. Both are also slower, about 3 to 6 times the plain
  computation at `n = 4000`, and the numpy version is much more complex.
- **A tolerance for noise in the data.** `rtol` only bounds rounding errors, so it stays internal.
  A data tolerance would be a separate parameter, or a custom `Rule` such as a
  `tolerant_hansen_fixing` that uses `max(margin, tol · magnitude)`, with 0 winning on a zero row.

## Performance

Both strategies cost the same as plain Hansen fixing, the version before ties were supported.
The O(n²) copy of the matrix and the two masked row sums dominate the time. The extra masks of
the aggressive strategy are O(n).

The table gives the minimum time of 15 runs and the number of variables fixed, on a noisy
machine. The "integer ties" matrices are sparse integer matrices built so that a third of the
rows have `L = 0` and another third `U = 0`. The "dense float" matrices are symmetric Gaussian
matrices.

| n | matrix | plain Hansen | conservative | aggressive |
|---|---|---|---|---|
| 500 | integer ties | 0.28 ms · 33 fixed | 0.30 ms · 33 fixed | 0.36 ms · 386 fixed |
| 500 | dense float | 0.33 ms · 0 | 0.34 ms · 0 | 0.35 ms · 0 |
| 4000 | integer ties | 70.0 ms · 0 | 66.6 ms · 0 | 71.3 ms · 2666 fixed |
| 4000 | dense float | 67.6 ms · 0 | 68.4 ms · 0 | 67.8 ms · 0 |

Conservative returns exactly what plain Hansen fixing returns on every instance.
