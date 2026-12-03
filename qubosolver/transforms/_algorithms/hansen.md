# Hansen fixing: design notes

`hansen_fixing` (in `variable_fixing.py`) decides which variables to fix from the bounds computed
by `HansenBounds` (in `hansen.py`). This note explains why the bounds need a margin, which
combinations of bounds can occur, and how the two strategies handle ties.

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

In floating point, the computed bounds `L` and `U` differ from the exact `ℓ` and `u`. The rounding
error of a sum of `n` terms is at most about `n · eps` times the sum of the absolute values of the
terms¹. So with:

- `rtol = n · eps`;
- the magnitudes `|d| − 2N` for `L` and `|d| + 2P` for `U`;
- the margins `m₀ = rtol · (|d| − 2N)` for `L` and `m₁ = rtol · (|d| + 2P)` for `U`;

we get `|L − ℓ| ≤ m₀` and `|U − u| ≤ m₁`. Comparing a bound with its margin, rather than with 0,
makes the decision robust to rounding errors. The margins scale with the matrix, so the fixed
variables do not change when the matrix is scaled by a power of 2, which is exact. Other factors
round the bounds and margins, and can move a bound across its margin.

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
`n · eps` is about twice the textbook bound `(n − 1) · eps / 2` for a recursive sum. numpy's
pairwise summation has a smaller error still.

## Case analysis

### The 5 states of a bound

For `L`, with margin `m₀` (and likewise for `U`, with `m₁`):

| state | condition | meaning |
|---|---|---|
| `< 0` | `L < −m₀` | negative beyond the margin: `ℓ < 0` is proven |
| `~0⁻` | `−m₀ ≤ L < 0` | negative, but within the margin of 0 |
| `0` | `L = 0` | exactly 0 |
| `~0⁺` | `0 < L ≤ m₀` | positive, but within the margin of 0 |
| `> 0` | `L > m₀` | positive beyond the margin: `ℓ > 0` is proven |

`~` means within the margin of 0, and the superscript gives the computed sign. In the three middle
states, the interval `[L − m₀, L + m₀]` of the exact bound contains 0: the bound may be a tie.

### The 25 combinations

Only 10 of the 25 combinations of (L, U) can occur. A bound can be `~0⁻` or `~0⁺` only when `d`
cancels against the off-diagonal sum. For `L` that needs `d > 0`, which makes `U` clearly
positive. For `U` it needs `d < 0`, which makes `L` clearly negative. The
[proofs](#proofs-of-the-impossible-combinations) are at the end, numbered (1) to (7).

For each combination, the table gives:

- **exact choice**: the values the variable can be fixed to while keeping an optimal solution.
  `A | B` means it is `A` or `B`, depending on where the exact bound lies within the margin;
- **more likely**: the best guess of the exact choice, from the computed signs;
- **conservative**, **aggressive**: what each strategy fixes (— for not fixed).

| # | L | U | exact choice | more likely | conservative | aggressive | why |
|---|---|---|---|---|---|---|---|
| 1 | < 0 | < 0 | {1} | {1} | 1 | 1 | proven: u < 0 |
| 2 | < 0 | ~0⁻ | {1} \| {} | {1} | — | 1 | possible tie on u; the computed sign agrees with 1 |
| 3 | < 0 | 0 | {1} \| {} | {1} | — | 1 | possible tie on u; a computed 0 is usually an exact 0³ |
| 4 | < 0 | ~0⁺ | {1} \| {} | {} | — | 1 | possible tie on u; the computed sign disagrees with 1 |
| 5 | < 0 | > 0 | {} | {} | — | — | proven: ℓ < 0 < u, so neither value can be fixed |
| 6 | ~0⁻ | < 0 | n/a | n/a | n/a | n/a | impossible: see (5) and (6) |
| 7 | ~0⁻ | ~0⁻ | n/a | n/a | n/a | n/a | impossible: see (5) and (6) |
| 8 | ~0⁻ | 0 | n/a | n/a | n/a | n/a | impossible: see (5) |
| 9 | ~0⁻ | ~0⁺ | n/a | n/a | n/a | n/a | impossible: see (5) and (6) |
| 10 | ~0⁻ | > 0 | {0} \| {} | {} | — | 0 | possible tie on ℓ; the computed sign disagrees with 0 |
| 11 | 0 | < 0 | n/a | n/a | n/a | n/a | impossible: see (6) |
| 12 | 0 | ~0⁻ | n/a | n/a | n/a | n/a | impossible: see (6) |
| 13 | 0 | 0 | {0, 1} | {0, 1} | — | 0 | proven: zero row, see (7); both values are optimal, 0 by tie-break |
| 14 | 0 | ~0⁺ | n/a | n/a | n/a | n/a | impossible: see (6) |
| 15 | 0 | > 0 | {0} \| {} | {0} | — | 0 | possible tie on ℓ; a computed 0 is usually an exact 0³ |
| 16 | ~0⁺ | < 0 | n/a | n/a | n/a | n/a | impossible: see (5) and (6) |
| 17 | ~0⁺ | ~0⁻ | n/a | n/a | n/a | n/a | impossible: see (5) and (6) |
| 18 | ~0⁺ | 0 | n/a | n/a | n/a | n/a | impossible: see (5) |
| 19 | ~0⁺ | ~0⁺ | n/a | n/a | n/a | n/a | impossible: see (5) and (6) |
| 20 | ~0⁺ | > 0 | {0} \| {} | {0} | — | 0 | possible tie on ℓ; the computed sign agrees with 0 |
| 21 | > 0 | < 0 | n/a | n/a | n/a | n/a | impossible: see (5) and (6) |
| 22 | > 0 | ~0⁻ | n/a | n/a | n/a | n/a | impossible: see (5) and (6) |
| 23 | > 0 | 0 | n/a | n/a | n/a | n/a | impossible: see (5) |
| 24 | > 0 | ~0⁺ | n/a | n/a | n/a | n/a | impossible: see (5) and (6) |
| 25 | > 0 | > 0 | {0} | {0} | 0 | 0 | proven: ℓ > 0 |

How "more likely" is guessed on the possible ties:

- **Lines 2, 4, 10 and 20** follow the computed sign, assuming the rounding error is as likely
  on either side.
- **Lines 3 and 15** cannot: the interval around a computed 0 is symmetric. Here `d + 2P` (or
  `d + 2N`) may have cancelled with a rounded sum, but in practice an exact 0 comes from data
  where the bound really is 0 and the sums are exact, such as integer data³. So the guess is the
  tie.

³ Integer sums are exact only while `2n · max|Q| ≤ 2⁵³`.

## Strategies

`hansen_fixing(instance, *, strategy=...)` implements two rules:

| strategy | fixes to 0 | fixes to 1 | lines fixed | guarantee |
|---|---|---|---|---|
| `"conservative"` (default) | `L > m₀` | `U < −m₁` | 1, 25 | every optimal solution is kept |
| `"aggressive"` | `L > m₀` or `\|L\| ≤ m₀` | `U < −m₁` or `\|U\| ≤ m₁` | every possible line but 5 | at least one optimal solution is kept, up to rounding errors |

Details of the aggressive strategy:

- **Infinite margins are ignored** in the tie conditions `|L| ≤ m₀` and `|U| ≤ m₁`.
- **0 wins on a zero row** (line 13), the only case where both tie conditions hold.
- **Cost:** when `|L| ≤ m₀`, the exact bound is `ℓ ≥ L − m₀ ≥ −2m₀`, so fixing `x_i = 0`
  increases the optimum by at most `2m₀`. Likewise, fixing `x_i = 1` when `|U| ≤ m₁` costs at
  most `2m₁`. The worst case comes from lines 4 and 10, where the fixing goes against the
  computed sign. These costs are per variable, and add up over the fixed variables, including
  over the rounds of `apply_recursively`. Exact ties cost nothing, even together.

**A third rule, "more likely", is not implemented.** It would fix to 0 if `L ≥ 0` and to 1 if
`U ≤ 0`. It skips lines 4 and 10, so its worst-case cost is about `m` instead of `2m`, and it
needs no margins at all: an overflowed bound still has the right sign, since a sum of terms of
the same sign only overflows when its exact value does. It loses nothing on integer data, where
ties are exact.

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

## Proofs of the impossible combinations

Throughout, `N`, `P`, `L`, `U`, `m₀`, `m₁` are the computed values.

**Assumptions:**

- all values are finite (no overflow);
- subnormals are not flushed to zero;
- `rtol ≤ 1/2`, i.e. `n · eps ≤ 1/2`, which holds for any realistic size².

[When the assumptions break](#when-the-assumptions-break), the fixings stay safe or nearly so.

**Facts about rounding:**

- **Rounding keeps order**: if `x ≤ y`, then `x` rounded is `≤ y` rounded. In particular a sum of
  terms `≤ 0` is `≤ 0` and no larger than any of its terms, however it is rounded (in any
  summation order), so `N ≤ 0`, and likewise `P ≥ 0`.
- **Doubling keeps the sign**: doubling is exact, so `2N ≤ 0` and `2P ≥ 0`, with equality only
  if `N = 0` and `P = 0` respectively.
- **Rounding is symmetric**: `−x` rounded is the opposite of `x` rounded.

² With `eps = 2⁻⁵²`, `n · eps ≤ 1/2` means `n ≤ 2⁵¹ ≈ 2.3 × 10¹⁵`, and a dense float64 matrix
of that size would take about `8 n² ≈ 4 × 10³¹` bytes, i.e. 4 × 10¹⁹ TB. For `n = 10⁵`
(an 80 GB matrix), `n · eps ≈ 2.2 × 10⁻¹¹`.

### (1) Lemma: a bound without cancellation is 0 or clearly nonzero

Cancellation means that `d` and the off-diagonal sum have opposite signs: `d > 0` in
`L = d + 2N` (as `N ≤ 0`), and `d < 0` in `U = d + 2P` (as `P ≥ 0`). Without it:

    if d ≤ 0, then L = 0 or L < −m₀
    if d ≥ 0, then U = 0 or U > m₁

*Proof.* Take `d ≤ 0`. `L` rounds `d + 2N`, a sum of two terms `≤ 0`, so `L ≤ 0`. Its magnitude
rounds `|d| − 2N = −(d + 2N)`, so by symmetry it is exactly `−L = |L|`, and `m₀` is `rtol · |L|`
rounded. With `rtol ≤ 1/2`, that is strictly below `|L|` unless `L = 0`. The case `d ≥ 0` is the
mirror image.

### (2), (3), (4) The sign of `d` decides

- **(2) `d < 0`:** `L ≤ d < 0` since rounding keeps order, so by (1) `L < −m₀`.
  Only lines 1 to 5 remain.
- **(3) `d > 0`:** likewise `U ≥ d > 0`, so by (1) `U > m₁`. Only lines 5, 10, 15, 20 and 25
  remain.
- **(4) `d = 0`:** `L = 2N ≤ 0` and `U = 2P ≥ 0`, so by (1) `L` is `0` or `< −m₀`, and `U` is
  `0` or `> m₁`. Only lines 3, 5, 13 and 15 remain.

Together these are the 10 possible lines. The other 15 never occur.

### (5), (6) The same result, read per bound

- **(5)** If `L` is `~0⁻`, `~0⁺` or `> 0`, then `U` is `> 0`. This rules out lines 6 to 9,
  16 to 19 and 21 to 24.

  *Proof.* If `d ≤ 0`, (1) gives `L = 0` or `L < −m₀`, both excluded, so `d > 0`. (3) then gives
  `U > m₁`.
- **(6)** Likewise, if `U` is `< 0`, `~0⁻` or `~0⁺`, then `L` is `< 0`. This rules out lines 6,
  7, 9, 11, 12, 14, 16, 17, 19, 21, 22 and 24.

  *Proof.* If `d ≥ 0`, (1) gives `U = 0` or `U > m₁`, both excluded, so `d < 0`. (2) then gives
  `L < −m₀`.

### (7) `L = U = 0` only on a zero row

By (2) and (3), `L = 0` excludes `d < 0` and `U = 0` excludes `d > 0`, so `d = 0`. Then
`L = 2N` and `U = 2P`, so `N = P = 0` since doubling keeps the sign. A sum of terms `≥ 0` is at
least as large as each of them, so `P = 0` forces every positive off-diagonal term to be 0, and
likewise `N = 0` for the negative ones. Conversely, a zero row gives `L = U = 0` with no
rounding at all.

So on line 13 the exact bounds are `ℓ = u = 0` too: the objective does not depend on the
variable, and both values are optimal.

### When the assumptions break

`hansen_fixing` does not rely on the impossible combinations: it fixes from the conditions on the
bounds and margins alone. Its only reliance on the proofs is that a variable is never both fixed
to 0 and fixed to 1:

- **Conservative:** `L > m₀` and `U < −m₁` cannot both hold, since `L ≤ U`. Rounding keeps order,
  and `2N ≤ 0 ≤ 2P`, so this needs none of the assumptions.
- **Aggressive:** `near_0` is excluded from the fixings to 1. Two overlaps remain, and both need
  `rtol > 1/2`:
  - `L > m₀` with `|U| ≤ m₁` (lines 22 to 24): when `L > 0`, `d > 0`, so `U` and its magnitude are
    the same computation, and `m₁ ≤ U / 2 < U`.
  - `|L| ≤ m₀` with `U < −m₁` (line 6; lines 11 and 16 would need `L > U`): when `U < 0`, `d < 0`, so the magnitude of `L` is `−L`, and
    `m₀ ≤ |L| / 2 < |L|`, as `L ≤ U < 0`.

If an assumption breaks:

| assumption broken | what happens | impact |
|---|---|---|
| overflow | the margin is infinite, so neither the proven tests nor the tie tests, which ignore infinite margins, pass | fixings missed, none wrong |
| subnormals flushed to zero | subnormal inputs read as 0, tiny results flushed to 0, so impossible lines can occur, e.g. a row of subnormals looks like a zero row | a fixing may increase the optimum by about `10⁻³⁰⁸`, even with the conservative strategy |
| `rtol > 1/2` | every bound looks like a tie, and a variable proven to be 0 can be fixed to 1 | a real error, but it needs `n > 2⁵¹` |

The proofs also assume round-to-nearest, the default rounding mode, through the symmetry of
rounding. Under a directed rounding mode, `L` and its magnitude may differ by one ulp, and lemma
(1) still holds thanks to the slack of `rtol ≤ 1/2`.
