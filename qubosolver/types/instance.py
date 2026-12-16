# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

r"""QUBO problem instances.

An [`Instance`][qubosolver.types.instance.Instance] wraps a symmetric square coefficient matrix
``Q`` and defines the QUBO objective to minimize:

$$\\text{cost}(x) = x^T Q x, \\quad x \\in \\{0, 1\\}^n$$
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, ClassVar, TypeVar

import numpy as np

from qubosolver._io import utils as io_utils

from ._enums import _DensityType

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Self

    from numpy.typing import NDArray

    from qubosolver._io.utils import FileLike, Stream
    from qubosolver.transforms import negative_bitflip, variable_fixing, zeroing
    from qubosolver.types.solution import Solution


_InstanceT = TypeVar("_InstanceT", bound="Instance")


class Instance:
    r"""A single QUBO problem instance.

    Wraps a symmetric square matrix $Q$ and exposes helpers for
    evaluation, serialization, and introspection.  The objective to minimize is:

    $$\\text{cost}(x) = x^T Q x, \\quad x \\in \\{0, 1\\}^n$$

    Args:
        matrix: Symmetric matrix $Q$ of shape ``(n, n)``.
            Defaults to an empty ``(0, 0)`` zero matrix, which represents
            a trivial problem with no variables.
        symmetrize: If true, replace ``matrix`` by ``(Q + Q^T) / 2``, which leaves
            the cost $x^T Q x$ unchanged. If false (default), a non-symmetric
            matrix raises [`ValueError`][].

    Note:
        With ``symmetrize=True``, the instance stores and uses the symmetrized
        matrix, not the original one: [`matrix`][] returns ``(Q + Q^T) / 2``.
    """

    def __init__(
        self,
        matrix: NDArray[np.float64] | None = None,
        *,
        symmetrize: bool = False,
    ) -> None:
        """Wrap `matrix` as a QUBO instance.

        Raises:
            ValueError: If `matrix` is not symmetric and `symmetrize` is false.
        """
        if matrix is None:
            matrix = np.zeros((0, 0))
        elif symmetrize:
            matrix = (matrix + matrix.T) / 2
        elif not np.allclose(matrix, matrix.T):
            msg = "QUBO matrix must be symmetric; pass `symmetrize=True` to use (Q + Q^T) / 2."
            raise ValueError(msg)
        self._matrix: NDArray[np.float64] = matrix

    @property
    def size(self) -> int:
        """Number of binary variables in the QUBO problem."""
        return int(self.matrix.shape[0])

    def __len__(self) -> int:
        """Number of binary variables in the QUBO problem (same as [`size`][])."""
        return self.size

    def copy(self) -> Self:
        """Return a deep copy of this instance."""
        return copy.deepcopy(self)

    @property
    def matrix(self) -> NDArray[np.float64]:
        """The QUBO symmetric matrix.

        Returns:
             QUBO symmetric matrix of shape ``(size, size)``.

        Raises:
            AssertionError: If the internal matrix is not 2-D or not square.
        """
        assert self._matrix.ndim == 2  # nosec B101  # noqa: PLR2004 (2-D matrix)
        assert self._matrix.shape[0] == self._matrix.shape[1]  # nosec B101
        return self._matrix

    @property
    def _max_off_diag(self) -> float:
        """Maximum absolute value among all off-diagonal entries of [`matrix`][].

        Used internally to normalise the coefficient matrix before embedding or
        solving.  Off-diagonal entries are identified via a boolean mask that
        excludes the main diagonal.

        Raises:
            RuntimeError: If [`size`][] is less than 2, since there are then no
                off-diagonal entries and the maximum is undefined.
        """
        mask = ~np.eye(self.size, dtype=bool)
        off_diag = self.matrix[mask]
        if off_diag.size == 0:
            msg = (
                "_max_off_diag is undefined for an instance with no off-diagonal entries "
                f"(size={self.size})."
            )
            raise RuntimeError(msg)
        return float(off_diag.max())

    def is_diagonal(self) -> bool:
        """Whether every off-diagonal coefficient of [`matrix`][] is 0.

        True for instances of size 0 and 1. A diagonal instance has no coupling: each
        variable is independent.
        """
        m = self.matrix
        # Every nonzero is on the diagonal. Unlike masking or comparing with
        # `m.diagonal().diag()`, this allocates no (size, size) temporary.
        return int(np.count_nonzero(m)) == int(np.count_nonzero(m.diagonal()))

    def is_trivial(self) -> bool:
        """Whether the optimum can be read off the coefficients without any search.

        True when all coefficients are non-negative, all are non-positive, or the
        instance is diagonal (see [`is_diagonal`][]). In that case, solve it with
        [`trivial_solution_search.solve`][qubosolver.solving.classical.trivial_solution_search.solve]
        rather than embedding or searching.
        """
        return _trivial_optimum(self) is not None

    def cost(self, solution: NDArray[np.int8]) -> float:
        """Compute the QUBO objective $x^T Q x$ for a candidate solution $x$.

        Args:
            solution: Binary vector $x$ of shape ``(size,)``.

        Returns:
            Scalar cost value.
        """
        # Import here to avoid circular imports
        from qubosolver.utils import _costs  # noqa: PLC0415 (import cycle)

        cost = _costs.quadratic_cost(solution, self.matrix)
        assert type(cost) is float  # nosec B101
        return cost

    def lift(
        self,
        solution: Solution,
        *,
        recursive: bool = True,  # noqa: ARG002 (no parent to recurse into)
    ) -> Solution:
        """Map a solution of this instance back onto the original problem.

        A transform-specific subclass (e.g.
        [`variable_fixing.Instance`][qubosolver.transforms.variable_fixing.Instance])
        undoes its own transform, then, if `recursive`, lifts the result through its
        parent instance. A chain of transforms is thus undone in one call, down to the
        first plain [`Instance`][qubosolver.Instance], whose `lift` returns a copy of
        `solution`. Every subclass must override this method (checked when the
        subclass is defined).

        Args:
            solution: Solution obtained by solving this instance.
            recursive: If true (default), undo the whole chain of transforms. If false,
                undo only the transform of this instance, mapping `solution` onto its
                direct parent. Ignored by a plain [`Instance`][qubosolver.Instance].

        Returns:
            A new solution for the original problem, or for the direct parent if
                `recursive` is false.

        Example:
            ```python
            from qubosolver.solving import brute_force
            from qubosolver.transforms import negative_bitflip, variable_fixing, zeroing

            reduced = variable_fixing.apply_recursively(instance)
            flipped = negative_bitflip.apply(reduced)
            zeroed = zeroing.apply(flipped)
            zeroed_solution = brute_force.solve(zeroed)
            solution = zeroed.lift(zeroed_solution)
            ```
        """
        return solution.copy()

    def subinstance(self, variables: Sequence[int]) -> Instance:
        """Exact sub-instance on a subset of the variables.

        Keeps the rows and columns of `variables`, in the given order: variable
        *i* of the sub-instance is `variables[i]` of this instance. Couplings to
        the other variables are dropped.

        Args:
            variables: Distinct variable indices, in `range(size)`.

        Returns:
            A plain [`Instance`][] (also when called on a subclass, which carries
                no provenance).

        Raises:
            ValueError: If `variables` contains duplicates or out-of-range indices.
        """
        if len(set(variables)) != len(variables):
            msg = f"Variables must be distinct, got {variables}."
            raise ValueError(msg)
        if any(not 0 <= v < self.size for v in variables):
            msg = f"Variables must be in range({self.size}), got {variables}."
            raise ValueError(msg)
        index = np.asarray(variables, dtype=np.int64)
        sub = self.matrix[np.ix_(index, index)]
        return Instance(sub)

    @classmethod
    def _tag(cls) -> str:
        """Type tag written first by [`save`][] and checked first by [`load`][].

        Derived from the class's fully-qualified name, so subclasses never
        need to hand-write a duplicate string. Lets a stream be
        self-describing: [`load`][] fails fast with a clear error when handed
        a stream produced by a different `Instance` subclass, instead of
        misinterpreting its bytes as its own state.
        """
        return f"{cls.__module__}.{cls.__qualname__}"

    _registry: ClassVar[dict[str, type[Instance]]] = {}
    """Tag -> `Instance` subclass, populated by [`__init_subclass__`][] for [`load`][] to
    dispatch on."""

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Check that `cls` overrides [`lift`][], then register it under its `_tag`.

        The base [`lift`][] returns the solution unchanged, which is wrong for a
        subclass carrying a transform: requiring the override catches a missing
        one when the class is defined, not when `lift` silently returns a wrong
        solution.

        Registration is automatic, so a new `Instance` subclass never needs to be
        added to a separate registry by hand, and lets [`load`][] dispatch to it.

        Raises:
            TypeError: If `cls` does not override [`lift`][], directly or through
                a parent subclass. `cls` is then not registered.
        """
        super().__init_subclass__(**kwargs)
        if cls.lift is Instance.lift:
            msg = f"{cls.__module__}.{cls.__qualname__} must override Instance.lift()."
            raise TypeError(msg)
        Instance._registry[cls._tag()] = cls

    def _write_body(self, f: Stream[bytes]) -> None:
        """Write this instance's state to `f`, without any type tag.

        The base implementation writes only [`matrix`][]. Subclasses that
        carry extra state override this to write that state too (typically
        after calling `super()._write_body(f)`).
        """
        # Length-prefixed framing lets multiple objects be stored contiguously in the
        # same stream.
        io_utils.save_array(f, self.matrix)

    @classmethod
    def _read_body(cls, f: Stream[bytes]) -> Instance:
        """Read an instance of `cls` back from `f`, without any type tag.

        The base implementation reads only [`matrix`][]. Subclasses that
        override [`_write_body`][] to write extra state override this to
        read it back in the same order.

        Note:
            Pickled payloads are refused, to prevent arbitrary code execution from
            untrusted files.
        """
        return Instance(io_utils.load_array(f))

    def save(self, file_like: FileLike[bytes]) -> None:
        """Serialize this instance to ``file_like``, tagged with its type.

        Args:
            file_like: Destination — a file path ([`str`][] or [`os.PathLike`][]),
                or a binary-writable [`typing.IO`][] stream.

        Example:
            ```python
            from pathlib import Path

            with Path("instance.bin").open("wb") as f:
                instance.save(f)
            ```
        """
        with io_utils.open(file_like, "wb") as f:
            io_utils.save_header(f)
            io_utils.save_string(f, self._tag())
            self._write_body(f)

    @classmethod
    def load(cls, file_like: FileLike[bytes]) -> Self:
        """Deserialize an [`Instance`][] previously saved with [`save`][].

        Called on the base class [`qubosolver.Instance`][], it loads any instance with
        automatic dispatch.

        Called on a subclass (e.g.
        [`variable_fixing.Instance.load(f)`][qubosolver.transforms.variable_fixing.Instance.load]),
        it additionally requires the loaded `Instance` to be an instance of that subclass
        (raising [`TypeError`][] otherwise).

        Args:
            file_like: Source file path or readable binary file object,
                as produced by [`save`][].

        Returns:
            A new instance of whichever concrete type wrote the tag.

        Raises:
            ValueError: If the stream is not a qubosolver file, or if its type
                tag is missing or unrecognized.
            TypeError: If the loaded instance's type is not `cls` or a subclass thereof.

        Example:
            ```python
            from pathlib import Path
            from qubosolver import Instance
            from qubosolver.transforms import variable_fixing

            file = Path("instance.bin")
            instance = variable_fixing.Instance(Instance())

            with file.open("wb") as f:
                instance.save(f)

            # Three ways to load it back, from least to most strict:
            with file.open("rb") as f:
                loaded = Instance.load(f)                  # accepts any Instance subtype
                # loads, then narrows (fails after loading)
                loaded = Instance.load(f).variable_fixing
                loaded = variable_fixing.Instance.load(f)  # narrows first (fails before loading)
            ```
        """
        with io_utils.open(file_like, "rb") as f:
            io_utils.load_header(f)
            tag = io_utils.load_string(f)
            target_cls = Instance._registry.get(tag)
            if target_cls is None:
                msg = f"Cannot load Instance: unrecognized type tag {tag!r}."
                raise ValueError(msg)
            instance = target_cls._read_body(f)
        if not isinstance(instance, cls):
            msg = (
                f"Cannot load {cls.__module__}.{cls.__qualname__}: "
                f"stream contains a {type(instance).__module__}.{type(instance).__qualname__}."
            )
            raise TypeError(msg)
        return instance

    def _narrow(self, cls: type[_InstanceT]) -> _InstanceT:
        """Narrow ``self`` to a transform-specific `Instance` subclass.

        Shared implementation for convenience properties (`variable_fixing`,
        `zeroing`, `negative_bitflip`) that let call sites avoid
        ``assert isinstance(instance, <transform>.Instance)`` boilerplate before
        using a method specific to that subclass. These properties exist purely
        to satisfy static type checkers (mypy) and enable IDE code completion —
        the runtime `isinstance` check and the `TypeError` here just mirror the
        guarantee that the `assert` would otherwise provide.

        Raises:
            TypeError: If ``self`` is not an instance of *cls*.
        """
        if not isinstance(self, cls):
            msg = f"Expected a {cls.__module__}.{cls.__qualname__}, got {type(self).__name__}."
            raise TypeError(msg)
        return self

    @property
    def variable_fixing(self) -> variable_fixing.Instance:
        """View of this instance as a variable-fixing instance.

        Convenience property to avoid the boilerplate of
        ``assert isinstance(instance, variable_fixing.Instance)`` before calling
        a method specific to that subclass. It exists purely to satisfy static
        type checkers (mypy) and enable IDE code completion — the runtime
        [`isinstance`][] check and the [`TypeError`][] below just mirror the guarantee that
        the [`assert`](https://docs.python.org/3/reference/simple_stmts.html#index-18)
        would otherwise provide.

        Returns:
            This instance, narrowed to the variable-fixing subclass.

        Raises:
            TypeError: If this instance is not a
                [`variable_fixing.Instance`][qubosolver.transforms.variable_fixing.Instance].
        """
        from qubosolver.transforms import variable_fixing  # noqa: PLC0415 (import cycle)

        return self._narrow(variable_fixing.Instance)

    @property
    def zeroing(self) -> zeroing.Instance:
        """View of this instance as a zeroing instance.

        Convenience property to avoid the boilerplate of
        ``assert isinstance(instance, zeroing.Instance)`` before calling
        a method specific to that subclass. It exists purely to satisfy static
        type checkers (mypy) and enable IDE code completion — the runtime
        [`isinstance`][] check and the [`TypeError`][] below just mirror the guarantee that
        the [`assert`](https://docs.python.org/3/reference/simple_stmts.html#index-18)
        would otherwise provide.

        Returns:
            This instance, narrowed to the zeroing subclass.

        Raises:
            TypeError: If this instance is not a
                [`zeroing.Instance`][qubosolver.transforms.zeroing.Instance].
        """
        from qubosolver.transforms import zeroing  # noqa: PLC0415 (import cycle)

        return self._narrow(zeroing.Instance)

    @property
    def negative_bitflip(self) -> negative_bitflip.Instance:
        """View of this instance as a negative-bitflip instance.

        Convenience property to avoid the boilerplate of
        ``assert isinstance(instance, negative_bitflip.Instance)`` before calling
        a method specific to that subclass. It exists purely to satisfy static
        type checkers (mypy) and enable IDE code completion — the runtime
        [`isinstance`][] check and the [`TypeError`][] below just mirror the guarantee that
        the [`assert`](https://docs.python.org/3/reference/simple_stmts.html#index-18)
        would otherwise provide.

        Returns:
            This instance, narrowed to the negative-bitflip subclass.

        Raises:
            TypeError: If this instance is not a
                [`negative_bitflip.Instance`][qubosolver.transforms.negative_bitflip.Instance].
        """
        from qubosolver.transforms import negative_bitflip  # noqa: PLC0415 (import cycle)

        return self._narrow(negative_bitflip.Instance)


# __init_subclass__ registers every subclass, but never fires for Instance
# itself, so it must be registered here explicitly.
Instance._registry[Instance._tag()] = Instance


# Density classification thresholds — half-open intervals [lo, hi).
# The HIGH bracket is closed on the right to include a fully dense matrix (1.0).
_SPARSE_THRESHOLD: tuple[float, float] = (0.0, 0.3)  # [0.0, 0.3)
_MEDIUM_THRESHOLD: tuple[float, float] = (0.3, 0.7)  # [0.3, 0.7)
_HIGH_THRESHOLD: tuple[float, float] = (0.7, 1.0)  # [0.7, 1.0]


def _classify_density(density: float) -> _DensityType:
    """Map a density value to a :class:`~._DensityType` category.

    The boundaries follow half-open intervals so that every value in
    ``[0.0, 1.0]`` maps to exactly one category:

    +-----------+------------------+
    | Category  | Range            |
    +===========+==================+
    | SPARSE    | ``[0.0, 0.3)``   |
    +-----------+------------------+
    | MEDIUM    | ``[0.3, 0.7)``   |
    +-----------+------------------+
    | HIGH      | ``[0.7, 1.0]``   |
    +-----------+------------------+

    Args:
        density: Non-zero ratio in ``[0.0, 1.0]`` as returned by
            `_calculate_density`.

    Returns:
        Corresponding :class:`~._DensityType` member.

    Raises:
        ValueError: If *density* falls outside ``[0.0, 1.0]`` (e.g. negative
            values or values greater than 1).
    """
    if _SPARSE_THRESHOLD[0] <= density < _SPARSE_THRESHOLD[1]:
        return _DensityType.SPARSE
    if _MEDIUM_THRESHOLD[0] <= density < _MEDIUM_THRESHOLD[1]:
        return _DensityType.MEDIUM
    if _HIGH_THRESHOLD[0] <= density <= _HIGH_THRESHOLD[1]:
        return _DensityType.HIGH
    msg = f"Density {density} is outside the defined thresholds."
    raise ValueError(msg)


def _calculate_density(m: NDArray[np.float64]) -> float:
    """Compute the fraction of non-zero entries in a coefficient matrix.

    Args:
        m: QUBO coefficient matrix of any shape.

    Returns:
        Value in ``[0.0, 1.0]`` where ``0.0`` means all entries are zero
            and ``1.0`` means no entry is zero. Returns ``0.0`` for empty
            matrices (``m.size == 0``) to avoid division by zero.
    """
    if m.size == 0:
        return 0.0
    return np.count_nonzero(m) / m.size


def _trivial_optimum(instance: Instance) -> NDArray[np.int8] | None:
    """The optimum of `instance` when its coefficient structure is trivial.

    Args:
        instance: The QUBO instance whose matrix is inspected.

    Returns:
        The all-zeros bitstring if all coefficients are non-negative, the all-ones
            bitstring if all are non-positive, the bitstring setting exactly the
            variables with a negative diagonal coefficient if the instance is
            diagonal, and ``None`` otherwise.
    """
    m = instance.matrix
    if (m >= 0).all():
        return np.zeros(instance.size, dtype=np.int8)
    if (m <= 0).all():
        return np.ones(instance.size, dtype=np.int8)
    if instance.is_diagonal():
        return (m.diagonal() < 0).astype(np.int8)
    return None
