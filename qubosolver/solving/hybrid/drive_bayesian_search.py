# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

"""Hybrid quantum-classical QUBO solver using Bayesian optimization of drive schedules.

Runs a Bayesian search (via
[`skopt.gp_minimize`](https://scikit-optimize.github.io/stable/modules/generated/skopt.gp_minimize.html))
over analog drive waveform parameters, executing a quantum simulation at each evaluation
and minimizing a configurable objective of the resulting solution. Can
be used as a standalone hybrid solving algorithm, or as a drive-shaping
method to produce a tuned [`qoolqit.Drive`][] for another solver.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import qoolqit
from skopt import gp_minimize

from qubosolver.drive_shaping._device_specs import (
    detuning_amplitude_ratio,
    max_virtual_amplitude,
    support_dmm,
)
from qubosolver.drive_shaping._waveforms import constant_weighted_dmm
from qubosolver.solving.quantum import analog_quantum_sampling
from qubosolver.types import (
    Instance,
    Solution,
    protocols,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray


logger = logging.getLogger(__name__)


def _default_objective(solution: Solution) -> float:
    """Return the lowest cost from a solution, or infinity if empty."""
    return float(solution.costs[0]) if solution else float("inf")


@dataclass
class _CallbackInfo:
    """Data passed to the optimization callback after each evaluation."""

    x: Sequence[float]
    cost_eval: float


@dataclass
class Config:
    """Configuration for the Bayesian-optimization hybrid solver / drive shaper.

    Attributes:
        initial_amplitude_knots: Initial guess for the amplitude waveform's
            three interior knots, each normalized in `[0, 1]`.
        initial_detuning_knots: Initial guess for the detuning waveform's
            three knots, each normalized in `[-1, 1]`.
        num_evaluations: Number of Bayesian optimization evaluations.
        objective_fn: Function to minimize: takes a [`Solution`][] and returns a number.
            Defaults to the minimum cost among the sampled bitstrings; override to
            minimize something else, e.g. the average cost.
        default_sequence_duration: Fallback maximum sequence duration (ns)
            injected when the target device has no `max_duration` cap.
    """

    initial_amplitude_knots: list[float] = field(default_factory=lambda: [0.5, 0.9, 0.5])
    initial_detuning_knots: list[float] = field(default_factory=lambda: [-0.8, 0.0, 0.8])
    num_evaluations: int = 20
    objective_fn: Callable[[Solution], float] = _default_objective
    _callback_fn: Callable[[_CallbackInfo], None] = field(
        default_factory=lambda: lambda _data: None, init=False
    )
    default_sequence_duration: int = 50000


def _compute_norm_weights(instance: Instance) -> list[float]:
    """Compute per-qubit normalized weights from the diagonal of the QUBO matrix.

    Each weight is defined as ``1 - |Q_ii| / max_j(|Q_jj|)``, so a qubit
    whose diagonal coefficient equals the maximum gets weight 0 (fully
    penalized) and a qubit with a zero diagonal coefficient gets weight 1
    (unrestricted).  These weights are passed to the
    [`qoolqit.drive.DetuningMapModulator`][] to modulate the local
    detuning per qubit.

    Args:
        instance: The QUBO instance whose diagonal entries are used.

    Returns:
        A list of floats in ``[0, 1]``, one per qubit, representing the
        normalized DMM weights.  Returns all-zeros when every diagonal
        entry is zero.
    """
    weights_list = np.abs(np.diag(instance.matrix)).tolist()
    max_node_weight = max(weights_list) if weights_list else 1.0
    return [(1 - (w / max_node_weight)) if max_node_weight != 0 else 0.0 for w in weights_list]


def _build_drive(
    instance: Instance,
    params: Sequence[float],
    *,
    dmm: bool,
    device: qoolqit.Device,
    register: qoolqit.Register,
) -> qoolqit.Drive:
    """Build a [`qoolqit.Drive`][] from a flat parameter vector.

    The first three values in *params* control the amplitude waveform and the
    remaining three control the detuning waveform.  Both are represented as
    [`qoolqit.InterpolatedWaveform`][] waveforms over the full sequence duration.
    Raw parameters are normalized in ``[0, 1]`` or ``[-1, 1]`` and are scaled
    so that the amplitude waveform stays within what the compiler can realize
    on `device` for `register`, and the detuning waveform stays within the
    detuning budget available for that (realized) amplitude.

    When *dmm* is enabled **and** the final detuning value is positive, a
    [`qoolqit.drive.DetuningMapModulator`][] is added with
    per-qubit weights derived from the diagonal of the QUBO matrix (see
    `_compute_norm_weights`).

    Args:
        instance: The QUBO instance, used to compute DMM weights when *dmm* is
            ``True``.
        params: Flat sequence of 6 normalized parameters —
            ``params[:3]`` are the three interior amplitude knots and
            ``params[3:]`` are the three detuning knots.  Both ends of the
            amplitude waveform are pinned to zero.
        dmm: If ``True``, attach a constant weighted
            [`qoolqit.drive.DetuningMapModulator`][] when the final
            detuning is positive.
        device: Target quantum device.
        register: The physical register the drive will run on.

    Returns:
        A fully configured [`qoolqit.Drive`][] ready for simulation.
    """
    max_seq_duration: float = device.specs["max_duration"] or 1e3
    max_amplitude = max_virtual_amplitude(device, register)

    amp_params = [1e-9, *list(params[:3]), 1e-9]
    amp_params = [p * max_amplitude for p in amp_params]
    amp_wave = qoolqit.InterpolatedWaveform(max_seq_duration, amp_params)

    # QoolQit rescales only based on the amplitude, so the maximum
    # of the detuning depends on the amplitude.
    det_ratio = detuning_amplitude_ratio(device)
    det_scale = det_ratio * float(amp_wave.max()) * (1.0 - 1e-3)
    # TODO(abussy-pasqal): det_params of length 4 ? with last param as final det for dmm?
    det_params = [p * det_scale for p in params[3:]]
    det_wave = qoolqit.InterpolatedWaveform(max_seq_duration, det_params)

    wdetunings = None
    final_detuning = det_params[-1]
    if dmm and final_detuning > 0:
        energy_scale = device._target_amp / float(amp_wave.max())
        wdetunings = constant_weighted_dmm(
            _compute_norm_weights(instance),
            max_seq_duration,
            final_detuning=-final_detuning,
            device=device,
            energy_scale=energy_scale,
        )

    return qoolqit.Drive(amplitude=amp_wave, detuning=det_wave, dmm=wdetunings)


def _run_simulation(  # noqa: PLR0913
    Q: NDArray[np.float64],
    register: qoolqit.Register,
    drive: qoolqit.Drive,
    *,
    device: qoolqit.Device,
    backend: protocols.Backend,
    config: Config,
) -> Solution:
    """Execute one quantum simulation and return a costed, sorted solution.

    Compiles the program via
    [`analog_quantum_sampling`][qubosolver.solving.quantum.analog_quantum_sampling] using the
    `MAX_ENERGY` compiler profile (the default), then submits it for
    execution via `backend.run(program)`.

    If the simulation or post-processing raises any exception the error is
    logged as a warning and an empty [`Solution`][] is returned, so callers must
    treat an empty solution as a failure signal.

    Args:
        Q: The raw QUBO coefficient matrix.
        register: Physical atom register describing qubit positions.
        drive: The drive sequence to apply during the simulation.
        device: Target quantum device that defines hardware constraints.
        backend: Execution backend used to run the quantum program.
        config: Optimization configuration supplying the
            fallback sequence duration for devices without a native cap.

    Returns:
        A [`Solution`][] with ``costs``, ``bitstrings``,
        ``probabilities``, and ``counts`` populated and sorted by ascending
        cost.  Returns an empty [`Solution`][] on any failure.
    """
    try:
        program = analog_quantum_sampling.compile(
            register,
            drive,
            device,
            default_sequence_duration=config.default_sequence_duration,
        )
        job = backend.run(program)
        solution = Solution.from_results(job.results(), Instance(Q))
        solution.check_consistency(raise_on_failure=True, full=False)
    except Exception as e:
        logger.warning("Simulation failed (%r); returning an empty Solution.", e)
        logger.debug("Simulation failure traceback", exc_info=True)
        return Solution.empty(Q.shape[0])
    return solution


def solve(  # noqa: PLR0913
    instance: Instance,
    register: qoolqit.Register,
    device: qoolqit.Device,
    backend: protocols.Backend,
    *,
    dmm: bool = True,
    config: Config | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[Solution, qoolqit.Drive]:
    """Solve a QUBO instance via Bayesian optimization of a drive schedule.

    Uses [`skopt.gp_minimize`](https://scikit-optimize.github.io/stable/modules/generated/skopt.gp_minimize.html)
    to search over waveform parameters, running a
    quantum simulation at each evaluation and minimizing [`config.objective_fn`][Config]
    of the resulting [`Solution`][]. This is a hybrid quantum-classical solving
    algorithm in its own right, and its returned drive can also be reused as
    the output of a drive-shaping step for another solver.

    Args:
        instance: The QUBO [`Instance`][] to solve.
        register: The physical atom register.
        device: Target quantum device.
        backend: Execution backend for running simulations during optimization.
        dmm: Whether to use the Detuning Map Modulator.
        config: Optimization parameters, including the initial waveform knots,
            number of evaluations, and objective function.
        rng: NumPy random number generator controlling the Bayesian
            optimization, but not the runs of `backend`: see the `rng` argument of
            [`LocalEmulator`][qubosolver.LocalEmulator]. Defaults to a new, unseeded
            generator.

    Returns:
        A tuple of the [`Solution`][] sampled by the best evaluation of the search, and its
            [`qoolqit.Drive`][].
    """
    config = config or Config()

    if dmm and not support_dmm(device):
        logger.warning(
            "dmm=True was requested but device %r does not support a DMM channel; "
            "falling back to a global detuning drive.",
            device,
        )
        dmm = False

    n_amp = 3
    n_det = 3

    eps = 0.0001
    zero = eps
    one = 1.0 - eps

    bounds = [(zero, one)] * n_amp + [(-one, -zero)] + [(-one, one)] * (n_det - 2) + [(zero, one)]

    initial_params = config.initial_amplitude_knots + config.initial_detuning_knots

    # Cost, solution and drive of each evaluation. The cost of a failed one is infinite.
    evaluations: list[tuple[float, Solution, qoolqit.Drive]] = []

    def penalty() -> float:
        """Return the cost given to the optimizer for a failed evaluation: the worst one so far.

        A much larger cost would hide the differences between the others from the optimizer.
        """
        # Before any success, use the cost of the all-zeros bitstring. It can be on the wrong
        # scale for a custom `config.objective_fn`.
        return max((cost for cost, _, _ in evaluations if np.isfinite(cost)), default=0.0)

    def run(x: list[float]) -> tuple[float, Solution, qoolqit.Drive]:

        solution = Solution()
        drive = _build_drive(
            instance,
            x,
            dmm=dmm,
            device=device,
            register=register,
        )

        try:
            solution = _run_simulation(
                instance.matrix,
                register,
                drive,
                device=device,
                backend=backend,
                config=config,
            )
            cost_eval = float(config.objective_fn(solution))
            if not np.isfinite(cost_eval):
                logger.warning("Non-finite cost %s at x=%s.", cost_eval, x)
                cost_eval = float("inf")

        except Exception as e:
            logger.warning("Evaluation failed at x=%s (%r).", x, e)
            logger.debug("Evaluation failure traceback", exc_info=True)
            cost_eval = float("inf")
        return cost_eval, solution, drive

    def objective(x: list[float]) -> float:
        evaluations.append(run(x))
        cost_eval = evaluations[-1][0]
        if not np.isfinite(cost_eval):
            cost_eval = penalty()
            if len(evaluations) == 1:
                logger.warning(
                    "The first evaluation failed, before any cost is known: using the penalty "
                    "cost %s, which can mislead the search if it is far from the actual costs.",
                    cost_eval,
                )
            else:
                logger.warning("Using the penalty cost %s for the failed evaluation.", cost_eval)
        config._callback_fn(_CallbackInfo(x=x, cost_eval=cost_eval))

        return cost_eval

    rng = np.random.default_rng(rng)
    # skopt takes a legacy `RandomState`: this one draws from the stream of `rng`.
    random_state = np.random.RandomState(rng.bit_generator)
    gp_minimize(
        objective,
        bounds,
        x0=initial_params,
        n_calls=config.num_evaluations,
        random_state=random_state,
    )

    # Return the samples of the best evaluation: running its drive again could miss its best
    # bitstrings.
    _, solution, drive = min(evaluations, key=lambda e: e[0])

    return solution, drive
