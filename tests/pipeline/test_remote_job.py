# Copyright (c) Pasqal, 2026
#
# Licensed under the Pasqal Open-Source Software License 2026 (MIT-derived).
# See LICENSE.md in the project root for the full terms.

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Literal, get_args

import numpy as np
import pytest
import pytest_check as check
from pulser.backend.results import Results
from qoolqit import AnalogDeviceWithDMM
from qoolqit.execution import (
    JobStatus,
    get_batch_id,
    job,
    retrieve_remote_job,
)

import qubosolver._io.utils as io_utils
from qubosolver import (
    Instance,
    LocalEmulator,
    RemoteEmulator,
    Solution,
    drive_shaping,
    embedding,
    solving,
    transforms,
)
from qubosolver.utils import analysis

if TYPE_CHECKING:
    from mock.connection import MockConnection
    from numpy.typing import NDArray
    from pulser.backend.remote import RemoteConnection

    from qubosolver.types import protocols

_DriveShapingAlgorithm = Literal["local_energy_scale", "proportional_diagonal", "bayesian_search"]
_EmbeddingAlgorithm = Literal["blade", "greedy_layout"]


def _pre_remote_job(  # noqa: PLR0913
    Q: NDArray[np.float64],
    *,
    drive_method: _DriveShapingAlgorithm,
    embedding_method: _EmbeddingAlgorithm,
    preprocessing: bool,
    dmm: bool,
    rng: np.random.Generator,
    connection: RemoteConnection | None = None,
) -> tuple[job.Job[Results], Instance]:
    instance = Instance(Q)
    device = AnalogDeviceWithDMM()

    if preprocessing:
        instance = transforms.variable_fixing.apply_recursively(instance)

    if embedding_method == "blade":
        register = embedding.blade.embed_for_device(instance, device, rng=rng)
    else:
        config = embedding.greedy_layout.Config(traps=100)
        register = embedding.greedy_layout.embed(instance, config=config)

    num_shots = 50
    backend: protocols.Backend
    if connection is None:
        backend = LocalEmulator(num_shots=num_shots, rng=rng)
    else:
        backend = RemoteEmulator(backend_type="qutip", connection=connection, num_shots=num_shots)

    if drive_method == "proportional_diagonal":
        drive = drive_shaping.proportional_diagonal.build_drive(
            instance, register, device=device, dmm=dmm
        )
    elif drive_method == "local_energy_scale":
        drive = drive_shaping.local_energy_scale.build_drive(
            instance, register, device=device, dmm=dmm
        )
    else:
        _, drive = solving.drive_bayesian_search.solve(
            instance, register, backend=backend, device=device, dmm=dmm, rng=rng
        )

    program = solving.analog_quantum_sampling.compile(register, drive, device)
    job_ = backend.run(program)

    return job_, instance


def _post_remote_job(
    job_: job.Job[Results], instance: Instance, *, preprocessing: bool
) -> Solution:
    solution = Solution.from_results(job_.results(), instance)

    # Post-process fixations of the preprocessing and restore the original QUBO
    if preprocessing:
        assert isinstance(instance, transforms.variable_fixing.Instance)
        solution = transforms.variable_fixing.lift(solution, instance)
        instance = instance._parent_instance
    solution = solving.iterative_bitflip_local_search.solve(instance, starts=solution)

    solution._compute_costs(instance.matrix)._sort_by_cost()

    return solution


@pytest.mark.duration(11)
@pytest.mark.parametrize("drive_method", get_args(_DriveShapingAlgorithm))
@pytest.mark.parametrize("embedding_method", get_args(_EmbeddingAlgorithm))
@pytest.mark.parametrize("preprocessing", [True, False], ids=["pre", "no_pre"])
@pytest.mark.parametrize("dmm", [True, False], ids=["dmm", "no_dmm"])
def test_quantum_remote_job(
    make_mock_connection: type[MockConnection],
    drive_method: _DriveShapingAlgorithm,
    embedding_method: _EmbeddingAlgorithm,
    *,
    preprocessing: bool,
    dmm: bool,
) -> None:
    if drive_method == "bayesian_search":
        pytest.skip(reason="Does not work with the Bayesian-search drive shaping method")

    seed = 7979
    rng = np.random.default_rng(seed)

    Q = np.asarray(
        [
            [0.0, 19.7365809, 19.7365809, 5.42015853, 5.42015853],
            [19.7365809, -10.0, 20.67626392, 0.17675796, 0.85604541],
            [19.7365809, 20.67626392, -10.0, 0.85604541, 0.17675796],
            [5.42015853, 0.17675796, 0.85604541, -10.0, 0.32306662],
            [5.42015853, 0.85604541, 0.17675796, 0.32306662, -10.0],
        ]
    )

    local_job, local_instance = _pre_remote_job(
        Q,
        drive_method=drive_method,
        embedding_method=embedding_method,
        preprocessing=preprocessing,
        dmm=dmm,
        rng=rng,
    )
    local_solution = _post_remote_job(local_job, local_instance, preprocessing=preprocessing)

    connection = make_mock_connection(local_job.results())
    remote_job, remote_instance = _pre_remote_job(
        Q,
        drive_method=drive_method,
        embedding_method=embedding_method,
        preprocessing=preprocessing,
        dmm=dmm,
        rng=rng,
        connection=connection,
    )
    assert isinstance(remote_job.results(), Results)

    mock_file = io.BytesIO()
    remote_instance.save(mock_file)
    io_utils.save_string(mock_file, remote_job.job_id())
    io_utils.save_string(mock_file, get_batch_id(remote_job))

    invalid_job = retrieve_remote_job(connection, "invalid_job_id", batch_id="invalid_batch_id")
    with pytest.raises(ValueError, match="Job invalid_job_id not found"):
        invalid_job.get_status()

    mock_file.seek(0)
    remote_instance_2 = remote_instance.load(mock_file)
    job_id_2 = io_utils.load_string(mock_file)
    batch_id_2 = io_utils.load_string(mock_file)
    remote_job_2 = retrieve_remote_job(connection, job_id_2, batch_id=batch_id_2)
    check.equal(remote_job_2.get_status(), JobStatus.DONE)
    remote_solution = _post_remote_job(remote_job_2, remote_instance_2, preprocessing=preprocessing)

    np.testing.assert_allclose(
        remote_solution.bitstrings, local_solution.bitstrings, rtol=0, strict=True
    )
    np.testing.assert_allclose(remote_solution.costs, local_solution.costs, strict=True)
    np.testing.assert_allclose(
        remote_solution.probabilities, local_solution.probabilities, strict=True
    )
    np.testing.assert_allclose(remote_solution.counts, local_solution.counts, rtol=0, strict=True)

    df_all = analysis.to_dataframe([local_solution, remote_solution], labels=["local", "remote"])
    print(f"\n{df_all}")

    expected_solutions = ["00111", "01011"]

    for solution in (local_solution, remote_solution):
        check.is_true(solution.check_consistency(instance=Instance(Q), raise_on_failure=True))
        N = min(len(solution), 2)
        for i in range(N):
            s = solution[i]
            check.is_in(s.string, expected_solutions)
            check.almost_equal(s.cost, -27.288260)
        cumulative_probability = float(solution.probabilities[:N].sum())
        check.greater(cumulative_probability, 0.9)
