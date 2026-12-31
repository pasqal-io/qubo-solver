# Backends

A backend runs a compiled [`qoolqit.QuantumProgram`][] — the output of [compilation](compilation.md) — and returns a job you can wait on for results. `qubosolver` doesn't implement its own execution engines; it wraps the backends exposed by [Qoolqit](https://github.com/pasqal-io/qoolqit), used directly like any other step of the [quantum pipeline](intro.md).

## Goal of backend selection

The same register and drive can be run on several kinds of backends: a local emulator, a remote emulator, or a real QPU. All of them implement the same `run(program)` interface, so switching backends never affects embedding, drive shaping, or compilation — only where and how the program is executed.

Emulators (local or remote) simulate the Rydberg Hamiltonian on classical hardware, so their cost grows quickly with the number of qubits. `qubosolver` ships three emulator engines, each tractable over a different qubit range:

- **`"qutip"`**: exact simulation, tractable for small problems (< 15 qubits) — becomes intractable beyond this limit; free when run remotely,
- **`"emu_sv"`**: state-vector emulator, tractable for medium problems (15-25 qubits),
- **`"emu_mps"`**: state of the art tensor network techniques, tractable for large problems (≥ 26 qubits).

**Note:** The number of qubits used may differ from the input QUBO size due to preprocessing or decomposition — e.g. [decomposition](embedding.md#partial-embedding-and-decomposition) breaks large QUBOs into smaller subproblems, changing the qubit count that drives backend selection.

## Local emulator

`LocalEmulator` is a convenience wrapper around [`qoolqit.execution.LocalEmulator`][] that runs a program on an emulator on the local machine. With the default `backend_type="auto"`, it selects the engine best suited to the register's qubit count, for each program it runs:

- API reference: [`qubosolver.LocalEmulator`][]
- Tutorial: [Solving a QUBO problem flexibly](../../tutorials/02-qubosolver-in-full.ipynb)

### Code example
```python exec="on" source="tabbed-left" session="backend" result="text"
import numpy as np

from qubosolver import (
    Instance,
    embedding,
    drive_shaping,
    solving,
    Solution,
    LocalEmulator,
    analysis,
)
import qoolqit

rng = np.random.default_rng(958)

instance = Instance(
    np.asarray(
        [
            [-1, 1, 2, 1],
            [1, -3, 3, 0],
            [2, 3, -1, 5],
            [1, 0, 5, -2],
        ],
        dtype=np.float64,
    )
)
device = qoolqit.AnalogDeviceWithDMM()

register = embedding.blade.embed_for_device(instance, device, rng=rng)
drive = drive_shaping.proportional_diagonal.build_drive(instance, register, device=device, dmm=True)
program = solving.analog_quantum_sampling.compile(register, drive, device)

# Automatic engine selection based on the register's qubit count.
backend = LocalEmulator(num_shots=500, rng=rng)
job = backend.run(program)
solution = Solution.from_results(job.results(), instance)
print(analysis.to_dataframe([solution]))
```

You can also pick a specific engine instead of relying on automatic selection. A warning is emitted when it is not the engine recommended for the problem size:

```python exec="on" source="tabbed-left" session="backend" result="text"
from qubosolver import LocalEmulator

backend_types = ["qutip", "emu_sv", "emu_mps"]

job = LocalEmulator(backend_type=backend_types[0], num_shots=500, rng=rng).run(program)
solution = Solution.from_results(job.results(), instance)
print(analysis.to_dataframe([solution]))
```

## Remote emulator

`RemoteEmulator` is a convenience wrapper around [`qoolqit.execution.RemoteEmulator`][] that submits a program through a `connection` to a remote emulator, e.g. via [pasqal-cloud](https://docs.pasqal.com/cloud/), rather than running it on the local machine. It offers the same engines and the same automatic selection, but remote runs of `"emu_sv"` and `"emu_mps"` are billed; only `"qutip"` is free.

So `RemoteEmulator` defaults to the free `"qutip"` engine, regardless of problem size. Automatic selection, opted into with `backend_type="auto"`, **will incur fees** as soon as the problem reaches 15 qubits, since it switches away from the free engine.

- API reference: [`qubosolver.RemoteEmulator`][]

### Code example

Replace `USERNAME`, `PROJECT_ID` and `PASSWORD` with your [Pasqal Cloud](https://docs.pasqal.com/cloud/set-up/) credentials to run this example against the real cloud. Without a password, it falls back to a seeded version of Qoolqit's `ExampleConnection`, which emulates the same interface locally with QuTiP — no credentials needed, handy for trying the snippet out.

```python exec="on" source="tabbed-left" session="backend" result="text"
from qubosolver import RemoteEmulator, Solution, analysis
from pasqal_cloud import PasqalCloudConnection

# Private utility: Qoolqit's `ExampleConnection`, with an `rng`.
from qubosolver.utils._example_connection import ExampleConnection

USERNAME = "#TO_PROVIDE"
PROJECT_ID = "#TO_PROVIDE"
PASSWORD = None

if PASSWORD is not None:
    connection = PasqalCloudConnection(
        username=USERNAME,
        password=PASSWORD,
        project_id=PROJECT_ID,
    )
else:
    # Local fallback so this snippet runs without credentials.
    connection = ExampleConnection(rng=rng)

# The free remote engine, regardless of problem size (the default).
backend = RemoteEmulator(connection=connection, num_shots=500)

# Automatic engine selection based on problem size.
# WARNING: will use paid engines for problems >= 15 qubits.
auto_backend = RemoteEmulator(backend_type="auto", connection=connection, num_shots=500)

# "emu_sv" and "emu_mps" are paid engines when run remotely.
backend_types = ["qutip", "emu_sv", "emu_mps"]

job = backend.run(program)
solution = Solution.from_results(job.results(), instance)
print(analysis.to_dataframe([solution]))
```

## Qoolqit emulators

`LocalEmulator` and `RemoteEmulator` are only convenience wrappers around Qoolqit's emulators. Any backend with a `run(program)` method returning a job can be used instead, so [`qoolqit.execution.LocalEmulator`][] and [`qoolqit.execution.RemoteEmulator`][] can be used directly. They take an emulator name, without automatic selection, or any Pulser emulator backend class:

```python exec="on" source="tabbed-left" session="backend" result="text"
from qoolqit.execution import LocalEmulator as QoolqitLocalEmulator

backend = QoolqitLocalEmulator(backend_type="qutip", num_shots=500)
job = backend.run(program)
solution = Solution.from_results(job.results(), instance)
print(analysis.to_dataframe([solution]))
```

## QPU

`qoolqit.execution.QPU` submits a program to a real Pasqal QPU (e.g. Fresnel), accessed remotely through the same `pasqal-cloud` connection as the remote emulator. Unlike emulators, the device specification must match a QPU actually available on your account, fetched from the connection rather than instantiated directly.

- API reference: [`qoolqit.execution.QPU`][]
- Tutorial: [Solving a QUBO problem flexibly](../../tutorials/02-qubosolver-in-full.ipynb)

### Code example

Submitting to a real QPU requires a `PasqalCloudConnection` — there is no local equivalent of the hardware itself. Without a password, the snippet below falls back to emulating the same instance locally with `LocalEmulator` instead, so it stays runnable without credentials.

```python exec="on" source="tabbed-left" result="text"
import numpy as np

from qubosolver import (
    Instance,
    LocalEmulator,
    embedding,
    drive_shaping,
    solving,
    Solution,
    analysis,
)
from qoolqit.execution import QPU
from pasqal_cloud import PasqalCloudConnection
import qoolqit

USERNAME = "#TO_PROVIDE"
PROJECT_ID = "#TO_PROVIDE"
PASSWORD = None

instance = Instance(
    np.asarray(
        [
            [-1, 1, 2, 1],
            [1, -3, 3, 0],
            [2, 3, -1, 5],
            [1, 0, 5, -2],
        ],
        dtype=np.float64,
    )
)

if PASSWORD is not None:
    connection = PasqalCloudConnection(
        username=USERNAME,
        password=PASSWORD,
        project_id=PROJECT_ID,
    )
    print(f"Available devices: {connection.fetch_available_devices()}")
    device = qoolqit.Device.from_connection(connection, "FRESNEL")
    backend = QPU(connection=connection, num_shots=500)
else:
    # Local fallback so this snippet runs without credentials.
    device = qoolqit.AnalogDeviceWithDMM()
    backend = LocalEmulator(num_shots=500)

register = embedding.blade.embed_for_device(instance, device)
drive = drive_shaping.proportional_diagonal.build_drive(instance, register, device=device, dmm=True)
program = solving.analog_quantum_sampling.compile(register, drive, device)

job = backend.run(program)
solution = Solution.from_results(job.results(), instance)
print(analysis.to_dataframe([solution]))
```

## Asynchronous remote runs

Remote runs, whether on a QPU or a remote emulator, are submitted asynchronously: `backend.run(program)` returns as soon as the job is queued, without waiting for results. This lets you save the job's identifiers and the instance, disconnect, and retrieve the results later — from the same session or a different one — rather than blocking until the run completes. See the [qubosolver-in-full tutorial](../../tutorials/02-qubosolver-in-full.ipynb) for the full save/retrieve example.
