## Bayesian Search Drive Shaper

`solving.drive_bayesian_search.solve` uses bayesian optimization to find drive parameters (amplitude and detuning) in order to solve a QUBO problem using quantum simulation.

It outputs both the optimized drive and a solution object containing bitstrings, counts, probabilities, and associated costs.

### Features:
- Computes normalized weights from the QUBO diagonal to support later application of the Detuning Map Modulator (DMM).
- Uses Bayesian optimization to tune six parameters: three for the Rabi amplitude ($\Omega$), and three for the global detuning ($\delta$).
- Executes quantum simulations at each iteration to evaluate candidate drive parameters and their performance on the QUBO.
- Returns the final optimized drive and best QUBO solution, with full metadata (counts, probabilities, and costs).

### Initialization Parameters:

| Field         | Type          | Description |
|---------------|---------------|-------------|
| `instance`   | `Instance` | Qubo instance. |
| `register` | `qoolqit.Register` | Atom register the drive is applied to. |
| `device` | `qoolqit.Device` | Target device. |
| `backend` | `protocols.Backend` | Backend running the simulations during optimization. |
| `dmm` | `bool` | Whether to use the Detuning Map Modulator; default: `True`. |
| `config` | `drive_bayesian_search.Config` | Optimization parameters (initial knots, number of evaluations, objective). |
| `rng` | `np.random.Generator \| None` | Random number generator controlling the optimization, but not the runs of `backend`; default: a new, unseeded generator. |


### Drive Parameterization
The optimized drive is built from an `InterpolatedWaveform` with:

Amplitude:
$\Omega = [0, \Omega_1, \Omega_2, \Omega_3, 0]$

Detuning:
$\delta = [\delta_1, \delta_2, \delta_3]$

These waveforms:

- Always start and end in zero amplitude;
- Use 3 intermediate amplitude values ($\Omega_1$ to $\Omega_3$) and 3 detuning values ($\delta_1$ to $\delta_3$), which are the parameters that are optimized on, as ratios of the device maximal amplitude and detuning.

The drive starts with an `InterpolatedWaveform` with the points:

- $\Omega = [0, 0.5, 0.9, 0.5, 0] \times \Omega_{\mathrm{hw,max}}$
- $\delta = [-0.8, 0.0, 0.8] \times \delta_{\mathrm{hw,max}}$

### Output Structure
`solve` returns a tuple `(solution, drive)`:

- `solution`: the `Solution` sampled with the best drive found, with its bitstrings, costs and counts. It is empty if every simulation failed.
- `drive`: the `qoolqit.Drive` with the optimized waveform parameters.

### Example

```python
import numpy as np
import qoolqit
from qubosolver import Instance, LocalEmulator, embedding, solving

Q = np.asarray([[-1.0, 0.5, 0.2], [0.5, -2.0, 0.3], [0.2, 0.3, -3.0]])

rng = np.random.default_rng(3695715863)
instance = Instance(Q)
device = qoolqit.AnalogDeviceWithDMM()
register = embedding.blade.embed_for_device(instance, device, rng=rng)

solution, drive = solving.drive_bayesian_search.solve(
    instance,
    register,
    device,
    LocalEmulator(rng=rng),
    config=solving.drive_bayesian_search.Config(num_evaluations=25),
    rng=rng,
)
print(solution)
```
This returns the `Solution` sampled with the best drive, with its bitstrings, costs and counts, and the optimized drive.

---
