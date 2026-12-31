# Changelog

All notable changes to this project will be documented in this file.

Change that doesn't affect end user should not be listed:
- CI change
- Github specific file change

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]

### Added
- Add `variable_fixing.apply_candidate` to fix a subset of variables to the bits of a candidate of a sub-instance, and `Instance.subinstance` to extract the exact sub-instance on a subset of the variables. ([#352](https://github.com/pasqal-io/qubo-solver/pull/352), [#341](https://github.com/pasqal-io/qubo-solver/pull/341))
- Add `Instance.is_diagonal()` and `Instance.is_trivial()` to detect instances whose optimum needs no search. ([#361](https://github.com/pasqal-io/qubo-solver/pull/361))
- `extract_qubo` accepts an `Instance` as the diagonal, and `analog_quantum_sampling.compile` accepts a single-atom register. ([#361](https://github.com/pasqal-io/qubo-solver/pull/361))
- Add the partial greedy embedder, `embedding.partial_greedy`, which embeds only a cluster of variables whose couplings the device can reproduce and returns the register with the placed variables. Combined with `variable_fixing`, it decomposes QUBOs too large for the device, see the embedding user guide. ([#341](https://github.com/pasqal-io/qubo-solver/pull/341))
- Add a tutorial on building a `Solution` from the raw bitstrings of a QPU job, which keep the shots with missing atoms that the standard results discard.
- Add a tutorial on solving a Maximum Independent Set (MIS) problem: map the graph to a QUBO, solve it with the quantum pipeline and check the result against brute force. ([#339](https://github.com/pasqal-io/qubo-solver/pull/339))
- Add a `strategy` argument to `hansen_fixing`: `"aggressive"` also fixes ties, variables whose Hansen bound is 0, which keeps at least one optimal solution, up to rounding errors, and can reduce instances with integer-valued coefficients much further. The default, `"conservative"`, fixes the same variables as before. Use it as a rule with `functools.partial(hansen_fixing, strategy="aggressive")`. ([#387](https://github.com/pasqal-io/qubo-solver/pull/387))
- Add `Instance.lift` to map a solution of a transformed instance back onto the original problem, undoing the whole chain of transforms in one call; pass `recursive=False` to undo only the last transform, as the module-level `lift` functions do. ([#387](https://github.com/pasqal-io/qubo-solver/pull/387))
- Add `Solution.update` to compute the costs on an instance and sort by cost, e.g. for a `Solution` built from raw bitstrings; call `count_once()` first to count each bitstring once. ([#387](https://github.com/pasqal-io/qubo-solver/pull/387), [#392](https://github.com/pasqal-io/qubo-solver/pull/392))
- Add a `strategy` argument to `zeroing.apply`: `"absorb"` adds each remaining negative off-diagonal coefficient `Q_ij` to both `Q_ii` and `Q_jj` instead of discarding it as the default `"drop"` does, which keeps the objective exact whenever `x_i == x_j`. ([#388](https://github.com/pasqal-io/qubo-solver/pull/388))
- Add `Solution.random`, `Solution.count_once`, `Solution.copy` and `Instance.copy`, and index a `Solution` with slices, masks or integer arrays, e.g. `solution[:k]`. ([#392](https://github.com/pasqal-io/qubo-solver/pull/392))
- `tabu_search`, `iterative_bitflip_local_search` and `drive_bayesian_search` take an `rng` argument. ([#392](https://github.com/pasqal-io/qubo-solver/pull/392))
- Ship a `py.typed` marker, so type checkers such as mypy and pyright check code using qubosolver against its annotations instead of treating it as untyped. ([#392](https://github.com/pasqal-io/qubo-solver/pull/392))

### Changed
- Record variable fixings in original indices: `fixed_history` and `fixed_variables` replace `fixed_indices` and `n_fixed_indices`, and the save/load format changes accordingly, with no backward compatibility. ([#352](https://github.com/pasqal-io/qubo-solver/pull/352))
- Hansen fixing uses a margin relative to the magnitude of the coefficients instead of an absolute 1e-8, so the fixed variables no longer depend on the scale of the matrix. It is also much faster on large instances. ([#355](https://github.com/pasqal-io/qubo-solver/pull/355))
- The blade and greedy layout embedders raise `ValueError` on diagonal instances with at least 2 variables, which have no coupling to reproduce; use `trivial_solution_search.solve` instead. ([#361](https://github.com/pasqal-io/qubo-solver/pull/361))
- Require `qoolqit>=1.8.0,<1.9` and cap the other runtime and extras dependencies at their next major version. ([#360](https://github.com/pasqal-io/qubo-solver/pull/360), [#368](https://github.com/pasqal-io/qubo-solver/pull/368), [#376](https://github.com/pasqal-io/qubo-solver/pull/376))
- Ship only the package, changelog and citation in the source distribution. ([#360](https://github.com/pasqal-io/qubo-solver/pull/360))
- Port the package from PyTorch to NumPy: instances, solutions, datasets and solvers take and return NumPy arrays instead of torch tensors, and the solvers' `rng` arguments take a `numpy.random.Generator`. torch is no longer a direct dependency. ([#379](https://github.com/pasqal-io/qubo-solver/pull/379))
- `Solution.save` packs the bitstrings 8 per byte, with no backward compatibility. ([#379](https://github.com/pasqal-io/qubo-solver/pull/379))
- `Dataset` stores its matrices as `(num_instances, size, size)`, so `matrices[i]` is the i-th matrix, contiguous in memory, instead of `matrices[:, :, i]`. Datasets saved with the previous layout are not supported. ([#387](https://github.com/pasqal-io/qubo-solver/pull/387))
- `simulated_annealing` and `tabu_search` take `starts` as a `Solution`. In these and `iterative_bitflip_local_search`, a start with count `c` counts as `c` runs, and a start without counts raises `ValueError`. ([#392](https://github.com/pasqal-io/qubo-solver/pull/392))
- `bitstrings.rand(num_bits, count)` and `Solution.random(num_variables, num_candidates)` take the bitstring length first. **Old `bitstrings.rand(count, n_bits)` calls still run but return the wrong shape.** ([#392](https://github.com/pasqal-io/qubo-solver/pull/392))
- Rename options for consistency: `max_iterations` to `max_iter`, `max_bitstrings` to `num_samples` and `top_k`, `time_limit_s` to `time_limit`, `eps` to `atol`, `fixation_rules` to `rules`, `throw` to `raise_on_failure`, `n_evaluations` to `num_evaluations`, and `Dataset.from_random`'s `n_matrices` and `matrix_dim` to `num_instances` and `num_variables`. Use `None` instead of `-1` or `""` for no limit. `rules` is keyword-only in `variable_fixing.apply` and `apply_recursively`. ([#392](https://github.com/pasqal-io/qubo-solver/pull/392))
- `Solution.probabilities` is computed from the counts: `Solution` no longer takes it and `save` no longer writes it, with no backward compatibility. ([#392](https://github.com/pasqal-io/qubo-solver/pull/392))
- `LocalEmulator` and `RemoteEmulator` wrap the qoolqit emulators of the same name and take an emulator name as `backend_type` (`"qutip"`, `"emu_sv"`, `"emu_mps"` or `"auto"`, which selects one from the register size at `run`) instead of a backend class. `LocalEmulator` defaults to `"auto"`. `RemoteEmulator` defaults to `"qutip"` and requires a `connection`. ([#368](https://github.com/pasqal-io/qubo-solver/pull/368))
- Replace the `extras` extra with `all` (cplex for now). ([#368](https://github.com/pasqal-io/qubo-solver/pull/368))
- Solvers and embedders no longer follow the global RNGs, and `torch_rng` is removed: pass `rng=numpy.random.default_rng(seed)` for reproducible results. `LocalEmulator` and the blade embedder now take an `rng` too; without one, `LocalEmulator` still follows the global RNGs. ([#403](https://github.com/pasqal-io/qubo-solver/pull/403))
- The blade `embed` functions take `starting_positions` (`"mds"`, `"random"` or an array), which replaces the `starting_positions` and `initialize_with_mds` options of `blade.Config`. ([#403](https://github.com/pasqal-io/qubo-solver/pull/403))

### Removed
- Remove the object-oriented API, the `qubosolver.solver` module with `Solver`, `SolverConfig`, `ClassicalSolvingConfig`, `QuantumSolvingConfig`, `EmbeddingConfig` and `DriveShapingConfig`; use the functional `transforms`, `embedding`, `drive_shaping` and `solving` submodules instead, see the user guide. ([#378](https://github.com/pasqal-io/qubo-solver/pull/378))
- Remove the `Tensor`, `Matrix`, `Vector`, `Vectori`, `Bitstring` and `Bitstrings` type aliases, the `tensor`, `matrix`, `vector`, `vectori` and `linalg` submodules, and the `dtype` argument of `Dataset.from_random`. ([#379](https://github.com/pasqal-io/qubo-solver/pull/379))
- Remove `Solution.truncate`, `Candidate.probability`, the `unit_counts` argument of `Solution.concat` and `drive_bayesian_search.Config.seed`; use slicing, `Solution.probabilities`, `count_once()` and `rng` instead. ([#392](https://github.com/pasqal-io/qubo-solver/pull/392))
- Remove `AutoLocalEmulatorBackend` and `AutoRemoteEmulatorBackend`: use `backend_type="auto"`. ([#368](https://github.com/pasqal-io/qubo-solver/pull/368))

### Fixed
- Make variable fixing raise `ValueError` when a rule returns an index outside the instance: `apply_recursively` used to loop forever. ([#352](https://github.com/pasqal-io/qubo-solver/pull/352))
- Make Hansen fixing robust to rounding: in float32, near-ties between large coefficients could fix a variable to a value that excludes the optimum. ([#355](https://github.com/pasqal-io/qubo-solver/pull/355))
- Make `negative_bitflip.apply` reject an unknown `method` when the instance has no negative off-diagonal coefficient: it used to return the instance unchanged. ([#354](https://github.com/pasqal-io/qubo-solver/pull/354))
- Fix a factor-2 error in `embedding.partial_greedy`: a pair of variables blocked each other when Q_ij > -max(Q_ii, Q_jj) instead of -max(Q_ii, Q_jj) / 2, and the blocking radius was off by the same factor. ([#341](https://github.com/pasqal-io/qubo-solver/pull/341))
- Make `Dataset.from_random` keep every density's matrices: with several `densities`, each density overwrote the previous one's matrices and the remaining slots were left as all-zero matrices (since 0.4.0). ([#379](https://github.com/pasqal-io/qubo-solver/pull/379))
- `drive_bayesian_search.solve` returns its best evaluation instead of running the best drive again, and failed evaluations no longer mislead the optimizer or get returned when another succeeded. ([#403](https://github.com/pasqal-io/qubo-solver/pull/403))

## [0.10.0] - 2026-10-28

### Added
- Add local search and tabu search methods to the negative-coefficient bit-flip preprocessing, selected with the new `method` argument of `negative_bitflip.apply`. ([#344](https://github.com/pasqal-io/qubo-solver/pull/344))
- Add a `symmetrize` argument to `Instance` to replace a non-symmetric matrix $Q$ by $(Q + Q^T) / 2$. ([#336](https://github.com/pasqal-io/qubo-solver/pull/336))

### Changed
- `negative_bitflip.apply` now finds the bit flips by local search by default instead of GLPK. ([#344](https://github.com/pasqal-io/qubo-solver/pull/344))
- `Instance` now raises `ValueError` on a non-symmetric matrix, unless `symmetrize=True`. ([#336](https://github.com/pasqal-io/qubo-solver/pull/336))
- License the package under the Pasqal Open-Source Software License 2026. ([#333](https://github.com/pasqal-io/qubo-solver/pull/333))
- Require `qoolqit>=1.5.0`. ([#346](https://github.com/pasqal-io/qubo-solver/pull/346))

### Removed
- Remove the GLPK method from the negative-coefficient bit-flip preprocessing, along with the `swiglpk` dependency. ([#347](https://github.com/pasqal-io/qubo-solver/pull/347))
- Drop support for Python 3.10. ([#340](https://github.com/pasqal-io/qubo-solver/pull/340))

## [0.9.1] - 2026-10-15

### Added
- Add `torch_rng("global")` to draw the seed from the global PyTorch RNG, so that a sequence of calls after `torch.manual_seed(...)` is reproducible. ([#324](https://github.com/pasqal-io/qubo-solver/pull/324))

### Fixed
- Seed `torch_rng()` from a non-deterministic source when no seed is given: unseeded calls used to all return the same random stream. ([#321](https://github.com/pasqal-io/qubo-solver/pull/321))
- Make the simulated annealing, tabu search and random sampling solvers follow `torch.manual_seed`: simulated annealing and tabu search ignored it, and random sampling repeated the same random stream on every call after a seed. ([#324](https://github.com/pasqal-io/qubo-solver/pull/324))
- Keep the candidates returned by `zeroing.lift` sorted by cost. ([#324](https://github.com/pasqal-io/qubo-solver/pull/324))

## [0.9.0] - 2026-10-05

This release is a major refactoring towards v1.0 and contains many breaking API changes.

### Added
- Add `extract_qubo` to reconstruct a QUBO from a register and a drive. ([#225](https://github.com/pasqal-io/qubo-solver/pull/225))
- Handle negative off-diagonal QUBO coefficients through GLPK-based bit-flip preprocessing, with a zeroing fallback. ([#229](https://github.com/pasqal-io/qubo-solver/pull/229), [#238](https://github.com/pasqal-io/qubo-solver/pull/238))
- Add the Local-Energy-Scale drive shaper (`DriveType.LOCAL_ENERGY_SCALE`). ([#258](https://github.com/pasqal-io/qubo-solver/pull/258))
- Add first-improvement and greedy-sweep strategies to the bit-flip post-processing local search, and a time budget shared across the batch. ([#259](https://github.com/pasqal-io/qubo-solver/pull/259), [#277](https://github.com/pasqal-io/qubo-solver/pull/277))
- Report per-bitstring visit counts in simulated annealing solutions. ([#253](https://github.com/pasqal-io/qubo-solver/pull/253))
- Add `Solution.check_consistency()` to validate solutions. ([#240](https://github.com/pasqal-io/qubo-solver/pull/240))
- Add a `("quantile", q)` option for the greedy layout `max_possible_term`, and start BLaDE from a multi-dimensional scaling (MDS) of the QUBO. ([#315](https://github.com/pasqal-io/qubo-solver/pull/315))
- Add an L2 norm option (`p=2`) to the greedy layout embedding cost function. ([#317](https://github.com/pasqal-io/qubo-solver/pull/317))
- Support Python 3.13 and 3.14. ([#279](https://github.com/pasqal-io/qubo-solver/pull/279))

### Changed
- Restructure the `qubosolver` package and overhaul the documentation. ([#220](https://github.com/pasqal-io/qubo-solver/pull/220), [#279](https://github.com/pasqal-io/qubo-solver/pull/279))
- Make embedding and drive shaping adimensional, so the register and the drive share a single unit system. ([#223](https://github.com/pasqal-io/qubo-solver/pull/223))
- Rename algorithms, config fields and types to more meaningful names (e.g. `HeuristicDriveShaper` → `ProportionalDiagonalDriveShaper`, `OptimizedDriveShaper` → `BayesianSearchDriveShaper`, `SingleSolution` → `Candidate`). ([#249](https://github.com/pasqal-io/qubo-solver/pull/249), [#279](https://github.com/pasqal-io/qubo-solver/pull/279))
- Simplify `SolverConfig`: drop rarely-used tunables, add a single `ClassicalConfig.time_limit`, enable preprocessing and post-processing by default, and use the local-energy-scale drive shaper by default. ([#310](https://github.com/pasqal-io/qubo-solver/pull/310))
- Make BLaDE the default embedding algorithm, and tune the BLaDE and greedy layout defaults. ([#293](https://github.com/pasqal-io/qubo-solver/pull/293), [#315](https://github.com/pasqal-io/qubo-solver/pull/315))
- Speed up the greedy layout embedding and drastically reduce its memory usage. ([#317](https://github.com/pasqal-io/qubo-solver/pull/317))
- Speed up simulated annealing and tabu search with incremental cost tracking. ([#275](https://github.com/pasqal-io/qubo-solver/pull/275), [#276](https://github.com/pasqal-io/qubo-solver/pull/276))
- Make `cplex` an optional dependency, installable with `qubo-solver[extras]`. ([#286](https://github.com/pasqal-io/qubo-solver/pull/286))
- Declare missing runtime dependencies (`scipy`, `pasqal-cloud`, `pulser`, `emu-mps`, `emu-sv`) and move dev/doc dependencies to dependency groups. ([#280](https://github.com/pasqal-io/qubo-solver/pull/280))
- Require `qoolqit>=1.4.0`. ([#245](https://github.com/pasqal-io/qubo-solver/pull/245), [#279](https://github.com/pasqal-io/qubo-solver/pull/279))

### Removed
- Remove the ability to select the decomposition solver directly from `Solver`/`SolverConfig`. ([#301](https://github.com/pasqal-io/qubo-solver/pull/301))
- Remove the `energy_tol` parameter of simulated annealing. ([#253](https://github.com/pasqal-io/qubo-solver/pull/253))

### Fixed
- Fix bitstring/cost mispairing in simulated annealing. ([#231](https://github.com/pasqal-io/qubo-solver/pull/231))
- Use a different start for each independent tabu search run. ([#233](https://github.com/pasqal-io/qubo-solver/pull/233))
- Round CPLEX bitstrings instead of truncating them. ([#240](https://github.com/pasqal-io/qubo-solver/pull/240))
- Handle empty, single-variable and zero-variable (e.g. after preprocessing) instances across the solvers. ([#247](https://github.com/pasqal-io/qubo-solver/pull/247), [#303](https://github.com/pasqal-io/qubo-solver/pull/303), [#314](https://github.com/pasqal-io/qubo-solver/pull/314))
- Fix runtime type checks (`QUBO_SOLVER_RUNTIME_CHECKS=1`), which were not applied to the whole package. ([#318](https://github.com/pasqal-io/qubo-solver/pull/318))

## [0.8.2] - 2026-08-20

### Fixed
- Republish of 0.8.1: the previous release failed to publish to PyPI due to a metadata-version validation error in the publish workflow. No package changes since 0.8.1. ([#267](https://github.com/pasqal-io/qubo-solver/pull/267))

## [0.8.1] - 2026-08-19

### Fixed
- Clamp `qoolqit`, `pulser`, `pulser-pasqal`, `emu-base`, `emu-sv`, and `emu-mps` upper bounds: newer releases of these packages break `qubo-solver` 0.8.0, and the incompatibility will only be fixed in v1. ([#263](https://github.com/pasqal-io/qubo-solver/pull/263))

## [0.8.0] - 2026-06-29

### Added
- Automatic local emulator selection based on qubit count (QutipBackendV2 / SVBackend / MPSBackend). ([#155](https://github.com/pasqal-io/qubo-solver/pull/155), [#173](https://github.com/pasqal-io/qubo-solver/pull/173))
- Automatic remote emulator selection (keeps `EMU_FREE` as default due to pricing considerations). ([#180](https://github.com/pasqal-io/qubo-solver/pull/180))
- Add metadata for cloud analytics. ([#171](https://github.com/pasqal-io/qubo-solver/pull/171))
- Add time limit support for classical Simulated Annealing (SA) (runtime budget-based stopping). ([#186](https://github.com/pasqal-io/qubo-solver/pull/186))
- Add time limit support for Tabu Search (runtime budget-based stopping). ([#190](https://github.com/pasqal-io/qubo-solver/pull/190))

### Changed
- Change defaults: `min_distance=1.001`, `device=AnalogDeviceWithDMM` (requires `qoolqit 1.1.1`). ([#196](https://github.com/pasqal-io/qubo-solver/pull/196))
- Update waveform imports in anticipation of upcoming `qoolqit` changes. ([#204](https://github.com/pasqal-io/qubo-solver/pull/204))
- Bump `numpy` version requirement to `>=2`. ([#205](https://github.com/pasqal-io/qubo-solver/pull/205))

### Docs
- Fix QPU tutorial number 02. ([#209](https://github.com/pasqal-io/qubo-solver/pull/209))

## [0.7.2] - 2026-06-05

### Docs
- Remove `polyfill.io` from GitHub Pages documentation to prevent intrusive pop-up/redirect behavior for some visitors ([#175](https://github.com/pasqal-io/qubo-solver/pull/175))

## [0.7.1] - 2026-05-22

### Changed
- Update v0.7 documentation, and improve docstrings across the library ([#159](https://github.com/pasqal-io/qubo-solver/pull/159))

## [0.7.0] - 2026-05-07

### Added
- Add remote job support using the new Qoolqit Job API: send jobs to Pasqal Cloud, retrieve job IDs, and fetch results asynchronously ([#156](https://github.com/pasqal-io/qubo-solver/pull/156))
- Add partial serialization of the solver, allowing it to be restored and continue post-processing once results are fetched from the cloud ([#156](https://github.com/pasqal-io/qubo-solver/pull/156))

### Changed
- Bump `qoolqit` dependency to `>=1.1` (from `==0.3.1`); use `qoolqit[extras]` instead of `qoolqit[solvers]` ([#156](https://github.com/pasqal-io/qubo-solver/pull/156))
- Use Qoolqit's adimensionalization ([#156](https://github.com/pasqal-io/qubo-solver/pull/156))
- Default solver mode is now quantum (`use_quantum=True` by default in `SolverConfig`) ([#154](https://github.com/pasqal-io/qubo-solver/pull/154))
- Extend supported Python versions to `<=3.14` (was `<3.13`) ([#156](https://github.com/pasqal-io/qubo-solver/pull/156))

### Removed
- Remove BLaDE embedding algorithm: it has been moved to Qoolqit ([#156](https://github.com/pasqal-io/qubo-solver/pull/156))

## [0.6.2] - 2026-06-05

### Docs
- Remove `polyfill.io` from GitHub Pages documentation to prevent intrusive pop-up/redirect behavior for some visitors ([#175](https://github.com/pasqal-io/qubo-solver/pull/175))

## [0.6.1] - 2026-04-14

### Fixed
- Fix documentation rendering issues (wrong backslashes and math formulas not displaying correctly) ([#146](https://github.com/pasqal-io/qubo-solver/pull/146), [#149](https://github.com/pasqal-io/qubo-solver/pull/149))

## [0.6.0] - 2026-04-07

### Added
- Add new pulse shaping heuristic ([#107](https://github.com/pasqal-io/qubo-solver/pull/107))
- Add citation file ([#112](https://github.com/pasqal-io/qubo-solver/pull/112))
- Better defaults for the greedy embedder and `SolverConfig` default fields ([#97](https://github.com/pasqal-io/qubo-solver/issues/97), [#137](https://github.com/pasqal-io/qubo-solver/pull/137))

### Fixed
- Fix SA classical solver multiplying by 2 the cost of each solution by reverting [#89](https://github.com/pasqal-io/qubo-solver/pull/89) ([#113](https://github.com/pasqal-io/qubo-solver/pull/113))
- Fix wrong preprocessing implementation behavior ([#96](https://github.com/pasqal-io/qubo-solver/issues/96), [#123](https://github.com/pasqal-io/qubo-solver/pull/123))
- Fix drive-shaping not using the reduced QUBO in pre-processing ([#123](https://github.com/pasqal-io/qubo-solver/pull/123))
- Fix heuristic drive shaper scaling and hardware constraint handling ([#139](https://github.com/pasqal-io/qubo-solver/pull/139))

### Removed
- Remove `roof_duality_fixing` pre-processing step and its `maxflow` dependency ([#120](https://github.com/pasqal-io/qubo-solver/pull/120))
- Remove adiabatic drive shaper ([#138](https://github.com/pasqal-io/qubo-solver/pull/138))

### Changed
- Fix all mypy type errors ([#117](https://github.com/pasqal-io/qubo-solver/pull/117))

### Docs
- Remove references to D-Wave ([#118](https://github.com/pasqal-io/qubo-solver/pull/118))


[Unreleased]: https://github.com/pasqal-io/qubo-solver/compare/v0.10.0...HEAD
[0.10.0]: https://github.com/pasqal-io/qubo-solver/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/pasqal-io/qubo-solver/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/pasqal-io/qubo-solver/compare/v0.8.2...v0.9.0
[0.8.2]: https://github.com/pasqal-io/qubo-solver/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/pasqal-io/qubo-solver/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/pasqal-io/qubo-solver/compare/v0.7.2...v0.8.0
[0.7.2]: https://github.com/pasqal-io/qubo-solver/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/pasqal-io/qubo-solver/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/pasqal-io/qubo-solver/compare/v0.6.1...v0.7.0
[0.6.2]: https://github.com/pasqal-io/qubo-solver/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/pasqal-io/qubo-solver/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/pasqal-io/qubo-solver/compare/v0.5.0...v0.6.0
