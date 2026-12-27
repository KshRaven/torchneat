# Changelog

## Unreleased

## 0.3.3
- Fixed `nn.Gate` with `normalize` computing the population RMS in single precision for `float64` weights.

## 0.3.2
- Added `nn.Gate`, an evolvable layer that passes, attenuates or blocks every feature or feature group of a tensor. It supports static and input-dependent decisions, `dim`, `groups`, `min_open` / `max_open`, pooling, hard / soft / STE modes, fixed gain levels, normalization, learned noise and configurable fill values.
- Added Gate reporting to the RL log sources, including gate placement, weight and rollout usage metrics, population fitness correlations, pass-rate history and actionable configuration diagnostics.
- Added Gate and RL regression coverage for evolution, constraints, continuous accuracy and standard-deviation regularization.
- Updated continuous policy accuracy to use absolute prediction error instead of relative error around the target.
- Fixed NEAT fitness regularization so `std_reg` works independently of `pol_reg`.
- Fixed RL rollout collection for keyboard interruptions and empty rollouts, stopping training cleanly without processing placeholder records.
- Fixed reproduction when an ancestor or its mapping is no longer available by falling back to an available emergency parent and the gene bank.
- Updated replay and reporting internals to stop small/empty rollouts, clamp unsupported TensorBoard float values and avoid unnecessary CUDA subprocess windows.
- Updated packaging and project archive behavior to support editable installs and preserve `.gitignore` / `.gitattributes` when zipping.

## 0.3.1
- Fixed PPO record-buffer sizing for short rollouts by matching the configured rollout capacity.

## 0.3.0
- RL trainers now run their post-rollout bookkeeping on a CPU or CUDA backend (`torchneat.rl.backend`) that follows `torchneat.set_device()`; `device=` on a trainer overrides it.
- Added `torchneat.backends.cpu.grid()` / `gridsize()`, a Numba overload that works like `numba.cuda.grid` inside `prange` kernels, so (x, y, z) launches run as one flattened parallel loop. The CPU kernels use it and no longer set `nogil`.
- Added the `A2C`, `TRPO` and `DQN` trainers. The critic is off by default for every trainer.
- Moved the shared training loop of `PPO` into `PolicyTrainer`; a new trainer only supplies its loss through `record_terms`.
- Added `recurrent=True` to the policy trainers: model passes run on whole episodes instead of fixed-size record chunks.
- Added `Model.get_q_values` for `DQN`.
- Added `scripts/zip_project.py`, which archives the project without ignored files and can optionally include `.git` and ignored files.

## 0.2.3
- Supported Python versions are 3.10 to 3.14; CI and release runs test every version on Linux, Windows and macOS.
- Added a documentation site published to GitHub Pages.

## 0.2.2
- Added `setup.py`: the `gpu` extra pins `numba-cuda`, `cupy`, `cuda-python`, `cuda-bindings`, `cuda-toolkit` and the `nvidia-*` libraries to the CUDA version of the installed NVIDIA driver (`TORCHNEAT_CUDA=cpu|auto|X.Y` overrides it).
- Added the `torchneat-install` command, which installs the PyTorch wheel (CPU or CUDA index) and CUDA libraries matching the system.
- Fixed the GPU backend failing to compile kernels with NumPy 2.4+ (`np.row_stack` was removed).
- `Population(n, ..., genera=g)` now creates `n` genomes per genus (`n * g` in total); `genus_sizes` no longer has to sum to `n`.
- Reproduction keeps every genus at no fewer than `min_pop_size` genomes, and species spawn totals now add up exactly to the target size.
- Hid the numba CUDA low-occupancy warnings; `torchneat.perf_warnings()` and `TORCHNEAT_PERF_WARNINGS=1` show them again.
- Added `scripts/benchmark_backends.py` to compare the CPU and GPU backends.
- Documented installation, PyTorch wheel indexes, the memory model, benchmarking and troubleshooting in `docs/`.

## 0.2.1
- Replaced reflected lists with typed lists and arrays in Numba reproduction, speciation and best-genome selection calls.
- Fixed NEAT and PPO secondary-buffer updates for partially evaluated populations.
- Added detailed validation errors for non-finite episode statistics.
- Added RL statistics regression tests.

## 0.2.0
- `general.pop_size` is now `general.min_pop_size`; the `genomes` argument of `Population` is optional and overrides it. `general.genera` sets the number of genera, overridden by the `genera` option.
- `Species` is now `Specie` and `SpeciesSet` is now `Species`.
- Genomes track `created`, `age`, `best_fitness` and `improved`; species track `age` and `stagnant_time`.
- Added `Ancestry` (`Population.ancestry`) for optional key-only lineage tracking.
- Added `GeneBank` (`Population.genebank`) to keep elite genomes as parents beyond culling.
- Species keep a stable representative across generations, so ids are no longer recreated whenever the best genome changes.
- `GeneBank` limits apply per specie by default; `scope='genus'` applies them per genus.
- Documented `Ancestry` and `GeneBank` in `docs/ancestry-genebank.md`.
- Added `torchneat.experimental.GraphNetwork`, a node and connection feed-forward network on fixed-shape parameters.

## 0.1.0
- First release of `torchneat`.
- New layout: `core/` (genome, species, stagnation, reproduction, population), `backends/` (device-independent
  orchestration plus `cpu/` and `gpu/` kernels), `nn/` (evolvable modules, layers, blocks, wrapped PyTorch modules),
  `rl/` (NEAT and PPO trainers), `config/`, `optim/`, `reporting/` and `utils/`.
- Added PyTorch activations, regularisation, container and shape modules re-exported from `torchneat.nn`, so user code no
  longer has to import `torch.nn` next to `torchneat`.
- Moved the old NEAT-style activations to `torchneat.nn.legacy`.
- GPU tests are marked `gpu` and skip themselves when no usable CUDA device is present.
- Removed unused code: the stale `cuda` stub, the unused reproduction draft, multiprocessing inference helpers, the legacy RL trainers and
  unused helpers. The examples and the NeatBoard dashboard now live outside this package.
