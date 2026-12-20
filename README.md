# ALRO · Alternating Line-Resolvent Operator

PyTorch implementation for **Learning PDE Solution Maps with Alternating Line Resolvents** by Ahmad Alsheikh and Andreas Fischer.

ALRO learns local coefficients from a field, then solves tridiagonal systems along rows and columns. Each pair of solves carries information across the latent grid. The implementation supports periodic, Dirichlet and Neumann boundary conditions and includes an implicit backward pass.

[![ALRO lifts the input onto a latent grid, solves row and column systems in each block, then restores the full resolution.](assets/alro-architecture.png)](assets/alro-architecture.png)

**ALRO architecture.** (a) The full network. (b) One block learns the coefficients for the row and column solves while a second set of channels bypasses both. (c) Each grid line gives a tridiagonal system.

This repository contains the ALRO model and experiments on 13 public PDE tasks. FNO, Geo-FNO and CNO identify the benchmark suites. All training commands run ALRO.

## Start on a laptop

Use Python 3.11 or 3.12. From the repository root, create a virtual environment with `python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in a POSIX shell. For GPU training, install a [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) first.

```sh
python -m pip install -r requirements.txt
python smoke.py
```

The smoke test generates 12 small Darcy samples in a temporary folder, trains a reduced model for one epoch on CPU and checks that reloading the checkpoint reproduces its test error. No dataset download is required. To keep a synthetic run for inspection, use a separate directory.

```sh
python train.py --task darcy --synthetic --grid 32 --ntrain 64 --nval 8 --ntest 8 --epochs 3 --out runs/demo
python test.py runs/demo/best.pt
```

## Download benchmark data

| Suite | Task names | Download option |
| --- | --- | --- |
| FNO | darcy, ns | --fno |
| Geo-FNO | airfoil, pipe, plasticity | --geo |
| CNO | poisson, wave, allen_cahn, transport_smooth, transport_disc, shear_layer, cno_darcy, cno_airfoil | --cno |

Download just the task you want, then check the files locally.

```sh
python download_data.py --task darcy
python download_data.py --task darcy --check
```

For all 13 tasks, run the following once.

```sh
python download_data.py --all
python download_data.py --all --check
```

Use `--out PATH` for a custom download directory and `--data-dir PATH` for training. The check inspects file headers and NumPy shapes. It does not validate every array or verify upstream checksums.

The first five tasks use the [OneScience CFD benchmark mirror](https://huggingface.co/datasets/OneScience-Group/cfd_benchmark). The [original FNO folder](https://drive.google.com/drive/folders/1UnbQh2WWc6knEHbLn-ZaXrKUZhp7pjt-) is an alternative for Darcy and Navier–Stokes. The eight CNO tasks share the [Representative PDE Benchmarks archive](https://zenodo.org/records/10406879). Even one CNO task requires the shared ZIP of about 2.4 GB. The downloader retains it for reuse and extracts only requested files. Allow several GB for the complete suite.

If automatic retrieval fails, use the links above. Place the FNO MAT files in `data/`, the geometry files in `data/airfoil/`, `data/pipe/` and `data/plas/`, and the CNO archive at `data/cno_data.zip`. Rerun the download command to extract missing files. The offline check lists missing paths. Consult each dataset's terms and cite its creators. No datasets or pretrained weights are distributed here.

## Train and evaluate

```sh
python train.py --task darcy --seed 42 --compile --amp
python test.py runs/darcy_alro_seed42/best.pt --out runs/darcy_alro_seed42/eval.json
python test.py runs/darcy_alro_seed42/best.pt --test-stride 3
```

The last command evaluates Darcy on a 141 × 141 grid. For CPU or GPUs without bfloat16 support, omit `--compile --amp`. The study used PyTorch 2.6.0 with CUDA 12.4. Hardware and software changes can affect the results.

Each run writes `best.pt` and `result.json`. By default, training keeps the checkpoint with the lowest validation relative L2 error. Plasticity uses the final epoch because it has no validation split. Run evaluation from the same working directory with the same data location. Use only trusted checkpoints.

## Reproduce the public benchmark schedule

```sh
python benchmark.py --dry-run
python benchmark.py --download --tasks darcy ns --seeds 42 --amp --compile
python benchmark.py --download --amp --compile
```

The last command schedules 39 sequential runs, one for each task and seed combination (42, 43 and 44). Completed directories are skipped. Supply a new `--out` root for a changed protocol. To examine model components, use `train.py --help` for branch, transport and solver options.

[Reported ALRO results](results/public_benchmarks.csv) give the mean and standard deviation of test relative L2 error across the three seeds in decimal units. Navier–Stokes uses the one-step error. The recorded Darcy standard deviation rounds to zero at five decimal places. These are manuscript results, not outcomes of the smoke test.

## Tests and implementation

- `python tests/test_solver.py` compares outputs and gradients against dense solves.
- `python tests/test_download.py` checks the downloader with offline fixtures and a damaged file.
- `python smoke.py` exercises training and checkpoint evaluation.
- [Model](alro/model.py) · [Line solver](alro/solver.py) · [Task definitions](alro/tasks.py) · [Data readers and generators](alro/data.py)

See [CITATION.cff](CITATION.cff) for manuscript attribution.
