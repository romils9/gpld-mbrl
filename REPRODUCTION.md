# Reproduction Guide

This guide describes how to reproduce GPLD-MBRL runs from a clean clone.

## Environment

```bash
git clone git@github.com:romils9/gpld-mbrl.git
cd gpld-mbrl
conda create -n gpld-mbrl python=3.11 -y
conda activate gpld-mbrl
pip install -U pip setuptools wheel
pip install -e .
```

For CUDA runs, install the matching JAX CUDA wheel:

```bash
pip install -U "jax[cuda12]==0.4.33" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
export MUJOCO_GL=egl
```

## Hardware and compute environment

The experiments reported in the paper were run on Texas A&M High Performance Research Computing (HPRC) systems. Runs were executed on GPU compute nodes using the software environment described above. Exact runtime can vary with GPU model, queue load, driver version, CUDA/JAX version, and MuJoCo/EGL configuration.

Portions of this research were conducted with the advanced computing resources provided by Texas A&M High Performance Research Computing.

## Training

The public scripts default to local, relative output directories. Override the
parameters with environment variables.

Proprioceptive DMC:

```bash
SEEDS="0 1 2 3 4" ENV_NAME=dmc_walker_walk STEPS=1000000 \
PRIOR_LAM=0.0 POST_LAM=0.25 SAMPLE_FRAC=0.5 DECAY_TYPE=sqrt_time \
LOGDIR_ROOT=./logdir/proprio ./run_dmc_lipschitz_seeds.sh
```

Pixel DMC:

```bash
SEEDS="0 1 2 3 4" ENV_NAME=dmc_cheetah_run STEPS=1000000 \
PRIOR_LAM=0.0 POST_LAM=0.25 SAMPLE_FRAC=0.5 DECAY_TYPE=sqrt_time \
LOGDIR_ROOT=./logdir/vision ./run_dmc_pixel_lipschitz_seeds.sh
```

To initialize from a checkpoint, pass the path explicitly:

```bash
PRETRAINED_CHECKPOINT=/path/to/ckpt/step_00250000_step \
PRETRAINED_CHECKPOINT_REGEX='^(enc|dec)/' \
./run_dmc_lipschitz_seeds.sh
```

## Evaluation

Evaluate checkpoint folders with:

```bash
CHECKPOINT_BASE=./logdir/proprio \
EVAL_OUTPUT_DIR=./evals/proprio \
TARGET_CKPT_STEP=100000 \
./run_eval_proprio_ckpts.sh
```

Use `LIST_ONLY=true` to inspect what would be evaluated before launching jobs.

## Processing Scores

Process evaluation JSONL files into per-seed and aggregate arrays:

```bash
python process_evals.py \
  --input ./evals/proprio \
  --output ./processed_scores/proprio
```

Generate grid plots from processed NPZ files:

```bash
python plot_grid_individuals.py --processed-root ./processed_scores/proprio --output ./plots
python plot_grid_xmax.py --processed-root ./processed_scores/proprio --output ./plots
```

The plotting scripts expect the aggregate filenames produced by
`process_evals.py`.

## Smoothness Analysis

Run perturbation smoothness analysis against an experiment directory that
contains a `ckpt/` subdirectory:

```bash
python analyze_smoothness_2.py \
  --checkpoint_dir ./logdir/proprio/example_run \
  --all_checkpoints \
  --skip_steps 5
```

Compare saved smoothness outputs with:

```bash
python compare_lipschitz.py \
  --baseline_dir /path/to/baseline_run \
  --lipschitz_dir /path/to/gpld_run
```

## Regularizer arms beyond GPLD

This tree also implements VAT, noise-consistency (RPT), input-noise injection
and spectral normalization, all on the same posterior head and the same
training loop. See *Smoothness regularizer arms* in README.md for the flags,
and run them with `run_arm.sh`. `python tests/test_arms_selfcheck.py` validates
a fresh clone on CPU in seconds.

**Effective lambda changed after the paper.** The penalty is now normalized by
the sampling fraction, so effective lambda equals `POST_LAM` at any
`SAMPLE_FRAC`; the original release gave `POST_LAM * SAMPLE_FRAC`. A published
run at `POST_LAM=0.5, SAMPLE_FRAC=0.5` corresponds to **`POST_LAM=0.25`** here.
The two agree bitwise at `SAMPLE_FRAC=1.0`.

## Reproducibility notes

The run scripts set `PYTHONHASHSEED`, `TF_DETERMINISTIC_OPS`, and `TF_CUDNN_DETERMINISTIC` for each seed where applicable. However, exact reproducibility is not expected due to JAX/GPU nondeterminism, simulator behavior, hardware differences, and stochastic reinforcement-learning training. The provided scripts and configurations are intended to reproduce the experimental setup and approximate performance trends reported in the paper.

## Fresh-Clone Validation

After publishing, validate the repository from outside the working tree:

```bash
rm -rf /tmp/gpld-mbrl-fresh
git clone git@github.com:romils9/gpld-mbrl.git /tmp/gpld-mbrl-fresh
cd /tmp/gpld-mbrl-fresh
conda create -n gpld-mbrl-test python=3.11 -y
conda activate gpld-mbrl-test
pip install -U pip setuptools wheel
pip install -e .
python -m compileall dreamerv3 embodied
python - <<'PY'
import dreamerv3
import embodied
import plotting_neurips
print("fresh clone imports ok")
PY
```
