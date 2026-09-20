# GPLD-MBRL

GPLD-MBRL is a research codebase for DreamerV3 with gradient-penalty Lipschitz
regularization. It keeps the original `dreamerv3` and `embodied` Python package
names while publishing the project as `gpld-mbrl`.

This initial release focuses on GPLD-DreamerV3; future releases may include
additional model-based RL baselines and GPLD variants.

The main addition is a configurable gradient penalty for RSSM latent distributions. The paper’s default GPLD-DreamerV3 setting applies the penalty to the posterior latent probability map, while the code also exposes prior and joint prior-posterior variants for ablations.

## Installation

This code has been prepared for Python 3.11.

```bash
conda create -n gpld-mbrl python=3.11 -y
conda activate gpld-mbrl
pip install -U pip setuptools wheel
pip install -e .
```

The default install uses CPU-compatible JAX. For CUDA runs, install the JAX
wheel that matches your CUDA stack before or after installing this package. For
example:

```bash
pip install -U "jax[cuda12]==0.4.33" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```

DeepMind Control tasks require MuJoCo/EGL system support on headless machines.
Set `MUJOCO_GL=egl` when running on GPU servers without a display.

## Quick Checks

```bash
python -m compileall dreamerv3 embodied
python - <<'PY'
import dreamerv3
import embodied
print("imports ok")
PY
```

A short CPU debug run can be launched with:

```bash
python -m dreamerv3.main \
  --logdir ./logdir/debug/{timestamp} \
  --configs dmc_proprio debug \
  --task dmc_walker_walk \
  --run.steps 1000 \
  --run.envs 1 \
  --run.eval_envs 1 \
  --jax.platform cpu \
  --jax.prealloc False
```

## Training Examples

Proprioceptive DMC with posterior regularization:

```bash
POST_LAM=0.25 PRIOR_LAM=0.0 ENV_NAME=dmc_walker_walk \
SAMPLE_FRAC=0.5 STEPS=1000000 TRAIN_RATIO=512 \
./run_dmc_lipschitz_seeds.sh
```

Pixel DMC with posterior regularization:

```bash
POST_LAM=0.25 PRIOR_LAM=0.0 ENV_NAME=dmc_cheetah_run \
SAMPLE_FRAC=0.5 STEPS=1000000 TRAIN_RATIO=512 \
./run_dmc_pixel_lipschitz_seeds.sh
```

Most experiment settings can be overridden via environment variables. See the
scripts and `dreamerv3/configs.yaml` for the full configuration surface.

## Main configuration knobs

The GPLD experiments can be configured through environment variables passed to the run scripts.

| Paper quantity | Script environment variable | Dreamer config key | Typical value |
|---|---:|---:|---:|
| Posterior penalty coefficient `lambda_post_0` | `POST_LAM` | `agent.dyn.rssm.gp.post_lam` | `0.25` |
| Prior penalty coefficient `lambda_prior_0` | `PRIOR_LAM` | `agent.dyn.rssm.gp.prior_lam` | `0.0` |
| Sampling fraction `rho` | `SAMPLE_FRAC` | `agent.dyn.rssm.gp.sample_frac` | `0.5` |
| GP stochastic rows | `GP_ROWS` | `agent.dyn.rssm.gp.gp_rows` | `32` |
| Random GP row sampling | `GP_ROWS_RANDOM` | `agent.dyn.rssm.gp.gp_rows_random` | `false` |
| Decay type | `DECAY_TYPE` | `agent.dyn.rssm.gp.decay` | `sqrt_time` |
| Minimum decayed coefficient | `MIN_LAM` | `agent.dyn.rssm.gp.min_lam` | `0.001` |
| GP start step | `START_STEP` | `agent.dyn.rssm.gp.start_step` | `0` |
| DMC task | `ENV_NAME` | `task` | `dmc_walker_walk` |
| Training steps | `STEPS` | `run.steps` | `1000000` |
| Train ratio | `TRAIN_RATIO` | `run.train_ratio` | `512` |
| Seed list | `SEEDS` | `seed` per run | `"0 1 2 3 4"` |
| Log directory root | `LOGDIR_ROOT` | `logdir` prefix | `./logdir/proprio` |

> **`SAMPLE_FRAC` no longer scales the penalty.** See *Penalty normalization*
> below before reusing a lambda from the paper.

For example:

```bash
SEEDS="0 1 2 3 4" ENV_NAME=dmc_walker_walk STEPS=1000000 \
PRIOR_LAM=0.0 POST_LAM=0.25 SAMPLE_FRAC=0.5 DECAY_TYPE=sqrt_time \
LOGDIR_ROOT=./logdir/proprio ./run_dmc_lipschitz_seeds.sh
```

## Smoothness regularizer arms

Six arms share one training loop, so they differ in mechanism only. **Exactly
one may be active per run** — the code refuses configurations where two are set,
or where the selector disagrees with the settings, at construction rather than
hours into training.

| `ARM` | mechanism | adds a loss? | strength knob | schedule applies? |
|---|---|---|---|---|
| `baseline` | none | – | – | – |
| `gpld` | Hutchinson penalty on the Frobenius energy of the posterior Jacobian | `gp_post` | `POST_LAM` | yes |
| `vat` | KL against the worst-case eps-perturbation (Miyato et al. 2018) | `vat_post` | `POST_LAM`, `VAT_EPS` | yes |
| `noisec` | KL against a random perturbation (VAT's RPT ablation) | `noise_post` | `POST_LAM`, `NOISE_SIGMA` | yes |
| `noisei` | Gaussian noise added to the head inputs (Bishop) | no | `NOISE_SIGMA` | no — no lambda |
| `sn` | spectral normalization of the posterior output layer | no | `COEFF_OUT` | no — no lambda |

All arms act on the **posterior head** `(h,e) -> probs` by default
(`PRIOR_LAM=0`), matching the published comparators. `_core` (the GRU and
dynamics MLPs) is deliberately untouched, so every arm bounds one-step
transition-probability sensitivity and the comparison stays like-for-like.

### Running an arm

`run_arm.sh` needs no scheduler, so the same command works locally and in Colab:

```bash
ARM=baseline ENV_NAME=dmc_walker_run SEEDS="0 1 2 3 4" ./run_arm.sh
ARM=gpld   POST_LAM=0.25  DECAY_TYPE=sqrt_time ./run_arm.sh
ARM=vat    POST_LAM=0.1   VAT_EPS=0.1          ./run_arm.sh
ARM=noisec POST_LAM=1.0   NOISE_SIGMA=0.1      ./run_arm.sh
ARM=noisei NOISE_SIGMA=0.1                     ./run_arm.sh
ARM=sn     COEFF_OUT=60                        ./run_arm.sh

DRY_RUN=1 ARM=sn ./run_arm.sh    # print the command, run nothing
```

Seeds run serially in one process. `STEPS` counts **agent** steps; env steps are
`STEPS * REPEAT`, so 500000 agent steps at `REPEAT=2` is the 1M env-step
protocol.

### Arm-specific knobs

| Paper quantity | Variable | Dreamer config key | Default |
|---|---|---|---|
| VAT radius eps | `VAT_EPS` | `agent.dyn.rssm.vat.eps` | `0.1` (relative to \|\|x\|\|) |
| VAT probe step xi | `VAT_XI` | `agent.dyn.rssm.vat.xi` | `3.0` |
| VAT xi units | `VAT_XI_MODE` | `agent.dyn.rssm.vat.xi_mode` | `relative_to_eps` |
| VAT power iterations | `POWER_ITERS` | `agent.dyn.rssm.vat.power_iters` | `1` |
| Noise magnitude sigma | `NOISE_SIGMA` | `agent.dyn.rssm.noise.sigma` | `0.1` |
| Spectral cap on the logit layer | `COEFF_OUT` | `agent.dyn.rssm.sn.coeff_out` | `60.0` |
| Projection vs always-divide | `PROJECT` | `agent.dyn.rssm.sn.project` | `True` |
| Power iterations for sigma | `SN_ITERS` | `agent.dyn.rssm.sn.iters` | `32` |
| Clip the RMSNorm gain | `CLIP_NORM_SCALE` | `agent.dyn.rssm.sn.clip_norm_scale` | `True` |

`VAT_XI` is a **multiplier on eps**, not an absolute step: the optimal probe
tracks eps (measured optimum xi = 3*eps at one power iteration), so sweeping
`VAT_EPS` keeps a good probe automatically.

### Notes on the spectral-normalization arm

- **`COEFF_OUT` is the only cap that changes the function.** Every hidden layer
  is followed by RMSNorm, which is scale-invariant, so normalizing a hidden
  kernel is vacuous — scaling `dyn/obs0/kernel` by 10x moves the posterior
  logits by under 5e-4 relative. `COEFF` exists only for the control that
  demonstrates this and requires `ALLOW_HIDDEN_ONLY=True`.
- **The cap binds only once sigma exceeds it** (`PROJECT=True`, the Gouk
  projection). sigma of the logit layer is ~2.4 at initialization and ~111-136
  trained, so a run at `COEFF_OUT=120` may stay unconstrained for most of
  training. `sn_post_sigma`, `sn_post_scale` and `sn_post_binding` are logged
  every step so you can see when a cell starts constraining.
- **It is partly a temperature knob.** The logit layer is near rank-1, so
  capping sigma largely rescales the logits, which is softmax temperature.
  Report posterior entropy alongside scores for SN runs.
- What may be claimed: each wrapped matrix is constrained to spectral norm c,
  bounding the head's sensitivity **up to the normalization layer**. Not "the
  network is c-Lipschitz" — the upstream factor is ~g/rms(z), bounded only by
  g/sqrt(eps) ~ 100g.

### Validating a fresh clone

```bash
python tests/test_arms_selfcheck.py
```

Runs on CPU in seconds, with no GPU and no network. It checks that every arm
produces its expected loss terms, that the guards reject useless
configurations, that spectral normalization with an unreachable cap is
**bitwise identical** to `baseline`, that a binding cap lands exactly on
`COEFF_OUT`, and that injection perturbs the forward pass without adding a loss.

## Penalty normalization: effective lambda changed after the paper

The gradient penalty is now normalized by the sampling fraction, so the
effective coefficient equals `POST_LAM` regardless of `SAMPLE_FRAC`. The
original release computed the penalty over the subsample **without** rescaling,
so its effective coefficient was `POST_LAM * SAMPLE_FRAC`.

To reproduce a published run that used `POST_LAM=0.5, SAMPLE_FRAC=0.5`
(effective 0.25), set **`POST_LAM=0.25`** with this code, at any
`SAMPLE_FRAC`. Verified: at `SAMPLE_FRAC=1.0` the two implementations agree
bitwise; at 0.5 and 0.25 the old penalty is exactly 0.5x and 0.25x the new one.

`SAMPLE_FRAC` now sets estimator variance and cost, not strength.

## Running on Colab

```python
!git clone <this-repo> && cd <repo> && pip install -r requirements.txt
```

```python
import os
os.environ['MUJOCO_GL'] = 'egl'          # headless rendering
!ARM=sn COEFF_OUT=60 ENV_NAME=dmc_walker_run SEEDS="0" \
  STEPS=500000 LOGDIR_ROOT=/content/drive/MyDrive/logdir ./run_arm.sh
```

- **Write logs to Drive** (`LOGDIR_ROOT`) so checkpoints survive a disconnect.
- **`SEEDS="0"` per cell.** Seeds run serially, and one 1M env-step seed takes
  roughly 3-5 h depending on the GPU and arm. Five seeds in one cell will
  outlive the session.
- **Lower `ENVS`** (e.g. `ENVS=8`) on a small GPU; the default of 16 parallel
  envs is tuned for an A100/4090.
- **`PREALLOC=False`** if something else shares the GPU.
- **Resuming:** point `--logdir` at an existing run directory and training
  continues from the last checkpoint. Note the replay buffer is **not** saved,
  so a resumed run restarts with an empty buffer.

## Reproduction

See `REPRODUCTION.md` for environment setup, training, evaluation, score
processing, smoothness analysis, and fresh-clone validation notes.

## Citation

If you use this repository, please cite our GPLD paper:

```bibtex
@misc{sonigra2026dreamingsmoothlysampleefficiently,
      title={Dreaming Smoothly and Sample Efficiently with Gradient Penalized Latent Dynamics}, 
      author={Romil V. Sonigra and P. R. Kumar},
      year={2026},
      eprint={2605.23089},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.23089}, 
}
```

This repository builds on DreamerV3. Please also cite the original DreamerV3 paper:

```bibtex
@article{hafner2025dreamer,
  title={Mastering diverse control tasks through world models},
  author={Hafner, Danijar and Pasukonis, Jurgis and Ba, Jimmy and Lillicrap, Timothy},
  journal={Nature},
  volume={640},
  pages={647--653},
  year={2025},
  doi={10.1038/s41586-025-08744-2}
}
```

## License

The code is released under the MIT License. See `LICENSE` and `NOTICE`.
