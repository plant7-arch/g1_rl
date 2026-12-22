<h1 align="center">
  <img src="assets/logo.png" height="48" align="absmiddle" alt="g1_rl logo" />
  &nbsp;Unitree G1 RL
</h1>

<h3 align="center">GPU reinforcement learning for Unitree G1 locomotion</h3>

<p align="center">
  <a href="https://plant7-arch.github.io/g1_rl/"><img src="https://img.shields.io/badge/Live_Demo-Try_in_Browser-c724c4?style=flat&logo=googlechrome&logoColor=white" alt="Live Demo" /></a>
  <a href="#results-v102"><img src="https://img.shields.io/badge/Readiness-13%2F13_Passed-22c55e?style=flat&logo=checkmarx&logoColor=white" alt="Readiness 13/13" /></a>
  <a href="pretrained/g1_walk_v102/"><img src="https://img.shields.io/badge/Pretrained-ONNX_%2B_NPZ-005CED?style=flat&logo=onnx&logoColor=white" alt="Pretrained ONNX + NPZ" /></a>
  <a href="notebooks/kaggle_overnight.ipynb"><img src="https://img.shields.io/badge/Train-Kaggle_2xT4-20BEFF?style=flat&logo=kaggle&logoColor=white" alt="Kaggle 2xT4" /></a>
  <a href="https://mujoco.readthedocs.io/en/stable/mjx.html"><img src="https://img.shields.io/badge/Physics-MuJoCo_MJX-E65100?style=flat&logo=google&logoColor=white" alt="MuJoCo MJX" /></a>
</p>

<p align="center">
  <a href="g1_rl/ppo.py"><img src="https://img.shields.io/badge/PPO-Pure_JAX-8B5CF6?style=flat&logo=python&logoColor=white" alt="Pure JAX PPO" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.10+" /></a>
  <a href="https://github.com/plant7-arch/g1_rl/releases/tag/v1.0.2"><img src="https://img.shields.io/badge/Version-v1.0.2-1f2937?style=flat&logo=github&logoColor=white" alt="Version v1.0.2" /></a>
  <a href="https://github.com/plant7-arch/g1_rl/actions/workflows/ci.yml"><img src="https://github.com/plant7-arch/g1_rl/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
</p>

<div align="center">
  <a href="https://plant7-arch.github.io/g1_rl/">
    <img width="720" height="404" alt="Unitree G1 robustness demo (push recovery, 9° slope, 12 kg payload)" src="assets/demo.webp" />
  </a>
</div>

<p align="center">
  <em>Push recovery, 9° slope, and 12 kg payload. <a href="https://plant7-arch.github.io/g1_rl/">Try the interactive demo in your browser.</a></em>
</p>

<br />

This repo trains walking policies for the 29-DOF Unitree G1 humanoid (using the [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) model) in MuJoCo MJX. It simulates 8,192 robots in parallel on GPU with per-episode domain randomisation, trains with a custom PPO implementation in plain JAX (no Flax, Optax, or Brax), and exports a standalone `policy.onnx` plus `.npz` weights that run on CPU MuJoCo or in the browser without JAX.

Unlike `unitree_rl_gym` or `mujoco_playground`, everything trains on free Kaggle 2× T4 GPUs with no Isaac Lab setup. The repo also includes a 13-check readiness suite covering push recovery, slopes, IMU drift, out-of-distribution stress tests, and full-mesh CPU sim-to-sim verification.

## Results (`v1.0.2`)

Fine-tuned for 100.1M env steps (509 iterations, 2.11 h on Kaggle 2× T4) from `v1.0.1` (`g1_walk_v101`, 350M steps from scratch). The full progression from `v0.8` to `v1.0.2` is in [docs/training_log.md](docs/training_log.md).

| Readiness check / metric | `v1.0.0` | `v1.0.1` | `v1.0.2` | Target |
|---|---|---|---|---|
| **Readiness checks passed** | 2 / 13 | 10 / 13 | **13 / 13** | 13 / 13 |
| Nominal grid survival | 0.97 | 1.00 | **1.00** | ≥ 0.98 |
| Nominal linear velocity error (m/s) | 0.59 | 0.11 | **0.10** | ≤ 0.20 |
| Nominal yaw-rate error (rad/s) | 0.24 | 0.34 | **0.19** | ≤ 0.25 |
| Nominal actions pinned at ±1 | 0.00 | 0.12 | **0.00** | ≤ 0.05 |
| Small commands (mean fraction achieved) | 0.27 | 0.54 | **0.60** | ≥ 0.60 |
| Training conditions survival (full DR + pushes) | 0.01 | 0.95 | **0.94** | ≥ 0.90 |
| Push recovery: walk / stand (m/s) | 0.00 / 0.00 | 1.50 / 1.00 | **1.00 / 1.00** (up to 1.50) | ≥ 0.50 |
| Sim-to-sim CPU (training / full mesh) | 0.78 / 0.78 | 1.00 / 1.00 | **1.00 / 1.00** (fwd 1.0 err 0.05) | 1.00 |
| Slopes ≤ 6° survival / stand drift (m/s) | 0.08 / 2.00 | 1.00 / 0.07 | **1.00 / 0.07** (survives 9°) | 1.00 / ≤ 0.15 |
| IMU ±3° off: stand drift (m/s) | 2.00 | 0.08 | **0.07** | ≤ 0.15 |
| Standalone `run_mujoco.py` (10 s @ 0.5 m/s) | 0.00 m | 4.98 m | **5.10 m** (0 falls) | 5.00 m |

OOD stress tests (`v1.0.2`, walking at 0.5 m/s): 100% survival at 12 kg payload, friction 0.2–1.5, `kp` ×0.7–1.5, `kd` ×0.5–2.0, ±6 cm CoM offset, and 3-step latency. Cost of Transport is `0.87` and stance-foot slip is `0.15 m/s`.

## Quick start

### 1. Try it in your browser

<a href="https://plant7-arch.github.io/g1_rl/"><img src="https://img.shields.io/badge/Live_Demo-Try_in_Browser-c724c4?style=flat&logo=googlechrome&logoColor=white" alt="Live Demo" /></a>

Steer the pretrained `v1.0.2` policy in real time, switch between 4 demo presets, tilt the ground (`-9°` to `+9°`), add up to `+12 kg` of torso payload, and click anywhere in the 3D scene (or press `P`) to apply 3D pushes. Everything runs locally in your browser using `mujoco-js` and `onnxruntime-web`, with no install required.

### 2. Run the pretrained policy locally (CPU, no JAX)

```bash
git clone https://github.com/plant7-arch/g1_rl.git && cd g1_rl

# With uv (recommended)
uv venv && source .venv/bin/activate
uv pip install numpy mujoco onnxruntime

# Interactive full-mesh MuJoCo viewer
python deploy/run_mujoco.py \
  --onnx pretrained/g1_walk_v102/policy.onnx \
  --xml assets/scene.xml \
  --viewer
```

If you prefer `pip`, replace `uv pip install` with `pip install`.

Viewer controls (also printed in the terminal on launch, with an interactive on-screen HUD):

- **Move:** `W`/`S` or `Up`/`Down` forward speed, `A`/`D` or `Left`/`Right` yaw rate, `Q`/`E` or `,`/`.` lateral strafe, `Space` stop
- **Environment & pushes:** `P` random 360° push, `G` cycle slope (`0°` / `+9°` / `-9°`), `[`/`]` adjust slope (`-9°` to `+9°`), `B` toggle `+12 kg` payload, `-`/`=` adjust payload (`0`–`12 kg`)
- **Demo presets:** `1` Push walk, `2` 9° slope, `3` +12 kg load, `4` Sprint + yaw
- **Mouse / touchpad:** left-click viewport for 3D push from any angle, left-drag orbit, `Shift` + left-drag (or right-drag) pan, scroll zoom, `Ctrl` + left-drag to pull body, `Ctrl` + `Shift` + left-drag to rotate body
- **Viewer:** `H` or `Tab` toggle HUD, `R` reset, `Esc` or `Ctrl+C` quit

### 3. Full install (training, evaluation, tests)

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[gpu,viz,export,dev]"   # drop `gpu` on CPU-only machines

python scripts/check_setup.py
python scripts/train.py --preset smoke      # < 5 min sanity run
python -m pytest -q                         # 67 CPU unit + integration tests
```

Pass `--platform cpu` to any script to force CPU execution.

### 4. Train on Kaggle (2× T4 GPU, Internet on)

Open [`notebooks/kaggle_overnight.ipynb`](notebooks/kaggle_overnight.ipynb) for a full overnight run, or [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) for interactive phase checks, and click **Run All**.

## Documentation

- [`docs/architecture.md`](docs/architecture.md): environment setup, 22-term reward design, domain randomisation, custom JAX PPO, evaluation suite, ONNX export, and MJX notes.
- [`docs/training_log.md`](docs/training_log.md): run history from `v0.8` to `v1.0.2`, covering collapse recovery, symmetry and bound losses, and OOD robustness.

## Project layout

```text
assets/                  MuJoCo Menagerie unitree_g1 (scene_mjx.xml = training, scene.xml = full mesh)
deploy/run_mujoco.py     Standalone ONNX runner (numpy + mujoco + onnxruntime only)
docs/                    Architecture notes and v0.8–v1.0.2 training log
g1_rl/                   Core library: MJX env, rewards, DR, pure-JAX PPO, trainer, eval, sim2sim, ONNX export
notebooks/               Kaggle 2× T4 notebooks (interactive checks + overnight training)
pretrained/g1_walk_v102/ Shipped 13/13 policy (policy.onnx, policy_final.npz, policy_final.json)
scripts/                 CLI entrypoints (train, evaluate, export, play, benchmark, plot_metrics)
tests/                   Pytest suite (runs on GPU or CPU with buffer-donation emulation)
web/                     Interactive browser demo (mujoco-js + onnxruntime-web + Three.js)
```

## Credits and license

Released under the [MIT License](LICENSE). The Unitree G1 MJCF/mesh model is from [Google DeepMind MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) (see [`assets/LICENSE`](assets/LICENSE)).
