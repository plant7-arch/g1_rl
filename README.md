&lt;div align=&quot;center&quot;&gt;

&lt;h1&gt;
  &lt;img src=&quot;assets/logo.png&quot; height=&quot;48&quot; align=&quot;absmiddle&quot; alt=&quot;g1_rl logo&quot; /&gt;
  &amp;nbsp;g1_rl
&lt;/h1&gt;

&lt;h3&gt;End-to-End GPU Reinforcement Learning for Unitree G1 Locomotion&lt;/h3&gt;

&lt;p&gt;
  &lt;a href=&quot;https://github.com/plant7-arch/g1_rl/actions/workflows/ci.yml&quot;&gt;&lt;img src=&quot;https://github.com/plant7-arch/g1_rl/actions/workflows/ci.yml/badge.svg&quot; alt=&quot;CI&quot; /&gt;&lt;/a&gt;
  &lt;a href=&quot;#results-v102--13--13-readiness-checks&quot;&gt;&lt;img src=&quot;https://img.shields.io/badge/Readiness-13%2F13_Passed-22c55e?style=flat&amp;logo=checkmarx&amp;logoColor=white&quot; alt=&quot;Readiness 13/13&quot; /&gt;&lt;/a&gt;
  &lt;a href=&quot;pretrained/g1_walk_v102/&quot;&gt;&lt;img src=&quot;https://img.shields.io/badge/Pretrained-ONNX_%2B_NPZ-005CED?style=flat&amp;logo=onnx&amp;logoColor=white&quot; alt=&quot;Pretrained ONNX + NPZ&quot; /&gt;&lt;/a&gt;
  &lt;a href=&quot;notebooks/kaggle_overnight.ipynb&quot;&gt;&lt;img src=&quot;https://img.shields.io/badge/Train-Kaggle_2xT4-20BEFF?style=flat&amp;logo=kaggle&amp;logoColor=white&quot; alt=&quot;Kaggle 2xT4&quot; /&gt;&lt;/a&gt;
  &lt;a href=&quot;https://mujoco.readthedocs.io/en/stable/mjx.html&quot;&gt;&lt;img src=&quot;https://img.shields.io/badge/Physics-MuJoCo_MJX-E65100?style=flat&amp;logo=google&amp;logoColor=white&quot; alt=&quot;MuJoCo MJX&quot; /&gt;&lt;/a&gt;
  &lt;a href=&quot;g1_rl/ppo.py&quot;&gt;&lt;img src=&quot;https://img.shields.io/badge/PPO-Pure_JAX-8B5CF6?style=flat&amp;logo=python&amp;logoColor=white&quot; alt=&quot;Pure JAX PPO&quot; /&gt;&lt;/a&gt;
&lt;/p&gt;

&lt;p&gt;
  &lt;a href=&quot;pyproject.toml&quot;&gt;&lt;img src=&quot;https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&amp;logo=python&amp;logoColor=white&quot; alt=&quot;Python 3.10+&quot; /&gt;&lt;/a&gt;
  &lt;a href=&quot;https://github.com/plant7-arch/g1_rl/releases/tag/v1.0.2&quot;&gt;&lt;img src=&quot;https://img.shields.io/badge/Version-v1.0.2-1f2937?style=flat&amp;logo=github&amp;logoColor=white&quot; alt=&quot;Version v1.0.2&quot; /&gt;&lt;/a&gt;
&lt;/p&gt;

&lt;br /&gt;

&lt;img width=&quot;720&quot; height=&quot;405&quot; alt=&quot;Unitree G1 walking demo&quot; src=&quot;https://github.com/user-attachments/assets/d867687a-e872-49ec-ab67-284d432430f9&quot; /&gt;

&lt;/div&gt;

A from-scratch GPU reinforcement learning pipeline that teaches the 29-DOF **Unitree G1** humanoid ([MuJoCo Menagerie](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fgoogle-deepmind%2Fmujoco_menagerie%2Ftree%2Fmain%2Funitree_g1)) to track velocity commands on flat ground and slopes, with full sim-to-sim verification and standalone ONNX export.

- **Simulation:** MuJoCo **MJX** runs 8,192 robots in parallel on GPU with per-episode domain randomisation.
- **Learning:** **Custom PPO** written in plain JAX (no Flax, Optax, or Brax); training stays entirely on device.
- **Deployment:** Self-contained `policy.onnx` + portable `.npz` weights that run on CPU MuJoCo with zero JAX dependency.

## Results (`v1.0.2` — 13 / 13 Readiness Checks)

Fine-tuned for 100.1M env steps (509 iterations, 2.11 h on Kaggle 2× T4) from `v1.0.1` (`g1_walk_v101`, 350M steps from scratch). Full version progression (`v0.8 → v1.0.2`) is in [docs/training\_log.md](https://www.google.com/search?q=docs%2Ftraining_log.md).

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

OOD stress tests (`v1.0.2`, walking 0.5 m/s): 100% survival at 12 kg payload, friction 0.2–1.5, `kp` ×0.7–1.5, `kd` ×0.5–2.0, ±6 cm CoM offset, and 3-step latency; Cost of Transport `0.87`, stance-foot slip `0.15 m/s`.

## Quick start

### 1. Run the pretrained `v1.0.2` policy locally (CPU, no JAX needed)

```bash
# With uv (recommended)
uv venv && source .venv/bin/activate
uv pip install numpy mujoco onnxruntime

# Interactive full-mesh MuJoCo viewer
python deploy/run_mujoco.py \
  --onnx pretrained/g1_walk_v102/policy.onnx \
  --xml assets/scene.xml \
  --viewer
```

*(Prefer `pip`? Replace `uv pip install` with `pip install`.)*

### 2. Full install (training, evaluation, tests)

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[gpu,viz,export,dev]"   # drop `gpu` on CPU-only machines

python scripts/check_setup.py
python scripts/train.py --preset smoke      # < 5 min sanity run
python -m pytest -q                         # 67 CPU unit + integration tests
```

Use `--platform cpu` on any script to force CPU.

### 3. Train on Kaggle (2× T4 GPU, Internet on)

Open [notebooks/kaggle\_overnight.ipynb](https://www.google.com/search?q=notebooks%2Fkaggle_overnight.ipynb) (full overnight run) or [notebooks/kaggle\_train.ipynb](https://www.google.com/search?q=notebooks%2Fkaggle_train.ipynb) (interactive phase checks) and click **Run All**.

## Documentation

- **[Architecture \& Pipeline (docs/architecture.md)](https://www.google.com/search?q=docs%2Farchitecture.md)** — Environment, 22-term reward design, domain randomisation, custom JAX PPO, evaluation suite, ONNX export, and MJX design notes.
- **[Training Log \& Lessons (docs/training\_log.md)](https://www.google.com/search?q=docs%2Ftraining_log.md)** — Iterative improvements from `v0.8` through `v1.0.2` (collapse recovery, symmetry/bound losses, OOD robustness).

## Project layout

```text
assets/                  MuJoCo Menagerie unitree_g1 (scene_mjx.xml = training, scene.xml = full mesh)
deploy/run_mujoco.py     Standalone ONNX runner (numpy + mujoco + onnxruntime only)
docs/                    Detailed architecture notes and v0.8–v1.0.2 training log
g1_rl/                   Core library: MJX env, rewards, DR, pure-JAX PPO, trainer, eval, sim2sim, ONNX export
notebooks/               Kaggle 2× T4 notebooks (interactive checks + overnight training)
pretrained/g1_walk_v102/ Shipped 13/13 policy (policy.onnx, policy_final.npz, policy_final.json)
scripts/                 CLI entrypoints (train, evaluate, export, play, benchmark, plot_metrics)
tests/                   Pytest suite (runs on GPU or CPU with buffer-donation emulation)
```

## Credits

Unitree G1 MJCF/mesh model from [Google DeepMind MuJoCo Menagerie](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fgoogle-deepmind%2Fmujoco_menagerie%2Ftree%2Fmain%2Funitree_g1) (see [assets/LICENSE](https://www.google.com/search?q=assets%2FLICENSE)).
