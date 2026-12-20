# Training Log & Version History (`v0.8 → v1.0.2`)

Design iterations, failure analyses, and empirical lessons from training Unitree G1 walking policies on Kaggle 2× T4 GPUs.

## Versioning workflow

Each release bumps `__version__` in `g1_rl/__init__.py` and tags `v<version>` on `main`. Kaggle notebooks clone either a pinned tag (`GIT_REF = "v1.0.2"`) or `main`. Run outputs (`outputs/`, checkpoints) are git-ignored; shipped policies live under `pretrained/`.

## `v0.8` — Arm saturation & gait symmetry

`g1_walk_v1` and `v2` held the right arm back and straight while standing (shoulder pitch and elbow outputs pinned at `+1`, the action limit). Root causes: low arm posture weight, zero gradient once a clipped mean passed `+1`, and no left-right symmetry objective (both runs used seed 0).

**Changes:** added bound loss, left-right mirror loss (`symmetry.py`), a `0.25` rad action range for the arms (`action_scale_overrides`), and the `arm_still` reward.

## `v0.9` & `v0.9.1` — Findings from the `v3` test campaign

A 2,450-episode CPU MuJoCo test of `g1_walk_v3` uncovered four main weak spots; `v0.9` targeted each:

| Finding in `v3` | Change in `v0.9` |
|---|---|
| No sense of own velocity: walked off slopes and with a tilted IMU (0.35–0.45 m/s while told to stand) | 5-frame observation history; 60% of episodes on 0–10° slopes; IMU tilt, gyro bias, and encoder offsets randomised |
| Ignored commands below ~0.2 m/s and ~0.3 rad/s | Sharp tracking terms (`σ = 0.05`) beside broad ones, 20% small commands, deadband 0.05 |
| Legs collided when stepping sideways; weak against side pushes while standing | `self_collision` penalty, `feet_distance −30`, 20% standing, pushes to 1.0 m/s |
| Fell at `kp ×0.7`, payload 12 kg, 4-step latency | `kp ×0.75–1.25`, payload to 8 kg, latency up to 2 steps, friction 0.3–1.2 |

**`v0.9.1` fix:** `v0.9.0` replaced broad tracking kernels with `σ = 0.1`. Positive reward shrank so much that the entropy bonus dominated: action std rose from 0.4 to 0.8, falls stayed at 50–60% for 1,000 iterations, and `g1_walk_v4` turned at only ~35% of commanded yaw rate. `v0.9.1` restored `σ = 0.25`, kept sharp `σ = 0.05` terms, lowered entropy bonus to `0.002`, and capped action std at `1.0`.

*(Note: real uneven terrain / heightfields are left for a future version because MJX heightfields require rewriting the analytic foot-contact code; slopes are modelled exactly via gravity tilt.)*

## `v1.0` — Lessons from `v1–v4`

CPU MuJoCo evaluation of `g1_walk_v4` (`v0.9.0`) vs. `v3` showed large robustness gains:
- Standing push survival at 1.0 m/s: `33% → 94%`
- 9° slopes survived walking and standing
- Self-contacts: `37% → 0%`
- Survived 15 kg payload and `kp ×0.7`

However, command tracking degraded: yaw rate dropped to ~35% of target (`v3`: 99%), top speed fell to 0.77 m/s at 1.0 m/s command (`v3`: 0.96), and 17% of actions sat at ±1 (ankle roll 70–90%, shoulder roll 54–85%).

| Diagnostic test | Result | Action in `v1.0` |
|---|---|---|
| Score `v3` and `v4` trajectories under both reward sets | Both reward sets rated `v3` ~20% higher than `v4`—`v4` was trapped in a poor optimum because `σ = 0.1` gave near-zero gradient at large errors | Broad `σ = 0.25` + sharp `σ = 0.05` terms; std cap `1.0` |
| Seven CPU fine-tunes of `v4` (warm start, critic warm-up, lr `1e-4`) | Yaw tracking stayed flat at `0.18`; starting at `1e-3` spiked KL to `0.37` | Train from scratch (`--init-policy` kept for later fine-tuning once turning works) |
| Ankle-roll action scale `0.25` | Saturation `19% → 7%`, but top speed −18% | Keep `0.5` (`v3` had 2% saturation at `0.5`) |
| Bound loss `2.0` vs `0.5` | Saturation `1%` vs `8%`; tracking dropped in both | Middle ground (`1.0`) |
| Hand capsules vs hips/thighs | Penalised in `v4` training model (causing arms spread at limit), rarely touched in full mesh model | Exclude hand–hip/thigh pairs from `self_collision`; keep leg–leg contacts |

`pretrained/g1_walk_v4/` remains in the repo for historical comparison.

## `v1.0.0 → v1.0.2` — Collapse recovery to 13 / 13 readiness checks

- **`v1.0.0` (`g1_walk_final`):** Collapsed to standing still (**2 / 13** checks, 0.00 m walked in 10 s). Lowering `entropy_coef` to `0.002` while raising `bound_coef` and `symmetry_coef` to `1.0` made standing still score higher than walking.
- **`v1.0.1` (`g1_walk_v101`, 350M steps from scratch, ~7.1 h on 2× T4):** Raised `tracking_lin_vel` (`1.5 → 2.5`), lowered `alive` (`0.25 → 0.10`), required both feet to match the gait clock in `gait_contact`, lowered `air_time_target` (`0.30 → 0.20` s), restored `entropy_coef = 0.005` with `std ≤ 0.75`, and added an early-collapse abort guard. Passed **10 / 13** checks (4.98 m / 10 s walk, 0.11 m/s linear error, 100% CPU sim-to-sim, 9° slopes, 1.5 m/s walk pushes), missing yaw error (`0.34` rad/s), small commands (`0.54`, pure-yaw only), and upper-body saturation (`0.12`).
- **`v1.0.2` (`g1_walk_v102`, 100.1M-step warm-start `--preset finetune` from `v1.0.1`, 2.11 h on 2× T4):** Raised `tracking_ang_vel` (`1.0 → 2.0`) and `tracking_ang_vel_fine` (`0.5 → 0.8`), added 12% pure in-place yaw commands (`pure_yaw_prob = 0.12`), moved bound-loss margin to `0.90` (`bound_coef = 1.5`), raised `shoulder_pitch` pose weight (`0.2 → 0.8`), and ran at `dr_level = 1.0` with `entropy_coef = 0.001` and 20 critic warm-up iterations. Passed **13 / 13** readiness checks with zero regressions.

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
