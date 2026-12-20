# Architecture & Pipeline

Technical reference for the `g1_rl` training, evaluation, and deployment pipeline (Phases 0–6).

## Pipeline status

| Phase | What | State | 
| ----- | ----- | ----- | 
| 0 | Environment setup, MJX correctness check, throughput benchmark, time estimate | **done** | 
| 1 | `G1Env` (reset/step/obs/termination, auto-reset, commands, gait clock) | **done** | 
| 2 | Rewards (22 terms, unit-tested, balance check in sim) | **done** | 
| 3 | Domain randomisation, action latency, pushes, curriculum level | **done** | 
| 4 | PPO from scratch, multi-GPU train step, checkpoints/resume, policy export, logging, curriculum | **done** | 
| 5 | Evaluation: MJX suite (GPU, CPU fallback), sim-to-sim in CPU MuJoCo incl. full mesh model, report, local viewer | **done** | 
| 6 | Export: ONNX with embedded robot constants, portable `.npz`, standalone MuJoCo runner, numerical + closed-loop checks | **done** | 

## Environment (Phase 1)

|  |  | 
| ----- | ----- | 
| Control | 50 Hz, 5 physics substeps of 4 ms. Action `a ∈ [-1, 1]^29` → PD target `home + s·a` (clipped to joint range); `s = 0.5` rad for legs and waist, `0.25` rad for arms (`v0.8`, `action_scale_overrides`) | 
| Policy obs (5 × 100) | Last 5 frames, newest first (`v0.9`). One frame: gyro, gravity in body frame, command `(vx, vy, ωz)`, `joint_pos − home`, `joint_vel`, `last_action`, gait clock cos/sin (2 feet). Uniform noise plus episode sensor errors (IMU tilt, gyro bias, encoder offsets) | 
| Critic obs (212) | Clean current frame + base linear velocity, pelvis height, foot contact, foot height, foot air time, actuator torque / limit, episode randomisation (friction, payload, CoM offset, `kp`/`kd` scales, latency, recent push, slope, IMU tilt, gyro bias) | 
| Commands | `vx ∈ [−0.6, 1.0]` m/s, `vy ∈ [−0.5, 0.5]` m/s, `ωz ∈ [−1, 1]` rad/s; 20% stand-still, 20% small (`|vx|, |vy| ≤ 0.3`, `|ωz| ≤ 0.4`), deadband 0.05; resampled every 5–10 s | 
| Reset | `knees_bent` pose + joint noise, random heading and xy, small base velocity; lowest foot placed on the floor | 
| Termination | Pelvis < 0.5 m, tilt > 60°, or non-finite state. Time limit 20 s (flagged as truncation, not failure) | 
| Foot contact | Analytic: lowest point of each foot's 3 collision capsules above the flat floor | 

`env.obs_layout` (one frame; current frame is `obs[:100]`) and `env.priv_layout` give named slices into the observation vectors.

## Rewards (Phase 2)

Per step: `r = max(Σ wᵢ·termᵢ·dt, 0) + w_term·fell·dt` (`dt = 0.02` s). Weights live in `config.RewardConfig.weights`; weight `0` disables a term. Logged per term as `reward/<name>` (already weighted and `dt`-scaled, so values are shares of the return).

| Group | Term | Weight | What it measures | 
| ----- | ----- | ----- | ----- | 
| Task | `tracking_lin_vel` | 1.5 | `exp(−‖v_xy,cmd − v_xy‖² / 0.25)`, velocity in heading frame (raised to 2.5 in `v1.0.1`) | 
|  | `tracking_ang_vel` | 1.0 | `exp(−(ω_z,cmd − ω_z)² / 0.25)` (0.75 before `v0.7`, 2.0 in `v1.0.2`) | 
|  | `tracking_lin_vel_fine` / `tracking_ang_vel_fine` | 0.5 / 0.5 | Same errors with `σ = 0.05`: small errors and ignored small commands cost reward (`v0.9.1`; ang raised to 0.8 in `v1.0.2`) | 
|  | `alive` | 0.25 | 1 every step (lowered to 0.10 in `v1.0.1`) | 
| Gait | `feet_phase` | 1.0 | Swing-foot height follows the clock (peak 8 cm); both feet down when standing (\*) | 
|  | `gait_contact` | 0.5 | Contact pattern matches the clock | 
|  | `feet_air_time` | 1.0 | On touchdown: `min(air − target, 0.2 s)`; negative for shuffling steps; only while moving | 
|  | `feet_slip` | −0.25 | `‖v_xy‖²` of feet in contact | 
|  | `feet_flat` | −2 | `1 − cos(sole tilt)` for feet in contact | 
|  | `feet_distance` | −30 | Feet closer than 15 cm sideways (they stand 24 cm apart; −10 before `v0.9`) | 
|  | `self_collision` | −1 | Number of robot–robot contact pairs in penetration (`v0.9`) | 
| Base | `lin_vel_z` / `ang_vel_xy` / `orientation` / `base_height` | −1 / −0.05 / −2 / −10 | Bouncing, wobbling, leaning, pelvis away from 0.74 m | 
| Posture | `pose` | −0.5 | Per-joint weighted `(q − q_home)²`: free hips/knees, light arm swing, stiff hip roll/yaw, waist, wrists | 
|  | `stand_still` | −0.2 | `Σ|q − q_home|` when standing (\*) | 
|  | `arm_still` | −1 | `Σ (q − q_home)²` over shoulder/elbow/wrist joints when standing (\*) (`v0.8`) | 
|  | `joint_limits` | −5 | Beyond 95% of each joint range | 
| Effort | `joint_vel` / `joint_acc` / `torques` / `energy` / `action_rate` | −1e−3 / −2.5e−7 / −1e−5 / −1e−4 / −0.05 | Regularisation | 
| Failure | `termination` | −50 | On a fall, added after the clip (−1.0 per fall) | 

(\*) "Standing" = zero command **and** base slower than 0.25 m/s (`stand_recovery_speed`, `v0.7`). If a standing robot is pushed and starts sliding, the feet follow the gait clock and `stand_still` is off, so a recovery step is rewarded instead of penalised. The reward uses the command the action was chosen for, so a command change does not mis-credit the step on which it happens.

## Domain randomisation (Phase 3)

Sampled once per episode (`config.DomainRandConfig`), applied every step by writing values into each env's copy of the MJX model, so under `vmap` every robot is different.

| Parameter | Range (level 1) | Nominal | 
| ----- | ----- | ----- | 
| Floor friction (all floor contacts) | 0.3 – 1.2 | 1.0 | 
| Link masses (inertia scaled with them) | ×0.9 – 1.1 per link | ×1 | 
| Torso payload | −1 – +8 kg | 0 | 
| Torso centre-of-mass offset | ±3 cm per axis | 0 | 
| Motor stiffness `kp` / damping `kd` | ×0.75 – 1.25 / ×0.7 – 1.3 per motor | ×1 | 
| Joint friction / armature | ×0.5 – 2.0 / ×0.95 – 1.05 per joint | ×1 | 
| Action latency | 40% of episodes 1 step (20 ms) late, 20% 2 steps (40 ms) | none | 
| Pushes | 0.1 – 1.0 m/s horizontal kick every 5 – 10 s | none | 
| Slope (`v0.9`) | 60% of episodes on a 0 – 10° slope in a random direction (gravity tilt) | flat | 
| IMU mounting tilt / gyro bias (`v0.9`) | ±2.5° roll & pitch / ±0.1 rad/s per axis (policy obs only) | none | 
| Joint-encoder offset (`v0.9`) | ±0.03 rad per joint (policy obs only) | none | 

`level ∈ [0, 1]` (`info["dr_level"]`) shrinks every range toward nominal; `G1Env.set_dr_level(state, x)` updates it for all envs at their next reset. The critic observes the sampled values; the policy does not and must be robust to them.

## Training (Phase 4)

```
python scripts/train.py --preset smoke                             # < 5 min check
python scripts/train.py --preset full --max-hours 11               # ~7.1 h on Kaggle 2xT4
python scripts/train.py --preset full --resume outputs/runs/<run>  # continue
python scripts/plot_metrics.py outputs/runs/<run> --show-terms

```

|  |  | 
| ----- | ----- | 
| Algorithm | PPO, asymmetric actor-critic (policy sees 5 × 100 obs, critic 212), GAE (`γ = 0.99`, `λ = 0.95`), clipped surrogate + clipped value loss, grad-norm 1.0 | 
| Batch | 8,192 envs × 24 steps = 196,608 steps / iteration; 5 epochs × 4 minibatches | 
| Learning rate | Adam, `1e-3` initial, adapted per minibatch to keep KL ≈ 0.01 (`rsl_rl` rule) | 
| Networks | 512–256–128 ELU for both; learned state-independent action std (init 0.6) | 
| Normalisation | Running mean/var of both observation vectors, clipped at ±10; loss uses rollout statistics, updated afterwards | 
| Multi-GPU | Envs split across GPUs; minibatches drawn within each GPU's samples (no shuffling traffic); gradients all-reduced | 
| Curriculum | DR level starts at 0 and rises by 0.02 / iter while velocity tracking ≥ 60% of max and falls < 1 per 800 steps | 
| Time-outs | 20 s time limits bootstrap from `V(s)` (not treated as failures) | 
| Bound loss | `bound_coef · Σ relu(|μ| − bound_margin)²` pulls saturated policy means back inside `[-1, 1]` (`loss/bound`, `policy/saturated`) | 
| Mirror loss | `symmetry_coef · ‖μ(M_o·o) − M_a·μ(o)‖²` enforces left-right equivariant gaits (`symmetry.py`, `loss/symmetry`) | 

Outputs in `outputs/runs/<run>/`: `metrics.jsonl`, `ckpt/` (last 3 full states), `policy_latest.npz` / `policy_final.npz` (+ `.json`), `video_walk_forward.mp4`, `training_curves.png`, `config.json`, `summary.json`.

**Running a `.npz` policy in Python (JAX + NumPy only):**

```
from g1_rl.policy import Policy
pi = Policy.load("policy_final.npz")       # GPU if available, else CPU
targets = pi.joint_targets(obs)            # obs: 100-vector, layout in policy_final.json

```

## Evaluation (Phase 5)

```
python scripts/evaluate.py --run outputs/runs/<run>                  # ~5 min on Kaggle 2xT4
python scripts/play.py --policy outputs/runs/<run>/policy_final.npz  # local keyboard viewer

```

**MJX suite** (GPU by default, CPU fallback) runs every scenario as one env in a single batch:

| Group | Scenarios | Measures | 
| ----- | ----- | ----- | 
| `grid` | Nominal robot; `vx ∈ {−0.5…1.0}`, `vy ∈ {−0.4, 0, 0.4}`, `ωz ∈ {−0.8, 0, 0.8}` | Survival, velocity / yaw-rate tracking error, CoT, slip, step frequency, swing height, torque & joint-limit margins | 
| `training` | Full randomisation, random commands, pushes (as in training) | Survival, falls per minute, tracking | 
| `ood` | One parameter beyond training range (friction 0.2–1.2, payload −2–8 kg, `kp` ×0.6–1.4, `kd` ×0.5–2, CoM ±6 cm, joint friction ×0.5–4, latency) | Survival and tracking per value | 
| `push` | Standing / walking 0.5 m/s, single kick 0.25–2 m/s, 4 directions | Largest push always survived | 

**Sim-to-sim (`sim2sim.py`)** runs the exported policy in classic CPU MuJoCo (`float64`) with its own observation builder and action mapping read solely from the policy file. It runs 9 scenarios on the training model and on the full mesh model (`scene.xml`: mesh contacts, 2 ms steps, 100 solver iterations, joint friction 3× training nominal).

Outputs: `report.md` (✅/❌ readiness checks and tables), `report.json`, `eval_summary.png`, and rollout videos.

## Export (Phase 6)

```
python scripts/export.py --run outputs/runs/<run>    # -> outputs/export/<run>/, < 1 min on CPU

```

| File | Purpose | 
| ----- | ----- | 
| `policy.onnx` | Input `obs` `(batch, 500)` → outputs `action ∈ [-1, 1]` and `joint_targets` (rad). Normaliser, clips, and action mapping are inside the graph; robot metadata lives under the `g1_rl` key | 
| `policy_final.npz` / `.json` | Portable NumPy checkpoint + metadata for `g1_rl.policy.Policy` | 
| `run_mujoco.py` | Standalone runner (`numpy`, `mujoco`, `onnxruntime` only; `--viewer` for keyboard control) | 
| `README.md`, `export_info.json` | Interface description and parity check results | 

Checks verify ONNX = NumPy reference = JAX across 4,096 observations (max diff \~`1e-5`), then walk 10 s in the full mesh model through both `sim2sim.py` and `deploy/run_mujoco.py`.

## Design notes (Phase 0 findings)

* **MJX matches classic MuJoCo.** `scene_mjx.xml` stepped in MJX (`float32`) tracks CPU MuJoCo (`float64`) to `< 1e-3` rad over 100 physics steps from home pose.

* **Zero-size arrays stay off the device boundary.** `mjx.Data` for the G1 contains zero-size arrays, so every array crossing a `jit` boundary is packed with `sim.DataPacker` (non-empty leaves only) and unpacked inside the traced function.

* **Multi-GPU uses sharded `jit`, not `shard_map`.** Inputs and outputs are sharded along the env axis (`parallel.jit_batched`) and XLA partitions the work (`shard_map`/`pmap` around MJX's forward pass segfaulted XLA in multi-device runs). The only cross-device op in the sim is the constraint solver's 1-byte convergence flag; PPO gradients all-reduce through the same mechanism.

* **Cheap auto-reset.** Finished episodes reset in-step using only `mjx.kinematics` (no full forward pass); `mjx.step` recomputes dynamics next step.

* **No silent recompiles.** Inputs to jitted functions must already be sharded (`VecEnv.keys()`), verified by the smoke test.

* **Portable checkpoints.** Plain NumPy `.npz` + JSON so Kaggle checkpoints load anywhere with only `jax` + `numpy`.

## Module map

```
g1_rl/
  config.py        configuration dataclasses & presets (full, finetune, smoke)
  device.py        GPU-by-default / CPU-fallback runtime + XLA flags + compile cache
  robot.py         model loading, joint groups, home pose (read from MJCF)
  sim.py           MJX step helpers, DataPacker
  parallel.py      multi-GPU sharding helpers
  math.py          quaternion helpers
  env.py           G1Env: per-env reset/step (vmapped by callers)
  vec_env.py       batched multi-GPU wrapper + jitted rollouts
  rewards.py       22 reward terms: pure functions of RewardInputs (unit-tested)
  randomize.py     per-episode physics randomisation, latency, pushes
  render.py        offscreen MuJoCo video from qpos trajectories
  networks.py      MLPs + diagonal Gaussian policy (plain JAX)
  optim.py         Adam + global-norm clipping
  normalizer.py    running observation mean/variance
  ppo.py           PPO: GAE, losses, device-local minibatches, adaptive LR, fused train step
  trainer.py       training loop: resume, async metrics, checkpoints, time budget, video
  checkpoint.py    portable .npz/.json checkpoints and policy export
  policy.py        standalone loader to run an exported policy (GPU, CPU fallback)
  logger.py        compact console line + metrics.jsonl
  evaluate.py      MJX evaluation suite: one batched rollout over all scenarios
  sim2sim.py       independent CPU MuJoCo runner (training model + full mesh model)
  report.py        readiness checks, report.md/json, eval_summary.png
  export.py        ONNX export, NumPy reference, OnnxPolicy, deployment bundle
  symmetry.py      left-right mirror maps for joints / observations (mirror loss)

```