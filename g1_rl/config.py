"""Central configuration. Later phases add EnvConfig / RewardConfig / PPOConfig here."""

from __future__ import annotations

import dataclasses
import os

from g1_rl.terrain import TerrainConfig

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(PACKAGE_ROOT, "assets")


@dataclasses.dataclass(frozen=True)
class SimConfig:
  # Training scene: simplified collision geometry + explicit contact pairs.
  xml_path: str = os.path.join(ASSETS_DIR, "scene_mjx.xml")
  # Full-mesh scene used only for sim-to-sim evaluation (classic MuJoCo).
  eval_xml_path: str = os.path.join(ASSETS_DIR, "scene.xml")
  sim_dt: float = 0.004  # matches <option timestep> in g1_mjx.xml
  ctrl_dt: float = 0.02  # policy runs at 50 Hz
  # MJX backend: "jax" (portable, default). "warp" is optional, needs mujoco_warp.
  impl: str = "jax"
  # Solver overrides (None = keep the XML values: iterations=5, ls_iterations=8).
  iterations: int | None = None
  ls_iterations: int | None = None
  home_key: str = "knees_bent"
  action_scale: float = 0.25
  # Shared procedural heightfield (disabled by default for flat-plane compat).
  terrain: TerrainConfig = dataclasses.field(default_factory=TerrainConfig)

  @property
  def n_substeps(self) -> int:
    n = round(self.ctrl_dt / self.sim_dt)
    assert abs(n * self.sim_dt - self.ctrl_dt) < 1e-9, "ctrl_dt must be a multiple of sim_dt"
    return n


@dataclasses.dataclass(frozen=True)
class NoiseConfig:
  """Uniform observation noise, half-widths (scaled by `level`). Policy obs only."""
  level: float = 1.0
  gyro: float = 0.2  # rad/s
  gravity: float = 0.05
  joint_pos: float = 0.03  # rad
  joint_vel: float = 1.5  # rad/s


@dataclasses.dataclass(frozen=True)
class CommandConfig:
  lin_vel_x: tuple = (-0.6, 1.0)  # m/s, forward
  lin_vel_y: tuple = (-0.5, 0.5)  # m/s, left
  ang_vel_z: tuple = (-1.0, 1.0)  # rad/s, yaw
  zero_prob: float = 0.15  # v1.0.1: 0.2 -> 0.15 (lower standing-still tracking baseline)
  deadband: float = 0.05  # |component| below this is snapped to 0 (v0.9: 0.1 -> 0.05)
  # (v0.9) Fraction of commands drawn from the small range below, so slow walking and
  # slow turning are practised (v3 stood still for commands under ~0.2 m/s, 0.3 rad/s).
  small_prob: float = 0.15  # v1.0.1: 0.2 -> 0.15
  small_range: tuple = (0.3, 0.3, 0.4)  # |vx|, |vy| (m/s), |wz| (rad/s) for small commands
  # (v1.0.2) Fraction of commands that are pure in-place turns (vx=vy=0, wz!=0)
  # so turning on the spot and small yaw commands are practised directly.
  pure_yaw_prob: float = 0.12
  resample_steps: tuple = (250, 500)  # resample every 5-10 s (at 50 Hz)


def _default_weights():
  # Every term is multiplied by its weight and by ctrl_dt (0.02 s), so a weight of
  # 1.0 held for a whole 20 s episode adds 20 to the return. Positive = reward.
  return {
      # task
      "tracking_lin_vel": 2.5,  # v1.0.1: 1.5 -> 2.5 so walking clearly beats standing still
      # (v0.9.1) sharp kernels on top of the broad ones: the broad ones give a gradient from
      # far away, these make small errors (and ignoring small commands) cost reward.
      "tracking_lin_vel_fine": 0.5,  # exp(-|err|^2 / tracking_fine_sigma)
      "tracking_ang_vel_fine": 0.8,
      "tracking_ang_vel": 2.0,  # (v0.7: was 0.75) exp(-(wz_cmd - wz)^2 / sigma)
      "alive": 0.1,  # v1.0.1: 0.25 -> 0.10 (reduce free standing reward)
      # gait shaping (uses the gait clock the policy observes)
      "feet_phase": 1.0,  # swing-foot height follows the clock
      "gait_contact": 0.5,  # stance/swing pattern matches the clock
      "feet_air_time": 1.0,  # reward steps of a reasonable duration (on touchdown)
      "feet_slip": -0.25,  # horizontal speed of feet in contact
      "feet_stumble": 0.0,  # enabled on rough terrain (e.g. -2.0)
      "feet_flat": -2.0,  # tilted soles while in contact
      "feet_distance": -30.0,  # feet closer than min_feet_distance (sideways; v0.9: -10 -> -30)
      "self_collision": -1.0,  # (v0.9) robot-robot contact pairs in penetration (legs, arms/torso)
      # base stability
      "lin_vel_z": -1.0,
      "ang_vel_xy": -0.05,
      "orientation": -2.0,  # gravity not straight down in the body frame
      "base_height": -10.0,
      # posture / regularisation
      "pose": -0.5,  # weighted deviation from the home pose (per-joint weights below)
      "stand_still": -0.2,  # joint deviation when the command is zero and the base is still
      "arm_still": -1.0,  # (v0.8) arms (shoulder/elbow/wrist) away from home while standing
      "joint_limits": -5.0,
      "joint_vel": -1e-3,
      "joint_acc": -2.5e-7,
      "torques": -1e-5,
      "energy": -1e-4,  # |torque * joint velocity|
      "action_rate": -0.05,
      # applied after the positive clip
      "termination": -50.0,
  }


def _default_pose_weights():
  # Per-joint weight of (q - q_home)^2 in the "pose" term, by joint-name substring.
  # Low = free to move (walking joints, arm swing); high = keep near home.
  return {
      "hip_pitch": 0.01, "knee": 0.01, "ankle_pitch": 0.05,
      "hip_roll": 1.0, "hip_yaw": 1.0, "ankle_roll": 0.5,
      "waist_yaw": 1.0, "waist_roll": 2.0, "waist_pitch": 2.0,
      "shoulder_pitch": 0.8, "shoulder_roll": 1.0, "shoulder_yaw": 0.5,  # v0.8: 0.1 -> 0.2
      "elbow": 0.2, "wrist": 1.0,
  }


@dataclasses.dataclass(frozen=True)
class RewardConfig:
  weights: dict = dataclasses.field(default_factory=_default_weights)
  pose_weights: dict = dataclasses.field(default_factory=_default_pose_weights)
  # Broad kernels (0.25, as up to v0.8). v0.9 tightened both to 0.1: the positive reward
  # shrank so much that the entropy bonus won, the action std grew from 0.4 to 0.8 and
  # g1_walk_v4 barely learned to turn. v0.9.1 restores 0.25 and adds sharp terms instead.
  tracking_sigma: float = 0.25
  tracking_ang_sigma: float = 0.25
  tracking_fine_sigma: float = 0.05  # standing still when asked for 0.15 m/s keeps 64 %
  base_height_target: float = 0.74  # m, pelvis; the bent-knee pose stands at ~0.74-0.75
  swing_height: float = 0.08  # m, peak foot clearance commanded by the gait clock
  swing_height_rough_gain: float = 0.0  # >0: adapt swing height to local terrain peak-to-peak
  swing_height_max: float = 0.18  # m, cap when swing_height_rough_gain > 0
  feet_phase_sigma: float = 0.005
  stumble_speed: float = 0.35  # m/s; horizontal foot speed threshold in contact
  air_time_target: float = 0.2  # s (v1.0.1: 0.3 -> 0.2; swing half-cycle at 1.5 Hz is 0.33 s)
  air_time_max_bonus: float = 0.2  # s; cap so the policy cannot farm long hops
  # Zero command but base faster than this (m/s, horizontal): the feet follow the
  # gait clock and stand_still is off, so a pushed robot may step to recover (v0.7).
  stand_recovery_speed: float = 0.25
  min_feet_distance: float = 0.15  # m, lateral; feet stand 0.24 apart at home
  soft_joint_limit: float = 0.95  # fraction of the joint range considered safe
  only_positive: bool = True  # clip the per-step sum at 0 (before termination)


@dataclasses.dataclass(frozen=True)
class DomainRandConfig:
  """Per-episode physics randomisation, sampled at every reset.

  Every range is scaled toward its nominal value by `level` in [0, 1]
  (0 = the nominal robot, 1 = the full ranges below). The level lives in the env
  state (info["dr_level"]) so the trainer can raise it as a curriculum.
  """
  level: float = 1.0  # initial level for reset()
  friction: tuple = (0.3, 1.2)  # absolute sliding friction of every floor contact (nominal 1.0)
  link_mass_scale: tuple = (0.9, 1.1)  # per body, inertia scaled with it
  torso_payload: tuple = (-1.0, 8.0)  # kg added to torso_link (nominal 33 kg robot)
  torso_com_offset: float = 0.03  # m, uniform per axis
  kp_scale: tuple = (0.75, 1.25)  # per actuator (v0.9: 0.9-1.1; v3 fell at x0.7)
  kd_scale: tuple = (0.7, 1.3)  # per actuator
  frictionloss_scale: tuple = (0.5, 2.0)  # per joint (nominal 0.1 Nm)
  armature_scale: tuple = (0.95, 1.05)  # per joint (motor reflected inertia)
  # Action latency per episode: probability of 1 and of 2 control steps (20 / 40 ms) late.
  latency_probs: tuple = (0.4, 0.2)
  push_interval: tuple = (5.0, 10.0)  # s between pushes
  push_velocity: tuple = (0.1, 1.0)  # m/s, horizontal base velocity kick, random direction (v0.9: max 0.6)
  push_vel_z: float = 0.0  # m/s, vertical velocity kick half-width (3D push; 0 = horizontal only)
  # Correlated same-direction push-train episodes (resists 20-30 s one-sided click-spam).
  push_burst_prob: float = 0.0  # fraction of episodes with fixed push direction & rapid interval
  push_burst_interval: tuple = (0.5, 1.2)  # s between consecutive kicks in burst episodes
  # Corner-case oversampling: fraction of episodes forcing heavy load (8-14 kg) + steep slope (6-10 deg).
  heavy_combo_prob: float = 0.0
  # --- (v0.9) slopes and sensor imperfections -------------------------------------
  # A slope is simulated by tilting gravity: physically the same as an endless incline,
  # and the flat-floor contact and foot-height code stays exact in the floor's frame.
  slope_prob: float = 0.6  # fraction of episodes on a slope (the rest are flat)
  slope_max_deg: float = 10.0  # tilt uniform in [0, max], random direction
  imu_tilt_deg: float = 2.5  # IMU mounting error per axis (roll, pitch), policy obs only
  gyro_bias: float = 0.1  # rad/s per axis, policy obs only
  joint_offset: float = 0.03  # rad per joint (encoder calibration), policy obs only


@dataclasses.dataclass(frozen=True)
class EnvConfig:
  sim: SimConfig = SimConfig()
  noise: NoiseConfig = NoiseConfig()
  command: CommandConfig = CommandConfig()
  reward: RewardConfig = RewardConfig()
  dr: DomainRandConfig = DomainRandConfig()
  episode_length: int = 1000  # control steps (20 s)
  action_scale: float = 0.5  # rad; target = home + scale * action, action in [-1, 1]
  # Per-joint scale by joint-name substring (v0.8): arms get a smaller range so the
  # policy cannot park them far from home (g1_walk_v1/v2 held one arm back at the limit).
  action_scale_overrides: dict = dataclasses.field(
      default_factory=lambda: {"shoulder": 0.25, "elbow": 0.25, "wrist": 0.25})
  # (v1.0 note) The ankle roll moves only +-0.26 rad, so with 0.5 any action beyond +-0.52 is
  # clipped by the joint range; g1_walk_v4 kept it pinned there 70-90 % of the time. A 0.25
  # scale was tried in the CPU verification of the warm start and cost ~18 % top speed in
  # the short run (it changes what the warm-started policy's outputs mean), so v1.0 keeps
  # 0.5: g1_walk_v3 (from scratch, same scale) kept only 2 % of its actions at the limit, and
  # the bound loss (1.0) plus the std cap now stop the drift that pinned v4's ankles.
  gait_freq: tuple = (1.25, 1.5)  # Hz, sampled per episode
  # (v0.9) Policy observation = the last `obs_history` frames, newest first, so the policy
  # can infer its velocity (v3, with one frame, could not: it walked off on slopes).
  obs_history: int = 5
  # Reset distribution
  init_joint_noise: float = 0.05  # rad, uniform
  init_base_vel_noise: float = 0.1  # m/s and rad/s, uniform
  init_xy_range: float = 0.5  # m, uniform spawn offset
  init_yaw_range: float = 3.141592653589793  # rad, uniform heading (evaluation uses 0)
  # Termination
  min_base_height: float = 0.5  # pelvis z (m); stands at ~0.75
  max_tilt_cos: float = 0.5  # terminate if body-up · world-up < this (tilt > 60 deg)
  contact_threshold: float = 1e-3  # foot-floor signed distance (m) counted as contact



@dataclasses.dataclass(frozen=True)
class PPOConfig:
  # data per iteration = num_envs * unroll_length (8192 * 24 = 196,608 env steps)
  num_envs: int = 8192
  unroll_length: int = 24
  total_env_steps: float = 350e6  # v1.0: 350M (g1_walk_v4 did 350M in 7.06 h on 2xT4)
  # optimisation (rsl_rl-style; reference values used for legged robots)
  num_epochs: int = 5
  num_minibatches: int = 4
  gamma: float = 0.99
  gae_lambda: float = 0.95
  clip_eps: float = 0.2
  value_clip_eps: float = 0.2
  value_coef: float = 1.0
  entropy_coef: float = 0.005  # v1.0.1: restored 0.005 (0.002 collapsed hip/knee std to 0.05)
  max_grad_norm: float = 1.0
  learning_rate: float = 1e-3  # initial; adapted per minibatch to keep KL near desired_kl
  adaptive_lr: bool = True
  desired_kl: float = 0.01
  lr_bounds: tuple = (1e-5, 1e-2)
  # networks
  policy_hidden: tuple = (512, 256, 128)
  value_hidden: tuple = (512, 256, 128)
  activation: str = "elu"
  init_std: float = 0.6
  obs_clip: float = 10.0  # after normalisation
  # (v0.8) Penalise the policy mean beyond the action bounds [-1, 1]: the env clips
  # actions, so without this a mean that drifts past a bound gets no gradient back.
  # v1.0: 0.5 -> 1.0. g1_walk_v4 kept 17 % of its outputs at +-1, but that came mostly from
  # its action std running away (fixed in v0.9.1); 2.0 drove saturation to 1 % in the CPU
  # fine-tune while tracking fell, so v1.0 takes the middle value.
  bound_coef: float = 1.0
  bound_margin: float = 0.90  # pull |mean| back before the +-1 clip (eval checks >= 0.999)  # v1.0.1: 1.0 -> 0.5
  # (v0.8) Mirror loss: |mu(mirror(obs)) - mirror(mu(obs))|^2 (see symmetry.py). 0 = off.
  symmetry_coef: float = 0.5  # v1.0.1: 1.0 -> 0.5
  # domain-randomisation curriculum (level 0 = nominal robot, 1 = full ranges)
  dr_level_start: float = 0.0
  dr_level_step: float = 0.02  # added after each iteration that meets both criteria below
  # terrain difficulty curriculum (used when running with rough terrain)
  terrain_curriculum: bool = False
  terrain_level_start: float = 0.0
  terrain_level_step: float = 0.02
  curriculum_tracking: float = 0.6  # tracking_lin_vel reward (broad kernel) >= this fraction of its max
  curriculum_survival_steps: float = 800.0  # falls rarer than once per this many env steps
  # Early-abort guard (v1.0.1): stop at this iteration if still stuck standing still (0 = off).
  collapse_check_iter: int = 200
  collapse_min_tracking: float = 0.65
  # warm start (v1.0): continue from an exported policy (e.g. g1_walk_v4's policy_final.npz)
  critic_warmup_iters: int = 0  # iterations that train only the fresh critic (policy frozen)
  warm_start_std: float = 0.35  # action std the warm-started policy explores with
  # Learning rate a warm start begins with. Starting at learning_rate (1e-3) made the
  # first policy update jump to KL 0.37 in the CPU verification run and undid ~15 %
  # of the tracking; the adaptive rule then raises it if the KL allows.
  warm_start_lr: float = 1e-4
  # bookkeeping
  seed: int = 0
  log_every: int = 10  # console line every N iterations (metrics file gets every iteration)
  ckpt_every: int = 50
  keep_ckpts: int = 3

  @property
  def batch_size(self) -> int:
    return self.num_envs * self.unroll_length

  @property
  def num_iterations(self) -> int:
    return int(-(-self.total_env_steps // self.batch_size))


PRESETS = {
    # Full overnight run on Kaggle 2xT4 (~6.5 h for 350M steps).
    "full": PPOConfig(),
    # Warm-start fine-tune (~2 h for 100M steps on 2xT4): stays at full DR, tightens yaw
    # tracking and pulls saturated arm/wrist actions back inside [-bound_margin, +bound_margin].
    "finetune": PPOConfig(
        total_env_steps=100e6,
        entropy_coef=0.001,
        bound_coef=1.5,
        bound_margin=0.90,
        dr_level_start=1.0,
        critic_warmup_iters=20,
        warm_start_std=0.25,
        warm_start_lr=1e-4,
        collapse_check_iter=0,
    ),
    # Warm-start fine-tune on uneven jagged terrain (~4-5 h for 200M steps on 2xT4):
    # keeps DR at 1.0 from iteration 0 and ramps terrain_level 0 -> 1.
    "rough_finetune": PPOConfig(
        total_env_steps=200e6,
        entropy_coef=0.003,
        bound_coef=1.5,
        bound_margin=0.90,
        dr_level_start=1.0,
        terrain_curriculum=True,
        terrain_level_start=0.0,
        terrain_level_step=0.02,
        critic_warmup_iters=40,
        warm_start_std=0.30,
        warm_start_lr=1e-4,
        collapse_check_iter=0,
    ),
    # Phase 1 rough polish (~2.9 h for 150M steps on 2xT4) warm-started from v1.1.0:
    # starts at terrain_level=1.0, lowers entropy/std and raises symmetry to sharpen
    # small-yaw tracking, 1.0 m/s sprint stability, and cut late-episode falls.
    "rough_polish": PPOConfig(
        total_env_steps=150e6,
        entropy_coef=0.001,
        bound_coef=1.5,
        bound_margin=0.90,
        symmetry_coef=1.0,
        dr_level_start=1.0,
        terrain_curriculum=True,
        terrain_level_start=1.0,
        terrain_level_step=0.02,
        critic_warmup_iters=15,
        warm_start_std=0.25,
        warm_start_lr=1e-4,
        collapse_check_iter=0,
    ),
    # Short 80M-step fine-tune (~1.5 h on 2xT4) from v1.1.1: recovers small forward/lateral
    # command tracking (13/13 readiness) while keeping v1.1.1 speed, yaw, CoT, and push symmetry.
    "rough_fine": PPOConfig(
        total_env_steps=80e6,
        entropy_coef=0.0015,
        bound_coef=1.5,
        bound_margin=0.90,
        symmetry_coef=1.0,
        dr_level_start=1.0,
        terrain_curriculum=True,
        terrain_level_start=1.0,
        terrain_level_step=0.02,
        critic_warmup_iters=10,
        warm_start_std=0.22,
        warm_start_lr=1e-4,
        collapse_check_iter=0,
    ),
    # Stage 2 exteroceptive height-scan actor (~3.9 h for 200M steps on 2xT4) warm-started
    # from v1.1.2 (500 -> 581 obs via zero-initialized scan weights): climbs 9 deg slopes
    # with pushes, traverses 20 cm jagged terrain, and keeps crisp flat/small commands.
    "stage2_scan": PPOConfig(
        total_env_steps=200e6,
        entropy_coef=0.002,
        bound_coef=1.5,
        bound_margin=0.90,
        symmetry_coef=1.0,
        dr_level_start=1.0,
        terrain_curriculum=True,
        terrain_level_start=0.4,
        terrain_level_step=0.02,
        critic_warmup_iters=25,
        warm_start_std=0.28,
        warm_start_lr=1e-4,
        collapse_check_iter=0,
    ),
    # Stage 2.1 extreme-roughness (0.25 m) & rapid 3D push-recovery polish (~2.9 h for 150M steps
    # on 2xT4) warm-started from v2.0.0 (same 581-dim height-scan actor).
    "stage2_brawler": PPOConfig(
        total_env_steps=150e6,
        entropy_coef=0.002,
        bound_coef=1.5,
        bound_margin=0.90,
        symmetry_coef=1.0,
        dr_level_start=1.0,
        terrain_curriculum=True,
        terrain_level_start=1.0,
        terrain_level_step=0.02,
        critic_warmup_iters=15,
        warm_start_std=0.26,
        warm_start_lr=1e-4,
        collapse_check_iter=0,
    ),
    # Stage 2.2 all-terrain + full-combo preset (~4.9 h for 250M steps on 2xT4) warm-started
    # from v2.0.0: smooth flat + 0.20 m viewer-matched jagged + +-9 deg slopes + 12 kg payload
    # + sprint + repeated 3D pushes, with terrain-adaptive swing clearance.
    "stage2_allterrain": PPOConfig(
        total_env_steps=250e6,
        entropy_coef=0.0015,
        bound_coef=1.5,
        bound_margin=0.90,
        symmetry_coef=1.0,
        dr_level_start=1.0,
        terrain_curriculum=True,
        terrain_level_start=0.5,
        terrain_level_step=0.02,
        critic_warmup_iters=15,
        warm_start_std=0.24,
        warm_start_lr=1e-4,
        collapse_check_iter=0,
    ),
    # Stage 2.2.1 low-LR polish (~2.9 h for 150M steps on 2xT4) warm-started from v2.2.0:
    # same-direction 3D push trains (0.5-1.2 s), 1-to-1 rock-faceted terrain, and 30% heavy-combo
    # oversampling (8-14 kg + 6-10 deg slope) while preserving smooth-terrain quality.
    "stage2_allterrain_polish": PPOConfig(
        total_env_steps=150e6,
        entropy_coef=0.0005,
        bound_coef=1.5,
        bound_margin=0.90,
        symmetry_coef=1.0,
        dr_level_start=1.0,
        terrain_curriculum=True,
        terrain_level_start=1.0,
        terrain_level_step=0.02,
        critic_warmup_iters=15,
        warm_start_std=0.19,
        warm_start_lr=8e-5,
        collapse_check_iter=0,
    ),
    # < 5 min check: tiny batch, a few iterations, frequent logs/checkpoints.
    "smoke": PPOConfig(num_envs=1024, unroll_length=16, total_env_steps=10 * 1024 * 16,
                       log_every=1, ckpt_every=5, dr_level_start=0.5, collapse_check_iter=0),
}


def rough_env_config(
    sprint: bool = False, polish: bool = False, fine: bool = False, **terrain_overrides
) -> EnvConfig:
  """Environment config for Stage 1 rough-terrain training (blind actor + critic height scan).

  Flat-plane ``EnvConfig()`` defaults remain untouched.
  """
  t_cfg = TerrainConfig(enabled=True, **terrain_overrides)
  sim_cfg = SimConfig(
      xml_path=os.path.join(ASSETS_DIR, "scene_mjx_rough.xml"),
      eval_xml_path=os.path.join(ASSETS_DIR, "scene_rough.xml"),
      terrain=t_cfg,
  )
  weights = _default_weights()
  weights["feet_stumble"] = -2.0
  weights["feet_flat"] = -0.4
  weights["lin_vel_z"] = -0.25
  pose_weights = _default_pose_weights()
  if polish or fine:
    weights["tracking_lin_vel"] = 3.0
    weights["tracking_ang_vel_fine"] = 1.2
    pose_weights["hip_yaw"] = 0.3
  if fine:
    weights["tracking_lin_vel_fine"] = 1.2
  rew_cfg = RewardConfig(
      weights=weights,
      pose_weights=pose_weights,
      swing_height=0.12,
      feet_phase_sigma=0.008,
      stumble_speed=0.35,
  )
  # Heightfield already includes real sloped+jagged tiles up to 12 deg.
  dr_cfg = DomainRandConfig(slope_max_deg=5.0)
  if sprint:
    cmd_cfg = CommandConfig(lin_vel_x=(-0.6, 1.5))
    gait_freq = (1.25, 1.8)
  elif fine:
    cmd_cfg = CommandConfig(lin_vel_x=(-0.6, 1.2), small_prob=0.25)
    gait_freq = (1.25, 1.6)
  elif polish:
    cmd_cfg = CommandConfig(lin_vel_x=(-0.6, 1.2))
    gait_freq = (1.25, 1.6)
  else:
    cmd_cfg = CommandConfig()
    gait_freq = (1.25, 1.5)
  return EnvConfig(
      sim=sim_cfg,
      command=cmd_cfg,
      reward=rew_cfg,
      dr=dr_cfg,
      gait_freq=gait_freq,
  )


def stage2_env_config(sprint: bool = False, **terrain_overrides) -> EnvConfig:
  """Environment config for Stage 2 exteroceptive height-scan locomotion (581-dim actor)."""
  t_defaults = dict(
      enabled=True,
      actor_height_scan=True,
      max_jagged_amp=0.20,
      max_step_height=0.14,
      max_slope_deg=14.0,
  )
  t_defaults.update(terrain_overrides)
  t_cfg = TerrainConfig(**t_defaults)
  sim_cfg = SimConfig(
      xml_path=os.path.join(ASSETS_DIR, "scene_mjx_rough.xml"),
      eval_xml_path=os.path.join(ASSETS_DIR, "scene_rough.xml"),
      terrain=t_cfg,
  )
  weights = _default_weights()
  weights["feet_stumble"] = -2.0
  weights["feet_flat"] = -0.4
  weights["lin_vel_z"] = -0.25
  weights["tracking_lin_vel"] = 3.0
  weights["tracking_lin_vel_fine"] = 1.0
  weights["tracking_ang_vel_fine"] = 1.4
  pose_weights = _default_pose_weights()
  pose_weights["hip_yaw"] = 0.3
  rew_cfg = RewardConfig(
      weights=weights,
      pose_weights=pose_weights,
      swing_height=0.14,
      feet_phase_sigma=0.010,
      stumble_speed=0.35,
  )
  # Full 9 deg gravity-tilted slopes on top of heightfield ramps so slopes + pushes are solid.
  dr_cfg = DomainRandConfig(slope_max_deg=9.0)
  cmd_cfg = CommandConfig(
      lin_vel_x=(-0.6, 1.5) if sprint else (-0.6, 1.2),
      small_prob=0.22,
      pure_yaw_prob=0.18,
  )
  gait_freq = (1.25, 1.8) if sprint else (1.25, 1.6)
  return EnvConfig(
      sim=sim_cfg,
      command=cmd_cfg,
      reward=rew_cfg,
      dr=dr_cfg,
      gait_freq=gait_freq,
  )


def stage2_brawler_env_config(sprint: bool = False, **terrain_overrides) -> EnvConfig:
  """Stage 2.1 extreme-roughness (up to 0.28 m) + steep-slope (12 deg) + rapid 3D push config."""
  t_defaults = dict(
      enabled=True,
      actor_height_scan=True,
      max_jagged_amp=0.28,
      max_step_height=0.18,
      max_slope_deg=15.0,
      min_spawn_row=5,
  )
  t_defaults.update(terrain_overrides)
  t_cfg = TerrainConfig(**t_defaults)
  sim_cfg = SimConfig(
      xml_path=os.path.join(ASSETS_DIR, "scene_mjx_rough.xml"),
      eval_xml_path=os.path.join(ASSETS_DIR, "scene_rough.xml"),
      terrain=t_cfg,
  )
  weights = _default_weights()
  weights["feet_stumble"] = -2.0
  weights["feet_flat"] = -0.2
  weights["lin_vel_z"] = -0.25
  weights["orientation"] = -2.5
  weights["tracking_lin_vel"] = 3.0
  weights["tracking_lin_vel_fine"] = 1.0
  weights["tracking_ang_vel_fine"] = 1.4
  pose_weights = _default_pose_weights()
  pose_weights["hip_yaw"] = 0.3
  rew_cfg = RewardConfig(
      weights=weights,
      pose_weights=pose_weights,
      swing_height=0.18,
      feet_phase_sigma=0.014,
      stumble_speed=0.35,
      stand_recovery_speed=0.18,
  )
  # Match viewer/web rapid 3D click-pushes (0.4 s cooldown, +-0.45..0.55 m/s vz) and slopes past 9 deg.
  dr_cfg = DomainRandConfig(
      slope_prob=0.75,
      slope_max_deg=12.0,
      push_interval=(0.6, 3.0),
      push_velocity=(0.2, 1.2),
      push_vel_z=0.50,
  )
  cmd_cfg = CommandConfig(
      lin_vel_x=(-0.6, 1.5) if sprint else (-0.6, 1.2),
      small_prob=0.22,
      pure_yaw_prob=0.18,
  )
  gait_freq = (1.25, 1.8) if sprint else (1.25, 1.6)
  return EnvConfig(
      sim=sim_cfg,
      command=cmd_cfg,
      reward=rew_cfg,
      dr=dr_cfg,
      gait_freq=gait_freq,
  )


def stage2_allterrain_env_config(sprint: bool = False, **terrain_overrides) -> EnvConfig:
  """Stage 2.2 unified smooth + 0.20 m rough + slope + 12 kg payload + sprint + 3D push config."""
  t_defaults = dict(
      enabled=True,
      actor_height_scan=True,
      viewer_jagged_layout=True,
      max_jagged_amp=0.22,
      max_step_height=0.14,
      max_slope_deg=6.0,
      min_spawn_row=0,
  )
  t_defaults.update(terrain_overrides)
  t_cfg = TerrainConfig(**t_defaults)
  sim_cfg = SimConfig(
      xml_path=os.path.join(ASSETS_DIR, "scene_mjx_rough.xml"),
      eval_xml_path=os.path.join(ASSETS_DIR, "scene_rough.xml"),
      terrain=t_cfg,
  )
  weights = _default_weights()
  weights["feet_stumble"] = -2.0
  weights["feet_flat"] = -0.6
  weights["lin_vel_z"] = -0.25
  weights["orientation"] = -2.5
  weights["stand_still"] = -0.35
  weights["tracking_lin_vel"] = 3.0
  weights["tracking_lin_vel_fine"] = 1.0
  weights["tracking_ang_vel_fine"] = 1.4
  pose_weights = _default_pose_weights()
  pose_weights["hip_yaw"] = 0.3
  rew_cfg = RewardConfig(
      weights=weights,
      pose_weights=pose_weights,
      swing_height=0.09,
      swing_height_rough_gain=0.45,
      swing_height_max=0.18,
      feet_phase_sigma=0.010,
      stumble_speed=0.35,
      stand_recovery_speed=0.25,
  )
  # Cover full viewer envelope (+10-15% headroom) on every axis independently so all combos train together.
  dr_cfg = DomainRandConfig(
      torso_payload=(-1.0, 14.0),
      slope_prob=0.55,
      slope_max_deg=10.0,
      push_interval=(1.5, 4.0),
      push_velocity=(0.15, 1.0),
      push_vel_z=0.35,
  )
  cmd_cfg = CommandConfig(
      lin_vel_x=(-0.6, 1.5) if sprint else (-0.6, 1.4),
      small_prob=0.22,
      pure_yaw_prob=0.18,
  )
  gait_freq = (1.25, 1.8) if sprint else (1.25, 1.75)
  return EnvConfig(
      sim=sim_cfg,
      command=cmd_cfg,
      reward=rew_cfg,
      dr=dr_cfg,
      gait_freq=gait_freq,
  )


def stage2_allterrain_polish_env_config(sprint: bool = False, **terrain_overrides) -> EnvConfig:
  """Stage 2.2.1 polish: rock-faceted terrain + same-direction push trains + heavy-combo oversampling."""
  base = stage2_allterrain_env_config(sprint=sprint, rock_facet_smooth=True, **terrain_overrides)
  dr_cfg = dataclasses.replace(
      base.dr,
      push_burst_prob=0.40,
      push_burst_interval=(0.5, 1.2),
      heavy_combo_prob=0.30,
  )
  return dataclasses.replace(base, dr=dr_cfg)
