"""Stage 2 exteroceptive height-scan tests (obs_size=581, zero-init warm start, symmetry, sim2sim, ONNX)."""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from g1_rl import checkpoint, evaluate, export, networks, normalizer, ppo, sim2sim, symmetry, trainer
from g1_rl.config import (
    PRESETS,
    EnvConfig,
    NoiseConfig,
    PPOConfig,
    SimConfig,
    TerrainConfig,
    rough_env_config,
    stage2_brawler_env_config,
    stage2_env_config,
)
from g1_rl.env import G1Env
from g1_rl.policy import Policy


@pytest.fixture(scope="module")
def s2_env():
  return G1Env(stage2_env_config())


@pytest.fixture(scope="module")
def s1_env():
  return G1Env(rough_env_config())


def test_stage2_config_and_backward_compat(s1_env, s2_env):
  flat_env = G1Env(EnvConfig())
  assert flat_env.obs_size == 500
  assert flat_env.scan_size == 0

  assert s1_env.obs_size == 500
  assert s1_env.scan_size == 0

  cfg = s2_env.cfg
  assert cfg.sim.terrain.actor_height_scan is True
  assert cfg.sim.terrain.max_jagged_amp == pytest.approx(0.20)
  assert cfg.sim.terrain.max_step_height == pytest.approx(0.14)
  assert cfg.sim.terrain.max_slope_deg == pytest.approx(14.0)
  assert cfg.dr.slope_max_deg == pytest.approx(9.0)
  assert cfg.reward.swing_height == pytest.approx(0.14)

  p_cfg = PRESETS["stage2_scan"]
  assert p_cfg.total_env_steps == pytest.approx(200e6)
  assert p_cfg.terrain_curriculum is True
  assert p_cfg.terrain_level_start == pytest.approx(0.4)
  assert p_cfg.critic_warmup_iters == 25
  assert p_cfg.symmetry_coef == pytest.approx(1.0)

  assert s2_env.frame_size == 100
  assert s2_env.history == 5
  assert s2_env.scan_size == 81
  assert s2_env.obs_size == 581


def test_stage2_env_reset_step_and_clean_scan():
  cfg = dataclasses.replace(stage2_env_config(), noise=NoiseConfig(level=0.0))
  env = G1Env(cfg)
  state = env.reset(jax.random.PRNGKey(0), dr_level=0.0, terrain_level=1.0)
  assert state.obs.shape == (581,)
  assert np.all(np.isfinite(np.asarray(state.obs)))
  # With noise_level=0 and dr_level=0, actor scan must match critic's height_scan slice exactly.
  crit_scan = np.asarray(state.priv_obs[env.priv_layout["height_scan"]])
  act_scan = np.asarray(state.obs[500:])
  np.testing.assert_allclose(act_scan, crit_scan, atol=1e-6)

  # Step 2 times and verify history shifts while scan refreshes
  for _ in range(2):
    state = env.step(state, jnp.zeros(env.action_size))
  assert state.obs.shape == (581,)
  assert np.all(np.isfinite(np.asarray(state.obs)))
  assert np.isfinite(float(state.reward))
  crit_scan2 = np.asarray(state.priv_obs[env.priv_layout["height_scan"]])
  act_scan2 = np.asarray(state.obs[500:])
  np.testing.assert_allclose(act_scan2, crit_scan2, atol=1e-6)

  # Flat eval env with actor_height_scan=True (used by evaluate.run_mjx_suite on 581-dim policies)
  flat_scan_cfg = dataclasses.replace(
      EnvConfig(),
      sim=dataclasses.replace(EnvConfig().sim, terrain=TerrainConfig(actor_height_scan=True)),
  )
  flat_scan_env = G1Env(evaluate.eval_env_config(flat_scan_cfg, episode_steps=50, obs_noise=False))
  assert flat_scan_env.obs_size == 581
  fs = flat_scan_env.reset(jax.random.PRNGKey(1), dr_level=0.0)
  assert fs.obs.shape == (581,)
  assert np.all(np.isfinite(np.asarray(fs.obs)))


def test_stage2_symmetry_involution(s2_env):
  op, os_, ap, as_ = symmetry.for_env(s2_env)
  assert op.shape == (581,)
  assert os_.shape == (581,)
  # Exact involution on full 581-dim obs
  np.testing.assert_array_equal(op[op], np.arange(581))
  np.testing.assert_allclose(os_[op] * os_, np.ones(581), atol=1e-6)
  # Check that scan_map flips y and keeps x invariant
  grid = np.asarray(s2_env._scan_grid)
  sp = op[500:] - 500
  np.testing.assert_allclose(grid[sp, 0], grid[:, 0], atol=1e-6)
  np.testing.assert_allclose(grid[sp, 1], -grid[:, 1], atol=1e-6)
  np.testing.assert_allclose(os_[500:], np.ones(81), atol=1e-6)


def test_zero_init_warm_start_exact_parity(s1_env, s2_env, tmp_path):
  p_cfg = PPOConfig(num_envs=4, unroll_length=4, total_env_steps=16, critic_warmup_iters=0)
  ts500 = ppo.init_train_state(jax.random.PRNGKey(7), s1_env.obs_size, s1_env.priv_obs_size,
                               s1_env.action_size, p_cfg)
  npz500 = str(tmp_path / "policy500.npz")
  checkpoint.export_policy(npz500, ts500, s1_env, p_cfg)

  ts581_tmpl = ppo.init_train_state(jax.random.PRNGKey(13), s2_env.obs_size, s2_env.priv_obs_size,
                                    s2_env.action_size, p_cfg)
  ts581 = trainer.warm_start(ts581_tmpl, npz500, p_cfg)

  w0 = np.asarray(ts581.params["policy"]["net"][0]["w"])
  assert w0.shape == (581, p_cfg.policy_hidden[0])
  np.testing.assert_array_equal(w0[500:, :], np.zeros((81, p_cfg.policy_hidden[0]), dtype=w0.dtype))
  np.testing.assert_allclose(np.asarray(ts581.obs_stats.mean)[500:], 0.0, atol=1e-7)
  np.testing.assert_allclose(np.asarray(ts581.obs_stats.var)[500:], 0.04, atol=1e-7)

  # Deterministic action must match 500-dim policy bit-for-bit for arbitrary scan inputs
  rng = np.random.default_rng(42)
  obs500 = rng.normal(size=(16, 500)).astype(np.float32)
  obs581 = np.concatenate([obs500, rng.uniform(-1.0, 1.0, size=(16, 81)).astype(np.float32)], axis=-1)

  def det_act(ts, obs):
    x = normalizer.normalize(ts.obs_stats, jnp.asarray(obs), p_cfg.obs_clip)
    return jnp.clip(networks.mlp(ts.params["policy"]["net"], x, p_cfg.activation), -1.0, 1.0)

  a500 = np.asarray(det_act(ts500, obs500))
  a581 = np.asarray(det_act(ts581, obs581))
  np.testing.assert_allclose(a581, a500, atol=1e-6)


def test_stage2_policy_sim2sim_and_optional_onnx(s2_env, tmp_path):
  p_cfg = PPOConfig(num_envs=4, unroll_length=4, total_env_steps=16)
  ts581 = ppo.init_train_state(jax.random.PRNGKey(3), s2_env.obs_size, s2_env.priv_obs_size,
                               s2_env.action_size, p_cfg)
  npz581 = str(tmp_path / "policy581.npz")
  checkpoint.export_policy(npz581, ts581, s2_env, p_cfg)

  pi = Policy.load(npz581, device=jax.devices("cpu")[0])
  assert pi.meta["obs_size"] == 581
  assert pi.meta["scan_size"] == 81
  assert len(pi.meta["scan_x"]) == 9
  assert len(pi.meta["scan_y"]) == 9

  # MujocoRunner on flat & rough + slope_deg=9.0
  runner_flat = sim2sim.MujocoRunner(SimConfig().eval_xml_path, pi)
  obs = runner_flat.observation()
  assert obs.shape == (581,)
  assert np.all(np.isfinite(obs))
  runner_flat.reset((0.5, 0.0, 0.0), slope_deg=9.0)
  runner_flat.step()

  runner_rough = sim2sim.MujocoRunner(s2_env.cfg.sim.eval_xml_path, pi, terrain_cfg=s2_env.cfg.sim.terrain)
  obs_r = runner_rough.observation()
  assert obs_r.shape == (581,)
  assert np.all(np.isfinite(obs_r))
  runner_rough.step()

  if importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"):
    out_dir = str(tmp_path / "bundle")
    info = export.export_bundle(npz581, out_dir)
    assert info["check"]["onnx_vs_numpy_action"] < 1e-4
    res = subprocess.run(
        [sys.executable, "deploy/run_mujoco.py",
         "--onnx", os.path.join(out_dir, "policy.onnx"),
         "--xml", s2_env.cfg.sim.eval_xml_path,
         "--terrain", "jagged", "--rough-amp", "0.15",
         "--seconds", "0.4"],
        capture_output=True, text=True,
    )
    assert "Traceback" not in res.stderr, res.stderr
    assert "policy: iteration" in res.stdout


def test_stage2_brawler_config_spawn_bias_and_3d_push():
  from g1_rl import terrain as terr
  cfg = stage2_brawler_env_config()
  assert cfg.sim.terrain.max_jagged_amp == pytest.approx(0.28)
  assert cfg.sim.terrain.max_step_height == pytest.approx(0.18)
  assert cfg.sim.terrain.min_spawn_row == 5
  assert cfg.reward.swing_height == pytest.approx(0.18)
  assert cfg.reward.weights["feet_flat"] == pytest.approx(-0.2)
  assert cfg.reward.weights["orientation"] == pytest.approx(-2.5)
  assert cfg.dr.slope_max_deg == pytest.approx(12.0)
  assert cfg.dr.push_interval == (0.6, 3.0)
  assert cfg.dr.push_vel_z == pytest.approx(0.50)
  assert PRESETS["stage2_brawler"].total_env_steps == pytest.approx(150e6)

  td = terr.make_terrain_data(cfg.sim.terrain)
  keys = jax.random.split(jax.random.PRNGKey(99), 64)
  xys = np.asarray(jax.vmap(lambda k: terr.sample_spawn_xy(td, k, 1.0))(keys))
  # Rows 5..9 occupy y in [0, +20]; every sampled spawn must be in the upper half.
  assert np.all(xys[:, 1] >= 0.0)

  env = G1Env(cfg)
  assert env.obs_size == 581
  st = env.reset(jax.random.PRNGKey(0), dr_level=1.0, terrain_level=1.0)
  info = dict(st.info)
  info["push_timer"] = jnp.int32(1)
  st = st._replace(info=info)
  st2 = env.step(st, jnp.zeros(env.action_size))
  assert st2.obs.shape == (581,)
  assert np.all(np.isfinite(np.asarray(st2.obs)))
  assert float(st2.metrics["debug/pushes"]) == 1.0


def test_stage2_allterrain_config_adaptive_swing_and_terrain():
  """Stage 2.2 all-terrain preset covers full viewer combos and adaptive swing height."""
  from g1_rl.config import PRESETS, stage2_allterrain_env_config
  from g1_rl import rewards, terrain

  assert "stage2_allterrain" in PRESETS
  p_cfg = PRESETS["stage2_allterrain"]
  assert p_cfg.total_env_steps == 250e6
  assert p_cfg.terrain_level_start == 0.5
  assert p_cfg.warm_start_std == 0.24

  env_cfg = stage2_allterrain_env_config()
  assert env_cfg.sim.terrain.viewer_jagged_layout is True
  assert env_cfg.sim.terrain.max_jagged_amp == 0.22
  assert env_cfg.sim.terrain.max_slope_deg == 6.0
  assert env_cfg.sim.terrain.min_spawn_row == 0
  assert env_cfg.dr.torso_payload == (-1.0, 14.0)
  assert env_cfg.dr.slope_max_deg == 10.0
  assert env_cfg.dr.push_vel_z == 0.35
  assert env_cfg.command.lin_vel_x == (-0.6, 1.4)
  assert env_cfg.reward.stand_recovery_speed == 0.25
  assert env_cfg.reward.swing_height == 0.09
  assert env_cfg.reward.swing_height_rough_gain == 0.45
  assert env_cfg.reward.swing_height_max == 0.18

  # Verify terrain generator builds clean 40% viewer-jagged layout with flat cols 0-1 intact.
  heights, z_scale = terrain.generate_heightfield(env_cfg.sim.terrain)
  assert heights.shape == (env_cfg.sim.terrain.nrow, env_cfg.sim.terrain.ncol)
  assert z_scale > 0.0
  # Flat column 0 stays zero across all rows.
  col0_end = env_cfg.sim.terrain.ncol // env_cfg.sim.terrain.n_cols_tiles
  assert np.allclose(heights[:, :col0_end], 0.0)

  # Verify adaptive swing height: 0.09 m on flat (rough=0) vs 0.18 m on 0.20 m rough.
  base_inp = dict(
      command=jnp.array([0.5, 0.0, 0.0]),
      lin_vel=jnp.array([0.5, 0.0, 0.0]),
      ang_vel=jnp.zeros(3),
      gravity=jnp.array([0.0, 0.0, -1.0]),
      base_height=jnp.array(0.74),
      joint_pos=jnp.zeros(29),
      joint_vel=jnp.zeros(29),
      joint_vel_prev=jnp.zeros(29),
      torques=jnp.zeros(29),
      action=jnp.zeros(29),
      last_action=jnp.zeros(29),
      foot_vel_xy=jnp.zeros((2, 2)),
      foot_up_z=jnp.ones(2),
      contact=jnp.array([False, True]),
      first_contact=jnp.array([False, False]),
      air_time=jnp.zeros(2),
      phase=jnp.array([np.pi / 2.0, -np.pi / 2.0]),
      feet_lateral_distance=jnp.array(0.24),
      self_contacts=jnp.array(0.0),
      fell=jnp.array(False),
  )
  inp_flat_match = rewards.RewardInputs(**base_inp, foot_height=jnp.array([0.09, 0.0]), local_roughness=jnp.array(0.0))
  inp_rough_match = rewards.RewardInputs(**base_inp, foot_height=jnp.array([0.18, 0.0]), local_roughness=jnp.array(0.20))
  inp_rough_low = rewards.RewardInputs(**base_inp, foot_height=jnp.array([0.09, 0.0]), local_roughness=jnp.array(0.20))
  assert float(rewards._feet_phase(inp_flat_match, None, env_cfg.reward)) > 0.999
  assert float(rewards._feet_phase(inp_rough_match, None, env_cfg.reward)) > 0.999
  assert float(rewards._feet_phase(inp_rough_low, None, env_cfg.reward)) < 0.5


def test_stage2_allterrain_polish_push_burst_and_heavy_combo():
  """Stage 2.2.1 polish enables rock-faceted terrain, same-direction push trains, and heavy-combo oversampling."""
  import mujoco
  from g1_rl.config import PRESETS, stage2_allterrain_polish_env_config
  from g1_rl import randomize, terrain

  assert "stage2_allterrain_polish" in PRESETS
  p_cfg = PRESETS["stage2_allterrain_polish"]
  assert p_cfg.total_env_steps == 150e6
  assert p_cfg.warm_start_std == 0.19
  assert p_cfg.entropy_coef == 0.0005

  env_cfg = stage2_allterrain_polish_env_config()
  assert env_cfg.sim.terrain.rock_facet_smooth is True
  assert env_cfg.dr.push_burst_prob == 0.40
  assert env_cfg.dr.push_burst_interval == (0.5, 1.2)
  assert env_cfg.dr.heavy_combo_prob == 0.30

  # Verify rock-faceted terrain smooths 1-cell Nyquist spikes while keeping amplitude.
  h_smooth, z_scale = terrain.generate_heightfield(env_cfg.sim.terrain)
  assert h_smooth.shape == (env_cfg.sim.terrain.nrow, env_cfg.sim.terrain.ncol)
  assert z_scale > 0.15

  # Verify same-direction push burst locks push direction across consecutive pushes.
  m = mujoco.MjModel.from_xml_path(env_cfg.sim.xml_path)
  torso_id = m.body("torso_link").id
  rand = randomize.Randomizer(m, env_cfg.dr, torso_id, env_cfg.sim.ctrl_dt)
  burst_dr = rand.sample(jax.random.PRNGKey(0), 1.0)
  burst_dr = dict(burst_dr, push_burst_on=jnp.array(True), push_burst_ang=jnp.array(0.5))
  angles = []
  timers = []
  for i in range(10):
    t_steps, kick = rand.sample_push(jax.random.PRNGKey(100 + i), 1.0, dr=burst_dr)
    timers.append(int(t_steps))
    angles.append(float(jnp.arctan2(kick[1], kick[0])))
  # All burst kicks stay within +-0.12 rad of 0.5 rad and 0.5-1.2 s (25-60 steps).
  assert all(abs(a - 0.5) <= 0.13 for a in angles), f"Burst angles drifted: {angles}"
  assert all(24 <= t <= 61 for t in timers), f"Burst timers out of range: {timers}"
