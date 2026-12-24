"""Step 3 tests: feet_stumble reward term, rough_env_config(), and rough_finetune preset."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from g1_rl import rewards
from g1_rl.config import PRESETS, EnvConfig, RewardConfig, rough_env_config


def _base_inputs(**kw):
  nu = 29
  vals = dict(
      command=jnp.array([0.5, 0.0, 0.0]),
      lin_vel=jnp.array([0.5, 0.0, 0.0]),
      ang_vel=jnp.zeros(3),
      gravity=jnp.array([0.0, 0.0, -1.0]),
      base_height=jnp.array(0.74),
      joint_pos=jnp.zeros(nu),
      joint_vel=jnp.zeros(nu),
      joint_vel_prev=jnp.zeros(nu),
      torques=jnp.zeros(nu),
      action=jnp.zeros(nu),
      last_action=jnp.zeros(nu),
      foot_height=jnp.array([0.0, 0.0]),
      foot_vel_xy=jnp.zeros((2, 2)),
      foot_up_z=jnp.array([1.0, 1.0]),
      contact=jnp.array([False, False]),
      first_contact=jnp.array([False, False]),
      air_time=jnp.zeros(2),
      phase=jnp.array([0.0, jnp.pi]),
      feet_lateral_distance=jnp.array(0.24),
      self_contacts=jnp.array(0.0),
      fell=jnp.array(False),
  )
  vals.update(kw)
  return rewards.RewardInputs(**vals)


def test_feet_stumble_behavior():
  cfg = rough_env_config().reward
  c = rewards.RewardConsts(
      home=np.zeros(29, np.float32),
      soft_lo=-np.ones(29, np.float32),
      soft_hi=np.ones(29, np.float32),
      pose_weights=np.ones(29, np.float32),
      arm_mask=np.zeros(29, np.float32),
      dt=0.02,
  )
  # Airborne fast foot -> no stumble penalty.
  t_air = rewards.compute(
      _base_inputs(foot_vel_xy=jnp.array([[1.0, 0.0], [0.0, 0.0]]),
                   contact=jnp.array([False, False])), c, cfg)
  assert float(t_air["feet_stumble"]) == 0.0

  # Slow foot in contact -> no stumble penalty.
  t_slow = rewards.compute(
      _base_inputs(foot_vel_xy=jnp.array([[0.2, 0.0], [0.0, 0.0]]),
                   contact=jnp.array([True, False])), c, cfg)
  assert float(t_slow["feet_stumble"]) == 0.0

  # Fast foot in contact -> negative stumble penalty (-2.0 * dt).
  t_hit = rewards.compute(
      _base_inputs(foot_vel_xy=jnp.array([[0.6, 0.0], [0.5, 0.0]]),
                   contact=jnp.array([True, True])), c, cfg)
  assert float(t_hit["feet_stumble"]) == pytest.approx(2.0 * -2.0 * 0.02)


def test_rough_env_config_and_preset_keep_flat_defaults():
  flat = EnvConfig()
  assert not flat.sim.terrain.enabled
  assert flat.reward.weights["feet_stumble"] == 0.0
  assert flat.reward.swing_height == pytest.approx(0.08)

  rough = rough_env_config()
  assert rough.sim.terrain.enabled
  assert rough.reward.weights["feet_stumble"] == pytest.approx(-2.0)
  assert rough.reward.weights["feet_flat"] == pytest.approx(-0.4)
  assert rough.reward.weights["lin_vel_z"] == pytest.approx(-0.25)
  assert rough.reward.swing_height == pytest.approx(0.12)
  assert rough.command.lin_vel_x == (-0.6, 1.0)

  sprint = rough_env_config(sprint=True)
  assert sprint.command.lin_vel_x == (-0.6, 1.5)
  assert sprint.gait_freq == (1.25, 1.8)

  preset = PRESETS["rough_finetune"]
  assert preset.terrain_curriculum is True
  assert preset.dr_level_start == pytest.approx(1.0)
  assert preset.terrain_level_start == pytest.approx(0.0)
  assert preset.critic_warmup_iters == 40
