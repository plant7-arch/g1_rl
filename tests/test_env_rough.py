"""Step 2 tests: G1Env rough-terrain contacts, heights, spawning, boundaries, and critic scan."""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import RUNTIME
from g1_rl import parallel
from g1_rl.config import ASSETS_DIR, EnvConfig, SimConfig, TerrainConfig
from g1_rl.env import G1Env
from g1_rl.vec_env import VecEnv


def _rough_env_cfg(**t_kw) -> EnvConfig:
  t_cfg = TerrainConfig(enabled=True, **t_kw)
  xml = os.path.join(ASSETS_DIR, "scene_mjx_rough.xml")
  return EnvConfig(sim=SimConfig(xml_path=xml, terrain=t_cfg))


@pytest.fixture(scope="module")
def rough_setup():
  env = G1Env(_rough_env_cfg())
  venv = VecEnv(env, RUNTIME.mesh, 4)
  s0 = venv.reset(seed=1)
  return env, venv, s0


def test_rough_layout_keeps_blind_actor_and_adds_critic_scan(rough_setup):
  env, _, _ = rough_setup
  assert env.frame_size == 100 and env.history == 5 and env.obs_size == 500
  assert env.priv_obs_size == 212 + 81
  assert env.priv_layout["height_scan"] == slice(212, 293)


def test_rough_reset_spawns_safely_in_tile_row(rough_setup):
  env, _, s0 = rough_setup
  s = jax.device_get(s0)
  assert np.isfinite(s.obs).all() and np.isfinite(s.priv_obs).all()
  t_cfg = env.cfg.sim.terrain
  tile_h = (2.0 * t_cfg.half_size_y) / t_cfg.n_rows_tiles
  d = jax.vmap(env.packer.unpack)(s.data)
  # Default terrain_level is 0.0 -> spawned in row 0.
  assert np.all(np.asarray(d.qpos[:, 1]) >= -t_cfg.half_size_y + t_cfg.tile_margin - 1e-4)
  assert np.all(np.asarray(d.qpos[:, 1]) <= -t_cfg.half_size_y + tile_h - t_cfg.tile_margin + 1e-4)
  # Feet start above local ground (non-penetrating with clearance).
  fh = np.asarray(s.priv_obs[:, env.priv_layout["foot_height"]])
  assert fh.min() >= 0.0


def test_rough_step_elevated_terrain_boundary_and_contact(rough_setup):
  env, venv, s0 = rough_setup
  s0 = jax.tree.map(jnp.copy, s0)
  pk = env.packer
  d = jax.vmap(pk.unpack)(s0.data)
  qpos = d.qpos

  # env 0: placed outside map boundary -> truncation (not fall) + auto-reset inside bounds
  qpos = qpos.at[0, 0].set(19.8)
  # env 1: normal on high-difficulty jagged tile (2.0, 18.0) with safe height
  gz1 = float(env.ground_height(jnp.array(2.0), jnp.array(18.0)))
  qpos = qpos.at[1, 0].set(2.0).at[1, 1].set(18.0).at[1, 2].set(gz1 + 0.85)
  # env 2: dropped low relative to local ground -> fell
  gz2 = float(env.ground_height(jnp.array(2.0), jnp.array(18.0)))
  qpos = qpos.at[2, 0].set(2.0).at[2, 1].set(18.0).at[2, 2].set(gz2 + 0.30)
  # env 3: lifted high -> no foot contact
  qpos = qpos.at[3, 0].set(-18.0).at[3, 1].set(-18.0).at[3, 2].set(2.0)

  s = s0._replace(data=jax.vmap(pk.pack)(d.replace(qpos=qpos)))
  s = env.set_terrain_level(s, 1.0)
  s = parallel.put_batched(s, RUNTIME.mesh)
  out = jax.device_get(venv.step(s, parallel.put_batched(jnp.zeros((4, env.action_size)), RUNTIME.mesh)))

  # env 0: out of bounds -> truncated, not fell, auto-reset inside map
  assert out.done[0] == 1 and out.truncation[0] == 1 and out.metrics["episode/fell"][0] == 0
  # env 1: elevated terrain -> alive (no false fall)
  assert out.done[1] == 0
  # env 2: below local ground + min_base_height -> fell
  assert out.done[2] == 1 and out.truncation[2] == 0 and out.metrics["episode/fell"][2] == 1
  # env 3: airborne -> no foot contacts
  assert not bool(out.info["contact"][3].any())
  assert np.isfinite(out.obs).all() and np.isfinite(out.priv_obs).all()
