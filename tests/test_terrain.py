"""Step 1 tests: procedural heightfield, JAX/MuJoCo parity, and MJX hfield step smoke."""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
from mujoco import mjx

from g1_rl import robot, sim, terrain
from g1_rl.config import ASSETS_DIR, SimConfig, TerrainConfig


def _rough_cfg(**kw) -> TerrainConfig:
  return TerrainConfig(enabled=True, **kw)


def test_generate_heightfield_bounds_and_tiles():
  cfg = _rough_cfg(seed=7)
  h, z_scale = terrain.generate_heightfield(cfg)
  assert h.shape == (cfg.nrow, cfg.ncol)
  assert h.dtype == np.float32
  assert np.all(np.isfinite(h))
  assert float(h.min()) >= 0.0
  assert z_scale >= float(h.max())
  # Row 0 (difficulty=0) and flat columns (0, 1) must be identically flat.
  row0_end = cfg.nrow // cfg.n_rows_tiles
  col2_end = 2 * cfg.ncol // cfg.n_cols_tiles
  assert np.allclose(h[:row0_end, :], 0.0)
  assert np.allclose(h[:, :col2_end], 0.0)
  # Jagged columns at highest difficulty row must have non-trivial height variation.
  r_hi = int(0.9 * cfg.nrow)
  c_jag0 = int(0.42 * cfg.ncol)
  c_jag1 = int(0.68 * cfg.ncol)
  assert float(h[r_hi:, c_jag0:c_jag1].max()) > 0.5 * cfg.max_jagged_amp


def test_jax_height_matches_mujoco_ray():
  cfg = _rough_cfg(seed=42)
  xml = os.path.join(ASSETS_DIR, "scene_mjx_rough.xml")
  sim_cfg = SimConfig(xml_path=xml, terrain=cfg)
  m = robot.load_mj_model(sim_cfg)
  heights, _ = terrain.generate_heightfield(cfg)
  td = terrain.make_terrain_data(cfg, heights)
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)

  floor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
  rng = np.random.default_rng(0)
  xs = rng.uniform(-cfg.half_size_x + 0.5, cfg.half_size_x - 0.5, size=200)
  ys = rng.uniform(-cfg.half_size_y + 0.5, cfg.half_size_y - 0.5, size=200)
  z_jax = np.asarray(terrain.sample_height(td, jnp.asarray(xs), jnp.asarray(ys)))

  geomid = np.array([-1], dtype=np.int32)
  ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
  errs = []
  for x, y, zj in zip(xs, ys, z_jax):
    pnt = np.array([float(x), float(y), 5.0], dtype=np.float64)
    dist = mujoco.mj_ray(m, d, pnt, ray_dir, None, 1, -1, geomid)
    assert dist > 0 and geomid[0] == floor_id
    z_mj = 5.0 - dist
    errs.append(abs(float(zj) - z_mj))
  max_err = max(errs)
  assert max_err < 1e-4, f"JAX vs MuJoCo mj_ray max height error too large: {max_err:.6f} m"


def test_sample_normal_and_height_grid():
  cfg = _rough_cfg(seed=3)
  td = terrain.make_terrain_data(cfg)
  # Flat tile (col 0, row 5)
  n_flat = np.asarray(terrain.sample_normal(td, jnp.array(-18.0), jnp.array(2.0)))
  assert np.allclose(n_flat, [0.0, 0.0, 1.0], atol=1e-5)

  # Random points across rough area: unit length and nz > 0.
  rng = np.random.default_rng(1)
  xs = jnp.asarray(rng.uniform(-19.0, 19.0, 64), jnp.float32)
  ys = jnp.asarray(rng.uniform(-19.0, 19.0, 64), jnp.float32)
  normals = np.asarray(terrain.sample_normal(td, xs, ys))
  norms = np.linalg.norm(normals, axis=-1)
  assert np.allclose(norms, 1.0, atol=1e-4)
  assert np.all(normals[:, 2] > 0.0)

  # Heading-aligned height scan shape & finite values.
  grid = jnp.asarray(terrain.scan_grid_xy(cfg))
  scan = terrain.sample_height_grid(td, jnp.array([2.0, 12.0]), jnp.array(0.7), grid)
  assert scan.shape == (len(cfg.scan_x) * len(cfg.scan_y),)
  assert bool(jnp.all(jnp.isfinite(scan)))


def test_sample_spawn_xy_respects_level_and_bounds():
  cfg = _rough_cfg(seed=0)
  td = terrain.make_terrain_data(cfg)
  keys = jax.random.split(jax.random.PRNGKey(0), 128)
  pts_low = np.asarray(jax.vmap(lambda k: terrain.sample_spawn_xy(td, k, 0.0))(keys))
  tile_h = (2.0 * cfg.half_size_y) / cfg.n_rows_tiles
  # Level 0 must only spawn inside row 0.
  assert np.all(pts_low[:, 1] >= -cfg.half_size_y + cfg.tile_margin - 1e-5)
  assert np.all(pts_low[:, 1] <= -cfg.half_size_y + tile_h - cfg.tile_margin + 1e-5)

  pts_high = np.asarray(jax.vmap(lambda k: terrain.sample_spawn_xy(td, k, 1.0))(keys))
  assert np.all(np.abs(pts_high[:, 0]) <= cfg.half_size_x - cfg.tile_margin + 1e-5)
  assert np.all(np.abs(pts_high[:, 1]) <= cfg.half_size_y - cfg.tile_margin + 1e-5)


def test_scene_rough_cpu_mesh_loads():
  cfg = _rough_cfg(seed=0)
  xml = os.path.join(ASSETS_DIR, "scene_rough.xml")
  m = robot.load_mj_model(SimConfig(xml_path=xml, sim_dt=0.002, terrain=cfg))
  assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_HFIELD, cfg.name) >= 0
  assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor") >= 0


def test_scene_mjx_rough_steps_cleanly():
  cfg = _rough_cfg(seed=0)
  xml = os.path.join(ASSETS_DIR, "scene_mjx_rough.xml")
  sim_cfg = SimConfig(xml_path=xml, terrain=cfg)
  m = robot.load_mj_model(sim_cfg)
  info = robot.robot_info(m, sim_cfg.home_key)
  # Only 6 foot-floor contact pairs in the rough MJX scene.
  floor_pairs = [m.pair(i).name for i in range(m.npair) if m.pair(i).name.endswith("_floor")]
  assert len(floor_pairs) == 6

  td = terrain.make_terrain_data(cfg)
  mx = robot.make_mjx_model(m, sim_cfg)
  q = np.array(info.home_qpos, dtype=np.float32)
  # Spawn in the middle of a jagged tile at max difficulty, safely above terrain peak.
  x, y = 2.0, 18.0
  q[0], q[1] = x, y
  local_max = float(terrain.sample_height(
      td, jnp.linspace(x - 0.3, x + 0.3, 7), jnp.linspace(y - 0.3, y + 0.3, 7)).max())
  q[2] += local_max + 0.02

  d = sim.init_data(mx, jnp.asarray(q), jnp.asarray(info.home_ctrl))
  step_fn = jax.jit(lambda data: sim.step_ctrl(mx, data, jnp.asarray(info.home_ctrl), sim_cfg.n_substeps))
  for _ in range(10):
    d = step_fn(d)
  assert bool(jnp.all(jnp.isfinite(d.qpos)))
  assert bool(jnp.all(jnp.isfinite(d.qvel)))
  # Verify foot-hfield contacts were detected in d.contact.
  c = getattr(d, "_impl", d).contact
  assert int((c.dist < 0.02).sum()) > 0
