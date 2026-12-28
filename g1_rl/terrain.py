"""Procedural tiled heightfield terrain and pure-JAX surface queries.

Uses a single shared MuJoCo ``<hfield>`` across all parallel environments so
MJX-JAX avoids duplicating terrain geometry in GPU memory. World heights are
non-negative (flat tiles sit at ``z = 0``), so ``z_world = z_scale * h_norm``
with the floor geom at ``pos = (0, 0, 0)``.

Tile layout (default 10 rows x 10 cols, 4 m x 4 m each):
  - Rows 0..9: difficulty level 0 (flat) -> 9 (maximum amplitude / slope / step)
  - Cols 0..1: flat plane (preserves flat-ground precision & small commands)
  - Cols 2..3: smooth multi-octave undulations
  - Cols 4..6: jagged rocky surface (sharp ridges + per-cell facets)
  - Cols 7..8: sloped ramp + jagged noise
  - Col  9:    discrete rubble blocks / flat-topped steps
"""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass(frozen=True)
class TerrainConfig:
  """Configuration for the shared procedural heightfield."""
  enabled: bool = False
  name: str = "terrain"
  nrow: int = 501
  ncol: int = 501
  half_size_x: float = 20.0  # m; total span = 2 * half_size_x
  half_size_y: float = 20.0  # m; total span = 2 * half_size_y
  base_thickness: float = 0.1  # m; MuJoCo hfield base thickness
  n_rows_tiles: int = 10  # difficulty levels (low -> high)
  n_cols_tiles: int = 10  # terrain types
  tile_margin: float = 0.45  # m; inner safe spawn margin from tile edges
  border_blend: float = 0.25  # m; edge taper to z=0 for clean tile seams
  max_jagged_amp: float = 0.12  # m; peak-to-peak jagged amplitude at level 1
  max_undulation_amp: float = 0.10  # m; smooth wave amplitude at level 1
  max_slope_deg: float = 12.0  # deg; ramp angle on sloped+jagged tiles
  max_step_height: float = 0.10  # m; rubble block height at level 1
  # Heading-aligned local scan offsets for critic height observations (9 x 9 = 81).
  scan_x: tuple = (-0.6, -0.425, -0.25, -0.075, 0.1, 0.275, 0.45, 0.625, 0.8)
  scan_y: tuple = (-0.5, -0.375, -0.25, -0.125, 0.0, 0.125, 0.25, 0.375, 0.5)
  # Stage 2 exteroceptive actor height scan (off by default for flat/Stage 1 compat).
  actor_height_scan: bool = False
  scan_noise: float = 0.015  # m, per-point uniform half-width on actor scan
  scan_bias: float = 0.02  # m, per-episode uniform vertical offset half-width
  min_spawn_row: int = 0  # minimum tile row for spawn sampling (0 = full range)
  viewer_jagged_layout: bool = False  # 40% viewer-matched 55%-facet jagged, 10% mild ramp
  rock_facet_smooth: bool = False  # 5-point rock-facet pass matching viewer/web hfield
  seed: int = 0


class TerrainData(NamedTuple):
  """Static heightfield arrays safe to capture inside jit/vmap."""
  heights: jax.Array  # (nrow, ncol) float32 elevations in meters
  half_size: jax.Array  # (2,) [half_size_x, half_size_y]
  nrow: int
  ncol: int
  n_rows_tiles: int
  n_cols_tiles: int
  tile_margin: float
  min_spawn_row: int = 0


def scan_grid_xy(cfg: TerrainConfig) -> np.ndarray:
  """Return (N, 2) heading-frame (x, y) query points for the critic height scan."""
  xs, ys = np.meshgrid(np.asarray(cfg.scan_x, np.float32),
                       np.asarray(cfg.scan_y, np.float32), indexing="ij")
  return np.stack([xs.ravel(), ys.ravel()], axis=-1)


def _value_noise_2d(rng: np.random.Generator, h: int, w: int, gh: int, gw: int) -> np.ndarray:
  """Smoothly interpolated 2D value noise on a (gh, gw) coarse grid."""
  grid = rng.uniform(0.0, 1.0, size=(gh, gw)).astype(np.float32)
  ys = np.linspace(0.0, gh - 1 - 1e-6, h, dtype=np.float32)
  xs = np.linspace(0.0, gw - 1 - 1e-6, w, dtype=np.float32)
  y0 = np.floor(ys).astype(np.int32)
  x0 = np.floor(xs).astype(np.int32)
  wy = (ys - y0)[:, None]
  wx = (xs - x0)[None, :]
  # Smoothstep
  wy = wy * wy * (3.0 - 2.0 * wy)
  wx = wx * wx * (3.0 - 2.0 * wx)
  g00 = grid[y0[:, None], x0[None, :]]
  g10 = grid[y0[:, None], x0[None, :] + 1]
  g01 = grid[y0[:, None] + 1, x0[None, :]]
  g11 = grid[y0[:, None] + 1, x0[None, :] + 1]
  top = g00 * (1.0 - wx) + g10 * wx
  bot = g01 * (1.0 - wx) + g11 * wx
  return top * (1.0 - wy) + bot * wy


def _edge_taper(th: int, tw: int, dx: float, dy: float, blend: float) -> np.ndarray:
  """Cosine taper from 0 at tile borders to 1 inside the tile."""
  if blend <= 0.0:
    return np.ones((th, tw), dtype=np.float32)
  y_dist = np.minimum(np.arange(th), np.arange(th - 1, -1, -1)) * dy
  x_dist = np.minimum(np.arange(tw), np.arange(tw - 1, -1, -1)) * dx
  ty = np.clip(y_dist / blend, 0.0, 1.0)[:, None]
  tx = np.clip(x_dist / blend, 0.0, 1.0)[None, :]
  t = np.minimum(ty, tx).astype(np.float32)
  return 0.5 - 0.5 * np.cos(np.pi * t)


def generate_heightfield(cfg: TerrainConfig) -> tuple[np.ndarray, float]:
  """Generate procedural tiled heights (in meters) and MuJoCo z_scale.

  Returns:
    heights: float32 array of shape ``(cfg.nrow, cfg.ncol)`` with values >= 0.
      Row 0 corresponds to ``y = -half_size_y`` and row ``nrow-1`` to ``+half_size_y``.
    z_scale: positive float for ``m.hfield_size[:, 2]`` such that
      ``hfield_data = heights / z_scale`` lies in ``[0, 1]``.
  """
  if not cfg.enabled:
    return np.zeros((cfg.nrow, cfg.ncol), dtype=np.float32), 1.0

  rng = np.random.default_rng(cfg.seed)
  heights = np.zeros((cfg.nrow, cfg.ncol), dtype=np.float32)
  dx = (2.0 * cfg.half_size_x) / (cfg.ncol - 1)
  dy = (2.0 * cfg.half_size_y) / (cfg.nrow - 1)

  row_edges = np.linspace(0, cfg.nrow, cfg.n_rows_tiles + 1, dtype=np.int32)
  col_edges = np.linspace(0, cfg.ncol, cfg.n_cols_tiles + 1, dtype=np.int32)

  for tr in range(cfg.n_rows_tiles):
    r0, r1 = int(row_edges[tr]), int(row_edges[tr + 1])
    th = r1 - r0
    # Difficulty rises linearly from 0.0 (row 0) to 1.0 (last row).
    level = tr / max(1, cfg.n_rows_tiles - 1)
    for tc in range(cfg.n_cols_tiles):
      c0, c1 = int(col_edges[tc]), int(col_edges[tc + 1])
      tw = c1 - c0
      if th <= 1 or tw <= 1:
        continue
      taper = _edge_taper(th, tw, dx, dy, cfg.border_blend)
      col_mod = tc % 10

      if col_mod in (0, 1) or level == 0.0:
        # Flat plane (keeps precision, small commands, and pure-yaw sharp).
        tile = np.zeros((th, tw), dtype=np.float32)
      elif col_mod in (2, 3):
        # Smooth multi-octave undulations.
        n1 = _value_noise_2d(rng, th, tw, 4, 4)
        n2 = _value_noise_2d(rng, th, tw, 8, 8)
        tile = (0.7 * n1 + 0.3 * n2) * (cfg.max_undulation_amp * level)
      elif col_mod in ((4, 5, 6, 7) if cfg.viewer_jagged_layout else (4, 5, 6)):
        # Jagged rocky surface: sharp ridges + per-cell facets.
        if cfg.viewer_jagged_layout:
          ridges = 1.0 - np.abs(2.0 * _value_noise_2d(rng, th, tw, 12, 12) - 1.0)
          spikes = rng.uniform(0.0, 1.0, size=(th, tw)).astype(np.float32)
          mix = 0.45 * ridges + 0.55 * spikes
        else:
          coarse = _value_noise_2d(rng, th, tw, 6, 6)
          ridges = 1.0 - np.abs(2.0 * _value_noise_2d(rng, th, tw, 12, 12) - 1.0)
          spikes = rng.uniform(0.0, 1.0, size=(th, tw)).astype(np.float32)
          mix = 0.25 * coarse + 0.35 * ridges + 0.40 * spikes
        # Slightly sharpen peaks so edges feel jagged rather than pillowy.
        mix = np.power(np.clip(mix, 0.0, 1.0), 1.15)
        if cfg.rock_facet_smooth:
          mix = (
              mix
              + np.roll(mix, 1, axis=0) + np.roll(mix, -1, axis=0)
              + np.roll(mix, 1, axis=1) + np.roll(mix, -1, axis=1)
          ) / 5.0
          m_lo, m_hi = float(mix.min()), float(mix.max())
          mix = (mix - m_lo) / max(m_hi - m_lo, 1e-6)
        tile = mix * (cfg.max_jagged_amp * level)
      elif col_mod in ((8,) if cfg.viewer_jagged_layout else (7, 8)):
        # Sloped ramp + jagged surface noise.
        ys = np.linspace(-1.0, 1.0, th, dtype=np.float32)[:, None]
        xs = np.linspace(-1.0, 1.0, tw, dtype=np.float32)[None, :]
        angle = rng.uniform(-np.pi, np.pi)
        slope_tan = np.tan(np.deg2rad(cfg.max_slope_deg * level))
        half_span = 0.5 * min(th * dy, tw * dx)
        ramp = (xs * np.cos(angle) + ys * np.sin(angle)) * (slope_tan * half_span)
        ramp = ramp - ramp.min()
        # Cap total ramp height slightly for numerical stability while keeping grade steep.
        jagged = rng.uniform(0.0, 1.0, size=(th, tw)).astype(np.float32) * (0.6 * cfg.max_jagged_amp * level)
        tile = ramp + jagged
      else:
        # Discrete rubble blocks / flat-topped steps.
        tile = np.zeros((th, tw), dtype=np.float32)
        n_blocks = int(18 + 16 * level)
        max_h = cfg.max_step_height * level
        for _ in range(n_blocks):
          bh = int(rng.integers(max(2, round(0.25 / dy)), max(3, round(0.65 / dy)) + 1))
          bw = int(rng.integers(max(2, round(0.25 / dx)), max(3, round(0.65 / dx)) + 1))
          by = int(rng.integers(0, max(1, th - bh)))
          bx = int(rng.integers(0, max(1, tw - bw)))
          tile[by:by + bh, bx:bx + bw] = float(rng.uniform(0.25 * max_h, max_h))

      heights[r0:r1, c0:c1] = tile * taper

  max_z = float(heights.max())
  z_scale = max(max_z, 1e-3)
  return heights, z_scale


def populate_model(mj_model, cfg: TerrainConfig) -> tuple[np.ndarray, float] | None:
  """Populate the MuJoCo model's ``<hfield>`` data in place.

  Returns ``(heights_m, z_scale)`` if ``cfg.enabled`` and the model has the
  named hfield, or ``None`` for flat-plane scenes.
  """
  if not cfg.enabled:
    return None
  import mujoco  # noqa: PLC0415

  hid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_HFIELD, cfg.name)
  if hid < 0:
    raise ValueError(
        f"TerrainConfig.enabled=True but model has no hfield named {cfg.name!r}")
  nrow = int(mj_model.hfield_nrow[hid])
  ncol = int(mj_model.hfield_ncol[hid])
  if (nrow, ncol) != (cfg.nrow, cfg.ncol):
    raise ValueError(
        f"hfield {cfg.name!r} shape ({nrow}, {ncol}) != config ({cfg.nrow}, {cfg.ncol})")

  heights, z_scale = generate_heightfield(cfg)
  adr = int(mj_model.hfield_adr[hid])
  n_vals = nrow * ncol
  mj_model.hfield_data[adr:adr + n_vals] = (heights / z_scale).ravel()
  mj_model.hfield_size[hid, 0] = cfg.half_size_x
  mj_model.hfield_size[hid, 1] = cfg.half_size_y
  mj_model.hfield_size[hid, 2] = z_scale
  mj_model.hfield_size[hid, 3] = cfg.base_thickness
  return heights, z_scale


def make_terrain_data(cfg: TerrainConfig, heights: np.ndarray | None = None) -> TerrainData:
  """Build a JAX-ready ``TerrainData`` struct from a config and optional height array."""
  if heights is None:
    heights, _ = generate_heightfield(cfg)
  return TerrainData(
      heights=jnp.asarray(heights, dtype=jnp.float32),
      half_size=jnp.array([cfg.half_size_x, cfg.half_size_y], dtype=jnp.float32),
      nrow=int(cfg.nrow),
      ncol=int(cfg.ncol),
      n_rows_tiles=int(cfg.n_rows_tiles),
      n_cols_tiles=int(cfg.n_cols_tiles),
      tile_margin=float(cfg.tile_margin),
      min_spawn_row=int(cfg.min_spawn_row),
  )


# ------------------------------------------------------------------ pure-JAX queries
def _cell_vertices(td: TerrainData, x, y):
  """Locate the hfield cell containing (x, y) and its triangle heights/local coords.

  MuJoCo splits each cell ``[c, c+1] x [r, r+1]`` along the diagonal from
  ``(0, 0)`` to ``(1, 1)`` (i.e. ``u == v`` in normalized cell coordinates):
    - Lower-right triangle (``u >= v``): ``(0,0), (1,0), (1,1)``
    - Upper-left  triangle (``u <  v``): ``(0,0), (0,1), (1,1)``
  """
  hx, hy = td.half_size[0], td.half_size[1]
  dx = (2.0 * hx) / (td.ncol - 1)
  dy = (2.0 * hy) / (td.nrow - 1)

  gx = jnp.clip((x + hx) / dx, 0.0, td.ncol - 1.0 - 1e-6)
  gy = jnp.clip((y + hy) / dy, 0.0, td.nrow - 1.0 - 1e-6)
  c0 = jnp.floor(gx).astype(jnp.int32)
  r0 = jnp.floor(gy).astype(jnp.int32)
  c1 = jnp.minimum(c0 + 1, td.ncol - 1)
  r1 = jnp.minimum(r0 + 1, td.nrow - 1)
  u = gx - c0
  v = gy - r0

  h00 = td.heights[r0, c0]
  h10 = td.heights[r0, c1]
  h01 = td.heights[r1, c0]
  h11 = td.heights[r1, c1]
  return u, v, dx, dy, h00, h10, h01, h11


def sample_height(td: TerrainData, x, y):
  """Exact MuJoCo hfield elevation at world ``(x, y)`` (supports arbitrary batch shapes)."""
  u, v, _, _, h00, h10, h01, h11 = _cell_vertices(td, x, y)
  # Diagonal u == v matches MuJoCo's hfield prism triangulation.
  z_lr = h00 + (h10 - h00) * u + (h11 - h10) * v
  z_ul = h00 + (h11 - h01) * u + (h01 - h00) * v
  return jnp.where(u >= v, z_lr, z_ul)


def sample_normal(td: TerrainData, x, y):
  """Outward unit surface normal ``(nx, ny, nz)`` (``nz > 0``) at world ``(x, y)``."""
  u, v, dx, dy, h00, h10, h01, h11 = _cell_vertices(td, x, y)
  # dz/dx and dz/dy on each triangle
  dzdx = jnp.where(u >= v, (h10 - h00) / dx, (h11 - h01) / dx)
  dzdy = jnp.where(u >= v, (h11 - h10) / dy, (h01 - h00) / dy)
  n = jnp.stack([-dzdx, -dzdy, jnp.ones_like(dzdx)], axis=-1)
  return n / jnp.linalg.norm(n, axis=-1, keepdims=True)


def sample_height_grid(td: TerrainData, base_xy, yaw, grid_xy):
  """Sample terrain elevations at heading-aligned offsets ``grid_xy`` of shape ``(N, 2)``."""
  c, s = jnp.cos(yaw), jnp.sin(yaw)
  wx = base_xy[0] + c * grid_xy[:, 0] - s * grid_xy[:, 1]
  wy = base_xy[1] + s * grid_xy[:, 0] + c * grid_xy[:, 1]
  return sample_height(td, wx, wy)


def sample_spawn_xy(td: TerrainData, rng, terrain_level):
  """Sample a safe ``(x, y)`` inside a tile matching ``terrain_level`` in ``[0, 1]``."""
  k_row, k_col, k_xy = jax.random.split(rng, 3)
  max_row = td.n_rows_tiles - 1
  # Sample uniformly in [0, level * max_row] so easier terrain stays in the mix.
  level_f = jnp.clip(terrain_level, 0.0, 1.0)
  row_hi = jnp.floor(level_f * max_row + 1e-6).astype(jnp.int32)
  row_lo = jnp.minimum(jnp.int32(td.min_spawn_row), row_hi)
  row = jax.random.randint(k_row, (), row_lo, row_hi + 1)
  col = jax.random.randint(k_col, (), 0, td.n_cols_tiles)

  tile_w = (2.0 * td.half_size[0]) / td.n_cols_tiles
  tile_h = (2.0 * td.half_size[1]) / td.n_rows_tiles
  x_min = -td.half_size[0] + col * tile_w + td.tile_margin
  x_max = -td.half_size[0] + (col + 1) * tile_w - td.tile_margin
  y_min = -td.half_size[1] + row * tile_h + td.tile_margin
  y_max = -td.half_size[1] + (row + 1) * tile_h - td.tile_margin
  u = jax.random.uniform(k_xy, (2,))
  return jnp.array([x_min + u[0] * (x_max - x_min), y_min + u[1] * (y_max - y_min)])
