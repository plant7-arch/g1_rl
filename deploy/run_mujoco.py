"""Standalone runner for the exported G1 walking policy (policy.onnx).

Needs only:  pip install numpy mujoco onnxruntime      (onnxruntime-gpu for CUDA)
No g1_rl, no JAX. Everything the controller needs (observation layout, joint order,
home pose, PD gains, action scale) is read from the ONNX file's metadata, so this
file doubles as the reference for writing a controller for the real robot.

  python deploy/run_mujoco.py --onnx pretrained/g1_walk_v102/policy.onnx --xml assets/scene.xml --viewer
  python deploy/run_mujoco.py --onnx pretrained/g1_walk_v102/policy.onnx --xml assets/scene.xml --cmd 0.6 0 0 --seconds 10

Viewer controls:
  Left-click       3D directional push toward torso from any angle
  Left-drag        Orbit camera   |   Right-drag: Pan   |   Scroll: Zoom
  WASD / Arrows    Forward & yaw  |   Q/E or ,/.: Lateral strafe
  1 / 2 / 3 / 4    Demo presets (Push walk, 9° slope, +12 kg load, Sprint + yaw)
  G / [ ]          Cycle or adjust ground slope (-9° to +9°)
  B / - =          Toggle or adjust torso payload (0 to 12 kg, orange pack)
  P                Random 360° push   |   Space: Stop   |   R: Reset   |   H/Tab: Toggle HUD
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

if sys.platform == "linux" and os.environ.get("XDG_SESSION_TYPE") == "wayland":
  os.environ["XDG_SESSION_TYPE"] = "x11"

import mujoco
import numpy as np
import onnxruntime as ort

GRAVITY = 9.81


def quat_rotate_inverse(q, v):
  w, xyz = q[0], q[1:]
  t = 2.0 * np.cross(xyz, v)
  return v - w * t + np.cross(xyz, t)


class Controller:
  """Policy + PD-target mapping, exactly as during training (50 Hz)."""

  def __init__(self, onnx_path: str):
    avail = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
    self.session = ort.InferenceSession(onnx_path, providers=providers)
    self.meta = json.loads(self.session.get_modelmeta().custom_metadata_map["g1_rl"])
    m = self.meta
    self.layout = {k: slice(a, b) for k, (a, b) in m["obs_layout"].items()}
    self.home = np.asarray(m["home_ctrl"])
    self.kp, self.kd = np.asarray(m["kp"]), np.asarray(m["kd"])
    self.dt = float(m["ctrl_dt"])
    self.gait_freq = float(np.mean(m.get("gait_freq_range", [1.25, 1.5])))
    self.history = int(m.get("history", 1))
    self.frame_size = int(m.get("frame_size", m["obs_size"]))
    self.scan_size = int(m.get("scan_size", 0))
    self.base_height_target = float(m.get("base_height_target", 0.74))
    if self.scan_size > 0:
      sx = np.asarray(m["scan_x"], np.float64)
      sy = np.asarray(m["scan_y"], np.float64)
      xs, ys = np.meshgrid(sx, sy, indexing="ij")
      self.scan_grid = np.stack([xs.ravel(), ys.ravel()], axis=-1)
    else:
      self.scan_grid = None
    print(f"policy: iteration {m.get('iteration')}, running on {self.session.get_providers()[0]}")
    self.reset()

  def reset(self):
    self.last_action = np.zeros(len(self.home))
    self.phase = np.array([0.0, math.pi])
    self.obs = None

  def __call__(self, gyro, gravity, command, joint_pos, joint_vel, height_scan=None):
    """All inputs in the policy's joint order. Returns PD position targets (rad)."""
    L = self.layout
    obs = np.zeros(self.frame_size, np.float32)
    obs[L["gyro"]], obs[L["gravity"]], obs[L["command"]] = gyro, gravity, command
    obs[L["joint_pos"]] = joint_pos - self.home
    obs[L["joint_vel"]] = joint_vel
    obs[L["last_act"]] = self.last_action
    obs[L["gait"]] = np.concatenate([np.cos(self.phase), np.sin(self.phase)])
    self.obs = (np.tile(obs, self.history) if self.obs is None
                else np.concatenate([obs, self.obs[:-self.frame_size]]) if self.history > 1 else obs)
    if self.scan_size > 0:
      scan = (np.zeros(self.scan_size, np.float32) if height_scan is None
              else np.asarray(height_scan, np.float32))
      obs_in = np.concatenate([self.obs, scan])
    else:
      obs_in = self.obs
    action, targets = self.session.run(None, {"obs": obs_in[None]})
    self.last_action = action[0].astype(np.float64)
    self.phase = (self.phase + 2 * math.pi * self.gait_freq * self.dt + math.pi) % (2 * math.pi) - math.pi
    return targets[0].astype(np.float64)


class Sim:
  """The robot in MuJoCo, with the policy's PD gains on its position actuators."""

  def __init__(self, xml: str, ctrl: Controller, terrain: str = "flat",
               rough_amp: float = 0.09, terrain_seed: int = 0):
    self.m = mujoco.MjModel.from_xml_path(xml)
    self._half_size = None
    self._hfield_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_HFIELD, "terrain")
    self._hfield_unit = None
    self._hfield_unit_max = 1.0
    self._hfield_vis_ref = 0.10
    self._wrap_period = None
    self._wrap_limit = None
    self.rough_amp = 0.0
    self.rough_amp_target = 0.0
    if self._hfield_id >= 0:
      self._init_jagged_hfield(self._hfield_id, terrain_seed)
      amp = float(rough_amp) if terrain == "jagged" else 0.0
      self.set_rough_amp(amp, immediate=True)
    self.d = mujoco.MjData(self.m)
    self.ctrl = ctrl
    names = ctrl.meta["joint_names"]
    jid = [self.m.joint(n).id for n in names]
    self.qadr, self.vadr = self.m.jnt_qposadr[jid], self.m.jnt_dofadr[jid]
    by_joint = {int(self.m.actuator_trnid[a, 0]): a for a in range(self.m.nu)}
    self.act = np.array([by_joint[j] for j in jid])
    self.m.actuator_gainprm[self.act, 0] = ctrl.kp
    self.m.actuator_biasprm[self.act, 1] = -ctrl.kp
    self.m.actuator_biasprm[self.act, 2] = -ctrl.kd
    self.n_sub = max(1, round(ctrl.dt / self.m.opt.timestep))
    self.command = np.zeros(3)

    # Slope & torso payload state
    self.slope_deg = 0.0
    self.payload_kg = 0.0
    self.torso_id = self.m.body("torso_link").id
    self.base_torso_mass = float(self.m.body_mass[self.torso_id])
    self.base_torso_inertia = self.m.body_inertia[self.torso_id].copy()
    self.base_subtreemass = self.m.body_subtreemass.copy()
    self.reset()

  def set_slope(self, deg: float):
    self.slope_deg = float(np.clip(deg, -9.0, 9.0))
    rad = math.radians(self.slope_deg)
    self.m.opt.gravity[:] = GRAVITY * np.array([math.sin(rad), 0.0, -math.cos(rad)])

  def set_payload(self, kg: float):
    self.payload_kg = float(np.clip(kg, 0.0, 12.0))
    m1 = self.base_torso_mass + self.payload_kg
    scale = m1 / self.base_torso_mass
    self.m.body_mass[self.torso_id] = m1
    self.m.body_inertia[self.torso_id] = self.base_torso_inertia * scale
    self.m.body_subtreemass[:] = self.base_subtreemass
    b = self.torso_id
    while True:
      self.m.body_subtreemass[b] += self.payload_kg
      if b == 0:
        break
      b = int(self.m.body_parentid[b])

  def _init_jagged_hfield(self, hid: int, seed: int):
    m = self.m
    nrow, ncol = int(m.hfield_nrow[hid]), int(m.hfield_ncol[hid])
    hx, hy = float(m.hfield_size[hid, 0]), float(m.hfield_size[hid, 1])
    dx, dy = (2.0 * hx) / (ncol - 1), (2.0 * hy) / (nrow - 1)
    # Strictly periodic 8.0 m tile (exact multiple of 0.08 m grid & 2.0 m checker) so wrapping
    # past +/-6.0 m is bit-for-bit invisible in both geometry and texture.
    px = max(1, int(round(8.0 / dx)))
    py = max(1, int(round(8.0 / dy)))
    period_x, period_y = px * dx, py * dy
    rng = np.random.default_rng(seed)
    wx, wy = float(2.0 * math.pi / period_x), float(2.0 * math.pi / period_y)
    tys = (np.arange(py, dtype=np.float32) * dy)[:, None]
    txs = (np.arange(px, dtype=np.float32) * dx)[None, :]
    ridges_tile = 0.5 + 0.5 * np.sin(2.0 * wx * txs + wy * tys) * np.cos(2.0 * wy * tys - wx * txs)
    facets_tile = rng.uniform(0.0, 1.0, size=(py, px)).astype(np.float32)
    tile_raw = np.power(np.clip(0.45 * ridges_tile + 0.55 * facets_tile, 0.0, 1.0), 1.15)
    # 5-point periodic rock-facet pass removes 1-cell Nyquist needle spikes (>50 deg) while keeping full amplitude.
    tile = (
        tile_raw
        + np.roll(tile_raw, 1, axis=0) + np.roll(tile_raw, -1, axis=0)
        + np.roll(tile_raw, 1, axis=1) + np.roll(tile_raw, -1, axis=1)
    ) / 5.0
    t_min, t_max = float(tile.min()), float(tile.max())
    tile = (tile - t_min) / max(t_max - t_min, 1e-6)
    r_idx = (np.arange(nrow) - int(round(hy / dy))) % py
    c_idx = (np.arange(ncol) - int(round(hx / dx))) % px
    unit = tile[r_idx[:, None], c_idx[None, :]]
    self._hfield_unit = unit.astype(np.float32)
    self._hfield_unit_max = max(float(unit.max()), 1e-6)
    self._half_size = (hx, hy)
    if hx >= period_x + 6.0 and hy >= period_y + 6.0:
      self._wrap_period = (period_x, period_y)
      self._wrap_limit = (6.0, 6.0)
    # Upload normalized pattern once into hfield_data; live scaling only updates hfield_size[2].
    adr = int(m.hfield_adr[hid])
    m.hfield_data[adr:adr + nrow * ncol] = (self._hfield_unit / self._hfield_unit_max).ravel()
    m.hfield_size[hid, 2] = self._hfield_vis_ref * self._hfield_unit_max

  def _apply_rough_amp(self, amp: float):
    if self._hfield_id < 0 or self._hfield_unit is None:
      return
    amp = max(0.0, float(amp))
    self.rough_amp = 0.0 if amp <= 1e-6 else amp
    self.m.hfield_size[self._hfield_id, 2] = max(self.rough_amp * self._hfield_unit_max, 1e-5)

  def set_rough_amp(self, amp: float, immediate: bool = False):
    if self._hfield_id < 0:
      return
    self.rough_amp_target = max(0.0, float(amp))
    if immediate:
      self._apply_rough_amp(self.rough_amp_target)

  def wrap_xy(self) -> tuple[float, float]:
    """Seamlessly wrap (x, y) by one terrain period when nearing the hfield border."""
    if self._wrap_period is None or self._wrap_limit is None:
      return (0.0, 0.0)
    px, py = self._wrap_period
    lx, ly = self._wrap_limit
    sx = -px if self.d.qpos[0] > lx else (px if self.d.qpos[0] < -lx else 0.0)
    sy = -py if self.d.qpos[1] > ly else (py if self.d.qpos[1] < -ly else 0.0)
    if sx != 0.0 or sy != 0.0:
      self.d.qpos[0] += sx
      self.d.qpos[1] += sy
      mujoco.mj_forward(self.m, self.d)
    return (sx, sy)

  def _ground_z(self, x: float, y: float) -> float:
    if self._hfield_unit is None or self.rough_amp <= 1e-6:
      return 0.0
    h = self._hfield_unit
    nrow, ncol = h.shape
    hx, hy = self._half_size
    dx, dy = (2.0 * hx) / (ncol - 1), (2.0 * hy) / (nrow - 1)
    gx = float(np.clip((x + hx) / dx, 0.0, ncol - 1.0 - 1e-6))
    gy = float(np.clip((y + hy) / dy, 0.0, nrow - 1.0 - 1e-6))
    c0, r0 = int(math.floor(gx)), int(math.floor(gy))
    c1, r1 = min(c0 + 1, ncol - 1), min(r0 + 1, nrow - 1)
    u, v = gx - c0, gy - r0
    h00, h10, h01, h11 = h[r0, c0], h[r0, c1], h[r1, c0], h[r1, c1]
    if u >= v:
      val = h00 + (h10 - h00) * u + (h11 - h10) * v
    else:
      val = h00 + (h11 - h01) * u + (h01 - h00) * v
    return float(val) * self.rough_amp

  def reset(self):
    m, d = self.m, self.d
    mujoco.mj_resetData(m, d)
    self.set_slope(self.slope_deg)
    self.set_payload(self.payload_kg)
    if self._hfield_id >= 0:
      self.set_rough_amp(self.rough_amp_target, immediate=True)
    # Sample max terrain height in the foot-stance footprint so high amplitudes never start penetrating.
    gz = self._ground_z(0.0, 0.0)
    if self._hfield_unit is not None and self.rough_amp > 1e-6:
      gz = max(self._ground_z(dx, dy) for dx in (-0.18, 0.0, 0.18) for dy in (-0.20, 0.0, 0.20))
    d.qpos[2], d.qpos[3:7] = gz + 1.0, (1, 0, 0, 0)
    d.qpos[self.qadr] = self.ctrl.home
    d.ctrl[self.act] = self.ctrl.home
    mujoco.mj_forward(m, d)
    clearance = 0.005 if self._hfield_id >= 0 else 0.0
    d.qpos[2] -= (self._foot_clearance() - clearance)
    mujoco.mj_forward(m, d)
    self.ctrl.reset()

  def _foot_clearance(self):
    feet = {self.m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")}
    m, f = self.m, self.m.geom("floor").id

    def touches_floor(g):
      paired = m.npair and np.any(((m.pair_geom1 == g) & (m.pair_geom2 == f)) |
                                  ((m.pair_geom1 == f) & (m.pair_geom2 == g)))
      return bool(paired or (m.geom_contype[g] & m.geom_conaffinity[f]) or
                  (m.geom_contype[f] & m.geom_conaffinity[g]))

    distmax = 0.35 if self._hfield_id >= 0 else 1.0
    return min(mujoco.mj_geomDistance(m, self.d, g, f, distmax, None)
               for g in range(m.ngeom) if m.geom_bodyid[g] in feet and touches_floor(g))

  def height_scan(self):
    if self.ctrl.scan_size <= 0 or self.ctrl.scan_grid is None:
      return None
    q = self.d.qpos
    w, x, y, z = q[3:7]
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s = math.cos(yaw), math.sin(yaw)
    bx, by, bz = float(q[0]), float(q[1]), float(q[2])
    out = np.empty(self.ctrl.scan_size, np.float32)
    for i, (gx, gy) in enumerate(self.ctrl.scan_grid):
      wx = bx + c * gx - s * gy
      wy = by + s * gx + c * gy
      gz = self._ground_z(wx, wy)
      out[i] = np.clip(bz - gz - self.ctrl.base_height_target, -1.0, 1.0)
    return out

  def step(self, push=None):
    if self._hfield_id >= 0 and abs(self.rough_amp - self.rough_amp_target) > 1e-6:
      max_delta = 0.35 * self.ctrl.dt
      delta = float(np.clip(self.rough_amp_target - self.rough_amp, -max_delta, max_delta))
      self._apply_rough_amp(self.rough_amp + delta)
    d = self.d
    q = d.qpos[3:7]
    g_vec = self.m.opt.gravity
    g_norm = float(np.linalg.norm(g_vec))
    g_unit = g_vec / g_norm if g_norm > 1e-6 else np.array([0.0, 0.0, -1.0])
    targets = self.ctrl(
        gyro=d.qvel[3:6],
        gravity=quat_rotate_inverse(q, g_unit),
        command=self.command,
        joint_pos=d.qpos[self.qadr],
        joint_vel=d.qvel[self.vadr],
        height_scan=self.height_scan(),
    )
    d.ctrl[self.act] = targets
    if push is not None:
      push = np.asarray(push, dtype=np.float64)
      d.qvel[:len(push)] += push
    for _ in range(self.n_sub):
      mujoco.mj_step(self.m, d)

  def fallen(self):
    q = self.d.qpos
    _, x, y, _ = q[3:7]
    up_z = 1 - 2 * (x * x + y * y)
    rel_z = float(q[2]) - self._ground_z(float(q[0]), float(q[1]))
    return bool(rel_z < 0.45 or up_z < 0.4)


def add_payload_box(scn: mujoco.MjvScene, torso_pos: np.ndarray, torso_mat: np.ndarray, payload_kg: float):
  if payload_kg <= 0.0 or scn.ngeom >= scn.maxgeom:
    return
  rot = torso_mat.reshape(3, 3)
  world_offset = rot @ np.array([-0.14, 0.0, 0.10], dtype=np.float64)
  s = 0.65 + 0.35 * (payload_kg / 12.0)
  g = scn.geoms[scn.ngeom]
  mujoco.mjv_initGeom(
      g,
      mujoco.mjtGeom.mjGEOM_BOX,
      np.array([0.085 * s, 0.14, 0.14 * s], dtype=np.float64),
      torso_pos + world_offset,
      torso_mat.astype(np.float64),
      np.array([0.96, 0.56, 0.08, 0.96], dtype=np.float32),
  )
  scn.ngeom += 1


def add_push_arrow(scn: mujoco.MjvScene, torso_pos: np.ndarray, direction: np.ndarray):
  if scn.ngeom >= scn.maxgeom:
    return
  n = direction / (np.linalg.norm(direction) + 1e-8)
  g = scn.geoms[scn.ngeom]
  mujoco.mjv_initGeom(
      g,
      mujoco.mjtGeom.mjGEOM_ARROW,
      np.zeros(3),
      np.zeros(3),
      np.zeros(9),
      np.array([0.95, 0.22, 0.22, 0.95], dtype=np.float32),
  )
  mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.036, torso_pos - n * 0.85, torso_pos - n * 0.20)
  scn.ngeom += 1


def slope_rot_y(deg: float) -> np.ndarray:
  rad = math.radians(deg)
  c, s = math.cos(rad), math.sin(rad)
  return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def scale_hfield_visual(scn: mujoco.MjvScene, z_scale: float):
  """Scale the rendered hfield Z-axis in-place without re-uploading 500k GPU triangles."""
  for i in range(scn.ngeom):
    g = scn.geoms[i]
    if g.type == mujoco.mjtGeom.mjGEOM_HFIELD:
      mat = g.mat.reshape(3, 3).copy()
      mat[:, 2] *= max(float(z_scale), 1e-4)
      g.mat[:] = mat.reshape(g.mat.shape)


def tilt_scene(scn: mujoco.MjvScene, pivot: np.ndarray, deg: float):
  if deg == 0.0:
    return
  rot = slope_rot_y(deg)
  for i in range(scn.ngeom):
    g = scn.geoms[i]
    g.pos[:] = pivot + rot @ (g.pos - pivot)
    g.mat[:] = (rot @ g.mat.reshape(3, 3)).reshape(g.mat.shape)



class HudPanel:
  """Interactive on-screen HUD with consistent grid spacing, sliders, and buttons."""

  # Visual metrics for MuJoCo's mjFONT_NORMAL bitmap font:
  # mjr_text anchors at the bottom of the glyph cell (~3 px below baseline, ~13 px below cap-top).
  CAP_H = 10.0
  DESC_PAD = 3.0

  def __init__(self, sim: Sim, state: dict, trigger_push, print_status):
    self.sim = sim
    self.state = state
    self.trigger_push = trigger_push
    self.print_status = print_status
    self.active_slider = None

    # Single source of truth for all margins, gaps, and section heights
    self.x, self.y = 16, 16
    self.pad = 14
    self.iw = 240
    self.w = self.iw + 2 * self.pad  # 268 px
    ix = self.x + self.pad
    gap = 6
    bw = (self.iw - gap) // 2  # 117 px (117 + 6 + 117 = 240 exact)

    # Top margin: exact `self.pad` px above Unitree G1 RL cap-top
    cy = self.y + self.pad
    self.header_y = cy
    self.status_y = cy + 18  # 10 px title + 8 px gap
    cy = self.status_y + int(self.CAP_H)  # exact visible bottom of header

    self.dividers = []

    def add_divider():
      nonlocal cy
      cy += 10
      self.dividers.append(cy)
      cy += 11  # 1 px line + 10 px gap below

    add_divider()
    # Exact 10 px above DEMO PRESETS cap-top and 10 px below the preset buttons
    self.presets_label_y = cy
    cy += int(self.CAP_H) + 8
    self.presets = [
        {"id": "push", "label": "Push walk", "rect": (ix, cy, bw, 26)},
        {"id": "slope", "label": "9 deg slope", "rect": (ix + bw + gap, cy, bw, 26)},
        {"id": "payload", "label": "+12 kg load", "rect": (ix, cy + 26 + gap, bw, 26)},
        {"id": "sprint", "label": "Sprint + yaw", "rect": (ix + bw + gap, cy + 26 + gap, bw, 26)},
    ]
    cy += 26 * 2 + gap

    add_divider()
    self.sliders = []
    cmd_specs = [
        ("vx", "Forward", "m/s", -0.5, 1.0, 0.05),
        ("vy", "Lateral", "m/s", -0.5, 0.5, 0.05),
        ("wz", "Yaw", "rad/s", -1.0, 1.0, 0.05),
    ]
    for i, (sid, label, unit, lo, hi, step) in enumerate(cmd_specs):
      self.sliders.append({
          "id": sid, "label": label, "unit": unit, "lo": lo, "hi": hi, "step": step,
          "y": cy, "track": (ix, cy + 20, self.iw, 2),
      })
      # Thumb spans [cy + 15, cy + 27]; leave 10 px between rows and 0 extra before add_divider()
      cy += 37 if i < len(cmd_specs) - 1 else 27

    add_divider()
    env_specs = [
        ("slope", "Ground slope", "deg", -9.0, 9.0, 1.0),
        ("payload", "Torso payload", "kg", 0.0, 12.0, 1.0),
    ]
    if sim._hfield_id >= 0:
      max_r = max(0.20, round(float(sim.rough_amp_target), 2))
      env_specs.append(("rough", "Terrain rough", "m", 0.0, max_r, 0.01))
    for i, (sid, label, unit, lo, hi, step) in enumerate(env_specs):
      self.sliders.append({
          "id": sid, "label": label, "unit": unit, "lo": lo, "hi": hi, "step": step,
          "y": cy, "track": (ix, cy + 20, self.iw, 2),
      })
      cy += 37 if i < len(env_specs) - 1 else 27

    add_divider()
    self.buttons = [
        {"id": "push_btn", "label": "Push [P]", "rect": (ix, cy, self.iw, 28)},
        {"id": "stop_btn", "label": "Stop [Space]", "rect": (ix, cy + 28 + gap, bw, 28)},
        {"id": "reset_btn", "label": "Reset [R]", "rect": (ix + bw + gap, cy + 28 + gap, bw, 28)},
    ]
    cy += 28 * 2 + gap

    add_divider()
    # Bottom margin: exact `self.pad` px below footer baseline (matches top margin)
    self.footer_y = cy
    cy += int(self.CAP_H) + self.pad
    self.h = cy - self.y

  def _in_rect(self, mx, my, rect, pad=0):
    rx, ry, rw, rh = rect
    return (rx - pad) <= mx <= (rx + rw + pad) and (ry - pad) <= my <= (ry + rh + pad)

  def _get_val(self, sid):
    if sid == "vx": return float(self.sim.command[0])
    if sid == "vy": return float(self.sim.command[1])
    if sid == "wz": return float(self.sim.command[2])
    if sid == "slope": return float(self.sim.slope_deg)
    if sid == "rough": return float(self.sim.rough_amp_target)
    return float(self.sim.payload_kg)

  def _set_val(self, sid, val):
    if sid == "vx": self.sim.command[0] = val
    elif sid == "vy": self.sim.command[1] = val
    elif sid == "wz": self.sim.command[2] = val
    elif sid == "slope": self.sim.set_slope(val)
    elif sid == "payload": self.sim.set_payload(val)
    elif sid == "rough": self.sim.set_rough_amp(val)
    self.state["preset"] = "Custom"

  def _is_preset_active(self, pid):
    s = self.sim
    if pid == "slope": return abs(s.slope_deg) >= 9.0 and s.payload_kg == 0.0
    if pid == "payload": return s.payload_kg >= 12.0 and s.slope_deg == 0.0
    if pid == "sprint": return s.command[0] >= 0.95 and abs(s.command[2]) >= 0.2 and s.slope_deg == 0.0 and s.payload_kg == 0.0
    return s.slope_deg == 0.0 and s.payload_kg == 0.0 and abs(s.command[0] - 0.6) < 0.06 and abs(s.command[2]) < 0.05

  def _update_slider(self, s, mx):
    tx, _, tw, _ = s["track"]
    frac = float(np.clip((mx - tx) / max(1.0, tw), 0.0, 1.0))
    raw = s["lo"] + frac * (s["hi"] - s["lo"])
    snapped = round(raw / s["step"]) * s["step"]
    self._set_val(s["id"], round(float(np.clip(snapped, s["lo"], s["hi"])), 2))

  def contains(self, mx, my):
    return self.state["show_hud"] and self._in_rect(mx, my, (self.x, self.y, self.w, self.h))

  def on_press(self, mx, my):
    if not self.contains(mx, my):
      return False
    for s in self.sliders:
      tx, ty, tw, th = s["track"]
      if self._in_rect(mx, my, (tx, ty - 8, tw, th + 16), pad=4):
        self.active_slider = s
        self._update_slider(s, mx)
        self.print_status()
        return True
    for b in self.presets:
      if self._in_rect(mx, my, b["rect"]):
        pid = b["id"]
        if pid == "push":
          self.sim.command[:] = (0.6, 0.0, 0.0)
          self.sim.set_slope(0.0)
          self.sim.set_payload(0.0)
          self.state["preset"] = "Push walk"
          self.trigger_push()
        elif pid == "slope":
          self.sim.command[:] = (0.6, 0.0, 0.0)
          self.sim.set_slope(0.0 if self.sim.slope_deg >= 9.0 else 9.0)
          self.sim.set_payload(0.0)
          self.state["preset"] = "9 deg slope" if self.sim.slope_deg >= 9.0 else "Custom"
        elif pid == "payload":
          self.sim.command[:] = (0.6, 0.0, 0.0)
          self.sim.set_slope(0.0)
          self.sim.set_payload(0.0 if self.sim.payload_kg >= 12.0 else 12.0)
          self.state["preset"] = "+12 kg load" if self.sim.payload_kg >= 12.0 else "Custom"
        elif pid == "sprint":
          self.sim.command[:] = (1.0, 0.0, 0.4)
          self.sim.set_slope(0.0)
          self.sim.set_payload(0.0)
          self.state["preset"] = "Sprint + yaw"
        self.print_status()
        return True
    for b in self.buttons:
      if self._in_rect(mx, my, b["rect"]):
        bid = b["id"]
        if bid == "push_btn":
          self.trigger_push()
        elif bid == "stop_btn":
          self.sim.command[:] = 0.0
          self.state["preset"] = "Stopped"
        elif bid == "reset_btn":
          self.state["reset"] = True
        self.print_status()
        return True
    return True

  def on_drag(self, mx):
    if self.active_slider is not None:
      self._update_slider(self.active_slider, mx)
      return True
    return False

  def on_release(self):
    if self.active_slider is not None:
      self.active_slider = None
      self.print_status()
      return True
    return False

  def render(self, con, win_w, win_h, fb_w, fb_h):
    if not self.state["show_hud"] or win_w <= 0 or win_h <= 0:
      return
    sx = fb_w / float(win_w)
    sy = fb_h / float(win_h)

    def rect(x, y, w, h, rgba):
      fx1 = int(round(x * sx))
      fx2 = int(round((x + w) * sx))
      fy1 = fb_h - int(round((y + h) * sy))
      fy2 = fb_h - int(round(y * sy))
      mujoco.mjr_rectangle(mujoco.MjrRect(fx1, fy1, max(1, fx2 - fx1), max(1, fy2 - fy1)), *rgba)

    def border(x, y, w, h, rgba):
      # Inset vertical edges by 1 px so corners never double-blend alpha
      rect(x, y, w, 1, rgba)
      rect(x, y + h - 1, w, 1, rgba)
      rect(x, y + 1, 1, max(0, h - 2), rgba)
      rect(x + w - 1, y + 1, 1, max(0, h - 2), rgba)

    def text_w(txt):
      w = 0.0
      for ch in txt:
        if ch in " .:|il!/[]-":
          w += 5.0
        elif ch in "mwMWGOQ":
          w += 9.2
        else:
          w += 7.4
      return w

    texts = []

    def text_top(x, cap_top_y, txt, rgb=(0.93, 0.93, 0.93)):
      cell_bottom_y = cap_top_y + self.CAP_H + self.DESC_PAD
      texts.append((x / float(win_w), 1.0 - (cell_bottom_y / float(win_h)), txt, rgb))

    def text_right(right_x, cap_top_y, txt, rgb=(0.93, 0.93, 0.93)):
      text_top(right_x - text_w(txt), cap_top_y, txt, rgb)

    def text_center(bx, by, bw, bh, txt, rgb=(0.93, 0.93, 0.93)):
      tx = bx + max(6.0, (bw - text_w(txt)) * 0.5)
      cap_top_y = by + (bh - self.CAP_H) * 0.5
      text_top(tx, cap_top_y, txt, rgb)

    ix = self.x + self.pad
    iw = self.iw
    hairline = (0.93, 0.93, 0.93, 0.14)
    raised = (0.14, 0.14, 0.15, 0.96)
    muted = (0.58, 0.58, 0.62)

    # Panel background & crisp 1 px border
    rect(self.x, self.y, self.w, self.h, (0.078, 0.078, 0.082, 0.94))
    border(self.x, self.y, self.w, self.h, hairline)

    # Header
    text_top(ix, self.header_y, "Unitree G1 RL", (0.95, 0.95, 0.96))
    text_right(ix + iw, self.header_y, "v1.0.2", muted)
    rect(ix, self.status_y + 2, 6, 6, (0.30, 0.76, 0.54, 1.0))
    text_top(ix + 12, self.status_y, "Running - 50 Hz ONNX", (0.68, 0.68, 0.72))

    # Dividers
    for dy in self.dividers:
      rect(ix, dy, iw, 1, hairline)

    # Demo presets
    text_top(ix, self.presets_label_y, "DEMO PRESETS", muted)
    for b in self.presets:
      bx, by, bw, bh = b["rect"]
      active = self._is_preset_active(b["id"])
      fill = (0.96, 0.62, 0.04, 0.20) if active else raised
      bdr = (0.96, 0.62, 0.04, 0.92) if active else hairline
      rect(bx, by, bw, bh, fill)
      border(bx, by, bw, bh, bdr)
      text_center(bx, by, bw, bh, b["label"], (0.96, 0.96, 0.98) if active else (0.76, 0.76, 0.80))

    # Sliders
    for s in self.sliders:
      val = self._get_val(s["id"])
      if s["id"] == "slope":
        vstr = f"{int(round(val)):+d} deg" if round(val) != 0 else "0 deg"
      elif s["id"] == "payload":
        vstr = f"{int(round(val))} kg"
      elif s["id"] == "rough":
        vstr = f"{val:.2f} m"
      else:
        vstr = f"{val:+.2f} {s['unit']}"
      text_top(ix, s["y"], s["label"], (0.70, 0.70, 0.74))
      text_right(ix + iw, s["y"], vstr, (0.95, 0.95, 0.96))

      tx, ty, tw, th = s["track"]
      rect(tx, ty, tw, th, (0.20, 0.20, 0.22, 1.0))
      frac = (val - s["lo"]) / (s["hi"] - s["lo"])
      zero_frac = (0.0 - s["lo"]) / (s["hi"] - s["lo"]) if s["lo"] < 0.0 else 0.0
      f0, f1 = min(frac, zero_frac), max(frac, zero_frac)
      if f1 > f0:
        fill_col = (0.96, 0.62, 0.04, 0.90) if s["id"] in ("slope", "payload", "rough") else (0.30, 0.76, 0.54, 0.85)
        rect(tx + tw * f0, ty, tw * (f1 - f0), th, fill_col)
      thumb_x = tx + tw * frac - 4
      rect(thumb_x, ty - 5, 8, 12, (0.94, 0.94, 0.96, 1.0))
      border(thumb_x, ty - 5, 8, 12, (0.08, 0.08, 0.09, 1.0))

    # Action buttons
    for b in self.buttons:
      bx, by, bw, bh = b["rect"]
      rect(bx, by, bw, bh, raised)
      border(bx, by, bw, bh, hairline)
      text_center(bx, by, bw, bh, b["label"], (0.94, 0.94, 0.96))

    # Footer hint
    text_top(ix, self.footer_y, "Click: 3D push | H/Tab: hide", muted)

    # Reset MuJoCo GL viewport to full framebuffer before drawing all queued text
    mujoco.mjr_rectangle(mujoco.MjrRect(0, 0, fb_w, fb_h), 0.0, 0.0, 0.0, 0.0)
    for nx, ny, txt, rgb in texts:
      mujoco.mjr_text(mujoco.mjtFont.mjFONT_NORMAL, txt, con, nx, ny, *rgb)

def run_interactive_viewer(sim: Sim):
  import glfw  # noqa: PLC0415

  if not glfw.init():
    raise RuntimeError("Could not initialize GLFW")

  win = glfw.create_window(1280, 720, "Unitree G1 RL — Interactive MuJoCo Viewer", None, None)
  if not win:
    glfw.terminate()
    raise RuntimeError("Could not create GLFW window")

  glfw.make_context_current(win)
  glfw.swap_interval(1)

  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.lookat[:] = [sim.d.qpos[0], sim.d.qpos[1], 0.75]
  cam.distance = 3.0
  cam.azimuth = 135.0
  cam.elevation = -14.0

  opt = mujoco.MjvOption()
  pert = mujoco.MjvPerturb()
  scn = mujoco.MjvScene(sim.m, maxgeom=2000)
  if sim._hfield_id >= 0:
    saved_z = float(sim.m.hfield_size[sim._hfield_id, 2])
    sim.m.hfield_size[sim._hfield_id, 2] = sim._hfield_vis_ref * sim._hfield_unit_max
    con = mujoco.MjrContext(sim.m, mujoco.mjtFontScale.mjFONTSCALE_100)
    sim.m.hfield_size[sim._hfield_id, 2] = saved_z
  else:
    con = mujoco.MjrContext(sim.m, mujoco.mjtFontScale.mjFONTSCALE_100)

  rng = np.random.default_rng()
  state = {
      "pending_push": None,
      "reset": False,
      "show_hud": True,
      "last_push_at": 0.0,
      "arrow_until": 0.0,
      "arrow_dir": np.array([0.0, 1.0, 0.0]),
      "preset": "Custom",
      "left_down": None,
      "left_moved": 0.0,
      "right_down": False,
      "pert_drag": None,
      "prev_xy": (0.0, 0.0),
      "prev_pelvis_xy": (float(sim.d.qpos[0]), float(sim.d.qpos[1])),
  }

  def start_perturb(mx: float, my: float, rotate: bool):
    win_w, win_h = glfw.get_window_size(win)
    if win_w <= 0 or win_h <= 0:
      return
    selpnt = np.zeros(3, dtype=np.float64)
    geomid = np.zeros(1, dtype=np.int32)
    flexid = np.zeros(1, dtype=np.int32)
    skinid = np.zeros(1, dtype=np.int32)
    body_id = mujoco.mjv_select(
        sim.m, sim.d, opt, win_w / float(win_h),
        mx / float(win_w), 1.0 - my / float(win_h),
        scn, selpnt, geomid, flexid, skinid,
    )
    if body_id > 0:
      pert.select = int(body_id)
      pert.skinselect = int(skinid[0])
      body_xmat = sim.d.xmat[body_id].reshape(3, 3)
      pert.localpos[:] = body_xmat.T @ (selpnt - sim.d.xpos[body_id])
    else:
      # Fallback to upper body (torso) if clicking near the robot
      pert.select = int(sim.torso_id)
      pert.skinselect = -1
      pert.localpos[:] = 0.0
    pert.active = int(
        mujoco.mjtPertBit.mjPERT_ROTATE if rotate else mujoco.mjtPertBit.mjPERT_TRANSLATE
    )
    mujoco.mjv_initPerturb(sim.m, sim.d, scn, pert)
    state["pert_drag"] = "rotate" if rotate else "translate"

  def stop_perturb():
    state["pert_drag"] = None
    pert.active = 0
    sim.d.xfrc_applied[:] = 0.0

  def apply_directional_push(dvec: np.ndarray):
    now = time.perf_counter()
    if now - state["last_push_at"] < 0.40:
      return
    norm = float(np.linalg.norm(dvec))
    if norm < 1e-6:
      return
    n = dvec / norm
    hard = (sim.slope_deg != 0.0 or sim.payload_kg > 0.0 or sim.command[0] > 0.8)
    mag = 0.60 if hard else 0.75
    mag_z = 0.45 if hard else 0.55
    vz = float(np.clip(n[2] * mag_z, -mag_z, mag_z))
    state["pending_push"] = np.array([n[0] * mag, n[1] * mag, vz], dtype=np.float64)
    state["arrow_dir"] = n.copy()
    state["last_push_at"] = now
    state["arrow_until"] = now + 0.65

  def trigger_random_push():
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    dz = float(rng.uniform(-0.15, 0.15))
    apply_directional_push(np.array([math.cos(theta), math.sin(theta), dz], dtype=np.float64))

  def click_push_3d(mx: float, my: float):
    win_w, win_h = glfw.get_window_size(win)
    if win_w <= 0 or win_h <= 0:
      return
    glcam = scn.camera[0]
    cam_pos = np.asarray(glcam.pos, dtype=np.float64)
    forward = np.asarray(glcam.forward, dtype=np.float64)
    up = np.asarray(glcam.up, dtype=np.float64)
    right = np.cross(forward, up)

    tan_half = math.tan(math.radians(sim.m.vis.global_.fovy) * 0.5)
    aspect = win_w / float(win_h)
    ndc_x = 2.0 * (mx / win_w) - 1.0
    ndc_y = 1.0 - 2.0 * (my / win_h)
    ray_dir = forward + right * (ndc_x * aspect * tan_half) + up * (ndc_y * tan_half)
    ray_dir /= np.linalg.norm(ray_dir) + 1e-12

    rot = slope_rot_y(sim.slope_deg)
    pivot = np.array([sim.d.qpos[0], sim.d.qpos[1], 0.0], dtype=np.float64)
    torso_pos = pivot + rot @ (sim.d.xpos[sim.torso_id] - pivot)
    denom = float(np.dot(ray_dir, forward))
    dvec = np.zeros(3, dtype=np.float64)
    if abs(denom) > 1e-6:
      t = float(np.dot(torso_pos - cam_pos, forward)) / denom
      if t > 0.0:
        hit = cam_pos + t * ray_dir
        dvec = torso_pos - hit

    if np.linalg.norm(dvec) < 0.08:
      dvec = ray_dir
    apply_directional_push(rot.T @ dvec)

  def print_status():
    slope_str = f"{sim.slope_deg:+.0f}°" if sim.slope_deg != 0 else "0°"
    print(
        f"cmd=({sim.command[0]:+.2f}, {sim.command[1]:+.2f}, {sim.command[2]:+.2f})  "
        f"slope={slope_str}  payload={sim.payload_kg:.0f}kg"
        + (f"  rough={sim.rough_amp_target:.2f}m" if sim._hfield_id >= 0 else ""),
        flush=True,
    )

  vel_keys = {
      glfw.KEY_UP: (0, 0.1, -0.5, 1.0),
      glfw.KEY_W: (0, 0.1, -0.5, 1.0),
      glfw.KEY_DOWN: (0, -0.1, -0.5, 1.0),
      glfw.KEY_S: (0, -0.1, -0.5, 1.0),
      glfw.KEY_LEFT: (2, 0.15, -1.0, 1.0),
      glfw.KEY_A: (2, 0.15, -1.0, 1.0),
      glfw.KEY_RIGHT: (2, -0.15, -1.0, 1.0),
      glfw.KEY_D: (2, -0.15, -1.0, 1.0),
      glfw.KEY_Q: (1, 0.1, -0.5, 0.5),
      glfw.KEY_COMMA: (1, 0.1, -0.5, 0.5),
      glfw.KEY_E: (1, -0.1, -0.5, 0.5),
      glfw.KEY_PERIOD: (1, -0.1, -0.5, 0.5),
  }

  def on_key(_win, key, _scancode, action, mods):
    if action == glfw.RELEASE:
      return
    if key == glfw.KEY_ESCAPE or (key == glfw.KEY_C and (mods & glfw.MOD_CONTROL)):
      glfw.set_window_should_close(win, True)
      return

    if key in vel_keys:
      i, dv, lo, hi = vel_keys[key]
      sim.command[i] = round(float(np.clip(sim.command[i] + dv, lo, hi)), 2)
      state["preset"] = "Custom"
    elif key == glfw.KEY_LEFT_BRACKET:
      sim.set_slope(round(sim.slope_deg - 1.0))
      state["preset"] = "Custom"
    elif key == glfw.KEY_RIGHT_BRACKET:
      sim.set_slope(round(sim.slope_deg + 1.0))
      state["preset"] = "Custom"
    elif key == glfw.KEY_MINUS:
      sim.set_payload(round(sim.payload_kg - 1.0))
      state["preset"] = "Custom"
    elif key == glfw.KEY_EQUAL:
      sim.set_payload(round(sim.payload_kg + 1.0))
      state["preset"] = "Custom"
    elif action == glfw.PRESS:
      if key == glfw.KEY_SPACE:
        sim.command[:] = 0.0
        state["preset"] = "Stopped"
      elif key == glfw.KEY_P:
        trigger_random_push()
      elif key == glfw.KEY_G:
        next_deg = 9.0 if sim.slope_deg == 0.0 else (-9.0 if sim.slope_deg > 0.0 else 0.0)
        sim.set_slope(next_deg)
        state["preset"] = "9° slope" if abs(next_deg) >= 9.0 else "Custom"
      elif key == glfw.KEY_B:
        next_kg = 0.0 if sim.payload_kg > 0.0 else 12.0
        sim.set_payload(next_kg)
        state["preset"] = "+12 kg load" if next_kg >= 12.0 else "Custom"
      elif key == glfw.KEY_T and sim._hfield_id >= 0:
        next_amp = 0.0 if sim.rough_amp_target > 0.0 else 0.09
        sim.set_rough_amp(next_amp)
        state["preset"] = "Jagged" if next_amp > 0.0 else "Flat"
      elif key == glfw.KEY_1:
        sim.command[:] = (0.6, 0.0, 0.0)
        sim.set_slope(0.0)
        sim.set_payload(0.0)
        state["preset"] = "1: Push walk"
        trigger_random_push()
      elif key == glfw.KEY_2:
        sim.command[:] = (0.6, 0.0, 0.0)
        sim.set_slope(0.0 if sim.slope_deg >= 9.0 else 9.0)
        sim.set_payload(0.0)
        state["preset"] = "2: 9° slope" if sim.slope_deg >= 9.0 else "Custom"
      elif key == glfw.KEY_3:
        sim.command[:] = (0.6, 0.0, 0.0)
        sim.set_slope(0.0)
        sim.set_payload(0.0 if sim.payload_kg >= 12.0 else 12.0)
        state["preset"] = "3: +12 kg load" if sim.payload_kg >= 12.0 else "Custom"
      elif key == glfw.KEY_4:
        sim.command[:] = (1.0, 0.0, 0.4)
        sim.set_slope(0.0)
        sim.set_payload(0.0)
        state["preset"] = "4: Sprint + yaw"
      elif key == glfw.KEY_R:
        state["reset"] = True
      elif key in (glfw.KEY_H, glfw.KEY_TAB):
        state["show_hud"] = not state["show_hud"]
        return
      else:
        return
    else:
      return
    print_status()

  hud = HudPanel(sim, state, trigger_random_push, print_status)

  def on_mouse_button(_win, button, action, mods):
    mx, my = glfw.get_cursor_pos(win)
    state["prev_xy"] = (mx, my)
    ctrl = bool(mods & glfw.MOD_CONTROL)
    shift = bool(mods & glfw.MOD_SHIFT)

    if action == glfw.PRESS and ctrl and button in (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT):
      if hud.contains(mx, my):
        return
      # Ctrl + left/right-drag pulls the body; Ctrl + Shift + left-drag rotates it
      start_perturb(mx, my, rotate=(button == glfw.MOUSE_BUTTON_LEFT and shift))
      state["left_down"] = None
      state["right_down"] = False
      return

    if action == glfw.RELEASE and state["pert_drag"] is not None:
      stop_perturb()
      return

    if button == glfw.MOUSE_BUTTON_LEFT:
      if action == glfw.PRESS:
        if hud.on_press(mx, my):
          state["left_down"] = None
          return
        state["left_down"] = (mx, my)
        state["left_moved"] = 0.0
      elif action == glfw.RELEASE:
        if hud.on_release():
          return
        if state["left_down"] is not None and state["left_moved"] <= 6.0:
          click_push_3d(mx, my)
        state["left_down"] = None
    elif button == glfw.MOUSE_BUTTON_RIGHT:
      state["right_down"] = (action == glfw.PRESS)

  def on_cursor_pos(_win, mx, my):
    px, py = state["prev_xy"]
    dx, dy = mx - px, my - py
    state["prev_xy"] = (mx, my)
    if hud.on_drag(mx):
      return
    _, win_h = glfw.get_window_size(win)
    scale = max(1.0, float(win_h))
    if state["pert_drag"] is not None:
      action = (
          mujoco.mjtMouse.mjMOUSE_ROTATE_V
          if state["pert_drag"] == "rotate"
          else mujoco.mjtMouse.mjMOUSE_MOVE_V
      )
      gain = 0.8 if state["pert_drag"] == "rotate" else 0.45
      mujoco.mjv_movePerturb(sim.m, sim.d, action, gain * dx / scale, gain * dy / scale, scn, pert)
      return
    if state["left_down"] is not None:
      state["left_moved"] = math.hypot(mx - state["left_down"][0], my - state["left_down"][1])
      if state["left_moved"] > 6.0:
        shift = (glfw.get_key(win, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
                 or glfw.get_key(win, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS)
        action = mujoco.mjtMouse.mjMOUSE_MOVE_V if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        mujoco.mjv_moveCamera(sim.m, action, dx / scale, dy / scale, cam)
    elif state["right_down"]:
      mujoco.mjv_moveCamera(sim.m, mujoco.mjtMouse.mjMOUSE_MOVE_V, dx / scale, dy / scale, cam)

  def on_scroll(_win, _xoff, yoff):
    mujoco.mjv_moveCamera(sim.m, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * yoff, cam)

  glfw.set_key_callback(win, on_key)
  glfw.set_mouse_button_callback(win, on_mouse_button)
  glfw.set_cursor_pos_callback(win, on_cursor_pos)
  glfw.set_scroll_callback(win, on_scroll)

  print(
      """
=== Unitree G1 RL Interactive Viewer Controls ===
Movement:
  W / Up, S / Down        Forward / backward speed (+/-0.10 m/s)
  A / Left, D / Right     Yaw turn rate (+/-0.15 rad/s)
  Q / ,   E / .           Lateral strafe (+/-0.10 m/s)
  Space                   Stop (zero velocity)

Environment & Disturbances:
  P                       Random 360° torso push + red 3D arrow
  G                       Cycle ground slope (0° -> +9° -> -9° -> 0°)
  [ / ]                   Adjust ground slope (-1° / +1°, range -9°..+9°)
  B                       Toggle +12 kg torso payload (orange backpack)
  - / =                   Adjust torso payload (-1 / +1 kg, range 0..12 kg)

Demo Presets:
  1                       Push walk (vx=0.6 + push)
  2                       9° slope (vx=0.6, toggle +9°)
  3                       +12 kg load (vx=0.6, toggle 12 kg backpack)
  4                       Sprint + yaw (vx=1.0, wz=0.4)

Mouse & Touchpad:
  Left-click              3D push toward torso from any angle
  Left-drag               Orbit camera
  Shift + Left-drag       Pan camera (touchpad) / Right-drag (mouse)
  Scroll                  Zoom camera
  Ctrl + Left-drag        Perturb: grab & pull body (red box, max 55 N)
  Ctrl + Shift + L-drag   Perturb: grab & rotate body (red box, max 11 N·m)
  HUD panel               Click presets/buttons or drag sliders directly

Viewer:
  R                       Reset robot
  H / Tab                 Toggle on-screen HUD
  Esc / Ctrl+C            Quit
=================================================
""".strip(),
      flush=True,
  )
  print_status()

  try:
    last_t = time.perf_counter()
    accum = 0.0
    while not glfw.window_should_close(win):
      now = time.perf_counter()
      accum = min(accum + (now - last_t), 0.06)
      last_t = now

      if accum >= sim.ctrl.dt:
        accum -= sim.ctrl.dt
        if state["reset"] or sim.fallen():
          stop_perturb()
          sim.reset()
          state["reset"] = False
          state["arrow_until"] = 0.0
          cam.lookat[:] = [sim.d.qpos[0], sim.d.qpos[1], 0.75]
          state["prev_pelvis_xy"] = (float(sim.d.qpos[0]), float(sim.d.qpos[1]))
        sim.d.xfrc_applied[:] = 0.0
        if pert.select > 0 and pert.active:
          mujoco.mjv_applyPerturbForce(sim.m, sim.d, pert)
          bid = pert.select
          f = sim.d.xfrc_applied[bid, :3] * np.array([0.20, 0.20, 0.06])
          fn = float(np.linalg.norm(f))
          if fn > 55.0:
            f *= 55.0 / fn
          sim.d.xfrc_applied[bid, :3] = f
          tau = sim.d.xfrc_applied[bid, 3:6] * 0.14
          tn = float(np.linalg.norm(tau))
          if tn > 11.0:
            tau *= 11.0 / tn
          sim.d.xfrc_applied[bid, 3:6] = tau
        push = state["pending_push"]
        state["pending_push"] = None
        sim.step(push)
        wx, wy = sim.wrap_xy()
        if wx != 0.0 or wy != 0.0:
          cam.lookat[0] += wx
          cam.lookat[1] += wy
          prev_px0, prev_py0 = state["prev_pelvis_xy"]
          state["prev_pelvis_xy"] = (prev_px0 + wx, prev_py0 + wy)
          if pert.select > 0 and pert.active:
            pert.refpos[0] += wx
            pert.refpos[1] += wy

      px, py = float(sim.d.qpos[0]), float(sim.d.qpos[1])
      prev_px, prev_py = state["prev_pelvis_xy"]
      dpx, dpy = px - prev_px, py - prev_py
      cam.lookat[0] += dpx
      cam.lookat[1] += dpy
      if pert.select > 0 and pert.active:
        pert.refpos[0] += dpx
        pert.refpos[1] += dpy
      state["prev_pelvis_xy"] = (px, py)

      fb_w, fb_h = glfw.get_framebuffer_size(win)
      viewport = mujoco.MjrRect(0, 0, fb_w, fb_h)
      mujoco.mjv_updateScene(sim.m, sim.d, opt, pert, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
      if sim._hfield_id >= 0:
        scale_hfield_visual(scn, sim.rough_amp / sim._hfield_vis_ref)

      torso_pos = sim.d.xpos[sim.torso_id].copy()
      torso_mat = sim.d.xmat[sim.torso_id].copy()
      add_payload_box(scn, torso_pos, torso_mat, sim.payload_kg)
      if now < state["arrow_until"]:
        add_push_arrow(scn, torso_pos, state["arrow_dir"])
      tilt_scene(scn, np.array([sim.d.qpos[0], sim.d.qpos[1], 0.0], dtype=np.float64), sim.slope_deg)

      mujoco.mjr_render(viewport, scn, con)

      win_w, win_h = glfw.get_window_size(win)
      hud.render(con, win_w, win_h, fb_w, fb_h)

      glfw.swap_buffers(win)
      glfw.poll_events()
  except KeyboardInterrupt:
    pass
  finally:
    glfw.terminate()


def main():
  here = os.path.dirname(os.path.abspath(__file__))
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--onnx", default=os.path.join(here, "policy.onnx"))
  p.add_argument("--xml", default=os.path.join(here, "unitree_g1", "scene.xml"),
                 help="MuJoCo Menagerie unitree_g1 scene.xml (or scene_mjx.xml)")
  p.add_argument("--cmd", type=float, nargs=3, default=(0.6, 0.0, 0.0), metavar=("VX", "VY", "WZ"))
  p.add_argument("--slope", type=float, default=0.0, help="Ground slope in degrees (-9 to +9)")
  p.add_argument("--payload", type=float, default=0.0, help="Added torso payload in kg (0 to 12)")
  p.add_argument("--terrain", default="flat", choices=["flat", "jagged"],
                 help="Ground surface: flat (default) or jagged rocky hfield")
  p.add_argument("--rough-amp", type=float, default=0.09, help="Jagged terrain amplitude in meters")
  p.add_argument("--terrain-seed", type=int, default=0, help="Procedural terrain seed")
  p.add_argument("--seconds", type=float, default=10.0)
  p.add_argument("--viewer", action="store_true", help="interactive viewer with mouse & keyboard controls")
  args = p.parse_args()

  xml_path = args.xml
  if args.terrain == "jagged" and os.path.basename(xml_path) == "scene.xml":
    cand = os.path.join(os.path.dirname(xml_path), "scene_rough.xml")
    if os.path.isfile(cand):
      xml_path = cand
  sim = Sim(xml_path, Controller(args.onnx), terrain=args.terrain,
            rough_amp=args.rough_amp, terrain_seed=args.terrain_seed)
  sim.command = np.asarray(args.cmd, dtype=np.float64)
  if args.slope:
    sim.set_slope(args.slope)
  if args.payload:
    sim.set_payload(args.payload)

  if not args.viewer:
    steps = int(args.seconds / sim.ctrl.dt)
    xy0 = sim.d.qpos[0:2].copy()
    wrap_acc = np.zeros(2)
    t0 = time.time()
    for t in range(steps):
      sim.step()
      wx, wy = sim.wrap_xy()
      wrap_acc[0] -= wx
      wrap_acc[1] -= wy
      if sim.fallen():
        print(f"fell after {t * sim.ctrl.dt:.2f} s")
        return 1
    dist = np.linalg.norm(sim.d.qpos[0:2] + wrap_acc - xy0)
    print(f"walked {dist:.2f} m in {args.seconds:.0f} s with command {tuple(args.cmd)} "
          f"(simulated {args.seconds / (time.time() - t0):.1f}x real time), no fall")
    return 0

  run_interactive_viewer(sim)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
