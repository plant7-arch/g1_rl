"""Step 5 tests: rough sim-to-sim, report rough table, standalone jagged viewer, and web rough XML."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import mujoco
import numpy as np

from g1_rl import report, sim2sim
from g1_rl.config import ASSETS_DIR, PACKAGE_ROOT, TerrainConfig
from g1_rl.policy import Policy

V102_NPZ = os.path.join(PACKAGE_ROOT, "pretrained", "g1_walk_v102", "policy_final.npz")
V102_ONNX = os.path.join(PACKAGE_ROOT, "pretrained", "g1_walk_v102", "policy.onnx")


def test_sim2sim_rough_runner_and_terrain_relative_fall():
  pi = Policy.load(V102_NPZ)
  t_cfg = TerrainConfig(enabled=True)
  xml = os.path.join(ASSETS_DIR, "scene_rough.xml")
  runner = sim2sim.MujocoRunner(xml, pi, terrain_cfg=t_cfg)

  # Spawn on high-difficulty jagged tile (2.0, 18.0) with +12 kg payload.
  runner.reset(command=(0.5, 0.0, 0.0), xy=(2.0, 18.0), payload_kg=12.0)
  gz = runner._ground_z(2.0, 18.0)
  assert runner.d.qpos[2] > gz + 0.65
  assert not runner.fallen()

  # Step 25 control steps (0.5 s) and verify finite states.
  for _ in range(25):
    runner.step()
  assert np.all(np.isfinite(runner.d.qpos))
  assert np.all(np.isfinite(runner.d.qvel))

  # Terrain-relative fall detection: pelvis 0.30 m above local ground must count as fallen.
  runner.d.qpos[2] = runner._ground_z(float(runner.d.qpos[0]), float(runner.d.qpos[1])) + 0.30
  assert runner.fallen()


def test_report_writes_rough_sim2sim_section(tmp_path):
  rough = {
      "_model": {"xml": "scene_rough.xml"},
      "jagged mild (4 cm) walk 0.5": {"survived": True, "time_alive_s": 10.0, "lin_vel_err": 0.12},
  }
  out = str(tmp_path / "eval_out")
  rep = report.write(out, {"policy": "test.npz", "iteration": 10, "env_steps": 1e6,
                           "runtime": "cpu", "obs_noise": True, "seconds": 10.0},
                     None, None, None, rough_sim2sim=rough)
  assert rep["rough_sim2sim"] == rough
  md = (tmp_path / "eval_out" / "report.md").read_text()
  assert "## Rough terrain sim-to-sim (full mesh CPU MuJoCo)" in md
  assert "jagged mild (4 cm) walk 0.5" in md
  data = json.loads((tmp_path / "eval_out" / "report.json").read_text())
  assert "rough_sim2sim" in data


def test_deploy_run_mujoco_jagged_headless():
  cmd = [
      sys.executable,
      os.path.join(PACKAGE_ROOT, "deploy", "run_mujoco.py"),
      "--onnx", V102_ONNX,
      "--xml", os.path.join(ASSETS_DIR, "scene_rough.xml"),
      "--terrain", "jagged",
      "--rough-amp", "0.05",
      "--cmd", "0.5", "0.0", "0.0",
      "--seconds", "2.0",
  ]
  res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
  assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
  assert "no fall" in res.stdout


def test_web_scene_rough_xml_loads():
  xml = os.path.join(PACKAGE_ROOT, "web", "assets", "scene_rough.xml")
  m = mujoco.MjModel.from_xml_path(xml)
  hid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_HFIELD, "terrain")
  assert hid >= 0
  assert (int(m.hfield_nrow[hid]), int(m.hfield_ncol[hid])) == (201, 201)


def test_deploy_run_mujoco_high_rough_amp_spawns_on_ground():
  import sys
  from pathlib import Path
  root = Path(__file__).resolve().parents[1]
  sys.path.insert(0, str(root / "deploy"))
  import run_mujoco as rm

  ctrl = rm.Controller(str(root / "pretrained/g1_walk_v102/policy.onnx"))
  for amp in (0.09, 0.70, 1.50):
    sim = rm.Sim(str(root / "assets/scene_rough.xml"), ctrl, terrain="jagged", rough_amp=amp)
    gz = max(sim._ground_z(dx, dy) for dx in (-0.18, 0.0, 0.18) for dy in (-0.20, 0.0, 0.20))
    rel_z = float(sim.d.qpos[2]) - gz
    assert 0.65 <= rel_z <= 0.90, f"amp={amp} spawned at rel_z={rel_z:.3f} (z={sim.d.qpos[2]:.3f}, gz={gz:.3f})"


def test_deploy_run_mujoco_live_rough_amp_slew():
  import sys
  from pathlib import Path
  root = Path(__file__).resolve().parents[1]
  sys.path.insert(0, str(root / "deploy"))
  import run_mujoco as rm

  ctrl = rm.Controller(str(root / "pretrained/g1_walk_v102/policy.onnx"))
  sim = rm.Sim(str(root / "assets/scene_rough.xml"), ctrl, terrain="flat")
  assert sim.rough_amp == 0.0
  sim.command[:] = (0.5, 0.0, 0.0)
  sim.set_rough_amp(0.08)
  # Slew smoothly over 0.6s (30 control steps at 50 Hz)
  for _ in range(30):
    sim.step()
    assert not sim.fallen()
  assert abs(sim.rough_amp - 0.08) < 1e-5
  assert sim.m.hfield_size[sim._hfield_id, 2] > 0.05
  # Verify seamless periodic wrap near border (+6.5 m -> -1.5 m with identical ground height)
  z_before = sim._ground_z(6.5, 3.2)
  sim.d.qpos[0], sim.d.qpos[1] = 6.5, 3.2
  wx, wy = sim.wrap_xy()
  assert wx == -8.0 and wy == 0.0
  assert abs(sim._ground_z(float(sim.d.qpos[0]), float(sim.d.qpos[1])) - z_before) < 1e-6
