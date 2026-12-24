"""Step 4 tests: warm-start v1.0.2 into rough env (293-dim critic), terrain curriculum, and checkpointing."""

from __future__ import annotations

import os

import jax
import numpy as np
import pytest

from conftest import RUNTIME
from g1_rl import checkpoint, ppo, trainer
from g1_rl.config import PPOConfig, rough_env_config
from g1_rl.env import G1Env

V102_POLICY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "pretrained", "g1_walk_v102", "policy_final.npz")


def test_warm_start_v102_loads_into_rough_critic():
  assert os.path.isfile(V102_POLICY), f"missing {V102_POLICY}"
  env = G1Env(rough_env_config())
  cfg = PPOConfig(
      num_envs=4, unroll_length=8, total_env_steps=64,
      num_epochs=1, num_minibatches=2,
      dr_level_start=1.0, terrain_curriculum=True, terrain_level_start=0.0,
      critic_warmup_iters=40, warm_start_std=0.30, warm_start_lr=1e-4,
  )
  template = ppo.init_train_state(jax.random.PRNGKey(0), env.obs_size,
                                  env.priv_obs_size, env.action_size, cfg)
  ts = trainer.warm_start(template, V102_POLICY, cfg)
  assert env.obs_size == 500
  assert env.priv_obs_size == 293
  assert ts.params["policy"]["net"][0]["w"].shape == (500, 512)
  assert ts.params["value"]["net"][0]["w"].shape == (293, 512)
  assert float(ts.terrain_level) == pytest.approx(0.0)
  assert float(ts.dr_level) == pytest.approx(1.0)
  with np.load(V102_POLICY) as z:
    np.testing.assert_allclose(np.asarray(ts.params["policy"]["net"][0]["w"]), z["layer0.w"])
    np.testing.assert_allclose(np.asarray(ts.obs_stats.mean), z["obs_mean"])


def test_rough_train_smoke_and_checkpoint_roundtrip(tmp_path):
  env_cfg = rough_env_config()
  cfg = PPOConfig(
      num_envs=4, unroll_length=8, total_env_steps=64,
      num_epochs=1, num_minibatches=2,
      dr_level_start=1.0, terrain_curriculum=True, terrain_level_start=0.0,
      terrain_level_step=0.05, critic_warmup_iters=1,
      warm_start_std=0.30, warm_start_lr=1e-4,
      log_every=1, ckpt_every=1, collapse_check_iter=0,
  )
  run_dir = str(tmp_path / "rough_smoke")
  summary = trainer.train(cfg, run_dir, RUNTIME, env_cfg=env_cfg,
                          video=False, stop_after=2, init_policy=V102_POLICY)
  assert summary["stopped"] in ("stop_after", "finished")
  assert summary["iterations_done"] == 2
  assert "curriculum/terrain_level" in summary["final_metrics"]
  assert np.isfinite(summary["final_metrics"]["loss/value"])

  policy_path = os.path.join(run_dir, "policy_latest.npz")
  assert os.path.isfile(policy_path)
  with np.load(policy_path) as z:
    assert z["obs_mean"].shape == (500,)

  # Resume check: checkpoint loads terrain_level cleanly.
  env = G1Env(env_cfg)
  template = ppo.init_train_state(jax.random.PRNGKey(0), env.obs_size,
                                  env.priv_obs_size, env.action_size, cfg)
  ts_loaded, _, _ = checkpoint.load_checkpoint(run_dir, template)
  assert int(ts_loaded.iteration) == 2
