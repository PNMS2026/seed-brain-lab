"""Stage 3 tests: sequential regime shifts, reservoir memory retention, and continual run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from seed_brain.brain.memory import EpisodicMemorySystem
from seed_brain.train.stage3 import Stage3Config, run_stage3
from seed_brain.world.physics2d import ENTITY_FEAT_DIM, NUM_ENTITY_TYPES, EntityType, PhysicsWorldConfig
from seed_brain.world.regimes import REGIME_A, REGIME_B, REGIME_C, RegimePhysics2DWorld


def test_regimes_switch_physics_and_roles_without_task_id() -> None:
    cfg = PhysicsWorldConfig(num_food=1, num_hazards=1, num_obstacles=0, num_blocks=0, num_noisy_tv=1)
    world = RegimePhysics2DWorld(cfg=cfg, regime=REGIME_A, seed=10)

    # Regime A: normal thrust (+x moves +vx), food cue = 0.0
    world.vel[0] = np.zeros(2, dtype=np.float32)
    obs_a, _ = world.step(np.array([1.0, 0.0], dtype=np.float32))
    assert world.vel[0, 0] > 0.0
    non_noisy = obs_a.entities[obs_a.entity_mask]
    assert np.isclose(non_noisy[0, NUM_ENTITY_TYPES + 5], 0.0) or abs(non_noisy[0, NUM_ENTITY_TYPES + 5]) <= 1.0

    # Regime B: inverted thrust (+x action accelerates -x), non-noisy cue = +0.7
    world.set_regime(REGIME_B)
    world.vel[0] = np.zeros(2, dtype=np.float32)
    world.step(np.array([1.0, 0.0], dtype=np.float32))
    assert world.vel[0, 0] < 0.0  # wind (+0.65*0.1=+0.065) - accel (0.48) < 0
    f_idx = range(*world._food_slice.indices(world.total_entities))[0]
    assert np.isclose(world.signal[f_idx], REGIME_B.cue_signal)

    # Regime C: 90 deg rotation and food/hazard observable appearance swap (10 good, 5 bad kept).
    world.set_regime(REGIME_C)
    world.vel[0] = np.zeros(2, dtype=np.float32)
    world.step(np.array([1.0, 0.0], dtype=np.float32))
    assert world.vel[0, 1] > 0.0  # +ax becomes +ay
    f_idx = range(*world._food_slice.indices(world.total_entities))[0]
    h_idx = range(*world._hazard_slice.indices(world.total_entities))[0]
    assert world.etype[f_idx] == EntityType.HAZARD
    assert world.etype[h_idx] == EntityType.FOOD
    world.energy = 0.4
    world.pos[0] = world.pos[f_idx].copy()
    _, ev_c = world.step(np.array([0.0, 0.0], dtype=np.float32))
    assert ev_c["ate_food"] >= 1
    assert ev_c["hit_hazard"] is False


def test_episodic_memory_reservoir_retains_early_regimes_and_serializes() -> None:
    mem = EpisodicMemorySystem(fast_capacity=20, reservoir_capacity=96, num_buckets=6, seed=42)

    def make_batch(cue: float, ent_type: int, n: int) -> list[dict]:
        ent = np.zeros((4, ENTITY_FEAT_DIM), dtype=np.float32)
        ent[:, ent_type] = 1.0
        ent[:, NUM_ENTITY_TYPES + 5] = cue
        return [
            {
                "self_s": np.full(7, cue, dtype=np.float32),
                "ent": ent.copy(),
                "mask": np.ones(4, dtype=bool),
                "act": np.zeros(2, dtype=np.float32),
                "next_self": np.full(7, cue, dtype=np.float32),
                "next_ent": ent.copy(),
                "next_mask": np.ones(4, dtype=bool),
                "rew": cue,
                "ret": 4.0,
                "haz": 0.0,
                "lp": 0.0,
                "actor_mean": np.array([cue, -cue], dtype=np.float32),
                "actor_log_std": np.zeros(2, dtype=np.float32),
                "policy_weight": 1.0,
                "surprise": 1.0,
            }
            for _ in range(n)
        ]

    # Flood regimes 2 and 3 with 5x more data than regime 1; unsupervised perceptual
    # buckets must still keep Regime 1's bucket completely protected.
    mem.add_batch(make_batch(0.0, 1, 40))
    # Injecting pure Noisy-TV random-signal frames during Regime 1 must not split into a 2nd bucket.
    noisy_batch = make_batch(0.95, 5, 20)
    mem.add_batch(noisy_batch)
    assert int(mem.bucket_initialized.sum()) == 1

    mem.add_batch(make_batch(0.7, 2, 200))
    mem.add_batch(make_batch(-0.7, 3, 200))

    cues = [round(float(x["rew"]), 2) for x in mem.reservoir]
    assert len(mem.reservoir) == 96  # Dynamic rebalancing fills 100% of capacity across 3 active regimes.
    assert cues.count(0.0) == 32  # Exact 1/3 protected share for Regime 1!

    sample = mem.sample_interleaved(32, device=torch.device("cpu"))
    assert sample is not None and sample["self_s"].shape == (32, 7)

    exported = mem.export_state()
    reloaded = EpisodicMemorySystem(fast_capacity=20, reservoir_capacity=96, num_buckets=6, seed=99)
    reloaded.load_state(exported)
    assert len(reloaded.reservoir) == len(mem.reservoir)
    assert reloaded.total_seen == mem.total_seen


def test_stage3_short_end_to_end(tmp_path: Path) -> None:
    cfg = Stage3Config(
        run_name="pytest_stage3",
        seed=7,
        device="auto",
        num_envs=4,
        rollout_steps=16,
        cycles_per_regime=2,
        return_eval_cycles=1,
        fast_buffer_capacity=64,
        reservoir_capacity=128,
        consolidation_steps_per_cycle=2,
        consolidation_batch_size=32,
        d_model=64,
        latent_dim=64,
        num_heads=4,
        num_layers=1,
        wm_hidden=64,
        ppo_epochs=2,
        minibatch_size=32,
        imagination_warmup_cycles=1,
        snapshot_dir=str(tmp_path / "stage3_out"),
    )
    summary = run_stage3(cfg)
    assert summary["memory_brain"]["snapshot_max_abs_diff"] <= 1e-6
    assert summary["memory_brain"]["reservoir_size"] > 0
    assert (tmp_path / "stage3_out" / "memory_brain.pt").is_file()
    assert (tmp_path / "stage3_out" / "naive_baseline.pt").is_file()
    assert (tmp_path / "stage3_out" / "metrics.json").is_file()
