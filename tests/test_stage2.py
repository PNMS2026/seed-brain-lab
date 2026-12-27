"""Stage 2 tests: world-model rollouts, Noisy-TV resistance, block cache, and snapshot state."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from seed_brain.brain.curiosity import LearningProgressCuriosity
from seed_brain.brain.world_brain import Stage2WorldModelBrain
from seed_brain.train.stage2 import Stage2Config, run_stage2
from seed_brain.world.physics2d import (
    ENTITY_FEAT_DIM,
    NUM_ENTITY_TYPES,
    EntityType,
    Physics2DWorld,
    PhysicsWorldConfig,
)


def test_block_reveals_hidden_food_cache() -> None:
    cfg = PhysicsWorldConfig(
        num_food=0,
        num_hazards=0,
        num_obstacles=0,
        num_blocks=1,
        num_noisy_tv=0,
        block_reveals_food=True,
        block_push_threshold=0.8,
        block_cache_cooldown=10,
    )
    world = Physics2DWorld(cfg=cfg, seed=7)
    world.energy = 0.4
    b_idx = range(*world._block_slice.indices(world.total_entities))[0]
    world.pos[b_idx] = np.array([8.0, 8.0], dtype=np.float32)
    world.block_anchor[0] = np.array([8.0, 8.0], dtype=np.float32)
    world.pos[0] = np.array([8.0 - (world.radius[0] + world.radius[b_idx]) + 0.05, 8.0], dtype=np.float32)
    world.vel[0] = np.array([4.0, 0.0], dtype=np.float32)

    uncovered_total = 0
    for _ in range(15):
        _, ev = world.step(np.array([1.0, 0.0], dtype=np.float32))
        uncovered_total += int(ev["uncovered_cache"])
    assert uncovered_total >= 1


def test_curiosity_rejects_noisy_tv_and_rewards_learnable_progress() -> None:
    curiosity = LearningProgressCuriosity(seed=9)
    rng = np.random.default_rng(9)

    ent_block = np.zeros((1, 2, ENTITY_FEAT_DIM), dtype=np.float32)
    ent_block[0, 0, int(EntityType.BLOCK)] = 1.0
    ent_block[0, 0, NUM_ENTITY_TYPES + 0] = 0.1  # close
    ent_block[0, 0, NUM_ENTITY_TYPES + 4] = 0.39
    ent_block[0, 1, int(EntityType.NOISY_TV)] = 1.0
    ent_block[0, 1, NUM_ENTITY_TYPES + 0] = 0.1  # equally close
    ent_block[0, 1, NUM_ENTITY_TYPES + 4] = 0.325
    mask = np.array([[True, True]], dtype=bool)
    valid = np.array([[True, True]], dtype=bool)

    lp_block_vals: list[float] = []
    lp_noisy_vals: list[float] = []

    for step in range(80):
        # Block error improves steadily from 0.40 down to 0.02; Noisy TV fluctuates randomly.
        block_err = max(0.02, 0.40 * (0.94**step))
        noisy_err = float(rng.uniform(0.05, 0.70))
        ent_block[0, 1, NUM_ENTITY_TYPES + 5] = float(rng.uniform(-1.0, 1.0))
        errs = np.array([[block_err, noisy_err]], dtype=np.float32)
        _, tel = curiosity.step_and_score(ent_block, mask, errs, valid)
        if step >= 15:
            lp_block_vals.append(tel[f"lp_type_{int(EntityType.BLOCK)}"])
            lp_noisy_vals.append(tel[f"lp_type_{int(EntityType.NOISY_TV)}"])

    assert float(np.mean(lp_block_vals)) > float(np.mean(lp_noisy_vals)) * 2.0 + 1e-4

    # Serialization round-trip check.
    state = curiosity.export_state()
    restored = LearningProgressCuriosity(seed=99)
    restored.load_state(state)
    assert np.allclose(curiosity.compute_cluster_lp(), restored.compute_cluster_lp())


def test_stage2_imagination_and_short_run(tmp_path: Path) -> None:
    brain = Stage2WorldModelBrain(d_model=64, latent_dim=64, num_heads=4, num_layers=1, wm_hidden=64)
    params = sum(p.numel() for p in Stage2WorldModelBrain().parameters())
    assert 1_000_000 <= params <= 5_000_000

    self_s = torch.randn(2, 7)
    ent = torch.randn(2, 6, ENTITY_FEAT_DIM)
    mask = torch.ones(2, 6, dtype=torch.bool)
    gate = torch.tensor([0.0, 1.0])
    act, pre, lp, val, lat = brain.act_with_imagination(
        self_s, ent, mask, play_gate=gate, horizon=4, num_candidates=4, use_imagination=True
    )
    assert act.shape == (2, 2)
    assert torch.isfinite(act).all() and torch.isfinite(lp).all()

    cfg = Stage2Config(
        run_name="pytest_stage2",
        seed=5,
        device="auto",
        num_envs=4,
        total_env_steps=1024,
        rollout_steps=32,
        sleep_every_cycles=2,
        sleep_steps=2,
        sleep_batch_size=32,
        fast_buffer_capacity=256,
        d_model=64,
        latent_dim=64,
        num_heads=4,
        num_layers=1,
        wm_hidden=64,
        ppo_epochs=2,
        minibatch_size=64,
        imagination_warmup_cycles=1,
        run_reactive_baseline_comparison=False,
        snapshot_dir=str(tmp_path / "stage2_out"),
    )
    metrics = run_stage2(cfg)
    assert metrics["snapshot_max_abs_diff"] <= 1e-6
    assert (tmp_path / "stage2_out" / "stage2_world_brain.pt").is_file()
    assert (tmp_path / "stage2_out" / "metrics.json").is_file()


def test_rollout_hazard_override_triggers_when_alternative_is_safer(monkeypatch) -> None:
    brain = Stage2WorldModelBrain(d_model=64, latent_dim=64, num_heads=4, num_layers=1, wm_hidden=64)

    def fake_rollouts(latent, candidate_actions, **kwargs):
        bsz, num_cand, _ = candidate_actions.shape
        scores = torch.zeros((bsz, num_cand), device=latent.device)
        peak_haz = torch.full((bsz, num_cand), 0.50, device=latent.device)
        lp_scores = torch.zeros((bsz, num_cand), device=latent.device)
        # Candidate 2 (reverse probe) drops hazard risk cleanly and avoids hazard penalty.
        peak_haz[:, 2] = 0.02
        scores[:, 2] = 0.10
        return scores.argmax(dim=-1), scores, peak_haz, lp_scores

    monkeypatch.setattr(brain.world_model, "imagine_rollouts", fake_rollouts)
    self_s = torch.randn(3, 7)
    ent = torch.randn(3, 6, ENTITY_FEAT_DIM)
    mask = torch.ones(3, 6, dtype=torch.bool)
    gate = torch.zeros(3)
    brain.act_with_imagination(
        self_s,
        ent,
        mask,
        play_gate=gate,
        horizon=4,
        num_candidates=6,
        use_imagination=True,
        hazard_trigger_prob=0.10,
        hazard_min_drop=0.03,
    )
    assert brain.last_hazard_overrides == 3
