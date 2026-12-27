"""Stage 1 tests covering Physics2DWorld, EntityEncoder, HomeostaticDrives, and Wake/Sleep loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from seed_brain.brain.baseline_agent import Stage1BaselineBrain
from seed_brain.brain.drives import HomeostaticDrives
from seed_brain.brain.entities import ObjectCentricEncoder
from seed_brain.train.stage1 import Stage1Config, run_stage1
from seed_brain.world.physics2d import (
    ENTITY_FEAT_DIM,
    SELF_STATE_DIM,
    EntityType,
    Physics2DWorld,
    PhysicsWorldConfig,
    benchmark_world,
)


def test_physics2d_speed_and_block_noisy_tv() -> None:
    sps = benchmark_world(steps=2000, seed=11)
    assert sps >= 1000.0

    world = Physics2DWorld(PhysicsWorldConfig(num_blocks=1, num_noisy_tv=1), seed=11)
    noisy_idx = range(*world._noisy_slice.indices(world.total_entities))[0]
    sig1 = float(world.signal[noisy_idx])
    world.step(np.array([0.5, -0.3], dtype=np.float32))
    sig2 = float(world.signal[noisy_idx])
    assert sig1 != sig2  # Noisy TV continually fluctuates regardless of action.

    # Place SELF right next to pushable block and push +x; block position must increase.
    block_idx = range(*world._block_slice.indices(world.total_entities))[0]
    world.pos[block_idx] = np.array([10.0, 10.0], dtype=np.float32)
    world.vel[block_idx] = np.zeros(2, dtype=np.float32)
    world.pos[0] = np.array([10.0 - (world.radius[0] + world.radius[block_idx]) + 0.1, 10.0], dtype=np.float32)
    world.vel[0] = np.array([2.0, 0.0], dtype=np.float32)
    old_block_x = float(world.pos[block_idx, 0])
    _, ev = world.step(np.array([1.0, 0.0], dtype=np.float32))
    assert ev["pushed_block"] is True
    assert float(world.pos[block_idx, 0]) > old_block_x


def test_entity_encoder_empty_fov_and_permutation_invariance() -> None:
    enc = ObjectCentricEncoder(d_model=64, latent_dim=64, num_heads=4, num_layers=2)
    enc.eval()

    self_s = torch.randn(2, SELF_STATE_DIM)
    ent = torch.randn(2, 6, ENTITY_FEAT_DIM)

    # All-masked (empty FOV) must produce finite outputs without NaN.
    empty_mask = torch.zeros(2, 6, dtype=torch.bool)
    with torch.no_grad():
        lat_empty, _ = enc(self_s, ent, empty_mask)
    assert torch.isfinite(lat_empty).all()

    # Permuting entity slots must yield identical latent output.
    mask = torch.tensor(
        [[True, True, True, False, False, False], [True, False, True, True, False, False]],
        dtype=torch.bool,
    )
    perm = torch.tensor([2, 0, 1, 5, 3, 4])
    with torch.no_grad():
        lat1, _ = enc(self_s, ent, mask)
        lat2, _ = enc(self_s, ent[:, perm], mask[:, perm])
    assert torch.allclose(lat1, lat2, atol=1e-5)


def test_homeostatic_drives_survival_vs_safe_mode() -> None:
    drives = HomeostaticDrives()
    urg_low, play_low, mode_low = drives.evaluate_state(energy=0.20, health=0.90)
    urg_safe, play_safe, mode_safe = drives.evaluate_state(energy=0.85, health=0.95)
    assert mode_low == "SURVIVAL"
    assert urg_low > 0.5 and play_low < 0.5
    assert mode_safe == "SAFE_EXPLORE"
    assert urg_safe == 0.0 and play_safe == 1.0


def test_stage1_baseline_param_count_and_short_life_loop(tmp_path: Path) -> None:
    brain = Stage1BaselineBrain(d_model=192, latent_dim=192, num_heads=4, num_layers=2)
    params = sum(p.numel() for p in brain.parameters())
    assert 1_000_000 <= params <= 5_000_000

    cfg = Stage1Config(
        run_name="pytest_stage1",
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
        ppo_epochs=2,
        minibatch_size=64,
        random_eval_steps=500,
        snapshot_dir=str(tmp_path / "stage1_out"),
    )
    metrics = run_stage1(cfg)
    assert metrics["snapshot_max_abs_diff"] <= 1e-6
    assert metrics["fast_buffer_entries"] > 0
    assert (tmp_path / "stage1_out" / "stage1_baseline.pt").is_file()
    assert (tmp_path / "stage1_out" / "metrics.json").is_file()
