"""Stage 0 tests for BrainSnapshot portability, dynamic growth, and GPU smoke run."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from seed_brain.brain.smoke_net import SeedSmokeBrain
from seed_brain.brain.snapshot import (
    BrainSnapshot,
    capture_rng_state,
    load_snapshot,
    restore_rng_state,
    save_snapshot,
)
from seed_brain.config import SmokeConfig
from seed_brain.train.smoke import run_smoke


def test_snapshot_round_trip_with_grown_module_and_rng(tmp_path: Path) -> None:
    brain = SeedSmokeBrain(latent_dim=16, hidden_dim=32, num_modules=2)
    brain.spawn_module("mod_extra", created_at_step=7)

    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    _ = random.random()
    _ = np.random.rand(3)
    _ = torch.randn(4)
    rng_before = capture_rng_state()

    expected_py = random.random()
    expected_np = np.random.rand(2)
    expected_torch = torch.randn(3)

    snap_file = tmp_path / "snap.pt"
    snap = BrainSnapshot(
        lifetime_id="unit_test",
        step=7,
        regime_name="test_regime",
        model_state=brain.state_dict(),
        module_topology=brain.export_topology(),
        fast_buffer=[{"step": 7, "surprise": 0.42}],
        drives_state={"energy": 0.8},
        rng_state=rng_before,
        metadata={"latent_dim": 16, "default_hidden_dim": 32},
    )
    save_snapshot(snap, snap_file)
    assert snap_file.with_suffix(".manifest.json").is_file()

    loaded = load_snapshot(snap_file)
    assert loaded.step == 7
    assert len(loaded.module_topology) == 3
    assert loaded.module_topology[-1]["module_id"] == "mod_extra"
    assert loaded.fast_buffer == [{"step": 7, "surprise": 0.42}]

    rebuilt = SeedSmokeBrain.from_topology(16, 32, loaded.module_topology)
    rebuilt.load_state_dict(loaded.model_state)
    x = torch.randn(4, 16)
    brain.eval()
    rebuilt.eval()
    with torch.no_grad():
        y1, _ = brain(x)
        y2, _ = rebuilt(x)
    assert torch.allclose(y1, y2, atol=1e-6)

    restore_rng_state(loaded.rng_state)
    assert random.random() == expected_py
    assert np.allclose(np.random.rand(2), expected_np)
    assert torch.equal(torch.randn(3), expected_torch)


def test_smoke_run_end_to_end(tmp_path: Path) -> None:
    cfg = SmokeConfig(
        run_name="pytest_smoke",
        seed=7,
        device="auto",
        latent_dim=32,
        hidden_dim=64,
        num_modules=2,
        steps=10,
        snapshot_dir=str(tmp_path / "out"),
    )
    metrics = run_smoke(cfg)
    assert metrics["final_modules"] == 3
    assert metrics["snapshot_max_abs_diff"] <= 1e-6
    assert (tmp_path / "out" / "stage0_smoke.pt").is_file()
    assert (tmp_path / "out" / "metrics.json").is_file()
