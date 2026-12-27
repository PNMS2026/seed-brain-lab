"""Stage 0 GPU and BrainSnapshot round-trip smoke test."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from seed_brain.brain.smoke_net import SeedSmokeBrain
from seed_brain.brain.snapshot import (
    BrainSnapshot,
    capture_rng_state,
    load_snapshot,
    restore_rng_state,
    save_snapshot,
)
from seed_brain.config import SmokeConfig, gpu_inventory, load_smoke_config, resolve_device


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_smoke(cfg: SmokeConfig) -> dict[str, Any]:
    """Run Stage 0 online update + dynamic growth + snapshot save/restore verification."""
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    gpus = gpu_inventory()

    brain = SeedSmokeBrain(
        latent_dim=cfg.latent_dim,
        hidden_dim=cfg.hidden_dim,
        num_modules=cfg.num_modules,
    ).to(device)
    optimizer = torch.optim.AdamW(brain.parameters(), lr=1e-3)

    fast_buffer: list[dict[str, Any]] = []
    losses: list[float] = []
    spawn_step = max(2, cfg.steps // 2)

    for step in range(1, cfg.steps + 1):
        if step == spawn_step:
            brain.spawn_module(module_id=f"mod_grown_{step}", created_at_step=step)
            optimizer = torch.optim.AdamW(brain.parameters(), lr=1e-3)

        x = torch.randn(16, cfg.latent_dim, device=device)
        target = torch.tanh(x * 0.75)

        pred, probs = brain(x)
        loss = F.mse_loss(pred, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        loss_val = float(loss.item())
        losses.append(loss_val)
        if step % 5 == 0 or step == spawn_step:
            fast_buffer.append(
                {
                    "step": step,
                    "surprise": loss_val,
                    "active_entropy": float(-(probs * probs.clamp_min(1e-8).log()).sum(-1).mean().item()),
                }
            )

    out_dir = Path(cfg.snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_path = out_dir / "stage0_smoke.pt"

    snapshot = BrainSnapshot(
        lifetime_id=cfg.run_name,
        step=cfg.steps,
        regime_name="stage0_smoke",
        model_state=brain.state_dict(),
        module_topology=brain.export_topology(),
        fast_buffer=fast_buffer,
        drives_state={"energy": 0.92, "curiosity_weight": 0.65},
        curiosity_state={"learning_progress": losses[0] - losses[-1]},
        rng_state=capture_rng_state(),
        metadata={
            "latent_dim": cfg.latent_dim,
            "default_hidden_dim": cfg.hidden_dim,
            "device": str(device),
        },
    )
    save_snapshot(snapshot, snap_path)

    # Restore into a completely fresh model instance and verify exact output parity.
    probe_x = torch.randn(8, cfg.latent_dim, device=device)
    brain.eval()
    with torch.no_grad():
        expected_out, _ = brain(probe_x)

    restored_snap = load_snapshot(snap_path)
    restored_brain = SeedSmokeBrain.from_topology(
        latent_dim=int(restored_snap.metadata["latent_dim"]),
        default_hidden_dim=int(restored_snap.metadata["default_hidden_dim"]),
        topology=restored_snap.module_topology,
    ).to(device)
    restored_brain.load_state_dict(restored_snap.model_state)
    restore_rng_state(restored_snap.rng_state)

    restored_brain.eval()
    with torch.no_grad():
        actual_out, _ = restored_brain(probe_x)

    max_abs_diff = float((expected_out - actual_out).abs().max().item())
    if max_abs_diff > 1e-6:
        raise AssertionError(f"Snapshot parity failed: max_abs_diff={max_abs_diff}")

    metrics: dict[str, Any] = {
        "run_name": cfg.run_name,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": len(gpus),
        "gpus": gpus,
        "steps": cfg.steps,
        "initial_modules": cfg.num_modules,
        "final_modules": len(restored_brain.experts),
        "total_params": sum(p.numel() for p in restored_brain.parameters()),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "fast_buffer_entries": len(restored_snap.fast_buffer),
        "snapshot_max_abs_diff": max_abs_diff,
        "snapshot_path": str(snap_path),
    }

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 0 Seed Brain GPU smoke test.")
    parser.add_argument("--config", type=str, default="configs/local_smoke.yaml")
    args = parser.parse_args()
    cfg = load_smoke_config(args.config)
    metrics = run_smoke(cfg)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
