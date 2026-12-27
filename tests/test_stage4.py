"""Stage 4 tests: novelty-driven sparse growth, pruning, three-factor plasticity, and snapshot parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from seed_brain.brain.growth import NoveltyGrowthController, SparseModularCortex
from seed_brain.brain.modular_brain import Stage4ModularBrain
from seed_brain.brain.plasticity import PlasticityConfig, ThreeFactorPlasticHead
from seed_brain.brain.snapshot import BrainSnapshot, load_snapshot, save_snapshot
from seed_brain.train.stage4 import Stage4Config, run_stage4


def test_sparse_cortex_equal_active_compute_protection_and_pruning() -> None:
    cortex = SparseModularCortex(
        latent_dim=16, expert_hidden_dim=24, initial_experts=2, top_k=2, max_experts=5
    )
    fixed = SparseModularCortex(
        latent_dim=16, expert_hidden_dim=24, initial_experts=2, top_k=2, max_experts=2
    )
    assert sum(p.numel() for p in cortex.experts[0].parameters()) == sum(
        p.numel() for p in fixed.experts[0].parameters()
    )

    x = torch.randn(4, 16)
    y, probs = cortex(x)
    assert y.shape == (4, 16) and probs.shape == (4, 2)

    # Spawn a 3rd expert at cycle 10; settled experts must become protected.
    new_id = cortex.spawn_expert(created_at_cycle=10, protect_settled=True, hint_latent=x)
    assert new_id is not None and len(cortex.experts) == 3
    assert any(m.protected for m in cortex.meta[:2])

    # Force low activation on half of the new expert's neurons -> pruning must zero them out.
    with torch.no_grad():
        cortex.experts[2].act_ema[:10] = 0.0001
        cortex.experts[2].act_ema[10:] = 2.0
        cortex.experts[2].fc2.weight[:, :10] = 0.0001
        cortex.experts[2].fc2.weight[:, 10:] = 1.0
    res = cortex.prune_pathways(current_cycle=20, min_experts=2)
    assert res["neurons_pruned"] > 0
    assert (cortex.experts[2].neuron_mask[:10] == 0.0).all()
    # Established specialist (peak_usage=0.35) must not be pruned if current usage_ema temporarily dips.
    cortex.meta[2].usage_ema = 0.001
    res2 = cortex.prune_pathways(current_cycle=30, min_experts=2)
    assert res2["experts_pruned"] == 0 and len(cortex.experts) == 3
    prot = cortex.protect_mature_experts(current_cycle=40, min_age_cycles=30, include_initial=False)
    assert prot == [new_id] and cortex.meta[2].protected is True


def test_novelty_growth_controller_spawns_on_new_regimes_and_plateaus_on_repeat() -> None:
    ctrl = NoveltyGrowthController(
        sig_dim=4, warmup_cycles=5, cooldown_cycles=4, novelty_patience=3, error_spike_ratio=1.2
    )
    sig_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sig_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    # Initial Regime A never triggers spawn (belongs to seed cortex).
    spawns_a = sum(int(ctrl.observe_cycle(c, sig_a, 0.1)[0]) for c in range(1, 15))
    assert spawns_a == 0

    # Novel Regime B triggers exactly 1 spawn after novelty_patience=3 cycles.
    spawns_b = [ctrl.observe_cycle(c, sig_b, 0.45)[0] for c in range(15, 25)]
    assert sum(int(s) for s in spawns_b) == 1

    # Repeating Regime A must produce zero spawns.
    spawns_repeat = sum(int(ctrl.observe_cycle(c, sig_a, 0.12)[0]) for c in range(25, 35))
    assert spawns_repeat == 0


def test_three_factor_plasticity_adapts_and_stays_bounded_on_traps() -> None:
    cfg = PlasticityConfig(lr_fast=0.15, max_abs_weight=0.30, max_row_norm=1.0)
    head = ThreeFactorPlasticHead(num_envs=2, latent_dim=8, action_dim=2, cfg=cfg)
    lat = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 2, dtype=torch.float32)

    # Rewarding positive x deviation should steer fast delta toward +x.
    for _ in range(10):
        head.accumulate_trace(lat, torch.tensor([[0.8, 0.0], [0.8, 0.0]]))
        head.apply_neuromodulator(torch.tensor([1.0, 1.0]), torch.tensor([0.0, 0.0]))
    delta = head(lat)
    assert (delta[:, 0] > 0.01).all()

    # Extreme 100-step trap punishments must stay strictly clamped inside max bounds.
    for _ in range(100):
        head.accumulate_trace(lat, torch.tensor([[1.0, -1.0], [1.0, -1.0]]))
        head.apply_neuromodulator(torch.tensor([-5.0, -5.0]), torch.tensor([10.0, 10.0]))
    assert float(head.fast_weights.abs().max().item()) <= cfg.max_abs_weight + 1e-6
    assert float(head.fast_weights.norm(dim=-1).max().item()) <= cfg.max_row_norm + 1e-5


def test_stage4_modular_brain_snapshot_and_short_run(tmp_path: Path) -> None:
    brain = Stage4ModularBrain(
        num_envs=4, d_model=64, latent_dim=64, num_heads=4, num_layers=1, expert_hidden_dim=64
    )
    brain.cortex.spawn_expert(created_at_cycle=5, protect_settled=False)
    snap_path = tmp_path / "stage4_snap.pt"
    snap = BrainSnapshot(
        lifetime_id="s4_test",
        step=12,
        regime_name="B_train",
        model_state=brain.state_dict(),
        module_topology=brain.export_topology(),
        plasticity_state=brain.plastic_head.export_state(),
    )
    save_snapshot(snap, snap_path)
    loaded = load_snapshot(snap_path)
    rebuilt = Stage4ModularBrain.from_topology(loaded.module_topology)
    rebuilt.load_state_dict(loaded.model_state)
    assert len(rebuilt.cortex.experts) == 3

    cfg = Stage4Config(
        run_name="pytest_stage4",
        seed=7,
        device="auto",
        num_envs=4,
        rollout_steps=16,
        cycles_per_novel_regime=2,
        cycles_per_repeat_regime=1,
        return_eval_cycles=1,
        initial_experts=2,
        max_experts=4,
        top_k=2,
        expert_hidden_dim=64,
        growth_warmup_cycles=1,
        growth_cooldown_cycles=1,
        novelty_patience=1,
        fast_buffer_capacity=64,
        reservoir_capacity=128,
        consolidation_steps_per_cycle=1,
        consolidation_batch_size=32,
        d_model=64,
        latent_dim=64,
        num_heads=4,
        num_layers=1,
        wm_hidden=64,
        ppo_epochs=2,
        minibatch_size=32,
        imagination_warmup_cycles=1,
        snapshot_dir=str(tmp_path / "stage4_out"),
    )
    summary = run_stage4(cfg)
    assert summary["growing_brain"]["snapshot_max_abs_diff"] <= 1e-6
    assert (
        summary["growing_brain"]["active_expert_params"]
        == summary["fixed_baseline"]["active_expert_params"]
    )
    assert summary["growing_brain"]["active_params"] <= int(
        summary["fixed_baseline"]["active_params"] * 1.001
    )
    assert summary["growing_brain"]["total_params"] > summary["fixed_baseline"]["total_params"]
    assert summary["growing_brain"]["plasticity_probe"]["trap_bounded_ok"] is True
    assert (tmp_path / "stage4_out" / "growing_brain.pt").is_file()
    assert (tmp_path / "stage4_out" / "metrics.json").is_file()
