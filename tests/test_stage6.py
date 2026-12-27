"""Tests for Stage 6: multi-agent world, emergent signal channel, local PC, and 250M+ sparse scaling."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

from seed_brain.brain.local_learning import PredictiveCodingSparseCortex
from seed_brain.brain.multi_agent_brain import Stage6MultiAgentBrain, estimate_sparse_brain_params
from seed_brain.brain.snapshot import BrainSnapshot, load_snapshot, save_snapshot
from seed_brain.train.stage6 import (
    Stage6Config,
    compute_signal_information_metrics,
    load_stage6_config,
    run_stage6,
)
from seed_brain.world.multi_agent import (
    MA_ENTITY_FEAT_DIM,
    MA_NUM_ENTITY_TYPES,
    MA_SELF_STATE_DIM,
    MultiAgentPhysics2DWorld,
    MultiAgentWorldConfig,
)


def test_multi_agent_heavy_block_requires_cooperation() -> None:
    cfg = MultiAgentWorldConfig(
        num_agents=2,
        world_size=12.0,
        num_heavy_blocks=2,
        heavy_coop_charge_steps=2,
        heavy_cooldown_steps=3,
    )
    world = MultiAgentPhysics2DWorld(cfg=cfg, seed=123)

    # Place agent 0 next to the primed heavy block and keep agent 1 far away -> solo push cannot unlock.
    h_idx = world._heavy_slice.start + world.active_heavy_idx
    h_pos = world.pos[h_idx].copy()
    world.pos[0] = h_pos + np.array([-1.25, 0.0], dtype=np.float32)
    world.vel[0] = 0.0
    world.pos[1] = np.clip(h_pos + np.array([5.5, 5.5], dtype=np.float32), 1.5, cfg.world_size - 1.5)
    world.vel[1] = 0.0

    solo_unlocks = 0
    for _ in range(8):
        _, info = world.step(
            actions=np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
            signals=np.array([2, 0], dtype=np.int64),
        )
        solo_unlocks += int(info["total_coop_unlocks"])
    assert solo_unlocks == 0

    # Now position BOTH agents on opposite sides pressing into the primed heavy block.
    world.pos[h_idx] = np.array([6.0, 6.0], dtype=np.float32)
    world.vel[h_idx] = 0.0
    world.pos[0] = np.array([4.6, 6.0], dtype=np.float32)
    world.pos[1] = np.array([7.4, 6.0], dtype=np.float32)
    world.vel[0] = 0.0
    world.vel[1] = 0.0

    coop_unlocks = 0
    for _ in range(6):
        _, info = world.step(
            actions=np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32),
            signals=np.array([3, 1], dtype=np.int64),
        )
        coop_unlocks += int(info["total_coop_unlocks"])
    assert coop_unlocks >= 1


def test_multi_agent_supports_two_to_four_agents_and_mute_channel() -> None:
    for n_agents in (2, 3, 4):
        cfg = MultiAgentWorldConfig(num_agents=n_agents, sig_vocab=6, mute_channel=False)
        w = MultiAgentPhysics2DWorld(cfg=cfg, seed=10 + n_agents)
        obs = w.reset()
        assert len(obs) == n_agents
        assert obs[0].self_state.shape == (MA_SELF_STATE_DIM,)
        assert obs[0].entities.shape[1] == MA_ENTITY_FEAT_DIM
        assert obs[0].peer_signals.shape == (n_agents - 1, cfg.sig_vocab)

        sigs = np.arange(n_agents, dtype=np.int64) % cfg.sig_vocab
        acts = np.zeros((n_agents, 2), dtype=np.float32)
        obs, _ = w.step(acts, sigs)
        assert bool(obs[0].peer_mask.all())
        assert float(obs[0].peer_signals[0, int(sigs[1])]) == 1.0

    # When mute_channel=True, incoming discrete tokens and visible peer signals must be strictly zeroed.
    w_mute = MultiAgentPhysics2DWorld(
        cfg=MultiAgentWorldConfig(num_agents=2, sig_vocab=6, mute_channel=True), seed=99
    )
    w_mute.pos[0] = np.array([4.0, 4.0], dtype=np.float32)
    w_mute.pos[1] = np.array([5.5, 4.0], dtype=np.float32)
    obs_m, _ = w_mute.step(np.zeros((2, 2), dtype=np.float32), np.array([4, 5], dtype=np.int64))
    assert not bool(obs_m[0].peer_mask.any())
    assert float(np.abs(obs_m[0].peer_signals).max()) == 0.0
    peer_slots = obs_m[0].entity_mask & (obs_m[0].entities[:, 6] > 0.5)
    assert bool(peer_slots.any())
    assert float(obs_m[0].entities[peer_slots, MA_NUM_ENTITY_TYPES + 5].max()) == 0.0


def test_local_predictive_coding_reduces_energy_with_no_backprop() -> None:
    torch.manual_seed(7)
    cortex = PredictiveCodingSparseCortex(
        latent_dim=64,
        expert_hidden_dim=96,
        initial_experts=4,
        top_k=2,
        max_experts=6,
        pc_lr=0.20,
        hebb_lr=0.08,
    )
    # Every parameter must disallow autograd gradients (purely local learning).
    assert all(not p.requires_grad for p in cortex.parameters())

    c0 = torch.randn(1, 64)
    c1 = torch.randn(1, 64)
    x = torch.cat([c0.repeat(32, 1) + 0.1 * torch.randn(32, 64), c1.repeat(32, 1) + 0.1 * torch.randn(32, 64)], dim=0)
    initial_e = cortex.mean_pc_energy(x)

    for _ in range(35):
        cortex.local_update_batch(x, modulator=torch.ones(x.shape[0]))
    final_e = cortex.mean_pc_energy(x)

    assert np.isfinite(final_e)
    assert final_e < initial_e * 0.70

    # Protect experts and verify their weights stop changing under local updates.
    for m in cortex.meta:
        m.created_at_cycle = 0
        m.usage_ema = 0.5
    protected = cortex.protect_mature_experts(min_age_cycles=1, current_cycle=5)
    assert len(protected) == 4
    w_before = cortex.experts[0].W_down.clone()
    cortex.local_update_batch(x)
    assert float((cortex.experts[0].W_down - w_before).abs().max().item()) == 0.0


def test_250m_sparse_kaggle_blueprint_and_snapshot_parity(tmp_path: Path) -> None:
    kcfg = load_stage6_config("configs/stage6_kaggle.yaml")
    stats = estimate_sparse_brain_params(
        d_model=kcfg.scale_target_d_model,
        latent_dim=kcfg.scale_target_latent_dim,
        num_heads=kcfg.scale_target_num_heads,
        num_layers=kcfg.scale_target_num_layers,
        comm_dim=kcfg.scale_target_comm_dim,
        expert_hidden_dim=kcfg.scale_target_expert_hidden_dim,
        initial_experts=kcfg.scale_target_initial_experts,
        top_k=kcfg.scale_target_top_k,
        max_experts=kcfg.scale_target_max_experts,
        wm_hidden=kcfg.scale_target_wm_hidden,
        sig_vocab=kcfg.sig_vocab,
    )
    assert stats["total_params"] >= 250_000_000
    assert stats["active_params"] < stats["total_params"] * 0.10

    # Real model snapshot parity + dynamic neurogenesis check
    brain = Stage6MultiAgentBrain(
        num_envs=4,
        sig_vocab=6,
        d_model=64,
        latent_dim=64,
        num_heads=2,
        num_layers=1,
        comm_dim=16,
        expert_hidden_dim=64,
        initial_experts=2,
        top_k=2,
        max_experts=6,
        wm_hidden=64,
    )
    spawned = brain.cortex.spawn_expert(current_cycle=3)
    assert spawned is not None
    assert len(brain.cortex.experts) == 3

    snap_path = tmp_path / "brain_0.pt"
    snap = BrainSnapshot(
        lifetime_id="test_stage6",
        step=42,
        regime_name="regime_a_meadow",
        model_state=brain.state_dict_cpu(),
        module_topology=brain.export_topology(),
    )
    save_snapshot(snap, snap_path)
    loaded_snap = load_snapshot(snap_path)
    rebuilt = Stage6MultiAgentBrain.from_topology(loaded_snap.module_topology)
    rebuilt.load_state_dict(loaded_snap.model_state, strict=True)

    s = torch.randn(3, MA_SELF_STATE_DIM)
    e = torch.randn(3, 12, MA_ENTITY_FEAT_DIM)
    m = torch.ones(3, 12, dtype=torch.bool)
    ps = torch.zeros(3, 1, 6)
    ps[:, 0, 2] = 1.0
    pm = torch.ones(3, 1, dtype=torch.bool)
    with torch.no_grad():
        brain.eval()
        rebuilt.eval()
        r1, _, _ = brain.encode(s, e, m, ps, pm, update_usage=False)
        r2, _, _ = rebuilt.encode(s, e, m, ps, pm, update_usage=False)
        assert float((r1 - r2).abs().max().item()) <= 1e-6


def test_signal_mi_debiasing_and_stage6_short_run_and_resume(tmp_path: Path) -> None:
    # Random signals should have ~0 bias-corrected MI; correlated signals must have clear positive MI.
    rng = np.random.default_rng(7)
    ctx = rng.integers(0, 6, size=1000)
    rand_sig = rng.integers(0, 6, size=1000)
    act = rng.integers(0, 9, size=1000)
    m_rand = compute_signal_information_metrics(rand_sig, ctx, act, sig_vocab=6, seed=1)
    assert m_rand["mi_signal_context_bits"] < 0.05

    corr_sig = (ctx + 2) % 6  # Deterministic permuted codebook (no hardcoded token ID)
    corr_act = (corr_sig + 1) % 9
    m_corr = compute_signal_information_metrics(corr_sig, ctx, corr_act, sig_vocab=6, seed=1)
    assert m_corr["mi_signal_context_bits"] > 1.5
    assert m_corr["mi_listener_shuffle_lift_bits"] > 1.0

    # Smoke end-to-end Stage 6 runner + snapshot chained resume
    snap_dir = tmp_path / "stage6_smoke"
    cfg = Stage6Config(
        run_name="stage6_test_smoke",
        seed=42,
        device="cpu",
        num_agents=2,
        num_envs=4,
        rollout_steps=12,
        cycles_per_novel_regime=1,
        cycles_per_repeat_regime=1,
        return_eval_cycles=1,
        benchmark_cycles=3,
        eval_episodes=2,
        d_model=64,
        latent_dim=64,
        num_heads=2,
        num_layers=1,
        comm_dim=16,
        expert_hidden_dim=64,
        initial_experts=2,
        max_experts=4,
        top_k=2,
        wm_hidden=64,
        snapshot_dir=str(snap_dir),
    )
    metrics1 = run_stage6(cfg)
    assert (snap_dir / "metrics.json").is_file()
    assert (snap_dir / "brain_0.pt").is_file()
    assert (snap_dir / "brain_1.pt").is_file()
    assert metrics1["snapshot_max_abs_diff"] <= 1e-6
    assert metrics1["sparse_250m_scale_blueprint"]["total_params"] >= 250_000_000

    # Chained resume into a second directory
    snap_dir2 = tmp_path / "stage6_smoke_resumed"
    cfg2 = Stage6Config(
        run_name="stage6_test_resumed",
        seed=43,
        device="cpu",
        num_agents=2,
        num_envs=4,
        rollout_steps=12,
        cycles_per_novel_regime=1,
        cycles_per_repeat_regime=1,
        return_eval_cycles=1,
        benchmark_cycles=3,
        eval_episodes=2,
        d_model=64,
        latent_dim=64,
        num_heads=2,
        num_layers=1,
        comm_dim=16,
        expert_hidden_dim=64,
        initial_experts=2,
        max_experts=4,
        top_k=2,
        wm_hidden=64,
        snapshot_dir=str(snap_dir2),
        resume_from=str(snap_dir),
    )
    metrics2 = run_stage6(cfg2)
    assert metrics2["resumed_from_step"] > 0

    # Verify Kaggle dispatch inference recognizes stage6 configs
    kaggle_dir = str(Path("kaggle").resolve())
    if kaggle_dir not in sys.path:
        sys.path.insert(0, kaggle_dir)
    import train_entry  # type: ignore

    assert train_entry._infer_stage("configs/stage6_kaggle.yaml", "auto") == "stage6"
