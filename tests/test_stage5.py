"""Stage 5 tests: multi-step puzzle mechanics, Global Workspace, Self-Model, and Skill Compression."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from seed_brain.brain.hierarchical_brain import Stage5HierarchicalBrain
from seed_brain.brain.hierarchy import SkillCompressionLibrary, WinningTrajectorySegment
from seed_brain.brain.self_model import (
    GlobalWorkspace,
    SelfModel,
    SelfModelConfig,
    compute_binary_auroc,
    compute_ece,
)
from seed_brain.brain.snapshot import BrainSnapshot, load_snapshot, save_snapshot
from seed_brain.train.stage1 import _batch_obs_to_tensors
from seed_brain.train.stage5 import Stage5Config, run_stage5
from seed_brain.world.physics2d import ENTITY_FEAT_DIM, SELF_STATE_DIM, EntityType
from seed_brain.world.puzzles import PuzzlePhysics2DWorld


def test_puzzle_world_switch_opens_gate_and_solves() -> None:
    world = PuzzlePhysics2DWorld(seed=11)
    world.reset(seed=11)
    assert world.switch_open is False
    assert world.puzzle_solved is False

    # Move Block onto Switch Pad directly and step: must unlock Gate.
    world.pos[world._block_idx] = world.pos[world._switch_idx].copy()
    _, ev1 = world.step(np.array([0.0, 0.0], dtype=np.float32))
    assert ev1["just_opened_switch"] is True
    assert world.switch_open is True

    # Place Agent inside Vault Cache: must mark puzzle solved & done.
    world.pos[0] = world.pos[world._vault_food_idx].copy()
    _, ev2 = world.step(np.array([0.0, 0.0], dtype=np.float32))
    assert ev2["solved_puzzle"] is True and ev2["done"] is True


def test_global_workspace_and_self_model_trap_detection_and_noisy_tv_immunity() -> None:
    ws = GlobalWorkspace(latent_dim=32, self_dim=SELF_STATE_DIM, goal_dim=16, workspace_dim=16)
    lat = torch.randn(2, 32)
    s_s = torch.randn(2, SELF_STATE_DIM)
    g_c = torch.randn(2, 16)
    b_vec, weights = ws(lat, s_s, g_c, record_stats=True)
    assert b_vec.shape == (2, 16)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2), atol=1e-5)

    sm = SelfModel(
        latent_dim=32,
        action_dim=2,
        cfg=SelfModelConfig(workspace_dim=16, trap_uncertainty_threshold=0.28),
    )
    world = PuzzlePhysics2DWorld(seed=23)
    for ep in range(12):
        obs = world.reset(seed=23 + ep)
        _, e_t, m_t = _batch_obs_to_tensors([obs], torch.device("cpu"))
        sm.observe_familiar_entities(e_t, m_t)
        # Sample right-vault viewpoint too so Vault Cache becomes familiar.
        world.pos[0] = np.array([10.5, world.gate_y], dtype=np.float32)
        obs_r = world.observe()
        _, er_t, mr_t = _batch_obs_to_tensors([obs_r], torch.device("cpu"))
        sm.observe_familiar_entities(er_t, mr_t)

    # Safe state + nearby Noisy TV vs injected unseen trap hazard before contact.
    obs_safe = world.reset(seed=99)
    tv_i = world._noisy_slice.start
    world.pos[tv_i] = np.clip(world.pos[0] + np.array([1.5, 0.0], dtype=np.float32), 1.0, 15.0)
    obs_safe = world.observe()

    world_trap = PuzzlePhysics2DWorld(seed=99)
    world_trap.reset(seed=99)
    world_trap.inject_novel_trap_near_agent()
    obs_trap = world_trap.observe()

    s_t, e_t, m_t = _batch_obs_to_tensors([obs_safe, obs_trap], torch.device("cpu"))
    diag = sm(torch.zeros(2, 32), torch.zeros(2, 16), torch.zeros(2, 2), e_t, m_t)
    assert bool(diag["trap_alert"][0].item()) is False
    assert bool(diag["trap_alert"][1].item()) is True
    assert bool(diag["pause_and_simulate"][1].item()) is True

    ece = compute_ece(np.array([0.1, 0.9, 0.1, 0.9]), np.array([0.0, 1.0, 0.0, 1.0]))
    auc = compute_binary_auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1]))
    assert ece <= 0.11 and auc == 1.0


def test_sleep_skill_compression_clusters_distills_and_serializes() -> None:
    lib = SkillCompressionLibrary(num_skills=4, seed=5)
    sig_block = np.zeros(8, dtype=np.float32)
    sig_block[int(EntityType.BLOCK)] = 1.0
    sig_vault = np.zeros(8, dtype=np.float32)
    sig_vault[int(EntityType.FOOD)] = 1.0
    sig_vault[7] = 1.0
    sig_vault /= np.linalg.norm(sig_vault)

    for k in range(8):
        gs = sig_block if k % 2 == 0 else sig_vault
        lib.add_winning_segment(
            WinningTrajectorySegment(
                self_seq=np.zeros((4, SELF_STATE_DIM), dtype=np.float32),
                ent_seq=np.zeros((4, 6, ENTITY_FEAT_DIM), dtype=np.float32),
                mask_seq=np.ones((4, 6), dtype=bool),
                act_seq=np.ones((4, 2), dtype=np.float32) * 0.4,
                goal_sig=gs,
                is_null_goal=False,
                skill_id=0,
                macro_return=1.5,
                outcome_tag="switch_open" if k % 2 == 0 else "vault_solve",
            )
        )

    batch = lib.sample_distill_batch(16, device=torch.device("cpu"))
    assert batch is not None and batch["act"].shape == (16, 2)
    lib.record_sleep_distill(batch["skill_id"])
    lib.record_skill_execution(torch.tensor([0, 1]))
    s = lib.summary()
    assert s["discovered_clusters"] == 2
    assert s["distilled_skills"] == 2
    assert s["total_compressed_skill_reuses"] == 2

    restored = SkillCompressionLibrary(num_skills=4)
    restored.load_state(lib.export_state())
    assert len(restored.clusters) == 2 and restored.total_distill_steps == 1


def test_stage5_hierarchical_brain_snapshot_and_short_run(tmp_path: Path) -> None:
    brain = Stage5HierarchicalBrain(
        num_envs=4,
        d_model=64,
        latent_dim=64,
        num_heads=4,
        num_layers=1,
        expert_hidden_dim=64,
        wm_hidden=64,
        num_skills=4,
        goal_dim=32,
        workspace_dim=32,
    )
    snap_path = tmp_path / "stage5_snap.pt"
    snap = BrainSnapshot(
        lifetime_id="s5_test",
        step=5,
        regime_name="puzzle_test",
        model_state=brain.state_dict(),
        module_topology=brain.export_topology(),
        plasticity_state=brain.plastic_head.export_state(),
    )
    save_snapshot(snap, snap_path)
    loaded = load_snapshot(snap_path)
    rebuilt = Stage5HierarchicalBrain.from_topology(loaded.module_topology)
    rebuilt.load_state_dict(loaded.model_state)
    assert rebuilt.workspace_dim == 32 and rebuilt.num_skills == 4

    cfg = Stage5Config(
        run_name="pytest_stage5",
        seed=7,
        device="auto",
        num_envs=4,
        rollout_steps=16,
        train_cycles=2,
        eval_episodes=4,
        d_model=64,
        latent_dim=64,
        num_heads=4,
        num_layers=1,
        expert_hidden_dim=64,
        wm_hidden=64,
        num_skills=4,
        goal_dim=32,
        workspace_dim=32,
        sleep_distill_steps=1,
        sleep_distill_batch=16,
        ppo_epochs=2,
        minibatch_size=32,
        self_model_warmup_cycles=1,
        snapshot_dir=str(tmp_path / "stage5_out"),
    )
    summary = run_stage5(cfg)
    assert summary["hierarchical_brain"]["snapshot_max_abs_diff"] <= 1e-6
    assert (tmp_path / "stage5_out" / "hierarchical_brain.pt").is_file()
    assert (tmp_path / "stage5_out" / "flat_baseline.pt").is_file()
    assert (tmp_path / "stage5_out" / "metrics.json").is_file()
