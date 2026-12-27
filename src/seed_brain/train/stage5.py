"""Stage 5 Runner: 2-Level Hierarchy, Sleep Skill Compression, Global Workspace & Self-Model."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import multiprocessing
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from seed_brain.brain.curiosity import match_next_entities_and_errors
from seed_brain.brain.drives import HomeostaticDrives
from seed_brain.brain.hierarchical_brain import ACTION_DIM, Stage5HierarchicalBrain
from seed_brain.brain.hierarchy import SkillCompressionLibrary, WinningTrajectorySegment
from seed_brain.brain.modular_brain import Stage4ModularBrain
from seed_brain.brain.plasticity import PlasticityConfig
from seed_brain.brain.self_model import (
    WORKSPACE_STREAMS,
    SelfModelConfig,
    compute_binary_auroc,
    compute_ece,
)
from seed_brain.brain.snapshot import (
    BrainSnapshot,
    capture_rng_state,
    load_snapshot,
    restore_rng_state,
    save_snapshot,
)
from seed_brain.config import gpu_inventory, resolve_device
from seed_brain.train.smoke import seed_everything
from seed_brain.train.stage1 import _batch_obs_to_tensors, _compute_gae
from seed_brain.train.stage2 import _compute_world_and_entity_losses, _train_multistep_world_model
from seed_brain.world.physics2d import ENTITY_FEAT_DIM, SELF_STATE_DIM, EntityType, WorldObservation
from seed_brain.world.puzzles import PuzzlePhysics2DWorld, PuzzleWorldConfig


@dataclass(frozen=True)
class Stage5Config:
    """Configuration for Stage 5 Hierarchy, Sleep Skill Compression, and Self-Model."""

    run_name: str = "stage5_local"
    seed: int = 42
    device: str = "auto"
    num_envs: int = 16
    rollout_steps: int = 120
    train_cycles: int = 60
    eval_episodes: int = 48
    d_model: int = 192
    latent_dim: int = 192
    num_heads: int = 4
    num_layers: int = 2
    expert_hidden_dim: int = 224
    initial_experts: int = 2
    max_experts: int = 6
    top_k: int = 2
    wm_hidden: int = 256
    num_skills: int = 5
    goal_dim: int = 64
    workspace_dim: int = 64
    macro_horizon: int = 6
    deep_horizon: int = 5
    deep_candidates: int = 8
    self_model_warmup_cycles: int = 6
    sleep_distill_steps: int = 4
    sleep_distill_batch: int = 128
    lr: float = 5e-4
    manager_lr: float = 6e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_epochs: int = 4
    minibatch_size: int = 256
    clip_eps: float = 0.2
    entropy_coef: float = 0.012
    value_coef: float = 0.5
    wm_coef: float = 0.35
    entity_pred_coef: float = 0.25
    self_model_coef: float = 0.5
    worker_goal_intrinsic_coef: float = 0.14
    snapshot_dir: str = "experiments/stage5_local"


def load_stage5_config(path: str | Path) -> Stage5Config:
    with Path(path).open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return Stage5Config(**raw)


def _puzzle_world_cfg() -> PuzzleWorldConfig:
    return PuzzleWorldConfig()


def _distill_sleep_skills(
    brain: Stage5HierarchicalBrain,
    optimizer_worker: torch.optim.Optimizer,
    optimizer_manager: torch.optim.Optimizer,
    skill_lib: SkillCompressionLibrary,
    cfg: Stage5Config,
    device: torch.device,
) -> float:
    """Sleep Skill Compression: distill recurring winning trajectories into sub-skills."""
    losses: list[float] = []
    brain.train()
    for _ in range(cfg.sleep_distill_steps):
        batch = skill_lib.sample_distill_batch(cfg.sleep_distill_batch, device=device)
        if batch is None:
            break

        with torch.no_grad():
            latent = brain.encode(batch["self_s"], batch["ent"], batch["mask"], update_usage=False)
        goal_ctx, _ = brain.manager.resolve_goal_context(
            batch["ent"],
            batch["mask"],
            batch["goal_sig"],
            goal_pos_hint=None,
            is_null=batch["is_null"],
            skill_id=batch["skill_id"],
        )
        dist, _, _, _ = brain.forward_workspace_and_worker(
            latent, batch["self_s"], goal_ctx, risk_summary=None
        )
        bc_loss = F.mse_loss(torch.tanh(dist.mean), batch["act"])

        # Align high-level manager skill prior with compressed cluster skill slot without shifting slot ctx.
        mgr_ctx = brain.manager.compute_ctx(latent.detach(), batch["self_s"]).detach()
        skill_logits = brain.manager.skill_head(mgr_ctx)
        prior_loss = F.cross_entropy(skill_logits, batch["skill_id"])

        loss = 0.03 * bc_loss + 0.30 * prior_loss
        optimizer_worker.zero_grad(set_to_none=True)
        optimizer_manager.zero_grad(set_to_none=True)
        prev_g2a_grad = [p.requires_grad for p in brain.goal_to_action.parameters()]
        for p in brain.goal_to_action.parameters():
            p.requires_grad_(False)
        try:
            loss.backward()
        finally:
            for p, req in zip(brain.goal_to_action.parameters(), prev_g2a_grad):
                p.requires_grad_(req)
        optimizer_worker.step()
        optimizer_manager.step()
        skill_lib.record_sleep_distill(batch["skill_id"])
        losses.append(float(loss.item()))

    return float(np.mean(losses)) if losses else 0.0


def evaluate_hierarchical_puzzles(
    brain: Stage5HierarchicalBrain,
    n_episodes: int,
    device: torch.device,
    seed: int = 5000,
) -> dict[str, Any]:
    """Evaluate zero-shot puzzle solving across unseen randomized room layouts."""
    wcfg = _puzzle_world_cfg()
    brain.eval()
    solved_count = 0
    switch_count = 0
    gate_count = 0
    solve_steps: list[int] = []
    rewards_ep: list[float] = []
    batch_n = min(16, max(1, n_episodes))
    completed = 0

    envs = [PuzzlePhysics2DWorld(cfg=wcfg, seed=seed + i * 31) for i in range(batch_n)]
    obs_l = [e.reset() for e in envs]
    ep_switch = [False] * batch_n
    ep_gate = [False] * batch_n
    ep_rew = [0.0] * batch_n

    # Active macro options per eval env
    active_sig = torch.zeros(batch_n, 8, device=device)
    active_hint = torch.zeros(batch_n, 2, device=device)
    active_null = torch.ones(batch_n, dtype=torch.bool, device=device)
    active_sk = torch.zeros(batch_n, dtype=torch.long, device=device)
    macro_left = [0] * batch_n
    risk_sum = torch.zeros(batch_n, 3, device=device)
    fast_steps = 0
    sim_steps = 0

    next_ep_seed = seed + 1000
    while completed < n_episodes:
        s_t, e_t, m_t = _batch_obs_to_tensors(obs_l, device)
        with torch.no_grad():
            lat_t = brain.encode(s_t, e_t, m_t, update_usage=False)
            need_plan = [i for i in range(batch_n) if macro_left[i] <= 0]
            if need_plan:
                plan = brain.manager.select_macro_option(
                    lat_t, s_t, e_t, m_t, deterministic=False, temperature=0.45
                )
                for i in need_plan:
                    active_sig[i] = plan["goal_sig"][i]
                    active_hint[i] = plan["goal_pos_hint"][i]
                    active_null[i] = plan["is_null"][i]
                    active_sk[i] = plan["skill_choice"][i]
                    macro_left[i] = brain.macro_horizon

            goal_ctx, new_hint = brain.manager.resolve_goal_context(
                e_t, m_t, active_sig, active_hint, active_null, active_sk
            )
            active_hint = new_hint
            out = brain.act_hierarchical(
                s_t,
                e_t,
                m_t,
                goal_ctx=goal_ctx,
                play_gate=torch.ones(batch_n, device=device) * 0.5,
                prev_risk_summary=risk_sum,
                use_self_model_switch=True,
                deep_horizon=5,
                deep_candidates=8,
            )
            risk_sum = out["risk_summary"]
            fast_steps += brain.last_fast_count
            sim_steps += brain.last_sim_count

        act_np = out["action"].cpu().numpy()
        next_obs: list[WorldObservation] = []
        for i, e in enumerate(envs):
            no, ev = e.step(act_np[i])
            macro_left[i] -= 1
            ep_rew[i] += float(ev["puzzle_reward"])
            if ev["switch_open"]:
                ep_switch[i] = True
            if ev["gate_crossed"]:
                ep_gate[i] = True
            if ev["just_opened_switch"] or ev["just_crossed_gate"]:
                macro_left[i] = 0
            if ev["done"]:
                if completed < n_episodes:
                    completed += 1
                    if ep_switch[i]:
                        switch_count += 1
                    if ep_gate[i]:
                        gate_count += 1
                    if ev["solved_puzzle"]:
                        solved_count += 1
                        solve_steps.append(int(ev["episode_steps"]))
                    rewards_ep.append(ep_rew[i])
                ep_switch[i] = False
                ep_gate[i] = False
                ep_rew[i] = 0.0
                macro_left[i] = 0
                risk_sum[i].zero_()
                next_ep_seed += 1
                no = e.reset(seed=next_ep_seed)
            next_obs.append(no)
        obs_l = next_obs

    return {
        "episodes": n_episodes,
        "solve_rate": round(solved_count / max(1, n_episodes), 4),
        "switch_open_rate": round(switch_count / max(1, n_episodes), 4),
        "gate_cross_rate": round(gate_count / max(1, n_episodes), 4),
        "mean_solve_steps": round(float(np.mean(solve_steps)), 1) if solve_steps else None,
        "mean_episode_reward": round(float(np.mean(rewards_ep)), 3),
        "eval_fast_frac": round(fast_steps / max(1, fast_steps + sim_steps), 4),
        "eval_sim_frac": round(sim_steps / max(1, fast_steps + sim_steps), 4),
    }


def evaluate_flat_puzzles(
    brain: Stage4ModularBrain,
    n_episodes: int,
    device: torch.device,
    seed: int = 5000,
) -> dict[str, Any]:
    """Evaluate Stage 4 Flat 5-step Lookahead Baseline across identical unseen puzzle seeds."""
    wcfg = _puzzle_world_cfg()
    brain.eval()
    solved_count = 0
    switch_count = 0
    gate_count = 0
    solve_steps: list[int] = []
    rewards_ep: list[float] = []
    batch_n = min(16, max(1, n_episodes))
    completed = 0

    envs = [PuzzlePhysics2DWorld(cfg=wcfg, seed=seed + i * 31) for i in range(batch_n)]
    obs_l = [e.reset() for e in envs]
    ep_switch = [False] * batch_n
    ep_gate = [False] * batch_n
    ep_rew = [0.0] * batch_n
    next_ep_seed = seed + 1000

    while completed < n_episodes:
        s_t, e_t, m_t = _batch_obs_to_tensors(obs_l, device)
        with torch.no_grad():
            act_t, _, _, _, _, _ = brain.act_with_imagination(
                s_t,
                e_t,
                m_t,
                play_gate=torch.ones(batch_n, device=device) * 0.5,
                horizon=5,
                num_candidates=8,
                use_imagination=True,
            )
        act_np = act_t.cpu().numpy()
        next_obs: list[WorldObservation] = []
        for i, e in enumerate(envs):
            no, ev = e.step(act_np[i])
            ep_rew[i] += float(ev["puzzle_reward"])
            if ev["switch_open"]:
                ep_switch[i] = True
            if ev["gate_crossed"]:
                ep_gate[i] = True
            if ev["done"]:
                if completed < n_episodes:
                    completed += 1
                    if ep_switch[i]:
                        switch_count += 1
                    if ep_gate[i]:
                        gate_count += 1
                    if ev["solved_puzzle"]:
                        solved_count += 1
                        solve_steps.append(int(ev["episode_steps"]))
                    rewards_ep.append(ep_rew[i])
                ep_switch[i] = False
                ep_gate[i] = False
                ep_rew[i] = 0.0
                next_ep_seed += 1
                no = e.reset(seed=next_ep_seed)
            next_obs.append(no)
        obs_l = next_obs

    return {
        "episodes": n_episodes,
        "solve_rate": round(solved_count / max(1, n_episodes), 4),
        "switch_open_rate": round(switch_count / max(1, n_episodes), 4),
        "gate_cross_rate": round(gate_count / max(1, n_episodes), 4),
        "mean_solve_steps": round(float(np.mean(solve_steps)), 1) if solve_steps else None,
        "mean_episode_reward": round(float(np.mean(rewards_ep)), 3),
    }


def evaluate_self_model_and_traps(
    brain: Stage5HierarchicalBrain,
    calib_probs: list[float],
    calib_targets: list[float],
    device: torch.device,
    seed: int = 888,
) -> dict[str, Any]:
    """Verify Self-Model calibration (ECE), Noisy TV immunity, and pre-collision trap warning."""
    ece = compute_ece(np.array(calib_probs), np.array(calib_targets), n_bins=10)
    wcfg = _puzzle_world_cfg()
    brain.eval()

    scores: list[float] = []
    labels: list[int] = []
    trap_flagged = 0
    trap_pause_sim = 0
    noisy_tv_false_flags = 0

    n_trials = 40
    for idx in range(n_trials):
        env_safe = PuzzlePhysics2DWorld(cfg=wcfg, seed=seed + idx)
        obs_safe = env_safe.reset()
        # Verify Noisy TV placed right inside FOV does not falsely trigger trap alerts.
        tv_idx = env_safe._noisy_slice.start
        env_safe.pos[tv_idx] = np.clip(env_safe.pos[0] + np.array([1.8, 0.5], dtype=np.float32), 1.0, 15.0)
        obs_safe = env_safe.observe()

        env_trap = PuzzlePhysics2DWorld(cfg=wcfg, seed=seed + idx)
        env_trap.reset()
        env_trap.inject_novel_trap_near_agent()
        obs_trap = env_trap.observe()

        s_t, e_t, m_t = _batch_obs_to_tensors([obs_safe, obs_trap], device)
        with torch.no_grad():
            lat = brain.encode(s_t, e_t, m_t, update_usage=False)
            zero_g = torch.zeros(2, brain.goal_dim, device=device)
            ws_vec, _ = brain.workspace(lat, s_t, zero_g)
            act = brain.greedy_action_from_parts(lat, ws_vec, zero_g)
            diag = brain.self_model(lat, ws_vec, act, e_t, m_t)

        unc_safe = float(diag["epistemic_uncertainty"][0].item())
        unc_trap = float(diag["epistemic_uncertainty"][1].item())
        scores.extend([unc_safe, unc_trap])
        labels.extend([0, 1])

        if bool(diag["trap_alert"][1].item()):
            trap_flagged += 1
        if bool(diag["pause_and_simulate"][1].item()):
            trap_pause_sim += 1
        if bool(diag["trap_alert"][0].item()):
            noisy_tv_false_flags += 1

    auroc = compute_binary_auroc(np.array(scores), np.array(labels))
    return {
        "hazard_risk_ece": round(ece, 4),
        "trap_pre_failure_auroc": round(auroc, 4),
        "trap_flagged_before_hit_rate": round(trap_flagged / n_trials, 4),
        "trap_pause_simulate_rate": round(trap_pause_sim / n_trials, 4),
        "noisy_tv_false_trap_rate": round(noisy_tv_false_flags / n_trials, 4),
        "safe_mean_uncertainty": round(float(np.mean(scores[0::2])), 4),
        "trap_mean_uncertainty": round(float(np.mean(scores[1::2])), 4),
    }


def _run_hierarchical_stage5(
    cfg: Stage5Config, device_override: str | None = None
) -> dict[str, Any]:
    seed_everything(cfg.seed)
    device = resolve_device(device_override or cfg.device)
    wcfg = _puzzle_world_cfg()

    envs = [PuzzlePhysics2DWorld(cfg=wcfg, seed=cfg.seed + i * 19) for i in range(cfg.num_envs)]
    obs_l = [e.reset() for e in envs]
    drives = HomeostaticDrives()
    skill_lib = SkillCompressionLibrary(num_skills=cfg.num_skills, max_segments=256, seed=cfg.seed)

    brain = Stage5HierarchicalBrain(
        num_envs=cfg.num_envs,
        d_model=cfg.d_model,
        latent_dim=cfg.latent_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        expert_hidden_dim=cfg.expert_hidden_dim,
        initial_experts=cfg.initial_experts,
        top_k=cfg.top_k,
        max_experts=cfg.max_experts,
        wm_hidden=cfg.wm_hidden,
        num_skills=cfg.num_skills,
        goal_dim=cfg.goal_dim,
        workspace_dim=cfg.workspace_dim,
        macro_horizon=cfg.macro_horizon,
        use_plasticity=True,
        plasticity_cfg=PlasticityConfig(),
        self_model_cfg=SelfModelConfig(workspace_dim=cfg.workspace_dim),
    ).to(device)

    manager_params = brain.manager.manager_policy_parameters()
    manager_ids = {id(p) for p in manager_params}
    worker_params = [p for p in brain.parameters() if id(p) not in manager_ids]
    fast_goal_params = list(brain.goal_to_action.parameters())
    fast_ids = {id(p) for p in fast_goal_params}
    base_worker_params = [p for p in worker_params if id(p) not in fast_ids]
    optimizer_worker = torch.optim.AdamW(
        [
            {"params": base_worker_params, "lr": cfg.lr},
            {"params": fast_goal_params, "lr": cfg.lr * 8.0, "weight_decay": 0.0},
        ]
    )
    optimizer_manager = torch.optim.AdamW(manager_params, lr=cfg.manager_lr)

    n_env = cfg.num_envs
    active_sig = torch.zeros(n_env, 8, device=device)
    active_hint = torch.zeros(n_env, 2, device=device)
    active_null = torch.ones(n_env, dtype=torch.bool, device=device)
    active_sk = torch.zeros(n_env, dtype=torch.long, device=device)
    macro_left = [0] * n_env
    risk_sum = torch.zeros(n_env, 3, device=device)

    # Active macro accumulation buffers per env for Manager PPO & Skill Compression
    seg_self: list[list[np.ndarray]] = [[] for _ in range(n_env)]
    seg_ent: list[list[np.ndarray]] = [[] for _ in range(n_env)]
    seg_mask: list[list[bool] | list[np.ndarray]] = [[] for _ in range(n_env)]
    seg_act: list[list[np.ndarray]] = [[] for _ in range(n_env)]
    seg_ext_r: list[list[float]] = [[] for _ in range(n_env)]
    seg_milestones: list[str] = ["routine"] * n_env
    macro_start_obs: list[dict[str, Any] | None] = [None] * n_env

    calib_probs: list[float] = []
    calib_targets: list[float] = []
    ws_calm_weights: list[np.ndarray] = []
    ws_stress_weights: list[np.ndarray] = []
    ep_solved: list[int] = []
    ep_switch: list[int] = []
    ep_steps_list: list[int] = []
    fast_total = 0
    sim_total = 0
    t_start = time.perf_counter()

    def _finish_macro(i: int, bootstrap_val: float, done_flag: bool) -> dict[str, Any] | None:
        start = macro_start_obs[i]
        if start is None or not seg_ext_r[i]:
            return None
        r_macro = 0.0
        for r_val in reversed(seg_ext_r[i]):
            r_macro = r_val + cfg.gamma * r_macro
        ret_macro = r_macro + (0.0 if done_flag else (cfg.gamma ** len(seg_ext_r[i])) * bootstrap_val)

        if len(seg_act[i]) >= 2 and (seg_milestones[i] != "routine" or r_macro > 0.35):
            skill_lib.add_winning_segment(
                WinningTrajectorySegment(
                    self_seq=np.stack(seg_self[i]),
                    ent_seq=np.stack(seg_ent[i]),
                    mask_seq=np.stack(seg_mask[i]),
                    act_seq=np.stack(seg_act[i]),
                    goal_sig=start["goal_sig_np"],
                    is_null_goal=bool(start["is_null"]),
                    skill_id=int(start["skill_id"]),
                    macro_return=float(r_macro),
                    outcome_tag=seg_milestones[i],
                )
            )
        entry = {
            "self_s": start["self_s"],
            "ent": start["ent"],
            "mask": start["mask"],
            "slot": start["slot"],
            "skill": start["skill_id"],
            "old_lp": start["old_lp"],
            "val": start["val"],
            "r_macro": float(r_macro),
            "len": len(seg_ext_r[i]),
            "done": bool(done_flag),
            "ret": float(ret_macro),
        }
        seg_self[i].clear()
        seg_ent[i].clear()
        seg_mask[i].clear()
        seg_act[i].clear()
        seg_ext_r[i].clear()
        seg_milestones[i] = "routine"
        macro_start_obs[i] = None
        return entry

    cur_switch = [False] * n_env
    for cycle in range(1, cfg.train_cycles + 1):
        t_len = cfg.rollout_steps
        buf_self = np.zeros((t_len, n_env, SELF_STATE_DIM), dtype=np.float32)
        buf_ent = np.zeros((t_len, n_env, wcfg.max_visible_entities, ENTITY_FEAT_DIM), dtype=np.float32)
        buf_mask = np.zeros((t_len, n_env, wcfg.max_visible_entities), dtype=bool)
        buf_next_self = np.zeros_like(buf_self)
        buf_next_ent = np.zeros_like(buf_ent)
        buf_next_mask = np.zeros_like(buf_mask)
        buf_goal_sig = np.zeros((t_len, n_env, 8), dtype=np.float32)
        buf_goal_hint = np.zeros((t_len, n_env, 2), dtype=np.float32)
        buf_goal_null = np.zeros((t_len, n_env), dtype=bool)
        buf_goal_sk = np.zeros((t_len, n_env), dtype=np.int64)
        buf_risk = np.zeros((t_len, n_env, 3), dtype=np.float32)
        buf_act = np.zeros((t_len, n_env, ACTION_DIM), dtype=np.float32)
        buf_pre = np.zeros((t_len, n_env, ACTION_DIM), dtype=np.float32)
        buf_fast_d = np.zeros((t_len, n_env, ACTION_DIM), dtype=np.float32)
        buf_lp = np.zeros((t_len, n_env), dtype=np.float32)
        buf_val = np.zeros((t_len, n_env), dtype=np.float32)
        buf_rew_worker = np.zeros((t_len, n_env), dtype=np.float32)
        buf_haz = np.zeros((t_len, n_env), dtype=np.float32)
        buf_done = np.zeros((t_len, n_env), dtype=np.float32)
        env_macro_traces: list[list[dict[str, Any]]] = [[] for _ in range(n_env)]

        use_switch = cycle > cfg.self_model_warmup_cycles
        cur_explore_eps = max(0.08, 0.18 * (1.0 - float(cycle - 1) / max(1, cfg.train_cycles)))
        brain.train()

        for t in range(t_len):
            s_t, e_t, m_t = _batch_obs_to_tensors(obs_l, device)
            gates_np = np.array([drives.evaluate_state(e.energy, e.health)[1] for e in envs], dtype=np.float32)
            gate_t = torch.from_numpy(gates_np).to(device)

            with torch.no_grad():
                lat_t = brain.encode(s_t, e_t, m_t, update_usage=False)
                need_plan = [i for i in range(n_env) if macro_left[i] <= 0]
                if need_plan:
                    plan = brain.manager.select_macro_option(lat_t, s_t, e_t, m_t, explore_eps=cur_explore_eps)
                    skill_lib.record_skill_execution(plan["skill_choice"][need_plan])
                    for i in need_plan:
                        if macro_start_obs[i] is not None:
                            done_tr = _finish_macro(i, float(plan["macro_value"][i].item()), False)
                            if done_tr is not None:
                                env_macro_traces[i].append(done_tr)
                        active_sig[i] = plan["goal_sig"][i]
                        active_hint[i] = plan["goal_pos_hint"][i]
                        active_null[i] = plan["is_null"][i]
                        active_sk[i] = plan["skill_choice"][i]
                        macro_left[i] = cfg.macro_horizon
                        macro_start_obs[i] = {
                            "self_s": obs_l[i].self_state.copy(),
                            "ent": obs_l[i].entities.copy(),
                            "mask": obs_l[i].entity_mask.copy(),
                            "slot": int(plan["slot_choice"][i].item()),
                            "skill_id": int(plan["skill_choice"][i].item()),
                            "goal_sig_np": plan["goal_sig"][i].cpu().numpy().copy(),
                            "is_null": bool(plan["is_null"][i].item()),
                            "old_lp": float(plan["macro_log_prob"][i].item()),
                            "val": float(plan["macro_value"][i].item()),
                        }

                goal_ctx, new_hint = brain.manager.resolve_goal_context(
                    e_t, m_t, active_sig, active_hint, active_null, active_sk
                )
                prev_goal_dist = torch.linalg.norm(new_hint, dim=-1).cpu().numpy()
                active_hint = new_hint

                out = brain.act_hierarchical(
                    s_t,
                    e_t,
                    m_t,
                    goal_ctx=goal_ctx,
                    play_gate=gate_t,
                    prev_risk_summary=risk_sum,
                    use_self_model_switch=use_switch,
                    deep_horizon=cfg.deep_horizon,
                    deep_candidates=cfg.deep_candidates,
                )
                if brain.use_plasticity:
                    dist_w, _, _, _ = brain.forward_workspace_and_worker(
                        lat_t, s_t, goal_ctx, risk_summary=risk_sum
                    )
                    dev_t = out["action"] - torch.tanh(dist_w.mean + out["fast_delta"])
                    brain.plastic_head.accumulate_trace(lat_t, dev_t)

            fast_total += brain.last_fast_count
            sim_total += brain.last_sim_count

            buf_self[t] = s_t.cpu().numpy()
            buf_ent[t] = e_t.cpu().numpy()
            buf_mask[t] = m_t.cpu().numpy()
            buf_goal_sig[t] = active_sig.cpu().numpy()
            buf_goal_hint[t] = active_hint.cpu().numpy()
            buf_goal_null[t] = active_null.cpu().numpy()
            buf_goal_sk[t] = active_sk.cpu().numpy()
            buf_risk[t] = risk_sum.cpu().numpy()
            buf_act[t] = out["action"].cpu().numpy()
            buf_pre[t] = out["pre_tanh"].cpu().numpy()
            buf_fast_d[t] = out["fast_delta"].cpu().numpy()
            buf_lp[t] = out["log_prob"].cpu().numpy()
            buf_val[t] = out["value"].cpu().numpy()

            ws_w_np = out["workspace_weights"].cpu().numpy()
            pred_haz_np = out["pred_hazard_risk"].cpu().numpy()
            risk_sum = out["risk_summary"]

            act_np = buf_act[t]
            next_obs: list[WorldObservation] = []
            rew_l = np.zeros(n_env, dtype=np.float32)
            solved_step = [False] * n_env

            for i, e in enumerate(envs):
                no, ev = e.step(act_np[i])
                macro_left[i] -= 1
                ext_r = float(ev["puzzle_reward"])
                rew_l[i] = ext_r
                buf_next_self[t, i] = no.self_state
                buf_next_ent[t, i] = no.entities
                buf_next_mask[t, i] = no.entity_mask
                buf_haz[t, i] = 1.0 if ev["hit_hazard"] else 0.0
                buf_done[t, i] = 1.0 if ev["done"] else 0.0
                solved_step[i] = bool(ev["solved_puzzle"])

                seg_self[i].append(obs_l[i].self_state.copy())
                seg_ent[i].append(obs_l[i].entities.copy())
                seg_mask[i].append(obs_l[i].entity_mask.copy())
                seg_act[i].append(act_np[i].copy())
                seg_ext_r[i].append(ext_r)

                if ev["pushed_block"] and not ev["switch_open"] and seg_milestones[i] == "routine":
                    seg_milestones[i] = "block_push"
                if ev["just_opened_switch"]:
                    seg_milestones[i] = "switch_open"
                    cur_switch[i] = True
                if ev["just_crossed_gate"]:
                    seg_milestones[i] = "gate_cross"
                if (ev["just_opened_switch"] or ev["just_crossed_gate"]) and not ev["done"]:
                    macro_left[i] = 0
                if ev["solved_puzzle"]:
                    seg_milestones[i] = "vault_solve"

                # Track Global Workspace attention distribution in stress vs calm states.
                if ev["hit_hazard"] or e.energy < 0.45:
                    ws_stress_weights.append(ws_w_np[i])
                elif not ev["hit_obstacle"] and e.energy >= 0.65:
                    ws_calm_weights.append(ws_w_np[i])

                if cycle > max(10, cfg.train_cycles - 20):
                    calib_probs.append(float(pred_haz_np[i]))
                    calib_targets.append(1.0 if ev["hit_hazard"] else 0.0)

                next_obs.append(no)

            if brain.use_plasticity:
                brain.plastic_head.apply_neuromodulator(
                    reward=torch.from_numpy(rew_l).to(device),
                    surprise=out["epistemic_uncertainty"],
                    done=torch.from_numpy(buf_done[t]).to(device),
                )

            # Intrinsic Feudal subgoal progress bonus ONLY for low-level worker convergence.
            ns_t, ne_t, nm_t = _batch_obs_to_tensors(next_obs, device)
            with torch.no_grad():
                _, next_hint = brain.manager.resolve_goal_context(
                    ne_t, nm_t, active_sig, active_hint, active_null, active_sk
                )
                next_goal_dist = torch.linalg.norm(next_hint, dim=-1).cpu().numpy()

            for i, e in enumerate(envs):
                active_valid = (not bool(active_null[i].item())) and (buf_done[t, i] < 0.5)
                goal_prog_world = (
                    float(prev_goal_dist[i] - next_goal_dist[i]) * wcfg.vision_radius
                    if active_valid
                    else 0.0
                )
                buf_rew_worker[t, i] = rew_l[i] + cfg.worker_goal_intrinsic_coef * np.clip(
                    goal_prog_world, -0.5, 0.5
                )

                if buf_done[t, i] > 0.5:
                    done_tr = _finish_macro(i, 0.0, True)
                    if done_tr is not None:
                        env_macro_traces[i].append(done_tr)
                    ep_solved.append(1 if solved_step[i] else 0)
                    ep_switch.append(1 if cur_switch[i] else 0)
                    ep_steps_list.append(int(e.episode_steps))
                    cur_switch[i] = False
                    macro_left[i] = 0
                    risk_sum[i].zero_()
                    next_obs[i] = e.reset()
                elif seg_milestones[i] in ("switch_open", "gate_cross"):
                    macro_left[i] = 0

            obs_l = next_obs

        # Record episode completions cleanly via ev["solved_puzzle"] instead of reward threshold above!
        # Let's make sure fast plasticity applies safely too:
        flat = t_len * n_env
        self_f_t = torch.from_numpy(buf_self.reshape(flat, SELF_STATE_DIM)).to(device)
        ent_f_t = torch.from_numpy(buf_ent.reshape(flat, wcfg.max_visible_entities, ENTITY_FEAT_DIM)).to(device)
        mask_f_t = torch.from_numpy(buf_mask.reshape(flat, wcfg.max_visible_entities)).to(device)
        ns_f_t = torch.from_numpy(buf_next_self.reshape(flat, SELF_STATE_DIM)).to(device)
        ne_f_t = torch.from_numpy(buf_next_ent.reshape(flat, wcfg.max_visible_entities, ENTITY_FEAT_DIM)).to(device)
        nm_f_t = torch.from_numpy(buf_next_mask.reshape(flat, wcfg.max_visible_entities)).to(device)
        act_f_t = torch.from_numpy(buf_act.reshape(flat, ACTION_DIM)).to(device)

        with torch.no_grad():
            lat_f = brain.encode(self_f_t, ent_f_t, mask_f_t, update_usage=False)
            _, pred_ns, pred_r, _, _ = brain.world_model.forward_step(lat_f, act_f_t)
            rew_f_t = torch.from_numpy(buf_rew_worker.reshape(flat)).to(device)
            wm_surp_t = (pred_ns - ns_f_t).pow(2).mean(dim=-1) + (pred_r - rew_f_t).pow(2)
            brain.self_model.observe_familiar_entities(ent_f_t, mask_f_t)

        # Compute full SMDP GAE over each env's macro trace and update Manager BEFORE encoder moves.
        s_last, e_last, m_last = _batch_obs_to_tensors(obs_l, device)
        with torch.no_grad():
            g_last, _ = brain.manager.resolve_goal_context(
                e_last, m_last, active_sig, active_hint, active_null, active_sk
            )
            last_lat = brain.encode(s_last, e_last, m_last, update_usage=False)
            _, next_val_t, _, _ = brain.forward_workspace_and_worker(
                last_lat, s_last, g_last, risk_summary=risk_sum
            )
            tail_mgr_vals = brain.manager.select_macro_option(
                last_lat, s_last, e_last, m_last
            )["macro_value"].cpu().numpy()

        macro_transitions: list[dict[str, Any]] = []
        for i in range(n_env):
            tr_list = env_macro_traces[i]
            if not tr_list:
                continue
            gae = 0.0
            next_v = float(tail_mgr_vals[i])
            for tr in reversed(tr_list):
                gk = cfg.gamma ** tr["len"]
                non_term = 0.0 if tr["done"] else 1.0
                delta = tr["r_macro"] + gk * non_term * next_v - tr["val"]
                gae = delta + gk * 0.90 * non_term * gae
                tr["adv"] = gae
                tr["ret"] = gae + tr["val"]
                next_v = tr["val"]
            macro_transitions.extend(tr_list)

        if len(macro_transitions) >= 8:
            ms = torch.from_numpy(np.stack([m["self_s"] for m in macro_transitions])).to(device)
            me = torch.from_numpy(np.stack([m["ent"] for m in macro_transitions])).to(device)
            mm = torch.from_numpy(np.stack([m["mask"] for m in macro_transitions])).to(device)
            m_slot = torch.tensor([m["slot"] for m in macro_transitions], dtype=torch.long, device=device)
            m_sk = torch.tensor([m["skill"] for m in macro_transitions], dtype=torch.long, device=device)
            m_old_lp = torch.tensor([m["old_lp"] for m in macro_transitions], dtype=torch.float32, device=device)
            m_ret = torch.tensor([m["ret"] for m in macro_transitions], dtype=torch.float32, device=device)
            m_adv = torch.tensor([m["adv"] for m in macro_transitions], dtype=torch.float32, device=device)
            m_adv = (m_adv - m_adv.mean()) / m_adv.std().clamp_min(1e-6)

            with torch.no_grad():
                m_lat_fixed = brain.encode(ms, me, mm, update_usage=False)
            n_m = ms.shape[0]
            m_bs = max(32, min(64, n_m))
            for _ in range(4):
                m_perm = torch.randperm(n_m, device=device)
                for st_i in range(0, n_m, m_bs):
                    mb = m_perm[st_i : st_i + m_bs]
                    new_mlp, m_ent, m_vpred, _ = brain.manager.evaluate_macro_options(
                        m_lat_fixed[mb], ms[mb], me[mb], mm[mb], m_slot[mb], m_sk[mb], explore_eps=cur_explore_eps
                    )
                    m_ratio = torch.exp(new_mlp - m_old_lp[mb])
                    mb_a = m_adv[mb]
                    m_p = -torch.min(
                        m_ratio * mb_a,
                        torch.clamp(m_ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_a,
                    ).mean()
                    m_loss = m_p + 0.5 * F.mse_loss(m_vpred, m_ret[mb]) - 0.016 * m_ent.mean()
                    optimizer_manager.zero_grad(set_to_none=True)
                    m_loss.backward()
                    torch.nn.utils.clip_grad_norm_(manager_params, 1.0)
                    optimizer_manager.step()

        adv_np, ret_np = _compute_gae(
            buf_rew_worker, buf_val, buf_done, next_val_t.cpu().numpy(), cfg.gamma, cfg.gae_lambda
        )

        w_gsig_t = torch.from_numpy(buf_goal_sig.reshape(flat, 8)).to(device)
        w_ghint_t = torch.from_numpy(buf_goal_hint.reshape(flat, 2)).to(device)
        w_gnull_t = torch.from_numpy(buf_goal_null.reshape(flat)).to(device)
        w_gsk_t = torch.from_numpy(buf_goal_sk.reshape(flat)).to(device)
        w_risk_t = torch.from_numpy(buf_risk.reshape(flat, 3)).to(device)
        w_pre_t = torch.from_numpy(buf_pre.reshape(flat, ACTION_DIM)).to(device)
        w_fd_t = torch.from_numpy(buf_fast_d.reshape(flat, ACTION_DIM)).to(device)
        w_old_lp_t = torch.from_numpy(buf_lp.reshape(flat)).to(device)
        w_haz_t = torch.from_numpy(buf_haz.reshape(flat)).to(device)
        w_ret_t = torch.from_numpy(ret_np.reshape(flat)).to(device)
        w_adv_t = torch.from_numpy(adv_np.reshape(flat)).to(device)
        w_adv_t = (w_adv_t - w_adv_t.mean()) / w_adv_t.std().clamp_min(1e-6)
        zero_lp_t = torch.zeros_like(w_haz_t)

        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(flat, device=device)
            for start in range(0, flat, cfg.minibatch_size):
                mb = perm[start : start + cfg.minibatch_size]
                mb_goal_ctx, _ = brain.manager.resolve_goal_context(
                    ent_f_t[mb],
                    mask_f_t[mb],
                    w_gsig_t[mb],
                    w_ghint_t[mb],
                    w_gnull_t[mb],
                    w_gsk_t[mb],
                )
                new_lp, ent_p, vals, m_lat, ws_v = brain.evaluate_worker_actions(
                    self_f_t[mb],
                    ent_f_t[mb],
                    mask_f_t[mb],
                    mb_goal_ctx,
                    w_risk_t[mb],
                    w_pre_t[mb],
                    fast_delta=w_fd_t[mb],
                )
                ratio = torch.exp(new_lp - w_old_lp_t[mb])
                mb_adv = w_adv_t[mb]
                p_loss = -torch.min(ratio * mb_adv, torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv).mean()
                v_loss = F.mse_loss(vals, w_ret_t[mb])
                wm_l, ent_l = _compute_world_and_entity_losses(
                    brain,
                    m_lat,
                    self_f_t[mb],
                    ent_f_t[mb],
                    mask_f_t[mb],
                    act_f_t[mb],
                    ns_f_t[mb],
                    ne_f_t[mb],
                    nm_f_t[mb],
                    rew_f_t[mb],
                    w_haz_t[mb],
                    zero_lp_t[mb],
                )
                sm_l = brain.self_model.compute_loss(
                    m_lat, ws_v, act_f_t[mb], wm_surp_t[mb], w_haz_t[mb]
                )
                loss = (
                    p_loss
                    + cfg.value_coef * v_loss
                    - cfg.entropy_coef * ent_p.mean()
                    + cfg.wm_coef * wm_l
                    + cfg.entity_pred_coef * ent_l
                    + cfg.self_model_coef * sm_l
                )
                optimizer_worker.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(base_worker_params, 1.0)
                torch.nn.utils.clip_grad_norm_(fast_goal_params, 1.0)
                optimizer_worker.step()

        _train_multistep_world_model(
            brain,
            optimizer_worker,
            buf_self,
            buf_ent,
            buf_mask,
            buf_act,
            buf_next_self,
            buf_rew_worker,
            buf_haz,
            buf_done,
            device,
        )

        # Sleep Skill Compression: cluster & distill recurring winning trajectories into sub-skills.
        _distill_sleep_skills(brain, optimizer_worker, optimizer_manager, skill_lib, cfg, device)

        if cycle % 15 == 0 or cycle == cfg.train_cycles:
            tail = slice(-40, None)
            r_sol = float(np.mean(ep_solved[tail])) if ep_solved else 0.0
            r_sw = float(np.mean(ep_switch[tail])) if ep_switch else 0.0
            sk_sum = skill_lib.summary()
            print(
                f"[hierarchical_brain {cycle}/{cfg.train_cycles}] train_solve={r_sol:.2f} "
                f"train_switch={r_sw:.2f} skills={sk_sum['distilled_skills']} "
                f"reuses={sk_sum['total_compressed_skill_reuses']}",
                flush=True,
            )

    elapsed = max(1e-6, time.perf_counter() - t_start)

    eval_metrics = evaluate_hierarchical_puzzles(brain, cfg.eval_episodes, device=device, seed=cfg.seed + 5000)
    self_model_probe = evaluate_self_model_and_traps(brain, calib_probs, calib_targets, device=device)

    out_dir = Path(cfg.snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_path = out_dir / "hierarchical_brain.pt"
    snapshot = BrainSnapshot(
        lifetime_id=f"{cfg.run_name}_hierarchical",
        step=cfg.train_cycles * cfg.rollout_steps * cfg.num_envs,
        regime_name="puzzle_hierarchy",
        model_state=brain.state_dict(),
        module_topology=brain.export_topology(),
        plasticity_state=brain.plastic_head.export_state(),
        rng_state=capture_rng_state(),
        metadata={"skill_library": skill_lib.export_state()},
    )
    save_snapshot(snapshot, snap_path)

    s_p, e_p, m_p = _batch_obs_to_tensors(obs_l, device)
    brain.eval()
    with torch.no_grad():
        lat_p = brain.encode(s_p, e_p, m_p, update_usage=False)
        zero_g = torch.zeros(n_env, cfg.goal_dim, device=device)
        ws_p, _ = brain.workspace(lat_p, s_p, zero_g)
        exp_act = brain.greedy_action_from_parts(lat_p, ws_p, zero_g)

    loaded = load_snapshot(snap_path)
    rebuilt = Stage5HierarchicalBrain.from_topology(loaded.module_topology).to(device)
    rebuilt.load_state_dict(loaded.model_state)
    rebuilt.plastic_head.load_state(loaded.plasticity_state)
    restore_rng_state(loaded.rng_state)
    rebuilt.eval()
    with torch.no_grad():
        r_lat = rebuilt.encode(s_p, e_p, m_p, update_usage=False)
        r_ws, _ = rebuilt.workspace(r_lat, s_p, zero_g)
        act_act = rebuilt.greedy_action_from_parts(r_lat, r_ws, zero_g)
    snap_diff = float((exp_act - act_act).abs().max().item())

    calm_mean = (
        np.mean(ws_calm_weights, axis=0).round(4).tolist() if ws_calm_weights else [0.25] * 4
    )
    stress_mean = (
        np.mean(ws_stress_weights, axis=0).round(4).tolist() if ws_stress_weights else [0.25] * 4
    )

    return {
        "label": "hierarchical_brain",
        "wall_seconds": round(elapsed, 2),
        "eval_puzzles": eval_metrics,
        "skill_compression": skill_lib.summary(),
        "self_model_probe": self_model_probe,
        "train_fast_frac": round(fast_total / max(1, fast_total + sim_total), 4),
        "train_sim_frac": round(sim_total / max(1, fast_total + sim_total), 4),
        "workspace_streams": list(WORKSPACE_STREAMS),
        "workspace_calm_weights": calm_mean,
        "workspace_stress_weights": stress_mean,
        "snapshot_max_abs_diff": snap_diff,
    }


def _run_flat_baseline_stage5(
    cfg: Stage5Config, device_override: str | None = None
) -> dict[str, Any]:
    """Run Flat 5-step Lookahead Stage4ModularBrain on identical PuzzlePhysics2DWorld budget."""
    seed_everything(cfg.seed)
    device = resolve_device(device_override or cfg.device)
    wcfg = _puzzle_world_cfg()

    envs = [PuzzlePhysics2DWorld(cfg=wcfg, seed=cfg.seed + i * 19) for i in range(cfg.num_envs)]
    obs_l = [e.reset() for e in envs]
    drives = HomeostaticDrives()

    brain = Stage4ModularBrain(
        num_envs=cfg.num_envs,
        d_model=cfg.d_model,
        latent_dim=cfg.latent_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        expert_hidden_dim=cfg.expert_hidden_dim,
        initial_experts=cfg.initial_experts,
        top_k=cfg.top_k,
        max_experts=cfg.initial_experts,
        wm_hidden=cfg.wm_hidden,
        use_plasticity=False,
    ).to(device)
    optimizer = torch.optim.AdamW(brain.parameters(), lr=cfg.lr)

    n_env = cfg.num_envs
    ep_solved: list[int] = []
    ep_switch: list[int] = []
    cur_switch = [False] * n_env
    t_start = time.perf_counter()

    for cycle in range(1, cfg.train_cycles + 1):
        t_len = cfg.rollout_steps
        buf_self = np.zeros((t_len, n_env, SELF_STATE_DIM), dtype=np.float32)
        buf_ent = np.zeros((t_len, n_env, wcfg.max_visible_entities, ENTITY_FEAT_DIM), dtype=np.float32)
        buf_mask = np.zeros((t_len, n_env, wcfg.max_visible_entities), dtype=bool)
        buf_next_self = np.zeros_like(buf_self)
        buf_next_ent = np.zeros_like(buf_ent)
        buf_next_mask = np.zeros_like(buf_mask)
        buf_act = np.zeros((t_len, n_env, ACTION_DIM), dtype=np.float32)
        buf_pre = np.zeros((t_len, n_env, ACTION_DIM), dtype=np.float32)
        buf_lp = np.zeros((t_len, n_env), dtype=np.float32)
        buf_val = np.zeros((t_len, n_env), dtype=np.float32)
        buf_rew = np.zeros((t_len, n_env), dtype=np.float32)
        buf_haz = np.zeros((t_len, n_env), dtype=np.float32)
        buf_done = np.zeros((t_len, n_env), dtype=np.float32)

        use_imag = cycle > cfg.self_model_warmup_cycles
        brain.train()

        for t in range(t_len):
            s_t, e_t, m_t = _batch_obs_to_tensors(obs_l, device)
            gates_np = np.array([drives.evaluate_state(e.energy, e.health)[1] for e in envs], dtype=np.float32)
            gate_t = torch.from_numpy(gates_np).to(device)
            act_t, pre_t, lp_t, val_t, _, _ = brain.act_with_imagination(
                s_t,
                e_t,
                m_t,
                play_gate=gate_t,
                horizon=5,
                num_candidates=cfg.deep_candidates,
                use_imagination=use_imag,
            )

            buf_self[t] = s_t.cpu().numpy()
            buf_ent[t] = e_t.cpu().numpy()
            buf_mask[t] = m_t.cpu().numpy()
            buf_act[t] = act_t.cpu().numpy()
            buf_pre[t] = pre_t.cpu().numpy()
            buf_lp[t] = lp_t.cpu().numpy()
            buf_val[t] = val_t.cpu().numpy()

            act_np = buf_act[t]
            next_obs: list[WorldObservation] = []
            for i, e in enumerate(envs):
                no, ev = e.step(act_np[i])
                buf_rew[t, i] = float(ev["puzzle_reward"])
                buf_next_self[t, i] = no.self_state
                buf_next_ent[t, i] = no.entities
                buf_next_mask[t, i] = no.entity_mask
                buf_haz[t, i] = 1.0 if ev["hit_hazard"] else 0.0
                buf_done[t, i] = 1.0 if ev["done"] else 0.0
                if ev["just_opened_switch"]:
                    cur_switch[i] = True
                if ev["done"]:
                    ep_solved.append(1 if ev["solved_puzzle"] else 0)
                    ep_switch.append(1 if cur_switch[i] else 0)
                    cur_switch[i] = False
                    no = e.reset()
                next_obs.append(no)
            obs_l = next_obs

        flat = t_len * n_env
        s_last, e_last, m_last = _batch_obs_to_tensors(obs_l, device)
        with torch.no_grad():
            _, _, _, next_val_t, _, _ = brain.act_with_imagination(
                s_last, e_last, m_last, play_gate=torch.zeros(n_env, device=device), use_imagination=False
            )
        adv_np, ret_np = _compute_gae(
            buf_rew, buf_val, buf_done, next_val_t.cpu().numpy(), cfg.gamma, cfg.gae_lambda
        )

        self_t = torch.from_numpy(buf_self.reshape(flat, SELF_STATE_DIM)).to(device)
        ent_t = torch.from_numpy(buf_ent.reshape(flat, wcfg.max_visible_entities, ENTITY_FEAT_DIM)).to(device)
        mask_t = torch.from_numpy(buf_mask.reshape(flat, wcfg.max_visible_entities)).to(device)
        ns_t = torch.from_numpy(buf_next_self.reshape(flat, SELF_STATE_DIM)).to(device)
        ne_t = torch.from_numpy(buf_next_ent.reshape(flat, wcfg.max_visible_entities, ENTITY_FEAT_DIM)).to(device)
        nm_t = torch.from_numpy(buf_next_mask.reshape(flat, wcfg.max_visible_entities)).to(device)
        act_t = torch.from_numpy(buf_act.reshape(flat, ACTION_DIM)).to(device)
        pre_t = torch.from_numpy(buf_pre.reshape(flat, ACTION_DIM)).to(device)
        old_lp_t = torch.from_numpy(buf_lp.reshape(flat)).to(device)
        rew_t = torch.from_numpy(buf_rew.reshape(flat)).to(device)
        haz_t = torch.from_numpy(buf_haz.reshape(flat)).to(device)
        ret_t = torch.from_numpy(ret_np.reshape(flat)).to(device)
        adv_t = torch.from_numpy(adv_np.reshape(flat)).to(device)
        adv_t = (adv_t - adv_t.mean()) / adv_t.std().clamp_min(1e-6)
        zero_lp = torch.zeros_like(haz_t)

        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(flat, device=device)
            for start in range(0, flat, cfg.minibatch_size):
                mb = perm[start : start + cfg.minibatch_size]
                new_lp, ent_p, vals, m_lat = brain.evaluate_actions(
                    self_t[mb], ent_t[mb], mask_t[mb], pre_t[mb]
                )
                ratio = torch.exp(new_lp - old_lp_t[mb])
                mb_adv = adv_t[mb]
                p_loss = -torch.min(ratio * mb_adv, torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv).mean()
                v_loss = F.mse_loss(vals, ret_t[mb])
                wm_l, ent_l = _compute_world_and_entity_losses(
                    brain,
                    m_lat,
                    self_t[mb],
                    ent_t[mb],
                    mask_t[mb],
                    act_t[mb],
                    ns_t[mb],
                    ne_t[mb],
                    nm_t[mb],
                    rew_t[mb],
                    haz_t[mb],
                    zero_lp[mb],
                )
                loss = p_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent_p.mean() + cfg.wm_coef * wm_l + cfg.entity_pred_coef * ent_l
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
                optimizer.step()

        _train_multistep_world_model(
            brain,
            optimizer,
            buf_self,
            buf_ent,
            buf_mask,
            buf_act,
            buf_next_self,
            buf_rew,
            buf_haz,
            buf_done,
            device,
        )

        if cycle % 15 == 0 or cycle == cfg.train_cycles:
            tail = slice(-40, None)
            r_sol = float(np.mean(ep_solved[tail])) if ep_solved else 0.0
            r_sw = float(np.mean(ep_switch[tail])) if ep_switch else 0.0
            print(
                f"[flat_baseline {cycle}/{cfg.train_cycles}] train_solve={r_sol:.2f} train_switch={r_sw:.2f}",
                flush=True,
            )

    elapsed = max(1e-6, time.perf_counter() - t_start)
    eval_metrics = evaluate_flat_puzzles(brain, cfg.eval_episodes, device=device, seed=cfg.seed + 5000)

    out_dir = Path(cfg.snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_path = out_dir / "flat_baseline.pt"
    save_snapshot(
        BrainSnapshot(
            lifetime_id=f"{cfg.run_name}_flat",
            step=cfg.train_cycles * cfg.rollout_steps * cfg.num_envs,
            regime_name="puzzle_flat",
            model_state=brain.state_dict(),
            module_topology=brain.export_topology(),
            rng_state=capture_rng_state(),
        ),
        snap_path,
    )

    return {
        "label": "flat_baseline",
        "wall_seconds": round(elapsed, 2),
        "eval_puzzles": eval_metrics,
    }


def run_stage5(cfg: Stage5Config) -> dict[str, Any]:
    """Benchmark Stage 5 Hierarchical+Workspace+SelfModel Brain vs. Flat 5-step Baseline."""
    if cfg.device == "auto" and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=2) as pool:
            r_hier = pool.apply_async(_run_hierarchical_stage5, (cfg, "cuda:0"))
            r_flat = pool.apply_async(_run_flat_baseline_stage5, (cfg, "cuda:1"))
            hier = r_hier.get()
            flat = r_flat.get()
    else:
        hier = _run_hierarchical_stage5(cfg)
        flat = _run_flat_baseline_stage5(cfg)

    h_solve = hier["eval_puzzles"]["solve_rate"]
    f_solve = flat["eval_puzzles"]["solve_rate"]
    sm = hier["self_model_probe"]
    sk = hier["skill_compression"]

    gate_passed = bool(
        hier["snapshot_max_abs_diff"] <= 1e-6
        and sk["distilled_skills"] >= 2
        and sk["total_compressed_skill_reuses"] > 0
        and h_solve >= 0.55
        and h_solve >= f_solve + 0.20
        and sm["hazard_risk_ece"] <= 0.15
        and sm["trap_pre_failure_auroc"] >= 0.75
        and sm["trap_flagged_before_hit_rate"] >= 0.70
        and sm["noisy_tv_false_trap_rate"] <= 0.15
    )

    out_dir = Path(cfg.snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "run_name": cfg.run_name,
        "device": str(resolve_device(cfg.device)),
        "gpus": gpu_inventory(),
        "hierarchical_brain": hier,
        "flat_baseline": flat,
        "stage5_gate_passed": gate_passed,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 5 Hierarchy, Skill Compression & Self-Model.")
    parser.add_argument("--config", type=str, default="configs/stage5_local.yaml")
    args = parser.parse_args()
    cfg = load_stage5_config(args.config)
    summary = run_stage5(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
