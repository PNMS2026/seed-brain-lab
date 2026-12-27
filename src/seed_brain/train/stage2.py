"""Stage 2 runner: World Model + Learning-Progress Curiosity vs Stage 1 Reactive Baseline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from seed_brain.brain.curiosity import LearningProgressCuriosity, match_next_entities_and_errors
from seed_brain.brain.drives import HomeostaticDrives
from seed_brain.brain.snapshot import (
    BrainSnapshot,
    capture_rng_state,
    load_snapshot,
    restore_rng_state,
    save_snapshot,
)
from seed_brain.brain.world_brain import ACTION_DIM, Stage2WorldModelBrain
from seed_brain.config import gpu_inventory, resolve_device
from seed_brain.train.smoke import seed_everything
from seed_brain.train.stage1 import (
    Stage1Config,
    SurpriseReplayBuffer,
    _batch_obs_to_tensors,
    _compute_gae,
    run_stage1,
)
from seed_brain.world.physics2d import (
    ENTITY_FEAT_DIM,
    SELF_STATE_DIM,
    EntityType,
    Physics2DWorld,
    PhysicsWorldConfig,
    WorldObservation,
)


@dataclass(frozen=True)
class Stage2Config:
    """Configuration for Stage 2 World-Model + Curiosity training and Stage 1 comparison."""

    run_name: str = "stage2_local"
    seed: int = 42
    device: str = "auto"
    num_envs: int = 16
    total_env_steps: int = 204800
    rollout_steps: int = 128
    sleep_every_cycles: int = 5
    sleep_steps: int = 4
    sleep_batch_size: int = 256
    fast_buffer_capacity: int = 4096
    d_model: int = 192
    latent_dim: int = 192
    num_heads: int = 4
    num_layers: int = 2
    wm_hidden: int = 256
    rollout_horizon: int = 4
    rollout_candidates: int = 6
    imagination_warmup_cycles: int = 30
    lp_reward_scale: float = 18.0
    lp_reward_clip: float = 0.25
    lp_weight_in_rollout: float = 0.5
    hazard_risk_weight: float = 1.8
    hazard_trigger_prob: float = 0.13
    hazard_min_drop: float = 0.03
    curiosity_min_gain: float = 0.015
    lr: float = 4e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_epochs: int = 4
    minibatch_size: int = 256
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    wm_coef: float = 0.4
    entity_pred_coef: float = 0.35
    run_reactive_baseline_comparison: bool = True
    snapshot_dir: str = "experiments/stage2_local"


def load_stage2_config(path: str | Path) -> Stage2Config:
    """Load Stage2Config from YAML."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return Stage2Config(**raw)


def _stage2_world_config() -> PhysicsWorldConfig:
    """Stage 2 world includes learnable block caches and 2 Noisy TV distractors."""
    return PhysicsWorldConfig(
        world_size=16.0,
        vision_radius=9.0,
        num_food=10,
        num_hazards=5,
        num_obstacles=4,
        num_blocks=3,
        num_noisy_tv=2,
        block_reveals_food=True,
        block_push_threshold=0.75,
        block_cache_cooldown=25,
    )


def _compute_world_and_entity_losses(
    brain: Stage2WorldModelBrain,
    latent: torch.Tensor,
    self_s: torch.Tensor,
    ent: torch.Tensor,
    mask: torch.Tensor,
    act: torch.Tensor,
    next_self: torch.Tensor,
    next_ent: torch.Tensor,
    next_mask: torch.Tensor,
    rew: torch.Tensor,
    haz: torch.Tensor,
    lp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute latent world-model loss and per-entity forward prediction loss."""
    pred_next_lat, pred_ns, pred_rew, pred_haz_logit, pred_lp = brain.world_model.forward_step(
        latent, act, detach_latent_for_transition=True
    )
    with torch.no_grad():
        target_next_lat = brain.encode(next_self, next_ent, next_mask)

    haz_pos_weight = torch.tensor(12.0, device=haz.device, dtype=haz.dtype)
    wm_loss = (
        F.mse_loss(pred_ns, next_self)
        + F.mse_loss(pred_rew, rew)
        + 0.4 * F.binary_cross_entropy_with_logits(pred_haz_logit, haz, pos_weight=haz_pos_weight)
        + 0.3 * F.mse_loss(pred_lp, lp)
        + 0.1 * F.mse_loss(pred_next_lat, target_next_lat)
    )

    pred_ent_cont = brain.entity_predictor(ent, self_s, act)
    per_slot_err, _, matched_valid = match_next_entities_and_errors(
        pred_ent_cont, ent, mask, next_ent, next_mask
    )
    denom = matched_valid.float().sum().clamp_min(1.0)
    entity_loss = per_slot_err.sum() / denom
    return wm_loss, entity_loss


def _wake_update_stage2(
    brain: Stage2WorldModelBrain,
    optimizer: torch.optim.Optimizer,
    cfg: Stage2Config,
    batch_tensors: dict[str, torch.Tensor],
) -> tuple[float, float, float]:
    """Run bounded online PPO + world-model + entity-predictor update."""
    total_samples = batch_tensors["self_s"].shape[0]
    adv = batch_tensors["adv"]
    adv = (adv - adv.mean()) / adv.std().clamp_min(1e-6)

    p_losses: list[float] = []
    wm_losses: list[float] = []
    ent_losses: list[float] = []

    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(total_samples, device=adv.device)
        for start in range(0, total_samples, cfg.minibatch_size):
            mb = perm[start : start + cfg.minibatch_size]
            new_lp, entropy, values, latent = brain.evaluate_actions(
                batch_tensors["self_s"][mb],
                batch_tensors["ent"][mb],
                batch_tensors["mask"][mb],
                batch_tensors["pre_tanh"][mb],
            )
            ratio = torch.exp(new_lp - batch_tensors["old_lp"][mb])
            mb_adv = adv[mb]
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values, batch_tensors["ret"][mb])

            wm_loss, ent_loss = _compute_world_and_entity_losses(
                brain,
                latent,
                batch_tensors["self_s"][mb],
                batch_tensors["ent"][mb],
                batch_tensors["mask"][mb],
                batch_tensors["act"][mb],
                batch_tensors["next_self"][mb],
                batch_tensors["next_ent"][mb],
                batch_tensors["next_mask"][mb],
                batch_tensors["rew"][mb],
                batch_tensors["haz"][mb],
                batch_tensors["lp"][mb],
            )

            loss = (
                policy_loss
                + cfg.value_coef * value_loss
                - cfg.entropy_coef * entropy.mean()
                + cfg.wm_coef * wm_loss
                + cfg.entity_pred_coef * ent_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
            optimizer.step()

            p_losses.append(float(policy_loss.item()))
            wm_losses.append(float(wm_loss.item()))
            ent_losses.append(float(ent_loss.item()))

    return float(np.mean(p_losses)), float(np.mean(wm_losses)), float(np.mean(ent_losses))


def _sleep_consolidation_stage2(
    brain: Stage2WorldModelBrain,
    optimizer: torch.optim.Optimizer,
    replay: SurpriseReplayBuffer,
    cfg: Stage2Config,
    device: torch.device,
) -> float:
    """Micro-sleep interleaved consolidation on high-surprise episodic memories."""
    if len(replay.items) < cfg.sleep_batch_size:
        return 0.0

    losses: list[float] = []
    for _ in range(cfg.sleep_steps):
        idx = np.random.randint(0, len(replay.items), size=cfg.sleep_batch_size)
        picked = [replay.items[i] for i in idx]
        self_s = torch.from_numpy(np.stack([p["self_s"] for p in picked])).to(device)
        ent = torch.from_numpy(np.stack([p["ent"] for p in picked])).to(device)
        mask = torch.from_numpy(np.stack([p["mask"] for p in picked])).to(device)
        act = torch.from_numpy(np.stack([p["act"] for p in picked])).to(device)
        next_self = torch.from_numpy(np.stack([p["next_self"] for p in picked])).to(device)
        next_ent = torch.from_numpy(np.stack([p["next_ent"] for p in picked])).to(device)
        next_mask = torch.from_numpy(np.stack([p["next_mask"] for p in picked])).to(device)
        rew = torch.tensor([p["rew"] for p in picked], dtype=torch.float32, device=device)
        ret = torch.tensor([p["ret"] for p in picked], dtype=torch.float32, device=device)
        haz = torch.tensor([p.get("haz", 0.0) for p in picked], dtype=torch.float32, device=device)
        lp = torch.tensor([p.get("lp", 0.0) for p in picked], dtype=torch.float32, device=device)

        latent = brain.encode(self_s, ent, mask)
        value = brain.value_from_latent(latent)
        wm_loss, ent_loss = _compute_world_and_entity_losses(
            brain, latent, self_s, ent, mask, act, next_self, next_ent, next_mask, rew, haz, lp
        )
        loss = wm_loss + ent_loss + 0.5 * F.mse_loss(value, ret)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 0.5)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def _train_multistep_world_model(
    brain: Stage2WorldModelBrain,
    optimizer: torch.optim.Optimizer,
    buf_self: np.ndarray,
    buf_ent: np.ndarray,
    buf_mask: np.ndarray,
    buf_act: np.ndarray,
    buf_next_self: np.ndarray,
    buf_rew: np.ndarray,
    buf_haz: np.ndarray,
    buf_done: np.ndarray,
    device: torch.device,
    unroll_steps: int = 3,
    batch_size: int = 256,
) -> float:
    """Train LatentWorldModel over multi-step unrolled chunks so H-step rollouts stay accurate."""
    t_len, n_env, _ = buf_self.shape
    if t_len <= unroll_steps:
        return 0.0

    # Sample starting indices (t, e) that do not cross an episode done boundary.
    max_t = t_len - unroll_steps
    cand_t: list[int] = []
    cand_e: list[int] = []
    for t in range(max_t):
        for e in range(n_env):
            if np.all(buf_done[t : t + unroll_steps - 1, e] < 0.5):
                cand_t.append(t)
                cand_e.append(e)
    if not cand_t:
        return 0.0

    idx = np.random.randint(0, len(cand_t), size=min(batch_size, len(cand_t)))
    sel_t = np.array([cand_t[i] for i in idx])
    sel_e = np.array([cand_e[i] for i in idx])

    s0 = torch.from_numpy(buf_self[sel_t, sel_e]).to(device)
    e0 = torch.from_numpy(buf_ent[sel_t, sel_e]).to(device)
    m0 = torch.from_numpy(buf_mask[sel_t, sel_e]).to(device)
    z = brain.encode(s0, e0, m0).detach()

    haz_pos_weight = torch.tensor(12.0, device=device)
    total_loss = torch.tensor(0.0, device=device)
    for h in range(unroll_steps):
        a_h = torch.from_numpy(buf_act[sel_t + h, sel_e]).to(device)
        ns_h = torch.from_numpy(buf_next_self[sel_t + h, sel_e]).to(device)
        r_h = torch.from_numpy(buf_rew[sel_t + h, sel_e]).to(device)
        haz_h = torch.from_numpy(buf_haz[sel_t + h, sel_e]).to(device)

        z, pred_ns, pred_r, pred_haz_logit, _ = brain.world_model.forward_step(
            z, a_h, detach_latent_for_transition=False
        )
        total_loss = total_loss + (
            F.mse_loss(pred_ns, ns_h)
            + F.mse_loss(pred_r, r_h)
            + 0.4
            * F.binary_cross_entropy_with_logits(pred_haz_logit, haz_h, pos_weight=haz_pos_weight)
        )

    loss = total_loss / unroll_steps
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(brain.world_model.parameters(), 1.0)
    optimizer.step()
    return float(loss.item())


def run_stage2(cfg: Stage2Config) -> dict[str, Any]:
    """Run Stage 2 never-frozen World-Model + Learning-Progress Curiosity brain."""
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    world_cfg = _stage2_world_config()

    envs = [Physics2DWorld(cfg=world_cfg, seed=cfg.seed + i * 17) for i in range(cfg.num_envs)]
    obs_list = [env.reset() for env in envs]
    drives = HomeostaticDrives()
    curiosity = LearningProgressCuriosity(seed=cfg.seed)

    brain = Stage2WorldModelBrain(
        d_model=cfg.d_model,
        latent_dim=cfg.latent_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        wm_hidden=cfg.wm_hidden,
    ).to(device)
    param_count = sum(p.numel() for p in brain.parameters())
    optimizer = torch.optim.AdamW(brain.parameters(), lr=cfg.lr)
    replay = SurpriseReplayBuffer(capacity=cfg.fast_buffer_capacity)

    steps_per_cycle = cfg.rollout_steps * cfg.num_envs
    num_cycles = max(1, cfg.total_env_steps // steps_per_cycle)

    episode_lengths: list[int] = []
    episode_food: list[int] = []
    episode_caches: list[int] = []
    episode_hazards: list[int] = []
    running_food = [0] * cfg.num_envs
    running_caches = [0] * cfg.num_envs
    running_hazards = [0] * cfg.num_envs

    safe_block_near_steps = 0
    safe_noisy_near_steps = 0
    safe_total_steps = 0
    block_pushes = 0
    total_hazard_overrides = 0
    total_curiosity_overrides = 0
    lp_block_history: list[float] = []
    lp_noisy_history: list[float] = []
    wm_losses: list[float] = []
    ent_losses: list[float] = []

    t_start = time.perf_counter()

    for cycle in range(1, num_cycles + 1):
        t_len, n_env = cfg.rollout_steps, cfg.num_envs
        buf_self = np.zeros((t_len, n_env, SELF_STATE_DIM), dtype=np.float32)
        buf_ent = np.zeros((t_len, n_env, world_cfg.max_visible_entities, ENTITY_FEAT_DIM), dtype=np.float32)
        buf_mask = np.zeros((t_len, n_env, world_cfg.max_visible_entities), dtype=bool)
        buf_next_self = np.zeros_like(buf_self)
        buf_next_ent = np.zeros_like(buf_ent)
        buf_next_mask = np.zeros_like(buf_mask)
        buf_act = np.zeros((t_len, n_env, ACTION_DIM), dtype=np.float32)
        buf_pre = np.zeros((t_len, n_env, ACTION_DIM), dtype=np.float32)
        buf_lp = np.zeros((t_len, n_env), dtype=np.float32)
        buf_val = np.zeros((t_len, n_env), dtype=np.float32)
        buf_ext_rew = np.zeros((t_len, n_env), dtype=np.float32)
        buf_play_gate = np.zeros((t_len, n_env), dtype=np.float32)
        buf_haz = np.zeros((t_len, n_env), dtype=np.float32)
        buf_done = np.zeros((t_len, n_env), dtype=np.float32)

        use_imag = cycle > cfg.imagination_warmup_cycles
        brain.train()

        for t in range(t_len):
            s_t, e_t, m_t = _batch_obs_to_tensors(obs_list, device)
            gates_np = np.array(
                [drives.evaluate_state(env.energy, env.health)[1] for env in envs], dtype=np.float32
            )
            gate_t = torch.from_numpy(gates_np).to(device)

            act_t, pre_t, lp_t, val_t, _ = brain.act_with_imagination(
                s_t,
                e_t,
                m_t,
                play_gate=gate_t,
                horizon=cfg.rollout_horizon,
                num_candidates=cfg.rollout_candidates,
                use_imagination=use_imag,
                gamma=cfg.gamma,
                lp_weight=cfg.lp_weight_in_rollout,
                hazard_risk_weight=cfg.hazard_risk_weight,
                hazard_trigger_prob=cfg.hazard_trigger_prob,
                hazard_min_drop=cfg.hazard_min_drop,
                curiosity_min_gain=cfg.curiosity_min_gain,
            )
            if use_imag:
                total_hazard_overrides += brain.last_hazard_overrides
                total_curiosity_overrides += brain.last_curiosity_overrides
            act_np = act_t.cpu().numpy()
            next_obs_list: list[WorldObservation] = []

            for i, env in enumerate(envs):
                prev_e, prev_h = env.energy, env.health
                buf_self[t, i] = obs_list[i].self_state
                buf_ent[t, i] = obs_list[i].entities
                buf_mask[t, i] = obs_list[i].entity_mask

                next_obs, ev = env.step(act_np[i])
                drive_info = drives.step_drive(prev_e, prev_h, ev)
                running_food[i] += int(ev["ate_food"])
                running_caches[i] += int(ev["uncovered_cache"])
                if ev["hit_hazard"]:
                    running_hazards[i] += 1
                if ev["pushed_block"]:
                    block_pushes += 1

                if drive_info.play_curiosity_gate >= 0.5:
                    safe_total_steps += 1
                    if ev["near_block"]:
                        safe_block_near_steps += 1
                    if ev["near_noisy_tv"]:
                        safe_noisy_near_steps += 1

                done = bool(ev["died"] or ev["timed_out"])
                buf_ext_rew[t, i] = drive_info.reward
                buf_play_gate[t, i] = drive_info.play_curiosity_gate
                buf_haz[t, i] = 1.0 if ev["hit_hazard"] else 0.0
                buf_done[t, i] = 1.0 if done else 0.0

                buf_next_self[t, i] = next_obs.self_state
                buf_next_ent[t, i] = next_obs.entities
                buf_next_mask[t, i] = next_obs.entity_mask

                if done:
                    episode_lengths.append(int(ev["episode_steps"]))
                    episode_food.append(running_food[i])
                    episode_caches.append(running_caches[i])
                    episode_hazards.append(running_hazards[i])
                    running_food[i] = 0
                    running_caches[i] = 0
                    running_hazards[i] = 0
                    next_obs = env.reset()

                next_obs_list.append(next_obs)

            buf_act[t] = act_np
            buf_pre[t] = pre_t.cpu().numpy()
            buf_lp[t] = lp_t.cpu().numpy()
            buf_val[t] = val_t.cpu().numpy()
            obs_list = next_obs_list

        # Compute per-step entity prediction error & learning-progress curiosity across the rollout.
        flat = t_len * n_env
        self_flat_t = torch.from_numpy(buf_self.reshape(flat, SELF_STATE_DIM)).to(device)
        ent_flat_t = torch.from_numpy(
            buf_ent.reshape(flat, world_cfg.max_visible_entities, ENTITY_FEAT_DIM)
        ).to(device)
        mask_flat_t = torch.from_numpy(buf_mask.reshape(flat, world_cfg.max_visible_entities)).to(
            device
        )
        act_flat_t = torch.from_numpy(buf_act.reshape(flat, ACTION_DIM)).to(device)
        next_self_flat_t = torch.from_numpy(buf_next_self.reshape(flat, SELF_STATE_DIM)).to(device)
        next_ent_flat_t = torch.from_numpy(
            buf_next_ent.reshape(flat, world_cfg.max_visible_entities, ENTITY_FEAT_DIM)
        ).to(device)
        next_mask_flat_t = torch.from_numpy(
            buf_next_mask.reshape(flat, world_cfg.max_visible_entities)
        ).to(device)

        with torch.no_grad():
            pred_ent_flat = brain.entity_predictor(ent_flat_t, self_flat_t, act_flat_t)
            per_slot_err, _, valid_match = match_next_entities_and_errors(
                pred_ent_flat, ent_flat_t, mask_flat_t, next_ent_flat_t, next_mask_flat_t
            )
            lat_flat = brain.encode(self_flat_t, ent_flat_t, mask_flat_t)
            _, pred_ns, pred_r, _, _ = brain.world_model.forward_step(lat_flat, act_flat_t)
            wm_surprise_np = (
                (pred_ns - next_self_flat_t).pow(2).mean(dim=-1)
                + (pred_r - torch.from_numpy(buf_ext_rew.reshape(flat)).to(device)).pow(2)
            ).cpu().numpy()

        # Update LearningProgressCuriosity sequentially across t so cluster EMAs reflect real time.
        per_slot_err_np = per_slot_err.cpu().numpy().reshape(t_len, n_env, -1)
        valid_match_np = valid_match.cpu().numpy().reshape(t_len, n_env, -1)
        buf_lp_rew = np.zeros((t_len, n_env), dtype=np.float32)

        for t in range(t_len):
            step_lp, lp_tel = curiosity.step_and_score(
                buf_ent[t], buf_mask[t], per_slot_err_np[t], valid_match_np[t]
            )
            buf_lp_rew[t] = step_lp
            lp_block_history.append(lp_tel[f"lp_type_{int(EntityType.BLOCK)}"])
            lp_noisy_history.append(lp_tel[f"lp_type_{int(EntityType.NOISY_TV)}"])

        # Homeostatic Drive Switching gates bounded curiosity by play_curiosity_gate.
        lp_bonus = np.clip(cfg.lp_reward_scale * buf_lp_rew, 0.0, cfg.lp_reward_clip)
        total_rew = buf_ext_rew + buf_play_gate * lp_bonus

        s_last, e_last, m_last = _batch_obs_to_tensors(obs_list, device)
        with torch.no_grad():
            _, _, _, next_val_t, _ = brain.act_with_imagination(
                s_last,
                e_last,
                m_last,
                play_gate=torch.zeros(n_env, device=device),
                use_imagination=False,
            )
        adv_np, ret_np = _compute_gae(
            total_rew, buf_val, buf_done, next_val_t.cpu().numpy(), cfg.gamma, cfg.gae_lambda
        )

        wake_tensors = {
            "self_s": self_flat_t,
            "ent": ent_flat_t,
            "mask": mask_flat_t,
            "next_self": next_self_flat_t,
            "next_ent": next_ent_flat_t,
            "next_mask": next_mask_flat_t,
            "act": act_flat_t,
            "pre_tanh": torch.from_numpy(buf_pre.reshape(flat, ACTION_DIM)).to(device),
            "old_lp": torch.from_numpy(buf_lp.reshape(flat)).to(device),
            "rew": torch.from_numpy(buf_ext_rew.reshape(flat)).to(device),
            "haz": torch.from_numpy(buf_haz.reshape(flat)).to(device),
            "lp": torch.from_numpy(lp_bonus.reshape(flat)).to(device),
            "ret": torch.from_numpy(ret_np.reshape(flat)).to(device),
            "adv": torch.from_numpy(adv_np.reshape(flat)).to(device),
        }
        _, wm_loss, ent_loss = _wake_update_stage2(brain, optimizer, cfg, wake_tensors)
        _train_multistep_world_model(
            brain,
            optimizer,
            buf_self,
            buf_ent,
            buf_mask,
            buf_act,
            buf_next_self,
            buf_ext_rew,
            buf_haz,
            buf_done,
            device,
        )
        wm_losses.append(wm_loss)
        ent_losses.append(ent_loss)

        # Store high-surprise transitions including hazard & learning-progress labels for sleep.
        n_keep = max(1, flat // 4)
        top_idx = np.argsort(wm_surprise_np)[-n_keep:]
        self_flat_np = buf_self.reshape(flat, SELF_STATE_DIM)
        ent_flat_np = buf_ent.reshape(flat, world_cfg.max_visible_entities, ENTITY_FEAT_DIM)
        mask_flat_np = buf_mask.reshape(flat, world_cfg.max_visible_entities)
        act_flat_np = buf_act.reshape(flat, ACTION_DIM)
        ns_flat_np = buf_next_self.reshape(flat, SELF_STATE_DIM)
        ne_flat_np = buf_next_ent.reshape(flat, world_cfg.max_visible_entities, ENTITY_FEAT_DIM)
        nm_flat_np = buf_next_mask.reshape(flat, world_cfg.max_visible_entities)
        rew_flat_np = buf_ext_rew.reshape(flat)
        ret_flat_np = ret_np.reshape(flat)
        haz_flat_np = buf_haz.reshape(flat)
        lp_flat_np = lp_bonus.reshape(flat)

        for idx in top_idx:
            replay.items.append(
                {
                    "self_s": self_flat_np[idx].astype(np.float32),
                    "ent": ent_flat_np[idx].astype(np.float32),
                    "mask": mask_flat_np[idx].astype(bool),
                    "act": act_flat_np[idx].astype(np.float32),
                    "next_self": ns_flat_np[idx].astype(np.float32),
                    "next_ent": ne_flat_np[idx].astype(np.float32),
                    "next_mask": nm_flat_np[idx].astype(bool),
                    "rew": float(rew_flat_np[idx]),
                    "ret": float(ret_flat_np[idx]),
                    "haz": float(haz_flat_np[idx]),
                    "lp": float(lp_flat_np[idx]),
                    "surprise": float(wm_surprise_np[idx]),
                }
            )

        if cycle % cfg.sleep_every_cycles == 0:
            _sleep_consolidation_stage2(brain, optimizer, replay, cfg, device)

        if cycle % 10 == 0 or cycle == num_cycles:
            tail = slice(-20, None)
            r_surv = float(np.mean(episode_lengths[tail])) if episode_lengths else 0.0
            r_steps = max(1, int(np.sum(episode_lengths[tail]))) if episode_lengths else 1
            r_caches = float(np.sum(episode_caches[tail]) * 1000.0 / r_steps) if episode_caches else 0.0
            r_haz = float(np.sum(episode_hazards[tail]) * 1000.0 / r_steps) if episode_hazards else 0.0
            print(
                f"[stage2 cycle {cycle}/{num_cycles}] surv={r_surv:.1f} "
                f"caches_1k={r_caches:.2f} haz_1k={r_haz:.2f} "
                f"wm_loss={wm_loss:.4f} ent_loss={ent_loss:.4f}",
                flush=True,
            )

    elapsed = max(1e-6, time.perf_counter() - t_start)
    total_steps_run = num_cycles * steps_per_cycle

    q = max(1, len(episode_lengths) // 4)
    late_steps = max(1, int(np.sum(episode_lengths[-q:])))
    late_surv = float(np.mean(episode_lengths[-q:]))
    late_food_1k = float(np.sum(episode_food[-q:]) * 1000.0 / late_steps)
    late_caches_1k = float(np.sum(episode_caches[-q:]) * 1000.0 / late_steps)
    late_hazards_1k = float(np.sum(episode_hazards[-q:]) * 1000.0 / late_steps)

    # Normalize dwell rate per entity so BLOCK (3) vs NOISY_TV (2) comparison is completely fair.
    safe_denom = max(1, safe_total_steps)
    block_dwell_per_entity = (safe_block_near_steps / safe_denom) / max(1, world_cfg.num_blocks)
    noisy_dwell_per_entity = (safe_noisy_near_steps / safe_denom) / max(1, world_cfg.num_noisy_tv)

    mean_lp_block = float(np.mean(lp_block_history)) if lp_block_history else 0.0
    mean_lp_noisy = float(np.mean(lp_noisy_history)) if lp_noisy_history else 0.0

    # Save & verify BrainSnapshot round-trip including curiosity_state.
    out_dir = Path(cfg.snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_path = out_dir / "stage2_world_brain.pt"
    snapshot = BrainSnapshot(
        lifetime_id=cfg.run_name,
        step=total_steps_run,
        regime_name="physics2d_stage2",
        model_state=brain.state_dict(),
        module_topology=brain.export_topology(),
        fast_buffer=replay.export_list(),
        drives_state=drives.export_state(),
        curiosity_state=curiosity.export_state(),
        rng_state=capture_rng_state(),
        metadata={"param_count": param_count, "device": str(device)},
    )
    save_snapshot(snapshot, snap_path)

    s_p, e_p, m_p = _batch_obs_to_tensors(obs_list, device)
    brain.eval()
    with torch.no_grad():
        exp_lat = brain.encode(s_p, e_p, m_p)
        exp_act = brain.greedy_action_from_latent(exp_lat)
        exp_val = brain.value_from_latent(exp_lat)

    loaded = load_snapshot(snap_path)
    restored = Stage2WorldModelBrain.from_topology(loaded.module_topology).to(device)
    restored.load_state_dict(loaded.model_state)
    restored_curiosity = LearningProgressCuriosity(seed=cfg.seed)
    restored_curiosity.load_state(loaded.curiosity_state)
    restore_rng_state(loaded.rng_state)

    restored.eval()
    with torch.no_grad():
        act_lat = restored.encode(s_p, e_p, m_p)
        act_act = restored.greedy_action_from_latent(act_lat)
        act_val = restored.value_from_latent(act_lat)

    snap_diff = float(
        max((exp_act - act_act).abs().max().item(), (exp_val - act_val).abs().max().item())
    )
    if snap_diff > 1e-6:
        raise AssertionError(f"Stage 2 snapshot parity failed: diff={snap_diff}")

    metrics: dict[str, Any] = {
        "run_name": cfg.run_name,
        "device": str(device),
        "gpus": gpu_inventory(),
        "param_count": param_count,
        "total_steps_run": total_steps_run,
        "wall_seconds": round(elapsed, 2),
        "train_env_steps_per_sec": round(total_steps_run / elapsed, 1),
        "live_late_survival_steps": round(late_surv, 2),
        "live_late_food_per_1k": round(late_food_1k, 2),
        "live_late_caches_per_1k": round(late_caches_1k, 2),
        "live_late_hazards_per_1k": round(late_hazards_1k, 2),
        "total_block_pushes": block_pushes,
        "rollout_hazard_overrides": total_hazard_overrides,
        "rollout_curiosity_overrides": total_curiosity_overrides,
        "safe_block_dwell_per_entity": round(block_dwell_per_entity, 5),
        "safe_noisy_tv_dwell_per_entity": round(noisy_dwell_per_entity, 5),
        "mean_lp_block": round(mean_lp_block, 6),
        "mean_lp_noisy_tv": round(mean_lp_noisy, 6),
        "final_wm_loss": round(wm_losses[-1], 5) if wm_losses else None,
        "final_entity_pred_loss": round(ent_losses[-1], 5) if ent_losses else None,
        "snapshot_max_abs_diff": snap_diff,
    }

    if cfg.run_reactive_baseline_comparison:
        # Run Stage 1 reactive agent on the exact same Stage 2 world config for a fair comparison.
        reactive_cfg = Stage1Config(
            run_name=f"{cfg.run_name}_reactive_baseline",
            seed=cfg.seed,
            device=cfg.device,
            num_envs=cfg.num_envs,
            total_env_steps=cfg.total_env_steps,
            rollout_steps=cfg.rollout_steps,
            sleep_every_cycles=cfg.sleep_every_cycles,
            sleep_steps=cfg.sleep_steps,
            sleep_batch_size=cfg.sleep_batch_size,
            fast_buffer_capacity=cfg.fast_buffer_capacity,
            d_model=cfg.d_model,
            latent_dim=cfg.latent_dim,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_layers,
            lr=cfg.lr,
            minibatch_size=cfg.minibatch_size,
            random_eval_steps=5000,
            snapshot_dir=str(out_dir / "reactive_baseline"),
        )
        reactive_metrics = run_stage1(reactive_cfg, world_cfg=world_cfg)
        metrics["reactive_baseline"] = reactive_metrics
        metrics["stage2_gate_passed"] = bool(
            snap_diff <= 1e-6
            and mean_lp_block > mean_lp_noisy
            and block_dwell_per_entity > noisy_dwell_per_entity
            and late_hazards_1k < reactive_metrics["live_late_hazards_per_1k"]
            and late_caches_1k > reactive_metrics["live_late_caches_per_1k"]
            and late_surv >= reactive_metrics["live_late_survival_steps"] * 0.95
        )
    else:
        metrics["stage2_gate_passed"] = bool(
            snap_diff <= 1e-6 and mean_lp_block >= mean_lp_noisy
        )

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2 World-Model + Curiosity Brain.")
    parser.add_argument("--config", type=str, default="configs/stage2_local.yaml")
    args = parser.parse_args()
    cfg = load_stage2_config(args.config)
    metrics = run_stage2(cfg)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
