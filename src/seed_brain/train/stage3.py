"""Stage 3 Zero-Forgetting Continual Learning across sequential Regimes (A -> B -> C -> A)."""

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
from seed_brain.brain.memory import EpisodicMemorySystem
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
from seed_brain.train.stage1 import _batch_obs_to_tensors, _compute_gae
from seed_brain.train.stage2 import (
    _compute_world_and_entity_losses,
    _stage2_world_config,
    _train_multistep_world_model,
)
from seed_brain.world.physics2d import ENTITY_FEAT_DIM, SELF_STATE_DIM, WorldObservation
from seed_brain.world.regimes import DEFAULT_REGIMES, RegimePhysics2DWorld


@dataclass(frozen=True)
class Stage3Config:
    """Configuration for Stage 3 Continual Learning (`A -> B -> C -> Return A`)."""

    run_name: str = "stage3_local"
    seed: int = 42
    device: str = "auto"
    num_envs: int = 16
    rollout_steps: int = 128
    cycles_per_regime: int = 50
    return_eval_cycles: int = 12
    fast_buffer_capacity: int = 2048
    reservoir_capacity: int = 8192
    consolidation_steps_per_cycle: int = 3
    consolidation_batch_size: int = 256
    consolidation_policy_coef: float = 3.0
    consolidation_value_coef: float = 0.6
    surprise_sleep_multiplier: float = 1.6
    d_model: int = 192
    latent_dim: int = 192
    num_heads: int = 4
    num_layers: int = 2
    wm_hidden: int = 256
    rollout_horizon: int = 4
    rollout_candidates: int = 6
    imagination_warmup_cycles: int = 25
    lp_reward_scale: float = 14.0
    lp_reward_clip: float = 0.20
    lp_weight_in_rollout: float = 0.5
    hazard_risk_weight: float = 1.8
    hazard_trigger_prob: float = 0.13
    hazard_min_drop: float = 0.03
    curiosity_min_gain: float = 0.015
    lr: float = 4e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_epochs: int = 3
    minibatch_size: int = 256
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    wm_coef: float = 0.4
    entity_pred_coef: float = 0.35
    snapshot_dir: str = "experiments/stage3_local"


def load_stage3_config(path: str | Path) -> Stage3Config:
    """Load Stage3Config from YAML."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return Stage3Config(**raw)


def _consolidate_replay(
    brain: Stage2WorldModelBrain,
    optimizer: torch.optim.Optimizer,
    memory: EpisodicMemorySystem,
    cfg: Stage3Config,
    device: torch.device,
    steps: int,
    active_bucket_ids: set[int] | None = None,
) -> float:
    """Interleaved consolidation: world-model/value replay + non-current bucket policy protection."""
    if len(memory) < cfg.consolidation_batch_size:
        return 0.0

    losses: list[float] = []
    for _ in range(steps):
        # Consolidate policy on OTHER perceptual buckets; fall back to full replay for world model only.
        other_batch = (
            memory.sample_other_buckets(
                active_bucket_ids or set(), cfg.consolidation_batch_size, device=device
            )
            if active_bucket_ids
            else None
        )
        batch = other_batch or memory.sample_interleaved(
            cfg.consolidation_batch_size, device=device, reservoir_fraction=0.85
        )
        if batch is None:
            break

        latent = brain.encode(batch["self_s"], batch["ent"], batch["mask"])
        dist, value = brain._dist_and_value(latent)
        wm_loss, ent_loss = _compute_world_and_entity_losses(
            brain,
            latent,
            batch["self_s"],
            batch["ent"],
            batch["mask"],
            batch["act"],
            batch["next_self"],
            batch["next_ent"],
            batch["next_mask"],
            batch["rew"],
            batch["haz"],
            batch["lp"],
        )
        val_loss = F.mse_loss(value, batch["ret"])

        loss = wm_loss + ent_loss + cfg.consolidation_value_coef * val_loss
        if other_batch is not None:
            pw = batch["policy_weight"]
            mean_err = (dist.mean - batch["actor_mean"]).pow(2).sum(dim=-1)
            std_err = (brain.actor_log_std.clamp(-2.5, 0.3) - batch["actor_log_std"]).pow(2).sum()
            policy_replay_loss = (pw * mean_err).mean() + 0.1 * pw.mean() * std_err
            loss = loss + cfg.consolidation_policy_coef * policy_replay_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.item()))

    return float(np.mean(losses)) if losses else 0.0


def _wake_ppo_step(
    brain: Stage2WorldModelBrain,
    optimizer: torch.optim.Optimizer,
    cfg: Stage3Config,
    wake_tensors: dict[str, torch.Tensor],
    memory: EpisodicMemorySystem | None,
    device: torch.device,
    active_bucket_ids: set[int] | None = None,
) -> tuple[float, float]:
    """Run live PPO + world model update, optionally interleaved with reservoir consolidation."""
    total_samples = wake_tensors["self_s"].shape[0]
    adv = wake_tensors["adv"]
    adv = (adv - adv.mean()) / adv.std().clamp_min(1e-6)

    wm_losses: list[float] = []
    ent_losses: list[float] = []

    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(total_samples, device=adv.device)
        for start in range(0, total_samples, cfg.minibatch_size):
            mb = perm[start : start + cfg.minibatch_size]
            new_lp, entropy, values, latent = brain.evaluate_actions(
                wake_tensors["self_s"][mb],
                wake_tensors["ent"][mb],
                wake_tensors["mask"][mb],
                wake_tensors["pre_tanh"][mb],
            )
            ratio = torch.exp(new_lp - wake_tensors["old_lp"][mb])
            mb_adv = adv[mb]
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values, wake_tensors["ret"][mb])

            wm_loss, ent_loss = _compute_world_and_entity_losses(
                brain,
                latent,
                wake_tensors["self_s"][mb],
                wake_tensors["ent"][mb],
                wake_tensors["mask"][mb],
                wake_tensors["act"][mb],
                wake_tensors["next_self"][mb],
                wake_tensors["next_ent"][mb],
                wake_tensors["next_mask"][mb],
                wake_tensors["rew"][mb],
                wake_tensors["haz"][mb],
                wake_tensors["lp"][mb],
            )

            loss = (
                policy_loss
                + cfg.value_coef * value_loss
                - cfg.entropy_coef * entropy.mean()
                + cfg.wm_coef * wm_loss
                + cfg.entity_pred_coef * ent_loss
            )

            # Inline episodic policy+value anchor strictly on OTHER perceptual buckets so current
            # regime learning stays fast while previous regimes remain protected.
            if memory is not None and active_bucket_ids:
                mem_batch = memory.sample_other_buckets(
                    active_bucket_ids, cfg.minibatch_size, device=device
                )
                if mem_batch is not None:
                    m_lat = brain.encode(mem_batch["self_s"], mem_batch["ent"], mem_batch["mask"])
                    m_dist, m_val = brain._dist_and_value(m_lat)
                    pw = mem_batch["policy_weight"]
                    m_pol_loss = (
                        pw * (m_dist.mean - mem_batch["actor_mean"]).pow(2).sum(dim=-1)
                    ).mean()
                    m_val_loss = F.mse_loss(m_val, mem_batch["ret"])
                    m_wm, m_ent = _compute_world_and_entity_losses(
                        brain,
                        m_lat,
                        mem_batch["self_s"],
                        mem_batch["ent"],
                        mem_batch["mask"],
                        mem_batch["act"],
                        mem_batch["next_self"],
                        mem_batch["next_ent"],
                        mem_batch["next_mask"],
                        mem_batch["rew"],
                        mem_batch["haz"],
                        mem_batch["lp"],
                    )
                    loss = (
                        loss
                        + cfg.consolidation_policy_coef * m_pol_loss
                        + cfg.consolidation_value_coef * m_val_loss
                        + 0.35 * (m_wm + m_ent)
                    )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
            optimizer.step()

            wm_losses.append(float(wm_loss.item()))
            ent_losses.append(float(ent_loss.item()))

    return float(np.mean(wm_losses)), float(np.mean(ent_losses))


def _summarize_window(
    ep_lengths: list[int], ep_food: list[int], ep_hazards: list[int], fallback_steps: int
) -> dict[str, float]:
    """Compute survival, food/1k, and hazards/1k over a list of completed episodes."""
    if not ep_lengths:
        return {
            "episodes": 0.0,
            "mean_survival_steps": float(fallback_steps),
            "food_per_1k": 0.0,
            "hazards_per_1k": 0.0,
        }
    total_s = max(1, int(np.sum(ep_lengths)))
    return {
        "episodes": float(len(ep_lengths)),
        "mean_survival_steps": float(np.mean(ep_lengths)),
        "food_per_1k": float(np.sum(ep_food) * 1000.0 / total_s),
        "hazards_per_1k": float(np.sum(ep_hazards) * 1000.0 / total_s),
    }


def _run_continual_agent(
    cfg: Stage3Config,
    use_memory_consolidation: bool,
    label: str,
) -> dict[str, Any]:
    """Run one never-frozen brain sequentially through Regime A -> B -> C -> Return A."""
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    world_cfg = _stage2_world_config()

    schedule: list[tuple[str, str, int]] = [
        ("A_train", "A", cfg.cycles_per_regime),
        ("B_train", "B", cfg.cycles_per_regime),
        ("C_train", "C", cfg.cycles_per_regime),
        ("A_return", "A", cfg.return_eval_cycles),
    ]

    envs = [
        RegimePhysics2DWorld(cfg=world_cfg, regime=DEFAULT_REGIMES["A"], seed=cfg.seed + i * 17)
        for i in range(cfg.num_envs)
    ]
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
    memory = (
        EpisodicMemorySystem(
            fast_capacity=cfg.fast_buffer_capacity,
            reservoir_capacity=cfg.reservoir_capacity,
            seed=cfg.seed,
        )
        if use_memory_consolidation
        else None
    )

    ema_surprise: float | None = None
    global_cycle = 0
    total_steps = 0
    phase_results: dict[str, Any] = {}
    t_start = time.perf_counter()

    for phase_name, regime_key, n_cycles in schedule:
        regime_spec = DEFAULT_REGIMES[regime_key]
        # Switch world regime silently—zero task_id passed to the brain!
        for env in envs:
            env.set_regime(regime_spec)
        if phase_name == "A_return":
            # Reset only the arena bodies for clean A_return measurement (brain stays 100% live & unfrozen).
            obs_list = [env.reset() for env in envs]
        else:
            obs_list = [env.observe() for env in envs]

        phase_ep_lengths: list[int] = []
        phase_ep_food: list[int] = []
        phase_ep_haz: list[int] = []
        late_ep_lengths: list[int] = []
        late_ep_food: list[int] = []
        late_ep_haz: list[int] = []
        phase_total_food = 0
        phase_total_haz = 0
        phase_total_steps = 0
        running_food = [0] * cfg.num_envs
        running_haz = [0] * cfg.num_envs
        late_start_cycle = max(1, int(n_cycles * 0.7))

        for local_c in range(1, n_cycles + 1):
            global_cycle += 1
            t_len, n_env = cfg.rollout_steps, cfg.num_envs
            buf_self = np.zeros((t_len, n_env, SELF_STATE_DIM), dtype=np.float32)
            buf_ent = np.zeros(
                (t_len, n_env, world_cfg.max_visible_entities, ENTITY_FEAT_DIM), dtype=np.float32
            )
            buf_mask = np.zeros((t_len, n_env, world_cfg.max_visible_entities), dtype=bool)
            buf_next_self = np.zeros_like(buf_self)
            buf_next_ent = np.zeros_like(buf_ent)
            buf_next_mask = np.zeros_like(buf_mask)
            buf_act = np.zeros((t_len, n_env, ACTION_DIM), dtype=np.float32)
            buf_pre = np.zeros((t_len, n_env, ACTION_DIM), dtype=np.float32)
            buf_lp = np.zeros((t_len, n_env), dtype=np.float32)
            buf_val = np.zeros((t_len, n_env), dtype=np.float32)
            buf_mu = np.zeros((t_len, n_env, ACTION_DIM), dtype=np.float32)
            buf_lstd = np.zeros((t_len, n_env, ACTION_DIM), dtype=np.float32)
            buf_ext_rew = np.zeros((t_len, n_env), dtype=np.float32)
            buf_play_gate = np.zeros((t_len, n_env), dtype=np.float32)
            buf_haz = np.zeros((t_len, n_env), dtype=np.float32)
            buf_done = np.zeros((t_len, n_env), dtype=np.float32)

            use_imag = global_cycle > cfg.imagination_warmup_cycles
            brain.train()

            for t in range(t_len):
                s_t, e_t, m_t = _batch_obs_to_tensors(obs_list, device)
                gates_np = np.array(
                    [drives.evaluate_state(env.energy, env.health)[1] for env in envs],
                    dtype=np.float32,
                )
                gate_t = torch.from_numpy(gates_np).to(device)

                with torch.no_grad():
                    lat_t = brain.encode(s_t, e_t, m_t)
                    dist_t, _ = brain._dist_and_value(lat_t)
                    mu_np = dist_t.mean.cpu().numpy()
                    lstd_np = brain.actor_log_std.clamp(-2.5, 0.3).detach().cpu().numpy()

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
                    phase_total_food += int(ev["ate_food"])
                    phase_total_steps += 1
                    if ev["hit_hazard"]:
                        running_haz[i] += 1
                        phase_total_haz += 1

                    done = bool(ev["died"] or ev["timed_out"])
                    buf_ext_rew[t, i] = drive_info.reward
                    buf_play_gate[t, i] = drive_info.play_curiosity_gate
                    buf_haz[t, i] = 1.0 if ev["hit_hazard"] else 0.0
                    buf_done[t, i] = 1.0 if done else 0.0

                    buf_next_self[t, i] = next_obs.self_state
                    buf_next_ent[t, i] = next_obs.entities
                    buf_next_mask[t, i] = next_obs.entity_mask

                    if done:
                        ep_s = int(ev["episode_steps"])
                        phase_ep_lengths.append(ep_s)
                        phase_ep_food.append(running_food[i])
                        phase_ep_haz.append(running_haz[i])
                        if local_c >= late_start_cycle:
                            late_ep_lengths.append(ep_s)
                            late_ep_food.append(running_food[i])
                            late_ep_haz.append(running_haz[i])
                        running_food[i] = 0
                        running_haz[i] = 0
                        next_obs = env.reset()

                    next_obs_list.append(next_obs)

                buf_act[t] = act_np
                buf_pre[t] = pre_t.cpu().numpy()
                buf_lp[t] = lp_t.cpu().numpy()
                buf_val[t] = val_t.cpu().numpy()
                buf_mu[t] = mu_np
                buf_lstd[t] = lstd_np
                obs_list = next_obs_list

            flat = t_len * n_env
            total_steps += flat

            self_flat_t = torch.from_numpy(buf_self.reshape(flat, SELF_STATE_DIM)).to(device)
            ent_flat_t = torch.from_numpy(
                buf_ent.reshape(flat, world_cfg.max_visible_entities, ENTITY_FEAT_DIM)
            ).to(device)
            mask_flat_t = torch.from_numpy(
                buf_mask.reshape(flat, world_cfg.max_visible_entities)
            ).to(device)
            act_flat_t = torch.from_numpy(buf_act.reshape(flat, ACTION_DIM)).to(device)
            next_self_flat_t = torch.from_numpy(buf_next_self.reshape(flat, SELF_STATE_DIM)).to(
                device
            )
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

            per_slot_err_np = per_slot_err.cpu().numpy().reshape(t_len, n_env, -1)
            valid_match_np = valid_match.cpu().numpy().reshape(t_len, n_env, -1)
            buf_lp_rew = np.zeros((t_len, n_env), dtype=np.float32)
            for t in range(t_len):
                step_lp, _ = curiosity.step_and_score(
                    buf_ent[t], buf_mask[t], per_slot_err_np[t], valid_match_np[t]
                )
                buf_lp_rew[t] = step_lp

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
            active_bucket_ids = (
                memory.dominant_bucket_ids(
                    buf_ent.reshape(flat, world_cfg.max_visible_entities, ENTITY_FEAT_DIM),
                    buf_mask.reshape(flat, world_cfg.max_visible_entities),
                )
                if memory is not None
                else None
            )
            wm_loss, ent_loss = _wake_ppo_step(
                brain, optimizer, cfg, wake_tensors, memory, device, active_bucket_ids
            )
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

            mean_surprise = float(np.mean(wm_surprise_np))
            surprise_spike = ema_surprise is not None and (
                mean_surprise > cfg.surprise_sleep_multiplier * ema_surprise
            )
            ema_surprise = (
                mean_surprise if ema_surprise is None else (0.9 * ema_surprise + 0.1 * mean_surprise)
            )

            if memory is not None:
                self_f = buf_self.reshape(flat, SELF_STATE_DIM)
                ent_f = buf_ent.reshape(flat, world_cfg.max_visible_entities, ENTITY_FEAT_DIM)
                mask_f = buf_mask.reshape(flat, world_cfg.max_visible_entities)
                act_f = buf_act.reshape(flat, ACTION_DIM)
                ns_f = buf_next_self.reshape(flat, SELF_STATE_DIM)
                ne_f = buf_next_ent.reshape(flat, world_cfg.max_visible_entities, ENTITY_FEAT_DIM)
                nm_f = buf_next_mask.reshape(flat, world_cfg.max_visible_entities)
                rew_f = buf_ext_rew.reshape(flat)
                ret_f = ret_np.reshape(flat)
                haz_f = buf_haz.reshape(flat)
                lp_f = lp_bonus.reshape(flat)
                mu_f = buf_mu.reshape(flat, ACTION_DIM)
                lstd_f = buf_lstd.reshape(flat, ACTION_DIM)

                # Store transitions in EpisodicMemorySystem with full-strength policy weights
                # for competent trajectories (ret >= 1.2) while filtering clueless early steps.
                batch_entries: list[dict[str, Any]] = []
                for idx in range(flat):
                    pw = float(np.clip((ret_f[idx] - 1.2) / 1.5, 0.0, 1.5))
                    batch_entries.append(
                        {
                            "self_s": self_f[idx].astype(np.float32),
                            "ent": ent_f[idx].astype(np.float32),
                            "mask": mask_f[idx].astype(bool),
                            "act": act_f[idx].astype(np.float32),
                            "next_self": ns_f[idx].astype(np.float32),
                            "next_ent": ne_f[idx].astype(np.float32),
                            "next_mask": nm_f[idx].astype(bool),
                            "rew": float(rew_f[idx]),
                            "ret": float(ret_f[idx]),
                            "haz": float(haz_f[idx]),
                            "lp": float(lp_f[idx]),
                            "actor_mean": mu_f[idx].astype(np.float32),
                            "actor_log_std": lstd_f[idx].astype(np.float32),
                            "policy_weight": pw,
                            "surprise": float(wm_surprise_np[idx]),
                        }
                    )
                memory.add_batch(batch_entries)

                sleep_steps = (
                    cfg.consolidation_steps_per_cycle * 2
                    if surprise_spike
                    else cfg.consolidation_steps_per_cycle
                )
                _consolidate_replay(
                    brain, optimizer, memory, cfg, device, steps=sleep_steps, active_bucket_ids=active_bucket_ids
                )

            if local_c % 10 == 0 or local_c == n_cycles:
                tail = slice(-20, None)
                r_surv = float(np.mean(phase_ep_lengths[tail])) if phase_ep_lengths else 0.0
                r_s = max(1, int(np.sum(phase_ep_lengths[tail]))) if phase_ep_lengths else 1
                r_food = float(np.sum(phase_ep_food[tail]) * 1000.0 / r_s) if phase_ep_food else 0.0
                print(
                    f"[{label} {phase_name} {local_c}/{n_cycles}] "
                    f"surv={r_surv:.1f} food_1k={r_food:.2f} "
                    f"wm={wm_loss:.4f} ent={ent_loss:.4f} spike={surprise_spike}",
                    flush=True,
                )

        all_summary = _summarize_window(
            phase_ep_lengths, phase_ep_food, phase_ep_haz, cfg.rollout_steps * n_cycles
        )
        all_summary["step_food_per_1k"] = float(phase_total_food * 1000.0 / max(1, phase_total_steps))
        all_summary["step_hazards_per_1k"] = float(phase_total_haz * 1000.0 / max(1, phase_total_steps))
        phase_results[phase_name] = {
            "all": all_summary,
            "late": _summarize_window(
                late_ep_lengths or phase_ep_lengths,
                late_ep_food or phase_ep_food,
                late_ep_haz or phase_ep_haz,
                cfg.rollout_steps * n_cycles,
            ),
        }

    elapsed = max(1e-6, time.perf_counter() - t_start)

    a_base_surv = max(1e-6, phase_results["A_train"]["late"]["mean_survival_steps"])
    a_ret_surv = phase_results["A_return"]["all"]["mean_survival_steps"]
    retention_surv = a_ret_surv / a_base_surv

    a_base_food = max(1e-6, phase_results["A_train"]["late"]["food_per_1k"])
    a_ret_food = phase_results["A_return"]["all"]["food_per_1k"]
    retention_food = a_ret_food / a_base_food

    out_dir = Path(cfg.snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_path = out_dir / f"{label}.pt"
    snapshot = BrainSnapshot(
        lifetime_id=f"{cfg.run_name}_{label}",
        step=total_steps,
        regime_name="A_return",
        model_state=brain.state_dict(),
        module_topology=brain.export_topology(),
        fast_buffer=list(memory.fast_buffer) if memory is not None else [],
        memory_state=memory.export_state() if memory is not None else {},
        drives_state=drives.export_state(),
        curiosity_state=curiosity.export_state(),
        rng_state=capture_rng_state(),
        metadata={"param_count": param_count, "use_memory_consolidation": use_memory_consolidation},
    )
    save_snapshot(snapshot, snap_path)

    s_p, e_p, m_p = _batch_obs_to_tensors(obs_list, device)
    brain.eval()
    with torch.no_grad():
        exp_act = brain.greedy_action_from_latent(brain.encode(s_p, e_p, m_p))

    loaded = load_snapshot(snap_path)
    rebuilt = Stage2WorldModelBrain.from_topology(loaded.module_topology).to(device)
    rebuilt.load_state_dict(loaded.model_state)
    rebuilt.eval()
    if memory is not None:
        restored_mem = EpisodicMemorySystem(
            fast_capacity=cfg.fast_buffer_capacity,
            reservoir_capacity=cfg.reservoir_capacity,
            seed=cfg.seed,
        )
        restored_mem.load_state(loaded.memory_state)
        assert len(restored_mem.reservoir) == len(memory.reservoir)

    restore_rng_state(loaded.rng_state)
    with torch.no_grad():
        act_act = rebuilt.greedy_action_from_latent(rebuilt.encode(s_p, e_p, m_p))
    snap_diff = float((exp_act - act_act).abs().max().item())

    return {
        "label": label,
        "param_count": param_count,
        "total_steps": total_steps,
        "wall_seconds": round(elapsed, 2),
        "phases": phase_results,
        "retention_ratio_survival": round(retention_surv, 4),
        "retention_ratio_food": round(retention_food, 4),
        "reservoir_size": len(memory.reservoir) if memory is not None else 0,
        "snapshot_max_abs_diff": snap_diff,
    }


def run_stage3(cfg: Stage3Config) -> dict[str, Any]:
    """Benchmark Two-Speed Continual Memory Brain vs Naive Online Brain on A -> B -> C -> A."""
    memory_res = _run_continual_agent(cfg, use_memory_consolidation=True, label="memory_brain")
    naive_res = _run_continual_agent(cfg, use_memory_consolidation=False, label="naive_baseline")

    mem_ret_surv = memory_res["retention_ratio_survival"]
    naive_ret_surv = naive_res["retention_ratio_survival"]
    mem_b_surv = memory_res["phases"]["B_train"]["late"]["mean_survival_steps"]
    mem_c_surv = memory_res["phases"]["C_train"]["late"]["mean_survival_steps"]

    gate_passed = bool(
        memory_res["snapshot_max_abs_diff"] <= 1e-6
        and mem_ret_surv >= 0.85
        and mem_ret_surv > naive_ret_surv + 0.15
        and mem_b_surv >= 450.0
        and mem_c_surv >= 450.0
    )

    out_dir = Path(cfg.snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "run_name": cfg.run_name,
        "device": str(resolve_device(cfg.device)),
        "gpus": gpu_inventory(),
        "memory_brain": memory_res,
        "naive_baseline": naive_res,
        "stage3_gate_passed": gate_passed,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 3 Continual Learning Benchmark.")
    parser.add_argument("--config", type=str, default="configs/stage3_local.yaml")
    args = parser.parse_args()
    cfg = load_stage3_config(args.config)
    summary = run_stage3(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
