"""Stage 4 Runner: Self-Growing Sparse Modules + Bounded Three-Factor Local Plasticity."""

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

from seed_brain.brain.curiosity import LearningProgressCuriosity, match_next_entities_and_errors
from seed_brain.brain.drives import HomeostaticDrives
from seed_brain.brain.growth import NoveltyGrowthController
from seed_brain.brain.memory import EpisodicMemorySystem
from seed_brain.brain.modular_brain import ACTION_DIM, Stage4ModularBrain
from seed_brain.brain.plasticity import PlasticityConfig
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
from seed_brain.train.stage2 import (
    _compute_world_and_entity_losses,
    _stage2_world_config,
    _train_multistep_world_model,
)
from seed_brain.train.stage3 import _summarize_window
from seed_brain.world.physics2d import ENTITY_FEAT_DIM, SELF_STATE_DIM, WorldObservation
from seed_brain.world.regimes import (
    DEFAULT_REGIMES,
    REGIME_A,
    REGIME_B,
    RegimePhysics2DWorld,
    RegimeSpec,
)


@dataclass(frozen=True)
class Stage4Config:
    """Configuration for Stage 4 Neurogenesis, Pruning, and Three-Factor Plasticity."""

    run_name: str = "stage4_local"
    seed: int = 42
    device: str = "auto"
    num_envs: int = 16
    rollout_steps: int = 128
    cycles_per_novel_regime: int = 45
    cycles_per_repeat_regime: int = 15
    return_eval_cycles: int = 12
    initial_experts: int = 2
    max_experts: int = 6
    top_k: int = 2
    expert_hidden_dim: int = 256
    growth_warmup_cycles: int = 12
    growth_cooldown_cycles: int = 10
    novelty_patience: int = 3
    error_spike_ratio: float = 1.25
    prune_every_cycles: int = 12
    fast_buffer_capacity: int = 2048
    reservoir_capacity: int = 8192
    consolidation_steps_per_cycle: int = 3
    consolidation_batch_size: int = 256
    consolidation_policy_coef: float = 2.5
    consolidation_value_coef: float = 0.6
    surprise_sleep_multiplier: float = 1.6
    d_model: int = 192
    latent_dim: int = 192
    num_heads: int = 4
    num_layers: int = 2
    wm_hidden: int = 256
    rollout_horizon: int = 4
    rollout_candidates: int = 6
    imagination_warmup_cycles: int = 20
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
    ppo_epochs: int = 4
    minibatch_size: int = 256
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    wm_coef: float = 0.4
    entity_pred_coef: float = 0.35
    snapshot_dir: str = "experiments/stage4_local"


def load_stage4_config(path: str | Path) -> Stage4Config:
    """Load Stage4Config from YAML."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return Stage4Config(**raw)


def _batch_context_signature(
    ent_flat: np.ndarray, mask_flat: np.ndarray
) -> np.ndarray:
    """Compute mean unsupervised perceptual context signature for a rollout batch."""
    n = min(len(ent_flat), 128)
    sigs = [EpisodicMemorySystem._context_signature(ent_flat[i], mask_flat[i]) for i in range(n)]
    mean_sig = np.mean(sigs, axis=0).astype(np.float32)
    return mean_sig / max(1e-6, float(np.linalg.norm(mean_sig)))


def _make_optimizer(brain: Stage4ModularBrain, lr: float) -> torch.optim.Optimizer:
    """Build optimizer strictly over currently unfrozen (non-protected) parameters."""
    trainable = [p for p in brain.parameters() if p.requires_grad]
    return torch.optim.AdamW(trainable, lr=lr)


def _consolidate_stage4(
    brain: Stage4ModularBrain,
    optimizer: torch.optim.Optimizer,
    memory: EpisodicMemorySystem,
    cfg: Stage4Config,
    device: torch.device,
    steps: int,
    active_bucket_ids: set[int] | None,
) -> float:
    """Replay world-model/value + non-current perceptual-bucket policy consolidation."""
    if len(memory) < cfg.consolidation_batch_size:
        return 0.0

    losses: list[float] = []
    for _ in range(steps):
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

        latent = brain.encode(batch["self_s"], batch["ent"], batch["mask"], update_usage=False)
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
        torch.nn.utils.clip_grad_norm_(
            [p for p in brain.parameters() if p.requires_grad], 1.0
        )
        optimizer.step()
        losses.append(float(loss.item()))

    return float(np.mean(losses)) if losses else 0.0


def _wake_ppo_step_stage4(
    brain: Stage4ModularBrain,
    optimizer: torch.optim.Optimizer,
    cfg: Stage4Config,
    wake_tensors: dict[str, torch.Tensor],
    memory: EpisodicMemorySystem,
    device: torch.device,
    active_bucket_ids: set[int] | None,
) -> tuple[float, float]:
    """Run live PPO + world-model update with non-current bucket protection."""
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
                fast_delta=wake_tensors["fast_delta"][mb],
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

            if active_bucket_ids:
                mem_batch = memory.sample_other_buckets(
                    active_bucket_ids, cfg.minibatch_size, device=device
                )
                if mem_batch is not None:
                    m_lat = brain.encode(
                        mem_batch["self_s"], mem_batch["ent"], mem_batch["mask"], update_usage=False
                    )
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
            torch.nn.utils.clip_grad_norm_(
                [p for p in brain.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()

            wm_losses.append(float(wm_loss.item()))
            ent_losses.append(float(ent_loss.item()))

    return float(np.mean(wm_losses)), float(np.mean(ent_losses))


def verify_plasticity_mid_episode_and_trap_bounds(
    brain: Stage4ModularBrain, device: torch.device, seed: int = 123
) -> dict[str, Any]:
    """Probe mid-episode rule-flip adaptation (with backprop paused) and trap-streak stability."""
    world_cfg = _stage2_world_config()
    brain.eval()
    probe_world = RegimePhysics2DWorld(cfg=world_cfg, regime=REGIME_A, seed=seed)
    probe_obs = probe_world.reset()
    s_probe, e_probe, m_probe = _batch_obs_to_tensors([probe_obs], device)
    with torch.no_grad():
        slow_before = brain.greedy_action_from_latent(
            brain.encode(s_probe, e_probe, m_probe, update_usage=False)
        ).clone()

    # 1) Trap-streak safety check: 60 consecutive severe punishments must stay bounded and
    #    leave slow cortex weights untouched.
    brain.plastic_head.resize_envs(1)
    brain.plastic_head.reset_traces()
    for _ in range(60):
        lat = torch.randn(1, brain.latent_dim, device=device)
        dev = torch.ones(1, brain.action_dim, device=device) * 0.6
        brain.plastic_head.accumulate_trace(lat, dev)
        brain.plastic_head.apply_neuromodulator(
            reward=torch.tensor([-1.5], device=device),
            surprise=torch.tensor([2.5], device=device),
        )

    max_abs_w = float(brain.plastic_head.fast_weights.abs().max().item())
    max_row_norm = float(brain.plastic_head.fast_weights.norm(dim=-1).max().item())
    with torch.no_grad():
        slow_after = brain.greedy_action_from_latent(
            brain.encode(s_probe, e_probe, m_probe, update_usage=False)
        )
    slow_drift = float((slow_before - slow_after).abs().max().item())

    # 2) Paired mid-episode unseen rule flip (0 backprop updates allowed; pure three-factor fast adaptation).
    unseen_flip_regime = RegimeSpec(
        name="unseen_flip",
        drag=0.14,
        accel_scale=5.2,
        wind_x=0.30,
        wind_y=-0.30,
        thrust_rot_deg=180,
        swap_food_and_hazard=True,
        cue_signal=-0.40,
    )

    def eval_flip(enable_plasticity: bool) -> tuple[float, int]:
        torch.manual_seed(seed + 777)
        np.random.seed(seed + 777)
        n_probe = 16
        flip_step = 30
        total_probe_steps = 220

        orig_flag = brain.use_plasticity
        brain.use_plasticity = enable_plasticity
        brain.plastic_head.resize_envs(n_probe)
        brain.plastic_head.reset_traces()

        envs = [RegimePhysics2DWorld(cfg=world_cfg, regime=REGIME_A, seed=seed + i) for i in range(n_probe)]
        obs_l = [e.reset() for e in envs]
        dr = HomeostaticDrives()
        post_flip_rewards: list[float] = []
        post_flip_foods = 0

        for step_i in range(total_probe_steps):
            if step_i == flip_step:
                for e in envs:
                    e.set_regime(unseen_flip_regime)
                obs_l = [e.observe() for e in envs]

            s_t, e_t, m_t = _batch_obs_to_tensors(obs_l, device)
            with torch.no_grad():
                act_t, pre_t, _, _, lat_t, fast_d = brain.act_with_imagination(
                    s_t,
                    e_t,
                    m_t,
                    play_gate=torch.ones(n_probe, device=device),
                    use_imagination=False,
                )
                dist_t, _ = brain._dist_and_value(lat_t, fast_delta=fast_d)
                act_dev = torch.tanh(pre_t) - torch.tanh(dist_t.mean)
                if enable_plasticity:
                    brain.plastic_head.accumulate_trace(lat_t, act_dev)

            act_np = act_t.cpu().numpy()
            rew_l = np.zeros(n_probe, dtype=np.float32)
            done_l = np.zeros(n_probe, dtype=np.float32)
            next_obs_l: list[WorldObservation] = []
            for i, e in enumerate(envs):
                pe, ph = e.energy, e.health
                no, ev = e.step(act_np[i])
                di = dr.step_drive(pe, ph, ev)
                rew_l[i] = di.reward
                if step_i >= flip_step:
                    post_flip_rewards.append(di.reward)
                    post_flip_foods += int(ev.get("ate_food", 0))
                if ev["died"] or ev["timed_out"]:
                    done_l[i] = 1.0
                    no = e.reset()
                next_obs_l.append(no)

            if enable_plasticity:
                brain.plastic_head.apply_neuromodulator(
                    reward=torch.from_numpy(rew_l).to(device),
                    surprise=torch.full((n_probe,), 0.4 if step_i >= flip_step else 0.05, device=device),
                    done=torch.from_numpy(done_l).to(device),
                )
            obs_l = next_obs_l

        brain.use_plasticity = orig_flag
        brain.plastic_head.resize_envs(brain.num_envs)
        brain.plastic_head.reset_traces()
        return float(np.mean(post_flip_rewards)), post_flip_foods

    post_flip_on, foods_on = eval_flip(True)
    post_flip_off, foods_off = eval_flip(False)

    return {
        "trap_max_abs_w": round(max_abs_w, 5),
        "trap_max_row_norm": round(max_row_norm, 5),
        "trap_slow_drift": slow_drift,
        "trap_bounded_ok": bool(
            max_abs_w <= brain.plastic_head.cfg.max_abs_weight + 1e-5
            and max_row_norm <= brain.plastic_head.cfg.max_row_norm + 1e-5
            and slow_drift <= 1e-7
        ),
        "mid_episode_post_flip_reward_plastic_on": round(post_flip_on, 5),
        "mid_episode_post_flip_reward_plastic_off": round(post_flip_off, 5),
        "mid_episode_foods_plastic_on": foods_on,
        "mid_episode_foods_plastic_off": foods_off,
    }


def _run_stage4_agent(
    cfg: Stage4Config,
    allow_growth: bool,
    use_plasticity: bool,
    label: str,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Run one Stage4ModularBrain through A -> B -> A_repeat -> C -> A_final."""
    seed_everything(cfg.seed)
    device = resolve_device(device_override or cfg.device)
    world_cfg = _stage2_world_config()

    # Schedule explicitly tests repeated known regime (A_repeat) vs novel regimes (B, C).
    schedule: list[tuple[str, str, int, bool]] = [
        ("A_train", "A", cfg.cycles_per_novel_regime, False),
        ("B_train", "B", cfg.cycles_per_novel_regime, True),
        ("A_repeat", "A", cfg.cycles_per_repeat_regime, False),
        ("C_train", "C", cfg.cycles_per_novel_regime, True),
        ("A_final", "A", cfg.return_eval_cycles, False),
    ]

    envs = [
        RegimePhysics2DWorld(cfg=world_cfg, regime=DEFAULT_REGIMES["A"], seed=cfg.seed + i * 17)
        for i in range(cfg.num_envs)
    ]
    obs_list = [env.reset() for env in envs]
    drives = HomeostaticDrives()
    curiosity = LearningProgressCuriosity(seed=cfg.seed)
    memory = EpisodicMemorySystem(
        fast_capacity=cfg.fast_buffer_capacity,
        reservoir_capacity=cfg.reservoir_capacity,
        seed=cfg.seed,
    )
    growth_ctrl = NoveltyGrowthController(
        sig_dim=memory.sig_dim,
        warmup_cycles=cfg.growth_warmup_cycles,
        cooldown_cycles=cfg.growth_cooldown_cycles,
        novelty_patience=cfg.novelty_patience,
        error_spike_ratio=cfg.error_spike_ratio,
    )

    brain = Stage4ModularBrain(
        num_envs=cfg.num_envs,
        d_model=cfg.d_model,
        latent_dim=cfg.latent_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        expert_hidden_dim=cfg.expert_hidden_dim,
        initial_experts=cfg.initial_experts,
        top_k=cfg.top_k,
        max_experts=cfg.max_experts if allow_growth else cfg.initial_experts,
        wm_hidden=cfg.wm_hidden,
        use_plasticity=use_plasticity,
        plasticity_cfg=PlasticityConfig(),
    ).to(device)
    optimizer = _make_optimizer(brain, cfg.lr)

    ema_surprise: float | None = None
    global_cycle = 0
    total_steps = 0
    spawns_by_phase: dict[str, int] = {}
    total_neurons_pruned = 0
    total_experts_pruned = 0
    phase_results: dict[str, Any] = {}
    t_start = time.perf_counter()

    for phase_name, regime_key, n_cycles, _ in schedule:
        for env in envs:
            env.set_regime(DEFAULT_REGIMES[regime_key])
        if phase_name in ("A_repeat", "A_final"):
            obs_list = [env.reset() for env in envs]
            if use_plasticity:
                brain.plastic_head.reset_traces()
        else:
            obs_list = [env.observe() for env in envs]

        spawns_by_phase[phase_name] = 0
        phase_ep_lengths: list[int] = []
        phase_ep_food: list[int] = []
        phase_ep_haz: list[int] = []
        late_ep_lengths: list[int] = []
        late_ep_food: list[int] = []
        late_ep_haz: list[int] = []
        running_food = [0] * cfg.num_envs
        running_haz = [0] * cfg.num_envs
        late_start_cycle = max(1, int(n_cycles * 0.65))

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
            buf_fast_delta = np.zeros((t_len, n_env, ACTION_DIM), dtype=np.float32)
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
                    lat_t = brain.encode(s_t, e_t, m_t, update_usage=False)
                    dist_slow, _ = brain._dist_and_value(lat_t)
                    mu_np = dist_slow.mean.cpu().numpy()
                    lstd_np = brain.actor_log_std.clamp(-2.5, 0.3).detach().cpu().numpy()

                act_t, pre_t, lp_t, val_t, _, fast_d = brain.act_with_imagination(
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
                if use_plasticity:
                    dev_t = act_t - torch.tanh(dist_slow.mean + fast_d)
                    brain.plastic_head.accumulate_trace(lat_t, dev_t)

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
                    if ev["hit_hazard"]:
                        running_haz[i] += 1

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

                if use_plasticity:
                    # Immediate step-level three-factor neuromodulation using drive reward.
                    brain.plastic_head.apply_neuromodulator(
                        reward=torch.from_numpy(buf_ext_rew[t]).to(device),
                        surprise=torch.zeros(n_env, device=device),
                        done=torch.from_numpy(buf_done[t]).to(device),
                    )

                buf_act[t] = act_np
                buf_pre[t] = pre_t.cpu().numpy()
                buf_fast_delta[t] = fast_d.cpu().numpy()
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
                base_lat_flat, _ = brain.encoder(self_flat_t, ent_flat_t, mask_flat_t)
                routed_lat_flat, router_probs_flat = brain.cortex(base_lat_flat, update_usage=False)
                if router_probs_flat.numel() > 0:
                    brain.cortex.record_cycle_usage(router_probs_flat.mean(dim=0))
                _, pred_ns, pred_r, _, _ = brain.world_model.forward_step(
                    routed_lat_flat, act_flat_t
                )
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
                _, _, _, next_val_t, _, _ = brain.act_with_imagination(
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
                "fast_delta": torch.from_numpy(buf_fast_delta.reshape(flat, ACTION_DIM)).to(device),
                "old_lp": torch.from_numpy(buf_lp.reshape(flat)).to(device),
                "rew": torch.from_numpy(buf_ext_rew.reshape(flat)).to(device),
                "haz": torch.from_numpy(buf_haz.reshape(flat)).to(device),
                "lp": torch.from_numpy(lp_bonus.reshape(flat)).to(device),
                "ret": torch.from_numpy(ret_np.reshape(flat)).to(device),
                "adv": torch.from_numpy(adv_np.reshape(flat)).to(device),
            }
            ent_flat_np = buf_ent.reshape(flat, world_cfg.max_visible_entities, ENTITY_FEAT_DIM)
            mask_flat_np = buf_mask.reshape(flat, world_cfg.max_visible_entities)
            active_bucket_ids = memory.dominant_bucket_ids(ent_flat_np, mask_flat_np)

            wm_loss, _ = _wake_ppo_step_stage4(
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

            # Novelty-driven Neurogenesis + Dead-Pathway Pruning
            batch_sig = _batch_context_signature(ent_flat_np, mask_flat_np)
            should_spawn, _ = growth_ctrl.observe_cycle(global_cycle, batch_sig, wm_loss)
            if allow_growth and should_spawn:
                new_id = brain.cortex.spawn_expert(
                    created_at_cycle=global_cycle,
                    protect_settled=True,
                    hint_latent=base_lat_flat[:64],
                )
                if new_id is not None:
                    spawns_by_phase[phase_name] += 1
                    optimizer = _make_optimizer(brain, cfg.lr)
                    print(
                        f"[{label}] Neurogenesis at cycle={global_cycle} ({phase_name}): "
                        f"spawned {new_id}, total_experts={len(brain.cortex.experts)}",
                        flush=True,
                    )

            if allow_growth:
                mature_age = max(6, int(cfg.cycles_per_novel_regime * 0.65))
                newly_prot = brain.cortex.protect_mature_experts(
                    current_cycle=global_cycle,
                    min_age_cycles=mature_age,
                    min_peak_usage=0.08,
                    include_initial=False,
                )
                if newly_prot:
                    optimizer = _make_optimizer(brain, cfg.lr)

            if allow_growth and global_cycle % cfg.prune_every_cycles == 0:
                prune_res = brain.cortex.prune_pathways(
                    current_cycle=global_cycle, min_experts=cfg.initial_experts
                )
                total_neurons_pruned += prune_res["neurons_pruned"]
                total_experts_pruned += prune_res["experts_pruned"]
                if prune_res["experts_pruned"] > 0:
                    optimizer = _make_optimizer(brain, cfg.lr)

            mean_surprise = float(np.mean(wm_surprise_np))
            surprise_spike = ema_surprise is not None and (
                mean_surprise > cfg.surprise_sleep_multiplier * ema_surprise
            )
            ema_surprise = (
                mean_surprise if ema_surprise is None else (0.9 * ema_surprise + 0.1 * mean_surprise)
            )

            self_f = buf_self.reshape(flat, SELF_STATE_DIM)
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

            batch_entries: list[dict[str, Any]] = []
            for idx in range(flat):
                pw = float(np.clip((ret_f[idx] - 1.2) / 1.5, 0.0, 1.5))
                batch_entries.append(
                    {
                        "self_s": self_f[idx].astype(np.float32),
                        "ent": ent_flat_np[idx].astype(np.float32),
                        "mask": mask_flat_np[idx].astype(bool),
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
            _consolidate_stage4(
                brain,
                optimizer,
                memory,
                cfg,
                device,
                steps=sleep_steps,
                active_bucket_ids=active_bucket_ids,
            )

            if local_c % 15 == 0 or local_c == n_cycles:
                tail = slice(-20, None)
                r_surv = float(np.mean(phase_ep_lengths[tail])) if phase_ep_lengths else 0.0
                r_s = max(1, int(np.sum(phase_ep_lengths[tail]))) if phase_ep_lengths else 1
                r_food = float(np.sum(phase_ep_food[tail]) * 1000.0 / r_s) if phase_ep_food else 0.0
                print(
                    f"[{label} {phase_name} {local_c}/{n_cycles}] surv={r_surv:.1f} "
                    f"food_1k={r_food:.2f} experts={len(brain.cortex.experts)} "
                    f"pruned_n={total_neurons_pruned}",
                    flush=True,
                )

        phase_results[phase_name] = {
            "all": _summarize_window(
                phase_ep_lengths, phase_ep_food, phase_ep_haz, cfg.rollout_steps * n_cycles
            ),
            "late": _summarize_window(
                late_ep_lengths or phase_ep_lengths,
                late_ep_food or phase_ep_food,
                late_ep_haz or phase_ep_haz,
                cfg.rollout_steps * n_cycles,
            ),
            "spawns": spawns_by_phase[phase_name],
        }

    elapsed = max(1e-6, time.perf_counter() - t_start)

    # Run mid-episode plasticity adaptation + trap-streak safety probe on growing brain.
    plasticity_probe = (
        verify_plasticity_mid_episode_and_trap_bounds(brain, device=device, seed=cfg.seed + 55)
        if use_plasticity
        else {}
    )

    out_dir = Path(cfg.snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_path = out_dir / f"{label}.pt"
    snapshot = BrainSnapshot(
        lifetime_id=f"{cfg.run_name}_{label}",
        step=total_steps,
        regime_name="A_final",
        model_state=brain.state_dict(),
        module_topology=brain.export_topology(),
        fast_buffer=list(memory.fast_buffer),
        memory_state=memory.export_state(),
        plasticity_state=brain.plastic_head.export_state(),
        drives_state=drives.export_state(),
        curiosity_state=curiosity.export_state(),
        rng_state=capture_rng_state(),
        metadata={
            "growth_ctrl": growth_ctrl.export_state(),
            "allow_growth": allow_growth,
            "use_plasticity": use_plasticity,
        },
    )
    save_snapshot(snapshot, snap_path)

    s_p, e_p, m_p = _batch_obs_to_tensors(obs_list, device)
    brain.eval()
    with torch.no_grad():
        exp_act = brain.greedy_action_from_latent(brain.encode(s_p, e_p, m_p, update_usage=False))

    loaded = load_snapshot(snap_path)
    rebuilt = Stage4ModularBrain.from_topology(loaded.module_topology).to(device)
    rebuilt.load_state_dict(loaded.model_state)
    rebuilt.plastic_head.load_state(loaded.plasticity_state)
    restore_rng_state(loaded.rng_state)
    rebuilt.eval()
    with torch.no_grad():
        act_act = rebuilt.greedy_action_from_latent(rebuilt.encode(s_p, e_p, m_p, update_usage=False))
    snap_diff = float((exp_act - act_act).abs().max().item())

    a_base_surv = max(1e-6, phase_results["A_train"]["late"]["mean_survival_steps"])
    a_final_surv = phase_results["A_final"]["all"]["mean_survival_steps"]
    retention_a = a_final_surv / a_base_surv
    mean_final_survival = float(
        np.mean(
            [
                phase_results["B_train"]["late"]["mean_survival_steps"],
                phase_results["C_train"]["late"]["mean_survival_steps"],
                a_final_surv,
            ]
        )
    )

    return {
        "label": label,
        "allow_growth": allow_growth,
        "use_plasticity": use_plasticity,
        "initial_experts": cfg.initial_experts,
        "final_experts": len(brain.cortex.experts),
        "protected_experts": sum(1 for m in brain.cortex.meta if m.protected),
        "total_params": sum(p.numel() for p in brain.parameters()),
        "active_expert_params": brain.active_expert_param_count(),
        "active_params": brain.active_param_count(),
        "spawns_by_phase": spawns_by_phase,
        "total_neurons_pruned": total_neurons_pruned,
        "total_experts_pruned": total_experts_pruned,
        "wall_seconds": round(elapsed, 2),
        "phases": phase_results,
        "retention_a_final": round(retention_a, 4),
        "mean_multi_regime_survival": round(mean_final_survival, 2),
        "plasticity_probe": plasticity_probe,
        "snapshot_max_abs_diff": snap_diff,
    }


def run_stage4(cfg: Stage4Config) -> dict[str, Any]:
    """Run equal-active-compute benchmark: Growing+Plastic Brain vs Fixed-2-Expert Baseline."""
    if cfg.device == "auto" and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        # Utilize Kaggle T4 x2 in parallel: growing_brain on cuda:0, fixed_baseline on cuda:1.
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=2) as pool:
            res_grow = pool.apply_async(
                _run_stage4_agent, (cfg, True, True, "growing_brain", "cuda:0")
            )
            res_fix = pool.apply_async(
                _run_stage4_agent, (cfg, False, False, "fixed_baseline", "cuda:1")
            )
            growing = res_grow.get()
            fixed = res_fix.get()
    else:
        growing = _run_stage4_agent(cfg, allow_growth=True, use_plasticity=True, label="growing_brain")
        fixed = _run_stage4_agent(cfg, allow_growth=False, use_plasticity=False, label="fixed_baseline")

    spawns_novel = growing["spawns_by_phase"]["B_train"] + growing["spawns_by_phase"]["C_train"]
    spawns_repeat = (
        growing["spawns_by_phase"]["A_repeat"] + growing["spawns_by_phase"]["A_final"]
    )
    probe = growing["plasticity_probe"]

    router_overhead_pct = round(
        100.0
        * (growing["active_params"] - fixed["active_params"])
        / max(1, fixed["active_params"]),
        4,
    )

    gate_passed = bool(
        growing["snapshot_max_abs_diff"] <= 1e-6
        and growing["active_expert_params"] == fixed["active_expert_params"]
        and growing["active_params"] <= int(fixed["active_params"] * 1.001)
        and growing["total_params"] > fixed["total_params"]
        and spawns_novel >= 2
        and spawns_repeat == 0
        and growing["protected_experts"] >= 1
        and probe.get("trap_bounded_ok", False)
        and growing["retention_a_final"] >= 0.85
        and growing["mean_multi_regime_survival"] >= fixed["mean_multi_regime_survival"]
    )

    out_dir = Path(cfg.snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "run_name": cfg.run_name,
        "device": str(resolve_device(cfg.device)),
        "gpus": gpu_inventory(),
        "router_active_param_overhead_pct": router_overhead_pct,
        "growing_brain": growing,
        "fixed_baseline": fixed,
        "stage4_gate_passed": gate_passed,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 4 Growth & Three-Factor Plasticity.")
    parser.add_argument("--config", type=str, default="configs/stage4_local.yaml")
    args = parser.parse_args()
    cfg = load_stage4_config(args.config)
    summary = run_stage4(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
