"""Stage 1 Never-Frozen Wake/Sleep life loop, snapshot parity check, and Stage 1 exit evaluation."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from seed_brain.brain.baseline_agent import ACTION_DIM, Stage1BaselineBrain
from seed_brain.brain.drives import HomeostaticDrives
from seed_brain.brain.snapshot import (
    BrainSnapshot,
    capture_rng_state,
    load_snapshot,
    restore_rng_state,
    save_snapshot,
)
from seed_brain.config import gpu_inventory, resolve_device
from seed_brain.train.smoke import seed_everything
from seed_brain.world.physics2d import (
    ENTITY_FEAT_DIM,
    SELF_STATE_DIM,
    Physics2DWorld,
    PhysicsWorldConfig,
    WorldObservation,
    benchmark_world,
)


@dataclass(frozen=True)
class Stage1Config:
    """Hyperparameters and loop settings for Stage 1."""

    run_name: str = "stage1_local"
    seed: int = 42
    device: str = "auto"
    num_envs: int = 8
    total_env_steps: int = 120000
    rollout_steps: int = 64
    sleep_every_cycles: int = 6
    sleep_steps: int = 6
    sleep_batch_size: int = 128
    fast_buffer_capacity: int = 2048
    d_model: int = 192
    latent_dim: int = 192
    num_heads: int = 4
    num_layers: int = 2
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_epochs: int = 4
    minibatch_size: int = 128
    clip_eps: float = 0.2
    entropy_coef: float = 0.015
    value_coef: float = 0.5
    dynamics_coef: float = 0.25
    random_eval_steps: int = 12000
    snapshot_dir: str = "experiments/stage1_local"


def load_stage1_config(path: str | Path) -> Stage1Config:
    """Load Stage1Config from YAML."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return Stage1Config(**raw)


def _batch_obs_to_tensors(
    obs_list: list[WorldObservation], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    self_arr = np.stack([o.self_state for o in obs_list], axis=0)
    ent_arr = np.stack([o.entities for o in obs_list], axis=0)
    mask_arr = np.stack([o.entity_mask for o in obs_list], axis=0)
    return (
        torch.from_numpy(self_arr).to(device),
        torch.from_numpy(ent_arr).to(device),
        torch.from_numpy(mask_arr).to(device),
    )


class SurpriseReplayBuffer:
    """Bounded fast episodic buffer storing high-surprise transitions for micro-sleep replay."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.items: deque[dict[str, Any]] = deque(maxlen=capacity)

    def add_batch(
        self,
        self_s: np.ndarray,
        ent: np.ndarray,
        mask: np.ndarray,
        act: np.ndarray,
        next_self: np.ndarray,
        next_ent: np.ndarray,
        next_mask: np.ndarray,
        rew: np.ndarray,
        ret: np.ndarray,
        surprise: np.ndarray,
    ) -> None:
        # Store top 25% highest-surprise transitions from the wake batch.
        n = len(surprise)
        keep_k = max(1, n // 4)
        top_idx = np.argsort(surprise)[-keep_k:]
        for idx in top_idx:
            self.items.append(
                {
                    "self_s": self_s[idx].astype(np.float32),
                    "ent": ent[idx].astype(np.float32),
                    "mask": mask[idx].astype(bool),
                    "act": act[idx].astype(np.float32),
                    "next_self": next_self[idx].astype(np.float32),
                    "next_ent": next_ent[idx].astype(np.float32),
                    "next_mask": next_mask[idx].astype(bool),
                    "rew": float(rew[idx]),
                    "ret": float(ret[idx]),
                    "surprise": float(surprise[idx]),
                }
            )

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        idx = np.random.randint(0, len(self.items), size=batch_size)
        picked = [self.items[i] for i in idx]
        return {
            "self_s": torch.from_numpy(np.stack([p["self_s"] for p in picked])).to(device),
            "ent": torch.from_numpy(np.stack([p["ent"] for p in picked])).to(device),
            "mask": torch.from_numpy(np.stack([p["mask"] for p in picked])).to(device),
            "act": torch.from_numpy(np.stack([p["act"] for p in picked])).to(device),
            "next_self": torch.from_numpy(np.stack([p["next_self"] for p in picked])).to(device),
            "next_ent": torch.from_numpy(np.stack([p["next_ent"] for p in picked])).to(device),
            "next_mask": torch.from_numpy(np.stack([p["next_mask"] for p in picked])).to(device),
            "rew": torch.tensor([p["rew"] for p in picked], dtype=torch.float32, device=device),
            "ret": torch.tensor([p["ret"] for p in picked], dtype=torch.float32, device=device),
        }

    def export_list(self) -> list[dict[str, Any]]:
        return list(self.items)

    def load_list(self, entries: list[dict[str, Any]]) -> None:
        self.items = deque(entries, maxlen=self.capacity)


def measure_random_baseline(
    world_cfg: PhysicsWorldConfig, total_steps: int, seed: int
) -> dict[str, float]:
    """Run a uniform random thrust baseline in the same world for Stage 1 comparison."""
    world = Physics2DWorld(cfg=world_cfg, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    completed_lengths: list[int] = []
    food_eaten = 0
    hazard_hits = 0

    for _ in range(total_steps):
        action = rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
        _, ev = world.step(action)
        food_eaten += int(ev["ate_food"])
        if ev["hit_hazard"]:
            hazard_hits += 1
        if ev["died"] or ev["timed_out"]:
            completed_lengths.append(int(ev["episode_steps"]))
            world.reset()

    if not completed_lengths:
        completed_lengths.append(world.episode_steps)

    scale_1k = 1000.0 / max(1, total_steps)
    return {
        "steps": float(total_steps),
        "episodes": float(len(completed_lengths)),
        "mean_survival_steps": float(np.mean(completed_lengths)),
        "food_per_1k_steps": food_eaten * scale_1k,
        "hazards_per_1k_steps": hazard_hits * scale_1k,
    }


def _compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation over (T, E) arrays."""
    t_steps, num_envs = rewards.shape
    adv = np.zeros((t_steps, num_envs), dtype=np.float32)
    last_gae = np.zeros(num_envs, dtype=np.float32)
    for t in reversed(range(t_steps)):
        non_terminal = 1.0 - dones[t]
        next_val = next_values if t == t_steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


def _compute_grounded_dynamics_loss(
    brain: Stage1BaselineBrain,
    latent: torch.Tensor,
    act: torch.Tensor,
    next_self: torch.Tensor,
    next_ent: torch.Tensor,
    next_mask: torch.Tensor,
    rew: torch.Tensor,
) -> torch.Tensor:
    """Grounded next-vitals + reward + detached latent transition loss (prevents collapse)."""
    pred_next_self, pred_rew, pred_next_lat = brain.predict_dynamics(latent, act)
    with torch.no_grad():
        target_next_lat = brain.encode(next_self, next_ent, next_mask)
    return (
        F.mse_loss(pred_next_self, next_self)
        + F.mse_loss(pred_rew, rew)
        + 0.1 * F.mse_loss(pred_next_lat, target_next_lat)
    )


def _run_wake_update(
    brain: Stage1BaselineBrain,
    optimizer: torch.optim.Optimizer,
    cfg: Stage1Config,
    batch_tensors: dict[str, torch.Tensor],
) -> tuple[float, float]:
    """Run bounded online PPO + grounded world dynamics prediction update during Wake."""
    total_samples = batch_tensors["self_s"].shape[0]
    adv = batch_tensors["adv"]
    adv = (adv - adv.mean()) / adv.std().clamp_min(1e-6)

    policy_losses: list[float] = []
    dyn_losses: list[float] = []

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

            dyn_loss = _compute_grounded_dynamics_loss(
                brain,
                latent,
                batch_tensors["act"][mb],
                batch_tensors["next_self"][mb],
                batch_tensors["next_ent"][mb],
                batch_tensors["next_mask"][mb],
                batch_tensors["rew"][mb],
            )

            loss = (
                policy_loss
                + cfg.value_coef * value_loss
                - cfg.entropy_coef * entropy.mean()
                + cfg.dynamics_coef * dyn_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
            optimizer.step()

            policy_losses.append(float(policy_loss.item()))
            dyn_losses.append(float(dyn_loss.item()))

    return float(np.mean(policy_losses)), float(np.mean(dyn_losses))


def _run_sleep_consolidation(
    brain: Stage1BaselineBrain,
    optimizer: torch.optim.Optimizer,
    replay: SurpriseReplayBuffer,
    cfg: Stage1Config,
    device: torch.device,
) -> float:
    """Run micro-sleep replay consolidation over high-surprise episodic memories."""
    if len(replay.items) < cfg.sleep_batch_size:
        return 0.0

    losses: list[float] = []
    for _ in range(cfg.sleep_steps):
        batch = replay.sample(cfg.sleep_batch_size, device=device)
        latent = brain.encode(batch["self_s"], batch["ent"], batch["mask"])
        value = brain.value_from_latent(latent)
        dyn_loss = _compute_grounded_dynamics_loss(
            brain,
            latent,
            batch["act"],
            batch["next_self"],
            batch["next_ent"],
            batch["next_mask"],
            batch["rew"],
        )
        loss = dyn_loss + 0.5 * F.mse_loss(value, batch["ret"])

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 0.5)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


def run_stage1(cfg: Stage1Config, world_cfg: PhysicsWorldConfig | None = None) -> dict[str, Any]:
    """Run Stage 1 Never-Frozen Wake/Sleep life loop and evaluate against Stage 1 exit gates."""
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    world_cfg = world_cfg or PhysicsWorldConfig()

    world_sps = benchmark_world(steps=5000, seed=cfg.seed)
    random_stats = measure_random_baseline(world_cfg, total_steps=cfg.random_eval_steps, seed=cfg.seed)

    envs = [Physics2DWorld(cfg=world_cfg, seed=cfg.seed + i * 17) for i in range(cfg.num_envs)]
    obs_list = [env.reset() for env in envs]
    drives = HomeostaticDrives()

    brain = Stage1BaselineBrain(
        d_model=cfg.d_model,
        latent_dim=cfg.latent_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
    ).to(device)
    param_count = sum(p.numel() for p in brain.parameters())
    optimizer = torch.optim.AdamW(brain.parameters(), lr=cfg.lr)
    replay = SurpriseReplayBuffer(capacity=cfg.fast_buffer_capacity)

    steps_per_cycle = cfg.rollout_steps * cfg.num_envs
    num_cycles = max(1, cfg.total_env_steps // steps_per_cycle)

    # Track live non-frozen performance across episodes over lifetime.
    episode_lengths: list[int] = []
    episode_food: list[int] = []
    episode_caches: list[int] = []
    episode_hazards: list[int] = []
    running_food = [0] * cfg.num_envs
    running_caches = [0] * cfg.num_envs
    running_hazards = [0] * cfg.num_envs
    sleep_losses: list[float] = []
    dyn_losses: list[float] = []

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
        buf_rew = np.zeros((t_len, n_env), dtype=np.float32)
        buf_done = np.zeros((t_len, n_env), dtype=np.float32)

        brain.train()
        for t in range(t_len):
            s_t, e_t, m_t = _batch_obs_to_tensors(obs_list, device)
            with torch.no_grad():
                act_t, pre_t, lp_t, val_t, _ = brain.act(s_t, e_t, m_t)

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
                running_caches[i] += int(ev.get("uncovered_cache", 0))
                if ev["hit_hazard"]:
                    running_hazards[i] += 1

                done = bool(ev["died"] or ev["timed_out"])
                buf_rew[t, i] = drive_info.reward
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

        # Bootstrap final value & compute GAE
        s_last, e_last, m_last = _batch_obs_to_tensors(obs_list, device)
        with torch.no_grad():
            _, _, _, next_val_t, _ = brain.act(s_last, e_last, m_last)
        adv_np, ret_np = _compute_gae(
            buf_rew, buf_val, buf_done, next_val_t.cpu().numpy(), cfg.gamma, cfg.gae_lambda
        )

        flat = t_len * n_env
        wake_tensors = {
            "self_s": torch.from_numpy(buf_self.reshape(flat, SELF_STATE_DIM)).to(device),
            "ent": torch.from_numpy(
                buf_ent.reshape(flat, world_cfg.max_visible_entities, ENTITY_FEAT_DIM)
            ).to(device),
            "mask": torch.from_numpy(
                buf_mask.reshape(flat, world_cfg.max_visible_entities)
            ).to(device),
            "next_self": torch.from_numpy(buf_next_self.reshape(flat, SELF_STATE_DIM)).to(device),
            "next_ent": torch.from_numpy(
                buf_next_ent.reshape(flat, world_cfg.max_visible_entities, ENTITY_FEAT_DIM)
            ).to(device),
            "next_mask": torch.from_numpy(
                buf_next_mask.reshape(flat, world_cfg.max_visible_entities)
            ).to(device),
            "act": torch.from_numpy(buf_act.reshape(flat, ACTION_DIM)).to(device),
            "pre_tanh": torch.from_numpy(buf_pre.reshape(flat, ACTION_DIM)).to(device),
            "old_lp": torch.from_numpy(buf_lp.reshape(flat)).to(device),
            "rew": torch.from_numpy(buf_rew.reshape(flat)).to(device),
            "ret": torch.from_numpy(ret_np.reshape(flat)).to(device),
            "adv": torch.from_numpy(adv_np.reshape(flat)).to(device),
        }

        # Vectorized batch surprise scoring before wake update.
        with torch.no_grad():
            lat_batch = brain.encode(wake_tensors["self_s"], wake_tensors["ent"], wake_tensors["mask"])
            pred_ns, pred_r, _ = brain.predict_dynamics(lat_batch, wake_tensors["act"])
            surprise_np = (
                (pred_ns - wake_tensors["next_self"]).pow(2).mean(dim=-1)
                + (pred_r - wake_tensors["rew"]).pow(2)
            ).cpu().numpy()

        _, dyn_loss = _run_wake_update(brain, optimizer, cfg, wake_tensors)
        dyn_losses.append(dyn_loss)

        replay.add_batch(
            buf_self.reshape(flat, SELF_STATE_DIM),
            buf_ent.reshape(flat, world_cfg.max_visible_entities, ENTITY_FEAT_DIM),
            buf_mask.reshape(flat, world_cfg.max_visible_entities),
            buf_act.reshape(flat, ACTION_DIM),
            buf_next_self.reshape(flat, SELF_STATE_DIM),
            buf_next_ent.reshape(flat, world_cfg.max_visible_entities, ENTITY_FEAT_DIM),
            buf_next_mask.reshape(flat, world_cfg.max_visible_entities),
            buf_rew.reshape(flat),
            ret_np.reshape(flat),
            surprise_np,
        )

        if cycle % cfg.sleep_every_cycles == 0:
            s_loss = _run_sleep_consolidation(brain, optimizer, replay, cfg, device)
            if s_loss > 0.0:
                sleep_losses.append(s_loss)

        if cycle % 10 == 0 or cycle == num_cycles:
            tail = slice(-20, None)
            recent_surv = float(np.mean(episode_lengths[tail])) if episode_lengths else 0.0
            recent_steps = max(1, int(np.sum(episode_lengths[tail]))) if episode_lengths else 1
            recent_food_1k = (
                float(np.sum(episode_food[tail]) * 1000.0 / recent_steps) if episode_food else 0.0
            )
            print(
                f"[cycle {cycle}/{num_cycles}] steps={cycle * steps_per_cycle} "
                f"episodes={len(episode_lengths)} recent_surv={recent_surv:.1f} "
                f"recent_food_1k={recent_food_1k:.2f} dyn_loss={dyn_loss:.4f}",
                flush=True,
            )

    elapsed = max(1e-6, time.perf_counter() - t_start)
    total_steps_run = num_cycles * steps_per_cycle

    # Compare early live window vs late live window (never frozen!)
    if not episode_lengths:
        episode_lengths = [e.episode_steps for e in envs]
        episode_food = running_food
        episode_caches = running_caches
        episode_hazards = running_hazards

    q = max(1, len(episode_lengths) // 4)
    early_surv = float(np.mean(episode_lengths[:q]))
    late_surv = float(np.mean(episode_lengths[-q:]))
    late_steps_sum = max(1, int(np.sum(episode_lengths[-q:])))
    late_food_per_1k = float(np.sum(episode_food[-q:]) * 1000.0 / late_steps_sum)
    late_caches_per_1k = float(np.sum(episode_caches[-q:]) * 1000.0 / late_steps_sum)
    late_hazards_per_1k = float(np.sum(episode_hazards[-q:]) * 1000.0 / late_steps_sum)

    # Save & verify BrainSnapshot round-trip parity
    out_dir = Path(cfg.snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_path = out_dir / "stage1_baseline.pt"
    snapshot = BrainSnapshot(
        lifetime_id=cfg.run_name,
        step=total_steps_run,
        regime_name="physics2d_v1",
        model_state=brain.state_dict(),
        module_topology=brain.export_topology(),
        fast_buffer=replay.export_list(),
        drives_state=drives.export_state(),
        rng_state=capture_rng_state(),
        metadata={"param_count": param_count, "device": str(device)},
    )
    save_snapshot(snapshot, snap_path)

    s_probe, e_probe, m_probe = _batch_obs_to_tensors(obs_list, device)
    brain.eval()
    with torch.no_grad():
        expected_act, _, _, expected_val, _ = brain.act(s_probe, e_probe, m_probe, deterministic=True)

    loaded = load_snapshot(snap_path)
    restored = Stage1BaselineBrain.from_topology(loaded.module_topology).to(device)
    restored.load_state_dict(loaded.model_state)
    restored_drives = HomeostaticDrives()
    restored_drives.load_state(loaded.drives_state)
    restore_rng_state(loaded.rng_state)

    restored.eval()
    with torch.no_grad():
        actual_act, _, _, actual_val, _ = restored.act(s_probe, e_probe, m_probe, deterministic=True)

    snap_diff = float(
        max(
            (expected_act - actual_act).abs().max().item(),
            (expected_val - actual_val).abs().max().item(),
        )
    )
    if snap_diff > 1e-6:
        raise AssertionError(f"Stage 1 snapshot parity failed: diff={snap_diff}")

    metrics: dict[str, Any] = {
        "run_name": cfg.run_name,
        "device": str(device),
        "gpus": gpu_inventory(),
        "param_count": param_count,
        "world_steps_per_sec": round(world_sps, 1),
        "total_steps_run": total_steps_run,
        "wall_seconds": round(elapsed, 2),
        "train_env_steps_per_sec": round(total_steps_run / elapsed, 1),
        "completed_episodes": len(episode_lengths),
        "random_baseline": random_stats,
        "live_early_survival_steps": round(early_surv, 2),
        "live_late_survival_steps": round(late_surv, 2),
        "live_late_food_per_1k": round(late_food_per_1k, 2),
        "live_late_caches_per_1k": round(late_caches_per_1k, 2),
        "live_late_hazards_per_1k": round(late_hazards_per_1k, 2),
        "survival_mode_steps": drives.survival_steps,
        "safe_explore_mode_steps": drives.safe_explore_steps,
        "final_dyn_loss": round(dyn_losses[-1], 5) if dyn_losses else None,
        "final_sleep_loss": round(sleep_losses[-1], 5) if sleep_losses else None,
        "fast_buffer_entries": len(loaded.fast_buffer),
        "snapshot_max_abs_diff": snap_diff,
        "stage1_gate_passed": bool(
            world_sps >= 1000.0
            and late_surv > random_stats["mean_survival_steps"] * 1.5
            and late_food_per_1k > random_stats["food_per_1k_steps"]
            and snap_diff <= 1e-6
            and drives.survival_steps > 0
            and drives.safe_explore_steps > 0
        ),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 Never-Frozen Baseline.")
    parser.add_argument("--config", type=str, default="configs/stage1_local.yaml")
    args = parser.parse_args()
    cfg = load_stage1_config(args.config)
    metrics = run_stage1(cfg)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
