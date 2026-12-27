"""Stage 6 Runner: Multi-Agent Sandbox, Emergent Signaling, 250M+ Sparse Scale & Local PC Benchmark."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, replace
import json
import math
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
from seed_brain.brain.local_learning import PredictiveCodingSparseCortex
from seed_brain.brain.multi_agent_brain import (
    ShardedSparseModularCortex,
    Stage6MultiAgentBrain,
    estimate_sparse_brain_params,
)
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
from seed_brain.train.stage1 import _compute_gae
from seed_brain.world.multi_agent import (
    MA_ENTITY_FEAT_DIM,
    MA_NUM_ENTITY_TYPES,
    MA_SELF_STATE_DIM,
    MultiAgentPhysics2DWorld,
    MultiAgentWorldConfig,
    VectorMultiAgentWorld,
    benchmark_multi_agent_world,
)
from seed_brain.world.regimes import DEFAULT_REGIMES, REGIME_A, REGIME_B, RegimeSpec


@dataclass(frozen=True)
class Stage6Config:
    """Configuration for Stage 6 Multi-Agent Co-Evolution, Signaling & Sparse Scaling."""

    run_name: str = "stage6_local"
    seed: int = 42
    device: str = "auto"
    multi_gpu_mode: str = "auto"  # "auto" | "brain_per_gpu" | "shard_experts" | "single"
    num_agents: int = 2
    sig_vocab: int = 6
    world_size: float = 9.4
    vision_radius: float = 2.65
    peer_vision_radius: float = 2.65
    close_sense_radius: float = 2.25
    num_food: int = 8
    num_hazards: int = 2
    num_obstacles: int = 2
    num_heavy_blocks: int = 1
    food_energy_gain: float = 0.25
    food_health_gain: float = 0.06
    energy_decay_per_step: float = 0.0046
    heavy_contact_margin: float = 0.85
    heavy_coop_charge_steps: int = 1
    max_episode_steps: int = 1200

    num_envs: int = 16
    rollout_steps: int = 112
    cycles_per_novel_regime: int = 34
    cycles_per_shift_regime: int | None = None
    cycles_per_repeat_regime: int = 10
    return_eval_cycles: int = 14
    benchmark_cycles: int = 12
    eval_episodes: int = 40

    d_model: int = 160
    latent_dim: int = 160
    num_heads: int = 4
    num_layers: int = 2
    comm_dim: int = 64
    expert_hidden_dim: int = 224
    initial_experts: int = 4
    max_experts: int = 10
    top_k: int = 2
    wm_hidden: int = 224

    # Sparse scale blueprint verified even on smaller local GPUs (real weights run on Kaggle T4 x2)
    scale_target_d_model: int = 512
    scale_target_latent_dim: int = 512
    scale_target_num_heads: int = 8
    scale_target_num_layers: int = 3
    scale_target_comm_dim: int = 128
    scale_target_expert_hidden_dim: int = 2048
    scale_target_initial_experts: int = 120
    scale_target_max_experts: int = 136
    scale_target_top_k: int = 2
    scale_target_wm_hidden: int = 384

    growth_warmup_cycles: int = 8
    growth_cooldown_cycles: int = 7
    novelty_patience: int = 2
    error_spike_ratio: float = 1.18
    protect_mature_age: int = 16

    fast_buffer_capacity: int = 1536
    reservoir_capacity: int = 4096
    consolidation_steps_per_cycle: int = 4
    consolidation_batch_size: int = 192
    consolidation_policy_coef: float = 2.2
    consolidation_value_coef: float = 0.40

    lr: float = 0.0006
    gamma: float = 0.985
    gae_lambda: float = 0.95
    ppo_epochs: int = 4
    minibatch_size: int = 256
    clip_eps: float = 0.2
    entropy_coef: float = 0.012
    comm_entropy_coef: float = 0.005
    comm_mi_coef: float = 0.35
    intelligibility_coef: float = 0.55
    value_coef: float = 0.20
    wm_coef: float = 0.35
    entity_pred_coef: float = 0.25
    peer_pred_coef: float = 0.35
    pc_lr: float = 0.20
    hebb_lr: float = 0.08

    snapshot_dir: str = "experiments/stage6_local"
    resume_from: str | None = None


def load_stage6_config(path: str | Path) -> Stage6Config:
    """Load Stage6Config from YAML file."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return Stage6Config(**raw)


def _stage6_world_config(cfg: Stage6Config) -> MultiAgentWorldConfig:
    return MultiAgentWorldConfig(
        num_agents=cfg.num_agents,
        sig_vocab=cfg.sig_vocab,
        world_size=cfg.world_size,
        vision_radius=cfg.vision_radius,
        peer_vision_radius=cfg.peer_vision_radius,
        close_sense_radius=cfg.close_sense_radius,
        num_food=cfg.num_food,
        num_hazards=cfg.num_hazards,
        num_obstacles=cfg.num_obstacles,
        num_heavy_blocks=cfg.num_heavy_blocks,
        food_energy_gain=cfg.food_energy_gain,
        food_health_gain=cfg.food_health_gain,
        energy_decay_per_step=cfg.energy_decay_per_step,
        heavy_contact_margin=cfg.heavy_contact_margin,
        heavy_coop_charge_steps=cfg.heavy_coop_charge_steps,
        max_episode_steps=cfg.max_episode_steps,
    )


class MultiAgentReplayMemory:
    """Perceptual-bucket episodic memory for Stage 6 multi-agent continual retention."""

    def __init__(
        self,
        fast_capacity: int = 1536,
        reservoir_capacity: int = 4096,
        num_buckets: int = 8,
        seed: int = 42,
    ) -> None:
        self.fast_capacity = fast_capacity
        self.reservoir_capacity = reservoir_capacity
        self.num_buckets = num_buckets
        self.rng = np.random.default_rng(seed)
        self.sig_dim = MA_NUM_ENTITY_TYPES + 3  # 11 dims

        self.fast_buffer: deque[dict[str, Any]] = deque(maxlen=fast_capacity)
        self.buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_buckets)]
        self.bucket_centroids = np.zeros((num_buckets, self.sig_dim), dtype=np.float32)
        self.bucket_initialized = np.zeros(num_buckets, dtype=bool)
        self.bucket_seen = np.zeros(num_buckets, dtype=np.int64)
        self.total_seen = 0

    @staticmethod
    def context_signature(ent: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Compute observable perceptual regime signature ignoring Noisy-TV & Peer chatter."""
        valid = ent[mask] if np.any(mask) else ent[:1]
        mean_types = 0.20 * valid[:, :MA_NUM_ENTITY_TYPES].mean(axis=0)
        static_valid = valid[(valid[:, 5] < 0.5) & (valid[:, 6] < 0.5)]
        mean_sig = (
            float(static_valid[:, MA_NUM_ENTITY_TYPES + 5].mean())
            if len(static_valid) > 0
            else 0.0
        )
        sig = np.concatenate([mean_types, [1.0, 2.0 * mean_sig, 2.0 * abs(mean_sig)]]).astype(
            np.float32
        )
        return sig / max(1e-6, float(np.linalg.norm(sig)))

    def _assign_bucket(self, sig: np.ndarray) -> int:
        active = np.where(self.bucket_initialized)[0]
        if active.size > 0:
            sims = self.bucket_centroids[active] @ sig
            best_pos = int(np.argmax(sims))
            best_idx = int(active[best_pos])
            if float(sims[best_pos]) >= 0.85 or active.size == self.num_buckets:
                upd = 0.97 * self.bucket_centroids[best_idx] + 0.03 * sig
                self.bucket_centroids[best_idx] = upd / max(1e-6, float(np.linalg.norm(upd)))
                return best_idx
        free = np.where(~self.bucket_initialized)[0]
        new_idx = int(free[0])
        self.bucket_centroids[new_idx] = sig
        self.bucket_initialized[new_idx] = True
        return new_idx

    def add_batch(self, items: list[dict[str, Any]], max_add: int = 384) -> int | None:
        if not items:
            return None
        if len(items) > max_add:
            order = np.argsort([float(x.get("priority", 0.0)) for x in items])[::-1][:max_add]
            items = [items[int(i)] for i in order]

        mean_ent = np.stack([x["entities"] for x in items], axis=0).reshape(-1, MA_ENTITY_FEAT_DIM)
        mean_mask = np.stack([x["entity_mask"] for x in items], axis=0).reshape(-1)
        sig = self.context_signature(mean_ent, mean_mask)
        b_idx = self._assign_bucket(sig)
        per_bucket = max(16, self.reservoir_capacity // max(1, int(self.bucket_initialized.sum())))

        bucket = self.buckets[b_idx]
        for item in items:
            self.total_seen += 1
            self.fast_buffer.append(item)
            self.bucket_seen[b_idx] += 1
            if len(bucket) < per_bucket:
                bucket.append(item)
            else:
                j = int(self.rng.integers(0, self.bucket_seen[b_idx]))
                if j < per_bucket:
                    bucket[j] = item
        return b_idx

    def sample_consolidation(
        self,
        batch_size: int,
        exclude_bucket: int | None = None,
        only_bucket: int | None = None,
    ) -> list[dict[str, Any]]:
        if only_bucket is not None:
            b = self.buckets[only_bucket]
            if not b:
                return []
            take = min(len(b), batch_size)
            idxs = self.rng.choice(len(b), size=take, replace=False)
            return [b[int(i)] for i in idxs]
        non_empty = [
            b for idx, b in enumerate(self.buckets) if b and (exclude_bucket is None or idx != exclude_bucket)
        ]
        if not non_empty:
            return []
        samples: list[dict[str, Any]] = []
        per_b = max(1, batch_size // len(non_empty))
        for b in non_empty:
            take = min(len(b), per_b)
            idxs = self.rng.choice(len(b), size=take, replace=False)
            samples.extend(b[int(i)] for i in idxs)
        return samples

    def export_state(self) -> dict[str, Any]:
        return {
            "total_seen": self.total_seen,
            "bucket_initialized": self.bucket_initialized.tolist(),
            "bucket_seen": self.bucket_seen.tolist(),
            "bucket_centroids": self.bucket_centroids.tolist(),
            "buckets": self.buckets,
            "fast_buffer": list(self.fast_buffer),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        self.total_seen = int(state.get("total_seen", 0))
        self.bucket_initialized = np.array(state["bucket_initialized"], dtype=bool)
        self.bucket_seen = np.array(state["bucket_seen"], dtype=np.int64)
        self.bucket_centroids = np.array(state["bucket_centroids"], dtype=np.float32)
        self.buckets = state.get("buckets", [[] for _ in range(self.num_buckets)])
        self.fast_buffer = deque(state.get("fast_buffer", []), maxlen=self.fast_capacity)


def _resolve_agent_devices(cfg: Stage6Config) -> tuple[list[torch.device], list[torch.device]]:
    """Assign primary host device per brain and optional multi-GPU expert shard list."""
    primary = resolve_device(cfg.device)
    if primary.type != "cuda" or torch.cuda.device_count() <= 1 or cfg.multi_gpu_mode == "single":
        return [primary for _ in range(cfg.num_agents)], [primary]

    all_gpus = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
    if cfg.multi_gpu_mode == "shard_experts":
        return [primary for _ in range(cfg.num_agents)], all_gpus

    # Default / "brain_per_gpu": each independent brain runs on its own GPU across T4 x2.
    brain_devs = [all_gpus[i % len(all_gpus)] for i in range(cfg.num_agents)]
    return brain_devs, all_gpus


def _make_optimizer(brain: Stage6MultiAgentBrain, lr: float) -> torch.optim.Optimizer:
    params = [p for p in brain.parameters() if p.requires_grad]
    return torch.optim.Adam(params, lr=lr, eps=1e-5)


def _shannon_entropy_bits(probs: np.ndarray) -> float:
    p = probs[probs > 1e-12]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log2(p)).sum())


def _mutual_information_mm_bits(x: np.ndarray, y: np.ndarray, nx: int, ny: int) -> float:
    """Miller-Madow bias-corrected discrete mutual information I(X; Y) in bits."""
    n = int(x.size)
    if n < 10:
        return 0.0
    joint = np.zeros((nx, ny), dtype=np.float64)
    np.add.at(joint, (x, y), 1.0)
    joint /= float(n)
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 1e-12
    ratio = np.where(nz, joint / np.maximum(px * py, 1e-12), 1.0)
    mi_raw = float(np.sum(np.where(nz, joint * np.log2(ratio), 0.0)))
    # Finite-sample Miller-Madow debiasing prevents noise from looking like signal transfer.
    kx = int((px.squeeze() > 0).sum())
    ky = int((py.squeeze() > 0).sum())
    mm_corr = max(0, (kx - 1) * (ky - 1)) / (2.0 * float(n) * math.log(2.0))
    return max(0.0, mi_raw - mm_corr)


def compute_signal_information_metrics(
    signals: np.ndarray,
    contexts: np.ndarray,
    listener_actions: np.ndarray,
    sig_vocab: int,
    seed: int = 42,
) -> dict[str, float]:
    """Compute grounded MI(signal; speaker_context), MI(signal; listener_action), and entropy."""
    if signals.size < 16:
        return {
            "signal_entropy_bits": 0.0,
            "mi_signal_context_bits": 0.0,
            "mi_signal_listener_action_bits": 0.0,
            "mi_listener_shuffle_lift_bits": 0.0,
        }
    flat_s = signals.reshape(-1).astype(np.int64)
    flat_c = contexts.reshape(-1).astype(np.int64)
    flat_a = listener_actions.reshape(-1).astype(np.int64)

    counts = np.bincount(flat_s, minlength=sig_vocab).astype(np.float64)
    probs = counts / max(1.0, float(counts.sum()))
    h_sig = _shannon_entropy_bits(probs)

    n_ctx = int(flat_c.max()) + 1
    n_act = int(flat_a.max()) + 1
    mi_ctx = _mutual_information_mm_bits(flat_s, flat_c, nx=sig_vocab, ny=max(2, n_ctx))
    mi_act = _mutual_information_mm_bits(flat_s, flat_a, nx=sig_vocab, ny=max(2, n_act))

    rng = np.random.default_rng(seed)
    perm_s = rng.permutation(flat_s)
    mi_act_shuf = _mutual_information_mm_bits(perm_s, flat_a, nx=sig_vocab, ny=max(2, n_act))

    return {
        "signal_entropy_bits": h_sig,
        "mi_signal_context_bits": mi_ctx,
        "mi_signal_listener_action_bits": mi_act,
        "mi_listener_shuffle_lift_bits": max(0.0, mi_act - mi_act_shuf),
    }


def _discretize_action_compass(act: np.ndarray) -> np.ndarray:
    """Bin continuous 2D action into 9 bins (0: idle, 1..8: compass sectors)."""
    mag = np.linalg.norm(act, axis=-1)
    bins = np.zeros(act.shape[:-1], dtype=np.int64)
    moving = mag > 0.20
    ang = np.arctan2(act[..., 1], act[..., 0])  # [-pi, pi]
    sector = np.floor(((ang + math.pi) / (2.0 * math.pi)) * 8.0).astype(np.int64) % 8
    bins[moving] = 1 + sector[moving]
    return bins


def _save_multi_agent_snapshots(
    brains: list[Stage6MultiAgentBrain],
    memories: list[MultiAgentReplayMemory],
    growths: list[NoveltyGrowthController],
    drives_list: list[HomeostaticDrives],
    step: int,
    regime_name: str,
    snapshot_dir: Path,
    lifetime_prefix: str = "stage6",
) -> list[Path]:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    rng_state = capture_rng_state()
    for a_idx, brain in enumerate(brains):
        snap = BrainSnapshot(
            lifetime_id=f"{lifetime_prefix}_agent_{a_idx}",
            step=step,
            regime_name=regime_name,
            model_state=brain.state_dict_cpu(),
            module_topology=brain.export_topology(),
            fast_buffer=list(memories[a_idx].fast_buffer)[-128:],
            memory_state=memories[a_idx].export_state(),
            plasticity_state={k: v.detach().cpu() for k, v in brain.plastic_head.state_dict().items()},
            drives_state=drives_list[a_idx].export_state(),
            curiosity_state={"growth": growths[a_idx].export_state()},
            rng_state=rng_state if a_idx == 0 else {},
            metadata={
                "agent_index": a_idx,
                "total_params": brain.total_param_count(),
                "active_params": brain.active_param_count(),
                "cortex_mode": brain.cortex_mode,
            },
        )
        p = save_snapshot(snap, snapshot_dir / f"brain_{a_idx}.pt")
        paths.append(p)
    return paths


def _restore_multi_agent_snapshots(
    resume_dir: Path,
    cfg: Stage6Config,
    brain_devs: list[torch.device],
    all_gpus: list[torch.device],
) -> tuple[
    list[Stage6MultiAgentBrain],
    list[MultiAgentReplayMemory],
    list[NoveltyGrowthController],
    list[HomeostaticDrives],
    int,
]:
    brains: list[Stage6MultiAgentBrain] = []
    memories: list[MultiAgentReplayMemory] = []
    growths: list[NoveltyGrowthController] = []
    drives_list: list[HomeostaticDrives] = []
    resumed_step = 0
    for a_idx in range(cfg.num_agents):
        snap = load_snapshot(resume_dir / f"brain_{a_idx}.pt")
        resumed_step = max(resumed_step, snap.step)
        brain = Stage6MultiAgentBrain.from_topology(snap.module_topology).to(brain_devs[a_idx])
        brain.load_state_dict(snap.model_state, strict=True)
        if cfg.multi_gpu_mode == "shard_experts" and len(all_gpus) > 1:
            brain.shard_experts(all_gpus)
        brains.append(brain)

        mem = MultiAgentReplayMemory(
            fast_capacity=cfg.fast_buffer_capacity,
            reservoir_capacity=cfg.reservoir_capacity,
            seed=cfg.seed + a_idx * 13,
        )
        mem.load_state(snap.memory_state)
        memories.append(mem)

        g = NoveltyGrowthController(
            sig_dim=MA_NUM_ENTITY_TYPES + 3,
            warmup_cycles=cfg.growth_warmup_cycles,
            cooldown_cycles=cfg.growth_cooldown_cycles,
            novelty_patience=cfg.novelty_patience,
            error_spike_ratio=cfg.error_spike_ratio,
        )
        g.load_state(snap.curiosity_state.get("growth", {}))
        growths.append(g)
        drives_list.append(HomeostaticDrives())
        if a_idx == 0 and snap.rng_state:
            restore_rng_state(snap.rng_state)
    return brains, memories, growths, drives_list, resumed_step


def _init_agents(
    cfg: Stage6Config,
    cortex_mode: str,
    brain_devs: list[torch.device],
    all_gpus: list[torch.device],
) -> tuple[
    list[Stage6MultiAgentBrain],
    list[MultiAgentReplayMemory],
    list[NoveltyGrowthController],
    list[LearningProgressCuriosity],
    list[HomeostaticDrives],
]:
    brains: list[Stage6MultiAgentBrain] = []
    memories: list[MultiAgentReplayMemory] = []
    growths: list[NoveltyGrowthController] = []
    curiosities: list[LearningProgressCuriosity] = []
    drives_list: list[HomeostaticDrives] = []
    for a_idx in range(cfg.num_agents):
        b = Stage6MultiAgentBrain(
            num_envs=cfg.num_envs,
            sig_vocab=cfg.sig_vocab,
            d_model=cfg.d_model,
            latent_dim=cfg.latent_dim,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_layers,
            comm_dim=cfg.comm_dim,
            expert_hidden_dim=cfg.expert_hidden_dim,
            initial_experts=cfg.initial_experts,
            top_k=cfg.top_k,
            max_experts=cfg.max_experts,
            wm_hidden=cfg.wm_hidden,
            cortex_mode=cortex_mode,
            pc_lr=cfg.pc_lr,
            hebb_lr=cfg.hebb_lr,
        ).to(brain_devs[a_idx])
        if cfg.multi_gpu_mode == "shard_experts" and len(all_gpus) > 1:
            b.shard_experts(all_gpus)
        brains.append(b)
        memories.append(
            MultiAgentReplayMemory(
                fast_capacity=cfg.fast_buffer_capacity,
                reservoir_capacity=cfg.reservoir_capacity,
                seed=cfg.seed + a_idx * 17,
            )
        )
        growths.append(
            NoveltyGrowthController(
                sig_dim=MA_NUM_ENTITY_TYPES + 3,
                warmup_cycles=cfg.growth_warmup_cycles,
                cooldown_cycles=cfg.growth_cooldown_cycles,
                novelty_patience=cfg.novelty_patience,
                error_spike_ratio=cfg.error_spike_ratio,
            )
        )
        curiosities.append(LearningProgressCuriosity())
        drives_list.append(HomeostaticDrives())
    return brains, memories, growths, curiosities, drives_list


def _run_training_phase(
    brains: list[Stage6MultiAgentBrain],
    optimizers: list[torch.optim.Optimizer],
    memories: list[MultiAgentReplayMemory],
    growths: list[NoveltyGrowthController],
    curiosities: list[LearningProgressCuriosity],
    drives_list: list[HomeostaticDrives],
    vec_world: VectorMultiAgentWorld,
    cfg: Stage6Config,
    brain_devs: list[torch.device],
    num_cycles: int,
    cycle_offset: int,
    use_replay_consolidation: bool = True,
    allow_growth: bool = True,
    consolidate_mode: str = "other",
) -> dict[str, Any]:
    """Run cooperative multi-agent wake/sleep cycles supporting backprop & local-PC modes."""
    obs = vec_world.reset_all()
    ep_steps = np.zeros(cfg.num_envs, dtype=np.int32)
    completed_survivals: list[int] = []
    cycle_rewards: list[float] = []
    cycle_unlocks: list[float] = []
    pc_energies: list[float] = []
    spawns = 0
    step_count = 0
    is_local_pc = brains[0].cortex_mode == "local_pc_hebbian"

    t_steps = cfg.rollout_steps
    n_envs = cfg.num_envs
    n_agents = cfg.num_agents

    for local_cyc in range(num_cycles):
        cycle_idx = cycle_offset + local_cyc

        # Storage per agent across rollout_steps
        buf_self = np.empty((n_agents, t_steps, n_envs, MA_SELF_STATE_DIM), dtype=np.float32)
        buf_ent = np.empty(
            (n_agents, t_steps, n_envs, cfg.max_episode_steps * 0 + vec_world.cfg.max_visible_entities, MA_ENTITY_FEAT_DIM),
            dtype=np.float32,
        )
        buf_mask = np.empty(
            (n_agents, t_steps, n_envs, vec_world.cfg.max_visible_entities), dtype=bool
        )
        buf_psig = np.empty(
            (n_agents, t_steps, n_envs, max(1, n_agents - 1), cfg.sig_vocab), dtype=np.float32
        )
        buf_pmask = np.empty((n_agents, t_steps, n_envs, max(1, n_agents - 1)), dtype=bool)
        buf_pre = np.empty((n_agents, t_steps, n_envs, 2), dtype=np.float32)
        buf_greedy_pre = np.empty((n_agents, t_steps, n_envs, 2), dtype=np.float32)
        buf_act_lp = np.empty((n_agents, t_steps, n_envs), dtype=np.float32)
        buf_sig_tok = np.empty((n_agents, t_steps, n_envs), dtype=np.int64)
        buf_sig_lp = np.empty((n_agents, t_steps, n_envs), dtype=np.float32)
        buf_val = np.empty((n_agents, t_steps, n_envs), dtype=np.float32)
        buf_fast = np.empty((n_agents, t_steps, n_envs, 2), dtype=np.float32)
        buf_rew = np.empty((n_agents, t_steps, n_envs), dtype=np.float32)
        buf_done = np.empty((n_agents, t_steps, n_envs), dtype=np.float32)
        buf_coop = np.empty((n_agents, t_steps, n_envs), dtype=np.float32)
        buf_peer_dir = np.zeros((n_agents, t_steps, n_envs, 2), dtype=np.float32)
        buf_next_self = np.empty((n_agents, t_steps, n_envs, MA_SELF_STATE_DIM), dtype=np.float32)

        for b in brains:
            b.eval()

        cyc_unlock_count = 0
        ou_rho = 0.72 * max(0.30, 1.0 - float(local_cyc) / float(max(1, num_cycles)))
        ou_scale = math.sqrt(max(1e-6, 1.0 - ou_rho * ou_rho))
        ou_state = np.random.normal(size=(n_agents, n_envs, 2)).astype(np.float32)

        for t in range(t_steps):
            acts_env = np.zeros((n_envs, n_agents, 2), dtype=np.float32)
            sigs_env = np.zeros((n_envs, n_agents), dtype=np.int64)
            fused_lats: list[torch.Tensor] = []
            routed_lats: list[torch.Tensor] = []
            greedy_acts: list[torch.Tensor] = []

            fresh_eps = np.random.normal(size=(n_agents, n_envs, 2)).astype(np.float32)
            ou_state = ou_rho * ou_state + ou_scale * fresh_eps

            for a in range(n_agents):
                dev = brain_devs[a]
                s_t = torch.from_numpy(obs["self_state"][:, a]).to(dev)
                e_t = torch.from_numpy(obs["entities"][:, a]).to(dev)
                m_t = torch.from_numpy(obs["entity_mask"][:, a]).to(dev)
                ps_t = torch.from_numpy(obs["peer_signals"][:, a]).to(dev)
                pm_t = torch.from_numpy(obs["peer_mask"][:, a]).to(dev)
                noise_t = torch.from_numpy(ou_state[a]).to(dev)

                act_t, pre_t, act_lp_t, sig_t, sig_lp_t, _, val_t, routed_t, fused_t, fast_t = (
                    brains[a].act(
                        s_t,
                        e_t,
                        m_t,
                        ps_t,
                        pm_t,
                        deterministic=False,
                        action_noise_override=noise_t,
                    )
                )
                with torch.no_grad():
                    greedy_raw_t = brains[a].actor_mean(brains[a].trunk(routed_t))
                    greedy_t = torch.tanh(greedy_raw_t)

                buf_self[a, t] = obs["self_state"][:, a]
                buf_ent[a, t] = obs["entities"][:, a]
                buf_mask[a, t] = obs["entity_mask"][:, a]
                buf_psig[a, t] = obs["peer_signals"][:, a]
                buf_pmask[a, t] = obs["peer_mask"][:, a]
                buf_pre[a, t] = pre_t.cpu().numpy()
                buf_greedy_pre[a, t] = greedy_raw_t.detach().cpu().numpy()
                buf_act_lp[a, t] = act_lp_t.cpu().numpy()
                buf_sig_tok[a, t] = sig_t.cpu().numpy()
                buf_sig_lp[a, t] = sig_lp_t.cpu().numpy()
                buf_val[a, t] = val_t.cpu().numpy()
                buf_fast[a, t] = fast_t.cpu().numpy()

                acts_env[:, a] = act_t.cpu().numpy()
                sigs_env[:, a] = buf_sig_tok[a, t]
                fused_lats.append(fused_t)
                routed_lats.append(routed_t)
                greedy_acts.append(greedy_t)

                brains[a].plastic_head.accumulate_trace(routed_t, act_t - greedy_t)

            prev_energy = obs["self_state"][:, :, 4]
            prev_health = obs["self_state"][:, :, 5]
            next_obs, infos = vec_world.step_all(acts_env, sigs_env)
            step_count += n_envs

            for e in range(n_envs):
                ep_steps[e] += 1
                info_e = infos[e]
                cyc_unlock_count += int(info_e["total_coop_unlocks"])
                done_flag = 1.0 if (info_e["died"] or info_e["timed_out"]) else 0.0
                if done_flag > 0.5:
                    completed_survivals.append(int(ep_steps[e]))
                    ep_steps[e] = 0
                    ou_state[:, e, :] = np.random.normal(size=(n_agents, 2)).astype(np.float32)

                for a in range(n_agents):
                    de = float(info_e["energy"][a] - prev_energy[e, a])
                    dh = float(info_e["health"][a] - prev_health[e, a])
                    coop_u = float(info_e["agent_coop_unlocks"][a])
                    team_u = float(info_e["total_coop_unlocks"])
                    disc = float(info_e["agent_primed_discovery"][a])
                    near_h = 1.0 if info_e["near_active_heavy"][a] else 0.0
                    food_u = float(info_e["ate_food"][a])
                    haz_u = 1.0 if info_e["hit_hazard"][a] else 0.0
                    dud_u = float(info_e.get("dud_heavy_contacts", np.zeros(n_agents))[a])

                    r_a = (
                        1.4 * (de + dh)
                        + 0.005 * food_u
                        - 0.10 * haz_u
                        + 5.0 * coop_u
                        + 0.5 * max(0.0, team_u - coop_u)
                        + 0.35 * disc
                        + 0.04 * near_h
                        - (2.0 if info_e["died"] else 0.0)
                    )
                    buf_rew[a, t, e] = r_a
                    buf_done[a, t, e] = done_flag
                    buf_coop[a, t, e] = 1.0 if coop_u > 0 else 0.0
                    buf_next_self[a, t, e] = next_obs["self_state"][e, a]

                    # Observable peer direction inside FOV for grounded future-social target
                    ent_e_a = next_obs["entities"][e, a]
                    mask_e_a = next_obs["entity_mask"][e, a]
                    peer_slots = (ent_e_a[:, 6] > 0.5) & mask_e_a
                    if np.any(peer_slots):
                        first_p = int(np.where(peer_slots)[0][0])
                        buf_peer_dir[a, t, e, 0] = ent_e_a[first_p, MA_NUM_ENTITY_TYPES + 0]
                        buf_peer_dir[a, t, e, 1] = ent_e_a[first_p, MA_NUM_ENTITY_TYPES + 1]

            for a in range(n_agents):
                dev = brain_devs[a]
                rew_t = torch.from_numpy(buf_rew[a, t]).to(dev)
                done_t = torch.from_numpy(buf_done[a, t]).to(dev)
                surp_t = torch.zeros_like(rew_t)
                brains[a].plastic_head.apply_neuromodulator(rew_t, surp_t, done_t)

            obs = next_obs

        # Build egocentric short-horizon future cooperative & hindsight cache-discovery displacement targets
        buf_future_coop = buf_coop.copy()
        buf_hindsight_mask = np.zeros((n_agents, t_steps, n_envs), dtype=np.float32)
        for a in range(n_agents):
            for e in range(n_envs):
                hit_pos: np.ndarray | None = None
                hit_age = 99
                for t in range(t_steps - 1, -1, -1):
                    if buf_done[a, t, e] > 0.5 and t < t_steps - 1:
                        hit_pos = None
                        hit_age = 99
                    if buf_coop[a, t, e] > 0.5 or buf_self[a, t, e, 7] > 0.5:
                        hit_pos = buf_self[a, t, e, 0:2].copy()
                        hit_age = 0
                    elif hit_pos is not None:
                        hit_age += 1
                    if hit_pos is not None and hit_age <= 20:
                        disp = np.clip((hit_pos - buf_self[a, t, e, 0:2]) * 2.5, -1.0, 1.0)
                        buf_peer_dir[a, t, e] = disp
                        buf_hindsight_mask[a, t, e] = 0.90 ** hit_age
                    if t < t_steps - 1:
                        stay = 1.0 - buf_done[a, t, e]
                        buf_future_coop[a, t, e] = max(
                            buf_coop[a, t, e], 0.88 * stay * buf_future_coop[a, t + 1, e]
                        )

        # Batched Listener-intelligibility causal predictability bonus across full rollout
        intel_grid = np.zeros((n_agents, t_steps, n_envs), dtype=np.float32)
        with torch.no_grad():
            total_batch_roll = t_steps * n_envs
            for listener in range(n_agents):
                dev_l = brain_devs[listener]
                ls = torch.from_numpy(buf_self[listener].reshape(total_batch_roll, MA_SELF_STATE_DIM)).to(dev_l)
                le = torch.from_numpy(
                    buf_ent[listener].reshape(total_batch_roll, vec_world.cfg.max_visible_entities, MA_ENTITY_FEAT_DIM)
                ).to(dev_l)
                lm = torch.from_numpy(
                    buf_mask[listener].reshape(total_batch_roll, vec_world.cfg.max_visible_entities)
                ).to(dev_l)
                lps = torch.from_numpy(
                    buf_psig[listener].reshape(total_batch_roll, max(1, n_agents - 1), cfg.sig_vocab)
                ).to(dev_l)
                lpm = torch.from_numpy(
                    buf_pmask[listener].reshape(total_batch_roll, max(1, n_agents - 1))
                ).to(dev_l)
                l_sens, _ = brains[listener].encoder(ls, le, lm)
                l_comm_on = brains[listener].comm_encoder(lps, lpm)
                l_comm_off = torch.zeros_like(l_comm_on)
                perm_roll = torch.randperm(total_batch_roll, device=dev_l)
                l_comm_shuf = brains[listener].comm_encoder(lps[perm_roll], lpm[perm_roll])
                pred_on = brains[listener].peer_predictor(l_sens, l_comm_on)
                pred_off = brains[listener].peer_predictor(l_sens, l_comm_off)
                pred_shuf = brains[listener].peer_predictor(l_sens, l_comm_shuf)
                p_on = torch.sigmoid(pred_on[:, 0])
                p_off = torch.sigmoid(pred_off[:, 0])
                p_shuf = torch.sigmoid(pred_shuf[:, 0])
                coop_t = torch.from_numpy(buf_future_coop[listener].reshape(total_batch_roll)).to(dev_l).clamp(0.0, 1.0)
                pdir_t = torch.from_numpy(buf_peer_dir[listener].reshape(total_batch_roll, 2)).to(dev_l)
                loss_on = -(coop_t * torch.log(p_on.clamp(1e-4, 1.0 - 1e-4)) + (1.0 - coop_t) * torch.log((1.0 - p_on).clamp(1e-4, 1.0 - 1e-4)))
                loss_off = -(coop_t * torch.log(p_off.clamp(1e-4, 1.0 - 1e-4)) + (1.0 - coop_t) * torch.log((1.0 - p_off).clamp(1e-4, 1.0 - 1e-4)))
                loss_shuf = -(coop_t * torch.log(p_shuf.clamp(1e-4, 1.0 - 1e-4)) + (1.0 - coop_t) * torch.log((1.0 - p_shuf).clamp(1e-4, 1.0 - 1e-4)))
                dir_err_on = (pred_on[:, 1:] - pdir_t).pow(2).mean(dim=-1)
                dir_err_off = (pred_off[:, 1:] - pdir_t).pow(2).mean(dim=-1)
                dir_err_shuf = (pred_shuf[:, 1:] - pdir_t).pow(2).mean(dim=-1)
                hmask_t = torch.from_numpy(buf_hindsight_mask[listener].reshape(total_batch_roll)).to(dev_l)
                total_gain = 0.5 * ((loss_off - loss_on) + (loss_shuf - loss_on)) + 0.8 * hmask_t * (
                    (dir_err_off - dir_err_on) + (dir_err_shuf - dir_err_on)
                )
                gain_np = total_gain.clamp(0.0, 0.15).cpu().numpy().reshape(t_steps, n_envs)
                for speaker in range(n_agents):
                    if speaker != listener:
                        intel_grid[speaker] += gain_np / max(1, n_agents - 1)
        buf_rew += cfg.intelligibility_coef * intel_grid

        cycle_rewards.append(float(buf_rew.mean()))
        cycle_unlocks.append(cyc_unlock_count / max(1, n_envs))

        # Optimize each independent brain
        total_batch = t_steps * n_envs
        for a in range(n_agents):
            brain = brains[a]
            dev = brain_devs[a]
            brain.train()

            with torch.no_grad():
                ns_t = torch.from_numpy(obs["self_state"][:, a]).to(dev)
                ne_t = torch.from_numpy(obs["entities"][:, a]).to(dev)
                nm_t = torch.from_numpy(obs["entity_mask"][:, a]).to(dev)
                nps_t = torch.from_numpy(obs["peer_signals"][:, a]).to(dev)
                npm_t = torch.from_numpy(obs["peer_mask"][:, a]).to(dev)
                routed_last, _, _ = brain.encode(ns_t, ne_t, nm_t, nps_t, npm_t, update_usage=False)
                next_val = brain.critic(brain.trunk(routed_last)).squeeze(-1).cpu().numpy()

            adv_arr, ret_arr = _compute_gae(
                buf_rew[a], buf_val[a], buf_done[a], next_val, cfg.gamma, cfg.gae_lambda
            )
            adv_norm = (adv_arr - adv_arr.mean()) / (adv_arr.std() + 1e-8)

            # Flatten (T*E, ...)
            f_self = torch.from_numpy(buf_self[a].reshape(total_batch, MA_SELF_STATE_DIM)).to(dev)
            f_ent = torch.from_numpy(
                buf_ent[a].reshape(total_batch, vec_world.cfg.max_visible_entities, MA_ENTITY_FEAT_DIM)
            ).to(dev)
            f_mask = torch.from_numpy(
                buf_mask[a].reshape(total_batch, vec_world.cfg.max_visible_entities)
            ).to(dev)
            f_psig = torch.from_numpy(
                buf_psig[a].reshape(total_batch, max(1, n_agents - 1), cfg.sig_vocab)
            ).to(dev)
            f_pmask = torch.from_numpy(
                buf_pmask[a].reshape(total_batch, max(1, n_agents - 1))
            ).to(dev)
            f_pre = torch.from_numpy(buf_pre[a].reshape(total_batch, 2)).to(dev)
            f_act_lp = torch.from_numpy(buf_act_lp[a].reshape(total_batch)).to(dev)
            f_sig_tok = torch.from_numpy(buf_sig_tok[a].reshape(total_batch)).to(dev)
            f_sig_lp = torch.from_numpy(buf_sig_lp[a].reshape(total_batch)).to(dev)
            f_fast = torch.from_numpy(buf_fast[a].reshape(total_batch, 2)).to(dev)
            f_adv = torch.from_numpy(adv_norm.reshape(total_batch)).to(dev)
            f_ret = torch.from_numpy(ret_arr.reshape(total_batch)).to(dev)
            f_nself = torch.from_numpy(buf_next_self[a].reshape(total_batch, MA_SELF_STATE_DIM)).to(dev)
            f_fcoop = torch.from_numpy(buf_future_coop[a].reshape(total_batch)).to(dev)
            f_pdir = torch.from_numpy(buf_peer_dir[a].reshape(total_batch, 2)).to(dev)
            f_hmask = torch.from_numpy(buf_hindsight_mask[a].reshape(total_batch)).to(dev)

            wm_losses: list[float] = []
            # Evaluate PC energy before local update if local_pc_hebbian
            if is_local_pc and isinstance(brain.cortex, PredictiveCodingSparseCortex):
                with torch.no_grad():
                    _, fused_all, _ = brain.encode(f_self, f_ent, f_mask, f_psig, f_pmask, update_usage=False)
                    pc_e = brain.cortex.local_update_batch(fused_all, modulator=f_adv)["pc_energy"]
                    pc_energies.append(pc_e)

            opt = optimizers[a]
            for _ in range(cfg.ppo_epochs):
                perm = torch.randperm(total_batch, device=dev)
                for start in range(0, total_batch, cfg.minibatch_size):
                    mb = perm[start : start + cfg.minibatch_size]
                    new_act_lp, new_sig_lp, act_ent, sig_ent, sig_probs, vals, routed_mb, fused_mb, comm_mb = (
                        brain.evaluate_actions(
                            f_self[mb],
                            f_ent[mb],
                            f_mask[mb],
                            f_psig[mb],
                            f_pmask[mb],
                            f_pre[mb],
                            f_sig_tok[mb],
                            fast_delta=f_fast[mb],
                        )
                    )
                    ratio_act = torch.exp(new_act_lp - f_act_lp[mb])
                    s1 = ratio_act * f_adv[mb]
                    s2 = torch.clamp(ratio_act, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * f_adv[mb]
                    act_loss = -torch.min(s1, s2).mean()

                    ratio_sig = torch.exp(new_sig_lp - f_sig_lp[mb])
                    ss1 = ratio_sig * f_adv[mb]
                    ss2 = torch.clamp(ratio_sig, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * f_adv[mb]
                    sig_policy_loss = -0.35 * torch.min(ss1, ss2).mean()

                    # Unsupervised VQ-style internal grounding + InfoMax speaker MI loss strictly on comm_head
                    feat_det = brain.policy_features(routed_mb, comm_mb, f_pmask[mb], sens_lat=None).detach()
                    mi_logits = brain.comm_head(feat_det)
                    mi_probs = F.softmax(mi_logits, dim=-1)
                    mi_ent = -(mi_probs * torch.log(mi_probs.clamp_min(1e-6))).sum(dim=-1)
                    marg_p = mi_probs.mean(dim=0).clamp_min(1e-6)
                    h_marg = -(marg_p * torch.log(marg_p)).sum()
                    mi_loss = cfg.comm_mi_coef * (1.0 * mi_ent.mean() - 1.25 * h_marg)
                    st_tok = F.gumbel_softmax(mi_logits, tau=1.0, hard=True, dim=-1)
                    ground_target = torch.stack(
                        [f_self[mb, 7], f_self[mb, 0], f_self[mb, 1]], dim=-1
                    )
                    ground_loss = 0.6 * F.mse_loss(brain.self_ground_decoder(st_tok), ground_target)

                    val_loss = F.smooth_l1_loss(vals, f_ret[mb], beta=1.0)

                    # World model & peer-predictor self-supervised auxiliary losses
                    pred_lat, pred_self, _, _, _ = brain.world_model.forward_step(
                        routed_mb, torch.tanh(f_pre[mb]), detach_latent_for_transition=True
                    )
                    wm_loss = F.mse_loss(pred_self, f_nself[mb])
                    with torch.no_grad():
                        sens_only, _ = brain.encoder(f_self[mb], f_ent[mb], f_mask[mb])
                    peer_pred = brain.peer_predictor(sens_only.detach(), comm_mb)
                    dir_sq = (peer_pred[:, 1:] - f_pdir[mb]).pow(2).mean(dim=-1)
                    peer_loss = F.binary_cross_entropy_with_logits(
                        peer_pred[:, 0], f_fcoop[mb].clamp(0.0, 1.0)
                    ) + 1.5 * (f_hmask[mb] * dir_sq).mean()

                    loss = (
                        act_loss
                        + sig_policy_loss
                        + cfg.value_coef * val_loss
                        - cfg.entropy_coef * act_ent.mean()
                        - cfg.comm_entropy_coef * sig_ent.mean()
                        + mi_loss
                        + ground_loss
                        + cfg.wm_coef * wm_loss
                        + cfg.peer_pred_coef * peer_loss
                    )

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in brain.parameters() if p.requires_grad], 2.0
                    )
                    opt.step()
                    wm_losses.append(float(wm_loss.item()))

            mean_wm = float(np.mean(wm_losses)) if wm_losses else 0.0

            # Replay memory storage & consolidation (disabled for pure local_pc_hebbian mode)
            if use_replay_consolidation and not is_local_pc and cycle_idx >= 12:
                flat_s_np = buf_self[a].reshape(total_batch, MA_SELF_STATE_DIM)
                flat_e_np = buf_ent[a].reshape(
                    total_batch, vec_world.cfg.max_visible_entities, MA_ENTITY_FEAT_DIM
                )
                flat_m_np = buf_mask[a].reshape(total_batch, vec_world.cfg.max_visible_entities)
                flat_ps_np = buf_psig[a].reshape(total_batch, max(1, n_agents - 1), cfg.sig_vocab)
                flat_pm_np = buf_pmask[a].reshape(total_batch, max(1, n_agents - 1))
                flat_greedy_np = buf_greedy_pre[a].reshape(total_batch, 2)
                flat_tok_np = buf_sig_tok[a].reshape(total_batch)
                flat_ret_np = ret_arr.reshape(total_batch)
                flat_rew_np = buf_rew[a].reshape(total_batch)
                flat_adv_np = adv_norm.reshape(total_batch)

                step_stride = max(1, total_batch // 320)
                batch_items = [
                    {
                        "self_state": flat_s_np[k],
                        "entities": flat_e_np[k],
                        "entity_mask": flat_m_np[k],
                        "peer_signals": flat_ps_np[k],
                        "peer_mask": flat_pm_np[k],
                        "pre_tanh": flat_greedy_np[k],
                        "sig_tok": int(flat_tok_np[k]),
                        "ret": float(flat_ret_np[k]),
                        "policy_weight": float(min(2.0, max(0.05, float(flat_adv_np[k])))),
                        "priority": max(0.0, float(flat_adv_np[k])) + abs(float(flat_rew_np[k])) + 0.1 * mean_wm,
                    }
                    for k in range(0, total_batch, step_stride)
                    if flat_adv_np[k] > 0.0 and bool(flat_m_np[k].any())
                ]
                cur_bucket = memories[a].add_batch(batch_items, max_add=320)

                if consolidate_mode != "off":
                    for _ in range(cfg.consolidation_steps_per_cycle):
                        if consolidate_mode == "current":
                            c_items = memories[a].sample_consolidation(
                                cfg.consolidation_batch_size, only_bucket=cur_bucket
                            )
                        else:
                            c_items = memories[a].sample_consolidation(
                                cfg.consolidation_batch_size, exclude_bucket=cur_bucket
                            )
                        if len(c_items) < 16:
                            break
                        cs = torch.from_numpy(np.stack([x["self_state"] for x in c_items], 0)).to(dev)
                        ce = torch.from_numpy(np.stack([x["entities"] for x in c_items], 0)).to(dev)
                        cm = torch.from_numpy(np.stack([x["entity_mask"] for x in c_items], 0)).to(dev)
                        cps = torch.from_numpy(np.stack([x["peer_signals"] for x in c_items], 0)).to(dev)
                        cpm = torch.from_numpy(np.stack([x["peer_mask"] for x in c_items], 0)).to(dev)
                        cpre = torch.from_numpy(np.stack([x["pre_tanh"] for x in c_items], 0)).to(dev)
                        ctok = torch.tensor([x["sig_tok"] for x in c_items], dtype=torch.long, device=dev)
                        cret = torch.tensor([x["ret"] for x in c_items], dtype=torch.float32, device=dev)
                        cw = torch.tensor([float(x.get("policy_weight", 1.0)) for x in c_items], dtype=torch.float32, device=dev)

                        routed_c, _, comm_c, sens_c = brain.encode_parts(cs, ce, cm, cps, cpm, update_usage=False)
                        feat_c = brain.policy_features(routed_c, comm_c, cpm, sens_lat=sens_c)
                        mean_c = brain.actor_mean(feat_c)
                        val_c = brain.critic(feat_c).squeeze(-1)
                        sig_logits_c = brain.comm_head(feat_c)
                        bc_per_item = F.mse_loss(mean_c, cpre, reduction="none").mean(dim=-1) + 0.25 * F.cross_entropy(sig_logits_c, ctok, reduction="none")
                        bc_loss = (cw * bc_per_item).mean()
                        v_loss = F.smooth_l1_loss(val_c, cret, beta=1.0)
                        cons_loss = (
                            cfg.consolidation_policy_coef * bc_loss
                            + cfg.consolidation_value_coef * v_loss
                        )
                        opt.zero_grad(set_to_none=True)
                        cons_loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in brain.parameters() if p.requires_grad], 1.5
                        )
                        opt.step()

            # Novelty neurogenesis & mature expert protection
            if allow_growth:
                ctx_sig = MultiAgentReplayMemory.context_signature(
                    obs["entities"][:, a].reshape(-1, MA_ENTITY_FEAT_DIM),
                    obs["entity_mask"][:, a].reshape(-1),
                )
                should_spawn, _ = growths[a].observe_cycle(cycle_idx, ctx_sig, mean_wm)
                rebuilt = False
                if should_spawn:
                    spawned_id = brain.cortex.spawn_expert(current_cycle=cycle_idx)
                    if spawned_id is not None:
                        spawns += 1
                        rebuilt = True
                if (cycle_idx + 1) % max(4, cfg.protect_mature_age) == 0:
                    newly_prot = brain.cortex.protect_mature_experts(
                        min_age_cycles=cfg.protect_mature_age,
                        current_cycle=cycle_idx,
                    )
                    if newly_prot:
                        rebuilt = True
                if rebuilt:
                    optimizers[a] = _make_optimizer(brain, cfg.lr)

    mean_surv = (
        float(np.mean(completed_survivals))
        if completed_survivals
        else float(cfg.rollout_steps * max(1, num_cycles))
    )
    return {
        "mean_reward": float(np.mean(cycle_rewards)) if cycle_rewards else 0.0,
        "mean_survival": mean_surv,
        "mean_coop_unlocks_per_rollout": float(np.mean(cycle_unlocks)) if cycle_unlocks else 0.0,
        "spawns": spawns,
        "steps_run": step_count,
        "pc_energy_initial": float(pc_energies[0]) if pc_energies else 0.0,
        "pc_energy_final": float(pc_energies[-1]) if pc_energies else 0.0,
    }


@torch.no_grad()
def evaluate_multi_agent_condition(
    brains: list[Stage6MultiAgentBrain],
    cfg: Stage6Config,
    brain_devs: list[torch.device],
    regime: RegimeSpec = REGIME_A,
    num_episodes: int = 24,
    mute_channel: bool = False,
    scramble_signals: bool = False,
    solo_ablation: bool = False,
    seed_base: int = 9000,
    max_eval_steps: int = 180,
) -> dict[str, Any]:
    """Evaluate trained multi-agent brains across full, muted, scrambled, or solo ablations."""
    for b in brains:
        b.eval()

    wcfg = replace(
        _stage6_world_config(cfg),
        mute_channel=mute_channel,
        scramble_signals=scramble_signals,
        solo_ablation=solo_ablation,
        max_episode_steps=max_eval_steps,
    )
    n_agents = cfg.num_agents
    envs = [
        MultiAgentPhysics2DWorld(cfg=wcfg, regime=regime, seed=seed_base + ep * 31)
        for ep in range(num_episodes)
    ]
    obs_batch = [env.reset() for env in envs]
    active = np.ones(num_episodes, dtype=bool)
    ep_rewards = np.zeros(num_episodes, dtype=np.float64)
    ep_unlocks = np.zeros(num_episodes, dtype=np.int64)
    ep_survivals = np.zeros(num_episodes, dtype=np.int64)

    rec_signals: list[int] = []
    rec_contexts: list[int] = []
    rec_listener_acts: list[int] = []
    cf_samples: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = [
        [] for _ in range(n_agents)
    ]

    for step_eval in range(max_eval_steps):
        active_indices = np.where(active)[0]
        if active_indices.size == 0:
            break
        k_act = int(active_indices.size)
        acts_b = np.zeros((k_act, n_agents, 2), dtype=np.float32)
        sigs_b = np.zeros((k_act, n_agents), dtype=np.int64)
        ctx_b = np.zeros((k_act, n_agents), dtype=np.int64)

        for a in range(n_agents):
            dev = brain_devs[a]
            s_arr = np.stack([obs_batch[e][a].self_state for e in active_indices], axis=0)
            e_arr = np.stack([obs_batch[e][a].entities for e in active_indices], axis=0)
            m_arr = np.stack([obs_batch[e][a].entity_mask for e in active_indices], axis=0)
            ps_arr = np.stack([obs_batch[e][a].peer_signals for e in active_indices], axis=0)
            pm_arr = np.stack([obs_batch[e][a].peer_mask for e in active_indices], axis=0)
            if step_eval % 4 == 0 and len(cf_samples[a]) < 24:
                cf_samples[a].append((s_arr, e_arr, m_arr, ps_arr, pm_arr))

            act_t, _, _, sig_t, _, _, _, _, _, _ = brains[a].act(
                torch.from_numpy(s_arr).to(dev),
                torch.from_numpy(e_arr).to(dev),
                torch.from_numpy(m_arr).to(dev),
                torch.from_numpy(ps_arr).to(dev),
                torch.from_numpy(pm_arr).to(dev),
                deterministic=True,
            )
            acts_b[:, a] = act_t.cpu().numpy()
            sigs_b[:, a] = sig_t.cpu().numpy()
            qx = (s_arr[:, 0] >= 0.5).astype(np.int64)
            qy = (s_arr[:, 1] >= 0.5).astype(np.int64)
            near_h = (s_arr[:, 7] >= 0.5).astype(np.int64)
            ctx_b[:, a] = near_h * 4 + (qx * 2 + qy)

        act_bins = _discretize_action_compass(acts_b)
        for pos, ep in enumerate(active_indices):
            prev_e = np.array([o.self_state[4] for o in obs_batch[ep]], dtype=np.float32)
            prev_h = np.array([o.self_state[5] for o in obs_batch[ep]], dtype=np.float32)
            next_obs, info = envs[ep].step(acts_b[pos], sigs_b[pos])
            obs_batch[ep] = next_obs

            for a in range(n_agents):
                rec_signals.append(int(sigs_b[pos, a]))
                rec_contexts.append(int(ctx_b[pos, a]))
                rec_listener_acts.append(int(act_bins[pos, (a + 1) % n_agents]))

            ep_unlocks[ep] += int(info["total_coop_unlocks"])
            step_r = 0.0
            active_limit = 1 if solo_ablation else n_agents
            for a in range(active_limit):
                de = float(info["energy"][a] - prev_e[a])
                dh = float(info["health"][a] - prev_h[a])
                step_r += (
                    1.4 * (de + dh)
                    + 0.005 * float(info["ate_food"][a])
                    - 0.10 * (1.0 if info["hit_hazard"][a] else 0.0)
                    + 5.0 * float(info["agent_coop_unlocks"][a])
                    - (2.0 if info["died"] else 0.0)
                )
            ep_rewards[ep] += step_r / float(active_limit)
            ep_survivals[ep] = int(envs[ep].episode_steps)
            if info["died"] or info["timed_out"]:
                active[ep] = False

    # Counterfactual causal effect: hold obs fixed and zero or permute incoming signals
    causal_mute_shifts: list[float] = []
    causal_perm_shifts: list[float] = []
    rng_cf = np.random.default_rng(seed_base + 555)
    for a in range(n_agents):
        if not cf_samples[a]:
            continue
        dev = brain_devs[a]
        cs = torch.from_numpy(np.concatenate([x[0] for x in cf_samples[a]], axis=0)).to(dev)
        ce = torch.from_numpy(np.concatenate([x[1] for x in cf_samples[a]], axis=0)).to(dev)
        cm = torch.from_numpy(np.concatenate([x[2] for x in cf_samples[a]], axis=0)).to(dev)
        cps = torch.from_numpy(np.concatenate([x[3] for x in cf_samples[a]], axis=0)).to(dev)
        cpm = torch.from_numpy(np.concatenate([x[4] for x in cf_samples[a]], axis=0)).to(dev)
        r_on, _, c_on, s_on = brains[a].encode_parts(cs, ce, cm, cps, cpm, update_usage=False)
        a_on = torch.tanh(brains[a].actor_mean(brains[a].policy_features(r_on, c_on, cpm, sens_lat=s_on)))
        z_ps = torch.zeros_like(cps)
        z_pm = torch.zeros_like(cpm)
        r_zero, _, c_zero, s_zero = brains[a].encode_parts(cs, ce, cm, z_ps, z_pm, update_usage=False)
        a_zero = torch.tanh(brains[a].actor_mean(brains[a].policy_features(r_zero, c_zero, z_pm, sens_lat=s_zero)))
        causal_mute_shifts.append(float((a_on - a_zero).norm(dim=-1).mean().item()))

        perm_idx = torch.from_numpy(rng_cf.permutation(cps.shape[0])).to(dev)
        r_perm, _, c_perm, s_perm = brains[a].encode_parts(cs, ce, cm, cps[perm_idx], cpm[perm_idx], update_usage=False)
        a_perm = torch.tanh(brains[a].actor_mean(brains[a].policy_features(r_perm, c_perm, cpm[perm_idx], sens_lat=s_perm)))
        causal_perm_shifts.append(float((a_on - a_perm).norm(dim=-1).mean().item()))

    mi_metrics = compute_signal_information_metrics(
        signals=np.array(rec_signals, dtype=np.int64),
        contexts=np.array(rec_contexts, dtype=np.int64),
        listener_actions=np.array(rec_listener_acts, dtype=np.int64),
        sig_vocab=cfg.sig_vocab,
        seed=seed_base,
    )
    return {
        "mean_reward": float(np.mean(ep_rewards)),
        "coop_unlocks_per_ep": float(np.mean(ep_unlocks)),
        "mean_survival_steps": float(np.mean(ep_survivals)),
        "causal_signal_action_shift": float(np.mean(causal_mute_shifts)) if causal_mute_shifts else 0.0,
        "causal_signal_perm_shift": float(np.mean(causal_perm_shifts)) if causal_perm_shifts else 0.0,
        **mi_metrics,
    }


def _verify_snapshot_parity(
    brains: list[Stage6MultiAgentBrain],
    memories: list[MultiAgentReplayMemory],
    growths: list[NoveltyGrowthController],
    drives_list: list[HomeostaticDrives],
    cfg: Stage6Config,
    brain_devs: list[torch.device],
    all_gpus: list[torch.device],
    snapshot_dir: Path,
    step: int,
) -> float:
    """Save and reload all brain snapshots and return maximum absolute output parity diff."""
    _save_multi_agent_snapshots(
        brains=brains,
        memories=memories,
        growths=growths,
        drives_list=drives_list,
        step=step,
        regime_name=REGIME_A.name,
        snapshot_dir=snapshot_dir,
    )
    reloaded, _, _, _, _ = _restore_multi_agent_snapshots(
        resume_dir=snapshot_dir,
        cfg=cfg,
        brain_devs=brain_devs,
        all_gpus=all_gpus,
    )
    max_diff = 0.0
    rng = np.random.default_rng(cfg.seed + 777)
    s = torch.from_numpy(rng.normal(size=(4, MA_SELF_STATE_DIM)).astype(np.float32))
    e = torch.from_numpy(
        rng.normal(size=(4, 20, MA_ENTITY_FEAT_DIM)).astype(np.float32)
    )
    m = torch.ones((4, 20), dtype=torch.bool)
    ps = torch.zeros((4, max(1, cfg.num_agents - 1), cfg.sig_vocab), dtype=torch.float32)
    ps[:, 0, 0] = 1.0
    pm = torch.ones((4, max(1, cfg.num_agents - 1)), dtype=torch.bool)

    with torch.no_grad():
        for a in range(cfg.num_agents):
            dev = brain_devs[a]
            brains[a].eval()
            reloaded[a].eval()
            r1, _, _ = brains[a].encode(s.to(dev), e.to(dev), m.to(dev), ps.to(dev), pm.to(dev), False)
            r2, _, _ = reloaded[a].encode(s.to(dev), e.to(dev), m.to(dev), ps.to(dev), pm.to(dev), False)
            diff = float((r1 - r2).abs().max().item())
            max_diff = max(max_diff, diff)
    return max_diff


def run_stage6(cfg: Stage6Config, resume_from: str | None = None) -> dict[str, Any]:
    """Run full Stage 6 multi-agent continual training, signaling ablations & local PC benchmark."""
    t0 = time.perf_counter()
    seed_everything(cfg.seed)
    brain_devs, all_gpus = _resolve_agent_devices(cfg)
    world_tps = benchmark_multi_agent_world(steps=1000, num_agents=cfg.num_agents, seed=cfg.seed)
    scale_blueprint = estimate_sparse_brain_params(
        d_model=cfg.scale_target_d_model,
        latent_dim=cfg.scale_target_latent_dim,
        num_heads=cfg.scale_target_num_heads,
        num_layers=cfg.scale_target_num_layers,
        comm_dim=cfg.scale_target_comm_dim,
        expert_hidden_dim=cfg.scale_target_expert_hidden_dim,
        initial_experts=cfg.scale_target_initial_experts,
        top_k=cfg.scale_target_top_k,
        max_experts=cfg.scale_target_max_experts,
        wm_hidden=cfg.scale_target_wm_hidden,
        sig_vocab=cfg.sig_vocab,
    )

    resume_path = Path(resume_from or cfg.resume_from) if (resume_from or cfg.resume_from) else None
    step_offset = 0
    if resume_path is not None and (resume_path / "brain_0.pt").is_file():
        brains, memories, growths, drives_list, step_offset = _restore_multi_agent_snapshots(
            resume_dir=resume_path,
            cfg=cfg,
            brain_devs=brain_devs,
            all_gpus=all_gpus,
        )
        curiosities = [LearningProgressCuriosity() for _ in range(cfg.num_agents)]
    else:
        brains, memories, growths, curiosities, drives_list = _init_agents(
            cfg, cortex_mode="backprop", brain_devs=brain_devs, all_gpus=all_gpus
        )

    optimizers = [_make_optimizer(b, cfg.lr) for b in brains]
    wcfg = _stage6_world_config(cfg)
    vec_world = VectorMultiAgentWorld(num_envs=cfg.num_envs, cfg=wcfg, regime=REGIME_A, seed=cfg.seed)

    # Continual multi-agent schedule: Regime A -> B -> C -> A_final
    cyc = 0
    shift_cycles = (
        cfg.cycles_per_shift_regime
        if cfg.cycles_per_shift_regime is not None
        else cfg.cycles_per_novel_regime
    )
    vec_world.set_regime(DEFAULT_REGIMES["A"])
    m_a = _run_training_phase(
        brains, optimizers, memories, growths, curiosities, drives_list,
        vec_world, cfg, brain_devs, cfg.cycles_per_novel_regime, cyc,
        consolidate_mode="off",
    )
    cyc += cfg.cycles_per_novel_regime
    pre_shift_full_eval = evaluate_multi_agent_condition(
        brains, cfg, brain_devs, regime=REGIME_A, num_episodes=max(16, cfg.eval_episodes // 2),
        mute_channel=False, scramble_signals=False, solo_ablation=False, seed_base=cfg.seed + 4500,
    )

    vec_world.set_regime(DEFAULT_REGIMES["B"])
    m_b = _run_training_phase(
        brains, optimizers, memories, growths, curiosities, drives_list,
        vec_world, cfg, brain_devs, shift_cycles, cyc,
        consolidate_mode="other",
    )
    cyc += shift_cycles

    vec_world.set_regime(DEFAULT_REGIMES["C"])
    m_c = _run_training_phase(
        brains, optimizers, memories, growths, curiosities, drives_list,
        vec_world, cfg, brain_devs, shift_cycles, cyc,
        consolidate_mode="other",
    )
    cyc += shift_cycles

    vec_world.set_regime(DEFAULT_REGIMES["A"])
    m_a_ret = _run_training_phase(
        brains, optimizers, memories, growths, curiosities, drives_list,
        vec_world, cfg, brain_devs, cfg.cycles_per_repeat_regime, cyc,
        use_replay_consolidation=True, allow_growth=False, consolidate_mode="current",
    )
    cyc += cfg.cycles_per_repeat_regime

    m_a_final = _run_training_phase(
        brains, optimizers, memories, growths, curiosities, drives_list,
        vec_world, cfg, brain_devs, cfg.return_eval_cycles, cyc,
        use_replay_consolidation=False, allow_growth=False, consolidate_mode="off",
    )

    retention_a_final = m_a_final["mean_survival"] / max(1.0, m_a["mean_survival"])
    total_spawns = m_a["spawns"] + m_b["spawns"] + m_c["spawns"]

    # Evaluate coordination & discrete signal causal ablations
    eval_full = evaluate_multi_agent_condition(
        brains, cfg, brain_devs, regime=REGIME_A, num_episodes=cfg.eval_episodes,
        mute_channel=False, scramble_signals=False, solo_ablation=False, seed_base=cfg.seed + 5000,
    )
    eval_mute = evaluate_multi_agent_condition(
        brains, cfg, brain_devs, regime=REGIME_A, num_episodes=cfg.eval_episodes,
        mute_channel=True, scramble_signals=False, solo_ablation=False, seed_base=cfg.seed + 5000,
    )
    eval_scramble = evaluate_multi_agent_condition(
        brains, cfg, brain_devs, regime=REGIME_A, num_episodes=cfg.eval_episodes,
        mute_channel=False, scramble_signals=True, solo_ablation=False, seed_base=cfg.seed + 5000,
    )
    eval_solo = evaluate_multi_agent_condition(
        brains, cfg, brain_devs, regime=REGIME_A, num_episodes=cfg.eval_episodes,
        mute_channel=True, scramble_signals=False, solo_ablation=True, seed_base=cfg.seed + 5000,
    )

    total_steps_trained = (
        step_offset
        + m_a["steps_run"]
        + m_b["steps_run"]
        + m_c["steps_run"]
        + m_a_ret["steps_run"]
        + m_a_final["steps_run"]
    )
    snapshot_dir = Path(cfg.snapshot_dir)
    max_snap_diff = _verify_snapshot_parity(
        brains,
        memories,
        growths,
        drives_list,
        cfg,
        brain_devs,
        all_gpus,
        snapshot_dir,
        step=total_steps_trained,
    )
    active_total_params = brains[0].total_param_count()
    active_exec_params = brains[0].active_param_count()
    final_experts_per_brain = [len(b.cortex.experts) for b in brains]

    # Free primary 250M+ weights/optimizers before running comparative benchmarks on shared GPUs.
    del brains, optimizers, memories, growths, curiosities, drives_list
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Head-to-head benchmark: Local Predictive-Coding / Hebbian (zero cortex backprop & zero replay) vs Replay Backprop
    bench_half_a = max(1, cfg.benchmark_cycles // 2)
    bench_half_b = max(1, cfg.benchmark_cycles // 3)
    bench_ret = max(1, cfg.benchmark_cycles - bench_half_a - bench_half_b)

    t_pc0 = time.perf_counter()
    pc_brains, pc_mems, pc_growths, pc_cur, pc_drvs = _init_agents(
        cfg, cortex_mode="local_pc_hebbian", brain_devs=brain_devs, all_gpus=all_gpus
    )
    pc_opts = [_make_optimizer(b, cfg.lr) for b in pc_brains]
    pc_world = VectorMultiAgentWorld(num_envs=cfg.num_envs, cfg=wcfg, regime=REGIME_A, seed=cfg.seed + 200)
    pc_a = _run_training_phase(
        pc_brains, pc_opts, pc_mems, pc_growths, pc_cur, pc_drvs,
        pc_world, cfg, brain_devs, bench_half_a, 0, use_replay_consolidation=False, allow_growth=False,
    )
    pc_world.set_regime(DEFAULT_REGIMES["B"])
    _run_training_phase(
        pc_brains, pc_opts, pc_mems, pc_growths, pc_cur, pc_drvs,
        pc_world, cfg, brain_devs, bench_half_b, bench_half_a, use_replay_consolidation=False, allow_growth=False,
    )
    pc_world.set_regime(DEFAULT_REGIMES["A"])
    pc_a_ret = _run_training_phase(
        pc_brains, pc_opts, pc_mems, pc_growths, pc_cur, pc_drvs,
        pc_world, cfg, brain_devs, bench_ret, bench_half_a + bench_half_b, use_replay_consolidation=False, allow_growth=False,
    )
    pc_eval = evaluate_multi_agent_condition(
        pc_brains, cfg, brain_devs, regime=REGIME_A, num_episodes=max(8, cfg.eval_episodes // 2),
        seed_base=cfg.seed + 7000,
    )
    pc_wall = time.perf_counter() - t_pc0
    pc_reduction_pct = (
        100.0
        * (pc_a["pc_energy_initial"] - pc_a_ret["pc_energy_final"])
        / max(1e-6, pc_a["pc_energy_initial"])
    )
    del pc_brains, pc_opts, pc_mems, pc_growths, pc_cur, pc_drvs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t_bp0 = time.perf_counter()
    bp_brains, bp_mems, bp_growths, bp_cur, bp_drvs = _init_agents(
        cfg, cortex_mode="backprop", brain_devs=brain_devs, all_gpus=all_gpus
    )
    bp_opts = [_make_optimizer(b, cfg.lr) for b in bp_brains]
    bp_world = VectorMultiAgentWorld(num_envs=cfg.num_envs, cfg=wcfg, regime=REGIME_A, seed=cfg.seed + 200)
    bp_a = _run_training_phase(
        bp_brains, bp_opts, bp_mems, bp_growths, bp_cur, bp_drvs,
        bp_world, cfg, brain_devs, bench_half_a, 0, use_replay_consolidation=True, allow_growth=False,
    )
    bp_world.set_regime(DEFAULT_REGIMES["B"])
    _run_training_phase(
        bp_brains, bp_opts, bp_mems, bp_growths, bp_cur, bp_drvs,
        bp_world, cfg, brain_devs, bench_half_b, bench_half_a, use_replay_consolidation=True, allow_growth=False,
    )
    bp_world.set_regime(DEFAULT_REGIMES["A"])
    bp_a_ret = _run_training_phase(
        bp_brains, bp_opts, bp_mems, bp_growths, bp_cur, bp_drvs,
        bp_world, cfg, brain_devs, bench_ret, bench_half_a + bench_half_b, use_replay_consolidation=False, allow_growth=False,
    )
    bp_eval = evaluate_multi_agent_condition(
        bp_brains, cfg, brain_devs, regime=REGIME_A, num_episodes=max(8, cfg.eval_episodes // 2),
        seed_base=cfg.seed + 7000,
    )
    bp_wall = time.perf_counter() - t_bp0
    del bp_brains, bp_opts, bp_mems, bp_growths, bp_cur, bp_drvs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 6 Exit Gate verification
    coordinated_ok = (
        eval_full["coop_unlocks_per_ep"] >= 0.40
        and eval_full["coop_unlocks_per_ep"] > eval_solo["coop_unlocks_per_ep"] + 0.25
        and eval_full["mean_reward"] > eval_solo["mean_reward"]
    )
    signaling_ok = (
        eval_full["signal_entropy_bits"] >= 0.35
        and eval_full["mi_signal_context_bits"] >= 0.05
        and eval_full["causal_signal_action_shift"] >= 0.015
        and (
            eval_full["coop_unlocks_per_ep"] > eval_mute["coop_unlocks_per_ep"]
            or eval_full["mean_reward"] > eval_mute["mean_reward"] + 0.10
        )
        and (
            eval_full["coop_unlocks_per_ep"] > eval_scramble["coop_unlocks_per_ep"]
            or eval_full["mean_reward"] > eval_scramble["mean_reward"] + 0.10
        )
    )
    continual_ok = retention_a_final >= 0.70 and total_spawns >= 1
    local_pc_ok = pc_reduction_pct >= 5.0 and pc_eval["mean_survival_steps"] > 0.0
    parity_ok = max_snap_diff <= 1e-6
    scale_ok = scale_blueprint["total_params"] >= 250_000_000

    gate_passed = bool(
        coordinated_ok and signaling_ok and continual_ok and local_pc_ok and parity_ok and scale_ok
    )

    metrics = {
        "run_name": cfg.run_name,
        "resumed_from_step": step_offset,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
        "world_throughput_sps": round(world_tps, 1),
        "gpus": gpu_inventory(),
        "brain_devices": [str(d) for d in brain_devs],
        "num_agents": cfg.num_agents,
        "active_model_total_params_per_brain": active_total_params,
        "active_model_active_params_per_brain": active_exec_params,
        "sparse_250m_scale_blueprint": scale_blueprint,
        "continual_schedule": {
            "regime_a": m_a,
            "pre_shift_full_eval": pre_shift_full_eval,
            "regime_b": m_b,
            "regime_c": m_c,
            "regime_a_repeat": m_a_ret,
            "regime_a_final": m_a_final,
            "retention_a_final": round(retention_a_final, 4),
            "total_spawns": total_spawns,
            "final_experts_per_brain": final_experts_per_brain,
        },
        "evaluations": {
            "full_multi_agent": eval_full,
            "mute_channel": eval_mute,
            "scramble_signals": eval_scramble,
            "uncoordinated_solo": eval_solo,
        },
        "local_vs_backprop_benchmark": {
            "benchmark_cycles": cfg.benchmark_cycles,
            "local_pc_hebbian": {
                "cortex_backprop_enabled": False,
                "replay_consolidation_enabled": False,
                "pc_energy_initial": round(pc_a["pc_energy_initial"], 4),
                "pc_energy_final": round(pc_a_ret["pc_energy_final"], 4),
                "pc_energy_reduction_pct": round(pc_reduction_pct, 2),
                "retention_ratio": round(pc_a_ret["mean_survival"] / max(1.0, pc_a["mean_survival"]), 4),
                "eval": pc_eval,
                "wall_time_s": round(pc_wall, 2),
            },
            "replay_backprop": {
                "cortex_backprop_enabled": True,
                "replay_consolidation_enabled": True,
                "retention_ratio": round(bp_a_ret["mean_survival"] / max(1.0, bp_a["mean_survival"]), 4),
                "eval": bp_eval,
                "wall_time_s": round(bp_wall, 2),
            },
        },
        "snapshot_max_abs_diff": max_snap_diff,
        "gate_breakdown": {
            "coordinated_ok": coordinated_ok,
            "signaling_ok": signaling_ok,
            "continual_ok": continual_ok,
            "local_pc_ok": local_pc_ok,
            "parity_ok": parity_ok,
            "scale_ok": scale_ok,
        },
        "stage6_gate_passed": gate_passed,
    }
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = snapshot_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 6 Multi-Agent Co-Evolution & Scaling.")
    parser.add_argument("--config", type=str, default="configs/stage6_local.yaml")
    parser.add_argument("--resume-from", type=str, default=None)
    args = parser.parse_args()
    cfg = load_stage6_config(args.config)
    metrics = run_stage6(cfg, resume_from=args.resume_from)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
