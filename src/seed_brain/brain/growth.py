"""Self-growing sparse modular cortex: neurogenesis, module protection, and dead-pathway pruning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn


@dataclass
class ExpertMetadata:
    """Lifecycle state for one sparse expert module."""

    module_id: str
    hidden_dim: int
    created_at_cycle: int
    protected: bool = False
    usage_ema: float = 0.25
    peak_usage: float = 0.25
    pruned_neurons: int = 0


class SparseExpertModule(nn.Module):
    """Residual expert block with per-neuron activation tracking and structured pruning mask."""

    def __init__(self, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)

        # Binary neuron mask allows dead-pathway pruning without resizing tensor shapes mid-run.
        self.register_buffer("neuron_mask", torch.ones(hidden_dim, dtype=torch.float32))
        self.register_buffer("act_ema", torch.full((hidden_dim,), 0.1, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(x)) * self.neuron_mask
        if self.training and h.shape[0] > 0:
            with torch.no_grad():
                batch_mean = h.detach().abs().mean(dim=0)
                self.act_ema.mul_(0.95).add_(0.05 * batch_mean)
        out = self.fc2(h)
        return self.norm(x + out)

    def prune_dead_neurons(self, min_ratio_of_median: float = 0.05, min_keep_frac: float = 0.5) -> int:
        """Zero out chronically inactive hidden pathways while preserving minimum capacity."""
        active_idx = torch.where(self.neuron_mask > 0.5)[0]
        min_keep = max(4, int(self.hidden_dim * min_keep_frac))
        if active_idx.numel() <= min_keep:
            return 0

        scores = self.act_ema[active_idx] * self.fc2.weight.detach().abs().mean(dim=0)[active_idx]
        median_score = float(scores.median().item())
        if median_score <= 0.0:
            return 0

        threshold = median_score * min_ratio_of_median
        weak_rel = torch.where(scores < threshold)[0]
        if weak_rel.numel() == 0:
            return 0

        max_can_prune = active_idx.numel() - min_keep
        if weak_rel.numel() > max_can_prune:
            # Prune only the weakest up to max_can_prune.
            _, order = torch.sort(scores[weak_rel])
            weak_rel = weak_rel[order[:max_can_prune]]

        to_prune = active_idx[weak_rel]
        with torch.no_grad():
            self.neuron_mask[to_prune] = 0.0
            self.fc2.weight[:, to_prune] = 0.0
        return int(to_prune.numel())


class SparseModularCortex(nn.Module):
    """Top-K sparse expert bank keeping active per-step compute fixed while total capacity grows."""

    def __init__(
        self,
        latent_dim: int = 192,
        expert_hidden_dim: int = 256,
        initial_experts: int = 2,
        top_k: int = 2,
        max_experts: int = 8,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.expert_hidden_dim = expert_hidden_dim
        self.top_k = top_k
        self.max_experts = max_experts

        self.experts = nn.ModuleList()
        self.meta: list[ExpertMetadata] = []
        self.router = nn.Linear(latent_dim, initial_experts) if initial_experts > 0 else None

        for i in range(initial_experts):
            self._add_expert_internal(f"expert_{i}", expert_hidden_dim, created_at_cycle=0)

    def _add_expert_internal(
        self, module_id: str, hidden_dim: int, created_at_cycle: int, protected: bool = False
    ) -> None:
        self.experts.append(SparseExpertModule(self.latent_dim, hidden_dim))
        self.meta.append(
            ExpertMetadata(
                module_id=module_id,
                hidden_dim=hidden_dim,
                created_at_cycle=created_at_cycle,
                protected=protected,
                usage_ema=0.25,
                peak_usage=0.25,
            )
        )

    def record_cycle_usage(self, mean_probs: np.ndarray | torch.Tensor) -> None:
        """Update per-cycle usage EMA and lifetime peak usage from full-rollout router probs."""
        vals = (
            mean_probs.detach().cpu().numpy().tolist()
            if isinstance(mean_probs, torch.Tensor)
            else list(mean_probs)
        )
        for idx, m in enumerate(self.meta):
            if idx < len(vals):
                p = float(vals[idx])
                m.usage_ema = 0.85 * m.usage_ema + 0.15 * p
                if p > m.peak_usage:
                    m.peak_usage = p

    def protect_mature_experts(
        self,
        current_cycle: int,
        min_age_cycles: int = 30,
        min_peak_usage: float = 0.08,
        include_initial: bool = True,
    ) -> list[str]:
        """Freeze parameters of mature experts that proved useful on their training regime."""
        newly_protected: list[str] = []
        for idx, m in enumerate(self.meta):
            if not include_initial and m.created_at_cycle == 0:
                continue
            if (
                not m.protected
                and (current_cycle - m.created_at_cycle) >= min_age_cycles
                and m.peak_usage >= min_peak_usage
            ):
                m.protected = True
                for p in self.experts[idx].parameters():
                    p.requires_grad_(False)
                newly_protected.append(m.module_id)
        return newly_protected

    def forward(
        self, latent: torch.Tensor, update_usage: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route each latent vector through top-K experts (constant active compute)."""
        if self.router is None or len(self.experts) == 0:
            return latent, torch.empty((latent.shape[0], 0), device=latent.device)

        logits = self.router(latent)
        probs = torch.softmax(logits, dim=-1)
        k = min(self.top_k, len(self.experts))
        top_vals, top_idx = torch.topk(probs, k=k, dim=-1)
        top_weights = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        out = torch.zeros_like(latent)
        for slot in range(k):
            e_ids = top_idx[:, slot]
            w = top_weights[:, slot : slot + 1]
            for m_idx, expert in enumerate(self.experts):
                mask = e_ids == m_idx
                if mask.any():
                    out[mask] = out[mask] + w[mask] * expert(latent[mask])
        return out, probs

    def spawn_expert(
        self,
        created_at_cycle: int,
        protect_settled: bool = True,
        hint_latent: torch.Tensor | None = None,
    ) -> str | None:
        """Dynamically add a new sparse expert and optionally protect mature experts."""
        if len(self.experts) >= self.max_experts:
            return None

        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        if protect_settled:
            self.protect_mature_experts(
                current_cycle=created_at_cycle, min_age_cycles=6, min_peak_usage=0.08
            )

        module_id = f"expert_{len(self.experts)}_c{created_at_cycle}"
        new_exp = SparseExpertModule(self.latent_dim, self.expert_hidden_dim).to(
            device=device, dtype=dtype
        )
        # Near-identity residual start prevents newborn experts from disrupting trained latents.
        with torch.no_grad():
            nn.init.normal_(new_exp.fc2.weight, std=0.01)
            nn.init.zeros_(new_exp.fc2.bias)
        self.experts.append(new_exp)
        self.meta.append(
            ExpertMetadata(
                module_id=module_id,
                hidden_dim=self.expert_hidden_dim,
                created_at_cycle=created_at_cycle,
                protected=False,
                usage_ema=0.35,
                peak_usage=0.35,
            )
        )

        old_router = self.router
        new_router = nn.Linear(self.latent_dim, len(self.experts)).to(device=device, dtype=dtype)
        with torch.no_grad():
            if old_router is not None:
                n_old = old_router.out_features
                new_router.weight[:n_old].copy_(old_router.weight)
                new_router.bias[:n_old].copy_(old_router.bias)
                base_bias = float(old_router.bias.max().item())
            else:
                n_old = 0
                base_bias = 0.0
            if hint_latent is not None and hint_latent.numel() > 0:
                mean_dir = hint_latent.detach().mean(dim=0)
                norm_dir = mean_dir / mean_dir.norm().clamp_min(1e-6)
                scale = 1.0 / max(1.0, float(self.latent_dim**0.5))
                new_router.weight[n_old].copy_(norm_dir * scale)
                new_router.bias[n_old] = base_bias + 0.35
            else:
                nn.init.normal_(new_router.weight[n_old], std=0.05)
                new_router.bias[n_old] = base_bias + 0.25
        self.router = new_router
        return module_id

    def prune_pathways(
        self,
        current_cycle: int,
        min_experts: int = 2,
        dead_usage_threshold: float = 0.008,
        grace_cycles: int = 15,
    ) -> dict[str, int]:
        """Prune dead hidden neurons inside experts and remove unused non-protected experts."""
        neurons_pruned = 0
        for idx, exp in enumerate(self.experts):
            if not self.meta[idx].protected:
                p_count = exp.prune_dead_neurons()
                self.meta[idx].pruned_neurons += p_count
                neurons_pruned += p_count

        experts_pruned = 0
        if len(self.experts) > min_experts:
            keep_indices: list[int] = []
            for idx, m in enumerate(self.meta):
                too_dead = (
                    not m.protected
                    and (current_cycle - m.created_at_cycle) >= grace_cycles
                    and m.peak_usage < dead_usage_threshold
                    and (len(self.experts) - experts_pruned) > min_experts
                )
                if too_dead:
                    experts_pruned += 1
                else:
                    keep_indices.append(idx)

            if experts_pruned > 0 and self.router is not None:
                device = next(self.parameters()).device
                dtype = next(self.parameters()).dtype
                self.experts = nn.ModuleList([self.experts[i] for i in keep_indices])
                self.meta = [self.meta[i] for i in keep_indices]
                old_router = self.router
                new_router = nn.Linear(self.latent_dim, len(keep_indices)).to(
                    device=device, dtype=dtype
                )
                with torch.no_grad():
                    keep_t = torch.tensor(keep_indices, dtype=torch.long, device=device)
                    new_router.weight.copy_(old_router.weight[keep_t])
                    new_router.bias.copy_(old_router.bias[keep_t])
                self.router = new_router

        return {"neurons_pruned": neurons_pruned, "experts_pruned": experts_pruned}

    def export_topology(self) -> list[dict[str, Any]]:
        """Serialize sparse expert metadata for BrainSnapshot."""
        return [
            {
                "module_id": m.module_id,
                "hidden_dim": m.hidden_dim,
                "created_at_cycle": m.created_at_cycle,
                "protected": m.protected,
                "usage_ema": m.usage_ema,
                "peak_usage": m.peak_usage,
                "pruned_neurons": m.pruned_neurons,
            }
            for m in self.meta
        ]

    @classmethod
    def from_topology(
        cls,
        latent_dim: int,
        top_k: int,
        max_experts: int,
        topology: list[dict[str, Any]],
    ) -> "SparseModularCortex":
        """Reconstruct exact SparseModularCortex structure and protection flags from snapshot."""
        if not topology:
            raise ValueError("Cannot build SparseModularCortex from empty topology.")
        default_h = int(topology[0]["hidden_dim"])
        cortex = cls(
            latent_dim=latent_dim,
            expert_hidden_dim=default_h,
            initial_experts=0,
            top_k=top_k,
            max_experts=max_experts,
        )
        for entry in topology:
            prot = bool(entry.get("protected", False))
            cortex._add_expert_internal(
                module_id=entry["module_id"],
                hidden_dim=int(entry["hidden_dim"]),
                created_at_cycle=int(entry["created_at_cycle"]),
                protected=prot,
            )
            cortex.meta[-1].usage_ema = float(entry.get("usage_ema", 0.25))
            cortex.meta[-1].peak_usage = float(entry.get("peak_usage", cortex.meta[-1].usage_ema))
            cortex.meta[-1].pruned_neurons = int(entry.get("pruned_neurons", 0))
            if prot:
                for p in cortex.experts[-1].parameters():
                    p.requires_grad_(False)
        cortex.router = nn.Linear(latent_dim, len(cortex.experts))
        return cortex


class NoveltyGrowthController:
    """Tracks prediction error per perceptual cluster and triggers growth only on new regimes."""

    def __init__(
        self,
        sig_dim: int = 9,
        max_clusters: int = 16,
        warmup_cycles: int = 12,
        cooldown_cycles: int = 10,
        novelty_patience: int = 3,
        error_spike_ratio: float = 1.35,
    ) -> None:
        self.sig_dim = sig_dim
        self.max_clusters = max_clusters
        self.warmup_cycles = warmup_cycles
        self.cooldown_cycles = cooldown_cycles
        self.novelty_patience = novelty_patience
        self.error_spike_ratio = error_spike_ratio

        self.centroids = np.zeros((max_clusters, sig_dim), dtype=np.float32)
        self.initialized = np.zeros(max_clusters, dtype=bool)
        self.cluster_err_ema = np.zeros(max_clusters, dtype=np.float32)
        self.cluster_visits = np.zeros(max_clusters, dtype=np.int64)
        self.cluster_spawned = np.zeros(max_clusters, dtype=bool)

        self.settled_err_baseline: float | None = None
        self.last_spawn_cycle: int = -cooldown_cycles
        self.pending_cluster: int | None = None
        self.pending_streak: int = 0

    def _assign(self, sig: np.ndarray) -> tuple[int, bool]:
        active = np.where(self.initialized)[0]
        if active.size > 0:
            sims = self.centroids[active] @ sig
            best_pos = int(np.argmax(sims))
            if float(sims[best_pos]) >= 0.85 or active.size == self.max_clusters:
                c_idx = int(active[best_pos])
                updated = 0.95 * self.centroids[c_idx] + 0.05 * sig
                self.centroids[c_idx] = updated / max(1e-6, float(np.linalg.norm(updated)))
                return c_idx, False

        free = np.where(~self.initialized)[0]
        new_idx = int(free[0])
        self.centroids[new_idx] = sig
        self.initialized[new_idx] = True
        # First cluster observed belongs to the initial seed cortex.
        if active.size == 0:
            self.cluster_spawned[new_idx] = True
        return new_idx, (active.size > 0)

    def observe_cycle(
        self, cycle: int, context_sig: np.ndarray, wm_error: float
    ) -> tuple[bool, int]:
        """Update novelty cluster error tracking and return (should_spawn, cluster_id)."""
        c_idx, is_brand_new = self._assign(context_sig)
        self.cluster_visits[c_idx] += 1

        if self.cluster_visits[c_idx] == 1:
            self.cluster_err_ema[c_idx] = wm_error
        else:
            self.cluster_err_ema[c_idx] = 0.75 * self.cluster_err_ema[c_idx] + 0.25 * wm_error

        if self.settled_err_baseline is None:
            self.settled_err_baseline = wm_error
        elif self.cluster_spawned[c_idx] and self.cluster_visits[c_idx] >= 6:
            # Baseline tracks mastered error across settled clusters.
            self.settled_err_baseline = 0.92 * self.settled_err_baseline + 0.08 * wm_error

        if cycle < self.warmup_cycles or (cycle - self.last_spawn_cycle) < self.cooldown_cycles:
            return False, c_idx

        # Only consider spawning for clusters that haven't already claimed a dedicated expert
        # AND either look perceptually novel or suffer persistent elevated error.
        if self.cluster_spawned[c_idx]:
            self.pending_streak = 0
            return False, c_idx

        err_high = wm_error > (self.settled_err_baseline * self.error_spike_ratio)
        if is_brand_new or err_high or self.cluster_visits[c_idx] <= self.novelty_patience + 2:
            if self.pending_cluster == c_idx:
                self.pending_streak += 1
            else:
                self.pending_cluster = c_idx
                self.pending_streak = 1

            if self.pending_streak >= self.novelty_patience:
                self.cluster_spawned[c_idx] = True
                self.last_spawn_cycle = cycle
                self.pending_streak = 0
                return True, c_idx
        else:
            self.pending_streak = 0

        return False, c_idx

    def export_state(self) -> dict[str, Any]:
        return {
            "centroids": self.centroids.tolist(),
            "initialized": self.initialized.tolist(),
            "cluster_err_ema": self.cluster_err_ema.tolist(),
            "cluster_visits": self.cluster_visits.tolist(),
            "cluster_spawned": self.cluster_spawned.tolist(),
            "settled_err_baseline": self.settled_err_baseline,
            "last_spawn_cycle": self.last_spawn_cycle,
            "pending_cluster": self.pending_cluster,
            "pending_streak": self.pending_streak,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        self.centroids = np.array(state["centroids"], dtype=np.float32)
        self.initialized = np.array(state["initialized"], dtype=bool)
        self.cluster_err_ema = np.array(state["cluster_err_ema"], dtype=np.float32)
        self.cluster_visits = np.array(state["cluster_visits"], dtype=np.int64)
        self.cluster_spawned = np.array(state["cluster_spawned"], dtype=bool)
        self.settled_err_baseline = state.get("settled_err_baseline")
        self.last_spawn_cycle = int(state.get("last_spawn_cycle", -self.cooldown_cycles))
        self.pending_cluster = state.get("pending_cluster")
        self.pending_streak = int(state.get("pending_streak", 0))
