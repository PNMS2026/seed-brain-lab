"""Stage 4 Brain: Object-Centric Encoder + Self-Growing Sparse Cortex + 3-Factor Plasticity + World Model."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.distributions import Normal

from seed_brain.brain.curiosity import EntityForwardPredictor
from seed_brain.brain.entities import ObjectCentricEncoder
from seed_brain.brain.growth import SparseModularCortex
from seed_brain.brain.plasticity import PlasticityConfig, ThreeFactorPlasticHead
from seed_brain.brain.world_model import LatentWorldModel
from seed_brain.world.physics2d import ENTITY_FEAT_DIM, SELF_STATE_DIM

ACTION_DIM = 2


class Stage4ModularBrain(nn.Module):
    """Equal-active-compute growable brain combining sparse modules and local fast plasticity."""

    def __init__(
        self,
        num_envs: int = 16,
        d_model: int = 192,
        latent_dim: int = 192,
        num_heads: int = 4,
        num_layers: int = 2,
        expert_hidden_dim: int = 256,
        initial_experts: int = 2,
        top_k: int = 2,
        max_experts: int = 6,
        wm_hidden: int = 256,
        action_dim: int = ACTION_DIM,
        use_plasticity: bool = True,
        plasticity_cfg: PlasticityConfig | None = None,
    ) -> None:
        super().__init__()
        self.num_envs = num_envs
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.expert_hidden_dim = expert_hidden_dim
        self.initial_experts = initial_experts
        self.top_k = top_k
        self.max_experts = max_experts
        self.wm_hidden = wm_hidden
        self.action_dim = action_dim
        self.use_plasticity = use_plasticity

        self.encoder = ObjectCentricEncoder(
            self_dim=SELF_STATE_DIM,
            entity_dim=ENTITY_FEAT_DIM,
            d_model=d_model,
            latent_dim=latent_dim,
            num_heads=num_heads,
            num_layers=num_layers,
        )
        self.cortex = SparseModularCortex(
            latent_dim=latent_dim,
            expert_hidden_dim=expert_hidden_dim,
            initial_experts=initial_experts,
            top_k=top_k,
            max_experts=max_experts,
        )
        self.trunk = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
        )
        self.actor_mean = nn.Linear(256, action_dim)
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        nn.init.zeros_(self.actor_mean.bias)
        self.actor_log_std = nn.Parameter(torch.full((action_dim,), -0.15))
        self.critic = nn.Linear(256, 1)

        self.plastic_head = ThreeFactorPlasticHead(
            num_envs=num_envs,
            latent_dim=latent_dim,
            action_dim=action_dim,
            cfg=plasticity_cfg,
        )
        self.world_model = LatentWorldModel(
            latent_dim=latent_dim,
            action_dim=action_dim,
            hidden_dim=wm_hidden,
            self_dim=SELF_STATE_DIM,
        )
        self.entity_predictor = EntityForwardPredictor(
            entity_dim=ENTITY_FEAT_DIM,
            self_dim=SELF_STATE_DIM,
            action_dim=action_dim,
            hidden_dim=96,
        )

        self.last_hazard_overrides = 0
        self.last_curiosity_overrides = 0

    def encode(
        self,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        update_usage: bool = True,
    ) -> torch.Tensor:
        """Encode entities and route through top-K sparse cortex modules."""
        base_lat, _ = self.encoder(self_state, entities, entity_mask)
        routed_lat, _ = self.cortex(base_lat, update_usage=update_usage)
        return routed_lat

    def _dist_and_value(
        self, latent: torch.Tensor, fast_delta: torch.Tensor | None = None
    ) -> tuple[Normal, torch.Tensor]:
        feat = self.trunk(latent)
        mean = self.actor_mean(feat)
        if fast_delta is not None:
            mean = mean + fast_delta
        log_std = self.actor_log_std.clamp(-2.5, 0.3)
        std = torch.exp(log_std).expand_as(mean)
        value = self.critic(feat).squeeze(-1)
        return Normal(mean, std), value

    def greedy_action_from_latent(self, latent: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_mean(self.trunk(latent)))

    def value_from_latent(self, latent: torch.Tensor) -> torch.Tensor:
        return self.critic(self.trunk(latent)).squeeze(-1)

    @staticmethod
    def _squash_log_prob(dist: Normal, pre_tanh: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        raw_lp = dist.log_prob(pre_tanh)
        correction = torch.log((1.0 - action.pow(2)).clamp_min(1e-6))
        return (raw_lp - correction).sum(dim=-1)

    @torch.no_grad()
    def act_with_imagination(
        self,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        play_gate: torch.Tensor,
        horizon: int = 4,
        num_candidates: int = 6,
        use_imagination: bool = True,
        gamma: float = 0.99,
        lp_weight: float = 0.5,
        hazard_risk_weight: float = 1.8,
        hazard_trigger_prob: float = 0.13,
        hazard_min_drop: float = 0.03,
        curiosity_min_gain: float = 0.015,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select action combining slow sparse cortex, fast plasticity, and H-step rollouts."""
        latent = self.encode(self_state, entities, entity_mask, update_usage=False)
        fast_delta = (
            self.plastic_head(latent)
            if self.use_plasticity
            else torch.zeros(latent.shape[0], self.action_dim, device=latent.device)
        )
        dist, value = self._dist_and_value(latent, fast_delta=fast_delta)

        base_pre = dist.rsample()
        base_act = torch.tanh(base_pre)
        if not use_imagination or num_candidates <= 1:
            log_prob = self._squash_log_prob(dist, base_pre, base_act)
            return base_act, base_pre, log_prob, value, latent, fast_delta

        bsz = self_state.shape[0]
        mean_pre = dist.mean.unsqueeze(1)
        left_90 = torch.stack([-base_act[:, 1], base_act[:, 0]], dim=-1)
        right_90 = torch.stack([base_act[:, 1], -base_act[:, 0]], dim=-1)
        probes_act = torch.stack(
            [
                0.7071 * base_act + 0.7071 * left_90,
                0.7071 * base_act + 0.7071 * right_90,
                -base_act,
            ],
            dim=1,
        ).clamp(-0.92, 0.92)
        probes_pre = torch.atanh(probes_act)

        cand_list = [base_pre.unsqueeze(1), mean_pre, probes_pre]
        total_so_far = 2 + probes_pre.shape[1]
        if num_candidates > total_so_far:
            extra_pre = dist.rsample((num_candidates - total_so_far,)).permute(1, 0, 2)
            cand_list.append(extra_pre)

        all_pre = torch.cat(cand_list, dim=1)[:, :num_candidates, :]
        candidates = torch.tanh(all_pre)

        _, scores, peak_haz, lp_scores = self.world_model.imagine_rollouts(
            latent=latent,
            candidate_actions=candidates,
            greedy_policy_fn=self.greedy_action_from_latent,
            value_fn=self.value_from_latent,
            play_gate=play_gate,
            horizon=horizon,
            gamma=gamma,
            lp_weight=lp_weight,
            hazard_risk_weight=hazard_risk_weight,
        )

        base_score = scores[:, 0]
        base_haz = peak_haz[:, 0]
        base_lp = lp_scores[:, 0]

        safe_alt_mask = peak_haz <= hazard_trigger_prob
        safest_idx = peak_haz.argmin(dim=-1)
        batch_arange = torch.arange(bsz, device=latent.device)
        safest_haz = peak_haz[batch_arange, safest_idx]
        safest_score = scores[batch_arange, safest_idx]

        hazard_save = (
            (base_haz > hazard_trigger_prob)
            & (safest_haz < base_haz - hazard_min_drop)
            & (safest_score >= base_score - 0.15)
        )

        lp_masked = lp_scores.masked_fill(~safe_alt_mask, -1e6)
        lp_best_idx = lp_masked.argmax(dim=-1)
        lp_best_score = lp_masked[batch_arange, lp_best_idx]
        curiosity_steer = (
            (play_gate > 0.45)
            & (base_haz <= hazard_trigger_prob)
            & (lp_best_score > base_lp + curiosity_min_gain)
        )

        chosen_idx = torch.zeros_like(safest_idx)
        chosen_idx = torch.where(curiosity_steer, lp_best_idx, chosen_idx)
        chosen_idx = torch.where(hazard_save, safest_idx, chosen_idx)

        self.last_hazard_overrides = int(hazard_save.sum().item())
        self.last_curiosity_overrides = int((curiosity_steer & ~hazard_save).sum().item())

        chosen_pre = all_pre[batch_arange, chosen_idx]
        chosen_act = candidates[batch_arange, chosen_idx]
        chosen_lp = self._squash_log_prob(dist, chosen_pre, chosen_act)
        return chosen_act, chosen_pre, chosen_lp, value, latent, fast_delta

    def evaluate_actions(
        self,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pre_tanh: torch.Tensor,
        fast_delta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        latent = self.encode(self_state, entities, entity_mask, update_usage=True)
        dist, value = self._dist_and_value(latent, fast_delta=fast_delta)
        action = torch.tanh(pre_tanh)
        log_prob = self._squash_log_prob(dist, pre_tanh, action)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value, latent

    def active_expert_param_count(self) -> int:
        """Return parameters executed inside the active top-K expert blocks per step."""
        if len(self.cortex.experts) == 0:
            return 0
        per_expert = sum(p.numel() for p in self.cortex.experts[0].parameters())
        return min(len(self.cortex.experts), self.top_k) * per_expert

    def active_param_count(self) -> int:
        """Return exact parameters executed per forward pass (shared + router + top-K experts)."""
        total = sum(p.numel() for p in self.parameters())
        if len(self.cortex.experts) <= self.top_k:
            return total
        inactive_experts = len(self.cortex.experts) - self.top_k
        per_expert = sum(p.numel() for p in self.cortex.experts[0].parameters())
        return total - inactive_experts * per_expert

    def export_topology(self) -> list[dict[str, Any]]:
        """Serialize core dimensions + exact dynamic SparseModularCortex layout."""
        return [
            {
                "module_id": "stage4_header",
                "num_envs": self.num_envs,
                "d_model": self.d_model,
                "latent_dim": self.latent_dim,
                "num_heads": self.num_heads,
                "num_layers": self.num_layers,
                "expert_hidden_dim": self.expert_hidden_dim,
                "top_k": self.top_k,
                "max_experts": self.max_experts,
                "wm_hidden": self.wm_hidden,
                "action_dim": self.action_dim,
                "use_plasticity": self.use_plasticity,
                "experts": self.cortex.export_topology(),
            }
        ]

    @classmethod
    def from_topology(cls, topology: list[dict[str, Any]]) -> "Stage4ModularBrain":
        """Reconstruct exact Stage4ModularBrain including grown experts and protection flags."""
        if not topology:
            raise ValueError("Empty topology cannot reconstruct Stage4ModularBrain.")
        h = topology[0]
        experts_meta = h["experts"]
        brain = cls(
            num_envs=int(h["num_envs"]),
            d_model=int(h["d_model"]),
            latent_dim=int(h["latent_dim"]),
            num_heads=int(h["num_heads"]),
            num_layers=int(h["num_layers"]),
            expert_hidden_dim=int(h["expert_hidden_dim"]),
            initial_experts=0,
            top_k=int(h["top_k"]),
            max_experts=int(h["max_experts"]),
            wm_hidden=int(h["wm_hidden"]),
            action_dim=int(h.get("action_dim", ACTION_DIM)),
            use_plasticity=bool(h.get("use_plasticity", True)),
        )
        brain.cortex = SparseModularCortex.from_topology(
            latent_dim=brain.latent_dim,
            top_k=brain.top_k,
            max_experts=brain.max_experts,
            topology=experts_meta,
        )
        return brain
