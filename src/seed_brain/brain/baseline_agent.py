"""Stage 1 object-centric actor-critic + predictive latent baseline brain."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.distributions import Normal

from seed_brain.brain.entities import ObjectCentricEncoder
from seed_brain.world.physics2d import ENTITY_FEAT_DIM, SELF_STATE_DIM

ACTION_DIM = 2


class Stage1BaselineBrain(nn.Module):
    """~1.5M-parameter object-centric baseline with policy, value, and next-latent heads."""

    def __init__(
        self,
        d_model: int = 192,
        latent_dim: int = 192,
        num_heads: int = 4,
        num_layers: int = 2,
        action_dim: int = ACTION_DIM,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.action_dim = action_dim

        self.encoder = ObjectCentricEncoder(
            self_dim=SELF_STATE_DIM,
            entity_dim=ENTITY_FEAT_DIM,
            d_model=d_model,
            latent_dim=latent_dim,
            num_heads=num_heads,
            num_layers=num_layers,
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
        # Grounded dynamics head predicts real next vitals + reward (prevents latent collapse).
        self.grounded_dyn_head = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 256),
            nn.GELU(),
            nn.Linear(256, SELF_STATE_DIM + 1),
        )
        # Latent transition head takes detached latent so encoder cannot collapse to constants.
        self.next_latent_head = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 256),
            nn.GELU(),
            nn.Linear(256, latent_dim),
        )

    def encode(
        self,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode object-centric world observation into latent representation."""
        latent, _ = self.encoder(self_state, entities, entity_mask)
        return latent

    def _dist(self, latent: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        feat = self.trunk(latent)
        mean = self.actor_mean(feat)
        log_std = self.actor_log_std.clamp(-2.5, 0.3)
        std = torch.exp(log_std).expand_as(mean)
        value = self.critic(feat).squeeze(-1)
        return Normal(mean, std), value

    @staticmethod
    def _squash_log_prob(dist: Normal, pre_tanh: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        # Exact Tanh-Normal change-of-variables log-probability.
        raw_lp = dist.log_prob(pre_tanh)
        correction = torch.log((1.0 - action.pow(2)).clamp_min(1e-6))
        return (raw_lp - correction).sum(dim=-1)

    def act(
        self,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample squashed action in [-1, 1]^2 and return (action, pre_tanh, log_prob, value, latent)."""
        latent = self.encode(self_state, entities, entity_mask)
        dist, value = self._dist(latent)
        pre_tanh = dist.mean if deterministic else dist.rsample()
        action = torch.tanh(pre_tanh)
        log_prob = self._squash_log_prob(dist, pre_tanh, action)
        return action, pre_tanh, log_prob, value, latent

    def evaluate_actions(
        self,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        pre_tanh: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Re-evaluate stored pre-tanh actions during online updates."""
        latent = self.encode(self_state, entities, entity_mask)
        dist, value = self._dist(latent)
        action = torch.tanh(pre_tanh)
        log_prob = self._squash_log_prob(dist, pre_tanh, action)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value, latent

    def predict_dynamics(
        self, latent: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict (next_self_state, reward, next_latent) without encoder collapse."""
        grounded = self.grounded_dyn_head(torch.cat([latent, action], dim=-1))
        pred_next_self = grounded[:, :SELF_STATE_DIM]
        pred_reward = grounded[:, SELF_STATE_DIM]
        pred_next_latent = self.next_latent_head(torch.cat([latent.detach(), action], dim=-1))
        return pred_next_self, pred_reward, pred_next_latent

    def value_from_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Estimate state value from a latent representation."""
        return self.critic(self.trunk(latent)).squeeze(-1)

    def export_topology(self) -> list[dict[str, Any]]:
        """Return portable architecture descriptor for BrainSnapshot."""
        return [
            {
                "module_id": "stage1_core_cortex",
                "d_model": self.d_model,
                "latent_dim": self.latent_dim,
                "num_heads": self.num_heads,
                "num_layers": self.num_layers,
                "action_dim": self.action_dim,
                "frozen": False,
            }
        ]

    @classmethod
    def from_topology(cls, topology: list[dict[str, Any]]) -> "Stage1BaselineBrain":
        """Reconstruct Stage1BaselineBrain from snapshot topology metadata."""
        if not topology:
            raise ValueError("Empty topology cannot reconstruct Stage1BaselineBrain.")
        core = topology[0]
        return cls(
            d_model=int(core["d_model"]),
            latent_dim=int(core["latent_dim"]),
            num_heads=int(core["num_heads"]),
            num_layers=int(core["num_layers"]),
            action_dim=int(core.get("action_dim", ACTION_DIM)),
        )
