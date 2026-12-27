"""Bounded online three-factor local plasticity (eligibility trace x surprise/reward)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PlasticityConfig:
    """Safety-bounded fast Hebbian / three-factor synaptic hyperparameters."""

    lr_fast: float = 0.08
    trace_decay: float = 0.80
    weight_decay: float = 0.02
    max_abs_weight: float = 0.35
    max_row_norm: float = 1.25
    delta_scale: float = 0.35
    surprise_penalty_weight: float = 0.25


class ThreeFactorPlasticHead(nn.Module):
    """Per-agent fast online synaptic adapter modulated by (reward - baseline - surprise).

    Operates in parallel with the slow cortex actor head so behavior can adapt within
    seconds inside a single episode without touching slow backprop weights or exploding
    during trap streaks.
    """

    def __init__(
        self,
        num_envs: int,
        latent_dim: int,
        action_dim: int = 2,
        cfg: PlasticityConfig | None = None,
    ) -> None:
        super().__init__()
        self.num_envs = num_envs
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.cfg = cfg or PlasticityConfig()

        self.register_buffer(
            "fast_weights", torch.zeros(num_envs, action_dim, latent_dim, dtype=torch.float32)
        )
        self.register_buffer(
            "eligibility", torch.zeros(num_envs, action_dim, latent_dim, dtype=torch.float32)
        )
        self.register_buffer("reward_ema", torch.zeros(num_envs, dtype=torch.float32))
        self.register_buffer("surprise_ema", torch.zeros(num_envs, dtype=torch.float32))

    @torch.no_grad()
    def resize_envs(self, num_envs: int) -> None:
        """Adjust fast plasticity buffer batch size if restoring onto a different num_envs."""
        if num_envs == self.num_envs:
            return
        dev = self.fast_weights.device
        dt = self.fast_weights.dtype
        self.num_envs = num_envs
        self.fast_weights = torch.zeros(num_envs, self.action_dim, self.latent_dim, device=dev, dtype=dt)
        self.eligibility = torch.zeros(num_envs, self.action_dim, self.latent_dim, device=dev, dtype=dt)
        self.reward_ema = torch.zeros(num_envs, device=dev, dtype=dt)
        self.surprise_ema = torch.zeros(num_envs, device=dev, dtype=dt)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """Compute bounded fast residual action adjustment: (B, action_dim)."""
        if latent.shape[0] != self.num_envs:
            # During standalone evaluation probes, fall back cleanly to mean fast weights.
            w = self.fast_weights.mean(dim=0, keepdim=True).expand(latent.shape[0], -1, -1)
        else:
            w = self.fast_weights
        z_norm = F.normalize(latent, dim=-1)
        raw = torch.bmm(w, z_norm.unsqueeze(-1)).squeeze(-1)
        return self.cfg.delta_scale * torch.tanh(raw)

    @torch.no_grad()
    def accumulate_trace(self, latent: torch.Tensor, action_delta: torch.Tensor) -> None:
        """Update Factor 1 x Factor 2 (presynaptic latent x exploratory action deviation)."""
        if latent.shape[0] != self.num_envs:
            return
        z_norm = F.normalize(latent, dim=-1)  # (B, D)
        outer = action_delta.unsqueeze(-1) * z_norm.unsqueeze(1)  # (B, A, D)
        self.eligibility.mul_(self.cfg.trace_decay).add_(outer)
        self.eligibility.clamp_(-1.0, 1.0)

    @torch.no_grad()
    def apply_neuromodulator(
        self, reward: torch.Tensor, surprise: torch.Tensor, done: torch.Tensor | None = None
    ) -> float:
        """Apply Factor 3 (surprise-adjusted TD/reward modulator) and strict stability bounds."""
        if reward.shape[0] != self.num_envs:
            return 0.0

        self.reward_ema.mul_(0.95).add_(0.05 * reward)
        self.surprise_ema.mul_(0.95).add_(0.05 * surprise)

        adv_signal = reward - self.reward_ema
        surprise_excess = (surprise - self.surprise_ema).clamp_min(0.0)
        modulator = torch.clamp(
            adv_signal - self.cfg.surprise_penalty_weight * surprise_excess,
            -1.0,
            1.0,
        )  # (B,)

        # Three-factor update + gentle decay back toward slow baseline.
        self.fast_weights.mul_(1.0 - self.cfg.weight_decay)
        self.fast_weights.add_(
            self.cfg.lr_fast * modulator.view(-1, 1, 1) * self.eligibility
        )

        # Hard elementwise & row-norm safety bounds prevent runaway collapse on trap streaks.
        self.fast_weights.clamp_(-self.cfg.max_abs_weight, self.cfg.max_abs_weight)
        norms = self.fast_weights.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        scale = (self.cfg.max_row_norm / norms).clamp_max(1.0)
        self.fast_weights.mul_(scale)

        if done is not None:
            reset_mask = done.bool()
            if reset_mask.any():
                # Clear short eligibility traces on episode boundary while keeping bounded fast weights.
                self.eligibility[reset_mask] = 0.0

        return float(modulator.abs().mean().item())

    @torch.no_grad()
    def reset_traces(self) -> None:
        """Zero fast weights and eligibility traces cleanly."""
        self.fast_weights.zero_()
        self.eligibility.zero_()
        self.reward_ema.zero_()
        self.surprise_ema.zero_()

    def export_state(self) -> dict[str, Any]:
        """Serialize fast synaptic buffers for BrainSnapshot."""
        return {
            "num_envs": self.num_envs,
            "fast_weights": self.fast_weights.detach().cpu().clone(),
            "eligibility": self.eligibility.detach().cpu().clone(),
            "reward_ema": self.reward_ema.detach().cpu().clone(),
            "surprise_ema": self.surprise_ema.detach().cpu().clone(),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore fast synaptic buffers from BrainSnapshot."""
        if not state:
            return
        saved_envs = int(state["num_envs"])
        self.resize_envs(saved_envs)
        dev = self.fast_weights.device
        self.fast_weights.copy_(state["fast_weights"].to(dev))
        self.eligibility.copy_(state["eligibility"].to(dev))
        self.reward_ema.copy_(state["reward_ema"].to(dev))
        self.surprise_ema.copy_(state["surprise_ema"].to(dev))
