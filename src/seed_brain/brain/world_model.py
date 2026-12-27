"""Latent predictive world model and vectorized multi-step imagination rollouts."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from seed_brain.world.physics2d import SELF_STATE_DIM


class LatentWorldModel(nn.Module):
    """Predicts latent transitions, next vitals, reward, hazard risk, and curiosity progress."""

    def __init__(
        self,
        latent_dim: int,
        action_dim: int = 2,
        hidden_dim: int = 256,
        self_dim: int = SELF_STATE_DIM,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim

        in_dim = latent_dim + action_dim
        self.transition_delta = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.transition_norm = nn.LayerNorm(latent_dim)

        # Grounded outcome heads receive live latent gradients to prevent encoder collapse.
        self.outcome_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.next_self_head = nn.Linear(hidden_dim, self_dim)
        self.reward_head = nn.Linear(hidden_dim, 1)
        self.hazard_logit_head = nn.Linear(hidden_dim, 1)
        self.lp_head = nn.Linear(hidden_dim, 1)

    def forward_step(
        self,
        latent: torch.Tensor,
        action: torch.Tensor,
        detach_latent_for_transition: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict (next_latent, next_self, reward, hazard_logit, learning_progress)."""
        trans_in = torch.cat(
            [latent.detach() if detach_latent_for_transition else latent, action], dim=-1
        )
        next_latent = self.transition_norm(latent.detach() + self.transition_delta(trans_in))

        out_feat = self.outcome_net(torch.cat([latent, action], dim=-1))
        pred_next_self = self.next_self_head(out_feat)
        pred_reward = self.reward_head(out_feat).squeeze(-1)
        pred_hazard_logit = self.hazard_logit_head(out_feat).squeeze(-1)
        pred_lp = self.lp_head(out_feat).squeeze(-1)
        return next_latent, pred_next_self, pred_reward, pred_hazard_logit, pred_lp

    @torch.no_grad()
    def imagine_rollouts(
        self,
        latent: torch.Tensor,
        candidate_actions: torch.Tensor,
        greedy_policy_fn: Callable[[torch.Tensor], torch.Tensor],
        value_fn: Callable[[torch.Tensor], torch.Tensor],
        play_gate: torch.Tensor,
        horizon: int = 4,
        gamma: float = 0.99,
        lp_weight: float = 0.5,
        hazard_risk_weight: float = 1.8,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score K candidate actions per env via H-step latent rollouts.

        Returns:
            best_idx: (B,) index of highest-scoring candidate per batch item.
            scores: (B, K) discounted imagined return per candidate.
            peak_haz_prob: (B, K) peak predicted hazard probability along each trajectory.
            lp_scores: (B, K) discounted imagined curiosity score per candidate.
        """
        bsz, num_cand, act_dim = candidate_actions.shape
        z = latent.unsqueeze(1).expand(bsz, num_cand, self.latent_dim).reshape(bsz * num_cand, -1)
        gate_flat = play_gate.unsqueeze(1).expand(bsz, num_cand).reshape(bsz * num_cand)

        total_score = torch.zeros(bsz * num_cand, dtype=latent.dtype, device=latent.device)
        total_lp = torch.zeros(bsz * num_cand, dtype=latent.dtype, device=latent.device)
        peak_haz = torch.zeros(bsz * num_cand, dtype=latent.dtype, device=latent.device)
        discount = 1.0

        for h in range(horizon):
            act_h = (
                candidate_actions.reshape(bsz * num_cand, act_dim)
                if h == 0
                else greedy_policy_fn(z)
            )
            z, _, pred_rew, pred_haz_logit, pred_lp = self.forward_step(z, act_h)
            haz_prob = torch.sigmoid(pred_haz_logit)
            peak_haz = torch.maximum(peak_haz, haz_prob)
            lp_pos = pred_lp.clamp_min(0.0)
            total_lp = total_lp + discount * lp_pos
            step_val = pred_rew + gate_flat * lp_weight * lp_pos - hazard_risk_weight * haz_prob
            total_score = total_score + discount * step_val
            discount *= gamma

        terminal_val = value_fn(z)
        total_score = total_score + discount * terminal_val
        scores = total_score.view(bsz, num_cand)
        lp_scores = total_lp.view(bsz, num_cand)
        peak_haz_prob = peak_haz.view(bsz, num_cand)
        best_idx = scores.argmax(dim=-1)
        return best_idx, scores, peak_haz_prob, lp_scores
