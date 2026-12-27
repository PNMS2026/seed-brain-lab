"""Stage 5 Global Workspace Bottleneck and Calibrated Self-Model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from seed_brain.world.physics2d import ENTITY_FEAT_DIM, SELF_STATE_DIM, EntityType

WORKSPACE_STREAMS: tuple[str, ...] = ("perception", "drives", "subgoal", "risk_model")


@dataclass(frozen=True)
class SelfModelConfig:
    """Thresholds and architecture parameters for Global Workspace and Self-Model."""

    workspace_dim: int = 64
    num_ensemble: int = 3
    num_entity_protos: int = 48
    uncertainty_sim_threshold: float = 0.018
    risk_sim_threshold: float = 0.012
    trap_uncertainty_threshold: float = 0.28


class GlobalWorkspace(nn.Module):
    """Inspectable 4-stream salience bottleneck broadcasting perception, drives, subgoal, and risk."""

    def __init__(
        self,
        latent_dim: int,
        self_dim: int = SELF_STATE_DIM,
        goal_dim: int = 64,
        workspace_dim: int = 64,
    ) -> None:
        super().__init__()
        self.workspace_dim = workspace_dim
        self.proj_perception = nn.Sequential(nn.Linear(latent_dim, workspace_dim), nn.GELU())
        self.proj_drives = nn.Sequential(nn.Linear(self_dim, workspace_dim), nn.GELU())
        self.proj_subgoal = nn.Sequential(nn.Linear(goal_dim, workspace_dim), nn.GELU())
        self.proj_risk = nn.Sequential(nn.Linear(3, workspace_dim), nn.GELU())

        self.salience_head = nn.Linear(workspace_dim, 1)
        self.norm = nn.LayerNorm(workspace_dim)

        self.register_buffer("slot_ema", torch.full((4,), 0.25, dtype=torch.float32))
        self.last_slot_weights: torch.Tensor | None = None

    def forward(
        self,
        latent: torch.Tensor,
        self_state: torch.Tensor,
        goal_ctx: torch.Tensor,
        risk_summary: torch.Tensor | None = None,
        record_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend competitively across the 4 cognitive streams into a single broadcast vector."""
        if risk_summary is None:
            risk_summary = torch.zeros(latent.shape[0], 3, device=latent.device, dtype=latent.dtype)

        s_perc = self.proj_perception(latent)
        s_drv = self.proj_drives(self_state)
        s_goal = self.proj_subgoal(goal_ctx)
        s_risk = self.proj_risk(risk_summary)

        streams = torch.stack([s_perc, s_drv, s_goal, s_risk], dim=1)  # (B, 4, W)
        logits = self.salience_head(streams).squeeze(-1)  # (B, 4)
        weights = torch.softmax(logits, dim=-1)
        broadcast = self.norm((streams * weights.unsqueeze(-1)).sum(dim=1))

        if record_stats and latent.shape[0] > 0:
            with torch.no_grad():
                mean_w = weights.detach().mean(dim=0)
                self.slot_ema.mul_(0.92).add_(0.08 * mean_w)
                self.last_slot_weights = weights.detach()

        return broadcast, weights

    def dominant_slot_counts(self, weights: torch.Tensor) -> dict[str, int]:
        """Count which cognitive stream won attention competition across a batch."""
        dom = weights.argmax(dim=-1).detach().cpu().numpy()
        return {
            name: int((dom == idx).sum()) for idx, name in enumerate(WORKSPACE_STREAMS)
        }


class SelfModel(nn.Module):
    """Calibrated introspective monitor predicting WM error, hazard risk & epistemic novelty.

    Drives dynamic compute gating between Fast Instinct vs. Pause & Deep Simulation
    and flags unfamiliar disguised traps before collision.
    """

    def __init__(
        self,
        latent_dim: int,
        action_dim: int = 2,
        cfg: SelfModelConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or SelfModelConfig()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        in_dim = latent_dim + self.cfg.workspace_dim + action_dim

        self.err_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, 96),
                    nn.GELU(),
                    nn.Linear(96, 1),
                )
                for _ in range(self.cfg.num_ensemble)
            ]
        )
        self.risk_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, 96),
                    nn.GELU(),
                    nn.Linear(96, 1),
                )
                for _ in range(self.cfg.num_ensemble)
            ]
        )
        # Initialize risk and error heads near low baseline rates so calm states use Fast Instinct.
        with torch.no_grad():
            for h in self.err_heads:
                h[-1].bias.fill_(-2.5)
            for h in self.risk_heads:
                h[-1].bias.fill_(-3.2)

        # Familiar non-noisy entity descriptor bank for instant OOD / novel-trap warning.
        self.register_buffer(
            "entity_protos",
            torch.zeros(self.cfg.num_entity_protos, ENTITY_FEAT_DIM, dtype=torch.float32),
        )
        self.register_buffer("proto_filled", torch.tensor(0, dtype=torch.long))
        self.register_buffer("proto_cursor", torch.tensor(0, dtype=torch.long))

    @staticmethod
    def _entity_signature(entities: torch.Tensor) -> torch.Tensor:
        """Extract role+appearance signature `(type_one_hot, radius, signal)` invariant to position."""
        # Indices [0..5] = type one-hot; [10] = radius/2; [11] = signal.
        sig = torch.zeros(
            entities.shape[0], entities.shape[1], ENTITY_FEAT_DIM,
            device=entities.device, dtype=entities.dtype,
        )
        sig[..., :6] = entities[..., :6]
        sig[..., 10:12] = entities[..., 10:12]
        return F.normalize(sig, dim=-1)

    @torch.no_grad()
    def observe_familiar_entities(
        self, entities: torch.Tensor, entity_mask: torch.Tensor
    ) -> None:
        """Record distinct non-Noisy-TV entity signatures observed during familiar wake life."""
        if entities.numel() == 0:
            return
        sigs = self._entity_signature(entities)  # (B, M, D)
        noisy_t = int(EntityType.NOISY_TV)
        valid = entity_mask.bool() & (entities[..., noisy_t] < 0.5)
        flat_sigs = sigs[valid]
        if flat_sigs.shape[0] == 0:
            return

        # Subsample to keep prototype updates fast and diverse.
        step = max(1, flat_sigs.shape[0] // 24)
        candidates = flat_sigs[::step][:24]
        cap = self.cfg.num_entity_protos

        for row in candidates:
            filled = int(self.proto_filled.item())
            if filled > 0:
                sims = self.entity_protos[:filled] @ row
                best_sim, best_idx = sims.max(dim=0)
                if float(best_sim.item()) >= 0.985:
                    # Refine closest familiar cluster slightly.
                    updated = 0.95 * self.entity_protos[best_idx] + 0.05 * row
                    self.entity_protos[best_idx] = F.normalize(updated, dim=0)
                    continue
            cur = int(self.proto_cursor.item())
            self.entity_protos[cur] = row
            self.proto_cursor.fill_((cur + 1) % cap)
            if filled < cap:
                self.proto_filled.fill_(filled + 1)

    def entity_novelty_score(
        self, entities: torch.Tensor, entity_mask: torch.Tensor
    ) -> torch.Tensor:
        """Compute max feature distance from familiar entity bank per env (ignoring Noisy TV)."""
        bsz = entities.shape[0]
        filled = int(self.proto_filled.item())
        if filled == 0:
            return torch.zeros(bsz, device=entities.device, dtype=entities.dtype)

        sigs = self._entity_signature(entities)  # (B, M, D)
        protos = self.entity_protos[:filled]  # (P, D)
        sims = torch.einsum("bmd,pd->bmp", sigs, protos)  # (B, M, P)
        max_sim = sims.max(dim=-1).values  # (B, M)
        novelty = (1.0 - max_sim).clamp_min(0.0)

        noisy_t = int(EntityType.NOISY_TV)
        valid = entity_mask.bool() & (entities[..., noisy_t] < 0.5)
        # Weight closer objects more strongly while still flagging approaching traps inside vision.
        dist = torch.linalg.norm(entities[..., 6:8], dim=-1)
        prox_w = torch.clamp(1.2 - 0.6 * dist, min=0.25, max=1.0)
        scored = torch.where(valid, novelty * prox_w, torch.zeros_like(novelty))
        return scored.max(dim=-1).values

    def forward(
        self,
        latent: torch.Tensor,
        workspace_vec: torch.Tensor,
        candidate_act: torch.Tensor,
        entities: torch.Tensor | None = None,
        entity_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict expected error, calibrated hazard risk, epistemic uncertainty, and compute mode."""
        x = torch.cat([latent, workspace_vec, candidate_act], dim=-1)
        err_preds = torch.cat([F.softplus(h(x)) for h in self.err_heads], dim=-1)  # (B, E)
        risk_logits = torch.cat([h(x) for h in self.risk_heads], dim=-1)  # (B, E)
        risk_probs = torch.sigmoid(risk_logits)

        pred_err = err_preds.mean(dim=-1)
        pred_risk = risk_probs.mean(dim=-1)
        ens_unc = err_preds.std(dim=-1, unbiased=False) + 1.5 * risk_probs.std(dim=-1, unbiased=False)

        ent_nov = (
            self.entity_novelty_score(entities, entity_mask)
            if (entities is not None and entity_mask is not None)
            else torch.zeros_like(pred_err)
        )
        # Scale entity novelty cleanly into comparable epistemic units.
        total_unc = ens_unc + 2.5 * ent_nov

        pause_sim = (
            (total_unc > self.cfg.uncertainty_sim_threshold)
            | (pred_risk > self.cfg.risk_sim_threshold)
            | (pred_err > 0.025)
        )
        trap_alert = (total_unc > self.cfg.trap_uncertainty_threshold) | (pred_risk > 0.22)
        return {
            "pred_wm_error": pred_err,
            "pred_hazard_risk": pred_risk,
            "epistemic_uncertainty": total_unc,
            "entity_novelty": ent_nov,
            "pause_and_simulate": pause_sim,
            "trap_alert": trap_alert,
            "err_heads": err_preds,
            "risk_logits": risk_logits,
        }

    def compute_loss(
        self,
        latent: torch.Tensor,
        workspace_vec: torch.Tensor,
        action: torch.Tensor,
        target_wm_error: torch.Tensor,
        target_hazard: torch.Tensor,
    ) -> torch.Tensor:
        """Train bootstrap ensemble heads against real WM error & hazard outcomes."""
        x = torch.cat([latent.detach(), workspace_vec.detach(), action.detach()], dim=-1)
        bsz = x.shape[0]
        total_loss = torch.zeros((), device=x.device, dtype=x.dtype)
        err_tgt = target_wm_error.detach().clamp(0.0, 5.0)
        haz_tgt = target_hazard.detach().clamp(0.0, 1.0)

        for idx in range(self.cfg.num_ensemble):
            # Subsample 80% per head (bootstrap ensemble) to maintain calibrated disagreement.
            keep = torch.rand(bsz, device=x.device) < 0.82
            if not keep.any():
                keep = torch.ones(bsz, dtype=torch.bool, device=x.device)
            xk = x[keep]
            e_pred = F.softplus(self.err_heads[idx](xk)).squeeze(-1)
            r_logit = self.risk_heads[idx](xk).squeeze(-1)
            total_loss = total_loss + F.smooth_l1_loss(e_pred, err_tgt[keep])
            total_loss = total_loss + F.binary_cross_entropy_with_logits(r_logit, haz_tgt[keep])

        return total_loss / float(self.cfg.num_ensemble)


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across probability bins."""
    if probs.size == 0:
        return 0.0
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(targets, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.size)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(in_bin):
            conf = float(np.mean(p[in_bin]))
            acc = float(np.mean(y[in_bin]))
            ece += (float(np.sum(in_bin)) / n) * abs(acc - conf)
    return float(ece)


def compute_binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute ROC AUC cleanly using rank statistics (no sklearn dependency required)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Handle ties via average rank.
    sorted_s = s[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            avg_rank = 0.5 * ((i + 1) + j)
            ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))
