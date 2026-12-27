"""Learning-Progress Curiosity & active entity-cluster novelty tracking (anti-Noisy-TV)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from seed_brain.world.physics2d import ENTITY_FEAT_DIM, NUM_ENTITY_TYPES, SELF_STATE_DIM


class EntityForwardPredictor(nn.Module):
    """Predicts next relative entity state (dx, dy, vx, vy, radius, signal) per visible slot."""

    def __init__(
        self,
        entity_dim: int = ENTITY_FEAT_DIM,
        self_dim: int = SELF_STATE_DIM,
        action_dim: int = 2,
        hidden_dim: int = 96,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(entity_dim + self_dim + action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 6),  # next (dx, dy, vx, vy, radius, signal)
        )

    def forward(
        self, entities: torch.Tensor, self_state: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        """Predict next continuous features for all entity slots via residual delta: (B, M, 6)."""
        bsz, m_slots, _ = entities.shape
        curr_cont = entities[:, :, NUM_ENTITY_TYPES:]
        s_exp = self_state.unsqueeze(1).expand(bsz, m_slots, -1)
        a_exp = action.unsqueeze(1).expand(bsz, m_slots, -1)
        delta = self.net(torch.cat([entities, s_exp, a_exp], dim=-1))
        return curr_cont + delta


def match_next_entities_and_errors(
    pred_cont: torch.Tensor,
    entities: torch.Tensor,
    mask: torch.Tensor,
    next_entities: torch.Tensor,
    next_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match each predicted entity slot to the nearest same-type entity in next_entities.

    Returns:
        per_slot_err: (B, M) MSE prediction error for matched slots.
        matched_target: (B, M, 6) matched next continuous features.
        matched_valid: (B, M) bool mask of valid matched pairs.
    """
    bsz, m_slots, _ = entities.shape
    curr_types = entities[:, :, :NUM_ENTITY_TYPES]
    next_types = next_entities[:, :, :NUM_ENTITY_TYPES]
    next_cont = next_entities[:, :, NUM_ENTITY_TYPES:]  # (B, M, 6)

    # Type match matrix (B, M, M): 1 if same visual category else 0
    same_type = torch.bmm(curr_types, next_types.transpose(1, 2)) > 0.5
    valid_pair = same_type & mask.unsqueeze(2) & next_mask.unsqueeze(1)

    # Distance between predicted next position and candidate next positions
    pred_xy = pred_cont[:, :, :2].unsqueeze(2)  # (B, M, 1, 2)
    next_xy = next_cont[:, :, :2].unsqueeze(1)  # (B, 1, M, 2)
    dist_sq = (pred_xy - next_xy).pow(2).sum(dim=-1)  # (B, M, M)
    dist_sq = dist_sq.masked_fill(~valid_pair, 1e6)

    best_dist, best_j = dist_sq.min(dim=-1)  # (B, M)
    has_match = valid_pair.any(dim=-1) & (best_dist < 0.35)

    gather_idx = best_j.unsqueeze(-1).expand(bsz, m_slots, 6)
    matched_target = torch.gather(next_cont, dim=1, index=gather_idx)
    # Focus error on kinematics + dynamic signal (skip static radius index 4).
    diff = pred_cont - matched_target
    weighted_sq = (
        diff[:, :, 0].pow(2)
        + diff[:, :, 1].pow(2)
        + 4.0 * diff[:, :, 2].pow(2)
        + 4.0 * diff[:, :, 3].pow(2)
        + 2.0 * diff[:, :, 5].pow(2)
    ) / 12.0
    per_slot_err = weighted_sq * has_match.float()
    return per_slot_err, matched_target, has_match


class LearningProgressCuriosity:
    """Online prototype clustering + fast/slow error EMAs to measure genuine learning progress.

    Pure random noise ('Noisy TV') has constant high variance and flat error -> LP ~ 0.
    Learnable physics ('BLOCK') drops prediction error over interactions -> LP > 0.
    """

    def __init__(
        self,
        num_clusters: int = 16,
        alpha_fast: float = 0.08,
        alpha_slow: float = 0.015,
        alpha_std: float = 0.04,
        noise_floor_coef: float = 0.85,
        seed: int = 42,
    ) -> None:
        self.num_clusters = num_clusters
        self.alpha_fast = alpha_fast
        self.alpha_slow = alpha_slow
        self.alpha_std = alpha_std
        self.noise_floor_coef = noise_floor_coef

        # Prototype vectors operate over observable static+kinematic signature:
        # [one_hot_type(6), radius(1), signal_abs(1)] -> dim 8.
        self.proto_dim = NUM_ENTITY_TYPES + 2
        rng = np.random.default_rng(seed)
        raw = rng.normal(0.0, 1.0, size=(num_clusters, self.proto_dim)).astype(np.float32)
        self.prototypes = raw / np.maximum(1e-6, np.linalg.norm(raw, axis=1, keepdims=True))
        self.fast_err = np.zeros(num_clusters, dtype=np.float32)
        self.slow_err = np.zeros(num_clusters, dtype=np.float32)
        self.err_var = np.zeros(num_clusters, dtype=np.float32)
        self.counts = np.zeros(num_clusters, dtype=np.int64)
        self.initialized = np.zeros(num_clusters, dtype=bool)

    @staticmethod
    def _signatures(entities_np: np.ndarray) -> np.ndarray:
        """Extract normalized perceptual signatures from entity vectors: (..., 8)."""
        types = entities_np[..., :NUM_ENTITY_TYPES]
        radius = entities_np[..., NUM_ENTITY_TYPES + 4 : NUM_ENTITY_TYPES + 5]
        sig_abs = np.abs(entities_np[..., NUM_ENTITY_TYPES + 5 : NUM_ENTITY_TYPES + 6])
        sig = np.concatenate([types, radius, sig_abs], axis=-1)
        norms = np.maximum(1e-6, np.linalg.norm(sig, axis=-1, keepdims=True))
        return sig / norms

    def _assign_clusters(self, sigs: np.ndarray) -> np.ndarray:
        """Assign flattened (N, proto_dim) signatures to nearest prototype cluster."""
        sims = sigs @ self.prototypes.T
        return np.argmax(sims, axis=-1)

    def compute_cluster_lp(self) -> np.ndarray:
        """Return per-cluster learning progress (slow_err - fast_err - noise_floor)."""
        err_std = np.sqrt(np.maximum(0.0, self.err_var))
        raw_lp = (self.slow_err - self.fast_err) - self.noise_floor_coef * err_std
        # New clusters only report LP once they have enough samples for a baseline.
        mature = self.counts >= 8
        return np.where(mature, np.maximum(0.0, raw_lp), 0.02 * self.initialized.astype(np.float32))

    def step_and_score(
        self,
        entities_np: np.ndarray,
        mask_np: np.ndarray,
        per_slot_err_np: np.ndarray,
        valid_match_np: np.ndarray,
        near_radius_norm: float = 0.24,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Update cluster error trackers on close interactions and return per-env curiosity."""
        bsz, m_slots, _ = entities_np.shape
        sigs = self._signatures(entities_np)  # (B, M, 8)
        flat_sigs = sigs.reshape(-1, self.proto_dim)
        flat_clusters = self._assign_clusters(flat_sigs).reshape(bsz, m_slots)

        rel_xy = entities_np[:, :, NUM_ENTITY_TYPES : NUM_ENTITY_TYPES + 2]
        dists = np.linalg.norm(rel_xy, axis=-1)
        close_mask = mask_np & (dists <= near_radius_norm)

        # 1) Score current step BEFORE updating EMAs using current cluster LP + close proximity.
        cluster_lp = self.compute_cluster_lp()
        env_lp = np.zeros(bsz, dtype=np.float32)

        type_lp_sum = np.zeros(NUM_ENTITY_TYPES, dtype=np.float64)
        type_counts = np.zeros(NUM_ENTITY_TYPES, dtype=np.int64)

        for b in range(bsz):
            best_b = 0.0
            for m in range(m_slots):
                if not close_mask[b, m]:
                    continue
                c = int(flat_clusters[b, m])
                lp_val = float(cluster_lp[c])
                prox = max(0.0, 1.0 - float(dists[b, m]) / max(1e-6, near_radius_norm))
                score = lp_val * (0.4 + 0.6 * prox)
                if score > best_b:
                    best_b = score
                t_idx = int(np.argmax(entities_np[b, m, :NUM_ENTITY_TYPES]))
                type_lp_sum[t_idx] += lp_val
                type_counts[t_idx] += 1
            env_lp[b] = best_b

        # 2) Update prototype centers and error EMAs ONLY during active close interactions
        #    so passive far-away observations don't prematurely flatten block error.
        active_update_mask = valid_match_np & close_mask
        for b in range(bsz):
            for m in range(m_slots):
                if not active_update_mask[b, m]:
                    continue
                c = int(flat_clusters[b, m])
                err = float(per_slot_err_np[b, m])
                sig = sigs[b, m]

                if not self.initialized[c]:
                    self.prototypes[c] = sig
                    self.fast_err[c] = err
                    self.slow_err[c] = err
                    self.err_var[c] = 0.0
                    self.initialized[c] = True
                else:
                    # Gently pull prototype toward assigned entity signature.
                    updated_proto = 0.96 * self.prototypes[c] + 0.04 * sig
                    self.prototypes[c] = updated_proto / max(1e-6, float(np.linalg.norm(updated_proto)))

                    diff_slow = err - self.slow_err[c]
                    self.fast_err[c] = (1.0 - self.alpha_fast) * self.fast_err[c] + self.alpha_fast * err
                    self.slow_err[c] = (1.0 - self.alpha_slow) * self.slow_err[c] + self.alpha_slow * err
                    self.err_var[c] = (1.0 - self.alpha_std) * self.err_var[c] + self.alpha_std * (
                        diff_slow * diff_slow
                    )
                self.counts[c] += 1

        telemetry = {
            f"lp_type_{t}": float(type_lp_sum[t] / max(1, type_counts[t]))
            for t in range(1, NUM_ENTITY_TYPES)
        }
        return env_lp, telemetry

    def export_state(self) -> dict[str, Any]:
        """Serialize cluster trackers for BrainSnapshot."""
        return {
            "prototypes": self.prototypes.tolist(),
            "fast_err": self.fast_err.tolist(),
            "slow_err": self.slow_err.tolist(),
            "err_var": self.err_var.tolist(),
            "counts": self.counts.tolist(),
            "initialized": self.initialized.tolist(),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore cluster trackers from BrainSnapshot."""
        if not state:
            return
        self.prototypes = np.array(state["prototypes"], dtype=np.float32)
        self.fast_err = np.array(state["fast_err"], dtype=np.float32)
        self.slow_err = np.array(state["slow_err"], dtype=np.float32)
        self.err_var = np.array(state["err_var"], dtype=np.float32)
        self.counts = np.array(state["counts"], dtype=np.int64)
        self.initialized = np.array(state["initialized"], dtype=bool)
