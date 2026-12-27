"""Two-speed episodic memory: fast surprise buffer + unsupervised perceptual-bucket reservoirs."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
import torch

from seed_brain.world.physics2d import ENTITY_FEAT_DIM, NUM_ENTITY_TYPES


class EpisodicMemorySystem:
    """Complementary Learning Systems memory preventing catastrophic forgetting across regimes.

    - Fast buffer (Hippocampus): holds the most recent high-surprise transitions.
    - Perceptual-bucket reservoir (Cortex consolidation pool): clusters experiences purely
      from observable sensory context (no task IDs) so novel regimes never evict older
      regimes, while quality-aware replacement favors competent trajectories over early noise.
    """

    def __init__(
        self,
        fast_capacity: int = 2048,
        reservoir_capacity: int = 8192,
        num_buckets: int = 12,
        seed: int = 42,
    ) -> None:
        self.fast_capacity = fast_capacity
        self.reservoir_capacity = reservoir_capacity
        self.num_buckets = num_buckets
        self.bucket_capacity = max(8, reservoir_capacity // num_buckets)
        self.rng = np.random.default_rng(seed)

        # Signature vector: [0.35*mean_types(6), anchor(1), 2*mean_sig(1), 2*|mean_sig|(1)] = 9 dims.
        self.sig_dim = NUM_ENTITY_TYPES + 3
        self.fast_buffer: deque[dict[str, Any]] = deque(maxlen=fast_capacity)
        self.buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_buckets)]
        self.bucket_centroids: np.ndarray | None = None
        self.bucket_initialized = np.zeros(num_buckets, dtype=bool)
        self.bucket_seen = np.zeros(num_buckets, dtype=np.int64)
        self.total_seen: int = 0

    @staticmethod
    def _context_signature(ent: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Compute normalized observable context vector (zero task labels)."""
        valid = ent[mask] if np.any(mask) else ent[:1]
        mean_types = 0.20 * valid[:, :NUM_ENTITY_TYPES].mean(axis=0)
        # Never let random Noisy-TV signal splits pollute perceptual regime buckets.
        non_noisy = valid[valid[:, 5] < 0.5]
        mean_sig = float(non_noisy[:, NUM_ENTITY_TYPES + 5].mean()) if len(non_noisy) > 0 else 0.0
        sig = np.concatenate([mean_types, [1.0, 2.0 * mean_sig, 2.0 * abs(mean_sig)]]).astype(
            np.float32
        )
        norm = max(1e-6, float(np.linalg.norm(sig)))
        return sig / norm

    def _rebalance_buckets(self) -> int:
        """Divide total reservoir capacity evenly across all currently active perceptual buckets."""
        num_active = max(1, int(self.bucket_initialized.sum()))
        per_bucket = max(8, self.reservoir_capacity // num_active)
        for idx in range(self.num_buckets):
            b = self.buckets[idx]
            if len(b) > per_bucket:
                # Keep the highest-scoring (most competent) trajectories when shrinking a bucket.
                b.sort(
                    key=lambda item: float(item.get("ret", 0.0))
                    + 0.5 * float(item.get("policy_weight", 0.0)),
                    reverse=True,
                )
                self.buckets[idx] = b[:per_bucket]
        return per_bucket

    def _assign_bucket(self, sig: np.ndarray) -> int:
        """Assign signature to an existing close prototype bucket or claim an unused slot."""
        if self.bucket_centroids is None:
            self.bucket_centroids = np.zeros((self.num_buckets, self.sig_dim), dtype=np.float32)

        active = np.where(self.bucket_initialized)[0]
        if active.size > 0:
            sims = self.bucket_centroids[active] @ sig
            best_pos = int(np.argmax(sims))
            best_sim = float(sims[best_pos])
            best_idx = int(active[best_pos])
            if best_sim >= 0.85 or active.size == self.num_buckets:
                updated = 0.97 * self.bucket_centroids[best_idx] + 0.03 * sig
                self.bucket_centroids[best_idx] = updated / max(
                    1e-6, float(np.linalg.norm(updated))
                )
                return best_idx

        free = np.where(~self.bucket_initialized)[0]
        new_idx = int(free[0])
        self.bucket_centroids[new_idx] = sig
        self.bucket_initialized[new_idx] = True
        self._rebalance_buckets()
        return new_idx

    def add_batch(self, entries: list[dict[str, Any]], fast_keep_fraction: float = 0.25) -> None:
        """Ingest transitions into fast surprise buffer and balanced perceptual buckets."""
        if not entries:
            return

        # 1) Fast buffer keeps top surprise transitions from current wake batch.
        surprises = np.array([float(e.get("surprise", 0.0)) for e in entries], dtype=np.float32)
        keep_k = max(1, int(len(entries) * fast_keep_fraction))
        top_idx = np.argsort(surprises)[-keep_k:]
        for idx in top_idx:
            self.fast_buffer.append(entries[int(idx)])

        # 2) Store into unsupervised perceptual buckets dynamically balanced across active clusters.
        for item in entries:
            self.total_seen += 1
            sig = self._context_signature(item["ent"], item["mask"])
            b_idx = self._assign_bucket(sig)
            bucket = self.buckets[b_idx]
            self.bucket_seen[b_idx] += 1
            per_bucket = max(8, self.reservoir_capacity // max(1, int(self.bucket_initialized.sum())))

            if len(bucket) < per_bucket:
                bucket.append(item)
            else:
                slot = int(self.rng.integers(0, len(bucket)))
                existing = bucket[slot]
                new_score = float(item.get("ret", 0.0)) + 0.5 * float(item.get("policy_weight", 0.0))
                old_score = float(existing.get("ret", 0.0)) + 0.5 * float(
                    existing.get("policy_weight", 0.0)
                )
                if new_score >= old_score or self.rng.random() < 0.20:
                    bucket[slot] = item

    @property
    def reservoir(self) -> list[dict[str, Any]]:
        """Flat view of all bucketed long-term memories (for inspection/tests)."""
        return [item for b in self.buckets for item in b]

    def __len__(self) -> int:
        return len(self.fast_buffer) + sum(len(b) for b in self.buckets)

    def _nearest_bucket_idx(self, sig: np.ndarray) -> int:
        """Read-only lookup of closest initialized perceptual bucket."""
        if self.bucket_centroids is None:
            return 0
        active = np.where(self.bucket_initialized)[0]
        if active.size == 0:
            return 0
        sims = self.bucket_centroids[active] @ sig
        return int(active[int(np.argmax(sims))])

    def dominant_bucket_ids(
        self, ent_batch: np.ndarray, mask_batch: np.ndarray, min_share: float = 0.05
    ) -> set[int]:
        """Return bucket IDs accounting for >= min_share of the current wake batch."""
        if not np.any(self.bucket_initialized):
            return set()
        n = min(len(ent_batch), 256)
        counts: dict[int, int] = {}
        for i in range(n):
            b_id = self._nearest_bucket_idx(self._context_signature(ent_batch[i], mask_batch[i]))
            counts[b_id] = counts.get(b_id, 0) + 1
        return {b_id for b_id, c in counts.items() if (c / max(1, n)) >= min_share}

    @staticmethod
    def _pack_batch(picked: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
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
            "haz": torch.tensor([p["haz"] for p in picked], dtype=torch.float32, device=device),
            "lp": torch.tensor([p["lp"] for p in picked], dtype=torch.float32, device=device),
            "actor_mean": torch.from_numpy(np.stack([p["actor_mean"] for p in picked])).to(device),
            "actor_log_std": torch.from_numpy(np.stack([p["actor_log_std"] for p in picked])).to(
                device
            ),
            "policy_weight": torch.tensor(
                [p.get("policy_weight", 1.0) for p in picked], dtype=torch.float32, device=device
            ),
        }

    def sample_other_buckets(
        self,
        excluded_bucket_ids: set[int],
        batch_size: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor] | None:
        """Sample uniformly across all non-current perceptual buckets (prevents self-anchoring)."""
        other_buckets = [
            self.buckets[idx]
            for idx in range(self.num_buckets)
            if idx not in excluded_bucket_ids and len(self.buckets[idx]) > 0
        ]
        if not other_buckets:
            return None
        picked: list[dict[str, Any]] = []
        bucket_choices = self.rng.integers(0, len(other_buckets), size=batch_size)
        for b_i in bucket_choices:
            b = other_buckets[int(b_i)]
            picked.append(b[int(self.rng.integers(0, len(b)))])
        return self._pack_batch(picked, device)

    def sample_interleaved(
        self, batch_size: int, device: torch.device, reservoir_fraction: float = 0.85
    ) -> dict[str, torch.Tensor] | None:
        """Sample equally across active perceptual buckets + recent fast surprises."""
        non_empty_buckets = [b for b in self.buckets if len(b) > 0]
        if not non_empty_buckets and not self.fast_buffer:
            return None

        n_res = int(round(batch_size * reservoir_fraction)) if non_empty_buckets else 0
        n_fast = batch_size - n_res if self.fast_buffer else 0
        if n_res == 0:
            n_fast = batch_size
        elif n_fast == 0:
            n_res = batch_size

        picked: list[dict[str, Any]] = []
        if n_res > 0 and non_empty_buckets:
            bucket_choices = self.rng.integers(0, len(non_empty_buckets), size=n_res)
            for b_i in bucket_choices:
                b = non_empty_buckets[int(b_i)]
                picked.append(b[int(self.rng.integers(0, len(b)))])

        if n_fast > 0 and self.fast_buffer:
            f_idx = self.rng.integers(0, len(self.fast_buffer), size=n_fast)
            fast_list = list(self.fast_buffer)
            picked.extend(fast_list[int(i)] for i in f_idx)

        return self._pack_batch(picked, device)

    def export_state(self) -> dict[str, Any]:
        """Serialize perceptual buckets, centroids, and fast buffer for BrainSnapshot."""
        return {
            "fast_buffer": list(self.fast_buffer),
            "buckets": self.buckets,
            "bucket_centroids": (
                self.bucket_centroids.tolist() if self.bucket_centroids is not None else None
            ),
            "bucket_initialized": self.bucket_initialized.tolist(),
            "bucket_seen": self.bucket_seen.tolist(),
            "total_seen": self.total_seen,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore perceptual buckets and fast buffer from BrainSnapshot."""
        if not state:
            return
        self.fast_buffer = deque(state.get("fast_buffer", []), maxlen=self.fast_capacity)
        centroids = state.get("bucket_centroids")
        self.bucket_centroids = (
            np.array(centroids, dtype=np.float32) if centroids is not None else None
        )
        if "bucket_initialized" in state:
            self.bucket_initialized = np.array(state["bucket_initialized"], dtype=bool)
        if "bucket_seen" in state:
            self.bucket_seen = np.array(state["bucket_seen"], dtype=np.int64)
        self.total_seen = int(state.get("total_seen", 0))

        per_bucket = max(8, self.reservoir_capacity // max(1, int(self.bucket_initialized.sum())))
        loaded_buckets = state.get("buckets")
        if loaded_buckets is not None:
            self.buckets = [list(b)[:per_bucket] for b in loaded_buckets[: self.num_buckets]]
            while len(self.buckets) < self.num_buckets:
                self.buckets.append([])
