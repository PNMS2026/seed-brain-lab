"""Stage 5 Two-Level Temporal Hierarchy & Sleep Skill Compression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from seed_brain.world.physics2d import ENTITY_FEAT_DIM, SELF_STATE_DIM


@dataclass
class WinningTrajectorySegment:
    """Short wake trajectory segment saved for Sleep Skill Compression."""

    self_seq: np.ndarray  # (T, SELF_STATE_DIM)
    ent_seq: np.ndarray  # (T, M, ENTITY_FEAT_DIM)
    mask_seq: np.ndarray  # (T, M)
    act_seq: np.ndarray  # (T, action_dim)
    goal_sig: np.ndarray  # (8,) [type(6), radius/2, signal]
    is_null_goal: bool
    skill_id: int
    macro_return: float
    outcome_tag: str


@dataclass
class CompressedSkillCluster:
    """One distilled behavioral sub-skill discovered across winning wake trajectories."""

    cluster_id: int
    skill_slot: int
    goal_sig_centroid: np.ndarray  # (8,)
    mean_return: float
    sample_count: int
    distill_updates: int = 0


class SkillCompressionLibrary:
    """Stores winning multi-step trajectories and distills them into reusable sub-skills in sleep."""

    def __init__(
        self,
        num_skills: int = 5,
        max_segments: int = 256,
        min_cluster_sim: float = 0.88,
        seed: int = 42,
    ) -> None:
        self.num_skills = num_skills
        self.max_segments = max_segments
        self.min_cluster_sim = min_cluster_sim
        self.rng = np.random.default_rng(seed)

        self.segments: list[WinningTrajectorySegment] = []
        self.clusters: list[CompressedSkillCluster] = []
        self.total_distill_steps: int = 0
        self.skill_reuse_counts: list[int] = [0] * num_skills

    @staticmethod
    def extract_goal_sig(entities: np.ndarray) -> np.ndarray:
        """Extract normalized 8-dim role+appearance signature from an entity feature vector."""
        sig = np.zeros(8, dtype=np.float32)
        sig[:6] = entities[:6]
        sig[6:8] = entities[10:12]
        nrm = float(np.linalg.norm(sig))
        return sig / max(1e-6, nrm)

    def add_winning_segment(self, seg: WinningTrajectorySegment) -> None:
        """Store a successful wake macro-segment and assign/create a skill cluster prototype."""
        if seg.is_null_goal:
            return
        is_major = seg.outcome_tag in ("switch_open", "gate_cross", "vault_solve")
        if not is_major or seg.macro_return < 1.20:
            return
        if len(self.segments) >= self.max_segments:
            # Evict oldest lower-return segment while preserving top diverse solutions.
            worst_i = int(np.argmin([s.macro_return for s in self.segments[: self.max_segments // 2]]))
            self.segments.pop(worst_i)

        self.segments.append(seg)
        self._assign_cluster(seg)

    def _assign_cluster(self, seg: WinningTrajectorySegment) -> int:
        sig = seg.goal_sig
        best_idx = -1
        best_sim = -1.0
        for idx, cl in enumerate(self.clusters):
            sim = float(np.dot(cl.goal_sig_centroid, sig))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx >= 0 and best_sim >= self.min_cluster_sim:
            cl = self.clusters[best_idx]
            n = cl.sample_count + 1
            cl.mean_return = (cl.mean_return * cl.sample_count + seg.macro_return) / float(n)
            cl.sample_count = n
            updated = 0.90 * cl.goal_sig_centroid + 0.10 * sig
            cl.goal_sig_centroid = updated / max(1e-6, float(np.linalg.norm(updated)))
            seg.skill_id = cl.skill_slot
            return cl.skill_slot

        if len(self.clusters) < self.num_skills:
            slot = len(self.clusters)
            self.clusters.append(
                CompressedSkillCluster(
                    cluster_id=slot,
                    skill_slot=slot,
                    goal_sig_centroid=sig.copy(),
                    mean_return=float(seg.macro_return),
                    sample_count=1,
                )
            )
            seg.skill_id = slot
            return slot

        # If skill bank is full, let genuinely higher-value milestones supersede weaker clusters.
        worst_idx = int(np.argmin([c.mean_return for c in self.clusters]))
        if seg.macro_return > self.clusters[worst_idx].mean_return + 0.5:
            slot = self.clusters[worst_idx].skill_slot
            self.clusters[worst_idx] = CompressedSkillCluster(
                cluster_id=slot,
                skill_slot=slot,
                goal_sig_centroid=sig.copy(),
                mean_return=float(seg.macro_return),
                sample_count=1,
            )
            seg.skill_id = slot
            return slot

        cl = self.clusters[max(0, best_idx)]
        cl.sample_count += 1
        cl.mean_return = 0.9 * cl.mean_return + 0.1 * seg.macro_return
        seg.skill_id = cl.skill_slot
        return cl.skill_slot

    def sample_distill_batch(
        self, batch_size: int, device: torch.device
    ) -> dict[str, torch.Tensor] | None:
        """Sample individual (state, goal_sig, skill_id, winning_action) steps for sleep BC."""
        if len(self.segments) < 8:
            return None

        weights = np.array([max(0.1, s.macro_return + 0.5) for s in self.segments], dtype=np.float64)
        probs = weights / weights.sum()

        seg_choices = self.rng.choice(len(self.segments), size=batch_size, replace=True, p=probs)
        self_l, ent_l, mask_l, act_l, gsig_l, null_l, sk_l = [], [], [], [], [], [], []
        for s_idx in seg_choices:
            seg = self.segments[int(s_idx)]
            t_idx = int(self.rng.integers(0, len(seg.self_seq)))
            self_l.append(seg.self_seq[t_idx])
            ent_l.append(seg.ent_seq[t_idx])
            mask_l.append(seg.mask_seq[t_idx])
            act_l.append(seg.act_seq[t_idx])
            gsig_l.append(seg.goal_sig)
            null_l.append(seg.is_null_goal)
            sk_l.append(seg.skill_id)

        return {
            "self_s": torch.from_numpy(np.stack(self_l)).to(device),
            "ent": torch.from_numpy(np.stack(ent_l)).to(device),
            "mask": torch.from_numpy(np.stack(mask_l)).to(device),
            "act": torch.from_numpy(np.stack(act_l)).to(device),
            "goal_sig": torch.from_numpy(np.stack(gsig_l)).to(device),
            "is_null": torch.tensor(null_l, dtype=torch.bool, device=device),
            "skill_id": torch.tensor(sk_l, dtype=torch.long, device=device),
        }

    def record_sleep_distill(self, skill_ids: torch.Tensor) -> None:
        self.total_distill_steps += 1
        if not self.clusters:
            return
        unique_ids = set(int(x) for x in skill_ids.detach().cpu().tolist())
        for cl in self.clusters:
            if cl.skill_slot in unique_ids:
                cl.distill_updates += 1

    def record_skill_execution(self, skill_ids: torch.Tensor) -> None:
        distilled_slots = {cl.skill_slot for cl in self.clusters if cl.distill_updates > 0}
        for s_id in skill_ids.detach().cpu().tolist():
            idx = int(s_id)
            if 0 <= idx < self.num_skills and idx in distilled_slots:
                self.skill_reuse_counts[idx] += 1

    def summary(self) -> dict[str, Any]:
        distilled = [cl for cl in self.clusters if cl.distill_updates > 0]
        return {
            "stored_winning_segments": len(self.segments),
            "discovered_clusters": len(self.clusters),
            "distilled_skills": len(distilled),
            "total_distill_steps": self.total_distill_steps,
            "total_compressed_skill_reuses": int(sum(self.skill_reuse_counts)),
            "skill_reuse_counts": list(self.skill_reuse_counts),
        }

    def export_state(self) -> dict[str, Any]:
        return {
            "num_skills": self.num_skills,
            "total_distill_steps": self.total_distill_steps,
            "skill_reuse_counts": list(self.skill_reuse_counts),
            "clusters": [
                {
                    "cluster_id": cl.cluster_id,
                    "skill_slot": cl.skill_slot,
                    "goal_sig_centroid": cl.goal_sig_centroid.tolist(),
                    "mean_return": cl.mean_return,
                    "sample_count": cl.sample_count,
                    "distill_updates": cl.distill_updates,
                }
                for cl in self.clusters
            ],
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        self.total_distill_steps = int(state.get("total_distill_steps", 0))
        self.skill_reuse_counts = list(state.get("skill_reuse_counts", [0] * self.num_skills))
        self.clusters = [
            CompressedSkillCluster(
                cluster_id=int(c["cluster_id"]),
                skill_slot=int(c["skill_slot"]),
                goal_sig_centroid=np.array(c["goal_sig_centroid"], dtype=np.float32),
                mean_return=float(c["mean_return"]),
                sample_count=int(c["sample_count"]),
                distill_updates=int(c["distill_updates"]),
            )
            for c in state.get("clusters", [])
        ]


class HierarchicalManager(nn.Module):
    """High-level slow-timescale planner selecting entity subgoals and distilled sub-skills."""

    def __init__(
        self,
        latent_dim: int,
        self_dim: int = SELF_STATE_DIM,
        entity_dim: int = ENTITY_FEAT_DIM,
        num_skills: int = 5,
        goal_dim: int = 64,
        macro_horizon: int = 6,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.self_dim = self_dim
        self.entity_dim = entity_dim
        self.num_skills = num_skills
        self.goal_dim = goal_dim
        self.macro_horizon = macro_horizon

        # Equal self-state (including 2nd-order interior features) vs latent bandwidth for phase transitions.
        self_feat_dim = self_dim * 2
        self.ctx_lat_proj = nn.Linear(latent_dim, 64)
        self.ctx_self_proj = nn.Linear(self_feat_dim, 64)
        self.ctx_net = nn.Sequential(
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        # Multi-mode Query-Key gating lets Manager switch attention priorities cleanly across phases.
        self.num_query_modes = 4
        self.mode_gate_ctx = nn.Linear(128, self.num_query_modes)
        nn.init.normal_(self.mode_gate_ctx.weight, std=0.025)
        nn.init.zeros_(self.mode_gate_ctx.bias)
        self.mode_gate_self = nn.Linear(self_feat_dim, self.num_query_modes, bias=False)
        nn.init.normal_(self.mode_gate_self.weight, std=0.45)
        self.slot_ctx_proj = nn.Linear(128, self.num_query_modes * 64)
        self.self_query_mod = nn.Linear(self_feat_dim, self.num_query_modes * 64)
        self.slot_ent_proj = nn.Sequential(
            nn.Linear(entity_dim, 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )
        self.slot_scorer = nn.Sequential(
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, self.num_query_modes),
        )
        self.null_slot_logit = nn.Parameter(torch.full((1,), -3.0))

        self.skill_head = nn.Linear(128, num_skills)
        self.macro_critic = nn.Linear(128, 1)

        self.skill_embed = nn.Embedding(num_skills, 16)
        nn.init.normal_(self.skill_embed.weight, std=0.25)
        enc_dim = max(1, goal_dim - 2)
        self.goal_skip = nn.Linear(entity_dim, enc_dim)
        self.goal_encoder = nn.Sequential(
            nn.Linear(entity_dim + 16, 64),
            nn.GELU(),
            nn.Linear(64, enc_dim),
        )

    def manager_policy_parameters(self) -> list[nn.Parameter]:
        """Parameters trained by high-level SMDP Manager PPO & Sleep skill prior."""
        return (
            list(self.ctx_lat_proj.parameters())
            + list(self.ctx_self_proj.parameters())
            + list(self.ctx_net.parameters())
            + list(self.mode_gate_ctx.parameters())
            + list(self.mode_gate_self.parameters())
            + list(self.slot_ctx_proj.parameters())
            + list(self.self_query_mod.parameters())
            + list(self.slot_ent_proj.parameters())
            + list(self.slot_scorer.parameters())
            + [self.null_slot_logit]
            + list(self.skill_head.parameters())
            + list(self.macro_critic.parameters())
        )

    @staticmethod
    def _encode_self(self_state: torch.Tensor) -> torch.Tensor:
        """Expand self_state with 2nd-order interior bump features for non-monotone state routing."""
        return torch.cat([self_state, 4.0 * self_state * (1.0 - self_state)], dim=-1)

    def compute_ctx(self, latent: torch.Tensor, self_state: torch.Tensor) -> torch.Tensor:
        """Fuse balanced perceptual latent and homeostatic/puzzle self_state."""
        s_feat = self._encode_self(self_state)
        h = torch.cat([F.gelu(self.ctx_lat_proj(latent)), F.gelu(self.ctx_self_proj(s_feat))], dim=-1)
        return self.ctx_net(h)

    def _score_slots(
        self,
        ctx: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        self_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = entities.shape[0]
        s_feat = self._encode_self(self_state) if self_state is not None else None
        q_raw = self.slot_ctx_proj(ctx)
        if s_feat is not None:
            q_raw = q_raw + self.self_query_mod(s_feat)
        q_heads = torch.tanh(q_raw).view(bsz, self.num_query_modes, 64)  # (B, H, 64)
        k = torch.tanh(self.slot_ent_proj(entities))  # (B, M, 64)
        interact = q_heads.unsqueeze(2) * k.unsqueeze(1)  # (B, H, M, 64)
        mlp_scores = torch.diagonal(self.slot_scorer(interact), dim1=1, dim2=3).permute(0, 2, 1)
        per_mode_logits = (interact.sum(dim=-1) * 0.25) + mlp_scores

        gate_logits = self.mode_gate_ctx(ctx)
        if s_feat is not None:
            gate_logits = gate_logits + self.mode_gate_self(s_feat)
        mode_w = torch.softmax(gate_logits, dim=-1).unsqueeze(-1)  # (B, H, 1)
        slot_logits = (mode_w * per_mode_logits).sum(dim=1)

        slot_logits = slot_logits.masked_fill(~entity_mask.bool(), -1e9)
        has_entities = entity_mask.bool().any(dim=-1, keepdim=True)
        clamped_null = self.null_slot_logit.clamp(max=-2.5).view(1, 1).expand(bsz, 1)
        null_logit = torch.where(has_entities, clamped_null, torch.zeros_like(clamped_null))
        return torch.cat([slot_logits, null_logit], dim=-1)

    @staticmethod
    def entity_appearance_sig(entities: torch.Tensor) -> torch.Tensor:
        """Compute normalized 8-dim role+appearance key (type one-hot, radius, signal)."""
        sig = torch.cat([entities[..., :6], entities[..., 10:12]], dim=-1)
        return F.normalize(sig, dim=-1)

    @staticmethod
    def _build_slot_dist(
        all_slot_logits: torch.Tensor,
        entity_mask: torch.Tensor,
        inv_temp: float = 1.0,
        explore_eps: float = 0.0,
    ) -> Categorical:
        """Build slot categorical distribution with optional uniform exploratory floor."""
        if explore_eps <= 0.0:
            return Categorical(logits=all_slot_logits * inv_temp)
        probs = torch.softmax(all_slot_logits * inv_temp, dim=-1)
        valid_ent = entity_mask.bool()
        valid_cnt = valid_ent.sum(dim=-1, keepdim=True).float()
        uniform_ent = valid_ent.float() / valid_cnt.clamp_min(1.0)
        has_any = (valid_cnt > 0).float()
        uniform_all = torch.cat([uniform_ent * has_any, 1.0 - has_any], dim=-1)
        mixed = (1.0 - explore_eps) * probs + explore_eps * uniform_all
        return Categorical(probs=mixed.clamp_min(1e-8))

    def select_macro_option(
        self,
        latent: torch.Tensor,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        deterministic: bool = False,
        temperature: float = 1.0,
        explore_eps: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Choose target object signature, skill ID, and macro log-prob/value for next K steps."""
        bsz, max_m, _ = entities.shape
        ctx = self.compute_ctx(latent, self_state)
        all_slot_logits = self._score_slots(ctx, entities, entity_mask, self_state=self_state)

        skill_logits = self.skill_head(ctx)
        macro_val = self.macro_critic(ctx).squeeze(-1)

        inv_t = 1.0 / max(0.05, float(temperature))
        slot_dist = self._build_slot_dist(all_slot_logits, entity_mask, inv_temp=inv_t, explore_eps=explore_eps)
        skill_dist = Categorical(logits=skill_logits * inv_t)

        if deterministic:
            slot_choice = all_slot_logits.argmax(dim=-1)
            skill_choice = skill_logits.argmax(dim=-1)
        else:
            slot_choice = slot_dist.sample()
            skill_choice = skill_dist.sample()

        macro_lp = slot_dist.log_prob(slot_choice) + skill_dist.log_prob(skill_choice)
        macro_ent = slot_dist.entropy() + skill_dist.entropy()

        # Extract permutation-invariant appearance key so inner K steps track the same object role.
        is_null = slot_choice >= max_m
        safe_slot = slot_choice.clamp(max=max_m - 1)
        b_idx = torch.arange(bsz, device=entities.device)
        chosen_ent = entities[b_idx, safe_slot]
        chosen_ent = torch.where(is_null.unsqueeze(-1), torch.zeros_like(chosen_ent), chosen_ent)

        sigs = self.entity_appearance_sig(chosen_ent)
        pos_hint = chosen_ent[:, 6:8]

        return {
            "slot_choice": slot_choice,
            "skill_choice": skill_choice,
            "goal_sig": sigs,
            "goal_pos_hint": pos_hint,
            "is_null": is_null,
            "macro_log_prob": macro_lp,
            "macro_entropy": macro_ent,
            "macro_value": macro_val,
            "skill_logits": skill_logits,
        }

    def evaluate_macro_options(
        self,
        latent: torch.Tensor,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        slot_choice: torch.Tensor,
        skill_choice: torch.Tensor,
        explore_eps: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate macro policy log_prob, entropy, value, and skill logits for PPO/Sleep."""
        ctx = self.compute_ctx(latent, self_state)
        all_slot_logits = self._score_slots(ctx, entities, entity_mask, self_state=self_state)

        skill_logits = self.skill_head(ctx)
        macro_val = self.macro_critic(ctx).squeeze(-1)

        slot_dist = self._build_slot_dist(all_slot_logits, entity_mask, inv_temp=1.0, explore_eps=explore_eps)
        skill_dist = Categorical(logits=skill_logits)
        log_prob = slot_dist.log_prob(slot_choice) + skill_dist.log_prob(skill_choice)
        entropy = slot_dist.entropy() + skill_dist.entropy()
        return log_prob, entropy, macro_val, skill_logits

    def resolve_goal_context(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        goal_sig: torch.Tensor,
        goal_pos_hint: torch.Tensor | None,
        is_null: torch.Tensor,
        skill_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Track attended entity role cleanly across inner steps and build goal_ctx."""
        bsz, max_m, _ = entities.shape
        ent_sigs = self.entity_appearance_sig(entities)  # (B, M, 8)
        sim = (ent_sigs * goal_sig.unsqueeze(1)).sum(dim=-1)  # (B, M)
        if goal_pos_hint is not None:
            pos_dist = torch.linalg.norm(entities[..., 6:8] - goal_pos_hint.unsqueeze(1), dim=-1)
            sim = sim - 0.15 * pos_dist
        sim = sim.masked_fill(~entity_mask.bool(), -1e9)
        best_slot = sim.argmax(dim=-1)
        best_sim = sim.gather(1, best_slot.unsqueeze(1)).squeeze(1)

        b_idx = torch.arange(bsz, device=entities.device)
        matched_ent = entities[b_idx, best_slot]
        valid_match = (~is_null) & entity_mask.any(dim=-1) & (best_sim > 0.55)
        resolved_ent = torch.where(valid_match.unsqueeze(-1), matched_ent, torch.zeros_like(matched_ent))
        new_pos_hint = torch.where(
            valid_match.unsqueeze(-1),
            resolved_ent[:, 6:8],
            goal_pos_hint if goal_pos_hint is not None else torch.zeros(bsz, 2, device=entities.device),
        )

        sk_emb = self.skill_embed(skill_id)
        rel = resolved_ent[:, 6:8]
        goal_dir = rel / torch.sqrt((rel * rel).sum(dim=-1, keepdim=True) + 0.01)
        encoded = self.goal_encoder(torch.cat([resolved_ent, sk_emb], dim=-1)) + self.goal_skip(resolved_ent)
        goal_ctx = torch.cat([goal_dir, encoded], dim=-1)
        return goal_ctx, new_pos_hint
