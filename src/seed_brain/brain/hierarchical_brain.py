"""Stage 5 Brain: 2-Level Hierarchy + Sleep Skill Compression + Global Workspace + Self-Model."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.distributions import Normal

from seed_brain.brain.curiosity import EntityForwardPredictor
from seed_brain.brain.entities import ObjectCentricEncoder
from seed_brain.brain.growth import SparseModularCortex
from seed_brain.brain.hierarchy import HierarchicalManager
from seed_brain.brain.plasticity import PlasticityConfig, ThreeFactorPlasticHead
from seed_brain.brain.self_model import GlobalWorkspace, SelfModel, SelfModelConfig
from seed_brain.brain.world_model import LatentWorldModel
from seed_brain.world.physics2d import ENTITY_FEAT_DIM, SELF_STATE_DIM

ACTION_DIM = 2


class Stage5HierarchicalBrain(nn.Module):
    """Unified 2-level hierarchical brain with Global Workspace and calibrated Self-Model."""

    def __init__(
        self,
        num_envs: int = 16,
        d_model: int = 192,
        latent_dim: int = 192,
        num_heads: int = 4,
        num_layers: int = 2,
        expert_hidden_dim: int = 224,
        initial_experts: int = 2,
        top_k: int = 2,
        max_experts: int = 6,
        wm_hidden: int = 256,
        num_skills: int = 5,
        goal_dim: int = 64,
        workspace_dim: int = 64,
        macro_horizon: int = 6,
        action_dim: int = ACTION_DIM,
        use_plasticity: bool = True,
        plasticity_cfg: PlasticityConfig | None = None,
        self_model_cfg: SelfModelConfig | None = None,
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
        self.num_skills = num_skills
        self.goal_dim = goal_dim
        self.workspace_dim = workspace_dim
        self.macro_horizon = macro_horizon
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
        self.manager = HierarchicalManager(
            latent_dim=latent_dim,
            self_dim=SELF_STATE_DIM,
            entity_dim=ENTITY_FEAT_DIM,
            num_skills=num_skills,
            goal_dim=goal_dim,
            macro_horizon=macro_horizon,
        )
        self.workspace = GlobalWorkspace(
            latent_dim=latent_dim,
            self_dim=SELF_STATE_DIM,
            goal_dim=goal_dim,
            workspace_dim=workspace_dim,
        )
        self.self_model = SelfModel(
            latent_dim=latent_dim,
            action_dim=action_dim,
            cfg=self_model_cfg or SelfModelConfig(workspace_dim=workspace_dim),
        )

        self.worker_perc = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        worker_in = 64 + workspace_dim + goal_dim
        self.worker_trunk = nn.Sequential(
            nn.Linear(worker_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
        )
        self.actor_mean = nn.Linear(256, action_dim)
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        nn.init.zeros_(self.actor_mean.bias)
        self.goal_to_action = nn.Linear(2, action_dim, bias=False)
        nn.init.normal_(self.goal_to_action.weight, std=0.05)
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

        self.last_fast_count = 0
        self.last_sim_count = 0
        self.last_trap_alerts = 0
        self.last_hazard_overrides = 0

    def encode(
        self,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        update_usage: bool = True,
    ) -> torch.Tensor:
        base_lat, _ = self.encoder(self_state, entities, entity_mask)
        routed_lat, _ = self.cortex(base_lat, update_usage=update_usage)
        return routed_lat

    def forward_workspace_and_worker(
        self,
        latent: torch.Tensor,
        self_state: torch.Tensor,
        goal_ctx: torch.Tensor,
        risk_summary: torch.Tensor | None = None,
        fast_delta: torch.Tensor | None = None,
        record_ws: bool = False,
    ) -> tuple[Normal, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Global Workspace broadcast, worker policy distribution, and value."""
        ws_vec, ws_weights = self.workspace(
            latent, self_state, goal_ctx, risk_summary=risk_summary, record_stats=record_ws
        )
        p_feat = self.worker_perc(latent)
        feat = self.worker_trunk(torch.cat([p_feat, ws_vec, goal_ctx], dim=-1))
        mean = self.actor_mean(feat) + self.goal_to_action(goal_ctx[:, :2])
        if fast_delta is not None:
            mean = mean + fast_delta
        std = torch.exp(self.actor_log_std.clamp(-2.5, 0.3)).expand_as(mean)
        value = self.critic(feat).squeeze(-1)
        return Normal(mean, std), value, ws_vec, ws_weights

    def greedy_action_from_parts(
        self, latent: torch.Tensor, workspace_vec: torch.Tensor, goal_ctx: torch.Tensor
    ) -> torch.Tensor:
        p_feat = self.worker_perc(latent)
        feat = self.worker_trunk(torch.cat([p_feat, workspace_vec, goal_ctx], dim=-1))
        return torch.tanh(self.actor_mean(feat) + self.goal_to_action(goal_ctx[:, :2]))

    def wm_greedy_action(self, latent: torch.Tensor) -> torch.Tensor:
        """Auxiliary WM-compatible rollout continuation using zero subgoal fallback."""
        bsz = latent.shape[0]
        zero_s = torch.zeros(bsz, SELF_STATE_DIM, device=latent.device, dtype=latent.dtype)
        zero_g = torch.zeros(bsz, self.goal_dim, device=latent.device, dtype=latent.dtype)
        ws_vec, _ = self.workspace(latent, zero_s, zero_g)
        p_feat = self.worker_perc(latent)
        feat = self.worker_trunk(torch.cat([p_feat, ws_vec, zero_g], dim=-1))
        return torch.tanh(self.actor_mean(feat))

    def wm_value(self, latent: torch.Tensor) -> torch.Tensor:
        bsz = latent.shape[0]
        zero_s = torch.zeros(bsz, SELF_STATE_DIM, device=latent.device, dtype=latent.dtype)
        zero_g = torch.zeros(bsz, self.goal_dim, device=latent.device, dtype=latent.dtype)
        ws_vec, _ = self.workspace(latent, zero_s, zero_g)
        p_feat = self.worker_perc(latent)
        feat = self.worker_trunk(torch.cat([p_feat, ws_vec, zero_g], dim=-1))
        return self.critic(feat).squeeze(-1)

    @staticmethod
    def _squash_log_prob(dist: Normal, pre_tanh: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        raw_lp = dist.log_prob(pre_tanh)
        correction = torch.log((1.0 - action.pow(2)).clamp_min(1e-6))
        return (raw_lp - correction).sum(dim=-1)

    @torch.no_grad()
    def act_hierarchical(
        self,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        goal_ctx: torch.Tensor,
        play_gate: torch.Tensor,
        prev_risk_summary: torch.Tensor | None = None,
        use_self_model_switch: bool = True,
        deep_horizon: int = 5,
        deep_candidates: int = 8,
        gamma: float = 0.99,
        hazard_risk_weight: float = 1.8,
        hazard_trigger_prob: float = 0.13,
        hazard_min_drop: float = 0.03,
    ) -> dict[str, torch.Tensor]:
        """Select action, dynamically toggling Fast Instinct vs. Pause-Simulate via Self-Model."""
        latent = self.encode(self_state, entities, entity_mask, update_usage=False)
        fast_delta = (
            self.plastic_head(latent)
            if self.use_plasticity
            else torch.zeros(latent.shape[0], self.action_dim, device=latent.device)
        )
        dist, value, ws_vec, ws_weights = self.forward_workspace_and_worker(
            latent,
            self_state,
            goal_ctx,
            risk_summary=prev_risk_summary,
            fast_delta=fast_delta,
            record_ws=True,
        )

        base_pre = dist.rsample()
        base_act = torch.tanh(base_pre)
        diag = self.self_model(latent, ws_vec, base_act, entities, entity_mask)
        pause_sim = diag["pause_and_simulate"]
        trap_alert = diag["trap_alert"]
        next_risk = torch.stack(
            [
                diag["pred_wm_error"] * 2.0,
                diag["pred_hazard_risk"] * 6.0,
                diag["epistemic_uncertainty"] * 3.0,
            ],
            dim=-1,
        )

        self.last_trap_alerts = int(trap_alert.sum().item())
        if not use_self_model_switch or not pause_sim.any():
            self.last_fast_count = int(self_state.shape[0])
            self.last_sim_count = 0
            self.last_hazard_overrides = 0
            lp = self._squash_log_prob(dist, base_pre, base_act)
            return {
                "action": base_act,
                "pre_tanh": base_pre,
                "log_prob": lp,
                "value": value,
                "latent": latent,
                "fast_delta": fast_delta,
                "workspace_vec": ws_vec,
                "workspace_weights": ws_weights,
                "risk_summary": next_risk,
                "pause_and_simulate": pause_sim,
                "trap_alert": trap_alert,
                "pred_wm_error": diag["pred_wm_error"],
                "pred_hazard_risk": diag["pred_hazard_risk"],
                "epistemic_uncertainty": diag["epistemic_uncertainty"],
            }

        # Pause & Deep-Simulate ONLY on subset requesting simulation (fast instinct on rest).
        sim_idx = torch.where(pause_sim)[0]
        self.last_sim_count = int(sim_idx.numel())
        self.last_fast_count = int(self_state.shape[0] - sim_idx.numel())

        sub_base_pre = base_pre[sim_idx]
        sub_base_act = base_act[sim_idx]
        sub_lat = latent[sim_idx]
        sub_play = play_gate[sim_idx]
        sub_dist_mean = dist.mean[sim_idx]

        left_90 = torch.stack([-sub_base_act[:, 1], sub_base_act[:, 0]], dim=-1)
        right_90 = torch.stack([sub_base_act[:, 1], -sub_base_act[:, 0]], dim=-1)
        probes_act = torch.stack(
            [
                0.7071 * sub_base_act + 0.7071 * left_90,
                0.7071 * sub_base_act + 0.7071 * right_90,
                -sub_base_act,
            ],
            dim=1,
        ).clamp(-0.92, 0.92)
        probes_pre = torch.atanh(probes_act)
        cand_list = [sub_base_pre.unsqueeze(1), sub_dist_mean.unsqueeze(1), probes_pre]
        if deep_candidates > 5:
            extra_std = torch.exp(self.actor_log_std.clamp(-2.5, 0.3)).view(1, 1, -1)
            noise = torch.randn(
                sim_idx.numel(), deep_candidates - 5, self.action_dim, device=latent.device
            )
            cand_list.append(sub_dist_mean.unsqueeze(1) + extra_std * noise)

        all_pre = torch.cat(cand_list, dim=1)[:, :deep_candidates, :]
        candidates = torch.tanh(all_pre)

        _, scores, peak_haz, _ = self.world_model.imagine_rollouts(
            latent=sub_lat,
            candidate_actions=candidates,
            greedy_policy_fn=self.wm_greedy_action,
            value_fn=self.wm_value,
            play_gate=sub_play,
            horizon=deep_horizon,
            gamma=gamma,
            lp_weight=0.35,
            hazard_risk_weight=hazard_risk_weight,
        )

        s_arange = torch.arange(sim_idx.numel(), device=latent.device)
        base_haz = peak_haz[:, 0]
        base_score = scores[:, 0]
        safest_idx = peak_haz.argmin(dim=-1)
        safest_haz = peak_haz[s_arange, safest_idx]
        best_idx = scores.argmax(dim=-1)

        hazard_save = (base_haz > hazard_trigger_prob) & (safest_haz < base_haz - hazard_min_drop)
        # Only override goal-directed Worker control to prevent simulated hazards or traps.
        chosen_sub_idx = torch.where(hazard_save, safest_idx, torch.zeros_like(best_idx))
        self.last_hazard_overrides = int(hazard_save.sum().item())

        final_pre = base_pre.clone()
        final_act = base_act.clone()
        final_pre[sim_idx] = all_pre[s_arange, chosen_sub_idx]
        final_act[sim_idx] = candidates[s_arange, chosen_sub_idx]
        lp = self._squash_log_prob(dist, final_pre, final_act)

        return {
            "action": final_act,
            "pre_tanh": final_pre,
            "log_prob": lp,
            "value": value,
            "latent": latent,
            "fast_delta": fast_delta,
            "workspace_vec": ws_vec,
            "workspace_weights": ws_weights,
            "risk_summary": next_risk,
            "pause_and_simulate": pause_sim,
            "trap_alert": trap_alert,
            "pred_wm_error": diag["pred_wm_error"],
            "pred_hazard_risk": diag["pred_hazard_risk"],
            "epistemic_uncertainty": diag["epistemic_uncertainty"],
        }

    def evaluate_worker_actions(
        self,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        goal_ctx: torch.Tensor,
        risk_summary: torch.Tensor,
        pre_tanh: torch.Tensor,
        fast_delta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        latent = self.encode(self_state, entities, entity_mask, update_usage=True)
        dist, value, ws_vec, _ = self.forward_workspace_and_worker(
            latent, self_state, goal_ctx, risk_summary=risk_summary, fast_delta=fast_delta
        )
        action = torch.tanh(pre_tanh)
        log_prob = self._squash_log_prob(dist, pre_tanh, action)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value, latent, ws_vec

    def export_topology(self) -> list[dict[str, Any]]:
        return [
            {
                "module_id": "stage5_header",
                "num_envs": self.num_envs,
                "d_model": self.d_model,
                "latent_dim": self.latent_dim,
                "num_heads": self.num_heads,
                "num_layers": self.num_layers,
                "expert_hidden_dim": self.expert_hidden_dim,
                "top_k": self.top_k,
                "max_experts": self.max_experts,
                "wm_hidden": self.wm_hidden,
                "num_skills": self.num_skills,
                "goal_dim": self.goal_dim,
                "workspace_dim": self.workspace_dim,
                "macro_horizon": self.macro_horizon,
                "action_dim": self.action_dim,
                "use_plasticity": self.use_plasticity,
                "experts": self.cortex.export_topology(),
            }
        ]

    @classmethod
    def from_topology(cls, topology: list[dict[str, Any]]) -> "Stage5HierarchicalBrain":
        if not topology:
            raise ValueError("Empty topology cannot reconstruct Stage5HierarchicalBrain.")
        h = topology[0]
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
            num_skills=int(h["num_skills"]),
            goal_dim=int(h["goal_dim"]),
            workspace_dim=int(h["workspace_dim"]),
            macro_horizon=int(h["macro_horizon"]),
            action_dim=int(h.get("action_dim", ACTION_DIM)),
            use_plasticity=bool(h.get("use_plasticity", True)),
        )
        brain.cortex = SparseModularCortex.from_topology(
            latent_dim=brain.latent_dim,
            top_k=brain.top_k,
            max_experts=brain.max_experts,
            topology=h["experts"],
        )
        return brain
