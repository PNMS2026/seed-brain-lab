"""Stage 6 Multi-Agent Brain: Discrete Signaling + 250M+ Sharded Sparse Cortex + Local Learning."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch.distributions import Categorical, Normal
import torch.nn as nn
import torch.nn.functional as F

from seed_brain.brain.curiosity import EntityForwardPredictor
from seed_brain.brain.entities import ObjectCentricEncoder
from seed_brain.brain.growth import ExpertMetadata, SparseExpertModule
from seed_brain.brain.local_learning import PredictiveCodingSparseCortex
from seed_brain.brain.plasticity import PlasticityConfig, ThreeFactorPlasticHead
from seed_brain.brain.world_model import LatentWorldModel
from seed_brain.world.multi_agent import MA_ENTITY_FEAT_DIM, MA_SELF_STATE_DIM

ACTION_DIM = 2


class ShardedSparseModularCortex(nn.Module):
    """Sparse top-K expert pool supporting true conditional dispatch and multi-GPU sharding.

    Only the active ``top_k`` experts selected for a batch execute kernels or
    consume activation/gradient memory, enabling 250M+ total sparse capacity
    within bounded VRAM across T4 x2 or single-GPU hosts.
    """

    def __init__(
        self,
        latent_dim: int = 192,
        expert_hidden_dim: int = 256,
        initial_experts: int = 2,
        top_k: int = 2,
        max_experts: int = 128,
        expert_devices: list[torch.device] | None = None,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.expert_hidden_dim = expert_hidden_dim
        self.top_k = top_k
        self.max_experts = max_experts
        self._expert_devices = list(expert_devices) if expert_devices else []

        self.experts = nn.ModuleList()
        self.meta: list[ExpertMetadata] = []
        self._next_id = 0

        for i in range(initial_experts):
            self._add_expert_internal(
                module_id=f"expert_{self._next_id}",
                hidden_dim=expert_hidden_dim,
                created_at_cycle=0,
                protected=False,
                device=self._target_device_for(i),
            )
            self._next_id += 1

        n_exp = len(self.experts)
        if n_exp > 0:
            self.router: nn.Linear | None = nn.Linear(latent_dim, n_exp)
            nn.init.normal_(self.router.weight, mean=0.0, std=0.05 / math.sqrt(max(1, latent_dim)))
            nn.init.zeros_(self.router.bias)
        else:
            self.router = None

    def _target_device_for(self, index: int) -> torch.device | None:
        if not self._expert_devices:
            return None
        return self._expert_devices[index % len(self._expert_devices)]

    def _add_expert_internal(
        self,
        module_id: str,
        hidden_dim: int,
        created_at_cycle: int,
        protected: bool = False,
        device: torch.device | None = None,
    ) -> None:
        mod = SparseExpertModule(self.latent_dim, hidden_dim)
        if device is not None:
            mod = mod.to(device)
        if protected:
            for p in mod.parameters():
                p.requires_grad_(False)
        self.experts.append(mod)
        self.meta.append(
            ExpertMetadata(
                module_id=module_id,
                hidden_dim=hidden_dim,
                created_at_cycle=created_at_cycle,
                protected=protected,
            )
        )

    def shard_across_devices(self, devices: list[torch.device]) -> None:
        """Assign existing experts round-robin across ``devices`` (e.g. [cuda:0, cuda:1])."""
        if not devices:
            return
        self._expert_devices = list(devices)
        for idx, exp in enumerate(self.experts):
            target = self._expert_devices[idx % len(self._expert_devices)]
            exp.to(target)

    def spawn_expert(self, current_cycle: int, hidden_dim: int | None = None) -> str | None:
        """Add one novel sparse expert module without altering previously protected ones."""
        if len(self.experts) >= self.max_experts:
            return None
        ref = next(self.parameters())
        router_dev = self.router.weight.device if self.router is not None else ref.device
        router_dtype = ref.dtype
        h_dim = hidden_dim or self.expert_hidden_dim
        module_id = f"expert_{self._next_id}"
        idx = len(self.experts)
        target_dev = self._target_device_for(idx) or router_dev
        self._next_id += 1
        self._add_expert_internal(
            module_id=module_id,
            hidden_dim=h_dim,
            created_at_cycle=current_cycle,
            protected=False,
            device=target_dev,
        )
        self.experts[-1].to(dtype=router_dtype)

        old_router = self.router
        new_router = nn.Linear(self.latent_dim, len(self.experts)).to(
            device=router_dev, dtype=router_dtype
        )
        with torch.no_grad():
            if old_router is not None:
                new_router.weight[:-1].copy_(old_router.weight)
                new_router.bias[:-1].copy_(old_router.bias)
            nn.init.normal_(new_router.weight[-1:], mean=0.0, std=0.05 / math.sqrt(self.latent_dim))
            new_router.bias[-1] = 0.0
        self.router = new_router
        return module_id

    def protect_mature_experts(
        self, min_age_cycles: int, current_cycle: int, min_usage: float = 0.08
    ) -> list[str]:
        """Freeze parameters of settled experts so past skills resist catastrophic interference."""
        newly_protected: list[str] = []
        for idx, meta in enumerate(self.meta):
            if meta.protected:
                continue
            age = current_cycle - meta.created_at_cycle
            if age >= min_age_cycles and meta.usage_ema >= min_usage:
                meta.protected = True
                for p in self.experts[idx].parameters():
                    p.requires_grad_(False)
                newly_protected.append(meta.module_id)
        return newly_protected

    def forward(
        self, x: torch.Tensor, update_usage: bool = True
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        n_exp = len(self.experts)
        assert self.router is not None and n_exp > 0
        k = min(self.top_k, n_exp)
        logits = self.router(x)
        top_vals, top_idx = torch.topk(logits, k=k, dim=-1)
        weights = F.softmax(top_vals, dim=-1)

        out = torch.zeros_like(x)
        counts = torch.zeros(n_exp, device=x.device, dtype=torch.float32)

        # Conditional dispatch executes only selected experts and supports cross-device placement.
        active_ids = torch.unique(top_idx).tolist()
        for e_idx in active_ids:
            slot_mask = top_idx == e_idx
            row_mask = slot_mask.any(dim=-1)
            row_indices = torch.where(row_mask)[0]
            if row_indices.numel() == 0:
                continue
            exp_mod = self.experts[e_idx]
            exp_dev = exp_mod.fc1.weight.device
            x_sub = x.index_select(0, row_indices)
            if x_sub.device != exp_dev:
                y_sub = exp_mod(x_sub.to(exp_dev)).to(x.device)
            else:
                y_sub = exp_mod(x_sub)
            w_sub = (weights * slot_mask.to(weights.dtype)).sum(dim=-1).index_select(0, row_indices)
            out.index_add_(0, row_indices, y_sub * w_sub.unsqueeze(-1))
            counts[e_idx] = float(row_indices.numel())

        probs = counts / max(1.0, float(x.shape[0] * k))
        if update_usage and self.training and x.shape[0] > 0:
            for idx, m in enumerate(self.meta):
                u = float(probs[idx].item())
                m.usage_ema = 0.90 * m.usage_ema + 0.10 * u
                m.peak_usage = max(m.peak_usage, m.usage_ema)

        return out, {"routing_probs": probs, "top_idx": top_idx}

    def export_topology(self) -> list[dict[str, Any]]:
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
    ) -> "ShardedSparseModularCortex":
        if not topology:
            raise ValueError("Cannot construct ShardedSparseModularCortex from empty topology.")
        default_h = int(topology[0]["hidden_dim"])
        cortex = cls(
            latent_dim=latent_dim,
            expert_hidden_dim=default_h,
            initial_experts=0,
            top_k=top_k,
            max_experts=max_experts,
        )
        for entry in topology:
            cortex._add_expert_internal(
                module_id=entry["module_id"],
                hidden_dim=int(entry["hidden_dim"]),
                created_at_cycle=int(entry["created_at_cycle"]),
                protected=bool(entry.get("protected", False)),
            )
            cortex.meta[-1].usage_ema = float(entry.get("usage_ema", 0.25))
            cortex.meta[-1].peak_usage = float(entry.get("peak_usage", cortex.meta[-1].usage_ema))
            cortex.meta[-1].pruned_neurons = int(entry.get("pruned_neurons", 0))
        cortex.router = nn.Linear(latent_dim, len(cortex.experts))
        cortex._next_id = len(cortex.experts)
        return cortex


class PeerSignalEncoder(nn.Module):
    """Permutation-invariant encoder for discrete communication tokens from peers."""

    def __init__(self, sig_vocab: int, comm_dim: int = 64) -> None:
        super().__init__()
        self.sig_vocab = sig_vocab
        self.comm_dim = comm_dim
        self.token_net = nn.Sequential(
            nn.Linear(sig_vocab, comm_dim),
            nn.LayerNorm(comm_dim),
            nn.GELU(),
            nn.Linear(comm_dim, comm_dim),
        )

    def forward(self, peer_signals: torch.Tensor, peer_mask: torch.Tensor) -> torch.Tensor:
        """Encode (B, P, sig_vocab) with boolean mask (B, P) -> zero-mean centered per token, exact 0 if muted."""
        raw_emb = self.token_net(peer_signals)  # (B, P, comm_dim)
        vocab_eye = torch.eye(
            self.sig_vocab, device=peer_signals.device, dtype=peer_signals.dtype
        )
        vocab_mean = self.token_net(vocab_eye).mean(dim=0, keepdim=True).unsqueeze(0)
        emb = raw_emb - vocab_mean
        m = peer_mask.unsqueeze(-1).to(emb.dtype)
        denom = m.sum(dim=1).clamp_min(1.0)
        return (emb * m).sum(dim=1) / denom


class PeerFuturePredictor(nn.Module):
    """Self-supervised Theory-of-Mind head predicting peer-mediated future events."""

    def __init__(self, latent_dim: int, comm_dim: int, hidden_dim: int = 96) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + comm_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),  # [future_coop_logit, peer_dx, peer_dy]
        )

    def forward(self, base_latent: torch.Tensor, comm_emb: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([base_latent, comm_emb], dim=-1))


class Stage6MultiAgentBrain(nn.Module):
    """Independent seed brain with discrete signaling, sharded sparse cortex & local PC option."""

    def __init__(
        self,
        num_envs: int = 16,
        sig_vocab: int = 6,
        d_model: int = 192,
        latent_dim: int = 192,
        num_heads: int = 4,
        num_layers: int = 2,
        comm_dim: int = 64,
        expert_hidden_dim: int = 256,
        initial_experts: int = 4,
        top_k: int = 2,
        max_experts: int = 16,
        wm_hidden: int = 256,
        action_dim: int = ACTION_DIM,
        cortex_mode: str = "backprop",
        use_plasticity: bool = True,
        plasticity_cfg: PlasticityConfig | None = None,
        pc_lr: float = 0.025,
        hebb_lr: float = 0.015,
    ) -> None:
        super().__init__()
        if cortex_mode not in ("backprop", "local_pc_hebbian"):
            raise ValueError(f"Unsupported cortex_mode={cortex_mode}")
        self.num_envs = num_envs
        self.sig_vocab = sig_vocab
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.comm_dim = comm_dim
        self.expert_hidden_dim = expert_hidden_dim
        self.initial_experts = initial_experts
        self.top_k = top_k
        self.max_experts = max_experts
        self.wm_hidden = wm_hidden
        self.action_dim = action_dim
        self.cortex_mode = cortex_mode
        self.use_plasticity = use_plasticity
        self.pc_lr = pc_lr
        self.hebb_lr = hebb_lr

        self.encoder = ObjectCentricEncoder(
            self_dim=MA_SELF_STATE_DIM,
            entity_dim=MA_ENTITY_FEAT_DIM,
            d_model=d_model,
            latent_dim=latent_dim,
            num_heads=num_heads,
            num_layers=num_layers,
        )
        self.comm_encoder = PeerSignalEncoder(sig_vocab=sig_vocab, comm_dim=comm_dim)
        self.comm_fusion = nn.Sequential(
            nn.Linear(latent_dim + comm_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        nn.init.zeros_(self.comm_fusion[-1].weight)
        nn.init.zeros_(self.comm_fusion[-1].bias)

        if cortex_mode == "backprop":
            self.cortex: ShardedSparseModularCortex | PredictiveCodingSparseCortex = (
                ShardedSparseModularCortex(
                    latent_dim=latent_dim,
                    expert_hidden_dim=expert_hidden_dim,
                    initial_experts=initial_experts,
                    top_k=top_k,
                    max_experts=max_experts,
                )
            )
        else:
            self.cortex = PredictiveCodingSparseCortex(
                latent_dim=latent_dim,
                expert_hidden_dim=expert_hidden_dim,
                initial_experts=initial_experts,
                top_k=top_k,
                max_experts=max_experts,
                pc_lr=pc_lr,
                hebb_lr=hebb_lr,
            )

        self.trunk = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
        )
        self.comm_trunk_proj = nn.Linear(comm_dim, 256, bias=False)
        nn.init.orthogonal_(self.comm_trunk_proj.weight, gain=0.06)
        self.social_pred_proj = nn.Linear(3, 256, bias=False)
        nn.init.orthogonal_(self.social_pred_proj.weight, gain=0.06)
        self.actor_mean = nn.Linear(256, action_dim)
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.25)
        nn.init.zeros_(self.actor_mean.bias)
        self.actor_log_std = nn.Parameter(torch.full((action_dim,), -0.15))

        self.comm_head = nn.Linear(256, sig_vocab)
        nn.init.normal_(self.comm_head.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.comm_head.bias)
        self.self_ground_decoder = nn.Linear(sig_vocab, 3)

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
            self_dim=MA_SELF_STATE_DIM,
        )
        self.entity_predictor = EntityForwardPredictor(
            entity_dim=MA_ENTITY_FEAT_DIM,
            self_dim=MA_SELF_STATE_DIM,
            action_dim=action_dim,
            hidden_dim=96,
        )
        self.peer_predictor = PeerFuturePredictor(latent_dim=latent_dim, comm_dim=comm_dim)

    def shard_experts(self, devices: list[torch.device]) -> None:
        """Shard sparse experts across visible CUDA GPUs when ShardedSparseModularCortex is active."""
        if isinstance(self.cortex, ShardedSparseModularCortex):
            self.cortex.shard_across_devices(devices)

    def encode_parts(
        self,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        peer_signals: torch.Tensor,
        peer_mask: torch.Tensor,
        update_usage: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode sensory + discrete channel input -> (routed_latent, fused_base, comm_emb, sens_lat)."""
        sens_lat, _ = self.encoder(self_state, entities, entity_mask)
        comm_emb = self.comm_encoder(peer_signals, peer_mask)
        has_peer = peer_mask.any(dim=-1, keepdim=True).to(sens_lat.dtype)
        fused = sens_lat + self.comm_fusion(torch.cat([sens_lat, comm_emb], dim=-1)) * has_peer
        routed_lat, _ = self.cortex(fused, update_usage=update_usage)
        return routed_lat, fused, comm_emb, sens_lat

    def encode(
        self,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        peer_signals: torch.Tensor,
        peer_mask: torch.Tensor,
        update_usage: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode sensory + discrete channel input -> (routed_latent, fused_base, comm_emb)."""
        routed_lat, fused, comm_emb, _ = self.encode_parts(
            self_state, entities, entity_mask, peer_signals, peer_mask, update_usage=update_usage
        )
        return routed_lat, fused, comm_emb

    def policy_features(
        self,
        routed: torch.Tensor,
        comm_emb: torch.Tensor,
        peer_mask: torch.Tensor,
        sens_lat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse sparse cortex output with direct gated discrete communication & ToM features."""
        has_peer = peer_mask.any(dim=-1, keepdim=True).to(routed.dtype)
        base = self.trunk(routed) + self.comm_trunk_proj(comm_emb) * has_peer
        if sens_lat is not None:
            pred = torch.tanh(self.peer_predictor(sens_lat.detach(), comm_emb))
            base = base + self.social_pred_proj(pred) * has_peer
        return base

    @staticmethod
    def _squash_log_prob(dist: Normal, pre_tanh: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        raw_lp = dist.log_prob(pre_tanh)
        correction = torch.log((1.0 - action.pow(2)).clamp_min(1e-6))
        return (raw_lp - correction).sum(dim=-1)

    @torch.no_grad()
    def act(
        self,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        peer_signals: torch.Tensor,
        peer_mask: torch.Tensor,
        deterministic: bool = False,
        action_noise_override: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Sample motor action + discrete communication token."""
        routed, fused, comm_emb, sens_lat = self.encode_parts(
            self_state, entities, entity_mask, peer_signals, peer_mask, update_usage=False
        )
        fast_delta = (
            self.plastic_head(routed)
            if self.use_plasticity
            else torch.zeros(routed.shape[0], self.action_dim, device=routed.device)
        )
        feat = self.policy_features(routed, comm_emb, peer_mask, sens_lat=sens_lat)
        mean = self.actor_mean(feat) + fast_delta
        std = torch.exp(self.actor_log_std.clamp(-2.5, 0.3)).expand_as(mean)
        act_dist = Normal(mean, std)

        if deterministic:
            pre_tanh = act_dist.mean
        elif action_noise_override is not None:
            pre_tanh = act_dist.mean + std * action_noise_override
        else:
            pre_tanh = act_dist.rsample()
        action = torch.tanh(pre_tanh)
        act_lp = self._squash_log_prob(act_dist, pre_tanh, action)

        sig_logits = self.comm_head(feat)
        sig_dist = Categorical(logits=sig_logits)
        sig_tok = sig_logits.argmax(dim=-1) if deterministic else sig_dist.sample()
        sig_lp = sig_dist.log_prob(sig_tok)
        value = self.critic(feat).squeeze(-1)
        return (
            action,
            pre_tanh,
            act_lp,
            sig_tok,
            sig_lp,
            sig_dist.probs,
            value,
            routed,
            fused,
            fast_delta,
        )

    def evaluate_actions(
        self,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        peer_signals: torch.Tensor,
        peer_mask: torch.Tensor,
        pre_tanh: torch.Tensor,
        sig_tok: torch.Tensor,
        fast_delta: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Evaluate joint PPO log-probs, entropies, communication probs, values, and latents."""
        routed, fused, comm_emb, sens_lat = self.encode_parts(
            self_state, entities, entity_mask, peer_signals, peer_mask, update_usage=True
        )
        feat = self.policy_features(routed, comm_emb, peer_mask, sens_lat=sens_lat)
        mean = self.actor_mean(feat)
        if fast_delta is not None:
            mean = mean + fast_delta
        std = torch.exp(self.actor_log_std.clamp(-2.5, 0.3)).expand_as(mean)
        act_dist = Normal(mean, std)
        action = torch.tanh(pre_tanh)
        act_lp = self._squash_log_prob(act_dist, pre_tanh, action)
        act_ent = act_dist.entropy().sum(dim=-1)

        sig_logits = self.comm_head(feat)
        sig_dist = Categorical(logits=sig_logits)
        sig_lp = sig_dist.log_prob(sig_tok)
        sig_ent = sig_dist.entropy()
        value = self.critic(feat).squeeze(-1)
        return act_lp, sig_lp, act_ent, sig_ent, sig_dist.probs, value, routed, fused, comm_emb

    def total_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def active_expert_param_count(self) -> int:
        if len(self.cortex.experts) == 0:
            return 0
        per_exp = sum(p.numel() for p in self.cortex.experts[0].parameters())
        return min(len(self.cortex.experts), self.top_k) * per_exp

    def active_param_count(self) -> int:
        total = self.total_param_count()
        n_exp = len(self.cortex.experts)
        if n_exp <= self.top_k:
            return total
        per_exp = sum(p.numel() for p in self.cortex.experts[0].parameters())
        return total - (n_exp - self.top_k) * per_exp

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        """Collect all parameters and buffers moved cleanly to CPU regardless of GPU sharding."""
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

    def export_topology(self) -> list[dict[str, Any]]:
        return [
            {
                "module_id": "stage6_header",
                "num_envs": self.num_envs,
                "sig_vocab": self.sig_vocab,
                "d_model": self.d_model,
                "latent_dim": self.latent_dim,
                "num_heads": self.num_heads,
                "num_layers": self.num_layers,
                "comm_dim": self.comm_dim,
                "expert_hidden_dim": self.expert_hidden_dim,
                "top_k": self.top_k,
                "max_experts": self.max_experts,
                "wm_hidden": self.wm_hidden,
                "action_dim": self.action_dim,
                "cortex_mode": self.cortex_mode,
                "use_plasticity": self.use_plasticity,
                "pc_lr": self.pc_lr,
                "hebb_lr": self.hebb_lr,
                "experts": self.cortex.export_topology(),
            }
        ]

    @classmethod
    def from_topology(cls, topology: list[dict[str, Any]]) -> "Stage6MultiAgentBrain":
        if not topology:
            raise ValueError("Empty topology cannot reconstruct Stage6MultiAgentBrain.")
        h = topology[0]
        cortex_mode = str(h.get("cortex_mode", "backprop"))
        brain = cls(
            num_envs=int(h["num_envs"]),
            sig_vocab=int(h["sig_vocab"]),
            d_model=int(h["d_model"]),
            latent_dim=int(h["latent_dim"]),
            num_heads=int(h["num_heads"]),
            num_layers=int(h["num_layers"]),
            comm_dim=int(h.get("comm_dim", 64)),
            expert_hidden_dim=int(h["expert_hidden_dim"]),
            initial_experts=0,
            top_k=int(h["top_k"]),
            max_experts=int(h["max_experts"]),
            wm_hidden=int(h["wm_hidden"]),
            action_dim=int(h.get("action_dim", ACTION_DIM)),
            cortex_mode=cortex_mode,
            use_plasticity=bool(h.get("use_plasticity", True)),
            pc_lr=float(h.get("pc_lr", 0.025)),
            hebb_lr=float(h.get("hebb_lr", 0.015)),
        )
        if cortex_mode == "backprop":
            brain.cortex = ShardedSparseModularCortex.from_topology(
                latent_dim=brain.latent_dim,
                top_k=brain.top_k,
                max_experts=brain.max_experts,
                topology=h["experts"],
            )
        else:
            brain.cortex = PredictiveCodingSparseCortex.from_topology(
                latent_dim=brain.latent_dim,
                top_k=brain.top_k,
                max_experts=brain.max_experts,
                topology=h["experts"],
                pc_lr=brain.pc_lr,
                hebb_lr=brain.hebb_lr,
            )
        return brain


def estimate_sparse_brain_params(
    d_model: int = 512,
    latent_dim: int = 512,
    num_heads: int = 8,
    num_layers: int = 3,
    comm_dim: int = 128,
    expert_hidden_dim: int = 2048,
    initial_experts: int = 120,
    top_k: int = 2,
    max_experts: int = 136,
    wm_hidden: int = 384,
    sig_vocab: int = 6,
) -> dict[str, int]:
    """Instantiate structure on PyTorch meta device to inspect exact total vs active params."""
    with torch.device("meta"):
        brain = Stage6MultiAgentBrain(
            num_envs=16,
            sig_vocab=sig_vocab,
            d_model=d_model,
            latent_dim=latent_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            comm_dim=comm_dim,
            expert_hidden_dim=expert_hidden_dim,
            initial_experts=initial_experts,
            top_k=top_k,
            max_experts=max_experts,
            wm_hidden=wm_hidden,
        )
    return {
        "total_params": int(brain.total_param_count()),
        "active_params": int(brain.active_param_count()),
        "active_expert_params": int(brain.active_expert_param_count()),
    }
