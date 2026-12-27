"""Local predictive-coding and Oja-Hebbian sparse learning modules (zero expert backprop)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from seed_brain.brain.growth import ExpertMetadata


class PredictiveCodingExpertBlock(nn.Module):
    """Residual expert settled via predictive coding and updated locally without backprop.

    All synaptic tensors carry ``requires_grad=False`` so PyTorch autograd never
    propagates gradients through this module; weights adapt solely from local
    presynaptic/postsynaptic co-activations, top-down generative errors, Oja
    normalization, and optional scalar three-factor neuromodulation.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        settle_steps: int = 4,
        settle_alpha: float = 0.45,
        err_gain: float = 0.35,
        pc_lr: float = 0.18,
        hebb_lr: float = 0.08,
        proj_lr: float = 0.08,
        weight_decay: float = 0.002,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.settle_steps = settle_steps
        self.settle_alpha = settle_alpha
        self.err_gain = err_gain
        self.pc_lr = pc_lr
        self.hebb_lr = hebb_lr
        self.proj_lr = proj_lr
        self.weight_decay = weight_decay

        w_up = torch.empty(hidden_dim, latent_dim)
        w_down = torch.empty(latent_dim, hidden_dim)
        w_proj = torch.empty(latent_dim, hidden_dim)
        nn.init.kaiming_uniform_(w_up, a=math.sqrt(5))
        nn.init.kaiming_uniform_(w_down, a=math.sqrt(5))
        nn.init.normal_(w_proj, mean=0.0, std=0.02 / math.sqrt(max(1, hidden_dim)))

        self.W_up = nn.Parameter(w_up, requires_grad=False)
        self.W_down = nn.Parameter(w_down, requires_grad=False)
        self.W_proj = nn.Parameter(w_proj, requires_grad=False)
        self.norm = nn.LayerNorm(latent_dim)
        for p in self.norm.parameters():
            p.requires_grad_(False)

        self.register_buffer("neuron_mask", torch.ones(hidden_dim, dtype=torch.float32))
        self.register_buffer("act_ema", torch.full((hidden_dim,), 0.1, dtype=torch.float32))
        self.register_buffer("pc_energy_ema", torch.tensor(0.0, dtype=torch.float32))

    @torch.no_grad()
    def _settle(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Settle hidden neural state via iterative local error minimization."""
        inv_s = 1.0 / math.sqrt(max(1, self.hidden_dim))
        h = F.gelu(F.linear(x, self.W_up)) * self.neuron_mask
        for _ in range(max(0, self.settle_steps - 1)):
            act_h = (F.gelu(h) * self.neuron_mask) * inv_s
            x_hat = F.linear(act_h, self.W_down)
            err = x - x_hat
            td_drive = F.linear(err, self.W_down.t())
            drive = F.linear(x, self.W_up) + self.err_gain * td_drive
            h = (1.0 - self.settle_alpha) * h + self.settle_alpha * drive
            h = h.clamp(-3.5, 3.5)
        act_h = (F.gelu(h) * self.neuron_mask) * inv_s
        x_hat = F.linear(act_h, self.W_down)
        err = x - x_hat
        return act_h, err, x_hat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            act_h, err, _ = self._settle(x)
            if self.training and act_h.shape[0] > 0:
                self.act_ema.mul_(0.95).add_(0.05 * act_h.abs().mean(dim=0))
                energy = 0.5 * err.pow(2).sum(dim=-1).mean()
                if float(self.pc_energy_ema.item()) == 0.0:
                    self.pc_energy_ema.copy_(energy)
                else:
                    self.pc_energy_ema.mul_(0.90).add_(0.10 * energy)
            delta = F.linear(act_h, self.W_proj)
        return self.norm(x + delta)

    @torch.no_grad()
    def local_update(
        self,
        x: torch.Tensor,
        modulator: torch.Tensor | None = None,
        target_signal: torch.Tensor | None = None,
    ) -> float:
        """Apply purely local predictive-coding + Oja-Hebbian plasticity; return mean PC energy."""
        if x.shape[0] == 0:
            return float(self.pc_energy_ema.item())

        bsz = float(x.shape[0])
        x_det = x.detach()
        act_h, err, _ = self._settle(x_det)
        energy = float((0.5 * err.pow(2).sum(dim=-1).mean()).item())
        act_power = float(act_h.pow(2).sum(dim=-1).mean().item()) + 0.1
        x_power = float(x_det.pow(2).sum(dim=-1).mean().item()) + 0.5

        # 1) Normalized predictive coding top-down update minimizes ||x - W_down @ act_h||^2 locally.
        dw_down = (err.t() @ act_h) / (bsz * act_power) - self.weight_decay * self.W_down
        self.W_down.add_(min(0.6, self.pc_lr) * dw_down)
        self.W_down.clamp_(-2.5, 2.5)

        # 2) Recognition weights combine top-down error feedback + stabilized Oja-Hebbian rule.
        y_sq = act_h.pow(2).sum(dim=0, keepdim=True).t() / bsz  # (H, 1)
        oja_term = ((act_h.t() @ x_det) / bsz - y_sq * self.W_up) / x_power
        pc_rec = (act_h.t() @ err) / (bsz * x_power)
        dw_up = 0.5 * pc_rec + 0.5 * oja_term - self.weight_decay * self.W_up
        self.W_up.add_(self.hebb_lr * dw_up * self.neuron_mask.unsqueeze(-1))
        self.W_up.clamp_(-1.5, 1.5)

        # 3) Three-factor local residual readout: modulated Hebbian correlation with target/advantage.
        if target_signal is not None:
            t_err = (target_signal.detach() - F.linear(act_h, self.W_proj)).clamp(-1.0, 1.0)
            if modulator is not None:
                m = modulator.detach().clamp(-1.5, 1.5).unsqueeze(-1)
                t_err = t_err * (1.0 + 0.5 * m)
            dw_proj = (t_err.t() @ act_h) / (bsz * act_power) - self.weight_decay * self.W_proj
            self.W_proj.add_(self.proj_lr * dw_proj)
        elif modulator is not None:
            m = modulator.detach().clamp(-1.5, 1.5).unsqueeze(-1)
            dw_proj = ((err * m).t() @ act_h) / (bsz * act_power) - self.weight_decay * self.W_proj
            self.W_proj.add_((self.proj_lr * 0.5) * dw_proj)
        self.W_proj.clamp_(-1.0, 1.0)

        return energy


class PredictiveCodingSparseCortex(nn.Module):
    """Sparse top-K cortex whose experts learn purely through local predictive coding & Hebbian rules."""

    def __init__(
        self,
        latent_dim: int = 192,
        expert_hidden_dim: int = 256,
        initial_experts: int = 2,
        top_k: int = 2,
        max_experts: int = 8,
        pc_lr: float = 0.025,
        hebb_lr: float = 0.015,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.expert_hidden_dim = expert_hidden_dim
        self.top_k = top_k
        self.max_experts = max_experts
        self.pc_lr = pc_lr
        self.hebb_lr = hebb_lr

        self.experts = nn.ModuleList()
        self.meta: list[ExpertMetadata] = []
        self._next_id = 0

        for _ in range(initial_experts):
            self._add_expert_internal(
                module_id=f"pc_expert_{self._next_id}",
                hidden_dim=expert_hidden_dim,
                created_at_cycle=0,
                protected=False,
            )
            self._next_id += 1

        n_exp = len(self.experts)
        if n_exp > 0:
            r_w = torch.empty(n_exp, latent_dim)
            nn.init.normal_(r_w, mean=0.0, std=1.0 / math.sqrt(latent_dim))
            self.router = nn.Linear(latent_dim, n_exp)
            with torch.no_grad():
                self.router.weight.copy_(F.normalize(r_w, dim=-1))
                self.router.bias.zero_()
            for p in self.router.parameters():
                p.requires_grad_(False)
        else:
            self.router = None

    def _add_expert_internal(
        self,
        module_id: str,
        hidden_dim: int,
        created_at_cycle: int,
        protected: bool = False,
    ) -> None:
        block = PredictiveCodingExpertBlock(
            latent_dim=self.latent_dim,
            hidden_dim=hidden_dim,
            pc_lr=self.pc_lr,
            hebb_lr=self.hebb_lr,
        )
        self.experts.append(block)
        self.meta.append(
            ExpertMetadata(
                module_id=module_id,
                hidden_dim=hidden_dim,
                created_at_cycle=created_at_cycle,
                protected=protected,
            )
        )

    def spawn_expert(self, current_cycle: int, hidden_dim: int | None = None) -> str | None:
        if len(self.experts) >= self.max_experts:
            return None
        ref_param = next(self.parameters())
        device, dtype = ref_param.device, ref_param.dtype
        h_dim = hidden_dim or self.expert_hidden_dim
        module_id = f"pc_expert_{self._next_id}"
        self._next_id += 1
        self._add_expert_internal(
            module_id=module_id,
            hidden_dim=h_dim,
            created_at_cycle=current_cycle,
            protected=False,
        )
        self.experts[-1].to(device=device, dtype=dtype)

        old_router = self.router
        new_router = nn.Linear(self.latent_dim, len(self.experts)).to(device=device, dtype=dtype)
        with torch.no_grad():
            if old_router is not None:
                new_router.weight[:-1].copy_(old_router.weight)
                new_router.bias[:-1].copy_(old_router.bias)
            new_row = F.normalize(torch.randn(self.latent_dim, device=device, dtype=dtype), dim=0)
            new_router.weight[-1].copy_(new_row)
            new_router.bias[-1] = 0.1
        for p in new_router.parameters():
            p.requires_grad_(False)
        self.router = new_router
        return module_id

    def protect_mature_experts(
        self, min_age_cycles: int, current_cycle: int, min_usage: float = 0.08
    ) -> list[str]:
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
        logits = self.router(F.normalize(x, dim=-1))
        top_vals, top_idx = torch.topk(logits, k=k, dim=-1)
        weights = F.softmax(top_vals, dim=-1)

        out = torch.zeros_like(x)
        counts = torch.zeros(n_exp, device=x.device, dtype=torch.float32)
        for e_idx in top_idx.unique().tolist():
            slot_mask = top_idx == e_idx
            row_mask = slot_mask.any(dim=-1)
            if not bool(row_mask.any().item()):
                continue
            expert_out = self.experts[e_idx](x[row_mask])
            w_e = (weights * slot_mask.to(weights.dtype)).sum(dim=-1)[row_mask].unsqueeze(-1)
            out[row_mask] = out[row_mask] + expert_out * w_e
            counts[e_idx] = float(row_mask.sum().item())

        if update_usage and self.training and x.shape[0] > 0:
            probs = counts / max(1.0, float(x.shape[0] * k))
            for idx, m in enumerate(self.meta):
                u = float(probs[idx].item())
                m.usage_ema = 0.90 * m.usage_ema + 0.10 * u
                m.peak_usage = max(m.peak_usage, m.usage_ema)

        return out, {"routing_probs": counts / max(1.0, float(x.shape[0] * k)), "top_idx": top_idx}

    @torch.no_grad()
    def local_update_batch(
        self,
        x: torch.Tensor,
        modulator: torch.Tensor | None = None,
        target_signal: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Run purely local predictive-coding + Oja-Hebbian updates on active top-K experts."""
        assert self.router is not None
        x_det = x.detach()
        k = min(self.top_k, len(self.experts))
        logits = self.router(F.normalize(x_det, dim=-1))
        _, top_idx = torch.topk(logits, k=k, dim=-1)

        energies: list[float] = []
        active_updated = 0
        mean_x_norm = F.normalize(x_det, dim=-1)
        target_u = 1.0 / max(1, len(self.experts))

        for e_idx in top_idx.unique().tolist():
            row_mask = (top_idx == e_idx).any(dim=-1)
            n_rows = int(row_mask.sum().item())
            if n_rows == 0:
                continue
            if not self.meta[e_idx].protected:
                sub_mod = modulator[row_mask] if modulator is not None else None
                sub_tgt = target_signal[row_mask] if target_signal is not None else None
                energy = self.experts[e_idx].local_update(
                    x_det[row_mask], modulator=sub_mod, target_signal=sub_tgt
                )
                energies.append(energy)
                active_updated += 1
                # Homeostatic normalized Hebbian router adaptation
                centroid = mean_x_norm[row_mask].mean(dim=0)
                self.router.weight[e_idx].mul_(0.98).add_(0.02 * centroid)
                self.router.weight[e_idx].copy_(F.normalize(self.router.weight[e_idx], dim=0))
            else:
                act_h, err, _ = self.experts[e_idx]._settle(x_det[row_mask])
                _ = act_h
                energies.append(float((0.5 * err.pow(2).sum(dim=-1).mean()).item()))

            frac = n_rows / max(1.0, float(x_det.shape[0]))
            self.router.bias[e_idx] = torch.clamp(
                self.router.bias[e_idx] + 0.01 * (target_u - frac), -0.5, 0.5
            )

        mean_e = float(sum(energies) / max(1, len(energies)))
        return {"pc_energy": mean_e, "active_updated": float(active_updated)}

    @torch.no_grad()
    def mean_pc_energy(self, x: torch.Tensor) -> float:
        """Evaluate average local predictive-coding energy without weight updates."""
        assert self.router is not None
        x_det = x.detach()
        k = min(self.top_k, len(self.experts))
        logits = self.router(F.normalize(x_det, dim=-1))
        _, top_idx = torch.topk(logits, k=k, dim=-1)
        energies: list[float] = []
        for e_idx in top_idx.unique().tolist():
            row_mask = (top_idx == e_idx).any(dim=-1)
            if not bool(row_mask.any().item()):
                continue
            _, err, _ = self.experts[e_idx]._settle(x_det[row_mask])
            energies.append(float((0.5 * err.pow(2).sum(dim=-1).mean()).item()))
        return float(sum(energies) / max(1, len(energies)))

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
        pc_lr: float = 0.025,
        hebb_lr: float = 0.015,
    ) -> "PredictiveCodingSparseCortex":
        if not topology:
            raise ValueError("Cannot construct PredictiveCodingSparseCortex from empty topology.")
        default_h = int(topology[0]["hidden_dim"])
        cortex = cls(
            latent_dim=latent_dim,
            expert_hidden_dim=default_h,
            initial_experts=0,
            top_k=top_k,
            max_experts=max_experts,
            pc_lr=pc_lr,
            hebb_lr=hebb_lr,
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
        for p in cortex.router.parameters():
            p.requires_grad_(False)
        return cortex
