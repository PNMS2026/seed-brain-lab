"""Minimal modular PyTorch network used for Stage 0 GPU & snapshot verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass
class ModuleSpec:
    """Metadata describing a dynamically allocated expert module."""

    module_id: str
    hidden_dim: int
    created_at_step: int
    frozen: bool = False


class ExpertBlock(nn.Module):
    """Single compact residual module."""

    def __init__(self, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SeedSmokeBrain(nn.Module):
    """Dynamic multi-module network proving growable topology + snapshot round-trip."""

    def __init__(self, latent_dim: int, hidden_dim: int, num_modules: int = 2) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.default_hidden_dim = hidden_dim
        self.encoder = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.router = nn.Linear(latent_dim, num_modules) if num_modules > 0 else None
        self.experts = nn.ModuleList()
        self.specs: list[ModuleSpec] = []
        for idx in range(num_modules):
            self._append_expert(module_id=f"mod_{idx}", hidden_dim=hidden_dim, created_at_step=0)

    def _append_expert(self, module_id: str, hidden_dim: int, created_at_step: int) -> None:
        self.experts.append(ExpertBlock(self.latent_dim, hidden_dim))
        self.specs.append(
            ModuleSpec(
                module_id=module_id,
                hidden_dim=hidden_dim,
                created_at_step=created_at_step,
            )
        )

    def spawn_module(self, module_id: str, created_at_step: int, hidden_dim: int | None = None) -> None:
        """Dynamically grow one new expert module and expand router logits."""
        dim = hidden_dim or self.default_hidden_dim
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        new_block = ExpertBlock(self.latent_dim, dim).to(device=device, dtype=dtype)
        self.experts.append(new_block)
        self.specs.append(
            ModuleSpec(module_id=module_id, hidden_dim=dim, created_at_step=created_at_step)
        )

        old_router = self.router
        new_router = nn.Linear(self.latent_dim, len(self.experts)).to(device=device, dtype=dtype)
        with torch.no_grad():
            if old_router is not None:
                new_router.weight[: old_router.out_features].copy_(old_router.weight)
                new_router.bias[: old_router.out_features].copy_(old_router.bias)
                nn.init.normal_(new_router.weight[old_router.out_features :], std=0.02)
                new_router.bias[old_router.out_features :].zero_()
            else:
                nn.init.normal_(new_router.weight, std=0.02)
                new_router.bias.zero_()
        self.router = new_router

    def export_topology(self) -> list[dict[str, Any]]:
        """Serialize module structure so snapshots can reconstruct grown networks."""
        return [
            {
                "module_id": s.module_id,
                "hidden_dim": s.hidden_dim,
                "created_at_step": s.created_at_step,
                "frozen": s.frozen,
            }
            for s in self.specs
        ]

    @classmethod
    def from_topology(
        cls, latent_dim: int, default_hidden_dim: int, topology: list[dict[str, Any]]
    ) -> "SeedSmokeBrain":
        """Reconstruct a SeedSmokeBrain with the exact grown modules from a snapshot."""
        if not topology:
            raise ValueError("Cannot reconstruct SeedSmokeBrain from empty topology.")
        model = cls(latent_dim=latent_dim, hidden_dim=default_hidden_dim, num_modules=0)
        model.experts = nn.ModuleList()
        model.specs = []
        for entry in topology:
            model._append_expert(
                module_id=entry["module_id"],
                hidden_dim=int(entry["hidden_dim"]),
                created_at_step=int(entry["created_at_step"]),
            )
            model.specs[-1].frozen = bool(entry.get("frozen", False))
        model.router = nn.Linear(latent_dim, len(model.experts))
        return model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode input and mix sparse top-2 expert outputs."""
        z = self.encoder(x)
        logits = self.router(z)
        probs = torch.softmax(logits, dim=-1)
        k = min(2, len(self.experts))
        top_vals, top_idx = torch.topk(probs, k=k, dim=-1)
        top_weights = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        out = torch.zeros_like(z)
        for slot in range(k):
            expert_ids = top_idx[:, slot]
            weights = top_weights[:, slot : slot + 1]
            for m_idx, expert in enumerate(self.experts):
                mask = expert_ids == m_idx
                if mask.any():
                    out[mask] = out[mask] + weights[mask] * expert(z[mask])
        return out, probs
