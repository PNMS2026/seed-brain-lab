"""Permutation-invariant object-centric entity and relation encoder."""

from __future__ import annotations

import torch
import torch.nn as nn

from seed_brain.world.physics2d import ENTITY_FEAT_DIM, SELF_STATE_DIM


class EntityEncoderLayer(nn.Module):
    """Pre-norm multi-head self-attention + FFN block over visible entities."""

    def __init__(self, d_model: int, num_heads: int, mlp_ratio: int = 3) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Linear(d_model * mlp_ratio, d_model),
        )

    def forward(self, tokens: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(tokens)
        attn_out, _ = self.attn(
            normed,
            normed,
            normed,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))
        return tokens


class ObjectCentricEncoder(nn.Module):
    """Encodes self vitals + visible object slots into a fixed-size latent vector."""

    def __init__(
        self,
        self_dim: int = SELF_STATE_DIM,
        entity_dim: int = ENTITY_FEAT_DIM,
        d_model: int = 192,
        latent_dim: int = 192,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.latent_dim = latent_dim

        self.self_proj = nn.Sequential(
            nn.Linear(self_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.entity_proj = nn.Sequential(
            nn.Linear(entity_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Learnable fallback slot guarantees at least one unmasked token when field of view is empty.
        self.null_entity = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.rel_layers = nn.ModuleList(
            [EntityEncoderLayer(d_model=d_model, num_heads=num_heads) for _ in range(num_layers)]
        )
        self.cross_norm = nn.LayerNorm(d_model)
        self.self_cross_attn = nn.MultiheadAttention(d_model, num_heads=num_heads, batch_first=True)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(
        self,
        self_state: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (latent_state [B, latent_dim], entity_tokens [B, M+1, d_model])."""
        bsz = self_state.shape[0]
        self_tok = self.self_proj(self_state).unsqueeze(1)  # (B, 1, D)
        ent_tok = self.entity_proj(entities)  # (B, M, D)

        null_tok = self.null_entity.expand(bsz, -1, -1)
        all_ent = torch.cat([null_tok, ent_tok], dim=1)  # (B, M+1, D)

        # key_padding_mask uses True = ignored. Null slot (index 0) is never masked.
        null_valid = torch.ones((bsz, 1), dtype=torch.bool, device=entity_mask.device)
        valid_mask = torch.cat([null_valid, entity_mask.bool()], dim=1)
        pad_mask = ~valid_mask

        for layer in self.rel_layers:
            all_ent = layer(all_ent, key_padding_mask=pad_mask)

        # Self attends over encoded visible entities.
        attended, _ = self.self_cross_attn(
            self.cross_norm(self_tok),
            self.cross_norm(all_ent),
            self.cross_norm(all_ent),
            key_padding_mask=pad_mask,
            need_weights=False,
        )
        valid_f = valid_mask.unsqueeze(-1).to(all_ent.dtype)
        mean_pool = (all_ent * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)

        combined = torch.cat([self_tok.squeeze(1), attended.squeeze(1), mean_pool], dim=-1)
        latent = self.out_proj(combined)
        return latent, all_ent
