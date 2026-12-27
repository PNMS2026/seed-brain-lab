"""Configuration loading and hardware device resolution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml


@dataclass(frozen=True)
class SmokeConfig:
    """Configuration for the Stage 0 GPU and BrainSnapshot smoke test."""

    run_name: str = "local_smoke"
    seed: int = 42
    device: str = "auto"
    latent_dim: int = 64
    hidden_dim: int = 128
    num_modules: int = 3
    steps: int = 20
    snapshot_dir: str = "experiments/local_smoke"


def load_smoke_config(path: str | Path) -> SmokeConfig:
    """Load a SmokeConfig from a YAML file."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return SmokeConfig(**raw)


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve requested device string ('auto', 'cpu', 'cuda', 'cuda:0', etc.)."""
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev = torch.device(requested)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested ({requested}) but no CUDA device is available.")
    return dev


def gpu_inventory() -> list[dict[str, Any]]:
    """Return a structured summary of visible CUDA devices."""
    if not torch.cuda.is_available():
        return []
    devices: list[dict[str, Any]] = []
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        devices.append(
            {
                "index": idx,
                "name": props.name,
                "vram_mib": round(props.total_memory / (1024 * 1024)),
                "capability": f"{props.major}.{props.minor}",
            }
        )
    return devices
