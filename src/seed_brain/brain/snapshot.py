"""Portable BrainSnapshot for resuming living brain state across runs."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

SNAPSHOT_SCHEMA_VERSION = 1


@dataclass
class BrainSnapshot:
    """Serializable full state of a living Seed Brain."""

    lifetime_id: str
    step: int
    regime_name: str
    model_state: dict[str, torch.Tensor]
    module_topology: list[dict[str, Any]]
    fast_buffer: list[dict[str, Any]] = field(default_factory=list)
    memory_state: dict[str, Any] = field(default_factory=dict)
    plasticity_state: dict[str, Any] = field(default_factory=dict)
    drives_state: dict[str, float] = field(default_factory=dict)
    curiosity_state: dict[str, Any] = field(default_factory=dict)
    rng_state: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SNAPSHOT_SCHEMA_VERSION


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(rng_state: dict[str, Any]) -> None:
    """Restore RNG states captured by capture_rng_state."""
    if not rng_state:
        return
    if "python" in rng_state:
        random.setstate(rng_state["python"])
    if "numpy" in rng_state:
        np.random.set_state(rng_state["numpy"])
    if "torch_cpu" in rng_state:
        cpu_state = rng_state["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            torch.set_rng_state(cpu_state.cpu())
    if "torch_cuda_all" in rng_state and torch.cuda.is_available():
        cuda_states = rng_state["torch_cuda_all"]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])


def _move_tensors_to_cpu(obj: Any) -> Any:
    """Recursively detach and move any torch.Tensor values to CPU for portability."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _move_tensors_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_tensors_to_cpu(v) for v in obj]
    return obj


def save_snapshot(snapshot: BrainSnapshot, path: str | Path) -> Path:
    """Atomically write a BrainSnapshot (.pt) plus human-readable manifest (.json)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")

    payload = {
        "schema_version": snapshot.schema_version,
        "lifetime_id": snapshot.lifetime_id,
        "step": snapshot.step,
        "regime_name": snapshot.regime_name,
        "model_state": _move_tensors_to_cpu(snapshot.model_state),
        "module_topology": snapshot.module_topology,
        "fast_buffer": _move_tensors_to_cpu(snapshot.fast_buffer),
        "memory_state": _move_tensors_to_cpu(snapshot.memory_state),
        "plasticity_state": _move_tensors_to_cpu(snapshot.plasticity_state),
        "drives_state": snapshot.drives_state,
        "curiosity_state": snapshot.curiosity_state,
        "rng_state": _move_tensors_to_cpu(snapshot.rng_state),
        "metadata": snapshot.metadata,
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(target)

    manifest = {
        "schema_version": snapshot.schema_version,
        "lifetime_id": snapshot.lifetime_id,
        "step": snapshot.step,
        "regime_name": snapshot.regime_name,
        "num_modules": len(snapshot.module_topology),
        "module_ids": [m.get("module_id") for m in snapshot.module_topology],
        "fast_buffer_len": len(snapshot.fast_buffer),
        "drives_state": snapshot.drives_state,
        "metadata": snapshot.metadata,
    }
    manifest_path = target.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return target


def load_snapshot(path: str | Path) -> BrainSnapshot:
    """Load and validate a BrainSnapshot from disk."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"BrainSnapshot not found: {source}")

    # Snapshots store structured metadata, numpy RNG state, and tensors produced by this lab.
    payload = torch.load(source, map_location="cpu", weights_only=False)
    version = payload.get("schema_version")
    if version != SNAPSHOT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported BrainSnapshot schema_version={version}; expected {SNAPSHOT_SCHEMA_VERSION}"
        )

    return BrainSnapshot(
        schema_version=version,
        lifetime_id=payload["lifetime_id"],
        step=int(payload["step"]),
        regime_name=payload["regime_name"],
        model_state=payload["model_state"],
        module_topology=payload["module_topology"],
        fast_buffer=payload.get("fast_buffer", []),
        memory_state=payload.get("memory_state", {}),
        plasticity_state=payload.get("plasticity_state", {}),
        drives_state=payload.get("drives_state", {}),
        curiosity_state=payload.get("curiosity_state", {}),
        rng_state=payload.get("rng_state", {}),
        metadata=payload.get("metadata", {}),
    )
