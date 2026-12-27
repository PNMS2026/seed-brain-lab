"""Immutable homeostatic drives living outside editable network weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DriveConfig:
    """Fixed biological/homeostatic constants not modifiable by the brain."""

    safe_energy_threshold: float = 0.55
    safe_health_threshold: float = 0.70
    survival_mode_cutoff: float = 0.35
    food_reward: float = 1.6
    hazard_penalty: float = 1.2
    death_penalty: float = 2.0
    alive_bonus: float = 0.02
    homeostasis_delta_scale: float = 0.6


@dataclass(frozen=True)
class DriveTelemetry:
    """Step-level immutable drive readout."""

    reward: float
    survival_urgency: float
    play_curiosity_gate: float
    mode: str


class HomeostaticDrives:
    """Computes survival urgency, play gate, and immutable homeostatic reward."""

    def __init__(self, cfg: DriveConfig | None = None) -> None:
        self.cfg = cfg or DriveConfig()
        self.survival_steps = 0
        self.safe_explore_steps = 0

    def evaluate_state(self, energy: float, health: float) -> tuple[float, float, str]:
        """Compute (survival_urgency, play_curiosity_gate, mode_name)."""
        e_deficit = max(0.0, 1.0 - energy / max(1e-6, self.cfg.safe_energy_threshold))
        h_deficit = max(0.0, 1.0 - health / max(1e-6, self.cfg.safe_health_threshold))
        urgency = float(min(1.0, max(e_deficit, h_deficit)))
        play_gate = float(1.0 - urgency)
        mode = "SURVIVAL" if urgency >= self.cfg.survival_mode_cutoff else "SAFE_EXPLORE"
        return urgency, play_gate, mode

    def step_drive(
        self,
        prev_energy: float,
        prev_health: float,
        events: dict[str, Any],
    ) -> DriveTelemetry:
        """Evaluate immutable reward and update mode counters from world events."""
        energy = float(events["energy"])
        health = float(events["health"])
        urgency, play_gate, mode = self.evaluate_state(energy, health)

        if mode == "SURVIVAL":
            self.survival_steps += 1
        else:
            self.safe_explore_steps += 1

        reward = self.cfg.alive_bonus
        reward += float(events.get("ate_food", 0)) * self.cfg.food_reward
        reward += float(events.get("uncovered_cache", 0)) * (self.cfg.food_reward * 0.9)
        if events.get("hit_hazard", False):
            reward -= self.cfg.hazard_penalty
        if events.get("died", False):
            reward -= self.cfg.death_penalty

        # Smooth homeostatic shaping on net vital improvement.
        delta_vitals = (energy - prev_energy) + 1.2 * (health - prev_health)
        reward += self.cfg.homeostasis_delta_scale * delta_vitals

        return DriveTelemetry(
            reward=float(reward),
            survival_urgency=urgency,
            play_curiosity_gate=play_gate,
            mode=mode,
        )

    def export_state(self) -> dict[str, Any]:
        """Serialize counters for BrainSnapshot."""
        return {
            "survival_steps": self.survival_steps,
            "safe_explore_steps": self.safe_explore_steps,
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore counters from BrainSnapshot."""
        self.survival_steps = int(state.get("survival_steps", 0))
        self.safe_explore_steps = int(state.get("safe_explore_steps", 0))
