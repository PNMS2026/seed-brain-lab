"""Sequential Physics & Object Rule-Shift Regimes (A -> B -> C) with zero task-ID labels."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from seed_brain.world.physics2d import (
    EntityType,
    Physics2DWorld,
    PhysicsWorldConfig,
    WorldObservation,
)


@dataclass(frozen=True)
class RegimeSpec:
    """Physical laws and observable environmental cues defining one world regime."""

    name: str
    drag: float
    accel_scale: float
    wind_x: float
    wind_y: float
    thrust_rot_deg: int  # 0 (normal), 180 (inverted), 90 (rotated)
    swap_food_and_hazard: bool
    cue_signal: float  # Observable environmental tint/signal on non-noisy entities


REGIME_A = RegimeSpec(
    name="regime_a_meadow",
    drag=0.14,
    accel_scale=5.2,
    wind_x=0.0,
    wind_y=0.0,
    thrust_rot_deg=0,
    swap_food_and_hazard=False,
    cue_signal=0.0,
)

REGIME_B = RegimeSpec(
    name="regime_b_inverted_ice",
    drag=0.04,
    accel_scale=4.8,
    wind_x=0.65,
    wind_y=-0.35,
    thrust_rot_deg=180,
    swap_food_and_hazard=False,
    cue_signal=0.70,
)

REGIME_C = RegimeSpec(
    name="regime_c_rotated_mud_swapped",
    drag=0.28,
    accel_scale=7.4,
    wind_x=-0.45,
    wind_y=0.45,
    thrust_rot_deg=90,
    swap_food_and_hazard=True,
    cue_signal=-0.70,
)

DEFAULT_REGIMES: dict[str, RegimeSpec] = {
    "A": REGIME_A,
    "B": REGIME_B,
    "C": REGIME_C,
}


class RegimePhysics2DWorld(Physics2DWorld):
    """Physics2DWorld supporting live regime switches without exposing task-ID labels."""

    def __init__(
        self,
        cfg: PhysicsWorldConfig | None = None,
        regime: RegimeSpec = REGIME_A,
        seed: int = 42,
    ) -> None:
        self._base_cfg = cfg or PhysicsWorldConfig()
        self.regime = regime
        effective_cfg = replace(
            self._base_cfg, drag=regime.drag, accel_scale=regime.accel_scale
        )
        super().__init__(cfg=effective_cfg, seed=seed)
        self._apply_regime_cues()

    def set_regime(self, regime: RegimeSpec) -> None:
        """Switch physical laws and observable entity cues dynamically mid-lifetime."""
        self.regime = regime
        self.cfg = replace(self._base_cfg, drag=regime.drag, accel_scale=regime.accel_scale)
        self._apply_regime_cues()

    def _apply_regime_cues(self) -> None:
        """Set non-noisy entity cues and swap observable food/hazard appearance in Regime C."""
        if self.regime.swap_food_and_hazard:
            self.etype[self._food_slice] = EntityType.HAZARD
            self.etype[self._hazard_slice] = EntityType.FOOD
        else:
            self.etype[self._food_slice] = EntityType.FOOD
            self.etype[self._hazard_slice] = EntityType.HAZARD
        non_noisy_mask = (self.etype != EntityType.SELF) & (self.etype != EntityType.NOISY_TV)
        self.signal[non_noisy_mask] = self.regime.cue_signal

    def reset(self, seed: int | None = None) -> WorldObservation:
        super().reset(seed=seed)
        self._apply_regime_cues()
        return self.observe()

    def _transform_action(self, act: np.ndarray) -> np.ndarray:
        """Apply regime's motor coordinate frame (0, 90, or 180 deg)."""
        ax, ay = float(act[0]), float(act[1])
        if self.regime.thrust_rot_deg == 180:
            return np.array([-ax, -ay], dtype=np.float32)
        if self.regime.thrust_rot_deg == 90:
            return np.array([-ay, ax], dtype=np.float32)
        return act

    def _external_acceleration(self) -> np.ndarray:
        return np.array([self.regime.wind_x, self.regime.wind_y], dtype=np.float32)

    def _post_step_update(self) -> None:
        self._apply_regime_cues()
        self._randomize_noisy_tv()
