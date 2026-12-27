"""Multi-agent 2D continuous physics world with cooperative heavy objects and discrete signaling."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum
import time
from typing import Any

import numpy as np

from seed_brain.world.regimes import REGIME_A, RegimeSpec

MA_NUM_ENTITY_TYPES = 8
MA_SELF_STATE_DIM = 8
MA_ENTITY_FEAT_DIM = MA_NUM_ENTITY_TYPES + 6  # one_hot(8) + dx, dy, dvx, dvy, radius, signal


class MAEntityType(IntEnum):
    """Discrete entity categories perceived in the multi-agent 2D sandbox."""

    SELF = 0
    FOOD = 1
    HAZARD = 2
    OBSTACLE = 3
    BLOCK = 4
    NOISY_TV = 5
    PEER = 6
    HEAVY_BLOCK = 7


@dataclass(frozen=True)
class MultiAgentWorldConfig:
    """Configuration for the multi-agent cooperative sandbox and discrete channel."""

    num_agents: int = 2
    sig_vocab: int = 6
    world_size: float = 9.4
    vision_radius: float = 2.65
    peer_vision_radius: float = 2.65
    comm_radius: float = 24.0
    close_sense_radius: float = 2.25
    max_visible_entities: int = 20
    dt: float = 0.1
    drag: float = 0.14
    heavy_drag: float = 0.25
    accel_scale: float = 5.4
    max_speed: float = 4.5
    self_radius: float = 0.55
    heavy_radius: float = 0.95
    num_food: int = 8
    num_hazards: int = 2
    num_obstacles: int = 2
    num_noisy_tv: int = 1
    num_heavy_blocks: int = 1
    min_coop_agents: int = 2
    solo_heavy_inv_mass: float = 0.02
    coop_heavy_inv_mass: float = 0.65
    heavy_push_threshold: float = 0.55
    heavy_coop_charge_steps: int = 1
    heavy_contact_margin: float = 0.85
    heavy_cooldown_steps: int = 6
    energy_decay_per_step: float = 0.0046
    heavy_brace_decay_mult: float = 0.25
    move_energy_cost: float = 0.0004
    food_energy_gain: float = 0.25
    food_health_gain: float = 0.06
    coop_energy_gain: float = 0.75
    coop_health_gain: float = 0.30
    hazard_health_damage: float = 0.14
    hazard_energy_damage: float = 0.04
    hazard_cooldown_steps: int = 8
    max_episode_steps: int = 1200
    near_entity_radius: float = 2.0
    mute_channel: bool = False
    scramble_signals: bool = False
    solo_ablation: bool = False


@dataclass
class MultiAgentObservation:
    """Egocentric observation for one agent including discrete peer signal slots."""

    self_state: np.ndarray  # shape: (MA_SELF_STATE_DIM,)
    entities: np.ndarray  # shape: (max_visible_entities, MA_ENTITY_FEAT_DIM)
    entity_mask: np.ndarray  # shape: (max_visible_entities,), bool
    peer_signals: np.ndarray  # shape: (max(1, num_agents - 1), sig_vocab), float32
    peer_mask: np.ndarray  # shape: (max(1, num_agents - 1),), bool


class MultiAgentPhysics2DWorld:
    """Co-evolving 2-4 brain 2D arena requiring joint action and emergent signaling."""

    def __init__(
        self,
        cfg: MultiAgentWorldConfig | None = None,
        regime: RegimeSpec = REGIME_A,
        seed: int = 42,
    ) -> None:
        base_cfg = cfg or MultiAgentWorldConfig()
        if not (2 <= base_cfg.num_agents <= 4):
            raise ValueError(f"num_agents must be in [2, 4], got {base_cfg.num_agents}")
        if base_cfg.sig_vocab < 2:
            raise ValueError(f"sig_vocab must be >= 2, got {base_cfg.sig_vocab}")

        self._base_cfg = base_cfg
        self.regime = regime
        self.cfg = replace(base_cfg, drag=regime.drag, accel_scale=regime.accel_scale)
        self.rng = np.random.default_rng(seed)

        n = self.cfg.num_agents
        self.total_entities = (
            n
            + self.cfg.num_obstacles
            + self.cfg.num_hazards
            + self.cfg.num_heavy_blocks
            + self.cfg.num_noisy_tv
            + self.cfg.num_food
        )
        self.pos = np.zeros((self.total_entities, 2), dtype=np.float32)
        self.vel = np.zeros((self.total_entities, 2), dtype=np.float32)
        self.radius = np.zeros(self.total_entities, dtype=np.float32)
        self.inv_mass = np.zeros(self.total_entities, dtype=np.float32)
        self.etype = np.zeros(self.total_entities, dtype=np.int32)
        self.signal = np.zeros(self.total_entities, dtype=np.float32)

        self._init_static_descriptors()

        self.energy = np.ones(n, dtype=np.float32)
        self.health = np.ones(n, dtype=np.float32)
        self.hazard_cooldown = np.zeros(n, dtype=np.int32)
        self.agent_signals = np.zeros(n, dtype=np.int64)
        self.sig_perm = np.arange(self.cfg.sig_vocab, dtype=np.int64)

        nb = max(1, self.cfg.num_heavy_blocks)
        self.heavy_anchor = np.zeros((nb, 2), dtype=np.float32)
        self.heavy_cooldown = np.zeros(nb, dtype=np.int32)
        self.heavy_charge = np.zeros(nb, dtype=np.int32)
        self.active_heavy_idx = 0
        self.primed_discovery_claimed = np.zeros(n, dtype=bool)

        self.episode_steps = 0
        self.total_steps = 0
        self.reset()

    def _init_static_descriptors(self) -> None:
        idx = 0
        n = self.cfg.num_agents
        for _ in range(n):
            self.etype[idx] = MAEntityType.PEER
            self.radius[idx] = self.cfg.self_radius
            self.inv_mass[idx] = 1.0
            idx += 1
        self._agent_slice = slice(0, n)

        o_start = idx
        for _ in range(self.cfg.num_obstacles):
            self.etype[idx] = MAEntityType.OBSTACLE
            self.radius[idx] = 0.95
            self.inv_mass[idx] = 0.0
            idx += 1
        self._obstacle_slice = slice(o_start, idx)

        h_start = idx
        for _ in range(self.cfg.num_hazards):
            self.etype[idx] = MAEntityType.HAZARD
            self.radius[idx] = 0.68
            self.inv_mass[idx] = 0.0
            idx += 1
        self._hazard_slice = slice(h_start, idx)

        hb_start = idx
        for _ in range(self.cfg.num_heavy_blocks):
            self.etype[idx] = MAEntityType.HEAVY_BLOCK
            self.radius[idx] = self.cfg.heavy_radius
            self.inv_mass[idx] = self.cfg.solo_heavy_inv_mass
            idx += 1
        self._heavy_slice = slice(hb_start, idx)

        n_start = idx
        for _ in range(self.cfg.num_noisy_tv):
            self.etype[idx] = MAEntityType.NOISY_TV
            self.radius[idx] = 0.60
            self.inv_mass[idx] = 0.0
            idx += 1
        self._noisy_slice = slice(n_start, idx)

        f_start = idx
        for _ in range(self.cfg.num_food):
            self.etype[idx] = MAEntityType.FOOD
            self.radius[idx] = 0.52
            self.inv_mass[idx] = 0.0
            idx += 1
        self._food_slice = slice(f_start, idx)

    def set_regime(self, regime: RegimeSpec) -> None:
        """Switch physical rules dynamically without passing explicit task-ID tokens."""
        self.regime = regime
        self.cfg = replace(self._base_cfg, drag=regime.drag, accel_scale=regime.accel_scale)
        self._apply_regime_cues()

    def set_ablation_modes(
        self,
        mute_channel: bool | None = None,
        scramble_signals: bool | None = None,
        solo_ablation: bool | None = None,
    ) -> None:
        """Toggle controlled evaluation ablations while reusing identical world mechanics."""
        updates: dict[str, Any] = {}
        if mute_channel is not None:
            updates["mute_channel"] = mute_channel
        if scramble_signals is not None:
            updates["scramble_signals"] = scramble_signals
        if solo_ablation is not None:
            updates["solo_ablation"] = solo_ablation
        if updates:
            self._base_cfg = replace(self._base_cfg, **updates)
            self.cfg = replace(self.cfg, **updates)

    def _apply_regime_cues(self) -> None:
        if self.regime.swap_food_and_hazard:
            self.etype[self._food_slice] = MAEntityType.HAZARD
            self.etype[self._hazard_slice] = MAEntityType.FOOD
        else:
            self.etype[self._food_slice] = MAEntityType.FOOD
            self.etype[self._hazard_slice] = MAEntityType.HAZARD

        non_noisy_slices = (
            self._obstacle_slice,
            self._hazard_slice,
            self._heavy_slice,
            self._food_slice,
        )
        for sl in non_noisy_slices:
            self.signal[sl] = self.regime.cue_signal

    def _transform_action(self, act: np.ndarray) -> np.ndarray:
        rot = self.regime.thrust_rot_deg
        if rot == 180:
            return -act
        if rot == 90:
            return np.stack([-act[..., 1], act[..., 0]], axis=-1).astype(np.float32)
        return act

    def _sample_clear_position(
        self,
        radius: float,
        skip_idx: int | None = None,
        avoid_indices: list[int] | None = None,
        min_avoid_dist: float = 0.0,
    ) -> np.ndarray:
        margin = radius + 0.55
        low = margin
        high = self.cfg.world_size - margin
        other_mask = np.ones(self.total_entities, dtype=bool)
        if skip_idx is not None:
            other_mask[skip_idx] = False
        other_pos = self.pos[other_mask]
        min_dists = self.radius[other_mask] + radius + 0.40
        best_cand = self.rng.uniform(low, high, size=2).astype(np.float32)
        best_score = -1e9
        for _ in range(64):
            cand = self.rng.uniform(low, high, size=2).astype(np.float32)
            dists = np.linalg.norm(other_pos - cand, axis=1)
            clear = bool(np.all(dists >= min_dists))
            far_ok = True
            min_a = float(np.min(dists))
            if avoid_indices and min_avoid_dist > 0.0:
                a_dists = np.linalg.norm(self.pos[avoid_indices] - cand, axis=1)
                min_a = float(np.min(a_dists))
                far_ok = bool(np.all(a_dists >= min_avoid_dist))
            if clear and far_ok:
                return cand
            if min_a > best_score:
                best_score = min_a
                best_cand = cand
        return best_cand

    def reset(self, seed: int | None = None) -> list[MultiAgentObservation]:
        """Reset positions, vitals, heavy cooperative blocks, and communication channel."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.vel.fill(0.0)
        self.signal.fill(0.0)
        self.agent_signals.fill(0)
        # Derangement ensures scrambled tokens systematically swap meanings without IID dithering.
        perm = np.arange(self.cfg.sig_vocab, dtype=np.int64)
        for _ in range(16):
            cand = self.rng.permutation(self.cfg.sig_vocab).astype(np.int64)
            if not np.any(cand == perm):
                perm = cand
                break
        else:
            perm = np.roll(perm, 1)
        self.sig_perm = perm

        placed: list[int] = []
        heavy_list = list(range(*self._heavy_slice.indices(self.total_entities)))
        order = (
            list(range(*self._obstacle_slice.indices(self.total_entities)))
            + list(range(*self._hazard_slice.indices(self.total_entities)))
            + heavy_list
            + list(range(*self._noisy_slice.indices(self.total_entities)))
            + list(range(*self._agent_slice.indices(self.total_entities)))
            + list(range(*self._food_slice.indices(self.total_entities)))
        )

        half_w = self.cfg.world_size * (0.36 if len(heavy_list) >= 3 else 0.45)
        for i in order:
            r = float(self.radius[i])
            low = r + 0.55
            high = self.cfg.world_size - low
            chosen = self.rng.uniform(low, high, size=2).astype(np.float32)
            placed_heavy = [p for p in placed if p in heavy_list]
            if placed:
                placed_pos = self.pos[placed]
                placed_r = self.radius[placed]
                for _ in range(64):
                    if len(heavy_list) == 2 and i in heavy_list:
                        x_lo = low if i == heavy_list[0] else self.cfg.world_size * 0.58
                        x_hi = self.cfg.world_size * 0.42 if i == heavy_list[0] else high
                        cand = np.array(
                            [self.rng.uniform(x_lo, x_hi), self.rng.uniform(low, high)],
                            dtype=np.float32,
                        )
                    else:
                        cand = self.rng.uniform(low, high, size=2).astype(np.float32)
                    dists = np.linalg.norm(placed_pos - cand, axis=1)
                    if not np.all(dists >= placed_r + r + 0.40):
                        continue
                    if i in heavy_list and placed_heavy:
                        h_dists = np.linalg.norm(self.pos[placed_heavy] - cand, axis=1)
                        if float(np.min(h_dists)) < half_w:
                            continue
                    # Separate initial agent spawns slightly so signaling is actually useful
                    if i < self.cfg.num_agents and any(p < self.cfg.num_agents for p in placed):
                        a_placed = [p for p in placed if p < self.cfg.num_agents]
                        a_dists = np.linalg.norm(self.pos[a_placed] - cand, axis=1)
                        if float(np.min(a_dists)) < self.cfg.vision_radius * 0.85:
                            continue
                    chosen = cand
                    break
            self.pos[i] = chosen
            placed.append(i)

        self.energy.fill(0.85)
        self.health.fill(1.0)
        self.hazard_cooldown.fill(0)
        self.episode_steps = 0

        if self.cfg.num_heavy_blocks > 0:
            self.heavy_anchor[:] = self.pos[self._heavy_slice]
            self.heavy_cooldown.fill(0)
            self.heavy_charge.fill(0)
            self.active_heavy_idx = int(self.rng.integers(0, self.cfg.num_heavy_blocks))
        self.primed_discovery_claimed.fill(False)

        self._apply_regime_cues()
        self._randomize_noisy_tv()
        return self.observe_all()

    def _randomize_noisy_tv(self) -> None:
        n_tv = self.cfg.num_noisy_tv
        if n_tv > 0:
            self.signal[self._noisy_slice] = self.rng.uniform(-1.0, 1.0, size=n_tv).astype(
                np.float32
            )

    def _clamp_walls(self, idx: int, bounce: float = 0.35) -> None:
        r = float(self.radius[idx])
        hi = self.cfg.world_size - r
        for axis in (0, 1):
            if self.pos[idx, axis] < r:
                self.pos[idx, axis] = r
                if self.vel[idx, axis] < 0.0:
                    self.vel[idx, axis] *= -bounce
            elif self.pos[idx, axis] > hi:
                self.pos[idx, axis] = hi
                if self.vel[idx, axis] > 0.0:
                    self.vel[idx, axis] *= -bounce

    def _resolve_static_collision(self, mover_idx: int, static_idx: int) -> bool:
        delta = self.pos[mover_idx] - self.pos[static_idx]
        dist_sq = float(delta[0] * delta[0] + delta[1] * delta[1])
        min_dist = float(self.radius[mover_idx] + self.radius[static_idx])
        if dist_sq >= min_dist * min_dist:
            return False
        dist = float(np.sqrt(dist_sq))
        normal = np.array([1.0, 0.0], dtype=np.float32) if dist < 1e-6 else (delta / dist)
        self.pos[mover_idx] += normal * (min_dist - dist)
        vn = float(np.dot(self.vel[mover_idx], normal))
        if vn < 0.0:
            self.vel[mover_idx] -= 1.2 * vn * normal
        return True

    def _resolve_dynamic_collision(
        self, a: int, b: int, inv_mass_a: float | None = None, inv_mass_b: float | None = None
    ) -> bool:
        delta = self.pos[b] - self.pos[a]
        dist_sq = float(delta[0] * delta[0] + delta[1] * delta[1])
        min_dist = float(self.radius[a] + self.radius[b])
        if dist_sq >= min_dist * min_dist:
            return False
        dist = float(np.sqrt(dist_sq))
        normal = np.array([1.0, 0.0], dtype=np.float32) if dist < 1e-6 else (delta / dist)
        overlap = min_dist - dist
        inv_a = float(self.inv_mass[a] if inv_mass_a is None else inv_mass_a)
        inv_b = float(self.inv_mass[b] if inv_mass_b is None else inv_mass_b)
        inv_sum = inv_a + inv_b
        if inv_sum <= 0.0:
            return False

        self.pos[a] -= normal * (overlap * (inv_a / inv_sum))
        self.pos[b] += normal * (overlap * (inv_b / inv_sum))

        rel_vel = self.vel[b] - self.vel[a]
        vel_along_normal = float(np.dot(rel_vel, normal))
        if vel_along_normal < 0.0:
            impulse_mag = -(1.2 * vel_along_normal) / inv_sum
            impulse = impulse_mag * normal
            self.vel[a] -= impulse * inv_a
            self.vel[b] += impulse * inv_b
        return True

    def step(
        self, actions: np.ndarray, signals: np.ndarray | None = None
    ) -> tuple[list[MultiAgentObservation], dict[str, Any]]:
        """Advance multi-agent physics and discrete communication by one step."""
        n = self.cfg.num_agents
        act = np.clip(np.asarray(actions, dtype=np.float32).reshape(n, 2), -1.0, 1.0)
        eff_act = self._transform_action(act)

        if signals is None:
            sig = np.zeros(n, dtype=np.int64)
        else:
            sig = np.clip(np.asarray(signals, dtype=np.int64).reshape(n), 0, self.cfg.sig_vocab - 1)
        if self.cfg.scramble_signals:
            sig = self.sig_perm[sig]
        self.agent_signals[:] = sig

        # In solo_ablation mode, freeze peers away so agent 0 operates solo.
        active_agent_limit = 1 if self.cfg.solo_ablation else n

        wind = np.array([self.regime.wind_x, self.regime.wind_y], dtype=np.float32)
        for a in range(active_agent_limit):
            self.vel[a] = (
                self.vel[a] * (1.0 - self.cfg.drag)
                + eff_act[a] * (self.cfg.accel_scale * self.cfg.dt)
                + wind * self.cfg.dt
            )
            sp = float(np.linalg.norm(self.vel[a]))
            if sp > self.cfg.max_speed:
                self.vel[a] *= self.cfg.max_speed / sp
            self.pos[a] += self.vel[a] * self.cfg.dt
            self._clamp_walls(a)

        if self.cfg.solo_ablation and n > 1:
            self.vel[1:n] = 0.0

        heavy_indices = list(range(*self._heavy_slice.indices(self.total_entities)))
        if heavy_indices:
            self.vel[self._heavy_slice] *= 1.0 - self.cfg.heavy_drag
            for h_idx in heavy_indices:
                self.pos[h_idx] += self.vel[h_idx] * self.cfg.dt
                self._clamp_walls(h_idx)

        # Agent <-> Agent collisions
        for i in range(active_agent_limit):
            for j in range(i + 1, active_agent_limit):
                self._resolve_dynamic_collision(i, j)

        # Count simultaneous cooperative engagement per heavy block before resolving block impulse
        engaged_agents_per_block: list[list[int]] = []
        solo_heavy_contacts = np.zeros(n, dtype=np.int32)
        dud_heavy_contacts = np.zeros(n, dtype=np.int32)
        for local_b, h_idx in enumerate(heavy_indices):
            contact_r = self.cfg.self_radius + self.cfg.heavy_radius + self.cfg.heavy_contact_margin
            engaged: list[int] = []
            for a in range(active_agent_limit):
                if float(np.linalg.norm(self.pos[a] - self.pos[h_idx])) <= contact_r:
                    engaged.append(a)
            engaged_agents_per_block.append(engaged)
            is_primed_b = (local_b == self.active_heavy_idx) and (self.heavy_cooldown[local_b] == 0)
            eff_inv_mass = (
                self.cfg.coop_heavy_inv_mass
                if len(engaged) >= self.cfg.min_coop_agents
                else self.cfg.solo_heavy_inv_mass
            )
            for a in range(active_agent_limit):
                collided = self._resolve_dynamic_collision(
                    a, h_idx, inv_mass_a=1.0, inv_mass_b=eff_inv_mass
                )
                if collided and len(engaged) < self.cfg.min_coop_agents:
                    solo_heavy_contacts[a] += 1
                if collided and not is_primed_b:
                    dud_heavy_contacts[a] += 1

        # Static obstacles
        for o_idx in range(*self._obstacle_slice.indices(self.total_entities)):
            for a in range(active_agent_limit):
                self._resolve_static_collision(a, o_idx)
            for h_idx in heavy_indices:
                self._resolve_static_collision(h_idx, o_idx)
                self._clamp_walls(h_idx)
        for a in range(active_agent_limit):
            self._clamp_walls(a)

        # Evaluate cooperative heavy block unlocks
        agent_coop_unlocks = np.zeros(n, dtype=np.int32)
        agent_primed_discovery = np.zeros(n, dtype=np.int32)
        near_active_heavy = np.zeros(n, dtype=bool)
        total_coop_unlocks = 0

        for local_b, h_idx in enumerate(heavy_indices):
            if self.heavy_cooldown[local_b] > 0:
                self.heavy_cooldown[local_b] -= 1
                self.heavy_charge[local_b] = 0
                continue
            is_primed = local_b == self.active_heavy_idx
            engaged = engaged_agents_per_block[local_b]
            for a in range(active_agent_limit):
                d = float(np.linalg.norm(self.pos[a] - self.pos[h_idx]))
                if is_primed and d <= self.cfg.close_sense_radius:
                    near_active_heavy[a] = True
                    if not self.primed_discovery_claimed[a]:
                        self.primed_discovery_claimed[a] = True
                        agent_primed_discovery[a] += 1

            if is_primed and len(engaged) >= self.cfg.min_coop_agents:
                self.heavy_charge[local_b] += 1
                disp = float(np.linalg.norm(self.pos[h_idx] - self.heavy_anchor[local_b]))
                if (
                    self.heavy_charge[local_b] >= self.cfg.heavy_coop_charge_steps
                    or disp >= self.cfg.heavy_push_threshold
                ):
                    total_coop_unlocks += 1
                    for a in range(active_agent_limit):
                        d = float(np.linalg.norm(self.pos[a] - self.pos[h_idx]))
                        if a in engaged or d <= self.cfg.close_sense_radius:
                            self.energy[a] = min(1.0, float(self.energy[a]) + self.cfg.coop_energy_gain)
                            self.health[a] = min(1.0, float(self.health[a]) + self.cfg.coop_health_gain)
                            agent_coop_unlocks[a] += 1
                    # Respawn unlocked heavy block far from peers and rotate active heavy block
                    other_h = [idx2 for idx2 in heavy_indices if idx2 != h_idx]
                    self.pos[h_idx] = self._sample_clear_position(
                        float(self.radius[h_idx]),
                        skip_idx=h_idx,
                        avoid_indices=other_h,
                        min_avoid_dist=self.cfg.world_size * 0.42,
                    )
                    self.vel[h_idx] = 0.0
                    self.heavy_anchor[local_b] = self.pos[h_idx]
                    self.heavy_charge[local_b] = 0
                    self.heavy_cooldown[local_b] = self.cfg.heavy_cooldown_steps
                    if len(heavy_indices) > 1:
                        self.active_heavy_idx = (local_b + 1) % len(heavy_indices)
                    self.primed_discovery_claimed.fill(False)
            else:
                self.heavy_charge[local_b] = max(0, int(self.heavy_charge[local_b]) - 1)

        # Beneficial & Hazard interactions (respects Regime C swap)
        good_slice, bad_slice = (
            (self._hazard_slice, self._food_slice)
            if self.regime.swap_food_and_hazard
            else (self._food_slice, self._hazard_slice)
        )
        ate_food = np.zeros(n, dtype=np.int32)
        hit_hazard = np.zeros(n, dtype=bool)
        for a in range(active_agent_limit):
            self_r = float(self.radius[a])
            for f_idx in range(*good_slice.indices(self.total_entities)):
                if float(np.linalg.norm(self.pos[a] - self.pos[f_idx])) <= (
                    self_r + float(self.radius[f_idx])
                ):
                    ate_food[a] += 1
                    self.energy[a] = min(1.0, float(self.energy[a]) + self.cfg.food_energy_gain)
                    self.health[a] = min(1.0, float(self.health[a]) + self.cfg.food_health_gain)
                    self.pos[f_idx] = self._sample_clear_position(
                        float(self.radius[f_idx]), skip_idx=f_idx
                    )

            if self.hazard_cooldown[a] > 0:
                self.hazard_cooldown[a] -= 1
            for h_idx in range(*bad_slice.indices(self.total_entities)):
                delta = self.pos[a] - self.pos[h_idx]
                d = float(np.linalg.norm(delta))
                min_d = self_r + float(self.radius[h_idx])
                if d <= min_d:
                    hit_hazard[a] = True
                    normal = np.array([1.0, 0.0], dtype=np.float32) if d < 1e-6 else (delta / d)
                    self.vel[a] += normal * 2.5
                    self.pos[a] += normal * max(0.05, min_d - d)
                    if self.hazard_cooldown[a] == 0:
                        self.health[a] = max(0.0, float(self.health[a]) - self.cfg.hazard_health_damage)
                        self.energy[a] = max(0.0, float(self.energy[a]) - self.cfg.hazard_energy_damage)
                        self.hazard_cooldown[a] = self.cfg.hazard_cooldown_steps

            effort = float(np.linalg.norm(act[a]))
            decay_mult = self.cfg.heavy_brace_decay_mult if near_active_heavy[a] else 1.0
            self.energy[a] = max(
                0.0,
                float(self.energy[a])
                - self.cfg.energy_decay_per_step * decay_mult
                - effort * self.cfg.move_energy_cost,
            )

        self._apply_regime_cues()
        self._randomize_noisy_tv()

        self.episode_steps += 1
        self.total_steps += 1

        died_agents = (self.energy[:active_agent_limit] <= 0.0) | (
            self.health[:active_agent_limit] <= 0.0
        )
        died = bool(np.any(died_agents))
        timed_out = self.episode_steps >= self.cfg.max_episode_steps

        info: dict[str, Any] = {
            "ate_food": ate_food,
            "hit_hazard": hit_hazard,
            "agent_coop_unlocks": agent_coop_unlocks,
            "agent_primed_discovery": agent_primed_discovery,
            "solo_heavy_contacts": solo_heavy_contacts,
            "dud_heavy_contacts": dud_heavy_contacts,
            "near_active_heavy": near_active_heavy.copy(),
            "total_coop_unlocks": total_coop_unlocks,
            "died": died,
            "died_agents": died_agents,
            "timed_out": timed_out,
            "energy": self.energy.copy(),
            "health": self.health.copy(),
            "agent_signals": self.agent_signals.copy(),
            "episode_steps": self.episode_steps,
            "total_steps": self.total_steps,
        }
        return self.observe_all(near_active_heavy=near_active_heavy), info

    def _compute_near_active_heavy(self) -> np.ndarray:
        n = self.cfg.num_agents
        res = np.zeros(n, dtype=bool)
        if self.cfg.num_heavy_blocks <= 0:
            return res
        h_idx = self._heavy_slice.start + self.active_heavy_idx
        if self.heavy_cooldown[self.active_heavy_idx] > 0:
            return res
        for a in range(n):
            if float(np.linalg.norm(self.pos[a] - self.pos[h_idx])) <= self.cfg.close_sense_radius:
                res[a] = True
        return res

    def observe_all(self, near_active_heavy: np.ndarray | None = None) -> list[MultiAgentObservation]:
        """Build egocentric observations and discrete peer signal arrays for all agents."""
        if near_active_heavy is None:
            near_active_heavy = self._compute_near_active_heavy()
        w = self.cfg.world_size
        v_max = self.cfg.max_speed
        vr = self.cfg.vision_radius
        max_m = self.cfg.max_visible_entities
        n = self.cfg.num_agents
        p_slots = max(1, n - 1)
        active_h_ent = (
            (self._heavy_slice.start + self.active_heavy_idx)
            if (self.cfg.num_heavy_blocks > 0 and self.heavy_cooldown[self.active_heavy_idx] == 0)
            else -1
        )

        obs_list: list[MultiAgentObservation] = []
        for a in range(n):
            safe_fed = 1.0 if (self.energy[a] >= 0.55 and self.health[a] >= 0.70) else 0.0
            self_state = np.array(
                [
                    self.pos[a, 0] / w,
                    self.pos[a, 1] / w,
                    self.vel[a, 0] / v_max,
                    self.vel[a, 1] / v_max,
                    float(self.energy[a]),
                    float(self.health[a]),
                    safe_fed,
                    1.0 if near_active_heavy[a] else 0.0,
                ],
                dtype=np.float32,
            )

            entities = np.zeros((max_m, MA_ENTITY_FEAT_DIM), dtype=np.float32)
            mask = np.zeros(max_m, dtype=bool)
            cand_indices: list[int] = []
            cand_dists: list[float] = []
            for e_i in range(self.total_entities):
                if e_i == a:
                    continue
                if self.cfg.solo_ablation and e_i < n:
                    continue
                d = float(np.linalg.norm(self.pos[e_i] - self.pos[a]))
                max_sight = self.cfg.peer_vision_radius if e_i < n else vr
                if d <= max_sight:
                    cand_indices.append(e_i)
                    cand_dists.append(d)

            if len(cand_indices) > max_m:
                order = np.argsort(cand_dists)[:max_m]
                cand_indices = [cand_indices[k] for k in order]
                cand_dists = [cand_dists[k] for k in order]

            for slot, (e_i, d) in enumerate(zip(cand_indices, cand_dists)):
                t = int(self.etype[e_i])
                entities[slot, t] = 1.0
                entities[slot, MA_NUM_ENTITY_TYPES + 0] = (self.pos[e_i, 0] - self.pos[a, 0]) / vr
                entities[slot, MA_NUM_ENTITY_TYPES + 1] = (self.pos[e_i, 1] - self.pos[a, 1]) / vr
                entities[slot, MA_NUM_ENTITY_TYPES + 2] = (self.vel[e_i, 0] - self.vel[a, 0]) / v_max
                entities[slot, MA_NUM_ENTITY_TYPES + 3] = (self.vel[e_i, 1] - self.vel[a, 1]) / v_max
                entities[slot, MA_NUM_ENTITY_TYPES + 4] = float(self.radius[e_i]) / 2.0

                sig_feat = float(self.signal[e_i])
                if e_i < n:
                    # Physical Peer slot omits emitted signal when muted.
                    sig_feat = (
                        0.0
                        if self.cfg.mute_channel
                        else (float(self.agent_signals[e_i]) + 1.0) / float(self.cfg.sig_vocab)
                    )
                elif e_i == active_h_ent and d <= self.cfg.close_sense_radius:
                    sig_feat = 1.0
                entities[slot, MA_NUM_ENTITY_TYPES + 5] = sig_feat
                mask[slot] = True

            peer_signals = np.zeros((p_slots, self.cfg.sig_vocab), dtype=np.float32)
            peer_mask = np.zeros(p_slots, dtype=bool)
            if not self.cfg.mute_channel and not self.cfg.solo_ablation:
                slot = 0
                for j in range(n):
                    if j == a:
                        continue
                    dist_peer = float(np.linalg.norm(self.pos[j] - self.pos[a]))
                    if dist_peer <= self.cfg.comm_radius:
                        tok = int(self.agent_signals[j])
                        peer_signals[slot, tok] = 1.0
                        peer_mask[slot] = True
                    slot += 1

            obs_list.append(
                MultiAgentObservation(
                    self_state=self_state,
                    entities=entities,
                    entity_mask=mask,
                    peer_signals=peer_signals,
                    peer_mask=peer_mask,
                )
            )
        return obs_list


class VectorMultiAgentWorld:
    """Vectorized batch wrapper managing E parallel MultiAgentPhysics2DWorld arenas."""

    def __init__(
        self,
        num_envs: int,
        cfg: MultiAgentWorldConfig | None = None,
        regime: RegimeSpec = REGIME_A,
        seed: int = 42,
    ) -> None:
        self.num_envs = num_envs
        self.cfg = cfg or MultiAgentWorldConfig()
        self.envs = [
            MultiAgentPhysics2DWorld(cfg=self.cfg, regime=regime, seed=seed + e * 97)
            for e in range(num_envs)
        ]

    def set_regime(self, regime: RegimeSpec) -> None:
        for env in self.envs:
            env.set_regime(regime)

    def reset_all(self, seed_offset: int | None = None) -> dict[str, np.ndarray]:
        batch_obs = [
            env.reset(seed=None if seed_offset is None else seed_offset + e * 101)
            for e, env in enumerate(self.envs)
        ]
        return self._stack_obs(batch_obs)

    def step_all(
        self, actions: np.ndarray, signals: np.ndarray
    ) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        """Step all E arenas given actions (E, N, 2) and signals (E, N)."""
        next_obs_list: list[list[MultiAgentObservation]] = []
        infos: list[dict[str, Any]] = []
        for e, env in enumerate(self.envs):
            obs_e, info_e = env.step(actions[e], signals[e])
            if info_e["died"] or info_e["timed_out"]:
                obs_e = env.reset()
            next_obs_list.append(obs_e)
            infos.append(info_e)
        return self._stack_obs(next_obs_list), infos

    @staticmethod
    def _stack_obs(batch_obs: list[list[MultiAgentObservation]]) -> dict[str, np.ndarray]:
        e_count = len(batch_obs)
        n_count = len(batch_obs[0])
        s0 = batch_obs[0][0]
        self_arr = np.empty((e_count, n_count, s0.self_state.shape[0]), dtype=np.float32)
        ent_arr = np.empty((e_count, n_count, *s0.entities.shape), dtype=np.float32)
        mask_arr = np.empty((e_count, n_count, *s0.entity_mask.shape), dtype=bool)
        psig_arr = np.empty((e_count, n_count, *s0.peer_signals.shape), dtype=np.float32)
        pmask_arr = np.empty((e_count, n_count, *s0.peer_mask.shape), dtype=bool)
        for e in range(e_count):
            for a in range(n_count):
                ob = batch_obs[e][a]
                self_arr[e, a] = ob.self_state
                ent_arr[e, a] = ob.entities
                mask_arr[e, a] = ob.entity_mask
                psig_arr[e, a] = ob.peer_signals
                pmask_arr[e, a] = ob.peer_mask
        return {
            "self_state": self_arr,
            "entities": ent_arr,
            "entity_mask": mask_arr,
            "peer_signals": psig_arr,
            "peer_mask": pmask_arr,
        }


def benchmark_multi_agent_world(steps: int = 3000, num_agents: int = 2, seed: int = 42) -> float:
    """Measure MultiAgentPhysics2DWorld throughput in steps per second."""
    cfg = MultiAgentWorldConfig(num_agents=num_agents)
    world = MultiAgentPhysics2DWorld(cfg=cfg, seed=seed)
    rng = np.random.default_rng(seed)
    acts = rng.uniform(-1.0, 1.0, size=(steps, num_agents, 2)).astype(np.float32)
    sigs = rng.integers(0, cfg.sig_vocab, size=(steps, num_agents), dtype=np.int64)
    t0 = time.perf_counter()
    for i in range(steps):
        _, info = world.step(acts[i], sigs[i])
        if info["died"] or info["timed_out"]:
            world.reset()
    elapsed = max(1e-9, time.perf_counter() - t0)
    return steps / elapsed
