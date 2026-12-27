"""Fast continuous 2D physics & homeostasis world for Stage 1+ experiments."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import time
from typing import Any

import numpy as np

NUM_ENTITY_TYPES = 6
SELF_STATE_DIM = 7
ENTITY_FEAT_DIM = NUM_ENTITY_TYPES + 6  # one_hot(6) + dx, dy, vx, vy, radius, signal


class EntityType(IntEnum):
    """Discrete entity categories perceived by the object-centric encoder."""

    SELF = 0
    FOOD = 1
    HAZARD = 2
    OBSTACLE = 3
    BLOCK = 4
    NOISY_TV = 5


@dataclass(frozen=True)
class PhysicsWorldConfig:
    """Configuration for the continuous 2D physics & homeostasis sandbox."""

    world_size: float = 16.0
    vision_radius: float = 9.0
    max_visible_entities: int = 16
    dt: float = 0.1
    drag: float = 0.14
    block_drag: float = 0.14
    accel_scale: float = 5.0
    max_speed: float = 4.5
    self_radius: float = 0.55
    num_food: int = 12
    num_hazards: int = 5
    num_obstacles: int = 4
    num_blocks: int = 2
    num_noisy_tv: int = 1
    energy_decay_per_step: float = 0.0032
    move_energy_cost: float = 0.0005
    food_energy_gain: float = 0.35
    food_health_gain: float = 0.10
    hazard_health_damage: float = 0.26
    hazard_energy_damage: float = 0.06
    hazard_cooldown_steps: int = 4
    max_episode_steps: int = 1500
    block_reveals_food: bool = False
    block_push_threshold: float = 1.6
    block_cache_cooldown: int = 40
    near_entity_radius: float = 2.0


@dataclass
class WorldObservation:
    """Structured object-centric observation returned by Physics2DWorld."""

    self_state: np.ndarray  # shape: (SELF_STATE_DIM,)
    entities: np.ndarray  # shape: (max_visible_entities, ENTITY_FEAT_DIM)
    entity_mask: np.ndarray  # shape: (max_visible_entities,), bool


class Physics2DWorld:
    """High-throughput continuous 2D arena with homeostasis, pushable blocks, and Noisy TV."""

    def __init__(self, cfg: PhysicsWorldConfig | None = None, seed: int = 42) -> None:
        self.cfg = cfg or PhysicsWorldConfig()
        self.rng = np.random.default_rng(seed)

        self.total_entities = (
            1
            + self.cfg.num_food
            + self.cfg.num_hazards
            + self.cfg.num_obstacles
            + self.cfg.num_blocks
            + self.cfg.num_noisy_tv
        )
        self.pos = np.zeros((self.total_entities, 2), dtype=np.float32)
        self.vel = np.zeros((self.total_entities, 2), dtype=np.float32)
        self.radius = np.zeros(self.total_entities, dtype=np.float32)
        self.inv_mass = np.zeros(self.total_entities, dtype=np.float32)
        self.etype = np.zeros(self.total_entities, dtype=np.int32)
        self.signal = np.zeros(self.total_entities, dtype=np.float32)

        self._init_static_descriptors()

        self.energy = 1.0
        self.health = 1.0
        self.episode_steps = 0
        self.total_steps = 0
        self.hazard_cooldown = 0
        self.block_anchor = np.zeros((max(1, self.cfg.num_blocks), 2), dtype=np.float32)
        self.block_cooldown = np.zeros(max(1, self.cfg.num_blocks), dtype=np.int32)
        self.reset()

    def _init_static_descriptors(self) -> None:
        idx = 0
        # 0: SELF
        self.etype[idx] = EntityType.SELF
        self.radius[idx] = self.cfg.self_radius
        self.inv_mass[idx] = 1.0
        idx += 1

        # Obstacles
        for _ in range(self.cfg.num_obstacles):
            self.etype[idx] = EntityType.OBSTACLE
            self.radius[idx] = 1.05
            self.inv_mass[idx] = 0.0
            idx += 1

        # Hazards
        for _ in range(self.cfg.num_hazards):
            self.etype[idx] = EntityType.HAZARD
            self.radius[idx] = 0.72
            self.inv_mass[idx] = 0.0
            idx += 1

        # Pushable Blocks
        for _ in range(self.cfg.num_blocks):
            self.etype[idx] = EntityType.BLOCK
            self.radius[idx] = 0.78
            self.inv_mass[idx] = 0.75
            idx += 1

        # Noisy TV distractor(s)
        for _ in range(self.cfg.num_noisy_tv):
            self.etype[idx] = EntityType.NOISY_TV
            self.radius[idx] = 0.65
            self.inv_mass[idx] = 0.0
            idx += 1

        # Food items
        for _ in range(self.cfg.num_food):
            self.etype[idx] = EntityType.FOOD
            self.radius[idx] = 0.55
            self.inv_mass[idx] = 0.0
            idx += 1

        self._obstacle_slice = slice(1, 1 + self.cfg.num_obstacles)
        h_start = 1 + self.cfg.num_obstacles
        self._hazard_slice = slice(h_start, h_start + self.cfg.num_hazards)
        b_start = h_start + self.cfg.num_hazards
        self._block_slice = slice(b_start, b_start + self.cfg.num_blocks)
        n_start = b_start + self.cfg.num_blocks
        self._noisy_slice = slice(n_start, n_start + self.cfg.num_noisy_tv)
        f_start = n_start + self.cfg.num_noisy_tv
        self._food_slice = slice(f_start, f_start + self.cfg.num_food)

    def _sample_clear_position(self, radius: float, skip_idx: int | None = None) -> np.ndarray:
        margin = radius + 0.6
        low = margin
        high = self.cfg.world_size - margin
        other_mask = np.ones(self.total_entities, dtype=bool)
        if skip_idx is not None:
            other_mask[skip_idx] = False
        other_pos = self.pos[other_mask]
        min_dists = self.radius[other_mask] + radius + 0.45
        for _ in range(64):
            cand = self.rng.uniform(low, high, size=2).astype(np.float32)
            dists = np.linalg.norm(other_pos - cand, axis=1)
            if np.all(dists >= min_dists):
                return cand
        return self.rng.uniform(low, high, size=2).astype(np.float32)

    def reset(self, seed: int | None = None) -> WorldObservation:
        """Reset entity placements and agent vitals for a fresh life episode."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.vel.fill(0.0)
        self.signal.fill(0.0)
        # Place obstacles first, then hazards, blocks, noisy TV, self, and food.
        # Keep placement order deterministic across indices.
        placed_indices: list[int] = []
        order = (
            list(range(*self._obstacle_slice.indices(self.total_entities)))
            + list(range(*self._hazard_slice.indices(self.total_entities)))
            + list(range(*self._block_slice.indices(self.total_entities)))
            + list(range(*self._noisy_slice.indices(self.total_entities)))
            + [0]
            + list(range(*self._food_slice.indices(self.total_entities)))
        )
        margin_base = 0.6
        for i in order:
            r = float(self.radius[i])
            low = r + margin_base
            high = self.cfg.world_size - low
            chosen = self.rng.uniform(low, high, size=2).astype(np.float32)
            if placed_indices:
                placed_pos = self.pos[placed_indices]
                placed_r = self.radius[placed_indices]
                for _ in range(64):
                    cand = self.rng.uniform(low, high, size=2).astype(np.float32)
                    dists = np.linalg.norm(placed_pos - cand, axis=1)
                    if np.all(dists >= placed_r + r + 0.4):
                        chosen = cand
                        break
            self.pos[i] = chosen
            placed_indices.append(i)

        self.energy = 0.85
        self.health = 1.0
        self.episode_steps = 0
        self.hazard_cooldown = 0
        if self.cfg.num_blocks > 0:
            self.block_anchor[:] = self.pos[self._block_slice]
            self.block_cooldown.fill(0)
        self._randomize_noisy_tv()
        return self.observe()

    def _randomize_noisy_tv(self) -> None:
        n_count = self.cfg.num_noisy_tv
        if n_count > 0:
            self.signal[self._noisy_slice] = self.rng.uniform(-1.0, 1.0, size=n_count).astype(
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
        if dist < 1e-6:
            normal = np.array([1.0, 0.0], dtype=np.float32)
        else:
            normal = delta / dist
        overlap = min_dist - dist
        self.pos[mover_idx] += normal * overlap
        vn = float(np.dot(self.vel[mover_idx], normal))
        if vn < 0.0:
            self.vel[mover_idx] -= 1.2 * vn * normal
        return True

    def _resolve_dynamic_collision(self, a: int, b: int) -> bool:
        delta = self.pos[b] - self.pos[a]
        dist_sq = float(delta[0] * delta[0] + delta[1] * delta[1])
        min_dist = float(self.radius[a] + self.radius[b])
        if dist_sq >= min_dist * min_dist:
            return False
        dist = float(np.sqrt(dist_sq))
        normal = np.array([1.0, 0.0], dtype=np.float32) if dist < 1e-6 else (delta / dist)
        overlap = min_dist - dist

        inv_a = float(self.inv_mass[a])
        inv_b = float(self.inv_mass[b])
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

    def _transform_action(self, act: np.ndarray) -> np.ndarray:
        """Transform raw action vector before applying thrust (overridden by regimes)."""
        return act

    def _external_acceleration(self) -> np.ndarray:
        """Return external environmental acceleration (e.g. wind) in world units/s^2."""
        return np.zeros(2, dtype=np.float32)

    def _food_and_hazard_slices(self) -> tuple[slice, slice]:
        """Return (beneficial_slice, damaging_slice) entity slices."""
        return self._food_slice, self._hazard_slice

    def _post_step_update(self) -> None:
        """Run end-of-step entity signal updates (e.g. Noisy TV & regime cues)."""
        self._randomize_noisy_tv()

    def step(self, action: np.ndarray) -> tuple[WorldObservation, dict[str, Any]]:
        """Advance physics by one step given a 2D thrust action in [-1, 1]^2."""
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        eff_act = self._transform_action(act)

        # Apply action acceleration + optional external wind to SELF (index 0)
        self.vel[0] = (
            self.vel[0] * (1.0 - self.cfg.drag)
            + eff_act * (self.cfg.accel_scale * self.cfg.dt)
            + self._external_acceleration() * self.cfg.dt
        )
        speed0 = float(np.linalg.norm(self.vel[0]))
        if speed0 > self.cfg.max_speed:
            self.vel[0] *= self.cfg.max_speed / speed0

        # Apply damping to pushable blocks
        if self.cfg.num_blocks > 0:
            self.vel[self._block_slice] *= 1.0 - self.cfg.block_drag

        # Integrate positions for movable entities (SELF and BLOCKs)
        self.pos[0] += self.vel[0] * self.cfg.dt
        self._clamp_walls(0)

        block_indices = range(*self._block_slice.indices(self.total_entities))
        for b_idx in block_indices:
            self.pos[b_idx] += self.vel[b_idx] * self.cfg.dt
            self._clamp_walls(b_idx)

        # Collisions: SELF <-> BLOCK and BLOCK <-> BLOCK
        pushed_block = False
        for b_idx in block_indices:
            if self._resolve_dynamic_collision(0, b_idx):
                pushed_block = True
        b_list = list(block_indices)
        for i, ba in enumerate(b_list):
            for bb in b_list[i + 1 :]:
                self._resolve_dynamic_collision(ba, bb)

        # Collisions against static obstacles
        obs_indices = range(*self._obstacle_slice.indices(self.total_entities))
        hit_obstacle = False
        for o_idx in obs_indices:
            if self._resolve_static_collision(0, o_idx):
                hit_obstacle = True
            for b_idx in block_indices:
                self._resolve_static_collision(b_idx, o_idx)
                self._clamp_walls(b_idx)
        self._clamp_walls(0)

        # Optional Stage 2 tool mechanic: sliding a block far enough uncovers a hidden energy cache.
        uncovered_cache = 0
        if self.cfg.block_reveals_food and self.cfg.num_blocks > 0:
            for local_b, b_idx in enumerate(block_indices):
                if self.block_cooldown[local_b] > 0:
                    self.block_cooldown[local_b] -= 1
                    continue
                disp = float(np.linalg.norm(self.pos[b_idx] - self.block_anchor[local_b]))
                if disp >= self.cfg.block_push_threshold:
                    uncovered_cache += 1
                    self.energy = min(1.0, self.energy + self.cfg.food_energy_gain * 0.85)
                    self.health = min(1.0, self.health + self.cfg.food_health_gain * 0.5)
                    self.block_anchor[local_b] = self.pos[b_idx]
                    self.block_cooldown[local_b] = self.cfg.block_cache_cooldown

        good_slice, bad_slice = self._food_and_hazard_slices()

        # Interactions with beneficial items
        ate_food = 0
        self_pos = self.pos[0]
        self_r = float(self.radius[0])
        for f_idx in range(*good_slice.indices(self.total_entities)):
            d = float(np.linalg.norm(self_pos - self.pos[f_idx]))
            if d <= (self_r + float(self.radius[f_idx])):
                ate_food += 1
                self.energy = min(1.0, self.energy + self.cfg.food_energy_gain)
                self.health = min(1.0, self.health + self.cfg.food_health_gain)
                self.pos[f_idx] = self._sample_clear_position(float(self.radius[f_idx]), skip_idx=f_idx)

        # Interactions with damaging items
        if self.hazard_cooldown > 0:
            self.hazard_cooldown -= 1
        hit_hazard = False
        for h_idx in range(*bad_slice.indices(self.total_entities)):
            delta = self.pos[0] - self.pos[h_idx]
            d = float(np.linalg.norm(delta))
            min_d = self_r + float(self.radius[h_idx])
            if d <= min_d:
                hit_hazard = True
                normal = np.array([1.0, 0.0], dtype=np.float32) if d < 1e-6 else (delta / d)
                self.vel[0] += normal * 2.5
                self.pos[0] += normal * max(0.05, min_d - d)
                if self.hazard_cooldown == 0:
                    self.health = max(0.0, self.health - self.cfg.hazard_health_damage)
                    self.energy = max(0.0, self.energy - self.cfg.hazard_energy_damage)
                    self.hazard_cooldown = self.cfg.hazard_cooldown_steps

        # Metabolic decay & end-of-step signals
        effort = float(np.linalg.norm(act))
        self.energy = max(
            0.0,
            self.energy - self.cfg.energy_decay_per_step - effort * self.cfg.move_energy_cost,
        )
        self._post_step_update()

        self.episode_steps += 1
        self.total_steps += 1

        died = (self.energy <= 0.0) or (self.health <= 0.0)
        timed_out = self.episode_steps >= self.cfg.max_episode_steps

        near_r = self.cfg.near_entity_radius
        near_block = any(
            float(np.linalg.norm(self.pos[0] - self.pos[b_idx])) <= near_r
            for b_idx in block_indices
        )
        near_noisy_tv = any(
            float(np.linalg.norm(self.pos[0] - self.pos[n_idx])) <= near_r
            for n_idx in range(*self._noisy_slice.indices(self.total_entities))
        )

        events: dict[str, Any] = {
            "ate_food": ate_food,
            "uncovered_cache": uncovered_cache,
            "hit_hazard": hit_hazard,
            "hit_obstacle": hit_obstacle,
            "pushed_block": pushed_block,
            "near_block": near_block,
            "near_noisy_tv": near_noisy_tv,
            "died": died,
            "timed_out": timed_out,
            "energy": self.energy,
            "health": self.health,
            "episode_steps": self.episode_steps,
            "total_steps": self.total_steps,
        }
        obs = self.observe()
        return obs, events

    def observe(self) -> WorldObservation:
        """Build egocentric object-centric observation within vision_radius."""
        w = self.cfg.world_size
        v_max = self.cfg.max_speed
        vr = self.cfg.vision_radius
        safe_fed = 1.0 if (self.energy >= 0.55 and self.health >= 0.70) else 0.0

        self_state = np.array(
            [
                self.pos[0, 0] / w,
                self.pos[0, 1] / w,
                self.vel[0, 0] / v_max,
                self.vel[0, 1] / v_max,
                self.energy,
                self.health,
                safe_fed,
            ],
            dtype=np.float32,
        )

        # Exclude index 0 (SELF) from external entity slots
        rel_pos = self.pos[1:] - self.pos[0]
        dists = np.linalg.norm(rel_pos, axis=1)
        visible_idx = np.where(dists <= vr)[0]
        if visible_idx.size > self.cfg.max_visible_entities:
            nearest_order = np.argsort(dists[visible_idx])[: self.cfg.max_visible_entities]
            visible_idx = visible_idx[nearest_order]

        max_m = self.cfg.max_visible_entities
        entities = np.zeros((max_m, ENTITY_FEAT_DIM), dtype=np.float32)
        mask = np.zeros(max_m, dtype=bool)

        for slot, ext_i in enumerate(visible_idx):
            e_i = int(ext_i) + 1
            t = int(self.etype[e_i])
            entities[slot, t] = 1.0
            entities[slot, NUM_ENTITY_TYPES + 0] = rel_pos[ext_i, 0] / vr
            entities[slot, NUM_ENTITY_TYPES + 1] = rel_pos[ext_i, 1] / vr
            entities[slot, NUM_ENTITY_TYPES + 2] = (self.vel[e_i, 0] - self.vel[0, 0]) / v_max
            entities[slot, NUM_ENTITY_TYPES + 3] = (self.vel[e_i, 1] - self.vel[0, 1]) / v_max
            entities[slot, NUM_ENTITY_TYPES + 4] = self.radius[e_i] / 2.0
            entities[slot, NUM_ENTITY_TYPES + 5] = self.signal[e_i]
            mask[slot] = True

        return WorldObservation(self_state=self_state, entities=entities, entity_mask=mask)


def benchmark_world(steps: int = 5000, seed: int = 42) -> float:
    """Measure Physics2DWorld throughput in steps per second."""
    world = Physics2DWorld(seed=seed)
    rng = np.random.default_rng(seed)
    actions = rng.uniform(-1.0, 1.0, size=(steps, 2)).astype(np.float32)
    t0 = time.perf_counter()
    for i in range(steps):
        _, ev = world.step(actions[i])
        if ev["died"] or ev["timed_out"]:
            world.reset()
    elapsed = max(1e-9, time.perf_counter() - t0)
    return steps / elapsed
