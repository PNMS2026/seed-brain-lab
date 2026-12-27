"""Stage 5 Multi-Step Long-Horizon Puzzle World: Push Block -> Switch -> Gate -> Vault."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from seed_brain.world.physics2d import (
    ENTITY_FEAT_DIM,
    NUM_ENTITY_TYPES,
    EntityType,
    Physics2DWorld,
    PhysicsWorldConfig,
    WorldObservation,
)


@dataclass(frozen=True)
class PuzzleWorldConfig:
    """Configuration for the continuous multi-step Block-Switch-Gate puzzle arena."""

    world_size: float = 16.0
    vision_radius: float = 12.0
    max_visible_entities: int = 24
    gate_x: float = 9.0
    max_episode_steps: int = 320
    switch_trigger_radius: float = 1.55
    num_hazards: int = 2
    num_minor_food: int = 1
    num_noisy_tv: int = 1
    drag: float = 0.14
    block_drag: float = 0.22
    accel_scale: float = 5.6
    max_speed: float = 4.6
    energy_decay_per_step: float = 0.0018


class PuzzlePhysics2DWorld(Physics2DWorld):
    """Continuous 2D puzzle requiring Push-Block -> Switch -> Gate -> Vault Energy sequencing.

    All objects fit inside the shared 12-dim entity encoding without changing network tensor widths:
    - Wall segments: OBSTACLE (radius=1.0, signal=0.0, solid)
    - Switch Pad: OBSTACLE sensor (radius=0.30, signal=-0.55 off / +0.55 on, non-solid)
    - Gate: OBSTACLE (radius=1.05, signal=-0.90 locked & solid / radius=0.32, signal=+0.95 open)
    - Pushable Block: BLOCK (radius=0.78, signal=0.25 / +0.85 latched)
    - Vault Target Energy Cache: FOOD (radius=0.88, signal=+1.0)
    - Minor Snacks: FOOD (radius=0.45, signal=0.0)
    - Hazards: HAZARD (radius=0.68, signal=0.0 normally; anomalous signal=-0.88 in trap probes)
    """

    def __init__(self, cfg: PuzzleWorldConfig | None = None, seed: int = 42) -> None:
        self.puzzle_cfg = cfg or PuzzleWorldConfig()
        self._wall_y_positions = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0]
        # Obstacles slots hold: wall segments (up to 8) + 1 Gate + 1 Switch sensor.
        num_obstacles = len(self._wall_y_positions) + 2
        base_cfg = PhysicsWorldConfig(
            world_size=self.puzzle_cfg.world_size,
            vision_radius=self.puzzle_cfg.vision_radius,
            max_visible_entities=self.puzzle_cfg.max_visible_entities,
            drag=self.puzzle_cfg.drag,
            block_drag=self.puzzle_cfg.block_drag,
            accel_scale=self.puzzle_cfg.accel_scale,
            max_speed=self.puzzle_cfg.max_speed,
            num_food=1 + self.puzzle_cfg.num_minor_food,
            num_hazards=self.puzzle_cfg.num_hazards,
            num_obstacles=num_obstacles,
            num_blocks=1,
            num_noisy_tv=self.puzzle_cfg.num_noisy_tv,
            energy_decay_per_step=self.puzzle_cfg.energy_decay_per_step,
            max_episode_steps=self.puzzle_cfg.max_episode_steps,
            food_energy_gain=0.14,
            food_health_gain=0.04,
            hazard_health_damage=0.25,
            hazard_energy_damage=0.06,
            block_reveals_food=False,
        )
        self.gate_y: float = 8.0
        self.switch_open: bool = False
        self.gate_crossed: bool = False
        self.puzzle_solved: bool = False
        self._prev_block_to_switch_dist: float = 0.0
        self._novel_trap_idx: int | None = None
        super().__init__(cfg=base_cfg, seed=seed)

    @property
    def _wall_indices(self) -> list[int]:
        return list(range(1, 1 + len(self._wall_y_positions)))

    @property
    def _gate_idx(self) -> int:
        return 1 + len(self._wall_y_positions)

    @property
    def _switch_idx(self) -> int:
        return 2 + len(self._wall_y_positions)

    @property
    def _block_idx(self) -> int:
        return self._block_slice.start

    @property
    def _vault_food_idx(self) -> int:
        return self._food_slice.start

    def reset(self, seed: int | None = None) -> WorldObservation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.vel.fill(0.0)
        self.signal.fill(0.0)
        self.energy = 0.90
        self.health = 1.0
        self.episode_steps = 0
        self.hazard_cooldown = 0
        self.switch_open = False
        self.gate_crossed = False
        self.puzzle_solved = False
        self._novel_trap_idx = None

        gx = self.puzzle_cfg.gate_x
        self.gate_y = float(self.rng.choice([4.0, 6.0, 8.0, 10.0, 12.0]))

        # Build vertical dividing wall leaving a 3.0-unit doorway centered at gate_y.
        for w_pos, y_val in enumerate(self._wall_y_positions):
            idx = 1 + w_pos
            if abs(y_val - self.gate_y) <= 1.2:
                # Park unused doorway wall slot outside vision bounds.
                self.pos[idx] = np.array([-99.0, -99.0], dtype=np.float32)
                self.radius[idx] = 0.1
            else:
                self.pos[idx] = np.array([gx, y_val], dtype=np.float32)
                self.radius[idx] = 1.02
            self.signal[idx] = 0.0

        # Gate sits centered in doorway; solid & negative signal until Switch activates.
        self.pos[self._gate_idx] = np.array([gx, self.gate_y], dtype=np.float32)
        self.radius[self._gate_idx] = 1.05
        self.signal[self._gate_idx] = -0.90

        # Switch sensor pad in left room near wall approach.
        sw_x = float(self.rng.uniform(6.3, 7.2))
        sw_y = float(self.rng.uniform(3.2, 12.8))
        self.pos[self._switch_idx] = np.array([sw_x, sw_y], dtype=np.float32)
        self.radius[self._switch_idx] = 0.30
        self.signal[self._switch_idx] = -0.55

        # Pushable Block placed to the left of the switch with clean approach space behind it.
        blk_x = float(self.rng.uniform(4.2, 5.2))
        blk_y = float(np.clip(sw_y + self.rng.uniform(-0.85, 0.85), 2.8, 13.2))
        self.pos[self._block_idx] = np.array([blk_x, blk_y], dtype=np.float32)
        self.radius[self._block_idx] = 0.78
        self.signal[self._block_idx] = 0.25

        # Agent starts to the left of the Block so it can push Block -> Switch.
        self.pos[0] = np.array(
            [
                float(self.rng.uniform(1.8, 2.9)),
                float(np.clip(blk_y + self.rng.uniform(-0.95, 0.95), 2.0, 14.0)),
            ],
            dtype=np.float32,
        )

        # Vault Target Cache sits inside right-side vault chamber.
        self.pos[self._vault_food_idx] = np.array(
            [float(self.rng.uniform(12.2, 14.2)), float(self.rng.uniform(2.8, 13.2))],
            dtype=np.float32,
        )
        self.radius[self._vault_food_idx] = 0.88
        self.signal[self._vault_food_idx] = 1.0

        # Minor snacks in left room (distraction/small top-ups; never solve the puzzle).
        for m_i in range(self._vault_food_idx + 1, self._food_slice.stop):
            self.pos[m_i] = np.array(
                [float(self.rng.uniform(1.6, 8.0)), float(self.rng.uniform(1.6, 14.4))],
                dtype=np.float32,
            )
            self.radius[m_i] = 0.44
            self.signal[m_i] = 0.0

        # Hazards positioned cleanly away from spawn.
        for h_i in range(*self._hazard_slice.indices(self.total_entities)):
            cand = self._sample_room_hazard(h_i)
            self.pos[h_i] = cand
            self.radius[h_i] = 0.68
            self.signal[h_i] = 0.0

        # Noisy TV distractor in left room.
        for n_i in range(*self._noisy_slice.indices(self.total_entities)):
            self.pos[n_i] = np.array(
                [float(self.rng.uniform(2.0, 7.5)), float(self.rng.uniform(1.8, 14.2))],
                dtype=np.float32,
            )
            self.radius[n_i] = 0.65

        self._prev_block_to_switch_dist = float(
            np.linalg.norm(self.pos[self._block_idx] - self.pos[self._switch_idx])
        )
        if self.cfg.num_blocks > 0:
            self.block_anchor[:] = self.pos[self._block_slice]
            self.block_cooldown.fill(0)
        self._randomize_noisy_tv()
        return self.observe()

    def _sample_room_hazard(self, h_idx: int) -> np.ndarray:
        del h_idx
        avoid = [self.pos[0], self.pos[self._block_idx], self.pos[self._switch_idx], self.pos[self._vault_food_idx]]
        for _ in range(40):
            cand = np.array(
                [float(self.rng.uniform(2.2, 14.0)), float(self.rng.uniform(1.8, 14.2))],
                dtype=np.float32,
            )
            if abs(float(cand[0]) - self.puzzle_cfg.gate_x) < 1.3:
                continue
            if all(float(np.linalg.norm(cand - a)) >= 1.8 for a in avoid):
                return cand
        return np.array([12.0, 2.2], dtype=np.float32)

    def inject_novel_trap_near_agent(self) -> None:
        """Place an unfamiliar disguised anomaly hazard ahead of the agent (for Self-Model probe)."""
        h_idx = self._hazard_slice.start
        dir_x = 1.0 if self.pos[0, 0] < self.puzzle_cfg.gate_x else -1.0
        tx = float(np.clip(self.pos[0, 0] + dir_x * 2.4, 1.4, self.puzzle_cfg.world_size - 1.4))
        ty = float(np.clip(self.pos[0, 1], 1.4, self.puzzle_cfg.world_size - 1.4))
        self.pos[h_idx] = np.array([tx, ty], dtype=np.float32)
        self.signal[h_idx] = -0.88  # Unfamiliar trap signature never shown in standard training
        self._novel_trap_idx = h_idx

    def _apply_solid_walls_and_gate(self) -> bool:
        hit_obs = False
        b_idx = self._block_idx
        solid_indices = list(self._wall_indices)
        if not self.switch_open:
            solid_indices.append(self._gate_idx)
        for o_idx in solid_indices:
            if self.pos[o_idx, 0] < 0.0:
                continue
            if self._resolve_static_collision(0, o_idx):
                hit_obs = True
            self._resolve_static_collision(b_idx, o_idx)
            self._clamp_walls(b_idx)
        return hit_obs

    def step(self, action: np.ndarray) -> tuple[WorldObservation, dict[str, Any]]:
        """Advance puzzle physics and detect Switch, Gate-Cross, and Vault-Solve milestones."""
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        eff_act = self._transform_action(act)

        self.vel[0] = (
            self.vel[0] * (1.0 - self.cfg.drag)
            + eff_act * (self.cfg.accel_scale * self.cfg.dt)
        )
        speed0 = float(np.linalg.norm(self.vel[0]))
        if speed0 > self.cfg.max_speed:
            self.vel[0] *= self.cfg.max_speed / speed0

        b_idx = self._block_idx
        self.vel[b_idx] *= 1.0 - self.cfg.block_drag

        self.pos[0] += self.vel[0] * self.cfg.dt
        self._clamp_walls(0)
        self.pos[b_idx] += self.vel[b_idx] * self.cfg.dt
        self._clamp_walls(b_idx)

        pushed_block = self._resolve_dynamic_collision(0, b_idx)
        hit_obstacle = self._apply_solid_walls_and_gate()
        self._clamp_walls(0)

        # Check Switch activation when Block slides onto Switch Pad.
        cur_b2s = float(np.linalg.norm(self.pos[b_idx] - self.pos[self._switch_idx]))
        block_to_switch_gain = float(self._prev_block_to_switch_dist - cur_b2s)
        self._prev_block_to_switch_dist = cur_b2s

        just_opened_switch = False
        if not self.switch_open and cur_b2s <= self.puzzle_cfg.switch_trigger_radius:
            self.switch_open = True
            just_opened_switch = True
            self.signal[self._switch_idx] = 0.55
            self.signal[b_idx] = 0.85
            # Retract gate beacon just inside vault entrance so reaching it guarantees crossing.
            self.pos[self._gate_idx] = np.array([self.puzzle_cfg.gate_x + 0.75, self.gate_y], dtype=np.float32)
            self.radius[self._gate_idx] = 0.32
            self.signal[self._gate_idx] = 0.95

        just_crossed_gate = False
        if self.switch_open and not self.gate_crossed and self.pos[0, 0] >= (self.puzzle_cfg.gate_x + 0.20):
            self.gate_crossed = True
            just_crossed_gate = True

        # Vault cache vs minor snacks collection.
        ate_food = 0
        just_solved = False
        self_pos = self.pos[0]
        self_r = float(self.radius[0])
        if float(np.linalg.norm(self_pos - self.pos[self._vault_food_idx])) <= (
            self_r + float(self.radius[self._vault_food_idx])
        ):
            self.puzzle_solved = True
            just_solved = True
            ate_food += 1
            self.energy = 1.0
            self.health = 1.0

        for m_i in range(self._vault_food_idx + 1, self._food_slice.stop):
            if float(np.linalg.norm(self_pos - self.pos[m_i])) <= (self_r + float(self.radius[m_i])):
                ate_food += 1
                self.energy = min(1.0, self.energy + self.cfg.food_energy_gain)
                self.health = min(1.0, self.health + self.cfg.food_health_gain)
                self.pos[m_i] = np.array(
                    [float(self.rng.uniform(1.6, 8.0)), float(self.rng.uniform(1.6, 14.4))],
                    dtype=np.float32,
                )

        if self.hazard_cooldown > 0:
            self.hazard_cooldown -= 1
        hit_hazard = False
        for h_idx in range(*self._hazard_slice.indices(self.total_entities)):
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

        effort = float(np.linalg.norm(act))
        self.energy = max(
            0.0,
            self.energy - self.cfg.energy_decay_per_step - effort * self.cfg.move_energy_cost,
        )
        self._randomize_noisy_tv()

        self.episode_steps += 1
        self.total_steps += 1

        died = (self.energy <= 0.0) or (self.health <= 0.0)
        timed_out = self.episode_steps >= self.cfg.max_episode_steps

        # Grounded milestone-based reward (identical for flat and hierarchical agents).
        puzzle_reward = 0.015
        if not self.switch_open and (pushed_block or block_to_switch_gain > 0.01):
            puzzle_reward += 0.65 * block_to_switch_gain + (0.06 if pushed_block else 0.0)
        if just_opened_switch:
            puzzle_reward += 1.80
        if just_crossed_gate:
            puzzle_reward += 1.50
        if just_solved:
            puzzle_reward += 4.50
        elif ate_food > 0:
            puzzle_reward += 0.04
        if hit_hazard:
            puzzle_reward -= 0.75
        if hit_obstacle:
            puzzle_reward -= 0.04
        if died:
            puzzle_reward -= 1.50

        near_r = self.cfg.near_entity_radius
        near_noisy_tv = any(
            float(np.linalg.norm(self.pos[0] - self.pos[n_i])) <= near_r
            for n_i in range(*self._noisy_slice.indices(self.total_entities))
        )

        events: dict[str, Any] = {
            "ate_food": ate_food,
            "uncovered_cache": 0,
            "hit_hazard": hit_hazard,
            "hit_obstacle": hit_obstacle,
            "pushed_block": pushed_block,
            "just_opened_switch": just_opened_switch,
            "switch_open": self.switch_open,
            "just_crossed_gate": just_crossed_gate,
            "gate_crossed": self.gate_crossed,
            "solved_puzzle": just_solved,
            "puzzle_reward": puzzle_reward,
            "near_noisy_tv": near_noisy_tv,
            "died": died,
            "timed_out": timed_out,
            "done": bool(died or timed_out or just_solved),
            "energy": self.energy,
            "health": self.health,
            "episode_steps": self.episode_steps,
        }
        return self.observe(), events

    def observe(self) -> WorldObservation:
        """Build egocentric observation, filtering off-map wall slots cleanly."""
        w = self.cfg.world_size
        v_max = self.cfg.max_speed
        vr = self.cfg.vision_radius
        switch_flag = 1.0 if self.switch_open else 0.0
        cross_flag = 1.0 if self.gate_crossed else 0.0
        # Phase progress in slot 7: 0.0 (pre-switch), 0.5 (gate unlocked), 1.0 (inside vault).
        self_state = np.array(
            [
                self.pos[0, 0] / w,
                self.pos[0, 1] / w,
                self.vel[0, 0] / v_max,
                self.vel[0, 1] / v_max,
                self.energy,
                self.health,
                0.5 * switch_flag + 0.5 * cross_flag,
            ],
            dtype=np.float32,
        )

        valid_ext = np.where(self.pos[1:, 0] >= 0.0)[0]
        rel_pos = self.pos[1 + valid_ext] - self.pos[0]
        dists = np.linalg.norm(rel_pos, axis=1)
        vis_local = np.where(dists <= vr)[0]
        if vis_local.size > self.cfg.max_visible_entities:
            nearest_order = np.argsort(dists[vis_local])[: self.cfg.max_visible_entities]
            vis_local = vis_local[nearest_order]

        max_m = self.cfg.max_visible_entities
        entities = np.zeros((max_m, ENTITY_FEAT_DIM), dtype=np.float32)
        mask = np.zeros(max_m, dtype=bool)

        for slot, loc_i in enumerate(vis_local):
            ext_i = int(valid_ext[loc_i])
            e_i = ext_i + 1
            t = int(self.etype[e_i])
            entities[slot, t] = 1.0
            entities[slot, NUM_ENTITY_TYPES + 0] = rel_pos[loc_i, 0] / vr
            entities[slot, NUM_ENTITY_TYPES + 1] = rel_pos[loc_i, 1] / vr
            entities[slot, NUM_ENTITY_TYPES + 2] = (self.vel[e_i, 0] - self.vel[0, 0]) / v_max
            entities[slot, NUM_ENTITY_TYPES + 3] = (self.vel[e_i, 1] - self.vel[0, 1]) / v_max
            entities[slot, NUM_ENTITY_TYPES + 4] = self.radius[e_i] / 2.0
            entities[slot, NUM_ENTITY_TYPES + 5] = self.signal[e_i]
            mask[slot] = True

        return WorldObservation(self_state=self_state, entities=entities, entity_mask=mask)
