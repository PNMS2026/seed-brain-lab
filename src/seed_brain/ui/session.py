"""Interactive live world + neural telemetry session wrapping trained Seed Brain checkpoints."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from seed_brain.brain.drives import HomeostaticDrives
from seed_brain.brain.api_router import AllModelsExhaustedError, MultiProviderRouter
from seed_brain.brain.modular_brain import Stage4ModularBrain
from seed_brain.brain.multi_agent_brain import Stage6MultiAgentBrain
from seed_brain.brain.os_brain import OSSeedBrain, OSSkillVault, OSTaskContext
from seed_brain.brain.hierarchical_brain import Stage5HierarchicalBrain
from seed_brain.brain.self_model import WORKSPACE_STREAMS
from seed_brain.brain.snapshot import load_snapshot
from seed_brain.config import resolve_device
from seed_brain.train.stage2 import _stage2_world_config
from seed_brain.train.stage5 import _puzzle_world_cfg
from seed_brain.train.stage6 import Stage6Config, _stage6_world_config, load_stage6_config
from seed_brain.train.stage7 import (
    Stage7Config,
    _benchmark_responder_factory,
    build_router_from_config,
    load_stage7_config,
)
from seed_brain.world.multi_agent import (
    MAEntityType,
    MultiAgentObservation,
    MultiAgentPhysics2DWorld,
)
from seed_brain.world.physics2d import EntityType, Physics2DWorld, WorldObservation
from seed_brain.world.puzzles import PuzzlePhysics2DWorld
from seed_brain.world.regimes import DEFAULT_REGIMES, RegimePhysics2DWorld, RegimeSpec
from seed_brain.world.ubuntu_sandbox import (
    NetworkMode,
    SandboxPolicy,
    assess_command_risk,
    create_os_sandbox,
    is_wsl_distro_installed,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

_STAGE6_ETYPE_NAMES = {
    int(MAEntityType.SELF): "self",
    int(MAEntityType.FOOD): "food",
    int(MAEntityType.HAZARD): "hazard",
    int(MAEntityType.OBSTACLE): "obstacle",
    int(MAEntityType.BLOCK): "block",
    int(MAEntityType.NOISY_TV): "noisy_tv",
    int(MAEntityType.PEER): "peer",
    int(MAEntityType.HEAVY_BLOCK): "heavy_block",
}

_SINGLE_ETYPE_NAMES = {
    int(EntityType.SELF): "self",
    int(EntityType.FOOD): "food",
    int(EntityType.HAZARD): "hazard",
    int(EntityType.OBSTACLE): "obstacle",
    int(EntityType.BLOCK): "block",
    int(EntityType.NOISY_TV): "noisy_tv",
}


@dataclass(frozen=True)
class PresetDescriptor:
    """Metadata describing a loadable Seed Brain checkpoint preset."""

    preset_id: str
    title: str
    stage: str
    subtitle: str
    checkpoint_path: Path
    config_path: Path | None
    available: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.preset_id,
            "title": self.title,
            "stage": self.stage,
            "subtitle": self.subtitle,
            "checkpoint_path": str(self.checkpoint_path),
            "available": self.available,
        }


def discover_presets(repo_root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    """Discover trained Stage 4-7 checkpoints and sandboxes under the repository root."""
    s7_env_exists = (repo_root / ".env").is_file()
    candidates = [
        PresetDescriptor(
            preset_id="stage6_local",
            title="Stage 6 — Multi-Agent Cooperative Arena",
            stage="stage6",
            subtitle="2 independent sparse brains, heavy cooperative block & emergent discrete signals",
            checkpoint_path=repo_root / "experiments" / "stage6_local",
            config_path=repo_root / "configs" / "stage6_local.yaml",
            available=(repo_root / "experiments" / "stage6_local" / "brain_0.pt").is_file()
            and (repo_root / "experiments" / "stage6_local" / "brain_1.pt").is_file(),
        ),
        PresetDescriptor(
            preset_id="stage7_ubuntu",
            title="Stage 7 — Real-World Ubuntu Sandbox + Multi-API",
            stage="stage7",
            subtitle="WSL2 Ubuntu / scoped OS, Gemini->NIM->OpenRouter failover, Self-Model & SkillVault",
            checkpoint_path=repo_root / "experiments" / "stage7_local" / "stage7_brain.pt",
            config_path=repo_root / "configs" / "stage7_sandbox.yaml",
            available=(
                (repo_root / "experiments" / "stage7_local" / "stage7_brain.pt").is_file()
                or s7_env_exists
                or is_wsl_distro_installed("Ubuntu-24.04")
            ),
        ),
        PresetDescriptor(
            preset_id="stage5_local",
            title="Stage 5 — Hierarchical Puzzle & Self-Model",
            stage="stage5",
            subtitle="Push block -> Switch -> Gate -> Vault with Global Workspace & Fast/Simulate switch",
            checkpoint_path=repo_root / "experiments" / "stage5_local" / "hierarchical_brain.pt",
            config_path=repo_root / "configs" / "stage5_local.yaml",
            available=(
                repo_root / "experiments" / "stage5_local" / "hierarchical_brain.pt"
            ).is_file(),
        ),
        PresetDescriptor(
            preset_id="stage4_local",
            title="Stage 4 — Continual Growth (Local)",
            stage="stage4",
            subtitle="Growing sparse experts + 3-factor online plasticity under Regime A/B/C shifts",
            checkpoint_path=repo_root / "experiments" / "stage4_local" / "growing_brain.pt",
            config_path=repo_root / "configs" / "stage4_local.yaml",
            available=(repo_root / "experiments" / "stage4_local" / "growing_brain.pt").is_file(),
        ),
        PresetDescriptor(
            preset_id="stage4_kaggle",
            title="Stage 4 — Continual Growth (Kaggle GPU)",
            stage="stage4",
            subtitle="Pulled Kaggle T4 growing sparse cortex benchmark",
            checkpoint_path=repo_root
            / "experiments"
            / "kaggle_runs"
            / "seed-brain-stage-4"
            / "experiments"
            / "stage4_kaggle"
            / "growing_brain.pt",
            config_path=repo_root / "configs" / "stage4_kaggle.yaml",
            available=(
                repo_root
                / "experiments"
                / "kaggle_runs"
                / "seed-brain-stage-4"
                / "experiments"
                / "stage4_kaggle"
                / "growing_brain.pt"
            ).is_file(),
        ),
    ]
    return [p.to_dict() for p in candidates]


def _pick_default_preset(presets: list[dict[str, Any]], requested: str | None) -> str:
    by_id = {p["id"]: p for p in presets}
    if requested and requested in by_id and by_id[requested]["available"]:
        return requested
    for p in presets:
        if p["available"]:
            return str(p["id"])
    return requested or "stage6_local"


def _resolve_preset_map(repo_root: Path) -> dict[str, dict[str, Any]]:
    return {p["id"]: p for p in discover_presets(repo_root)}


def _insert_slice_entity(
    world: Physics2DWorld | MultiAgentPhysics2DWorld,
    kind: str,
    x: float,
    y: float,
    is_multi_agent: bool,
) -> tuple[int, str]:
    """Insert a dynamic entity into the matching world slice cleanly."""
    if isinstance(world, PuzzlePhysics2DWorld) and kind == "obstacle":
        raise ValueError("Puzzle walls are structural; move existing objects or add food/hazards.")

    swapped = bool(getattr(getattr(world, "regime", None), "swap_food_and_hazard", False))
    if kind == "food":
        sl_name = "_hazard_slice" if swapped else "_food_slice"
        etype_val = int(MAEntityType.FOOD if is_multi_agent else EntityType.FOOD)
        radius = 0.52 if is_multi_agent else 0.55
        sig = 1.0 if isinstance(world, PuzzlePhysics2DWorld) else float(world.regime.cue_signal if hasattr(world, "regime") else 0.0)
    elif kind == "hazard":
        sl_name = "_food_slice" if swapped else "_hazard_slice"
        etype_val = int(MAEntityType.HAZARD if is_multi_agent else EntityType.HAZARD)
        radius = 0.68
        sig = float(world.regime.cue_signal if hasattr(world, "regime") else 0.0)
    elif kind == "noisy_tv":
        sl_name = "_noisy_slice"
        etype_val = int(MAEntityType.NOISY_TV if is_multi_agent else EntityType.NOISY_TV)
        radius = 0.62
        sig = 0.0
    elif kind == "obstacle":
        sl_name = "_obstacle_slice"
        etype_val = int(MAEntityType.OBSTACLE if is_multi_agent else EntityType.OBSTACLE)
        radius = 0.95 if is_multi_agent else 0.90
        sig = float(world.regime.cue_signal if hasattr(world, "regime") else 0.0)
    else:
        raise ValueError(f"Unsupported entity kind={kind!r}")

    slice_order = (
        ["_obstacle_slice", "_hazard_slice", "_heavy_slice", "_noisy_slice", "_food_slice"]
        if is_multi_agent
        else ["_obstacle_slice", "_hazard_slice", "_block_slice", "_noisy_slice", "_food_slice"]
    )
    target_pos = slice_order.index(sl_name)
    insert_idx = int(getattr(world, sl_name).stop)

    w_size = float(world.cfg.world_size)
    px = float(np.clip(x, radius + 0.35, w_size - radius - 0.35))
    py = float(np.clip(y, radius + 0.35, w_size - radius - 0.35))

    world.pos = np.insert(world.pos, insert_idx, [px, py], axis=0)
    world.vel = np.insert(world.vel, insert_idx, [0.0, 0.0], axis=0)
    world.radius = np.insert(world.radius, insert_idx, radius, axis=0)
    world.inv_mass = np.insert(world.inv_mass, insert_idx, 0.0, axis=0)
    world.etype = np.insert(world.etype, insert_idx, etype_val, axis=0)
    world.signal = np.insert(world.signal, insert_idx, sig, axis=0)
    world.total_entities += 1

    old_target = getattr(world, sl_name)
    setattr(world, sl_name, slice(old_target.start, old_target.stop + 1))
    for later_name in slice_order[target_pos + 1 :]:
        sl = getattr(world, later_name)
        setattr(world, later_name, slice(sl.start + 1, sl.stop + 1))

    if isinstance(world, PuzzlePhysics2DWorld) and world._novel_trap_idx is not None:
        if world._novel_trap_idx >= insert_idx:
            world._novel_trap_idx += 1

    return insert_idx, f"Added {kind} at ({px:.1f}, {py:.1f})"


class SandboxSession:
    """Stateful interactive simulation + live brain telemetry adapter."""

    def __init__(
        self,
        preset_id: str | None = None,
        repo_root: Path = REPO_ROOT,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.device = resolve_device(device)
        self.base_seed = seed
        self.ep_seed_counter = 0

        self.deterministic = True
        self.live_learning = False
        self.speed = 1.0
        self.regime_key = "A"
        self.mute_channel = False
        self.scramble_signals = False
        self.solo_ablation = False

        self.events: deque[dict[str, Any]] = deque(maxlen=24)
        self.preset_id = _pick_default_preset(discover_presets(self.repo_root), preset_id)
        self.stage = "stage6"
        self.title = ""

        self.world: Any = None
        self.brains: list[Any] = []
        self.drives = HomeostaticDrives()
        self.obs: Any = None

        # Per-episode telemetry accumulators
        self.episode_steps = 0
        self.episode_rewards: list[float] = [0.0]
        self.coop_unlocks = 0
        self.sig_counts: np.ndarray = np.zeros((2, 6), dtype=np.int64)
        self.last_telemetry: dict[str, Any] = {}

        # Stage 5 hierarchical runtime buffers
        self._s5_sig = torch.zeros(1, 8, device=self.device)
        self._s5_hint = torch.zeros(1, 2, device=self.device)
        self._s5_null = torch.ones(1, dtype=torch.bool, device=self.device)
        self._s5_sk = torch.zeros(1, dtype=torch.long, device=self.device)
        self._s5_macro_left = 0
        self._s5_risk_sum = torch.zeros(1, 3, device=self.device)
        self._s5_switch_seen = False
        self._s5_gate_seen = False
        self._s5_solved = False

        # Stage 7 Ubuntu OS + Multi-API state
        self._s7_cfg: Stage7Config | None = None
        self._s7_router: MultiProviderRouter | None = None
        self._s7_brain: OSSeedBrain | None = None
        self._s7_vault: OSSkillVault | None = None
        self._s7_ctx: OSTaskContext | None = None
        self._s7_goal: str = "Explore the workspace, inspect Python tools, and fix any failing scripts."
        self._s7_verify_cmd: str | None = None
        self._s7_terminal: deque[dict[str, Any]] = deque(maxlen=40)
        self._s7_demo_mode: bool = False

        self.load_preset(self.preset_id)

    def _log_event(self, text: str, level: str = "info") -> None:
        self.events.appendleft(
            {
                "step": int(self.episode_steps),
                "text": text,
                "level": level,
            }
        )

    def load_preset(self, preset_id: str) -> dict[str, Any]:
        """Load a checkpoint preset and reset its sandbox environment cleanly."""
        presets = _resolve_preset_map(self.repo_root)
        if preset_id not in presets:
            raise KeyError(f"Unknown preset_id={preset_id!r}")
        p = presets[preset_id]
        self.preset_id = preset_id
        self.stage = str(p["stage"])
        self.title = str(p["title"])
        ckpt_path = Path(p["checkpoint_path"])

        self.brains.clear()
        self.events.clear()
        self.regime_key = "A"
        self.mute_channel = False
        self.scramble_signals = False
        self.solo_ablation = False

        if self.stage == "stage7":
            self._init_stage7(ckpt_path)
        elif self.stage == "stage6":
            self._init_stage6(ckpt_path, p["available"])
        elif self.stage == "stage5":
            self._init_stage5(ckpt_path, p["available"])
        else:
            self._init_stage4(ckpt_path, p["available"])

        self.reset(seed=self.base_seed)
        source_note = "trained checkpoint" if p["available"] else "fresh demo weights"
        self._log_event(f"Loaded {self.title} ({source_note})", "system")
        return self.snapshot_frame()

    def _restore_or_build(
        self,
        brain_cls: Any,
        snap_file: Path,
        available: bool,
        fallback_factory: Any,
    ) -> Any:
        if available and snap_file.is_file():
            snap = load_snapshot(snap_file)
            brain = brain_cls.from_topology(snap.module_topology).to(self.device)
            brain.load_state_dict(snap.model_state, strict=True)
            if isinstance(snap.plasticity_state, dict) and "num_envs" in snap.plasticity_state:
                brain.plastic_head.load_state(snap.plasticity_state)
        else:
            brain = fallback_factory().to(self.device)
        if hasattr(brain, "plastic_head"):
            brain.plastic_head.resize_envs(1)
        brain.eval()
        return brain

    def _init_stage6(self, ckpt_dir: Path, available: bool) -> None:
        cfg_file = self.repo_root / "configs" / "stage6_local.yaml"
        if cfg_file.is_file():
            cfg = load_stage6_config(cfg_file)
        else:
            fallback_cfg = REPO_ROOT / "configs" / "stage6_local.yaml"
            cfg = load_stage6_config(fallback_cfg) if fallback_cfg.is_file() else Stage6Config()
        wcfg = _stage6_world_config(cfg)
        self.world = MultiAgentPhysics2DWorld(cfg=wcfg, regime=DEFAULT_REGIMES["A"], seed=self.base_seed)

        for a_idx in range(cfg.num_agents):
            brain = self._restore_or_build(
                Stage6MultiAgentBrain,
                ckpt_dir / f"brain_{a_idx}.pt",
                available,
                lambda: Stage6MultiAgentBrain(
                    num_envs=1,
                    sig_vocab=cfg.sig_vocab,
                    d_model=cfg.d_model,
                    latent_dim=cfg.latent_dim,
                    num_heads=cfg.num_heads,
                    num_layers=cfg.num_layers,
                    comm_dim=cfg.comm_dim,
                    expert_hidden_dim=cfg.expert_hidden_dim,
                    initial_experts=cfg.initial_experts,
                    top_k=cfg.top_k,
                    max_experts=cfg.max_experts,
                    wm_hidden=cfg.wm_hidden,
                ),
            )
            self.brains.append(brain)

        self.sig_counts = np.zeros((len(self.brains), cfg.sig_vocab), dtype=np.int64)

    def _init_stage5(self, ckpt_file: Path, available: bool) -> None:
        wcfg = _puzzle_world_cfg()
        self.world = PuzzlePhysics2DWorld(cfg=wcfg, seed=self.base_seed)
        brain = self._restore_or_build(
            Stage5HierarchicalBrain,
            ckpt_file,
            available,
            lambda: Stage5HierarchicalBrain(num_envs=1),
        )
        self.brains = [brain]

    def _init_stage4(self, ckpt_file: Path, available: bool) -> None:
        wcfg = _stage2_world_config()
        self.world = RegimePhysics2DWorld(cfg=wcfg, regime=DEFAULT_REGIMES["A"], seed=self.base_seed)
        brain = self._restore_or_build(
            Stage4ModularBrain,
            ckpt_file,
            available,
            lambda: Stage4ModularBrain(num_envs=1),
        )
        self.brains = [brain]

    def _init_stage7(self, ckpt_file: Path) -> None:
        cfg_file = self.repo_root / "configs" / "stage7_sandbox.yaml"
        if not cfg_file.is_file():
            fallback_cfg = REPO_ROOT / "configs" / "stage7_sandbox.yaml"
            cfg = load_stage7_config(fallback_cfg) if fallback_cfg.is_file() else Stage7Config()
        else:
            cfg = load_stage7_config(cfg_file)
        self._s7_cfg = cfg
        policy = SandboxPolicy(
            wsl_distro=cfg.wsl_distro,
            memory_limit_gb=cfg.memory_limit_gb,
            cpu_cores=cfg.cpu_cores,
            cmd_timeout_s=cfg.cmd_timeout_s,
            max_pids=cfg.max_pids,
            network_mode=NetworkMode(cfg.network_mode),
            automount_host_drives=cfg.automount_host_drives,
        )
        self.world = create_os_sandbox(backend=cfg.sandbox_backend, policy=policy)
        self._s7_terminal.clear()

        skills_dir = self.repo_root / "experiments" / "stage7_local" / "skills"
        vault = OSSkillVault(vault_dir=skills_dir)
        if ckpt_file.is_file():
            try:
                snap = load_snapshot(ckpt_file)
                vault.load_state(snap.memory_state)
            except Exception:
                pass
        self._s7_vault = vault

        router = build_router_from_config(cfg, dotenv_path=self.repo_root / ".env")
        self._s7_demo_mode = False
        if not router.has_any_configured_key():
            self._s7_demo_mode = False
        self._s7_router = router
        self._s7_brain = OSSeedBrain(
            router=router,
            vault=vault,
            noisy_tv_patience=cfg.noisy_tv_patience,
            uncertainty_snapshot_threshold=cfg.uncertainty_snapshot_threshold,
        )
        self._s7_goal = "Inspect sandbox tools, create hello_agi.py verifying Python & numpy, and test it."
        self._s7_verify_cmd = None
        self._s7_ctx = None

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Reset the sandbox episode cleanly."""
        if self.stage == "stage7":
            self.world.reset()
            self.episode_steps = 0
            self._s7_terminal.clear()
            if self._s7_brain is not None:
                self._s7_ctx = self._s7_brain.start_task(
                    self._s7_goal, self.world, domain_tag="live_os",
                    verify_cmd=self._s7_verify_cmd, max_steps=16,
                )
            self.last_telemetry = self._probe_idle_telemetry()
            return self.snapshot_frame()

        if seed is None:
            self.ep_seed_counter += 1
            seed_val = self.base_seed + self.ep_seed_counter * 17
        else:
            seed_val = seed

        self.obs = self.world.reset(seed=seed_val)
        self.episode_steps = 0
        self.coop_unlocks = 0
        self.episode_rewards = [0.0 for _ in range(len(self.brains))]
        if self.stage == "stage6":
            self.sig_counts.fill(0)
        if self.stage == "stage5":
            self._s5_sig.zero_()
            self._s5_hint.zero_()
            self._s5_null.fill_(True)
            self._s5_sk.zero_()
            self._s5_macro_left = 0
            self._s5_risk_sum.zero_()
            self._s5_switch_seen = False
            self._s5_gate_seen = False
            self._s5_solved = False
        if not self.live_learning:
            for b in self.brains:
                if hasattr(b, "plastic_head"):
                    b.plastic_head.eligibility.zero_()

        self.last_telemetry = self._probe_idle_telemetry()
        return self.snapshot_frame()

    def set_regime(self, regime_key: str) -> dict[str, Any]:
        """Switch physical dynamics/rewards without passing task IDs to any brain."""
        key = regime_key.upper()
        if key not in DEFAULT_REGIMES:
            raise ValueError(f"Unknown regime_key={regime_key!r}")
        if isinstance(self.world, PuzzlePhysics2DWorld):
            self._log_event("Puzzle arena uses fixed Switch-Gate rules", "warn")
            return self.snapshot_frame()
        self.regime_key = key
        reg: RegimeSpec = DEFAULT_REGIMES[key]
        self.world.set_regime(reg)
        self._refresh_obs()
        self._log_event(f"Shifted world physics -> {reg.name}", "warn")
        return self.snapshot_frame()

    def set_ablation(
        self,
        mute_channel: bool | None = None,
        scramble_signals: bool | None = None,
        solo_ablation: bool | None = None,
    ) -> dict[str, Any]:
        """Toggle Stage 6 discrete signal ablations live."""
        if self.stage != "stage6":
            return self.snapshot_frame()
        if mute_channel is not None:
            self.mute_channel = bool(mute_channel)
        if scramble_signals is not None:
            self.scramble_signals = bool(scramble_signals)
        if solo_ablation is not None:
            self.solo_ablation = bool(solo_ablation)
        self.world.set_ablation_modes(
            mute_channel=self.mute_channel,
            scramble_signals=self.scramble_signals,
            solo_ablation=self.solo_ablation,
        )
        self._refresh_obs()
        modes = []
        if self.solo_ablation:
            modes.append("SOLO")
        if self.mute_channel:
            modes.append("MUTED")
        if self.scramble_signals:
            modes.append("SCRAMBLED")
        label = ", ".join(modes) if modes else "FULL SIGNALING"
        self._log_event(f"Channel mode -> {label}", "warn" if modes else "info")
        return self.snapshot_frame()

    def spawn_entity(self, kind: str, x: float, y: float) -> dict[str, Any]:
        """Add an interactive entity at world coordinates (x, y)."""
        try:
            _, msg = _insert_slice_entity(
                self.world, kind, x, y, is_multi_agent=(self.stage == "stage6")
            )
            self._refresh_obs()
            self._log_event(msg, "info")
        except ValueError as exc:
            self._log_event(str(exc), "warn")
        return self.snapshot_frame()

    def move_entity(self, index: int, x: float, y: float) -> dict[str, Any]:
        """Relocate an existing entity or agent on the canvas."""
        if not (0 <= index < int(self.world.total_entities)):
            return self.snapshot_frame()
        r = float(self.world.radius[index])
        hi = float(self.world.cfg.world_size) - r
        px = float(np.clip(x, r + 0.05, hi))
        py = float(np.clip(y, r + 0.05, hi))
        self.world.pos[index] = np.array([px, py], dtype=np.float32)
        self.world.vel[index] = 0.0
        if self.stage == "stage6" and self.world._heavy_slice.start <= index < self.world._heavy_slice.stop:
            h_local = index - self.world._heavy_slice.start
            self.world.heavy_anchor[h_local] = self.world.pos[index]
        elif self.stage != "stage6" and hasattr(self.world, "_block_slice"):
            if self.world._block_slice.start <= index < self.world._block_slice.stop:
                b_local = index - self.world._block_slice.start
                self.world.block_anchor[b_local] = self.world.pos[index]
        self._refresh_obs()
        return self.snapshot_frame()

    def inject_trap(self) -> dict[str, Any]:
        """Trigger Stage 5 disguised anomaly trap ahead of the agent."""
        if isinstance(self.world, PuzzlePhysics2DWorld):
            self.world.inject_novel_trap_near_agent()
            self._refresh_obs()
            self._log_event("Injected disguised anomaly trap ahead of agent!", "warn")
        else:
            # For Stage 4/6 place a hazard 2.2u ahead of agent 0 along facing velocity
            vx, vy = self.world.vel[0]
            norm = float(np.hypot(vx, vy))
            dx, dy = (vx / norm, vy / norm) if norm > 0.1 else (1.0, 0.0)
            self.spawn_entity("hazard", float(self.world.pos[0, 0] + dx * 2.2), float(self.world.pos[0, 1] + dy * 2.2))
        return self.snapshot_frame()

    def _refresh_obs(self) -> None:
        if self.stage == "stage7":
            self.last_telemetry = self._probe_idle_telemetry()
            return
        if self.stage == "stage6":
            self.obs = self.world.observe_all()
        else:
            self.obs = self.world.observe()
        self.last_telemetry = self._probe_idle_telemetry()

    def os_set_goal(self, goal: str, verify_cmd: str | None = None) -> dict[str, Any]:
        """Set active Stage 7 mission goal and start fresh OS context."""
        if self.stage != "stage7" or self._s7_brain is None:
            return self.snapshot_frame()
        self._s7_goal = goal.strip() or self._s7_goal
        self._s7_verify_cmd = verify_cmd
        self.episode_steps = 0
        self._s7_ctx = self._s7_brain.start_task(
            self._s7_goal, self.world, domain_tag="live_os",
            verify_cmd=self._s7_verify_cmd, max_steps=18,
        )
        self._log_event(f"New OS Goal: {self._s7_goal[:90]}", "system")
        self._refresh_obs()
        return self.snapshot_frame()

    def os_exec_cmd(self, cmd: str) -> dict[str, Any]:
        """Execute a direct shell command inside the isolated Stage 7 sandbox."""
        if self.stage != "stage7":
            return self.snapshot_frame()
        risk = assess_command_risk(cmd)
        if risk["risk_score"] >= 0.85:
            dry = self.world.exec(cmd, dry_run=True)
            self._s7_terminal.append(
                {
                    "step": int(self.episode_steps),
                    "command": cmd,
                    "exit_code": 126,
                    "stdout": dry.stdout,
                    "stderr": f"Self-Model paused destructive shell command ({', '.join(risk['reasons'])})",
                    "provider": "user",
                    "model": "manual_shell",
                    "decision": "PAUSE_BLOCK_DESTRUCTIVE",
                }
            )
            self._log_event("Self-Model paused destructive manual command", "warn")
            self._refresh_obs()
            return self.snapshot_frame()

        res = self.world.exec(cmd)
        self.episode_steps += 1
        self._s7_terminal.append(
            {
                "step": int(self.episode_steps),
                "command": cmd,
                "exit_code": int(res.exit_code),
                "stdout": res.stdout,
                "stderr": res.stderr,
                "provider": "user",
                "model": "manual_shell",
                "decision": "MANUAL_EXEC",
            }
        )
        self._refresh_obs()
        return self.snapshot_frame()

    def os_set_network(self, mode_str: str) -> dict[str, Any]:
        if self.stage != "stage7":
            return self.snapshot_frame()
        mode = NetworkMode(mode_str.lower())
        self.world.set_network_mode(mode)
        self._log_event(f"Sandbox Network -> {mode.value.upper()}", "warn" if mode == NetworkMode.OFFLINE else "info")
        self._refresh_obs()
        return self.snapshot_frame()

    def os_snapshot(self) -> dict[str, Any]:
        if self.stage != "stage7":
            return self.snapshot_frame()
        sid = self.world.snapshot("manual_ui")
        self._log_event(f"Saved workspace snapshot {sid}", "success")
        self._refresh_obs()
        return self.snapshot_frame()

    def os_rollback(self) -> dict[str, Any]:
        if self.stage != "stage7":
            return self.snapshot_frame()
        ok = self.world.rollback()
        self._log_event("Rolled back workspace to last snapshot" if ok else "No snapshot available to roll back", "warn" if ok else "info")
        self._refresh_obs()
        return self.snapshot_frame()

    def os_sleep_compress(self) -> dict[str, Any]:
        if self.stage != "stage7" or self._s7_vault is None:
            return self.snapshot_frame()
        if self._s7_ctx is not None and self._s7_brain is not None and self._s7_ctx.winning_actions:
            self._s7_brain.finish_task(self._s7_ctx)
        created = self._s7_vault.run_sleep_compression()
        self._log_event(f"Sleep Skill Compression: compiled {created} skill(s)", "success" if created else "info")
        self._refresh_obs()
        return self.snapshot_frame()

    def os_set_api_pin(self, provider: str | None, model: str | None) -> dict[str, Any]:
        if self.stage != "stage7" or self._s7_router is None:
            return self.snapshot_frame()
        self._s7_router.set_pinned_slot(provider, model)
        self._log_event(f"API Pin -> {provider}/{model}" if provider and model else "API Pin cleared (auto failover)", "system")
        self._refresh_obs()
        return self.snapshot_frame()

    def os_clear_cooldowns(self) -> dict[str, Any]:
        if self.stage != "stage7" or self._s7_router is None:
            return self.snapshot_frame()
        self._s7_router.clear_cooldowns()
        self._log_event("Cleared all API rate-limit cooldowns", "info")
        self._refresh_obs()
        return self.snapshot_frame()

    def os_toggle_demo_mode(self, enabled: bool) -> dict[str, Any]:
        if self.stage != "stage7" or self._s7_cfg is None:
            return self.snapshot_frame()
        self._s7_demo_mode = bool(enabled)
        if self._s7_demo_mode:
            router = build_router_from_config(self._s7_cfg, custom_backends=_benchmark_responder_factory())
            self._log_event("Enabled Demo Failover Router (offline simulation of Gemini->NIM->OpenRouter)", "system")
        else:
            router = build_router_from_config(self._s7_cfg, dotenv_path=self.repo_root / ".env")
            self._log_event("Switched to Live .env Multi-API Router", "system")
        self._s7_router = router
        if self._s7_brain is not None:
            self._s7_brain.router = router
        self._refresh_obs()
        return self.snapshot_frame()

    @torch.no_grad()
    def _probe_idle_telemetry(self) -> dict[str, Any]:
        """Compute current routing & predictive diagnostics without advancing physics."""
        if self.stage == "stage7":
            return self._probe_stage7()
        if self.stage == "stage6":
            return self._probe_stage6()
        if self.stage == "stage5":
            return self._probe_stage5()
        return self._probe_stage4()

    def _probe_stage7(self) -> dict[str, Any]:
        ctx = self._s7_ctx
        drive_mode = "SURVIVAL" if (ctx and ctx.fail_streak >= 2) else "OPEN_DISCOVERY"
        vault_sum = self._s7_vault.summary() if self._s7_vault else {}
        skills_list = [
            {
                "skill_id": sk.skill_id,
                "domain": sk.domain_tag,
                "keywords": sk.trigger_keywords,
                "steps_count": len(sk.steps),
                "reuse_count": sk.reuse_count,
            }
            for sk in (self._s7_vault.skills.values() if self._s7_vault else [])
        ]
        return {
            "agents": [],
            "os": {
                "goal": self._s7_goal,
                "solved": bool(ctx.solved) if ctx else False,
                "drive_mode": drive_mode,
                "demo_mode": self._s7_demo_mode,
                "has_live_keys": bool(self._s7_router.has_any_configured_key()) if self._s7_router else False,
                "trap_flags": int(self._s7_brain.trap_flags_triggered) if self._s7_brain else 0,
                "auto_snapshots": int(self._s7_brain.snapshots_triggered) if self._s7_brain else 0,
                "sandbox": self.world.stats(),
                "files": self.world.list_files(limit=30),
                "terminal": list(self._s7_terminal),
                "router": self._s7_router.status_summary() if self._s7_router else {},
                "vault": vault_sum,
                "skills": skills_list,
            },
        }

    def _expert_payload_multi(
        self, brain: Stage6MultiAgentBrain, fused: torch.Tensor, top_idx: torch.Tensor
    ) -> dict[str, Any]:
        logits = brain.cortex.router(fused) if brain.cortex.router is not None else None
        probs = (
            torch.softmax(logits, dim=-1)[0].detach().cpu().numpy().tolist()
            if logits is not None
            else []
        )
        selected = [int(i) for i in top_idx[0].detach().cpu().tolist()] if top_idx.numel() > 0 else []
        meta = [
            {
                "id": m.module_id,
                "protected": bool(m.protected),
                "usage_ema": round(float(m.usage_ema), 3),
                "hidden_dim": int(m.hidden_dim),
            }
            for m in brain.cortex.meta
        ]
        return {"selected": selected, "probs": [round(float(x), 4) for x in probs], "meta": meta}

    def _expert_payload_single(
        self, cortex: Any, probs_t: torch.Tensor
    ) -> dict[str, Any]:
        probs = probs_t[0].detach().cpu().numpy().tolist() if probs_t.numel() > 0 else []
        k = min(int(cortex.top_k), len(probs))
        selected = np.argsort(probs)[::-1][:k].astype(int).tolist() if probs else []
        meta = [
            {
                "id": m.module_id,
                "protected": bool(m.protected),
                "usage_ema": round(float(m.usage_ema), 3),
                "hidden_dim": int(m.hidden_dim),
            }
            for m in cortex.meta
        ]
        return {"selected": selected, "probs": [round(float(x), 4) for x in probs], "meta": meta}

    def _drive_info(self, energy: float, health: float) -> tuple[float, str]:
        _, play_gate, mode = self.drives.evaluate_state(energy, health)
        return float(play_gate), str(mode)

    def _probe_stage6(self) -> dict[str, Any]:
        agents_tel: list[dict[str, Any]] = []
        obs_list: list[MultiAgentObservation] = self.obs
        for a, brain in enumerate(self.brains):
            o = obs_list[a]
            s_t = torch.from_numpy(o.self_state[None]).to(self.device)
            e_t = torch.from_numpy(o.entities[None]).to(self.device)
            m_t = torch.from_numpy(o.entity_mask[None]).to(self.device)
            ps_t = torch.from_numpy(o.peer_signals[None]).to(self.device)
            pm_t = torch.from_numpy(o.peer_mask[None]).to(self.device)

            sens_lat, _ = brain.encoder(s_t, e_t, m_t)
            comm_emb = brain.comm_encoder(ps_t, pm_t)
            has_peer = pm_t.any(dim=-1, keepdim=True).to(sens_lat.dtype)
            fused = sens_lat + brain.comm_fusion(torch.cat([sens_lat, comm_emb], dim=-1)) * has_peer
            routed, c_info = brain.cortex(fused, update_usage=False)
            top_idx = c_info["top_idx"]

            feat = brain.policy_features(routed, comm_emb, pm_t, sens_lat=sens_lat)
            fast_d = brain.plastic_head(routed) if brain.use_plasticity else torch.zeros(1, 2, device=self.device)
            act_mean = torch.tanh(brain.actor_mean(feat) + fast_d)[0].detach().cpu().numpy().tolist()
            val = float(brain.critic(feat).squeeze(-1).item())
            sig_logits = brain.comm_head(feat)
            sig_probs = torch.softmax(sig_logits, dim=-1)[0].detach().cpu().numpy().tolist()
            sig_tok = int(torch.argmax(sig_logits, dim=-1).item())

            pred = brain.peer_predictor(sens_lat, comm_emb)[0]
            coop_prob = float(torch.sigmoid(pred[0]).item())
            pred_dx = float(torch.tanh(pred[1]).item())
            pred_dy = float(torch.tanh(pred[2]).item())
            play_gate, drive_mode = self._drive_info(float(o.self_state[4]), float(o.self_state[5]))

            agents_tel.append(
                {
                    "index": a,
                    "energy": round(float(self.world.energy[a]), 4),
                    "health": round(float(self.world.health[a]), 4),
                    "mode": drive_mode,
                    "play_gate": round(play_gate, 3),
                    "action": [round(float(act_mean[0]), 3), round(float(act_mean[1]), 3)],
                    "fast_delta": [round(float(fast_d[0, 0].item()), 4), round(float(fast_d[0, 1].item()), 4)],
                    "value": round(val, 3),
                    "reward_ep": round(float(self.episode_rewards[a]), 3),
                    "sig_sent": sig_tok,
                    "sig_probs": [round(float(p), 4) for p in sig_probs],
                    "sig_counts": self.sig_counts[a].tolist(),
                    "peer_signals_seen": [
                        int(np.argmax(o.peer_signals[slot]))
                        for slot in range(len(o.peer_mask))
                        if bool(o.peer_mask[slot])
                    ],
                    "tom": {
                        "coop_prob": round(coop_prob, 3),
                        "dx": round(pred_dx, 3),
                        "dy": round(pred_dy, 3),
                    },
                    "experts": self._expert_payload_multi(brain, fused, top_idx),
                }
            )
        return {
            "agents": agents_tel,
            "coop_unlocks": int(self.coop_unlocks),
            "ablations": {
                "mute": self.mute_channel,
                "scramble": self.scramble_signals,
                "solo": self.solo_ablation,
            },
        }

    def _probe_stage5(self) -> dict[str, Any]:
        brain: Stage5HierarchicalBrain = self.brains[0]
        o: WorldObservation = self.obs
        s_t = torch.from_numpy(o.self_state[None]).to(self.device)
        e_t = torch.from_numpy(o.entities[None]).to(self.device)
        m_t = torch.from_numpy(o.entity_mask[None]).to(self.device)
        base_lat, _ = brain.encoder(s_t, e_t, m_t)
        routed_lat, probs_t = brain.cortex(base_lat, update_usage=False)
        goal_ctx, _ = brain.manager.resolve_goal_context(
            e_t, m_t, self._s5_sig, self._s5_hint, self._s5_null, self._s5_sk
        )
        fast_d = brain.plastic_head(routed_lat) if brain.use_plasticity else torch.zeros(1, 2, device=self.device)
        dist, val_t, ws_vec, ws_w = brain.forward_workspace_and_worker(
            routed_lat, s_t, goal_ctx, risk_summary=self._s5_risk_sum, fast_delta=fast_d
        )
        act_t = torch.tanh(dist.mean)
        diag = brain.self_model(routed_lat, ws_vec, act_t, e_t, m_t)
        play_gate, drive_mode = self._drive_info(float(o.self_state[4]), float(o.self_state[5]))
        # Probe/stage4 continues below
        return {
            "agents": [
                {
                    "index": 0,
                    "energy": round(float(self.world.energy), 4),
                    "health": round(float(self.world.health), 4),
                    "mode": drive_mode,
                    "play_gate": round(play_gate, 3),
                    "action": [round(float(act_t[0, 0].item()), 3), round(float(act_t[0, 1].item()), 3)],
                    "fast_delta": [round(float(fast_d[0, 0].item()), 4), round(float(fast_d[0, 1].item()), 4)],
                    "value": round(float(val_t[0].item()), 3),
                    "reward_ep": round(float(self.episode_rewards[0]), 3),
                    "experts": self._expert_payload_single(brain.cortex, probs_t),
                    "self_model": {
                        "mode": "PAUSE_SIMULATE" if bool(diag["pause_and_simulate"][0].item()) else "FAST_INSTINCT",
                        "trap_alert": bool(diag["trap_alert"][0].item()),
                        "pred_wm_error": round(float(diag["pred_wm_error"][0].item()), 4),
                        "pred_hazard_risk": round(float(diag["pred_hazard_risk"][0].item()), 4),
                        "epistemic_uncertainty": round(float(diag["epistemic_uncertainty"][0].item()), 4),
                    },
                    "workspace": {
                        "streams": list(WORKSPACE_STREAMS),
                        "weights": [round(float(w), 4) for w in ws_w[0].detach().cpu().tolist()],
                    },
                    "hierarchy": {
                        "active_skill": int(self._s5_sk[0].item()),
                        "macro_steps_left": int(self._s5_macro_left),
                        "goal_hint": [round(float(self._s5_hint[0, 0].item()), 3), round(float(self._s5_hint[0, 1].item()), 3)],
                    },
                }
            ],
            "puzzle": {
                "switch_open": bool(self.world.switch_open),
                "gate_crossed": bool(self.world.gate_crossed),
                "puzzle_solved": bool(self.world.puzzle_solved),
            },
        }

    def _probe_stage4(self) -> dict[str, Any]:
        brain: Stage4ModularBrain = self.brains[0]
        o: WorldObservation = self.obs
        s_t = torch.from_numpy(o.self_state[None]).to(self.device)
        e_t = torch.from_numpy(o.entities[None]).to(self.device)
        m_t = torch.from_numpy(o.entity_mask[None]).to(self.device)
        base_lat, _ = brain.encoder(s_t, e_t, m_t)
        routed_lat, probs_t = brain.cortex(base_lat, update_usage=False)
        fast_d = brain.plastic_head(routed_lat) if brain.use_plasticity else torch.zeros(1, 2, device=self.device)
        dist, val_t = brain._dist_and_value(routed_lat, fast_delta=fast_d)
        act_t = torch.tanh(dist.mean)
        play_gate, drive_mode = self._drive_info(float(o.self_state[4]), float(o.self_state[5]))

        return {
            "agents": [
                {
                    "index": 0,
                    "energy": round(float(self.world.energy), 4),
                    "health": round(float(self.world.health), 4),
                    "mode": drive_mode,
                    "play_gate": round(play_gate, 3),
                    "action": [round(float(act_t[0, 0].item()), 3), round(float(act_t[0, 1].item()), 3)],
                    "fast_delta": [round(float(fast_d[0, 0].item()), 4), round(float(fast_d[0, 1].item()), 4)],
                    "value": round(float(val_t[0].item()), 3),
                    "reward_ep": round(float(self.episode_rewards[0]), 3),
                    "experts": self._expert_payload_single(brain.cortex, probs_t),
                }
            ]
        }

    @torch.no_grad()
    def step_once(self) -> dict[str, Any]:
        """Advance physics + brain inference/plasticity by one timestep."""
        if self.stage == "stage7":
            self._step_stage7()
        elif self.stage == "stage6":
            self._step_stage6()
        elif self.stage == "stage5":
            self._step_stage5()
        else:
            self._step_stage4()
        return self.snapshot_frame()

    def _step_stage7(self) -> None:
        if self._s7_brain is None or self._s7_ctx is None or self._s7_router is None:
            return
        if not self._s7_router.has_any_configured_key():
            self._log_event("Add API key to .env or enable Demo Mode to step AI agent automatically", "warn")
            self.last_telemetry = self._probe_stage7()
            return
        if self._s7_ctx.solved or self._s7_ctx.step_idx >= self._s7_ctx.max_steps:
            self._s7_brain.finish_task(self._s7_ctx)
            self._s7_vault.run_sleep_compression()
            self._log_event(
                "Task solved & compressed into SkillVault!" if self._s7_ctx.solved else "Task step limit reached.",
                "success" if self._s7_ctx.solved else "warn",
            )
            self.last_telemetry = self._probe_stage7()
            return

        try:
            rec = self._s7_brain.step_task(self._s7_ctx, self.world)
        except AllModelsExhaustedError as exc:
            self._log_event(f"All API models exhausted/cooled down: {exc}", "warn")
            self.last_telemetry = self._probe_stage7()
            return

        if rec is not None:
            self.episode_steps = int(self._s7_ctx.step_idx)
            self._s7_terminal.append(
                {
                    "step": rec.step,
                    "command": rec.command,
                    "exit_code": rec.exit_code,
                    "stdout": rec.stdout,
                    "stderr": rec.stderr,
                    "provider": rec.provider,
                    "model": rec.model,
                    "decision": rec.self_model_decision,
                    "curiosity": rec.curiosity_progress,
                }
            )
            if self._s7_ctx.solved:
                self._s7_brain.finish_task(self._s7_ctx)
                self._s7_vault.run_sleep_compression()
                self._log_event(f"Goal solved in {rec.step} steps!", "success")
        self.last_telemetry = self._probe_stage7()

    def _step_stage6(self) -> None:
        n_agents = len(self.brains)
        obs_list: list[MultiAgentObservation] = self.obs
        acts_np = np.zeros((n_agents, 2), dtype=np.float32)
        sigs_np = np.zeros(n_agents, dtype=np.int64)
        agents_tel: list[dict[str, Any]] = []
        latents_step: list[torch.Tensor] = []

        det = self.deterministic and not self.live_learning
        for a, brain in enumerate(self.brains):
            o = obs_list[a]
            s_t = torch.from_numpy(o.self_state[None]).to(self.device)
            e_t = torch.from_numpy(o.entities[None]).to(self.device)
            m_t = torch.from_numpy(o.entity_mask[None]).to(self.device)
            ps_t = torch.from_numpy(o.peer_signals[None]).to(self.device)
            pm_t = torch.from_numpy(o.peer_mask[None]).to(self.device)

            sens_lat, _ = brain.encoder(s_t, e_t, m_t)
            comm_emb = brain.comm_encoder(ps_t, pm_t)
            has_peer = pm_t.any(dim=-1, keepdim=True).to(sens_lat.dtype)
            fused = sens_lat + brain.comm_fusion(torch.cat([sens_lat, comm_emb], dim=-1)) * has_peer
            routed, c_info = brain.cortex(fused, update_usage=False)
            top_idx = c_info["top_idx"]
            feat = brain.policy_features(routed, comm_emb, pm_t, sens_lat=sens_lat)

            act_t, _, _, sig_t, _, sig_probs, val_t, _, _, fast_d = brain.act(
                s_t, e_t, m_t, ps_t, pm_t, deterministic=det
            )
            greedy_t = torch.tanh(brain.actor_mean(feat) + fast_d)
            if self.live_learning:
                brain.plastic_head.accumulate_trace(routed, act_t - greedy_t)

            acts_np[a] = act_t[0].detach().cpu().numpy()
            tok = int(sig_t[0].item())
            sigs_np[a] = tok
            self.sig_counts[a, tok] += 1
            latents_step.append(routed)

            pred = brain.peer_predictor(sens_lat, comm_emb)[0]
            play_gate, drive_mode = self._drive_info(float(o.self_state[4]), float(o.self_state[5]))
            agents_tel.append(
                {
                    "index": a,
                    "energy": float(self.world.energy[a]),
                    "health": float(self.world.health[a]),
                    "mode": drive_mode,
                    "play_gate": round(play_gate, 3),
                    "action": [round(float(acts_np[a, 0]), 3), round(float(acts_np[a, 1]), 3)],
                    "fast_delta": [round(float(fast_d[0, 0].item()), 4), round(float(fast_d[0, 1].item()), 4)],
                    "value": round(float(val_t[0].item()), 3),
                    "reward_ep": 0.0,
                    "sig_sent": tok,
                    "sig_probs": [round(float(x), 4) for x in sig_probs[0].detach().cpu().tolist()],
                    "sig_counts": self.sig_counts[a].tolist(),
                    "peer_signals_seen": [
                        int(np.argmax(o.peer_signals[slot]))
                        for slot in range(len(o.peer_mask))
                        if bool(o.peer_mask[slot])
                    ],
                    "tom": {
                        "coop_prob": round(float(torch.sigmoid(pred[0]).item()), 3),
                        "dx": round(float(torch.tanh(pred[1]).item()), 3),
                        "dy": round(float(torch.tanh(pred[2]).item()), 3),
                    },
                    "experts": self._expert_payload_multi(brain, fused, top_idx),
                }
            )

        prev_e = self.world.energy.copy()
        prev_h = self.world.health.copy()
        next_obs, info = self.world.step(acts_np, sigs_np)
        self.obs = next_obs
        self.episode_steps += 1
        unlock_now = int(info["total_coop_unlocks"])
        self.coop_unlocks += unlock_now
        if unlock_now > 0:
            self._log_event(f"Cooperative heavy block unlocked! (total={self.coop_unlocks})", "success")

        done_flag = bool(info["died"] or info["timed_out"])
        for a in range(n_agents):
            de = float(info["energy"][a] - prev_e[a])
            dh = float(info["health"][a] - prev_h[a])
            r_a = (
                1.4 * (de + dh)
                + 0.005 * float(info["ate_food"][a])
                - 0.10 * (1.0 if info["hit_hazard"][a] else 0.0)
                + 5.0 * float(info["agent_coop_unlocks"][a])
                - (2.0 if info["died"] else 0.0)
            )
            self.episode_rewards[a] += r_a
            agents_tel[a]["energy"] = round(float(self.world.energy[a]), 4)
            agents_tel[a]["health"] = round(float(self.world.health[a]), 4)
            agents_tel[a]["reward_ep"] = round(float(self.episode_rewards[a]), 3)
            if self.live_learning:
                rew_t = torch.tensor([r_a], dtype=torch.float32, device=self.device)
                done_t = torch.tensor([1.0 if done_flag else 0.0], dtype=torch.float32, device=self.device)
                self.brains[a].plastic_head.apply_neuromodulator(rew_t, torch.zeros_like(rew_t), done_t)

        self.last_telemetry = {
            "agents": agents_tel,
            "coop_unlocks": int(self.coop_unlocks),
            "ablations": {
                "mute": self.mute_channel,
                "scramble": self.scramble_signals,
                "solo": self.solo_ablation,
            },
        }
        if done_flag:
            reason = "timeout" if info["timed_out"] else "agent depleted"
            self._log_event(f"Episode ended ({reason}); auto-reset.", "warn" if info["died"] else "info")
            self.reset()

    def _step_stage5(self) -> None:
        brain: Stage5HierarchicalBrain = self.brains[0]
        o: WorldObservation = self.obs
        s_t = torch.from_numpy(o.self_state[None]).to(self.device)
        e_t = torch.from_numpy(o.entities[None]).to(self.device)
        m_t = torch.from_numpy(o.entity_mask[None]).to(self.device)

        base_lat, _ = brain.encoder(s_t, e_t, m_t)
        routed_lat, probs_t = brain.cortex(base_lat, update_usage=False)
        if self._s5_macro_left <= 0:
            plan = brain.manager.select_macro_option(
                routed_lat, s_t, e_t, m_t, deterministic=self.deterministic and not self.live_learning, temperature=0.45
            )
            self._s5_sig = plan["goal_sig"]
            self._s5_hint = plan["goal_pos_hint"]
            self._s5_null = plan["is_null"]
            self._s5_sk = plan["skill_choice"]
            self._s5_macro_left = brain.macro_horizon

        goal_ctx, new_hint = brain.manager.resolve_goal_context(
            e_t, m_t, self._s5_sig, self._s5_hint, self._s5_null, self._s5_sk
        )
        self._s5_hint = new_hint

        play_gate, drive_mode = self._drive_info(float(o.self_state[4]), float(o.self_state[5]))
        out = brain.act_hierarchical(
            s_t,
            e_t,
            m_t,
            goal_ctx=goal_ctx,
            play_gate=torch.tensor([play_gate], dtype=torch.float32, device=self.device),
            prev_risk_summary=self._s5_risk_sum,
            use_self_model_switch=True,
            deep_horizon=5,
            deep_candidates=8,
        )
        self._s5_risk_sum = out["risk_summary"]
        act_t = out["action"]
        act_np = act_t[0].detach().cpu().numpy()

        next_obs, ev = self.world.step(act_np)
        self.obs = next_obs
        self._s5_macro_left -= 1
        self.episode_steps += 1
        r_step = float(ev["puzzle_reward"])
        self.episode_rewards[0] += r_step

        if ev.get("just_opened_switch"):
            self._s5_switch_seen = True
            self._s5_macro_left = 0
            self._log_event("Puzzle Switch activated -> Gate opened!", "success")
        if ev.get("just_crossed_gate"):
            self._s5_gate_seen = True
            self._s5_macro_left = 0
            self._log_event("Crossed open Gate into Vault chamber!", "success")
        if ev.get("solved_puzzle"):
            self._s5_solved = True
            self._log_event("Puzzle Solved! Vault energy cache reached.", "success")
        if bool(out["trap_alert"][0].item()):
            self._log_event("Self-Model TRAP ALERT -> Pause & Simulate active", "warn")

        if self.live_learning:
            fast_d = out["fast_delta"]
            rew_t = torch.tensor([r_step], dtype=torch.float32, device=self.device)
            done_t = torch.tensor([1.0 if ev["done"] else 0.0], dtype=torch.float32, device=self.device)
            brain.plastic_head.accumulate_trace(routed_lat, act_t - (act_t - fast_d))
            brain.plastic_head.apply_neuromodulator(rew_t, out["pred_wm_error"], done_t)

        self.last_telemetry = {
            "agents": [
                {
                    "index": 0,
                    "energy": round(float(self.world.energy), 4),
                    "health": round(float(self.world.health), 4),
                    "mode": drive_mode,
                    "play_gate": round(play_gate, 3),
                    "action": [round(float(act_np[0]), 3), round(float(act_np[1]), 3)],
                    "fast_delta": [round(float(out["fast_delta"][0, 0].item()), 4), round(float(out["fast_delta"][0, 1].item()), 4)],
                    "value": round(float(out["value"][0].item()), 3),
                    "reward_ep": round(float(self.episode_rewards[0]), 3),
                    "experts": self._expert_payload_single(brain.cortex, probs_t),
                    "self_model": {
                        "mode": "PAUSE_SIMULATE" if bool(out["pause_and_simulate"][0].item()) else "FAST_INSTINCT",
                        "trap_alert": bool(out["trap_alert"][0].item()),
                        "pred_wm_error": round(float(out["pred_wm_error"][0].item()), 4),
                        "pred_hazard_risk": round(float(out["pred_hazard_risk"][0].item()), 4),
                        "epistemic_uncertainty": round(float(out["epistemic_uncertainty"][0].item()), 4),
                    },
                    "workspace": {
                        "streams": list(WORKSPACE_STREAMS),
                        "weights": [round(float(w), 4) for w in out["workspace_weights"][0].detach().cpu().tolist()],
                    },
                    "hierarchy": {
                        "active_skill": int(self._s5_sk[0].item()),
                        "macro_steps_left": int(self._s5_macro_left),
                        "goal_hint": [round(float(self._s5_hint[0, 0].item()), 3), round(float(self._s5_hint[0, 1].item()), 3)],
                    },
                }
            ],
            "puzzle": {
                "switch_open": bool(self.world.switch_open),
                "gate_crossed": bool(self.world.gate_crossed),
                "puzzle_solved": bool(self.world.puzzle_solved),
            },
        }
        if ev["done"]:
            self.reset()

    def _step_stage4(self) -> None:
        brain: Stage4ModularBrain = self.brains[0]
        o: WorldObservation = self.obs
        s_t = torch.from_numpy(o.self_state[None]).to(self.device)
        e_t = torch.from_numpy(o.entities[None]).to(self.device)
        m_t = torch.from_numpy(o.entity_mask[None]).to(self.device)
        base_lat, _ = brain.encoder(s_t, e_t, m_t)
        routed_lat, probs_t = brain.cortex(base_lat, update_usage=False)
        play_gate, drive_mode = self._drive_info(float(o.self_state[4]), float(o.self_state[5]))

        act_t, _, _, val_t, _, fast_d = brain.act_with_imagination(
            s_t,
            e_t,
            m_t,
            play_gate=torch.tensor([play_gate], dtype=torch.float32, device=self.device),
            horizon=4,
            num_candidates=6,
            use_imagination=True,
        )
        if self.deterministic and not self.live_learning:
            act_t = torch.tanh(brain._dist_and_value(routed_lat, fast_delta=fast_d)[0].mean)
        else:
            greedy_t = torch.tanh(brain._dist_and_value(routed_lat, fast_delta=fast_d)[0].mean)
            if self.live_learning:
                brain.plastic_head.accumulate_trace(routed_lat, act_t - greedy_t)

        act_np = act_t[0].detach().cpu().numpy()
        prev_e = float(self.world.energy)
        prev_h = float(self.world.health)
        next_obs, info = self.world.step(act_np)
        self.obs = next_obs
        self.episode_steps += 1
        r_step = (
            1.4 * ((float(info["energy"]) - prev_e) + (float(info["health"]) - prev_h))
            + 0.20 * float(info["ate_food"])
            - 0.25 * (1.0 if info["hit_hazard"] else 0.0)
            - (2.0 if info["died"] else 0.0)
        )
        self.episode_rewards[0] += r_step
        done_flag = bool(info["died"] or info["timed_out"])

        if self.live_learning:
            rew_t = torch.tensor([r_step], dtype=torch.float32, device=self.device)
            done_t = torch.tensor([1.0 if done_flag else 0.0], dtype=torch.float32, device=self.device)
            brain.plastic_head.apply_neuromodulator(rew_t, torch.zeros_like(rew_t), done_t)

        self.last_telemetry = {
            "agents": [
                {
                    "index": 0,
                    "energy": round(float(self.world.energy), 4),
                    "health": round(float(self.world.health), 4),
                    "mode": drive_mode,
                    "play_gate": round(play_gate, 3),
                    "action": [round(float(act_np[0]), 3), round(float(act_np[1]), 3)],
                    "fast_delta": [round(float(fast_d[0, 0].item()), 4), round(float(fast_d[0, 1].item()), 4)],
                    "value": round(float(val_t[0].item()), 3),
                    "reward_ep": round(float(self.episode_rewards[0]), 3),
                    "experts": self._expert_payload_single(brain.cortex, probs_t),
                }
            ]
        }
        if done_flag:
            self._log_event("Episode ended; auto-reset.", "warn" if info["died"] else "info")
            self.reset()

    def _serialize_entities(self) -> list[dict[str, Any]]:
        if self.stage == "stage7":
            return []
        entities: list[dict[str, Any]] = []
        is_ma = self.stage == "stage6"
        type_map = _STAGE6_ETYPE_NAMES if is_ma else _SINGLE_ETYPE_NAMES
        n_agents = len(self.brains)

        for idx in range(int(self.world.total_entities)):
            px, py = float(self.world.pos[idx, 0]), float(self.world.pos[idx, 1])
            if px < -50.0 or py < -50.0:
                continue
            et_code = int(self.world.etype[idx])
            role = type_map.get(et_code, "unknown")
            if is_ma and idx < n_agents:
                role = "agent"
            elif not is_ma and idx == 0:
                role = "agent"
            elif isinstance(self.world, PuzzlePhysics2DWorld):
                if idx == self.world._gate_idx:
                    role = "gate_open" if self.world.switch_open else "gate_locked"
                elif idx == self.world._switch_idx:
                    role = "switch_on" if self.world.switch_open else "switch_off"
                elif idx == self.world._vault_food_idx:
                    role = "vault"

            primed = False
            charge = 0
            if is_ma and self.world._heavy_slice.start <= idx < self.world._heavy_slice.stop:
                local_h = idx - self.world._heavy_slice.start
                primed = (
                    local_h == self.world.active_heavy_idx
                    and int(self.world.heavy_cooldown[local_h]) == 0
                )
                charge = int(self.world.heavy_charge[local_h])

            is_trap = isinstance(self.world, PuzzlePhysics2DWorld) and self.world._novel_trap_idx == idx
            entities.append(
                {
                    "index": idx,
                    "role": role,
                    "x": round(px, 4),
                    "y": round(py, 4),
                    "vx": round(float(self.world.vel[idx, 0]), 3),
                    "vy": round(float(self.world.vel[idx, 1]), 3),
                    "radius": round(float(self.world.radius[idx]), 3),
                    "signal": round(float(self.world.signal[idx]), 3),
                    "agent_idx": idx if role == "agent" else None,
                    "primed": primed,
                    "charge": charge,
                    "is_trap": bool(is_trap),
                }
            )
        return entities

    def snapshot_frame(self) -> dict[str, Any]:
        """Serialize complete current frame for WebSocket streaming & REST inspection."""
        if self.stage == "stage7":
            return {
                "preset_id": self.preset_id,
                "stage": self.stage,
                "title": self.title,
                "step": int(self.episode_steps),
                "world": {
                    "size": 10.0,
                    "vision_radius": 0.0,
                    "regime_key": "A",
                    "regime_name": self.world.stats().get("backend", "ubuntu_sandbox"),
                    "thrust_rot_deg": 0,
                    "swap_food_and_hazard": False,
                    "entities": [],
                },
                "options": {
                    "deterministic": self.deterministic,
                    "live_learning": self.live_learning,
                    "speed": self.speed,
                },
                "telemetry": self.last_telemetry,
                "events": list(self.events),
            }
        reg: RegimeSpec | None = getattr(self.world, "regime", None)
        return {
            "preset_id": self.preset_id,
            "stage": self.stage,
            "title": self.title,
            "step": int(self.episode_steps),
            "world": {
                "size": float(self.world.cfg.world_size),
                "vision_radius": float(self.world.cfg.vision_radius),
                "regime_key": self.regime_key,
                "regime_name": reg.name if reg else "puzzle_arena",
                "thrust_rot_deg": int(reg.thrust_rot_deg) if reg else 0,
                "swap_food_and_hazard": bool(reg.swap_food_and_hazard) if reg else False,
                "entities": self._serialize_entities(),
            },
            "options": {
                "deterministic": self.deterministic,
                "live_learning": self.live_learning,
                "speed": self.speed,
            },
            "telemetry": self.last_telemetry,
            "events": list(self.events),
        }
