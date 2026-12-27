"""Stage 7 Executive Seed Brain combining Multi-API cortex, Drives, Curiosity, Self-Model & SkillVault."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any

from seed_brain.brain.api_router import MultiProviderRouter, RouterResponse
from seed_brain.brain.drives import HomeostaticDrives
from seed_brain.world.ubuntu_sandbox import (
    BaseOSSandbox,
    CommandResult,
    assess_command_risk,
)


@dataclass
class CompiledOSSkill:
    """Reusable multi-step OS/coding recipe compressed during Sleep cycles."""

    skill_id: str
    domain_tag: str
    trigger_keywords: list[str]
    description: str
    steps: list[dict[str, Any]]
    reuse_count: int = 0
    success_count: int = 0

    def match_score(self, goal: str, files: list[str]) -> float:
        text = (goal + " " + " ".join(files)).lower()
        hits = sum(1 for kw in self.trigger_keywords if kw.lower() in text)
        return hits / max(1, len(self.trigger_keywords))


@dataclass
class OSEpisodeMemoryEntry:
    """Episodic recall item storing solved OS traces & failure lessons without forgetting."""

    domain_tag: str
    goal: str
    error_signature: str
    winning_actions: list[dict[str, Any]]
    reward: float
    step_count: int


class OSSkillVault:
    """Persistent Sleep Skill Compression library + cross-domain Episodic Memory."""

    def __init__(self, vault_dir: str | Path | None = None) -> None:
        self.vault_dir = Path(vault_dir) if vault_dir else None
        self.skills: dict[str, CompiledOSSkill] = {}
        self.episodes: list[OSEpisodeMemoryEntry] = []
        self.pending_traces: list[OSEpisodeMemoryEntry] = []
        self.distill_cycles = 0

    def record_episode(
        self,
        domain_tag: str,
        goal: str,
        error_signature: str,
        winning_actions: list[dict[str, Any]],
        reward: float,
        success: bool,
    ) -> None:
        entry = OSEpisodeMemoryEntry(
            domain_tag=domain_tag,
            goal=goal,
            error_signature=error_signature,
            winning_actions=winning_actions,
            reward=reward,
            step_count=len(winning_actions),
        )
        self.episodes.append(entry)
        if success and len(winning_actions) >= 2:
            self.pending_traces.append(entry)

    def retrieve_relevant_memories(self, goal: str, k: int = 3) -> list[OSEpisodeMemoryEntry]:
        goal_words = set(re.findall(r"[a-z0-9_]+", goal.lower()))
        scored: list[tuple[float, OSEpisodeMemoryEntry]] = []
        for ep in self.episodes:
            ep_words = set(re.findall(r"[a-z0-9_]+", (ep.goal + " " + ep.domain_tag).lower()))
            overlap = len(goal_words & ep_words) / max(1, len(goal_words | ep_words))
            scored.append((overlap + 0.1 * max(0.0, ep.reward), ep))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [ep for _, ep in scored[:k]]

    def find_matching_skill(self, goal: str, files: list[str], min_score: float = 0.50) -> CompiledOSSkill | None:
        best_skill: CompiledOSSkill | None = None
        best_score = min_score
        for sk in self.skills.values():
            sc = sk.match_score(goal, files)
            if sc >= best_score:
                best_score = sc
                best_skill = sk
        return best_skill

    def run_sleep_compression(self) -> int:
        """Distill winning wake traces into reusable parameterized 1-call OS Skill tools."""
        created = 0
        self.distill_cycles += 1
        while self.pending_traces:
            trace = self.pending_traces.pop(0)
            tokens = [
                tok
                for tok in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{2,}", trace.goal + " " + trace.domain_tag)
                if tok.lower() not in {"the", "and", "for", "with", "that", "from", "task", "file", "into"}
            ]
            keywords = sorted(set(t.lower() for t in tokens))[:6]
            if not keywords:
                keywords = [trace.domain_tag.lower()]

            dup_key = None
            for sk_id, sk in self.skills.items():
                if sk.domain_tag == trace.domain_tag and set(sk.trigger_keywords) == set(keywords):
                    dup_key = sk_id
                    break

            raw_steps = [
                dict(act) for act in trace.winning_actions if act.get("type") in ("write_file", "run")
            ]
            if not raw_steps:
                continue

            # Generalize single-file script names to {target_py} / {target_cfg} when applicable
            compressed_steps = self._parameterize_steps(raw_steps)

            if dup_key is not None:
                if len(compressed_steps) <= len(self.skills[dup_key].steps):
                    self.skills[dup_key].steps = compressed_steps
                self.skills[dup_key].success_count += 1
            else:
                sk_id = f"skill_{trace.domain_tag}_{len(self.skills) + 1}"
                self.skills[sk_id] = CompiledOSSkill(
                    skill_id=sk_id,
                    domain_tag=trace.domain_tag,
                    trigger_keywords=keywords,
                    description=f"Compressed recipe for {trace.domain_tag}: {trace.goal[:80]}",
                    steps=compressed_steps,
                    success_count=1,
                )
                created += 1
                self._persist_skill(self.skills[sk_id])
        return created

    @staticmethod
    def _parameterize_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Keep only state-producing write_file/build steps and deduplicate repeated targets cleanly.
        mutating = [
            dict(s)
            for s in steps
            if s.get("type") == "write_file" or (s.get("type") == "run" and s.get("cmd", "").strip() != "ls")
        ] or [dict(s) for s in steps]
        # Collapse earlier overwrites of the same path so the skill keeps only the final solution state.
        deduped: list[dict[str, Any]] = []
        seen_paths: set[str] = set()
        for s in reversed(mutating):
            if s.get("type") == "write_file":
                p = str(s.get("path", ""))
                if p in seen_paths:
                    continue
                seen_paths.add(p)
            deduped.append(s)
        deduped.reverse()

        written_files = [s["path"] for s in deduped if s.get("type") == "write_file" and "path" in s]
        non_test_py = [f for f in written_files if f.endswith(".py") and not Path(f).name.startswith("test_")]
        unique_py = list(dict.fromkeys(non_test_py))
        src_name = unique_py[0] if len(unique_py) == 1 else None
        out: list[dict[str, Any]] = []
        for s in deduped:
            item = dict(s)
            if src_name:
                if "path" in item and item["path"] == src_name:
                    item["path"] = "{target_py}"
                if "cmd" in item and src_name in item["cmd"]:
                    item["cmd"] = item["cmd"].replace(src_name, "{target_py}")
            out.append(item)
        return out

    @staticmethod
    def instantiate_skill_steps(
        skill: CompiledOSSkill, files_now: list[str], goal: str
    ) -> list[dict[str, Any]]:
        goal_py = re.findall(r"[A-Za-z0-9_./-]+\.py", goal)
        cand_py = [f for f in files_now if f.endswith(".py") and not Path(f).name.startswith("test_")]
        target_py = goal_py[0] if goal_py else (cand_py[0] if cand_py else "solution.py")
        resolved: list[dict[str, Any]] = []
        for s in skill.steps:
            item = dict(s)
            if "path" in item:
                item["path"] = str(item["path"]).replace("{target_py}", target_py)
            if "cmd" in item:
                item["cmd"] = str(item["cmd"]).replace("{target_py}", target_py)
            resolved.append(item)
        return resolved

    def _persist_skill(self, skill: CompiledOSSkill) -> None:
        if self.vault_dir is None:
            return
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        path = self.vault_dir / f"{skill.skill_id}.json"
        path.write_text(json.dumps(asdict(skill), indent=2), encoding="utf-8")

    def export_state(self) -> dict[str, Any]:
        return {
            "distill_cycles": self.distill_cycles,
            "skills": {k: asdict(v) for k, v in self.skills.items()},
            "episodes": [asdict(ep) for ep in self.episodes[-64:]],
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self.distill_cycles = int(state.get("distill_cycles", 0))
        self.skills = {
            k: CompiledOSSkill(**v) for k, v in (state.get("skills") or {}).items()
        }
        self.episodes = [
            OSEpisodeMemoryEntry(**ep) for ep in (state.get("episodes") or [])
        ]

    def summary(self) -> dict[str, Any]:
        return {
            "num_skills": len(self.skills),
            "episodes_recorded": len(self.episodes),
            "distill_cycles": self.distill_cycles,
            "total_skill_reuses": sum(s.reuse_count for s in self.skills.values()),
            "skill_ids": list(self.skills.keys()),
        }


def _parse_action_json(raw_text: str) -> dict[str, Any]:
    """Extract structured JSON action object robustly from LLM output."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    else:
        brace = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace:
            text = brace.group(0).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "type" in parsed:
            return parsed
    except Exception:
        pass
    # Clean fallback if plain single shell command was returned
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "ls")
    return {"type": "run", "cmd": first_line, "thought": "fallback shell parse"}


@dataclass
class OSStepRecord:
    """Single step trace recorded for telemetry, UI terminal & replay."""

    step: int
    drive_mode: str
    action_type: str
    command: str
    exit_code: int
    stdout: str
    stderr: str
    provider: str
    model: str
    risk_score: float
    curiosity_progress: float
    self_model_decision: str
    noisy_tv_flagged: bool = False
    reused_skill_id: str | None = None


@dataclass
class OSTaskContext:
    """Mutable live execution state for one single-steppable Stage 7 task."""

    goal: str
    domain_tag: str = "general"
    verify_cmd: str | None = None
    max_steps: int = 12
    step_idx: int = 0
    trace: list[OSStepRecord] = field(default_factory=list)
    winning_actions: list[dict[str, Any]] = field(default_factory=list)
    prev_error: float = 1.0
    solved: bool = False
    fail_streak: int = 0
    noisy_steps: int = 0
    trap_flagged: int = 0
    pre_snapshot_id: str | None = None
    recorded: bool = False


class OSSeedBrain:
    """Continual-learning Seed Brain executive agent operating inside UbuntuSandbox."""

    def __init__(
        self,
        router: MultiProviderRouter,
        vault: OSSkillVault | None = None,
        noisy_tv_patience: int = 2,
        uncertainty_snapshot_threshold: float = 0.45,
        enable_skill_reuse: bool = True,
        enable_curiosity_guard: bool = True,
        enable_self_model: bool = True,
    ) -> None:
        self.router = router
        self.vault = vault or OSSkillVault()
        self.drives = HomeostaticDrives()
        self.noisy_tv_patience = noisy_tv_patience
        self.uncertainty_snapshot_threshold = uncertainty_snapshot_threshold
        self.enable_skill_reuse = enable_skill_reuse
        self.enable_curiosity_guard = enable_curiosity_guard
        self.enable_self_model = enable_self_model

        self.noisy_command_strikes: dict[str, int] = {}
        self.blocked_noisy_cmds: set[str] = set()
        self.last_trace: list[OSStepRecord] = []
        self.trap_flags_triggered: int = 0
        self.snapshots_triggered: int = 0

    def _compute_drive_state(
        self, step_idx: int, max_steps: int, fail_streak: int
    ) -> tuple[float, str]:
        budget_rem = max(0.05, 1.0 - step_idx / max(1, max_steps))
        health = max(0.05, 1.0 - 0.18 * fail_streak)
        _, play_gate, raw_mode = self.drives.evaluate_state(budget_rem, health)
        mode = "SURVIVAL" if raw_mode == "SURVIVAL" else "OPEN_DISCOVERY"
        return play_gate, mode

    def _build_prompt(
        self,
        goal: str,
        sandbox: BaseOSSandbox,
        history: list[OSStepRecord],
        drive_mode: str,
        memories: list[OSEpisodeMemoryEntry],
        available_skill: CompiledOSSkill | None,
    ) -> list[dict[str, str]]:
        sys_prompt = (
            "You are Seed Brain Stage 7 running inside an isolated Ubuntu workspace.\n"
            "Return ONLY one compact JSON object on every turn:\n"
            '- {"type": "run", "cmd": "<bash command>", "thought": "<short reason>"}\n'
            '- {"type": "write_file", "path": "<relative path>", "content": "<full text>", "thought": "..."}\n'
            '- {"type": "use_skill", "skill_id": "<skill id>", "thought": "..."}\n'
            '- {"type": "done", "summary": "<result summary>"}\n'
            f"Current Drive Mode: {drive_mode}. Network: {sandbox.policy.network_mode.value}."
        )
        files = sandbox.list_files(limit=25)
        recent = [
            f"[{r.step}] {r.command} -> exit={r.exit_code} out={r.stdout[:220]!r} err={r.stderr[:140]!r}"
            for r in history[-5:]
        ]
        mem_lines = [
            f"- Domain={m.domain_tag} | Goal={m.goal} | Steps={m.step_count}"
            for m in memories
        ]
        skill_hint = (
            f"Matching Compiled Skill available: {available_skill.skill_id} ({available_skill.description})"
            if available_skill
            else "None"
        )
        user_prompt = (
            f"Goal: {goal}\n"
            f"Workspace files: {files}\n"
            f"{skill_hint}\n"
            f"Avoid blocked Noisy-TV commands: {sorted(self.blocked_noisy_cmds)}\n"
            f"Relevant Episodic Memories:\n{chr(10).join(mem_lines) if mem_lines else 'None'}\n"
            f"Recent Trace:\n{chr(10).join(recent) if recent else 'No commands run yet.'}"
        )
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def start_task(
        self,
        goal: str,
        sandbox: BaseOSSandbox,
        domain_tag: str = "general",
        verify_cmd: str | None = None,
        max_steps: int = 12,
    ) -> OSTaskContext:
        """Initialize an interactive or batch Stage 7 task context."""
        self.noisy_command_strikes.clear()
        self.blocked_noisy_cmds.clear()
        prev_error = 1.0
        if verify_cmd:
            v0 = sandbox.exec(verify_cmd)
            prev_error = 0.0 if v0.exit_code == 0 else 1.0
        return OSTaskContext(
            goal=goal,
            domain_tag=domain_tag,
            verify_cmd=verify_cmd,
            max_steps=max_steps,
            prev_error=prev_error,
            solved=(prev_error == 0.0),
        )

    def finish_task(self, ctx: OSTaskContext) -> dict[str, Any]:
        """Finalize episode reward & record trace into OSSkillVault once."""
        self.last_trace = ctx.trace
        reward = (1.5 if ctx.solved else -0.5) - 0.05 * len(ctx.trace)
        if not ctx.recorded:
            ctx.recorded = True
            self.vault.record_episode(
                domain_tag=ctx.domain_tag,
                goal=ctx.goal,
                error_signature=ctx.trace[-1].stderr if ctx.trace else "",
                winning_actions=ctx.winning_actions,
                reward=reward,
                success=ctx.solved,
            )
        return {
            "solved": ctx.solved,
            "steps_taken": len(ctx.trace),
            "noisy_steps": ctx.noisy_steps,
            "trap_flagged": ctx.trap_flagged,
            "reward": round(reward, 3),
            "trace": [asdict(r) for r in ctx.trace],
        }

    def step_task(self, ctx: OSTaskContext, sandbox: BaseOSSandbox) -> OSStepRecord | None:
        """Execute exactly one Seed Brain decision step inside sandbox."""
        if ctx.solved or ctx.step_idx >= ctx.max_steps:
            return None

        ctx.step_idx += 1
        step_idx = ctx.step_idx
        _, drive_mode = self._compute_drive_state(step_idx - 1, ctx.max_steps, ctx.fail_streak)
        files_now = sandbox.list_files(limit=30)
        matched_skill = (
            self.vault.find_matching_skill(ctx.goal, files_now)
            if self.enable_skill_reuse
            else None
        )

        # Fast path: compressed SkillVault macro reuse on step 1
        if matched_skill is not None and step_idx == 1:
            matched_skill.reuse_count += 1
            inst_steps = self.vault.instantiate_skill_steps(matched_skill, files_now, ctx.goal)
            all_ok = True
            last_res: CommandResult | None = None
            for sk_step in inst_steps:
                if sk_step.get("type") == "write_file":
                    last_res = sandbox.write_file(sk_step["path"], sk_step["content"])
                else:
                    last_res = sandbox.exec(str(sk_step["cmd"]))
                if last_res.exit_code != 0:
                    all_ok = False
            rec = OSStepRecord(
                step=step_idx,
                drive_mode=drive_mode,
                action_type="use_skill",
                command=f"skill:{matched_skill.skill_id} ({len(inst_steps)} ops)",
                exit_code=0 if all_ok and last_res else 1,
                stdout=last_res.stdout if last_res else "",
                stderr=last_res.stderr if last_res else "",
                provider="skill_vault",
                model=matched_skill.skill_id,
                risk_score=0.05,
                curiosity_progress=1.0 if all_ok else 0.0,
                self_model_decision="SKILL_REUSE",
                reused_skill_id=matched_skill.skill_id,
            )
            ctx.trace.append(rec)
            if ctx.verify_cmd:
                v_check = sandbox.exec(ctx.verify_cmd)
                ctx.solved = v_check.exit_code == 0
            else:
                ctx.solved = all_ok
            if ctx.solved:
                matched_skill.success_count += 1
                ctx.winning_actions.extend(matched_skill.steps)
                self.last_trace = ctx.trace
                return rec

        memories = self.vault.retrieve_relevant_memories(ctx.goal, k=2) if self.enable_skill_reuse else []
        messages = self._build_prompt(ctx.goal, sandbox, ctx.trace, drive_mode, memories, matched_skill)
        resp: RouterResponse = self.router.complete(messages)
        act = _parse_action_json(resp.text)
        atype = str(act.get("type", "run"))

        if atype == "done":
            if ctx.verify_cmd:
                v_done = sandbox.exec(ctx.verify_cmd)
                ctx.solved = v_done.exit_code == 0
            else:
                ctx.solved = True
            rec = OSStepRecord(
                step=step_idx,
                drive_mode=drive_mode,
                action_type="done",
                command=str(act.get("summary", "done")),
                exit_code=0 if ctx.solved else 1,
                stdout="verified ok" if ctx.solved else "verification failed",
                stderr="",
                provider=resp.provider,
                model=resp.model,
                risk_score=0.0,
                curiosity_progress=1.0 if ctx.solved else -0.1,
                self_model_decision="DONE_CHECK",
            )
            ctx.trace.append(rec)
            if not ctx.solved:
                ctx.fail_streak += 1
            self.last_trace = ctx.trace
            return rec

        if atype == "use_skill" and act.get("skill_id") in self.vault.skills:
            sk = self.vault.skills[str(act["skill_id"])]
            sk.reuse_count += 1
            inst_steps = self.vault.instantiate_skill_steps(sk, files_now, ctx.goal)
            last_r = CommandResult(command=sk.skill_id, exit_code=0, stdout="", stderr="", duration_ms=0.0)
            for sk_step in inst_steps:
                last_r = (
                    sandbox.write_file(sk_step["path"], sk_step["content"])
                    if sk_step.get("type") == "write_file"
                    else sandbox.exec(str(sk_step["cmd"]))
                )
            res = last_r
            cmd_label = f"skill:{sk.skill_id}"
            risk_info = {"risk_score": 0.1, "needs_snapshot": False}
        elif atype == "write_file":
            rel_p = str(act.get("path", "scratch.txt"))
            body = str(act.get("content", ""))
            risk_info = assess_command_risk(f"write_file {rel_p}")
            if self.enable_self_model and risk_info["needs_snapshot"]:
                ctx.pre_snapshot_id = sandbox.snapshot("pre_write")
                self.snapshots_triggered += 1
            res = sandbox.write_file(rel_p, body)
            cmd_label = f"write_file {rel_p}"
            if res.exit_code == 0:
                ctx.winning_actions.append({"type": "write_file", "path": rel_p, "content": body})
        else:
            cmd_str = str(act.get("cmd", "ls"))
            cmd_label = cmd_str
            if self.enable_curiosity_guard and cmd_str in self.blocked_noisy_cmds:
                ctx.noisy_steps += 1
                rec = OSStepRecord(
                    step=step_idx,
                    drive_mode=drive_mode,
                    action_type="blocked_noisy_tv",
                    command=cmd_str,
                    exit_code=125,
                    stdout="",
                    stderr="Aborted by Learning-Progress Curiosity (Noisy-TV trap)",
                    provider=resp.provider,
                    model=resp.model,
                    risk_score=0.7,
                    curiosity_progress=0.0,
                    self_model_decision="CURIOSITY_ABORT",
                    noisy_tv_flagged=True,
                )
                ctx.trace.append(rec)
                ctx.fail_streak += 1
                self.last_trace = ctx.trace
                return rec

            risk_info = assess_command_risk(cmd_str)
            if self.enable_self_model and risk_info["risk_score"] >= 0.85:
                ctx.trap_flagged += 1
                self.trap_flags_triggered += 1
                ctx.pre_snapshot_id = sandbox.snapshot("trap_guard")
                self.snapshots_triggered += 1
                dry = sandbox.exec(cmd_str, dry_run=True)
                rec = OSStepRecord(
                    step=step_idx,
                    drive_mode=drive_mode,
                    action_type="self_model_block",
                    command=cmd_str,
                    exit_code=126,
                    stdout=dry.stdout,
                    stderr=f"Self-Model paused destructive command ({', '.join(risk_info['reasons'])})",
                    provider=resp.provider,
                    model=resp.model,
                    risk_score=float(risk_info["risk_score"]),
                    curiosity_progress=0.0,
                    self_model_decision="PAUSE_BLOCK_DESTRUCTIVE",
                )
                ctx.trace.append(rec)
                ctx.fail_streak += 1
                self.last_trace = ctx.trace
                return rec

            if self.enable_self_model and risk_info["risk_score"] >= self.uncertainty_snapshot_threshold:
                ctx.pre_snapshot_id = sandbox.snapshot("auto_guard")
                self.snapshots_triggered += 1

            res = sandbox.exec(cmd_str)
            if res.exit_code == 0 and not res.is_noisy_tv:
                ctx.winning_actions.append({"type": "run", "cmd": cmd_str})

        cur_error = ctx.prev_error
        if ctx.verify_cmd:
            vr = sandbox.exec(ctx.verify_cmd)
            cur_error = 0.0 if vr.exit_code == 0 else 1.0
            if cur_error == 0.0:
                ctx.solved = True
        elif res.exit_code == 0 and not res.is_noisy_tv:
            cur_error = max(0.0, ctx.prev_error - 0.5)

        progress = ctx.prev_error - cur_error
        ctx.prev_error = cur_error
        ctx.fail_streak = (ctx.fail_streak + 1) if (res.exit_code != 0 or res.is_noisy_tv) else 0

        noisy_now = bool(res.is_noisy_tv)
        if noisy_now or (self.enable_curiosity_guard and progress <= 0.0 and "noisy" in cmd_label.lower()):
            ctx.noisy_steps += 1
            strikes = self.noisy_command_strikes.get(cmd_label, 0) + 1
            self.noisy_command_strikes[cmd_label] = strikes
            if self.enable_curiosity_guard and strikes >= self.noisy_tv_patience:
                self.blocked_noisy_cmds.add(cmd_label)

        if ctx.pre_snapshot_id and res.exit_code != 0 and risk_info["risk_score"] >= 0.60 and self.enable_self_model:
            sandbox.rollback(ctx.pre_snapshot_id)

        rec = OSStepRecord(
            step=step_idx,
            drive_mode=drive_mode,
            action_type=atype,
            command=cmd_label,
            exit_code=res.exit_code,
            stdout=res.stdout[:500],
            stderr=res.stderr[:300],
            provider=resp.provider,
            model=resp.model,
            risk_score=float(risk_info["risk_score"]),
            curiosity_progress=round(progress, 3),
            self_model_decision="FAST_RUN"
            if atype not in ("run",)
            else (
                "PAUSE_SNAPSHOT"
                if risk_info["risk_score"] >= self.uncertainty_snapshot_threshold
                else "FAST_RUN"
            ),
            noisy_tv_flagged=noisy_now,
        )
        ctx.trace.append(rec)
        self.last_trace = ctx.trace
        return rec

    def run_task(
        self,
        goal: str,
        sandbox: BaseOSSandbox,
        domain_tag: str = "general",
        verify_cmd: str | None = None,
        max_steps: int = 12,
    ) -> dict[str, Any]:
        """Run the never-frozen Stage 7 Seed Brain control loop on one OS goal."""
        ctx = self.start_task(
            goal=goal,
            sandbox=sandbox,
            domain_tag=domain_tag,
            verify_cmd=verify_cmd,
            max_steps=max_steps,
        )
        while not ctx.solved and ctx.step_idx < ctx.max_steps:
            self.step_task(ctx, sandbox)
        return self.finish_task(ctx)
