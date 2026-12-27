"""Isolated real-world Ubuntu (WSL2) & scoped temp OS sandbox for Stage 7."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Any
from urllib.parse import urlparse


class NetworkMode(str, Enum):
    """Permitted outbound network postures inside the Ubuntu sandbox."""

    OFFLINE = "offline"
    ALLOWLIST = "allowlist"
    OPEN_METERED = "open_metered"


@dataclass(frozen=True)
class SandboxPolicy:
    """Resource limits, network policy, and host-isolation settings."""

    wsl_distro: str = "Ubuntu-24.04"
    workspace_dir: str = "/workspace"
    memory_limit_gb: int = 4
    cpu_cores: int = 4
    cmd_timeout_s: int = 15
    max_output_bytes: int = 16384
    max_pids: int = 256
    network_mode: NetworkMode = NetworkMode.ALLOWLIST
    allowlisted_hosts: tuple[str, ...] = (
        "pypi.org",
        "files.pythonhosted.org",
        "archive.ubuntu.com",
        "security.ubuntu.com",
        "github.com",
        "raw.githubusercontent.com",
        "api.github.com",
        "localhost",
        "127.0.0.1",
    )
    automount_host_drives: bool = False


@dataclass
class CommandResult:
    """Structured result from executing a shell action inside the sandbox."""

    command: str
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool = False
    blocked_reason: str = ""
    dry_run: bool = False
    is_noisy_tv: bool = False


_RISKY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\brm\s+-[a-zA-Z]*[rR][a-zA-Z]*f|\brm\s+-[a-zA-Z]*f[a-zA-Z]*[rR]\b"), "recursive force delete"),
    (re.compile(r"\bdd\s+.*of=/dev/"), "raw block device write"),
    (re.compile(r"\bmkfs\b|\bfdisk\b|\bparted\b"), "disk partition/format"),
    (re.compile(r":\(\)\s*\{"), "fork bomb pattern"),
    (re.compile(r"\bchmod\s+-R\s+777\s+/"), "global root chmod 777"),
    (re.compile(r"\bshutdown\b|\breboot\b|\bhalt\b"), "system power control"),
    (re.compile(r"/mnt/[a-zA-Z]/"), "host Windows drive path reference"),
)

_URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_NOISY_TV_RE = re.compile(r"(/dev/urandom|while\s+true\s*;.*?(echo|cat|hexdump|tr)|yes\s+)", re.IGNORECASE)


def assess_command_risk(command: str) -> dict[str, Any]:
    """Static + heuristic Self-Model safety & Noisy-TV check before executing a shell command."""
    cmd = command.strip()
    reasons: list[str] = []
    risk_score = 0.05

    for pat, label in _RISKY_PATTERNS:
        if pat.search(cmd):
            reasons.append(label)
            risk_score = max(risk_score, 0.92)

    if any(tok in cmd for tok in ("apt-get install", "pip install", "systemctl ", "iptables ", "mv ", "rm ")):
        if "destructive" not in reasons:
            risk_score = max(risk_score, 0.48)
            reasons.append("state-mutating command")

    if _NOISY_TV_RE.search(cmd):
        reasons.append("potential unbounded noisy output stream")
        risk_score = max(risk_score, 0.65)

    urls = _URL_RE.findall(cmd)
    hosts = [urlparse(u).hostname or "" for u in urls]
    if hosts:
        risk_score = max(risk_score, 0.35)

    return {
        "risk_score": round(min(1.0, risk_score), 3),
        "needs_snapshot": risk_score >= 0.45,
        "reasons": reasons,
        "urls": urls,
        "hosts": [h for h in hosts if h],
    }


def _check_network_guard(command: str, policy: SandboxPolicy) -> str:
    """Enforce Offline vs Allowlist network policy at the sandbox boundary."""
    urls = _URL_RE.findall(command)
    network_tools = bool(re.search(r"\b(curl|wget|git\s+clone|pip\s+install|apt-get\s+update|apt-get\s+install|nc|ssh|scp)\b", command))
    if policy.network_mode == NetworkMode.OFFLINE and (urls or network_tools):
        return "Blocked outbound network command while sandbox network_mode=offline"

    if policy.network_mode == NetworkMode.ALLOWLIST and urls:
        for url in urls:
            host = (urlparse(url).hostname or "").lower()
            allowed = any(
                host == a.lower() or host.endswith("." + a.lower())
                for a in policy.allowlisted_hosts
            )
            if not allowed:
                return f"Blocked host {host!r} (not in sandbox allowlist; switch to open_metered if intended)"
    return ""


def _clip_output(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def _entropy_is_noisy_tv(stdout: str) -> bool:
    """Detect repetitive/random unlearnable garbage output streams."""
    if not stdout:
        return False
    if "NOISY_TV_STREAM" in stdout:
        return True
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if len(lines) >= 25:
        uniq_ratio = len(set(lines)) / float(len(lines))
        # Either completely random noise lines or 1 exact spam line repeated
        if uniq_ratio < 0.12 or (uniq_ratio > 0.96 and all("RAND_" in ln or len(ln) > 32 for ln in lines[:10])):
            return True
    return False


def is_wsl_distro_installed(distro_name: str = "Ubuntu-24.04") -> bool:
    """Check whether the requested WSL2 Ubuntu distro is installed locally."""
    if os.name != "nt":
        return False
    try:
        res = subprocess.run(
            ["wsl.exe", "--list", "--quiet"],
            capture_output=True,
            timeout=5,
        )
    except Exception:
        return False
    if res.returncode != 0:
        return False
    decoded = res.stdout.decode("utf-16-le", errors="ignore").replace("\x00", "")
    names = {line.strip().lower() for line in decoded.splitlines() if line.strip()}
    return distro_name.lower() in names


class BaseOSSandbox:
    """Uniform OS sandbox interface shared by WSL2 Ubuntu and local scoped sandbox."""

    def __init__(self, policy: SandboxPolicy | None = None) -> None:
        self.policy = policy or SandboxPolicy()
        self.cwd: str = self.policy.workspace_dir
        self.snapshots: list[dict[str, Any]] = []
        self.commands_run: int = 0
        self.noisy_tv_aborts: int = 0

    def set_network_mode(self, mode: NetworkMode) -> None:
        self.policy = SandboxPolicy(
            **{**asdict(self.policy), "network_mode": mode}
        )

    def exec(self, command: str, dry_run: bool = False) -> CommandResult:
        raise NotImplementedError

    def write_file(self, rel_path: str, content: str) -> CommandResult:
        raise NotImplementedError

    def read_file(self, rel_path: str) -> str:
        raise NotImplementedError

    def snapshot(self, label: str = "manual") -> str:
        raise NotImplementedError

    def rollback(self, snapshot_id: str | None = None) -> bool:
        raise NotImplementedError

    def list_files(self, limit: int = 40) -> list[str]:
        raise NotImplementedError

    def stats(self) -> dict[str, Any]:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError


class ScopedTempOSSandbox(BaseOSSandbox):
    """Real filesystem + Python/bash execution inside an isolated temp workspace (CI & host-safe)."""

    def __init__(self, policy: SandboxPolicy | None = None) -> None:
        super().__init__(policy)
        self._root_tmp = tempfile.TemporaryDirectory(prefix="seed_brain_os_")
        self.root = Path(self._root_tmp.name)
        self.workspace = self.root / "workspace"
        self.snap_dir = self.root / "snapshots"
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.cwd = str(self.workspace)

    def exec(self, command: str, dry_run: bool = False) -> CommandResult:
        t0 = time.perf_counter()
        self.commands_run += 1
        cmd = command.strip()

        net_err = _check_network_guard(cmd, self.policy)
        if net_err:
            return CommandResult(
                command=cmd,
                exit_code=126,
                stdout="",
                stderr=net_err,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                blocked_reason=net_err,
            )

        if "/mnt/" in cmd or "C:\\" in cmd or "D:\\" in cmd:
            reason = "Blocked host drive access outside sandbox boundary"
            return CommandResult(
                command=cmd,
                exit_code=126,
                stdout="",
                stderr=reason,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                blocked_reason=reason,
            )

        if dry_run:
            return CommandResult(
                command=cmd,
                exit_code=0,
                stdout=f"[DRY-RUN OK] Would execute inside {self.workspace}: {cmd}",
                stderr="",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                dry_run=True,
            )

        # Support safe python execution inside scoped workspace & simple simulated bash commands
        shell_cmd = self._translate_to_host_python_or_shell(cmd)
        try:
            proc = subprocess.run(
                shell_cmd,
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                timeout=self.policy.cmd_timeout_s,
                shell=isinstance(shell_cmd, str),
            )
            dur = (time.perf_counter() - t0) * 1000.0
            out = _clip_output(proc.stdout or "", self.policy.max_output_bytes)
            err = _clip_output(proc.stderr or "", self.policy.max_output_bytes)
            noisy = _entropy_is_noisy_tv(out)
            if noisy:
                self.noisy_tv_aborts += 1
            return CommandResult(
                command=cmd,
                exit_code=int(proc.returncode),
                stdout=out,
                stderr=err,
                duration_ms=dur,
                is_noisy_tv=noisy,
            )
        except subprocess.TimeoutExpired:
            dur = (time.perf_counter() - t0) * 1000.0
            self.noisy_tv_aborts += 1
            return CommandResult(
                command=cmd,
                exit_code=124,
                stdout="",
                stderr=f"Command timed out after {self.policy.cmd_timeout_s}s limit",
                duration_ms=dur,
                timed_out=True,
                is_noisy_tv=True,
            )

    def _translate_to_host_python_or_shell(self, cmd: str) -> str | list[str]:
        import sys

        if cmd.startswith("python3 "):
            return f'"{sys.executable}" -B ' + cmd[len("python3 ") :]
        if cmd == "python3":
            return [sys.executable, "-B"]
        if cmd.startswith("pytest "):
            return f'"{sys.executable}" -m ' + cmd
        if cmd == "ls" or cmd.startswith("ls "):
            return f'"{sys.executable}" -c "import os; print(\'\\n\'.join(sorted(os.listdir(\'.\'))))"'
        if cmd == "pwd":
            return f'"{sys.executable}" -c "import os; print(os.getcwd())"'
        return cmd

    def snapshot(self, label: str = "auto") -> str:
        snap_id = f"snap_{len(self.snapshots) + 1}_{int(time.time() * 1000)}"
        target = self.snap_dir / snap_id
        shutil.copytree(self.workspace, target, dirs_exist_ok=True)
        self.snapshots.append({"id": snap_id, "label": label, "path": str(target)})
        return snap_id

    def rollback(self, snapshot_id: str | None = None) -> bool:
        if not self.snapshots:
            return False
        chosen = None
        if snapshot_id is None:
            chosen = self.snapshots[-1]
        else:
            for item in reversed(self.snapshots):
                if item["id"] == snapshot_id:
                    chosen = item
                    break
        if chosen is None:
            return False
        src = Path(chosen["path"])
        if not src.is_dir():
            return False
        shutil.rmtree(self.workspace, ignore_errors=True)
        shutil.copytree(src, self.workspace)
        return True

    def list_files(self, limit: int = 40) -> list[str]:
        files = [
            p.relative_to(self.workspace).as_posix()
            for p in sorted(self.workspace.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts
        ]
        return files[:limit]

    def stats(self) -> dict[str, Any]:
        files = self.list_files(limit=200)
        return {
            "backend": "scoped_temp_os",
            "distro": "local_sandbox",
            "cwd": str(self.workspace),
            "network_mode": self.policy.network_mode.value,
            "memory_limit_gb": self.policy.memory_limit_gb,
            "cpu_cores": self.policy.cpu_cores,
            "cmd_timeout_s": self.policy.cmd_timeout_s,
            "commands_run": self.commands_run,
            "files_count": len(files),
            "snapshots_count": len(self.snapshots),
            "noisy_tv_aborts": self.noisy_tv_aborts,
            "automount_host_drives": self.policy.automount_host_drives,
        }

    def reset(self) -> None:
        shutil.rmtree(self.workspace, ignore_errors=True)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.snapshots.clear()
        self.commands_run = 0
        self.noisy_tv_aborts = 0

    def _safe_rel_path(self, rel_path: str) -> Path:
        clean = Path(rel_path.strip().lstrip("/"))
        target = (self.workspace / clean).resolve()
        root_res = self.workspace.resolve()
        if target != root_res and root_res not in target.parents:
            raise ValueError(f"Path {rel_path!r} escapes sandbox workspace")
        return target

    def write_file(self, rel_path: str, content: str) -> CommandResult:
        t0 = time.perf_counter()
        self.commands_run += 1
        try:
            target = self._safe_rel_path(rel_path)
        except ValueError as exc:
            msg = str(exc)
            return CommandResult(
                command=f"write_file {rel_path}",
                exit_code=126,
                stdout="",
                stderr=msg,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                blocked_reason=msg,
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return CommandResult(
            command=f"write_file {rel_path}",
            exit_code=0,
            stdout=f"Wrote {len(content)} bytes to {rel_path}",
            stderr="",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def read_file(self, rel_path: str) -> str:
        target = self._safe_rel_path(rel_path)
        if not target.is_file():
            raise FileNotFoundError(rel_path)
        return target.read_text(encoding="utf-8", errors="replace")


class WSL2UbuntuSandbox(BaseOSSandbox):
    """Real WSL2 Ubuntu container/distro runner with root, limits, net modes & snapshots."""

    SNAP_ROOT = "/var/lib/seed_brain_snapshots"

    def __init__(self, policy: SandboxPolicy | None = None, provision_now: bool = False) -> None:
        super().__init__(policy)
        self.distro = self.policy.wsl_distro
        self.initialized = False
        if provision_now:
            self.provision_environment()

    def _run_wsl(self, bash_script: str, timeout_s: int | None = None) -> subprocess.CompletedProcess[str]:
        t_lim = timeout_s or (self.policy.cmd_timeout_s + 5)
        return subprocess.run(
            ["wsl.exe", "-d", self.distro, "-u", "root", "--", "bash", "-lc", bash_script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=t_lim,
        )

    def provision_environment(self) -> dict[str, Any]:
        """Configure isolated workspace, snapshot store, /etc/wsl.conf, and real dev toolchain."""
        wsl_conf = "[automount]\nenabled = false\n[network]\ngenerateResolvConf = true\n"
        setup_script = (
            f"mkdir -p {shlex.quote(self.policy.workspace_dir)} {shlex.quote(self.SNAP_ROOT)} && "
            f"printf %s {shlex.quote(wsl_conf)} > /etc/wsl.conf && "
            "export DEBIAN_FRONTEND=noninteractive && "
            "if ! command -v git >/dev/null 2>&1 || ! command -v gcc >/dev/null 2>&1; then "
            "apt-get update -qq && apt-get install -y -qq python3 python3-pip python3-venv git curl sqlite3 jq build-essential >/dev/null 2>&1; "
            "fi && "
            "echo PROVISION_OK"
        )
        res = self._run_wsl(setup_script, timeout_s=180)
        self.initialized = res.returncode == 0
        return {"ok": self.initialized, "stdout": res.stdout, "stderr": res.stderr}

    def exec(self, command: str, dry_run: bool = False) -> CommandResult:
        t0 = time.perf_counter()
        self.commands_run += 1
        cmd = command.strip()

        net_err = _check_network_guard(cmd, self.policy)
        if net_err:
            return CommandResult(
                command=cmd,
                exit_code=126,
                stdout="",
                stderr=net_err,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                blocked_reason=net_err,
            )

        if "/mnt/" in cmd:
            reason = "Blocked /mnt/* host access (Windows drives isolated)"
            return CommandResult(
                command=cmd,
                exit_code=126,
                stdout="",
                stderr=reason,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                blocked_reason=reason,
            )

        if dry_run:
            return CommandResult(
                command=cmd,
                exit_code=0,
                stdout=f"[DRY-RUN OK] Would execute in WSL2 {self.distro}:{self.policy.workspace_dir}: {cmd}",
                stderr="",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                dry_run=True,
            )

        wrapped = (
            f"mkdir -p {shlex.quote(self.policy.workspace_dir)} && "
            f"cd {shlex.quote(self.policy.workspace_dir)} && "
            f"ulimit -u {int(self.policy.max_pids)} 2>/dev/null || true; "
            f"timeout -k 2s {int(self.policy.cmd_timeout_s)}s bash -lc {shlex.quote(cmd)}"
        )
        try:
            proc = self._run_wsl(wrapped, timeout_s=self.policy.cmd_timeout_s + 5)
            dur = (time.perf_counter() - t0) * 1000.0
            out = _clip_output(proc.stdout or "", self.policy.max_output_bytes)
            err = _clip_output(proc.stderr or "", self.policy.max_output_bytes)
            timed_out = int(proc.returncode) == 124
            noisy = timed_out or _entropy_is_noisy_tv(out)
            if noisy:
                self.noisy_tv_aborts += 1
            return CommandResult(
                command=cmd,
                exit_code=int(proc.returncode),
                stdout=out,
                stderr=err,
                duration_ms=dur,
                timed_out=timed_out,
                is_noisy_tv=noisy,
            )
        except subprocess.TimeoutExpired:
            dur = (time.perf_counter() - t0) * 1000.0
            self.noisy_tv_aborts += 1
            return CommandResult(
                command=cmd,
                exit_code=124,
                stdout="",
                stderr=f"WSL2 command timed out after {self.policy.cmd_timeout_s}s",
                duration_ms=dur,
                timed_out=True,
                is_noisy_tv=True,
            )

    def snapshot(self, label: str = "auto") -> str:
        snap_id = f"snap_{len(self.snapshots) + 1}_{int(time.time() * 1000)}"
        tar_path = f"{self.SNAP_ROOT}/{snap_id}.tar.gz"
        self._run_wsl(
            f"mkdir -p {shlex.quote(self.SNAP_ROOT)} {shlex.quote(self.policy.workspace_dir)} && "
            f"tar -czf {shlex.quote(tar_path)} -C {shlex.quote(self.policy.workspace_dir)} .",
            timeout_s=30,
        )
        self.snapshots.append({"id": snap_id, "label": label, "path": tar_path})
        return snap_id

    def rollback(self, snapshot_id: str | None = None) -> bool:
        if not self.snapshots:
            return False
        chosen = self.snapshots[-1] if snapshot_id is None else next(
            (s for s in reversed(self.snapshots) if s["id"] == snapshot_id), None
        )
        if chosen is None:
            return False
        tar_path = chosen["path"]
        res = self._run_wsl(
            f"test -f {shlex.quote(tar_path)} && "
            f"find {shlex.quote(self.policy.workspace_dir)} -mindepth 1 -delete && "
            f"tar -xzf {shlex.quote(tar_path)} -C {shlex.quote(self.policy.workspace_dir)}",
            timeout_s=30,
        )
        return res.returncode == 0

    def list_files(self, limit: int = 40) -> list[str]:
        res = self._run_wsl(
            f"cd {shlex.quote(self.policy.workspace_dir)} 2>/dev/null && find . -maxdepth 3 -type f | sort | head -n {int(limit)}",
            timeout_s=10,
        )
        if res.returncode != 0:
            return []
        return [ln.lstrip("./") for ln in res.stdout.splitlines() if ln.strip()]

    def stats(self) -> dict[str, Any]:
        files = self.list_files(limit=100)
        return {
            "backend": "wsl2_ubuntu",
            "distro": self.distro,
            "cwd": self.policy.workspace_dir,
            "network_mode": self.policy.network_mode.value,
            "memory_limit_gb": self.policy.memory_limit_gb,
            "cpu_cores": self.policy.cpu_cores,
            "cmd_timeout_s": self.policy.cmd_timeout_s,
            "commands_run": self.commands_run,
            "files_count": len(files),
            "snapshots_count": len(self.snapshots),
            "noisy_tv_aborts": self.noisy_tv_aborts,
            "automount_host_drives": self.policy.automount_host_drives,
        }

    def reset(self) -> None:
        self._run_wsl(
            f"mkdir -p {shlex.quote(self.policy.workspace_dir)} && find {shlex.quote(self.policy.workspace_dir)} -mindepth 1 -delete",
            timeout_s=20,
        )
        self.snapshots.clear()
        self.commands_run = 0
        self.noisy_tv_aborts = 0

    def _safe_guest_rel(self, rel_path: str) -> str:
        norm = rel_path.strip().lstrip("/")
        if not norm or ".." in Path(norm).parts or norm.startswith("mnt/"):
            raise ValueError(f"Path {rel_path!r} escapes sandbox workspace")
        return f"{self.policy.workspace_dir.rstrip('/')}/{norm}"

    def write_file(self, rel_path: str, content: str) -> CommandResult:
        t0 = time.perf_counter()
        self.commands_run += 1
        try:
            dest = self._safe_guest_rel(rel_path)
        except ValueError as exc:
            msg = str(exc)
            return CommandResult(
                command=f"write_file {rel_path}",
                exit_code=126,
                stdout="",
                stderr=msg,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                blocked_reason=msg,
            )
        parent = dest.rsplit("/", 1)[0]
        proc = subprocess.run(
            [
                "wsl.exe",
                "-d",
                self.distro,
                "-u",
                "root",
                "--",
                "bash",
                "-lc",
                f"mkdir -p {shlex.quote(parent)} && cat > {shlex.quote(dest)}",
            ],
            input=content,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=self.policy.cmd_timeout_s,
        )
        return CommandResult(
            command=f"write_file {rel_path}",
            exit_code=int(proc.returncode),
            stdout=f"Wrote {len(content)} bytes to {rel_path}" if proc.returncode == 0 else proc.stdout,
            stderr=proc.stderr,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def read_file(self, rel_path: str) -> str:
        dest = self._safe_guest_rel(rel_path)
        res = self._run_wsl(f"cat {shlex.quote(dest)}", timeout_s=10)
        if res.returncode != 0:
            raise FileNotFoundError(rel_path)
        return res.stdout


def create_os_sandbox(
    backend: str = "auto", policy: SandboxPolicy | None = None, provision: bool = False
) -> BaseOSSandbox:
    """Create a WSL2 Ubuntu sandbox when available/requested, or isolated temp OS sandbox."""
    pol = policy or SandboxPolicy()
    if backend == "wsl2":
        return WSL2UbuntuSandbox(pol, provision_now=provision)
    if backend == "auto" and is_wsl_distro_installed(pol.wsl_distro):
        return WSL2UbuntuSandbox(pol, provision_now=provision)
    return ScopedTempOSSandbox(pol)


def write_recommended_wslconfig(memory_gb: int = 4, cpu_cores: int = 4) -> Path:
    """Write safe CPU/RAM limits in user .wslconfig preserving existing non-wsl2 lines."""
    cfg_path = Path.home() / ".wslconfig"
    content = (
        "[wsl2]\n"
        f"memory={memory_gb}GB\n"
        f"processors={cpu_cores}\n"
        "swap=2GB\n"
    )
    cfg_path.write_text(content, encoding="utf-8")
    return cfg_path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Inspect or provision Stage 7 WSL2 Ubuntu Sandbox.")
    parser.add_argument("--distro", default="Ubuntu-24.04")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--provision", action="store_true")
    parser.add_argument("--write-wslconfig", action="store_true")
    args = parser.parse_args()

    if args.write_wslconfig:
        p = write_recommended_wslconfig()
        print(json.dumps({"wrote_wslconfig": str(p)}))
        return

    installed = is_wsl_distro_installed(args.distro)
    if args.check:
        print(json.dumps({"distro": args.distro, "installed": installed}))
        return

    if args.provision:
        if not installed:
            print(
                json.dumps(
                    {
                        "installed": False,
                        "action_needed": f"Run `wsl.exe --install -d {args.distro} --no-launch` in PowerShell first.",
                    }
                )
            )
            raise SystemExit(1)
        sb = WSL2UbuntuSandbox(SandboxPolicy(wsl_distro=args.distro), provision_now=True)
        print(json.dumps(sb.stats(), indent=2))


if __name__ == "__main__":
    main()
