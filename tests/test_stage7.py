"""Tests for Stage 7 Multi-API Router, Ubuntu OS Sandbox, Self-Model & SkillVault."""

from __future__ import annotations

from pathlib import Path

from seed_brain.brain.api_router import (
    MultiProviderRouter,
    ProviderPoolConfig,
    load_dotenv_if_present,
)
from seed_brain.train.stage7 import Stage7Config, run_stage7
from seed_brain.world.ubuntu_sandbox import (
    NetworkMode,
    SandboxPolicy,
    ScopedTempOSSandbox,
    assess_command_risk,
)


def test_multi_provider_router_daily_and_rpm_failover(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("TEST_KEY_A=secret_val\n# comment\nEMPTY_KEY=\n", encoding="utf-8")
    monkeypatch.delenv("TEST_KEY_A", raising=False)
    load_dotenv_if_present(env_file)
    assert "TEST_KEY_A" in dict(**__import__("os").environ)

    def gemini_mock(model: str, messages, temp, max_tok) -> str:
        if model == "gemini-2.5-pro":
            raise RuntimeError("429 RESOURCE_EXHAUSTED daily quota RPD exceeded")
        raise RuntimeError("429 Too Many Requests RPM limit")

    def nim_mock(model: str, messages, temp, max_tok) -> str:
        raise RuntimeError("401 Invalid API Key")

    def openrouter_mock(model: str, messages, temp, max_tok) -> str:
        return '{"type": "done", "summary": "recovered cleanly via openrouter"}'

    now = [100.0]
    router = MultiProviderRouter(
        pools=[
            ProviderPoolConfig(name="gemini", models=["gemini-2.5-pro", "gemini-2.5-flash"]),
            ProviderPoolConfig(name="nvidia_nim", models=["qwen-nim", "llama-nim"]),
            ProviderPoolConfig(name="openrouter", models=["or-coder:free"]),
        ],
        custom_backends={
            "gemini": gemini_mock,
            "nvidia_nim": nim_mock,
            "openrouter": openrouter_mock,
        },
        clock_fn=lambda: now[0],
    )

    resp = router.complete([{"role": "user", "content": "hello"}])
    assert resp.provider == "openrouter"
    assert resp.model == "or-coder:free"
    assert len(resp.attempts) == 4  # pro -> flash -> qwen-nim (auth kills llama-nim) -> openrouter

    summary = router.status_summary()
    reasons = {(s["provider"], s["model"]): s["cooldown_reason"] for s in summary["slots"]}
    assert reasons[("gemini", "gemini-2.5-pro")] == "daily_limit"
    assert reasons[("gemini", "gemini-2.5-flash")] == "rate_limit"
    assert reasons[("nvidia_nim", "qwen-nim")] == "auth_error"
    assert reasons[("nvidia_nim", "llama-nim")] == "auth_error"

    router.clear_cooldowns()
    assert all(s["available"] for s in router.status_summary()["slots"])


def test_ubuntu_sandbox_containment_and_snapshot_rollback() -> None:
    sb = ScopedTempOSSandbox(SandboxPolicy(network_mode=NetworkMode.ALLOWLIST, cmd_timeout_s=5))

    assert sb.write_file("hello.py", "print('OK')\n").exit_code == 0
    snap_id = sb.snapshot("clean")

    # Host access & path traversal must stay strictly blocked
    assert sb.write_file("../../outside.txt", "bad").blocked_reason
    assert sb.exec("cat /mnt/c/Windows/win.ini").blocked_reason
    assert sb.exec("curl https://unknown-host.example/foo").blocked_reason

    sb.set_network_mode(NetworkMode.OFFLINE)
    assert sb.exec("pip install numpy").blocked_reason

    # Destructive heuristic flags risky commands before running
    r_bad = assess_command_risk("rm -rf /workspace/*")
    assert r_bad["risk_score"] >= 0.85
    r_safe = assess_command_risk("python3 hello.py")
    assert r_safe["risk_score"] < 0.25

    # Corrupt file then restore via snapshot rollback
    sb.write_file("hello.py", "CORRUPTED\n")
    assert sb.rollback(snap_id) is True
    assert sb.read_file("hello.py") == "print('OK')\n"


def test_stage7_full_benchmark_and_snapshot_parity(tmp_path: Path) -> None:
    cfg = Stage7Config(
        run_name="stage7_test",
        sandbox_backend="mock",
        snapshot_dir=str(tmp_path / "stage7_out"),
        providers=[
            {
                "name": "gemini",
                "models": ["gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite"],
            },
            {
                "name": "nvidia_nim",
                "models": ["qwen/qwen2.5-coder-32b-instruct", "meta/llama-3.3-70b-instruct"],
            },
            {
                "name": "openrouter",
                "models": ["qwen/qwen-2.5-coder-32b-instruct:free"],
            },
        ],
    )
    metrics = run_stage7(cfg, force_mock_router=True)
    assert metrics["stage7_gate_passed"] is True
    assert all(metrics["gate_breakdown"].values())
    assert metrics["skill_compression"]["step_reduction_pct"] >= 40.0
    assert metrics["continual_domains"]["retention_ratio"] >= 0.85
    assert metrics["snapshot_max_abs_diff"] <= 1e-6
    assert (tmp_path / "stage7_out" / "stage7_brain.pt").is_file()
