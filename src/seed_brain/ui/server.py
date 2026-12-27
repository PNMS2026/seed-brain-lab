"""FastAPI + WebSocket server for the Live Interactive Seed Brain Sandbox Viewer."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from seed_brain.ui.session import REPO_ROOT, SandboxSession, discover_presets

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    default_preset: str | None = "stage6_local",
    repo_root: Path = REPO_ROOT,
    device: str = "auto",
) -> FastAPI:
    """Create FastAPI application serving the Live Sandbox UI & WebSocket runtime."""
    app = FastAPI(title="Seed Brain Interactive Observatory", version="0.1.0")
    session = SandboxSession(preset_id=default_preset, repo_root=repo_root, device=device)
    session_lock = asyncio.Lock()

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/presets")
    async def list_presets() -> dict[str, Any]:
        return {
            "active": session.preset_id,
            "presets": discover_presets(repo_root),
        }

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        async with session_lock:
            frame = session.snapshot_frame()
            frame["presets"] = discover_presets(repo_root)
            return frame

    @app.post("/api/preset/{preset_id}")
    async def switch_preset(preset_id: str) -> dict[str, Any]:
        async with session_lock:
            try:
                frame = session.load_preset(preset_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            frame["presets"] = discover_presets(repo_root)
            return frame

    async def _apply_command(msg: dict[str, Any]) -> tuple[dict[str, Any] | None, bool | None]:
        cmd = str(msg.get("type", ""))
        play_override: bool | None = None
        async with session_lock:
            if cmd == "play":
                play_override = True
                frame = session.snapshot_frame()
            elif cmd == "pause":
                play_override = False
                frame = session.snapshot_frame()
            elif cmd == "step":
                play_override = False
                frame = session.step_once()
            elif cmd == "reset":
                seed_val = msg.get("seed")
                frame = session.reset(seed=None if seed_val is None else int(seed_val))
            elif cmd == "load_preset":
                preset_id = str(msg.get("preset_id", ""))
                frame = session.load_preset(preset_id)
            elif cmd == "set_options":
                if "speed" in msg:
                    session.speed = float(max(0.2, min(6.0, float(msg["speed"]))))
                if "deterministic" in msg:
                    session.deterministic = bool(msg["deterministic"])
                if "live_learning" in msg:
                    session.live_learning = bool(msg["live_learning"])
                    mode_txt = "ON (3-Factor Online Plasticity)" if session.live_learning else "OFF (Eval Mode)"
                    session._log_event(f"Live Learning -> {mode_txt}", "system")
                frame = session.snapshot_frame()
            elif cmd == "set_regime":
                frame = session.set_regime(str(msg.get("regime", "A")))
            elif cmd == "set_ablation":
                frame = session.set_ablation(
                    mute_channel=msg.get("mute_channel"),
                    scramble_signals=msg.get("scramble_signals"),
                    solo_ablation=msg.get("solo_ablation"),
                )
            elif cmd == "spawn_entity":
                frame = session.spawn_entity(
                    kind=str(msg.get("kind", "food")),
                    x=float(msg.get("x", 4.0)),
                    y=float(msg.get("y", 4.0)),
                )
            elif cmd == "move_entity":
                frame = session.move_entity(
                    index=int(msg.get("index", 0)),
                    x=float(msg.get("x", 4.0)),
                    y=float(msg.get("y", 4.0)),
                )
            elif cmd == "inject_trap":
                frame = session.inject_trap()
            elif cmd == "os_set_goal":
                frame = session.os_set_goal(
                    str(msg.get("goal", "")),
                    verify_cmd=msg.get("verify_cmd"),
                )
            elif cmd == "os_exec":
                frame = session.os_exec_cmd(str(msg.get("cmd", "ls")))
            elif cmd == "os_network":
                frame = session.os_set_network(str(msg.get("mode", "allowlist")))
            elif cmd == "os_snapshot":
                frame = session.os_snapshot()
            elif cmd == "os_rollback":
                frame = session.os_rollback()
            elif cmd == "os_sleep_compress":
                frame = session.os_sleep_compress()
            elif cmd == "os_set_api_pin":
                frame = session.os_set_api_pin(msg.get("provider"), msg.get("model"))
            elif cmd == "os_clear_cooldowns":
                frame = session.os_clear_cooldowns()
            elif cmd == "os_demo_mode":
                frame = session.os_toggle_demo_mode(bool(msg.get("enabled", True)))
            elif cmd == "ping":
                return None, None
            else:
                frame = session.snapshot_frame()

            frame["playing"] = play_override
            frame["presets"] = discover_presets(repo_root)
            return frame, play_override

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        playing = False
        presets_meta = discover_presets(repo_root)

        async with session_lock:
            init_frame = session.snapshot_frame()
            init_frame["playing"] = playing
            init_frame["presets"] = presets_meta
        await ws.send_text(json.dumps(init_frame))

        recv_task: asyncio.Task[str] | None = None
        try:
            recv_task = asyncio.create_task(ws.receive_text())
            while True:
                if playing:
                    tick_delay = max(0.015, 0.055 / max(0.2, session.speed))
                    done, _ = await asyncio.wait({recv_task}, timeout=tick_delay)
                    if recv_task in done:
                        raw = recv_task.result()
                        recv_task = asyncio.create_task(ws.receive_text())
                        msg = json.loads(raw)
                        frame, p_ovr = await _apply_command(msg)
                        if p_ovr is not None:
                            playing = p_ovr
                        if frame is not None:
                            frame["playing"] = playing
                            await ws.send_text(json.dumps(frame))
                    else:
                        async with session_lock:
                            frame = session.step_once()
                            frame["playing"] = playing
                        await ws.send_text(json.dumps(frame))
                else:
                    raw = await recv_task
                    recv_task = asyncio.create_task(ws.receive_text())
                    msg = json.loads(raw)
                    frame, p_ovr = await _apply_command(msg)
                    if p_ovr is not None:
                        playing = p_ovr
                    if frame is not None:
                        frame["playing"] = playing
                        await ws.send_text(json.dumps(frame))
        except WebSocketDisconnect:
            pass
        finally:
            if recv_task is not None:
                if not recv_task.done():
                    recv_task.cancel()
                with contextlib.suppress(BaseException):
                    await recv_task

    app.state.session = session
    return app
