"""Integration tests for the Seed Brain Live Interactive Sandbox UI server."""

from __future__ import annotations

from fastapi.testclient import TestClient

from seed_brain.ui.server import create_app


def test_ui_rest_and_websocket_multi_stage_flow() -> None:
    app = create_app(default_preset="stage6_local", device="cpu")
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "Seed Brain Observatory" in r_html.text

    r_presets = client.get("/api/presets")
    assert r_presets.status_code == 200
    presets_json = r_presets.json()
    preset_ids = {p["id"] for p in presets_json["presets"]}
    assert {"stage7_ubuntu", "stage6_local", "stage5_local", "stage4_local", "stage4_kaggle"}.issubset(preset_ids)

    r_state = client.get("/api/state")
    assert r_state.status_code == 200
    assert r_state.json()["stage"] == "stage6"

    with client.websocket_connect("/ws") as ws:
        init_frame = ws.receive_json()
        assert init_frame["stage"] == "stage6"
        assert init_frame["playing"] is False
        assert len(init_frame["telemetry"]["agents"]) == 2
        n_before = len(init_frame["world"]["entities"])

        # Advance 1 step and enable live learning
        ws.send_json({"type": "set_options", "live_learning": True})
        opt_frame = ws.receive_json()
        assert opt_frame["options"]["live_learning"] is True

        ws.send_json({"type": "step"})
        step_frame = ws.receive_json()
        assert step_frame["step"] == 1
        assert len(step_frame["telemetry"]["agents"][0]["experts"]["meta"]) >= 2

        # Flip physics regime to B (180 deg inverted) without task IDs
        ws.send_json({"type": "set_regime", "regime": "B"})
        reg_frame = ws.receive_json()
        assert reg_frame["world"]["regime_key"] == "B"
        assert reg_frame["world"]["thrust_rot_deg"] == 180

        # Toggle mute channel ablation live
        ws.send_json({"type": "set_ablation", "mute_channel": True, "scramble_signals": False, "solo_ablation": False})
        mute_frame = ws.receive_json()
        assert mute_frame["telemetry"]["ablations"]["mute"] is True
        assert mute_frame["telemetry"]["agents"][0]["peer_signals_seen"] == []

        # Spawn food and relocate agent 0 via canvas interactions
        ws.send_json({"type": "spawn_entity", "kind": "food", "x": 4.2, "y": 4.2})
        spawn_frame = ws.receive_json()
        assert len(spawn_frame["world"]["entities"]) == n_before + 1

        ws.send_json({"type": "move_entity", "index": 0, "x": 2.5, "y": 2.5})
        move_frame = ws.receive_json()
        agent0 = next(e for e in move_frame["world"]["entities"] if e["index"] == 0)
        assert abs(agent0["x"] - 2.5) < 0.05 and abs(agent0["y"] - 2.5) < 0.05

        # Switch preset to Stage 5 Puzzle + Self-Model and inject a novel trap
        ws.send_json({"type": "load_preset", "preset_id": "stage5_local"})
        s5_frame = ws.receive_json()
        assert s5_frame["stage"] == "stage5"
        assert "self_model" in s5_frame["telemetry"]["agents"][0]
        assert "workspace" in s5_frame["telemetry"]["agents"][0]

        ws.send_json({"type": "inject_trap"})
        trap_frame = ws.receive_json()
        assert any(e["is_trap"] for e in trap_frame["world"]["entities"])

        ws.send_json({"type": "step"})
        s5_step = ws.receive_json()
        assert s5_step["step"] == 1

        # Switch preset to Stage 4 Growing Brain + Regime C food spawn
        ws.send_json({"type": "load_preset", "preset_id": "stage4_local"})
        s4_frame = ws.receive_json()
        assert s4_frame["stage"] == "stage4"

        ws.send_json({"type": "set_regime", "regime": "C"})
        s4_reg = ws.receive_json()
        assert s4_reg["world"]["swap_food_and_hazard"] is True

        ws.send_json({"type": "spawn_entity", "kind": "food", "x": 6.0, "y": 6.0})
        s4_food = ws.receive_json()
        assert any(e["role"] == "food" and abs(e["x"] - 6.0) < 0.1 for e in s4_food["world"]["entities"])

        # Switch preset to Stage 7 Real-World Ubuntu Sandbox + Multi-API controls
        ws.send_json({"type": "load_preset", "preset_id": "stage7_ubuntu"})
        s7_frame = ws.receive_json()
        assert s7_frame["stage"] == "stage7"
        assert "os" in s7_frame["telemetry"]

        ws.send_json({"type": "os_network", "mode": "open_metered"})
        s7_net = ws.receive_json()
        assert s7_net["telemetry"]["os"]["sandbox"]["network_mode"] == "open_metered"

        ws.send_json({"type": "os_exec", "cmd": "python3 -c \"print('UI_OS_OK')\""})
        s7_exec = ws.receive_json()
        assert "UI_OS_OK" in s7_exec["telemetry"]["os"]["terminal"][-1]["stdout"]

        # Verify Self-Model blocks destructive manual command cleanly
        ws.send_json({"type": "os_exec", "cmd": "rm -rf /workspace/*"})
        s7_block = ws.receive_json()
        assert s7_block["telemetry"]["os"]["terminal"][-1]["decision"] == "PAUSE_BLOCK_DESTRUCTIVE"

        # Verify Demo API failover step advances cleanly in UI
        ws.send_json({"type": "os_demo_mode", "enabled": True})
        s7_demo = ws.receive_json()
        assert s7_demo["telemetry"]["os"]["demo_mode"] is True

        ws.send_json({"type": "os_set_goal", "goal": "Fix arithmetic bug in calc_add.py so test_calc_add.py passes."})
        _ = ws.receive_json()
        ws.send_json({"type": "step"})
        s7_step = ws.receive_json()
        assert s7_step["step"] >= 1
        assert len(s7_step["telemetry"]["os"]["router"]["slots"]) >= 3


def test_ui_play_pause_and_fresh_fallback(tmp_path) -> None:
    """Verify live play/pause tick streaming works and missing checkpoints fall back cleanly."""
    app = create_app(default_preset="stage6_local", repo_root=tmp_path, device="cpu")
    client = TestClient(app)

    presets = client.get("/api/presets").json()["presets"]
    assert all(p["available"] is False for p in presets if p["stage"] != "stage7")

    with client.websocket_connect("/ws") as ws:
        _ = ws.receive_json()
        ws.send_json({"type": "set_options", "speed": 4.0})
        _ = ws.receive_json()
        ws.send_json({"type": "play"})
        f1 = ws.receive_json()
        assert f1["playing"] is True
        # Consume at least one auto-streamed tick
        f2 = ws.receive_json()
        assert f2["step"] >= 1
        ws.send_json({"type": "pause"})
        # Drain until paused acknowledgement arrives
        for _ in range(5):
            msg = ws.receive_json()
            if msg["playing"] is False:
                break
        assert msg["playing"] is False

