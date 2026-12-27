const $ = (id) => document.getElementById(id);

const SIG_COLORS = ["#38bdf8", "#34d399", "#fbbf24", "#c084fc", "#f472b6", "#fb7185"];
const REGIME_BORDER = { A: "#10b981", B: "#38bdf8", C: "#f59e0b" };

function escHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

let ws = null;
let latestFrame = null;
let activeTool = "move";
let draggingEntityIdx = null;
let canvasPhase = 0;

const canvas = $("arena-canvas");
const ctx = canvas.getContext("2d");

function connectWS() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws`);

  ws.onopen = () => {
    $("conn-dot").classList.add("online");
    $("conn-label").textContent = "Connected · Paused";
  };

  ws.onclose = () => {
    $("conn-dot").classList.remove("online", "playing");
    $("conn-label").textContent = "Disconnected · Reconnecting...";
    setTimeout(connectWS, 1500);
  };

  ws.onmessage = (ev) => {
    const frame = JSON.parse(ev.data);
    latestFrame = frame;
    renderFrame(frame);
  };
}

function sendCmd(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function resizeCanvas() {
  const stage = $("canvas-stage");
  const side = Math.max(280, Math.min(stage.clientWidth - 8, stage.clientHeight - 8));
  const dpr = window.devicePixelRatio || 1;
  canvas.style.width = `${side}px`;
  canvas.style.height = `${side}px`;
  canvas.width = Math.round(side * dpr);
  canvas.height = Math.round(side * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (latestFrame) {
    drawArena(latestFrame);
  }
}

window.addEventListener("resize", resizeCanvas);

function populatePresets(presets, activeId) {
  const sel = $("preset-select");
  if (sel.options.length === presets.length && sel.value === activeId) {
    return;
  }
  const existing = Array.from(sel.options).map((o) => o.value).join("|");
  const next = presets.map((p) => p.id).join("|");
  if (existing !== next) {
    sel.innerHTML = "";
    for (const p of presets) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.available ? p.title : `${p.title} (fresh weights)`;
      sel.appendChild(opt);
    }
  }
  sel.value = activeId;
}

function updateControls(frame) {
  if (frame.presets) {
    populatePresets(frame.presets, frame.preset_id);
  }
  const playing = Boolean(frame.playing);
  const playBtn = $("btn-play");
  playBtn.textContent = playing ? "Pause" : "Play";
  playBtn.classList.toggle("paused", !playing);
  $("conn-dot").classList.toggle("playing", playing);
  $("conn-label").textContent = playing ? "Live Running" : "Connected · Paused";

  $("chk-det").checked = Boolean(frame.options.deterministic);
  $("chk-learn").checked = Boolean(frame.options.live_learning);
  $("speed-slider").value = frame.options.speed;
  $("speed-val").textContent = `${Number(frame.options.speed).toFixed(2).replace(/\.00$/, ".0")}x`;

  $("hud-step").textContent = frame.step;
  $("hud-stage-badge").textContent = frame.stage.toUpperCase();

  const isS6 = frame.stage === "stage6";
  const isS5 = frame.stage === "stage5";
  const isS7 = frame.stage === "stage7";

  $("canvas-stage").classList.toggle("hidden", isS7);
  $("os-stage").classList.toggle("hidden", !isS7);
  $("canvas-tools-card").classList.toggle("hidden", isS7);
  $("legend-card").classList.toggle("hidden", isS7);
  $("os-controls-card").classList.toggle("hidden", !isS7);
  $("ablation-card").classList.toggle("hidden", !isS6);
  $("regime-card").classList.toggle("hidden", isS5 || isS7);
  $("hud-coop-pill").classList.toggle("hidden", !isS6);
  $("hud-puzzle-pill").classList.toggle("hidden", !isS5);
  $("hud-os-pill").classList.toggle("hidden", !isS7);

  if (isS7 && frame.telemetry && frame.telemetry.os) {
    const osInfo = frame.telemetry.os;
    const sb = osInfo.sandbox || {};
    $("hud-os-drive").textContent = osInfo.drive_mode || "OPEN_DISCOVERY";
    $("hud-coords").textContent = `${sb.backend || "sandbox"} · net=${sb.network_mode || "allowlist"} · snaps=${sb.snapshots_count || 0}`;
    if (document.activeElement !== $("os-goal-input") && !$("os-goal-input").value) {
      $("os-goal-input").value = osInfo.goal || "";
    }
    document.querySelectorAll(".os-net-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.net === (sb.network_mode || "allowlist"));
    });
    const demoBtn = $("btn-os-demo");
    demoBtn.textContent = osInfo.demo_mode ? "Demo API Mode: ON (Click for .env Live)" : "Enable Demo API Mode";
    demoBtn.classList.toggle("active", Boolean(osInfo.demo_mode));
    $("os-sandbox-meta").textContent = `${sb.distro || "local"} | ${sb.cpu_cores}CPU ${sb.memory_limit_gb}GB RAM | to=${sb.cmd_timeout_s}s | NoisyTV=${sb.noisy_tv_aborts}`;
  }

  if (isS6 && frame.telemetry) {
    $("hud-coop").textContent = frame.telemetry.coop_unlocks ?? 0;
    const ab = frame.telemetry.ablations || {};
    let mode = "full";
    if (ab.solo) mode = "solo";
    else if (ab.mute) mode = "mute";
    else if (ab.scramble) mode = "scramble";
    document.querySelectorAll(".ablation-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === mode);
    });
  }

  if (isS5 && frame.telemetry && frame.telemetry.puzzle) {
    const puz = frame.telemetry.puzzle;
    let status = "Block -> Switch";
    if (puz.puzzle_solved) status = "SOLVED!";
    else if (puz.gate_crossed) status = "Gate Crossed -> Vault";
    else if (puz.switch_open) status = "Gate Open -> Cross";
    $("hud-puzzle-state").textContent = status;
  }

  const rKey = frame.world.regime_key || "A";
  document.querySelectorAll(".regime-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.regime === rKey);
  });
  $("regime-meta").textContent = `${frame.world.regime_name} · rot=${frame.world.thrust_rot_deg}°${frame.world.swap_food_and_hazard ? " · SWAPPED" : ""}`;
  canvas.style.borderColor = REGIME_BORDER[rKey] || "#233049";
}

function drawArena(frame) {
  const side = parseFloat(canvas.style.width) || 400;
  const worldSize = frame.world.size || 16.0;
  const scale = side / worldSize;
  const toX = (x) => x * scale;
  const toY = (y) => (worldSize - y) * scale;
  const showOverlays = $("chk-overlays").checked;

  ctx.clearRect(0, 0, side, side);
  ctx.fillStyle = "#060911";
  ctx.fillRect(0, 0, side, side);

  // Grid lines every 2 world units
  ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
  ctx.lineWidth = 1;
  for (let g = 2; g < worldSize; g += 2) {
    const gx = toX(g);
    const gy = toY(g);
    ctx.beginPath();
    ctx.moveTo(gx, 0);
    ctx.lineTo(gx, side);
    ctx.moveTo(0, gy);
    ctx.lineTo(side, gy);
    ctx.stroke();
  }

  const tel = frame.telemetry || {};
  const agentsMap = new Map();
  if (Array.isArray(tel.agents)) {
    for (const a of tel.agents) agentsMap.set(a.index, a);
  }

  canvasPhase += 0.25;

  // Draw Vision Cones underneath entities
  if (showOverlays) {
    const vr = (frame.world.vision_radius || 3.0) * scale;
    for (const ent of frame.world.entities) {
      if (ent.role !== "agent") continue;
      const cx = toX(ent.x);
      const cy = toY(ent.y);
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, vr, 0, Math.PI * 2);
      ctx.fillStyle = ent.agent_idx === 1 ? "rgba(192, 132, 252, 0.06)" : "rgba(56, 189, 248, 0.06)";
      ctx.fill();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = ent.agent_idx === 1 ? "rgba(192, 132, 252, 0.28)" : "rgba(56, 189, 248, 0.28)";
      ctx.stroke();
      ctx.restore();
    }
  }

  // Non-agent entities
  for (const ent of frame.world.entities) {
    if (ent.role === "agent") continue;
    const cx = toX(ent.x);
    const cy = toY(ent.y);
    const rPx = Math.max(4, ent.radius * scale);

    ctx.save();
    if (ent.role === "food" || ent.role === "vault") {
      ctx.fillStyle = ent.role === "vault" ? "#fbbf24" : "#34d399";
      ctx.shadowColor = ctx.fillStyle;
      ctx.shadowBlur = ent.role === "vault" ? 14 : 7;
      ctx.beginPath();
      ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
      ctx.fill();
      if (ent.role === "vault") {
        ctx.fillStyle = "#080c14";
        ctx.font = "bold 9px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("V", cx, cy);
      }
    } else if (ent.role === "hazard") {
      ctx.fillStyle = ent.is_trap ? "#ff1e56" : "#f43f5e";
      ctx.shadowColor = "#f43f5e";
      ctx.shadowBlur = ent.is_trap ? 15 : 8;
      ctx.beginPath();
      ctx.moveTo(cx, cy - rPx);
      ctx.lineTo(cx + rPx, cy);
      ctx.lineTo(cx, cy + rPx);
      ctx.lineTo(cx - rPx, cy);
      ctx.closePath();
      ctx.fill();
      if (ent.is_trap) {
        ctx.strokeStyle = "#fde047";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cx, cy, rPx + 4 + Math.sin(canvasPhase) * 2, 0, Math.PI * 2);
        ctx.stroke();
      }
    } else if (ent.role === "obstacle" || ent.role === "gate_locked" || ent.role === "gate_open") {
      if (ent.role === "gate_open") {
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(cx, cy, rPx + 6, 0, Math.PI * 2);
        ctx.stroke();
      } else {
        ctx.fillStyle = ent.role === "gate_locked" ? "#991b1b" : "#475569";
        ctx.strokeStyle = ent.role === "gate_locked" ? "#f87171" : "#64748b";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    } else if (ent.role === "switch_off" || ent.role === "switch_on") {
      ctx.fillStyle = ent.role === "switch_on" ? "#22c55e" : "#f59e0b";
      ctx.fillRect(cx - rPx, cy - rPx, rPx * 2, rPx * 2);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1;
      ctx.strokeRect(cx - rPx, cy - rPx, rPx * 2, rPx * 2);
    } else if (ent.role === "block" || ent.role === "heavy_block") {
      ctx.fillStyle = ent.role === "heavy_block" ? "#d97706" : "#f59e0b";
      ctx.strokeStyle = ent.primed ? "#fde047" : "#92400e";
      ctx.lineWidth = ent.primed ? 2.5 : 1.5;
      ctx.beginPath();
      ctx.roundRect(cx - rPx, cy - rPx, rPx * 2, rPx * 2, 5);
      ctx.fill();
      ctx.stroke();
      if (ent.primed) {
        ctx.fillStyle = "#fff";
        ctx.font = "bold 10px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(ent.role === "heavy_block" ? "COOP" : "B", cx, cy);
      }
    } else if (ent.role === "noisy_tv") {
      ctx.fillStyle = "#581c87";
      ctx.strokeStyle = "#c084fc";
      ctx.lineWidth = 1.5;
      ctx.fillRect(cx - rPx, cy - rPx, rPx * 2, rPx * 2);
      ctx.strokeRect(cx - rPx, cy - rPx, rPx * 2, rPx * 2);
      // Animated TV noise shimmer based on live signal value
      const barH = Math.max(2, ((ent.signal + 1) * 0.5) * rPx * 1.4);
      ctx.fillStyle = "#e879f9";
      ctx.fillRect(cx - rPx * 0.6, cy - barH * 0.5, rPx * 1.2, barH);
    }
    ctx.restore();
  }

  // Draw Agents last on top
  for (const ent of frame.world.entities) {
    if (ent.role !== "agent") continue;
    const cx = toX(ent.x);
    const cy = toY(ent.y);
    const rPx = Math.max(6, ent.radius * scale);
    const aTel = agentsMap.get(ent.agent_idx) || {};
    const baseColor = ent.agent_idx === 1 ? "#c084fc" : "#38bdf8";

    ctx.save();
    // Self-Model halo in Stage 5
    if (aTel.self_model) {
      const sm = aTel.self_model;
      ctx.beginPath();
      ctx.arc(cx, cy, rPx + 5, 0, Math.PI * 2);
      ctx.strokeStyle = sm.trap_alert ? "#f43f5e" : sm.mode === "PAUSE_SIMULATE" ? "#fbbf24" : "#34d399";
      ctx.lineWidth = sm.trap_alert ? 3 : 2;
      if (sm.mode === "PAUSE_SIMULATE") ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.fillStyle = baseColor;
    ctx.shadowColor = baseColor;
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
    ctx.fill();

    ctx.shadowBlur = 0;
    ctx.fillStyle = "#060911";
    ctx.font = "bold 11px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`A${ent.agent_idx ?? 0}`, cx, cy);

    // Thrust action vector & Stage 6 Theory-of-Mind prediction vector
    if (showOverlays && Array.isArray(aTel.action)) {
      const ax = aTel.action[0];
      const ay = aTel.action[1];
      ctx.strokeStyle = "#fde047";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + ax * scale * 0.9, cy - ay * scale * 0.9);
      ctx.stroke();
    }

    if (showOverlays && aTel.tom && frame.stage === "stage6") {
      const tdx = aTel.tom.dx;
      const tdy = aTel.tom.dy;
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = "rgba(52, 211, 153, 0.85)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + tdx * scale * 1.4, cy - tdy * scale * 1.4);
      ctx.stroke();
      ctx.restore();
    }

    // Stage 6 emitted discrete communication signal pill above agent
    if (frame.stage === "stage6" && typeof aTel.sig_sent === "number") {
      const sColor = SIG_COLORS[aTel.sig_sent % SIG_COLORS.length];
      const bx = cx;
      const by = cy - rPx - 12;
      ctx.fillStyle = "#0f172a";
      ctx.strokeStyle = sColor;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(bx - 13, by - 8, 26, 15, 5);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = sColor;
      ctx.font = "bold 10px monospace";
      ctx.fillText(`S${aTel.sig_sent}`, bx, by);
    }
    ctx.restore();
  }
}

function renderStage7(frame) {
  const osInfo = (frame.telemetry && frame.telemetry.os) || {};
  const filesDiv = $("os-files");
  const files = osInfo.files || [];
  filesDiv.innerHTML = files.length
    ? files.map((f) => `<span class="file-chip mono-val">${escHtml(f)}</span>`).join("")
    : `<span class="meta-line">Workspace empty — run a command or set a goal</span>`;

  const term = $("os-terminal");
  const entries = osInfo.terminal || [];
  term.innerHTML = entries.length
    ? entries
        .map((e) => {
          const cls = e.exit_code === 0 ? "ok" : "err";
          const outText = [e.stdout, e.stderr].filter(Boolean).join("\n");
          return `
            <div class="term-entry ${cls}">
              <div class="term-cmd">$ ${escHtml(e.command)}</div>
              <div class="term-meta">step=${e.step} · ${escHtml(e.provider)}/${escHtml(e.model)} · ${escHtml(e.decision)} · exit=${e.exit_code}</div>
              ${outText ? `<pre class="term-out">${escHtml(outText)}</pre>` : ""}
            </div>`;
        })
        .join("")
    : `<div class="meta-line">Ready inside isolated Ubuntu workspace (${osInfo.has_live_keys ? "Live .env keys detected" : "No keys in .env — manual shell works or enable Demo API Mode"}).</div>`;
  term.scrollTop = term.scrollHeight;

  const router = osInfo.router || {};
  const pinned = router.pinned ? `${router.pinned.provider}/${router.pinned.model}` : "";
  const slotsHtml = (router.slots || [])
    .map((s) => {
      const slotKey = `${s.provider}/${s.model}`;
      const isPin = pinned === slotKey;
      let pillCls = "explore";
      let pillTxt = "READY";
      if (!s.key_configured) {
        pillCls = "";
        pillTxt = "NO KEY";
      } else if (!s.available) {
        pillCls = "trap";
        pillTxt = `${s.cooldown_reason} (${Math.round(s.cooldown_remaining_s)}s)`;
      }
      return `
        <div class="api-slot-row ${isPin ? "pinned" : ""}" data-provider="${escHtml(s.provider)}" data-model="${escHtml(s.model)}" title="Click to pin/unpin">
          <span class="mono-val">${escHtml(slotKey)} <span class="meta-line">(${s.successes}/${s.calls})</span></span>
          <span class="pill ${pillCls}">${escHtml(pillTxt)}</span>
        </div>`;
    })
    .join("");

  const skillsHtml = (osInfo.skills || []).length
    ? osInfo.skills
        .map(
          (sk) =>
            `<div class="ev-item success"><strong>${escHtml(sk.skill_id)}</strong> · ${sk.steps_count} op(s) · reuses=${sk.reuse_count}</div>`
        )
        .join("")
    : `<div class="meta-line">No compiled SkillVault tools yet (run tasks + Sleep Compress).</div>`;

  $("agent-cards").innerHTML = `
    <section class="card">
      <div class="card-title">
        <span>Multi-API Router Cascade</span>
        <button class="btn" id="btn-os-clear-cd" style="padding:2px 7px;font-size:10px">Clear Cooldowns</button>
      </div>
      ${slotsHtml}
    </section>
    <section class="card">
      <div class="card-title">
        <span>Seed Brain OS Executive</span>
        <span class="pill ${osInfo.drive_mode === "SURVIVAL" ? "survival" : "explore"}">${escHtml(osInfo.drive_mode)}</span>
      </div>
      <div class="meta-line mono-val">Solved=${Boolean(osInfo.solved)} · Trap Blocks=${osInfo.trap_flags || 0} · Auto Snapshots=${osInfo.auto_snapshots || 0}</div>
      <div class="sub-block">
        <div class="sub-title"><span>Sleep Compiled SkillVault</span><span>${(osInfo.skills || []).length} tools</span></div>
        ${skillsHtml}
      </div>
    </section>`;

  const clrBtn = $("btn-os-clear-cd");
  if (clrBtn) {
    clrBtn.onclick = () => sendCmd({ type: "os_clear_cooldowns" });
  }
  document.querySelectorAll(".api-slot-row").forEach((row) => {
    row.onclick = () => {
      const p = row.dataset.provider;
      const m = row.dataset.model;
      const unpin = pinned === `${p}/${m}`;
      sendCmd({ type: "os_set_api_pin", provider: unpin ? null : p, model: unpin ? null : m });
    };
  });
}

function renderTelemetry(frame) {
  if (frame.stage === "stage7") {
    renderStage7(frame);
    const evLog = $("event-log");
    evLog.innerHTML = (frame.events || [])
      .map((e) => `<div class="ev-item ${e.level || "info"}"><span class="mono-val">[${e.step}]</span> ${escHtml(e.text)}</div>`)
      .join("");
    return;
  }
  const container = $("agent-cards");
  const tel = frame.telemetry || {};
  const agents = tel.agents || [];
  let html = "";

  for (const a of agents) {
    const color = a.index === 1 ? "#c084fc" : "#38bdf8";
    const modeClass = (a.mode || "").toLowerCase().includes("survival") ? "survival" : "explore";
    const fastMag = Math.hypot(a.fast_delta[0], a.fast_delta[1]);

    // Expert Router bars
    let expertsHtml = "";
    const selectedSet = new Set(a.experts.selected || []);
    (a.experts.meta || []).forEach((m, idx) => {
      const prob = a.experts.probs[idx] ?? 0;
      const isSel = selectedSet.has(idx);
      const lockIcon = m.protected ? "🔒" : "⚡";
      expertsHtml += `
        <div class="expert-row">
          <span class="expert-label ${isSel ? "selected" : ""}">${lockIcon} ${m.id}</span>
          <div class="bar-bg"><div class="bar-fill bar-expert ${isSel ? "selected" : ""}" style="width:${(prob * 100).toFixed(1)}%"></div></div>
          <span class="mono-val">${(prob * 100).toFixed(0)}%</span>
        </div>`;
    });

    // Stage 6 Signaling & ToM block
    let stage6Html = "";
    if (frame.stage === "stage6") {
      const counts = a.sig_counts || [0, 0, 0, 0, 0, 0];
      const maxC = Math.max(1, ...counts);
      const bars = counts
        .map((c, tIdx) => {
          const hPct = Math.round((c / maxC) * 100);
          return `
            <div class="sig-col ${tIdx === a.sig_sent ? "active" : ""}">
              <div class="sig-bar-wrap"><div class="sig-bar-fill" style="height:${hPct}%"></div></div>
              <span class="mono-val" style="font-size:10px">S${tIdx}</span>
            </div>`;
        })
        .join("");

      const seen = a.peer_signals_seen && a.peer_signals_seen.length ? `S${a.peer_signals_seen.join(",S")}` : "MUTED";
      stage6Html = `
        <div class="sub-block">
          <div class="sub-title">
            <span>Emergent Signaling &amp; ToM</span>
            <span class="mono-val">Out: S${a.sig_sent} · In: ${seen}</span>
          </div>
          <div class="meter-row">
            <span>Coop Prob</span>
            <div class="bar-bg"><div class="bar-fill bar-ws" style="width:${(a.tom.coop_prob * 100).toFixed(1)}%"></div></div>
            <span class="mono-val">${(a.tom.coop_prob * 100).toFixed(0)}%</span>
          </div>
          <div class="sig-hist">${bars}</div>
        </div>`;
    }

    // Stage 5 Hierarchy & Self-Model block
    let stage5Html = "";
    if (frame.stage === "stage5" && a.self_model) {
      const sm = a.self_model;
      const ws = a.workspace || { streams: [], weights: [] };
      const hi = a.hierarchy || { active_skill: 0, macro_steps_left: 0 };
      const wsRows = (ws.streams || [])
        .map((name, i) => {
          const w = ws.weights[i] ?? 0;
          return `
            <div class="meter-row">
              <span>${name}</span>
              <div class="bar-bg"><div class="bar-fill bar-ws" style="width:${(w * 100).toFixed(1)}%"></div></div>
              <span class="mono-val">${(w * 100).toFixed(0)}%</span>
            </div>`;
        })
        .join("");
      stage5Html = `
        <div class="sub-block">
          <div class="sub-title">
            <span>Self-Model &amp; Workspace</span>
            <span class="pill ${sm.trap_alert ? "trap" : sm.mode === "PAUSE_SIMULATE" ? "sim" : "explore"}">
              ${sm.trap_alert ? "TRAP ALERT" : sm.mode === "PAUSE_SIMULATE" ? "Pause &amp; Sim" : "Fast Instinct"}
            </span>
          </div>
          <div class="meter-row">
            <span>Uncertainty</span>
            <div class="bar-bg"><div class="bar-fill bar-risk" style="width:${Math.min(100, sm.epistemic_uncertainty * 100).toFixed(1)}%"></div></div>
            <span class="mono-val">${sm.epistemic_uncertainty.toFixed(3)}</span>
          </div>
          <div class="meter-row">
            <span>Hazard Risk</span>
            <div class="bar-bg"><div class="bar-fill bar-risk" style="width:${Math.min(100, sm.pred_hazard_risk * 100).toFixed(1)}%"></div></div>
            <span class="mono-val">${(sm.pred_hazard_risk * 100).toFixed(1)}%</span>
          </div>
          <div class="meta-line" style="margin:4px 0 6px">Compressed Skill #${hi.active_skill} · horizon left=${hi.macro_steps_left}</div>
          ${wsRows}
        </div>`;
    }

    html += `
      <section class="card">
        <div class="agent-header">
          <span class="agent-badge"><span class="dot" style="background:${color}"></span>Agent ${a.index}</span>
          <span class="pill ${modeClass}">${a.mode}</span>
        </div>
        <div class="meter-row">
          <span>Energy</span>
          <div class="bar-bg"><div class="bar-fill bar-energy" style="width:${(a.energy * 100).toFixed(1)}%"></div></div>
          <span class="mono-val">${(a.energy * 100).toFixed(0)}%</span>
        </div>
        <div class="meter-row">
          <span>Health</span>
          <div class="bar-bg"><div class="bar-fill bar-health" style="width:${(a.health * 100).toFixed(1)}%"></div></div>
          <span class="mono-val">${(a.health * 100).toFixed(0)}%</span>
        </div>
        <div class="meta-line mono-val">R=${a.reward_ep.toFixed(2)} · V=${a.value.toFixed(2)} · Plast Δ=${fastMag.toFixed(3)}</div>
        <div class="sub-block">
          <div class="sub-title"><span>Sparse Cortex Router</span><span>🔒=Protected</span></div>
          ${expertsHtml}
        </div>
        ${stage6Html}
        ${stage5Html}
      </section>`;
  }

  container.innerHTML = html;

  const evLog = $("event-log");
  evLog.innerHTML = (frame.events || [])
    .map((e) => `<div class="ev-item ${e.level || "info"}"><span class="mono-val">[${e.step}]</span> ${e.text}</div>`)
    .join("");
}

function renderFrame(frame) {
  updateControls(frame);
  if (frame.stage !== "stage7") {
    drawArena(frame);
  }
  renderTelemetry(frame);
}

// Canvas coordinate mapping & drag / spawn interaction
function eventToWorld(ev) {
  const rect = canvas.getBoundingClientRect();
  const worldSize = latestFrame ? latestFrame.world.size : 16.0;
  const nx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
  return {
    x: nx * worldSize,
    y: (1 - ny) * worldSize,
  };
}

canvas.addEventListener("mousemove", (ev) => {
  if (!latestFrame) return;
  const pos = eventToWorld(ev);
  $("hud-coords").textContent = `x: ${pos.x.toFixed(2)}, y: ${pos.y.toFixed(2)}`;
  if (draggingEntityIdx !== null && activeTool === "move") {
    sendCmd({ type: "move_entity", index: draggingEntityIdx, x: pos.x, y: pos.y });
  }
});

canvas.addEventListener("mousedown", (ev) => {
  if (!latestFrame) return;
  const pos = eventToWorld(ev);
  if (activeTool === "move") {
    let bestIdx = null;
    let bestDist = Infinity;
    for (const ent of latestFrame.world.entities) {
      const d = Math.hypot(ent.x - pos.x, ent.y - pos.y);
      if (d <= Math.max(0.95, ent.radius * 1.4) && d < bestDist) {
        bestDist = d;
        bestIdx = ent.index;
      }
    }
    draggingEntityIdx = bestIdx;
    canvas.style.cursor = bestIdx !== null ? "grabbing" : "default";
  } else {
    sendCmd({ type: "spawn_entity", kind: activeTool, x: pos.x, y: pos.y });
  }
});

window.addEventListener("mouseup", () => {
  draggingEntityIdx = null;
  canvas.style.cursor = activeTool === "move" ? "grab" : "crosshair";
});

// UI Control Bindings
$("btn-play").addEventListener("click", () => {
  const playing = Boolean(latestFrame && latestFrame.playing);
  sendCmd({ type: playing ? "pause" : "play" });
});

$("btn-step").addEventListener("click", () => sendCmd({ type: "step" }));
$("btn-reset").addEventListener("click", () => sendCmd({ type: "reset" }));
$("btn-trap").addEventListener("click", () => sendCmd({ type: "inject_trap" }));

$("preset-select").addEventListener("change", (ev) => {
  sendCmd({ type: "load_preset", preset_id: ev.target.value });
});

$("speed-slider").addEventListener("input", (ev) => {
  const sp = parseFloat(ev.target.value);
  $("speed-val").textContent = `${sp.toFixed(2).replace(/\.00$/, ".0")}x`;
  sendCmd({ type: "set_options", speed: sp });
});

$("chk-det").addEventListener("change", (ev) => {
  sendCmd({ type: "set_options", deterministic: ev.target.checked });
});

$("chk-learn").addEventListener("change", (ev) => {
  sendCmd({ type: "set_options", live_learning: ev.target.checked });
});

$("chk-overlays").addEventListener("change", () => {
  if (latestFrame) drawArena(latestFrame);
});

document.querySelectorAll(".tool-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    activeTool = btn.dataset.tool;
    document.querySelectorAll(".tool-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    canvas.style.cursor = activeTool === "move" ? "grab" : "crosshair";
  });
});

document.querySelectorAll(".regime-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    sendCmd({ type: "set_regime", regime: btn.dataset.regime });
  });
});

document.querySelectorAll(".ablation-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.mode;
    sendCmd({
      type: "set_ablation",
      mute_channel: mode === "mute",
      scramble_signals: mode === "scramble",
      solo_ablation: mode === "solo",
    });
  });
});

document.querySelectorAll(".os-net-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    sendCmd({ type: "os_network", mode: btn.dataset.net });
  });
});

$("btn-os-snap").addEventListener("click", () => sendCmd({ type: "os_snapshot" }));
$("btn-os-rollback").addEventListener("click", () => sendCmd({ type: "os_rollback" }));
$("btn-os-sleep").addEventListener("click", () => sendCmd({ type: "os_sleep_compress" }));
$("btn-os-demo").addEventListener("click", () => {
  const cur = Boolean(latestFrame?.telemetry?.os?.demo_mode);
  sendCmd({ type: "os_demo_mode", enabled: !cur });
});

$("btn-os-set-goal").addEventListener("click", () => {
  sendCmd({ type: "os_set_goal", goal: $("os-goal-input").value });
});

$("btn-os-exec").addEventListener("click", () => {
  const cmd = $("os-cmd-input").value.trim();
  if (!cmd) return;
  sendCmd({ type: "os_exec", cmd });
  $("os-cmd-input").value = "";
});

$("os-cmd-input").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter") $("btn-os-exec").click();
});

window.addEventListener("keydown", (ev) => {
  if (ev.target.tagName === "INPUT" || ev.target.tagName === "SELECT") return;
  if (ev.code === "Space") {
    ev.preventDefault();
    $("btn-play").click();
  } else if (ev.key === "." || ev.code === "ArrowRight") {
    sendCmd({ type: "step" });
  } else if (ev.key === "r" || ev.key === "R") {
    sendCmd({ type: "reset" });
  }
});

resizeCanvas();
connectWS();
