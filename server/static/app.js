/* FallGuard AI Dashboard Client */

const state = {
  token: localStorage.getItem("fg_token") || "",
  user: null,
  org: null,
  sites: [],
  cameras: [],
  incidents: [],
  webhooks: [],
  ws: null,
  pollTimer: null,
  // Zone editor state
  zoneCamId: null,
  zoneImg: null,
  zones: [],
  currentPoints: [],
};

// Progressive light-dismiss fallback for <dialog closedby="any"> where unsupported (e.g. Safari)
if (!("closedBy" in HTMLDialogElement.prototype)) {
  const outside = (e, dialog) => {
    const r = dialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
    let pressedOutside = false;
    dialog.addEventListener("pointerdown", (e) => { pressedOutside = outside(e, dialog); });
    dialog.addEventListener("pointerup", (e) => { if (pressedOutside && outside(e, dialog)) dialog.close(); });
  }
}

async function api(path, opts = {}) {
  const headers = { ...(opts.headers || {}) };
  if (state.token) headers["Authorization"] = `Bearer ${state.token}`;
  if (opts.body && !(opts.body instanceof FormData)) {
    headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(opts.body);
  }
  const res = await fetch(path, { ...opts, headers });
  if (res.status === 401) {
    logout();
    throw new Error("Session expired. Please sign in again.");
  }
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Request failed");
  }
  const ct = res.headers.get("content-type") || "";
  return ct.includes("application/json") ? res.json() : res.text();
}

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

function fmtTime(ts) {
  if (!ts) return "—";
  return new Date(ts * 1000).toLocaleString();
}

/* --- Auth --- */
function showAuth() {
  document.getElementById("auth-view").classList.remove("hidden");
  document.getElementById("app-view").classList.add("hidden");
}

function showApp() {
  document.getElementById("auth-view").classList.add("hidden");
  document.getElementById("app-view").classList.remove("hidden");
  document.getElementById("org-title").textContent = state.org?.name || "FallGuard AI";
  document.getElementById("user-email").textContent = state.user?.email || "";
}

function logout() {
  state.token = "";
  localStorage.removeItem("fg_token");
  if (state.ws) { state.ws.close(); state.ws = null; }
  if (state.pollTimer) { clearInterval(state.pollTimer); state.pollTimer = null; }
  showAuth();
}

async function bootstrapApp() {
  try {
    const me = await api("/api/auth/me");
    state.user = me.user;
    state.org = me.organization;
    showApp();
    await Promise.all([loadSites(), loadCameras(), loadIncidents(), loadWebhooks()]);
    connectWebSocket();
    if (state.pollTimer) clearInterval(state.pollTimer);
    // Headless monitoring: poll lightweight camera status every 5s (no live video streaming overhead)
    state.pollTimer = setInterval(loadCameras, 5000);
  } catch {
    showAuth();
  }
}

document.getElementById("tab-login").addEventListener("click", () => {
  document.getElementById("tab-login").classList.add("active");
  document.getElementById("tab-register").classList.remove("active");
  document.getElementById("login-form").classList.remove("hidden");
  document.getElementById("register-form").classList.add("hidden");
});

document.getElementById("tab-register").addEventListener("click", () => {
  document.getElementById("tab-register").classList.add("active");
  document.getElementById("tab-login").classList.remove("active");
  document.getElementById("register-form").classList.remove("hidden");
  document.getElementById("login-form").classList.add("hidden");
});

document.getElementById("login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const errEl = document.getElementById("auth-error");
  errEl.textContent = "";
  try {
    const res = await api("/api/auth/login", { method: "POST", body: Object.fromEntries(fd) });
    state.token = res.access_token;
    localStorage.setItem("fg_token", state.token);
    await bootstrapApp();
  } catch (err) {
    errEl.textContent = err.message;
  }
});

document.getElementById("register-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const errEl = document.getElementById("auth-error");
  errEl.textContent = "";
  try {
    const res = await api("/api/auth/register", { method: "POST", body: Object.fromEntries(fd) });
    state.token = res.access_token;
    localStorage.setItem("fg_token", state.token);
    await bootstrapApp();
  } catch (err) {
    errEl.textContent = err.message;
  }
});

document.getElementById("logout-btn").addEventListener("click", logout);

/* --- Navigation --- */
for (const btn of document.querySelectorAll(".nav-btn")) {
  btn.addEventListener("click", () => {
    for (const b of document.querySelectorAll(".nav-btn")) b.classList.remove("active");
    btn.classList.add("active");
    const target = btn.dataset.panel;
    for (const p of document.querySelectorAll(".panel")) p.classList.add("hidden");
    document.getElementById(`panel-${target}`).classList.remove("hidden");
  });
}

/* --- WebSocket Real-Time Alerts --- */
function connectWebSocket() {
  if (!state.token) return;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/alerts?token=${encodeURIComponent(state.token)}`);
  const dot = document.getElementById("ws-status");
  ws.onopen = () => {
    dot.textContent = "Live Alerts Active";
    dot.className = "status-dot online";
  };
  ws.onclose = () => {
    dot.textContent = "Reconnecting…";
    dot.className = "status-dot offline";
    if (state.token) setTimeout(connectWebSocket, 3000);
  };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "incident" && msg.data) {
      showLiveBanner(msg.data);
      loadIncidents();
    }
  };
  state.ws = ws;
}

function showLiveBanner(inc) {
  const el = document.getElementById("live-banner");
  el.innerHTML = `
    <span>[${esc(inc.tier)}] ${esc(inc.camera_name)} — Prob ${(inc.probability * 100).toFixed(1)}% (Dwell ${inc.dwell_seconds}s)</span>
    <button type="button" class="btn sm" id="dismiss-banner">Dismiss</button>
  `;
  el.classList.remove("hidden");
  document.getElementById("dismiss-banner").onclick = () => el.classList.add("hidden");
}

/* --- Sites --- */
async function loadSites() {
  state.sites = await api("/api/sites");
  const sel = document.getElementById("cam-site-select");
  sel.innerHTML = state.sites.map((s) => `<option value="${esc(s.id)}">${esc(s.name)}</option>`).join("");
  document.getElementById("sites-list").innerHTML = state.sites.map((s) => `
    <div class="list-item">
      <div><strong>${esc(s.name)}</strong><div class="muted">${esc(s.address || "No address")}</div></div>
      <span class="badge neutral">${esc(s.id)}</span>
    </div>
  `).join("");
}

document.getElementById("site-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  await api("/api/sites", { method: "POST", body: Object.fromEntries(fd) });
  e.target.reset();
  await loadSites();
});

/* --- Cameras --- */
async function loadCameras() {
  state.cameras = await api("/api/cameras");
  const grid = document.getElementById("cameras-grid");
  if (!state.cameras.length) {
    grid.innerHTML = `<div class="card"><p class="muted">No cameras connected yet. Click <strong>+ Connect Camera</strong> to add an RTSP stream, video file, or webcam.</p></div>`;
    return;
  }
  grid.innerHTML = state.cameras.map((c) => {
    const rt = c.runtime || {};
    const online = rt.status === "ONLINE";
    return `
      <article class="cam-card" data-cam="${esc(c.id)}">
        <div class="cam-body">
          <div class="row space-between">
            <strong>${esc(c.name)}</strong>
            <span class="badge ${online ? "online" : "neutral"}">${esc(rt.status || "STOPPED")}</span>
          </div>
          <div class="hint" style="word-break:break-all">${esc(c.source_url)}</div>
          <div class="cam-meta">
            <span>Scan: ${c.target_fps} FPS</span>
            <span>Thresh: ${c.threshold}</span>
            <span>Dwell: ${c.critical_dwell_sec}s</span>
            <span>Zones: ${(c.exclusion_zones || []).length}</span>
            <span>Motion Saved: ${rt.motion_savings_pct ?? 0}%</span>
            <span>Tracks: ${rt.active_tracks ?? 0}</span>
          </div>
          <div class="row wrap">
            ${online
              ? `<button type="button" class="btn danger-ghost sm" data-action="stop" data-id="${esc(c.id)}">Stop</button>`
              : `<button type="button" class="btn ok sm" data-action="start" data-id="${esc(c.id)}">Start Headless Monitor</button>`}
            <button type="button" class="btn ghost sm" data-action="zones" data-id="${esc(c.id)}">Exclusion Zones</button>
            <button type="button" class="btn ghost sm" data-action="delete" data-id="${esc(c.id)}">Remove</button>
          </div>
        </div>
      </article>
    `;
  }).join("");
}

document.getElementById("cameras-grid").addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-action]");
  if (!btn) return;
  const { action, id } = btn.dataset;
  if (action === "start") { await api(`/api/cameras/${id}/start`, { method: "POST" }); setTimeout(loadCameras, 600); }
  if (action === "stop") { await api(`/api/cameras/${id}/stop`, { method: "POST" }); await loadCameras(); }
  if (action === "delete") { await api(`/api/cameras/${id}`, { method: "DELETE" }); await loadCameras(); }
  if (action === "zones") { openZoneEditor(id); }
});

document.getElementById("refresh-cams-btn").addEventListener("click", loadCameras);
document.getElementById("open-add-cam-btn").addEventListener("click", () => {
  document.getElementById("add-cam-dialog").showModal();
});
document.getElementById("cancel-add-cam").addEventListener("click", () => {
  document.getElementById("add-cam-dialog").close();
});
document.getElementById("add-cam-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const body = {
    site_id: fd.get("site_id"),
    name: fd.get("name"),
    source_url: fd.get("source_url"),
    threshold: parseFloat(fd.get("threshold")),
    critical_dwell_sec: parseFloat(fd.get("critical_dwell_sec")),
    target_fps: parseFloat(fd.get("target_fps")),
    enable_motion_gate: fd.get("enable_motion_gate") === "on",
  };
  await api("/api/cameras", { method: "POST", body });
  e.target.reset();
  document.getElementById("add-cam-dialog").close();
  await loadCameras();
});

/* --- Interactive Exclusion-Zone Polygon Editor --- */
const zoneCanvas = document.getElementById("zone-canvas");
const zoneCtx = zoneCanvas.getContext("2d");

function openZoneEditor(camId) {
  const cam = state.cameras.find((c) => c.id === camId);
  if (!cam) return;
  state.zoneCamId = camId;
  state.zones = JSON.parse(JSON.stringify(cam.exclusion_zones || []));
  state.currentPoints = [];
  const img = new Image();
  img.onload = () => { state.zoneImg = img; renderZoneCanvas(); };
  img.onerror = () => { state.zoneImg = null; renderZoneCanvas(); };
  img.src = `/api/cameras/${encodeURIComponent(camId)}/snapshot?token=${encodeURIComponent(state.token)}&t=${Date.now()}`;
  renderZoneChips();
  document.getElementById("zone-dialog").showModal();
}

function renderZoneCanvas() {
  const w = zoneCanvas.width, h = zoneCanvas.height;
  zoneCtx.fillStyle = "#111827";
  zoneCtx.fillRect(0, 0, w, h);
  if (state.zoneImg) zoneCtx.drawImage(state.zoneImg, 0, 0, w, h);

  // Existing polygons
  for (const z of state.zones) {
    if (!z.points || z.points.length < 3) continue;
    zoneCtx.beginPath();
    z.points.forEach((p, idx) => idx === 0 ? zoneCtx.moveTo(p[0] * w, p[1] * h) : zoneCtx.lineTo(p[0] * w, p[1] * h));
    zoneCtx.closePath();
    zoneCtx.fillStyle = "rgba(245, 158, 11, 0.28)";
    zoneCtx.fill();
    zoneCtx.strokeStyle = "#f59e0b";
    zoneCtx.lineWidth = 2;
    zoneCtx.stroke();
  }
  // In-progress polygon
  if (state.currentPoints.length) {
    zoneCtx.beginPath();
    state.currentPoints.forEach((p, idx) => idx === 0 ? zoneCtx.moveTo(p[0] * w, p[1] * h) : zoneCtx.lineTo(p[0] * w, p[1] * h));
    zoneCtx.strokeStyle = "#38bdf8";
    zoneCtx.lineWidth = 2;
    zoneCtx.stroke();
    for (const p of state.currentPoints) {
      zoneCtx.beginPath();
      zoneCtx.arc(p[0] * w, p[1] * h, 4, 0, Math.PI * 2);
      zoneCtx.fillStyle = "#38bdf8";
      zoneCtx.fill();
    }
  }
}

function renderZoneChips() {
  document.getElementById("zone-list-chips").innerHTML = state.zones.map((z, idx) => `
    <span class="badge warn">${esc(z.name)} (${z.points.length} pts)
      <button type="button" data-rm-zone="${idx}" style="border:none;background:none;color:inherit;cursor:pointer;margin-left:4px">✕</button>
    </span>
  `).join("");
}

zoneCanvas.addEventListener("click", (e) => {
  const r = zoneCanvas.getBoundingClientRect();
  const xn = (e.clientX - r.left) / r.width;
  const yn = (e.clientY - r.top) / r.height;
  state.currentPoints.push([Number(xn.toFixed(4)), Number(yn.toFixed(4))]);
  renderZoneCanvas();
});

document.getElementById("finish-poly-btn").addEventListener("click", () => {
  if (state.currentPoints.length < 3) return;
  const name = document.getElementById("zone-name-input").value.trim() || `Zone ${state.zones.length + 1}`;
  state.zones.push({ name, points: state.currentPoints });
  state.currentPoints = [];
  renderZoneCanvas();
  renderZoneChips();
});

document.getElementById("clear-zones-btn").addEventListener("click", () => {
  state.zones = [];
  state.currentPoints = [];
  renderZoneCanvas();
  renderZoneChips();
});

document.getElementById("zone-list-chips").addEventListener("click", (e) => {
  const idx = e.target.dataset.rmZone;
  if (idx !== undefined) {
    state.zones.splice(Number(idx), 1);
    renderZoneCanvas();
    renderZoneChips();
  }
});

document.getElementById("save-zones-btn").addEventListener("click", async () => {
  if (!state.zoneCamId) return;
  await api(`/api/cameras/${state.zoneCamId}`, { method: "PATCH", body: { exclusion_zones: state.zones } });
  document.getElementById("zone-dialog").close();
  await loadCameras();
});

/* --- Incidents & Feedback --- */
async function loadIncidents() {
  state.incidents = await api("/api/incidents");
  const pending = state.incidents.filter((i) => i.feedback_status === "PENDING").length;
  const badge = document.getElementById("pending-badge");
  badge.textContent = String(pending);
  badge.classList.toggle("hidden", pending === 0);

  const list = document.getElementById("incidents-list");
  if (!state.incidents.length) {
    list.innerHTML = `<div class="card"><p class="muted">No fall incidents recorded yet. Start monitoring a camera to test live alerting.</p></div>`;
    return;
  }
  list.innerHTML = state.incidents.map((inc) => {
    const isCrit = inc.tier === "CRITICAL_FALL";
    const media = inc.clip_path
      ? `<video src="${esc(inc.clip_path)}" poster="${esc(inc.thumb_path || "")}" controls playsinline preload="metadata"></video>`
      : `<div class="muted">No clip saved</div>`;
    return `
      <article class="inc-card ${isCrit ? "critical" : ""}">
        <div>${media}</div>
        <div class="stack-sm">
          <div class="row wrap space-between">
            <div class="row wrap">
              <span class="badge ${isCrit ? "critical" : "warn"}">${esc(inc.tier)}</span>
              <strong>${esc(inc.camera_name)}</strong>
              <span class="muted">Track #${inc.track_id}</span>
            </div>
            <span class="muted">${fmtTime(inc.created_at)}</span>
          </div>
          <div class="cam-meta">
            <span>Confidence: <strong>${(inc.probability * 100).toFixed(1)}%</strong></span>
            <span>Dwell: <strong>${inc.dwell_seconds}s</strong></span>
            <span>Status: <strong class="badge ${inc.feedback_status === "CONFIRMED_FALL" ? "critical" : inc.feedback_status === "FALSE_ALARM" ? "ok" : "neutral"}">${esc(inc.feedback_status)}</strong></span>
          </div>
          <div class="row wrap">
            <button type="button" class="btn danger sm" data-fb="CONFIRMED_FALL" data-inc="${esc(inc.id)}">Confirm Fall</button>
            <button type="button" class="btn ok sm" data-fb="FALSE_ALARM" data-inc="${esc(inc.id)}">Mark False Alarm</button>
          </div>
        </div>
      </article>
    `;
  }).join("");
}

document.getElementById("incidents-list").addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-fb]");
  if (!btn) return;
  await api(`/api/incidents/${btn.dataset.inc}/feedback`, {
    method: "POST",
    body: { status: btn.dataset.fb, notes: "" },
  });
  await loadIncidents();
});

document.getElementById("refresh-inc-btn").addEventListener("click", loadIncidents);
document.getElementById("export-feedback-btn").addEventListener("click", async () => {
  const jsonl = await api("/api/incidents/export-feedback");
  const blob = new Blob([jsonl], { type: "application/x-ndjson" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "fallguard_feedback.jsonl";
  a.click();
});

/* --- Archive Footage Scanner (Fast Skip-Frame Scan -> Full-FPS Clip Pull) --- */
document.getElementById("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileInput = document.getElementById("upload-file");
  if (!fileInput.files.length) return;
  const file = fileInput.files[0];
  const btn = document.getElementById("upload-submit");
  const out = document.getElementById("upload-result");
  btn.disabled = true;
  btn.textContent = "Scanning footage & pulling full-FPS clips…";
  out.classList.add("hidden");
  try {
    const fd = new FormData();
    fd.append("file", file);
    const fps = document.getElementById("upload-fps").value;
    const th = document.getElementById("upload-threshold").value;
    const pad = document.getElementById("upload-pad").value;
    const isImage = file.type.startsWith("image/");
    const endpoint = isImage
      ? `/api/analyze/upload?threshold=${th}`
      : `/api/analyze/archive?target_fps=${fps}&threshold=${th}&pre_entry_pad_sec=${pad}&camera_name=${encodeURIComponent(file.name)}`;
    const res = await api(endpoint, { method: "POST", body: fd });
    if (isImage) {
      out.innerHTML = `
        <div class="row space-between">
          <strong>${esc(res.filename)}</strong>
          <span class="badge ${res.is_fall ? "critical" : "ok"}">${res.is_fall ? "FALL DETECTED" : "NORMAL"} (${(res.fall_probability * 100).toFixed(1)}%)</span>
        </div>`;
    } else {
      out.innerHTML = `
        <div class="row space-between">
          <strong>${esc(res.filename)} (${res.video_duration_sec}s @ ${res.raw_fps} FPS)</strong>
          <span class="badge ${res.incidents_found > 0 ? "critical" : "ok"}">${res.incidents_found} Fall Incident(s) Pulled</span>
        </div>
        <p class="muted" style="margin-top:0.5rem">Scanned at ${res.scan_fps} FPS in ${res.scan_seconds}s (${res.speedup_vs_realtime}× real-time, ${res.motion_skipped_frames} static frames skipped). Full-FPS clips from 1s before subject entry have been added to the <strong>Incidents &amp; Clips</strong> tab.</p>
      `;
      if (res.incidents_found > 0) await loadIncidents();
    }
    out.classList.remove("hidden");
  } catch (err) {
    out.innerHTML = `<p class="error-msg">${esc(err.message)}</p>`;
    out.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Scan Footage & Extract Full-FPS Clips";
  }
});

/* --- Webhooks --- */
async function loadWebhooks() {
  state.webhooks = await api("/api/webhooks");
  const el = document.getElementById("webhooks-list");
  if (!state.webhooks.length) {
    el.innerHTML = `<p class="muted">No webhooks configured yet.</p>`;
    return;
  }
  el.innerHTML = state.webhooks.map((w) => `
    <div class="list-item">
      <div>
        <strong>${esc(w.name)}</strong>
        <div class="muted">${esc(w.url)}</div>
        <div class="hint">Secret: <code>${esc(w.secret)}</code> | Last HTTP: ${w.last_status ?? "—"}</div>
      </div>
      <button type="button" class="btn danger-ghost sm" data-del-wh="${esc(w.id)}">Delete</button>
    </div>
  `).join("");
}

document.getElementById("webhook-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  await api("/api/webhooks", { method: "POST", body: Object.fromEntries(fd) });
  e.target.reset();
  await loadWebhooks();
});

document.getElementById("webhooks-list").addEventListener("click", async (e) => {
  const id = e.target.dataset.delWh;
  if (id) { await api(`/api/webhooks/${id}`, { method: "DELETE" }); await loadWebhooks(); }
});

document.getElementById("test-webhooks-btn").addEventListener("click", async () => {
  const res = await api("/api/webhooks/test", { method: "POST" });
  document.getElementById("webhook-msg").textContent = `Test ping sent: ${JSON.stringify(res.deliveries)}`;
  await loadWebhooks();
});

/* --- Init --- */
if (state.token) bootstrapApp();
else showAuth();
