"use strict";
const $ = (id) => document.getElementById(id);
let state = null, startError = false, editing = false, draft = [], confDragging = false, changes = 0;
let frameW = 1280, frameH = 720;

// ---- this page keeps the session alive; without its heartbeat the app turns the camera off ----
const page = (() => { // kept over a reload, new for every tab
  let id = sessionStorage.getItem("page");
  if (!id) { id = Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join(""); sessionStorage.setItem("page", id); }
  return id;
})();
new Worker("/static/heartbeat.js").postMessage(page);
window.addEventListener("pagehide", () =>
  navigator.sendBeacon("/api/leave", new Blob([JSON.stringify({ page })], { type: "application/json" })));
window.addEventListener("pageshow", (e) => { if (e.persisted) location.reload(); }); // restored by the Back button

async function post(body) {
  const r = await fetch("/api/control", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  state = await r.json(); changes++; render();
}

function dot(el, cls) { el.className = "dot " + cls; }

function showFeed(on) { // the stream is only open during a session
  const f = $("feed");
  if (on === !f.classList.contains("hidden")) return;
  f.classList.toggle("hidden", !on);
  if (on) f.src = "/stream.mjpg?t=" + Date.now(); else f.removeAttribute("src");
}

function render() {
  const s = state; if (!s) return;
  const active = s.session.active;
  if (!active && editing) setEditing(false);
  showFeed(active);
  $("off").classList.toggle("hidden", active);
  $("stopBtn").classList.toggle("hidden", !active);
  $("editBtn").disabled = $("removeBtn").disabled = !active;
  $("editBtn").textContent = s.zone ? "Edit zone" : "Draw zone";
  $("removeBtn").classList.toggle("hidden", !s.zone || editing);
  if (!active && !startError) $("offText").textContent = !s.session.camera_released ? "Waiting for the camera driver to close\u2026"
    : s.session.stop_reason === "page closed" ? "It was turned off because no OneCam page was open." : "";
  [frameW, frameH] = s.camera.resolution;
  const cam = s.camera.status, inf = s.inference;
  dot($("camDot"), cam === "CONNECTED" ? "ok" : cam === "OFF" ? "" : "bad");
  $("camText").textContent = "Camera " + cam.toLowerCase();
  const infCls = { ONLINE: "ok", WAITING: "warn", STARTING: "warn", OFFLINE: "bad", STOPPED: "" }[inf.status] ?? "";
  dot($("infDot"), infCls);
  $("infText").textContent = "Inference " + inf.status.toLowerCase();
  $("modelText").textContent = (inf.models.join(", ") || "-") + "  \u00b7  " + inf.workflow;
  $("fps").textContent = s.live ? inf.fps.toFixed(1) : "-";
  $("lat").textContent = s.live && inf.latency_ms != null ? Math.round(inf.latency_ms) + " ms" : "-";
  if (!confDragging) { $("conf").value = inf.confidence; $("confVal").textContent = inf.confidence.toFixed(2); }

  let notice = "";
  if (!active) notice = "";
  else if (cam !== "CONNECTED") notice = "CAMERA " + cam;
  else if (inf.status === "STARTING") notice = inf.error ? "INFERENCE SERVER FAILED \u2014 RETRYING" : "STARTING INFERENCE \u2014 UP TO A MINUTE";
  else if (inf.status === "OFFLINE") notice = "INFERENCE OFFLINE \u2014 RAW FEED";
  else if (!s.live) notice = "WAITING FOR INFERENCE";
  else if (!s.zone) notice = "NO SAFETY ZONE \u2014 NO ALERTS";
  $("notice").textContent = notice;
  $("notice").classList.toggle("hidden", !notice || editing);

  const alert = s.live && s.zone && s.zone_status === "ALERT";
  $("alert").classList.toggle("hidden", !alert || editing);
  $("alertSub").textContent = !alert ? "" : s.people_in_zone ? `${s.people_in_zone} ${s.people_in_zone === 1 ? "person" : "people"} in ${s.zone.name}` : s.zone.name;
  $("peopleText").textContent = s.live ? `People ${s.people}  \u00b7  ${s.zone ? "In zone " + s.people_in_zone : "No zone"}` : "";

  const chip = $("handChip");
  if (s.live && s.hand_status !== "NONE") {
    const dirty = s.hand_status === "DIRTY";
    chip.className = "chip" + (dirty ? " dirty" : "");
    const n = Math.max(1, s.hands.length); // the verdict is held briefly after a missed frame
    chip.innerHTML = `HAND ${s.hand_status}<small>${n} hand${n === 1 ? "" : "s"} \u00b7 ${s.dirt_marks} dirt mark${s.dirt_marks === 1 ? "" : "s"} \u00b7 experimental</small>`;
  } else chip.className = "chip hidden";

  const box = $("decodedBox"), list = $("decoded");
  if (s.live && s.barcodes.length) {
    box.classList.remove("hidden");
    // Sorted by value, unreadable last: detection order follows confidence and would make the list jump.
    const codes = [...s.barcodes].sort((a, b) => !a.value - !b.value || (a.value || "").localeCompare(b.value || ""));
    list.replaceChildren(...codes.map((b) => {
      const li = document.createElement("li");
      if (b.value) li.textContent = b.value; else { li.textContent = "UNREADABLE"; li.className = "undecoded"; }
      return li;
    }));
  } else box.classList.add("hidden");
}

async function poll() {
  const before = changes;
  try {
    const s = await (await fetch("/api/state", { cache: "no-store" })).json();
    if (before === changes) { state = s; render(); } // else it may be older than what the operator just changed
  }
  catch (e) { // never leave the last alert or values on screen
    if (state) { state.live = false; state.session.active = false; render(); }
    $("off").classList.add("hidden");
    dot($("camDot"), "bad"); dot($("infDot"), "bad"); $("infText").textContent = "App stopped";
    $("notice").textContent = "ONECAM IS NOT RUNNING \u00b7 START IT WITH Start_OneCam.bat"; $("notice").classList.remove("hidden");
  }
  setTimeout(poll, state && state.session.active ? 250 : 1000);
}

// ---- stream watchdog: reconnect the MJPEG if the server restarted ----
$("feed").addEventListener("error", () => setTimeout(() => {
  if (!$("feed").classList.contains("hidden")) $("feed").src = "/stream.mjpg?t=" + Date.now();
}, 1000));

// ---- zone editor ----
const cv = $("editor"), ctx = cv.getContext("2d");
function contentRect() {
  const W = cv.clientWidth, H = cv.clientHeight, sc = Math.min(W / frameW, H / frameH);
  return { x: (W - frameW * sc) / 2, y: (H - frameH * sc) / 2, sc };
}
function drawEditor() {
  cv.width = cv.clientWidth * devicePixelRatio; cv.height = cv.clientHeight * devicePixelRatio;
  ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!editing) return;
  const r = contentRect(), P = draft.map(([x, y]) => [r.x + x * r.sc, r.y + y * r.sc]);
  if (state && state.zone) { // current saved zone, dashed, for reference
    ctx.setLineDash([6, 6]); ctx.strokeStyle = "rgba(255,255,255,.5)"; ctx.lineWidth = 1.5; ctx.beginPath();
    state.zone.points.forEach(([x, y], i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, r.x + x * r.sc, r.y + y * r.sc));
    ctx.closePath(); ctx.stroke(); ctx.setLineDash([]);
  }
  if (!P.length) return;
  ctx.fillStyle = "rgba(224,160,48,.18)"; ctx.strokeStyle = "#e0a030"; ctx.lineWidth = 2.5; ctx.beginPath();
  P.forEach(([x, y], i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, x, y));
  if (P.length > 2) { ctx.closePath(); ctx.fill(); }
  ctx.stroke();
  ctx.fillStyle = "#e0a030"; P.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(x, y, 5, 0, 7); ctx.fill(); });
}
function setEditing(on) {
  editing = on; draft = [];
  $("editHint").textContent = "Click to add zone points \u00b7 right-click to undo \u00b7 Esc to cancel";
  $("stage").classList.toggle("editing", on);
  ["saveBtn", "cancelBtn", "editHint"].forEach((id) => $(id).classList.toggle("hidden", !on));
  $("editBtn").classList.toggle("hidden", on);
  drawEditor(); render();
}
cv.addEventListener("click", (e) => {
  const r = contentRect(), b = cv.getBoundingClientRect();
  const x = Math.round((e.clientX - b.left - r.x) / r.sc), y = Math.round((e.clientY - b.top - r.y) / r.sc);
  if (x < 0 || y < 0 || x >= frameW || y >= frameH) return;
  draft.push([x, y]); drawEditor();
});
cv.addEventListener("contextmenu", (e) => { e.preventDefault(); draft.pop(); drawEditor(); });
window.addEventListener("resize", drawEditor);
$("editBtn").onclick = () => setEditing(true);
$("cancelBtn").onclick = () => setEditing(false);
$("saveBtn").onclick = async () => {
  if (draft.length < 3) { $("editHint").textContent = "A zone needs at least 3 points"; return; }
  try { await post({ action: "zone", points: draft, save: true }); setEditing(false); }
  catch (e) { $("editHint").textContent = e.message; }
};
$("removeBtn").onclick = async () => {
  if (!confirm("Remove the safety zone? There will be no safety alerts until a zone is drawn again.")) return;
  try { await post({ action: "remove_zone" }); } catch (e) { alert("The zone was not removed: " + e.message); }
};
document.addEventListener("keydown", (e) => { if (editing && e.key === "Escape") setEditing(false); });

// ---- controls ----
$("startBtn").onclick = async () => {
  $("startBtn").disabled = true; startError = false; $("offText").textContent = "Turning the camera on\u2026";
  try { await post({ action: "start", page }); }
  catch (e) { startError = true; $("offText").textContent = "Could not start: " + e.message; }
  $("startBtn").disabled = false;
};
$("stopBtn").onclick = async () => {
  $("stopBtn").disabled = true;
  try { await post({ action: "stop" }); } catch (e) { alert("Stop failed: " + e.message); }
  $("stopBtn").disabled = false;
};
$("conf").addEventListener("input", (e) => { confDragging = true; $("confVal").textContent = (+e.target.value).toFixed(2); });
$("conf").addEventListener("change", async (e) => { confDragging = false; await post({ action: "confidence", value: +e.target.value }); });

poll();
