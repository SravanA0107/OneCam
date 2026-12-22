"use strict";
const $ = (id) => document.getElementById(id);
let state = null, editing = false, draft = [], confDragging = false;
let frameW = 1280, frameH = 720;

async function post(body) {
  const r = await fetch("/api/control", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(await r.text());
  state = await r.json(); render();
}

function dot(el, cls) { el.className = "dot " + cls; }

function render() {
  const s = state; if (!s) return;
  [frameW, frameH] = s.camera.resolution;
  const cam = s.camera.status, inf = s.inference;
  dot($("camDot"), cam === "CONNECTED" ? "ok" : "bad");
  $("camText").textContent = "Camera " + cam.toLowerCase();
  const infCls = { ONLINE: "ok", WAITING: "warn", STARTING: "warn", OFFLINE: "bad", STOPPED: "" }[inf.status] ?? "";
  dot($("infDot"), infCls);
  $("infText").textContent = "Inference " + inf.status.toLowerCase();
  $("modelText").textContent = (inf.models.join(", ") || "-") + "  \u00b7  " + inf.workflow;
  $("fps").textContent = s.live ? inf.fps.toFixed(1) : "-";
  $("lat").textContent = s.live && inf.latency_ms != null ? Math.round(inf.latency_ms) + " ms" : "-";
  $("runBtn").textContent = inf.running ? "Stop" : "Start";
  if (!confDragging) { $("conf").value = inf.confidence; $("confVal").textContent = inf.confidence.toFixed(2); }

  let notice = "";
  if (cam !== "CONNECTED") notice = "CAMERA " + cam;
  else if (!inf.running) notice = "INFERENCE STOPPED";
  else if (inf.status === "OFFLINE") notice = "INFERENCE OFFLINE \u2014 RAW FEED";
  else if (!s.live) notice = "WAITING FOR INFERENCE";
  $("notice").textContent = notice;
  $("notice").classList.toggle("hidden", !notice || editing);

  const alert = s.live && s.zone_status === "ALERT";
  $("alert").classList.toggle("hidden", !alert || editing);
  $("alertSub").textContent = !alert ? "" : s.people_in_zone ? `${s.people_in_zone} ${s.people_in_zone === 1 ? "person" : "people"} in ${s.zone.name}` : s.zone.name;
  $("peopleText").textContent = s.live ? `People ${s.people}  \u00b7  In zone ${s.people_in_zone}` : "";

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
  try { const r = await fetch("/api/state", { cache: "no-store" }); state = await r.json(); render(); }
  catch (e) { // never leave the last alert or values on screen
    if (state) { state.live = false; render(); }
    dot($("camDot"), "bad"); dot($("infDot"), "bad"); $("infText").textContent = "App unreachable";
    $("notice").textContent = "APP UNREACHABLE"; $("notice").classList.remove("hidden");
  }
  setTimeout(poll, 250);
}

// ---- stream watchdog: reconnect the MJPEG if the server restarted ----
$("feed").addEventListener("error", () => setTimeout(() => { $("feed").src = "/stream.mjpg?t=" + Date.now(); }, 1000));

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
  if (state) { // current saved zone, dashed, for reference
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
  await post({ action: "zone", points: draft, save: true }); setEditing(false);
};
document.addEventListener("keydown", (e) => { if (editing && e.key === "Escape") setEditing(false); });

// ---- controls ----
$("runBtn").onclick = () => post({ action: state && state.inference.running ? "stop" : "start" });
$("conf").addEventListener("input", (e) => { confDragging = true; $("confVal").textContent = (+e.target.value).toFixed(2); });
$("conf").addEventListener("change", async (e) => { confDragging = false; await post({ action: "confidence", value: +e.target.value }); });

poll();
