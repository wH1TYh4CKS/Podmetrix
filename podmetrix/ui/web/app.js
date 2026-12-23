import { cancelAnalysis, setRunning } from "./progress.js";
import { subscribeToAnalysis } from "./stream.js";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/"/g, "&quot;").replace(/</g, "&lt;");
let jobId = null;
let kind = "local";
let mode = localStorage.getItem("podmetrix_mode") || "transcript";
let lastBms = [];
let lastReport = null;

/* ---- Local / Cloud engine choice ---- */
function setKind(k) {
  kind = k;
  $("k-local").classList.toggle("active", k === "local");
  $("k-local").classList.toggle("inactive", k !== "local");
  $("k-cloud").classList.toggle("active", k === "cloud");
  $("k-cloud").classList.toggle("inactive", k !== "cloud");
  $("local-fields").hidden = k !== "local";
  $("cloud-fields").hidden = k !== "cloud";
}
$("k-local").onclick = () => setKind("local");
$("k-cloud").onclick = () => setKind("cloud");

/* ---- analysis mode: transcript (fast) / vision (slow) / both ---- */
function setMode(m) {
  mode = m;
  localStorage.setItem("podmetrix_mode", m);
  document.querySelectorAll("#mode-seg button").forEach((btn) => {
    btn.setAttribute("aria-pressed", btn.dataset.mode === m);
  });
  // Transcript mode never reads the sensitivity threshold.
  $("threshold").disabled = m === "transcript";
  $("thnote").hidden = m !== "both";
}
document.querySelectorAll("#mode-seg button").forEach((btn) => {
  btn.onclick = () => setMode(btn.dataset.mode);
});
setMode(mode);

/* ---- content-type profiles: WHAT the analyzer hunts for ---- */
const PK = "podmetrix_profiles";
const BUILTINS = [
  { name: "Gaming Highlights", builtin: true,
    criteria: "Multi-kills, clutch 1-vs-many plays, comebacks, funny deaths or team wipes, and hype reactions. Ignore menus, loading screens, and idle walking." },
  { name: "Podcast / Talk", builtin: true,
    criteria: "Strong quotable lines, hot takes, big laughs, emotional or surprising moments, and clear story payoffs. Ignore intros, filler, and dead air." },
  { name: "Product / Demo", builtin: true,
    criteria: "The moment a feature is shown working, before/after reveals, and genuine reactions. Ignore setup talk and repetition." },
  { name: "Sports", builtin: true,
    criteria: "Goals, scores, big plays, near-misses, and crowd or player celebrations. Ignore replays of nothing and idle field time." },
];
let profiles = [];
let activeProf = 0;

const PROFILE_ICONS = {
  "Gaming Highlights": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="6" width="20" height="12" rx="4"/><path d="M8 10v4M6 12h4"/><circle cx="16" cy="10.5" r="1"/><circle cx="18.5" cy="13" r="1"/></svg>',
  "Podcast / Talk": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 10a7 7 0 0 0 14 0M12 19v3"/></svg>',
  "Product / Demo": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 8V6l-9-4-9 4v2l9 4 9-4z"/><path d="M3 8v10l9 4 9-4V8M12 12v10"/></svg>',
  "Sports": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 2v6l5 3-2 6h-6l-2-6 5-3V2"/></svg>',
};
const DEFAULT_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/></svg>';

function loadStore() {
  try { profiles = JSON.parse(localStorage.getItem(PK)) || []; } catch { profiles = []; }
  if (!profiles.length) { profiles = BUILTINS.map((p) => ({ ...p })); persist(); }
}
function persist() { localStorage.setItem(PK, JSON.stringify(profiles)); }
function activeCriteria() { return profiles[activeProf]?.criteria || ""; }

function renderContentType() {
  const wrap = $("content-type"); wrap.innerHTML = "";
  profiles.forEach((p, i) => {
    const el = document.createElement("div");
    el.className = "profile-item" + (i === activeProf ? " active" : "");
    el.innerHTML = (PROFILE_ICONS[p.name] || DEFAULT_ICON) + `<div>${esc(p.name)}</div><span class="p-check">✓</span>`;
    el.onclick = () => selectProf(i);
    wrap.appendChild(el);
  });
}
function selectProf(i) {
  activeProf = i;
  $("criteria").value = profiles[i]?.criteria || "";
  renderContentType();
}
$("criteria").oninput = () => {
  if (!profiles[activeProf]) return;
  profiles[activeProf].criteria = $("criteria").value;
  persist();
};
loadStore();
selectProf(activeProf);

/* ---- backend: which model server, set once and remembered ---- */
const BK = "podmetrix_backend";
function loadBackend() {
  let b; try { b = JSON.parse(localStorage.getItem(BK)); } catch { b = null; }
  if (!b) return;
  setKind(b.kind || "local");
  $("base_url").value = b.base_url || "";
  $("local_model").value = b.local_model || "";
  $("provider").value = b.provider || "gemini";
  $("cloud_model").value = b.cloud_model || "";
}
function saveBackend() {
  localStorage.setItem(BK, JSON.stringify({
    kind, base_url: $("base_url").value, local_model: $("local_model").value,
    provider: $("provider").value, cloud_model: $("cloud_model").value,
  }));
}
function updateEngineDetail() {
  $("engine-detail").textContent = kind === "cloud"
    ? ($("provider").value || "cloud")
    : ($("local_model").value || "your machine");
}
$("prof-save").onclick = async () => {
  saveBackend();
  if (kind === "cloud" && $("cloud_key").value)
    await fetch("/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ cloud_api_key: $("cloud_key").value }) });
  updateEngineDetail();
  const btn = $("prof-save"); btn.textContent = "Saved ✓";
  setTimeout(() => (btn.textContent = "Save backend"), 1500);
};
loadBackend();
updateEngineDetail();

/* A server started with OPENAI_BASE_URL / PODMETRIX_MODEL opens the form on them,
   unless the user already saved a backend of their own. */
(async function prefillFromServer() {
  if (localStorage.getItem(BK)) return;
  try {
    const cfg = await (await fetch("/config")).json();
    if (cfg.openai_base_url) $("base_url").value = cfg.openai_base_url;
    if (cfg.model) $("local_model").value = cfg.model;
    updateEngineDetail();
  } catch { /* server unreachable: keep the form defaults */ }
})();

$("threshold").oninput = () => ($("thval").textContent = parseFloat($("threshold").value).toFixed(2));

function backendCfg() {
  if (kind === "cloud")
    return { kind: "cloud", provider: $("provider").value, model: $("cloud_model").value, api_key: $("cloud_key").value };
  return { kind: "local", base_url: $("base_url").value, model: $("local_model").value, api_key: $("local_key").value || null };
}

/* ---- test connection ---- */
$("test").onclick = async (e) => {
  e.preventDefault();
  const el = $("test-result");
  el.className = ""; el.textContent = "…";
  try {
    const r = await fetch("/test-backend", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(backendCfg()) });
    const j = await r.json();
    el.className = j.ok ? "ok" : "err";
    el.textContent = j.ok ? "✓ reachable" : "✗ " + j.error;
  } catch (err) { el.className = "err"; el.textContent = "✗ " + err; }
};

/* ---- flow strip: Load -> Profile -> Analyze -> Export ---- */
const FLOW_ORDER = ["load", "profile", "analyze", "export"];
function setStep(n) {
  FLOW_ORDER.forEach((flow, i) => {
    const el = document.querySelector(`.flow-seg[data-flow="${flow}"]`);
    if (!el) return;
    el.classList.toggle("on", i + 1 <= n);
    el.classList.toggle("active", i + 1 === n);
  });
  $("flow-pct").hidden = n !== 3;
}

/* ---- dropzone: click focuses path input; drag drops file path ---- */
const dz = $("dropzone");
dz.onclick = (e) => { if (e.target.id !== "browse") $("video").focus(); };
dz.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("video").focus(); } };
["dragover", "dragenter"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, () => dz.classList.remove("drag")));
dz.addEventListener("drop", (e) => {
  e.preventDefault();
  const f = e.dataTransfer.files[0];
  if (f) { $("video").value = f.path || f.name; showFile(f.name); probeFile(); }
});
$("browse").onclick = () => $("video").focus();
let probeTimer = null;
$("video").oninput = () => {
  const v = $("video").value;
  if (!v) return;
  showFile(v.split(/[\\/]/).pop());
  clearTimeout(probeTimer);
  probeTimer = setTimeout(probeFile, 400);   // path is typed a char at a time
};
function showFile(name) {
  $("filecard").classList.add("show");
  $("file-name").textContent = name;
  $("video-title").textContent = name;
  $("meta-counts").hidden = false;   // counts only make sense with a video loaded
  setStep(2);
}

/* file card facts come from ffprobe, so it never shows a bare "—" */
async function probeFile() {
  const path = $("video").value;
  if (!path) return;
  $("file-meta").textContent = "reading file…";
  try {
    const r = await fetch("/probe", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ video_path: path }) });
    if (!r.ok) { $("file-meta").textContent = "file not readable yet"; return; }
    const p = await r.json();
    const parts = [];
    if (p.duration) parts.push(mmss(p.duration));
    if (p.width && p.height) parts.push(`${p.width}×${p.height}`);
    if (p.size) parts.push(`${(p.size / 1e9).toFixed(2)} GB`);
    $("file-meta").textContent = parts.join(" · ") || "video";
  } catch { $("file-meta").textContent = "file not readable yet"; }
}

/* ---- run ---- */
const isRunning = () => document.body.classList.contains("is-analyzing");

$("run").onclick = async () => {
  if (!$("video").value) { $("video").focus(); return; }
  const body = { video_path: $("video").value, backend: backendCfg(), threshold: parseFloat($("threshold").value), criteria: activeCriteria(), mode };
  const r = await fetch("/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) { toast("Analyze failed: " + (await r.text()), "err"); return; }
  jobId = (await r.json()).job_id;
  localStorage.setItem("podmetrix_last_video", $("video").value);
  $("player").src = `/media/${jobId}`;
  lastBms = []; lastReport = null;
  renderResults();
  $("error-card").hidden = true;
  $("partial-banner").hidden = false;
  showState("proc");
  setStep(3);
  $("analysis-status").hidden = true;
  $("progress-card").hidden = false;
  subscribeToAnalysis(jobId, mode, {
    onMoment: (m, count) => {
      lastBms.push(m);
      scheduleRender();
      if (count === 1) toast("First moments are in — browse them while analysis continues.");
    },
    onDone: () => finishRun("done"),
    onCancelled: (count) => finishRun("cancelled", count),
    onError: (err) => finishRun("error", 0, err),
    onReconnect: () => { $("progress-text").textContent = "Reconnecting to analysis…"; },
  });
};

$("cancel-run").onclick = async () => {
  if (!jobId) return;
  if (!(await cancelAnalysis(jobId)))
    toast("Couldn't reach the backend to cancel. It may still be running.", "err");
};

$("error-retry").onclick = () => { $("error-card").hidden = true; $("run").click(); };

/* moments arrive one at a time — coalesce renders instead of one per event */
let renderTimer = null;
function scheduleRender() {
  clearTimeout(renderTimer);
  renderTimer = setTimeout(renderResults, 400);
}

async function finishRun(kind, count = 0, err = null) {
  clearTimeout(renderTimer);
  $("progress-card").hidden = true;
  $("partial-banner").hidden = true;
  if (kind === "error") {
    $("error-msg").textContent = `${err.message} (during ${err.phase})`;
    $("error-card").hidden = false;
    $("progress-text").textContent = "✗ analysis failed";
    showState(lastBms.length ? "loaded" : "idle");
    renderResults();
    toast("Analysis failed", "err");
    return;
  }
  await loadBookmarks();          // final merged list replaces streamed partials
  showState("loaded");
  setStep(4);
  $("analysis-status").hidden = kind !== "done";
  $("progress-text").textContent = kind === "done" ? "Ready" : "Stopped";
  $("run").textContent = "Re-run Analysis";
  toast(
    kind === "done"
      ? "✓ Analysis complete"
      : count
        ? `Analysis stopped — keeping the ${count} moments found so far.`
        : "Analysis stopped."
  );
}

/* ---- results ---- */
async function loadBookmarks() {
  lastBms = await (await fetch(`/bookmarks/${jobId}`)).json();
  renderResults();
  $("progress-card").hidden = true;
  loadReport();
}
async function loadReport() {
  const r = await fetch(`/report/${jobId}`);
  lastReport = r.ok ? await r.json() : null;
  $("view-report").disabled = !lastReport;
}
async function saveBookmarks() {
  await fetch(`/bookmarks/${jobId}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(lastBms) });
}

function spanSecs() {
  const dur = $("player").duration;
  if (isFinite(dur) && dur > 0) return dur;
  return (lastBms.length ? Math.max(...lastBms.map((b) => b.time)) : 1) * 1.05 || 1;
}
function markerClass(b) {
  if (b.kind === "manual") return "manual";
  return b.score >= 0.75 ? "hi" : b.score >= 0.5 ? "md" : "";
}
function confClass(s) { return s >= 0.75 ? "hi" : s >= 0.5 ? "md" : "lo"; }

function renderResults() {
  const has = lastBms.length > 0;
  const span = spanSecs();
  renderTimeline(span);
  renderInsights();
  renderSummary(span);
  drawTimeGrid(span);
  $("tl-start").textContent = mmss(0);
  $("tl-end").textContent = mmss(span);
  $("kmc").textContent = lastBms.length;
  $("kmc2").textContent = lastBms.length;
  $("chc").textContent = lastReport?.chapters?.length || 0;
  setExportLocked(!has || isRunning());
  setStep(isRunning() ? 3 : has ? 4 : $("video").value ? 2 : 1);
}

function renderTimeline(span) {
  const tl = $("timeline"); tl.innerHTML = "";
  $("timeline-empty") && ($("timeline-empty").hidden = lastBms.length > 0);
  if (lastBms.length) tl.appendChild(Object.assign(document.createElement("div"), {})); // keep node
  lastBms.forEach((b, i) => {
    const m = document.createElement("div");
    m.className = "marker " + markerClass(b);
    m.style.left = (100 * b.time) / span + "%";
    m.dataset.label = fmt(b.time) + " · " + b.title;
    m.onclick = () => { seek(b.time); showInsight(b); };
    tl.appendChild(m);
  });
  if (!lastBms.length) {
    const e = document.createElement("div");
    e.id = "timeline-empty"; e.textContent = "Run analysis to detect key moments";
    tl.appendChild(e);
  }
}

function renderInsights() {
  const list = $("insights-list"); list.innerHTML = "";
  $("insights-empty").hidden = lastBms.length > 0;
  lastBms.forEach((b) => {
    const row = document.createElement("div");
    const cls = b.kind === "manual" ? "manual" : confClass(b.score);
    row.className = "insight " + cls;
    const pct = Math.round(b.score * 100);
    const sample = b.kind === "sample";
    row.innerHTML =
      (sample ? "" : `<div class="score-ring" style="--pct:${pct}"><div class="score-inner">${pct}</div></div>`) +
      `<span class="in-time">${mmss(b.time)}</span>` +
      `<div class="in-body"><div class="in-title">${esc(b.title)}</div>` +
      `<div class="in-desc">${b.kind === "manual" ? "Manually marked" : sample ? "Hand-written sample marker" : b.reason ? esc(b.reason) : "AI-detected key moment"}</div></div>` +
      (b.kind === "manual" ? `<span class="in-badge manual-tag">MANUAL</span>` : "") +
      `<span class="chev">›</span>`;
    row.onclick = () => { seek(b.time); showInsight(b); };
    list.appendChild(row);
  });
}

function renderSummary(span) {
  const ai = lastBms.filter((b) => b.kind !== "manual" && b.kind !== "sample");
  const manual = lastBms.filter((b) => b.kind === "manual").length;
  const avg = ai.length ? ai.reduce((a, b) => a + b.score, 0) / ai.length : 0;
  $("s-moments").textContent = lastBms.length;
  $("s-manual").textContent = manual;
  $("s-conf").textContent = ai.length ? Math.round(avg * 100) + "%" : lastBms.length ? "—" : "0%";
  $("s-dur").textContent = mmss(span);
}

function fmt(t) {
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = Math.floor(t % 60), f = Math.floor((t % 1) * 25);
  const p = (n) => String(n).padStart(2, "0");
  return `${p(h)}:${p(m)}:${p(s)}:${p(f)}`;
}
function mmss(t) {
  const m = Math.floor(t / 60), s = Math.floor(t % 60);
  return m + ":" + String(s).padStart(2, "0");
}

/* ---- playback ---- */
function seek(t) {
  const p = $("player");
  if (!p) return;
  p.currentTime = t;
  p.play().catch(() => {});
}
document.addEventListener("keydown", (e) => {
  const t = e.target;
  if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
  const p = $("player");
  if (!p || !p.src) return;
  if (e.code === "Space") { e.preventDefault(); p.paused ? p.play().catch(() => {}) : p.pause(); }
  else if (e.key === "m" || e.key === "M") { e.preventDefault(); addManualMarker(); }
  else if (e.key === "e" || e.key === "E") {
    e.preventDefault();
    const btn = document.querySelector("#export-grid .exp-btn:not(:disabled)");
    if (btn) btn.click();
  }
  else if (e.key === "ArrowLeft") { e.preventDefault(); p.currentTime = Math.max(0, p.currentTime - 1 / 25); }
  else if (e.key === "ArrowRight") { e.preventDefault(); p.currentTime += 1 / 25; }
});

/* ---- export: format grid in the right rail ---- */
function setExportLocked(locked) {
  document.querySelectorAll("#export-grid .exp-btn").forEach((b) => (b.disabled = locked));
  $("export-lock-note").hidden = !locked;
}
let exportFmt = null;
const EXT = { youtube: ".txt", csv: ".csv", edl: ".edl", fcpxml: ".fcpxml", premiere: ".csv", json: ".json" };
async function doExport(fmt, btn) {
  document.querySelectorAll("#export-grid .exp-btn").forEach((b) => b.classList.toggle("active", b === btn));
  const r = await fetch(`/export/${jobId}?fmt=${fmt}`, { method: "POST" });
  const text = await r.text();
  $("export-out").textContent = text;
  $("export-out").hidden = false;
  $("copy").hidden = false;
  $("download").hidden = false;
  exportFmt = fmt;
}
document.querySelectorAll("#export-grid .exp-btn").forEach((btn) => {
  btn.onclick = () => doExport(btn.dataset.fmt, btn);
});
$("copy").onclick = () => navigator.clipboard?.writeText($("export-out").textContent);
$("download").onclick = () => {
  const blob = new Blob([$("export-out").textContent], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "podmetrix-" + exportFmt + (EXT[exportFmt] || ".txt");
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

/* ---- full report modal ---- */
$("view-report").onclick = () => {
  if (!lastReport) { toast("No report for this run"); return; }
  const title = esc(lastReport.video_title || $("video-title").textContent);
  const desc = lastReport.description ? `<p>${esc(lastReport.description)}</p>` : "";
  const timing = lastReport.timing
    ? `<p class="rp-timing">${Object.entries(lastReport.timing).map(([k, v]) => `${esc(k)}: ${v}s`).join(" · ")}</p>`
    : "";
  const chapters = lastReport.chapters?.length
    ? `<h4>Chapters</h4><ul>${lastReport.chapters.map((c) => `<li>${mmss(c.t)} ${esc(c.label)}</li>`).join("")}</ul>`
    : "";
  const short = lastReport.short
    ? `<p>Short: ${mmss(lastReport.short.start)}–${mmss(lastReport.short.end)} ${esc(lastReport.short.title || "")}</p>`
    : "";
  $("report-body").innerHTML = `<h4>${title}</h4>${desc}${timing}${chapters}${short}`;
  $("report-modal").hidden = false;
};
$("report-close").onclick = () => ($("report-modal").hidden = true);
$("report-modal").querySelector(".scrim").onclick = () => ($("report-modal").hidden = true);

/* ---- settings modal ---- */
const sm = $("settings-modal");
function openSettings() { sm.hidden = false; }
function closeSettings() { sm.hidden = true; }
$("settings-open").onclick = openSettings;
$("settings-open2") && ($("settings-open2").onclick = openSettings);
$("settings-close").onclick = closeSettings;
sm.querySelector(".scrim").onclick = closeSettings;
$("help") && ($("help").onclick = () => toast("Drop a video, pick a content type, then Analyze."));

/* rebuild markers (now with real duration) once the video is ready */
$("player").addEventListener("loadedmetadata", () => { if (lastBms.length) renderResults(); });

/* ---- timeline zoom (wheel) + pan (drag) ---- */
(function timelineZoomPan() {
  const wrap = $("timeline-wrap");
  const scroll = $("timeline-scroll");
  const track = $("timeline-track");
  if (!wrap || !scroll || !track) return;
  let zoom = 1;
  wrap.addEventListener("wheel", (e) => {
    if (!lastBms.length) return;
    e.preventDefault();
    const rect = scroll.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const frac = (scroll.scrollLeft + x) / track.offsetWidth;
    zoom = Math.min(8, Math.max(1, zoom * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
    track.style.width = (zoom * 100) + "%";
    scroll.scrollLeft = frac * track.offsetWidth - x;
  }, { passive: false });
  let down = false, sx = 0, sl = 0;
  scroll.addEventListener("pointerdown", (e) => {
    if (e.target.classList.contains("marker")) return;
    down = true; sx = e.clientX; sl = scroll.scrollLeft;
    scroll.setPointerCapture(e.pointerId);
  });
  scroll.addEventListener("pointermove", (e) => { if (down) scroll.scrollLeft = sl - (e.clientX - sx); });
  scroll.addEventListener("pointerup", () => { down = false; });
})();

/* ---- viewer state machine: idle hero / processing / loaded video ---- */
function showState(s) {
  $("player").hidden = s !== "loaded";
  $("viewer-hero").hidden = s !== "idle";
  $("viewer-proc").hidden = s !== "proc";
  $("player-overlay").hidden = s !== "loaded";
}
/* ---- insight card: real confidence + the criteria the profile hunted ---- */
function showInsight(b) {
  $("ic-title").textContent = b.title || "Key moment";
  $("ic-conf").parentElement.hidden = b.kind === "sample";
  $("ic-conf").textContent = Math.round((b.score || 0) * 100) + "%";
  const crit = (profiles[activeProf]?.criteria || "").trim();
  $("ic-reason").textContent = b.kind === "manual"
    ? "Manually marked."
    : b.kind === "sample" ? "Hand-written sample marker. No model ran."
    : b.reason ? b.reason : crit ? "Matched: " + crit : "Detected by AI scoring.";
  $("insight-card").hidden = false;
}

/* ---- timeline time-grid ticks ---- */
function drawTimeGrid(span) {
  const g = $("timegrid"); g.innerHTML = "";
  const step = span <= 60 ? 10 : span <= 300 ? 30 : span <= 1200 ? 60 : 300;
  for (let t = 0; t <= span; t += step) {
    const d = document.createElement("div");
    d.className = "tick";
    d.style.left = (100 * t) / span + "%";
    d.textContent = mmss(t);
    g.appendChild(d);
  }
}

/* ---- toasts ---- */
function toast(msg, kind) {
  const el = document.createElement("div");
  el.className = "toast" + (kind === "err" ? " err" : "");
  el.textContent = msg;
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), 3200);
}

/* ---- manual markers (M key) ---- */
function addManualMarker() {
  const p = $("player");
  lastBms.push({ time: p.currentTime, title: "Manual marker", score: 1.0, kind: "manual" });
  renderResults();
  saveBookmarks();
  toast("✓ Marker added at " + mmss(p.currentTime));
}

/* ---- prev / next moment jump ---- */
function jumpHighlight(dir) {
  if (!lastBms.length) return;
  const now = $("player").currentTime;
  const times = lastBms.map((b) => b.time).sort((a, b) => a - b);
  const target = dir > 0 ? times.find((t) => t > now + 0.05) : [...times].reverse().find((t) => t < now - 0.05);
  if (target != null) { seek(target); const b = lastBms.find((x) => x.time === target); if (b) showInsight(b); }
}
$("prev-hl").onclick = () => jumpHighlight(-1);
$("next-hl").onclick = () => jumpHighlight(1);

/* ---- player overlay timestamp ---- */
$("player").addEventListener("timeupdate", () => { $("pl-time").textContent = mmss($("player").currentTime); });

/* ---- hero / browse -> focus path input ---- */
$("hero-select").onclick = () => $("video").focus();

/* ---- first-run coach marks, keyed to the 1/2/3 wizard ---- */
const SEEN = "podmetrix_seen_onboarding";
if (!localStorage.getItem(SEEN)) $("coach").hidden = false;
$("coach-ok").onclick = () => { $("coach").hidden = true; localStorage.setItem(SEEN, "1"); };

/* ---- init: reload last video path ---- */
(function init() {
  const last = localStorage.getItem("podmetrix_last_video");
  if (last && !$("video").value) {
    $("video").value = last;
    showFile(last.split(/[\\/]/).pop());
    probeFile();
  }
  showState("idle");
  setStep($("video").value ? 2 : 1);
  setRunning(false, { hasResults: false });
  loadDemo();
})();

/* ---- demo mode (podmetrix-serve --demo): show the bundled sample result ---- */
async function loadDemo() {
  let cfg = {};
  try { cfg = await (await fetch("/config")).json(); } catch { return; }
  if (!cfg.demo_job_id) return;
  jobId = cfg.demo_job_id;
  $("player").src = `/media/${jobId}`;
  $("video-title").textContent = "Demo sample";
  await loadBookmarks();
  showState("loaded");
  setStep(4);
  $("progress-text").textContent = cfg.demo_note;
  $("run").disabled = true;
  toast(cfg.demo_note);
}
