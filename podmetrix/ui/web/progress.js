/* Phase-aware analysis progress.
 *
 * One weighted model drives the overlay AND the status bar, so the bar never
 * parks at 100% while vision is still grinding, and the two never tell
 * different stories.
 */

const PHASE_LABELS = {
  scene: "Scene detection",
  transcribe: "Audio transcription",
  vision: "Visual analysis",
  score: "Scoring moments",
};

/* Weights = expected share of wall-clock time per mode. Rough beats linear. */
const PHASE_WEIGHTS = {
  transcript: { transcribe: 0.7, score: 0.3 },
  vision: { scene: 0.05, transcribe: 0.15, vision: 0.7, score: 0.1 },
  both: { transcribe: 0.12, score: 0.08, scene: 0.04, vision: 0.76 },
};

const PHASE_HINTS = {
  scene: "usually under a minute",
  transcribe: "a few minutes for long videos",
  vision: "the slow part — can take hours for long videos",
  score: "usually under a minute",
};

export class AnalysisProgress {
  constructor({ mode, onRender }) {
    this.weights = PHASE_WEIGHTS[mode] || PHASE_WEIGHTS.both;
    this.order = Object.keys(this.weights);
    this.onRender = onRender;
    this.startedAt = Date.now();
    this.phase = this.order[0];
    this.phaseFraction = 0;
    this.done = new Set();
    this._rate = null; // EWMA of fraction/sec in the current phase
    this._lastSample = null;
    this._tick = setInterval(() => this._render(), 1000); // keep elapsed fresh
  }

  update({ phase, fraction }) {
    if (phase !== this.phase) {
      this.phase = phase;
      this._rate = null;
      this._lastSample = null;
    }
    const now = Date.now();
    if (this._lastSample && fraction > this._lastSample.fraction) {
      const r = (fraction - this._lastSample.fraction) / ((now - this._lastSample.t) / 1000);
      this._rate = this._rate == null ? r : 0.3 * r + 0.7 * this._rate;
    }
    this._lastSample = { fraction, t: now };
    this.phaseFraction = Math.min(fraction, 0.999); // never claim 100% early
    this._render();
  }

  completePhase(phase) {
    this.done.add(phase);
    if (phase === this.phase) this.phaseFraction = 1;
    this._render();
  }

  finish() { clearInterval(this._tick); }

  overall() {
    let total = 0;
    for (const p of this.order) {
      if (this.done.has(p)) total += this.weights[p];
      else if (p === this.phase) total += this.weights[p] * this.phaseFraction;
    }
    return Math.min(total, 0.999);
  }

  /* Only promise numbers we can defend; otherwise say what kind of wait it is. */
  eta() {
    if (this._rate && this._rate > 1e-5) {
      const secs = (1 - this.phaseFraction) / this._rate;
      if (secs < 90) return "about a minute left in this step";
      if (secs < 3600) return `~${Math.round(secs / 60)} min left in this step`;
      const h = secs / 3600;
      return `~${h < 2 ? "1–2" : Math.round(h)} hours left in this step`;
    }
    return PHASE_HINTS[this.phase] ? `This step: ${PHASE_HINTS[this.phase]}` : "";
  }

  state() {
    return {
      overallPct: Math.round(this.overall() * 100),
      phase: this.phase,
      phaseLabel: PHASE_LABELS[this.phase] || this.phase,
      etaText: this.eta(),
      elapsedText: formatElapsed(Date.now() - this.startedAt),
      steps: this.order.map((p) => ({
        id: p,
        status: this.done.has(p) ? "done" : p === this.phase ? "active" : "pending",
        pct: this.done.has(p) ? 100 : p === this.phase ? Math.round(this.phaseFraction * 100) : 0,
      })),
    };
  }

  _render() { this.onRender && this.onRender(this.state()); }
}

function formatElapsed(ms) {
  const s = Math.floor(ms / 1000);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h ? `${h}h ${m}m elapsed` : m ? `${m}m ${s % 60}s elapsed` : `${s}s elapsed`;
}

const $ = (id) => document.getElementById(id);

/* Overlay + status bar, from one state object. */
export function renderProgress(state) {
  if ($("proc-num")) $("proc-num").textContent = state.overallPct;
  if ($("proc-eta")) $("proc-eta").textContent = state.etaText;
  if ($("proc-elapsed")) $("proc-elapsed").textContent = state.elapsedText;

  const shown = new Set(state.steps.map((s) => s.id));
  document.querySelectorAll("#proc-steps li").forEach((li) => {
    li.hidden = !shown.has(li.dataset.step);   // only phases this mode runs
  });
  for (const step of state.steps) {
    const li = document.querySelector(`#proc-steps li[data-step="${step.id}"]`);
    if (!li) continue;
    li.dataset.status = step.status;
    li.style.setProperty("--pct", `${step.pct}%`);
    const pct = li.querySelector(".step-pct");
    if (pct) pct.textContent = step.status === "active" ? `${step.pct}%` : step.status === "done" ? "✓" : "";
  }

  if ($("progress-text"))
    $("progress-text").textContent = `${state.phaseLabel} — ${state.overallPct}% · ${state.elapsedText}`;
  if ($("bar-fill")) $("bar-fill").style.width = `${state.overallPct}%`;
  if ($("flow-pct")) $("flow-pct").textContent = `${state.overallPct}%`;
}

/* Config is locked while a run is live; Analyze swaps to Cancel. */
export function setRunning(running, { hasResults = false } = {}) {
  document.body.classList.toggle("is-analyzing", running);
  if ($("run")) $("run").hidden = running;
  if ($("cancel-run")) {
    $("cancel-run").hidden = !running;
    $("cancel-run").disabled = false;
    $("cancel-run").textContent = "Cancel";
  }
  document
    .querySelectorAll("#left input, #left select, #left textarea, #left button:not(#cancel-run), #mode-seg button, #threshold, #criteria")
    .forEach((el) => (el.disabled = running));
}

export async function cancelAnalysis(jobId) {
  const btn = $("cancel-run");
  if (btn) { btn.disabled = true; btn.textContent = "Stopping…"; }
  try {
    await fetch(`/cancel/${jobId}`, { method: "POST" });
    // Wait for the backend's "cancelled" event so partial results survive.
  } catch {
    if (btn) { btn.disabled = false; btn.textContent = "Cancel"; }
    return false;
  }
  return true;
}
