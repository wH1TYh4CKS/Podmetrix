/* Streaming analysis client.
 *
 * Subscribes to the job's SSE feed: drives the phase tracker, hands each
 * moment to the app as it is found (transcript moments land minutes into a
 * "Both" run instead of hours later), and reports terminal states.
 */

import { AnalysisProgress, renderProgress, setRunning } from "./progress.js";

export function subscribeToAnalysis(jobId, mode, handlers = {}) {
  const tracker = new AnalysisProgress({ mode, onRender: renderProgress });
  let moments = 0;
  setRunning(true);

  const es = new EventSource(`/progress/${jobId}`);
  const stop = () => { tracker.finish(); es.close(); };

  es.addEventListener("progress", (e) => tracker.update(JSON.parse(e.data)));

  es.addEventListener("phase_done", (e) => tracker.completePhase(JSON.parse(e.data).phase));

  es.addEventListener("moment", (e) => {
    moments += 1;
    handlers.onMoment?.(JSON.parse(e.data), moments);
  });

  es.addEventListener("done", (e) => {
    tracker.completePhase(tracker.phase);
    stop();
    setRunning(false, { hasResults: moments > 0 });
    handlers.onDone?.(JSON.parse(e.data));
  });

  es.addEventListener("cancelled", () => {
    stop();
    setRunning(false, { hasResults: moments > 0 });
    handlers.onCancelled?.(moments);
  });

  es.addEventListener("error_event", (e) => {
    stop();
    setRunning(false, { hasResults: moments > 0 });
    handlers.onError?.(JSON.parse(e.data));
  });

  // Transport hiccup (backend restart, sleep/wake): EventSource retries by
  // itself — say so instead of freezing silently.
  es.onerror = () => handlers.onReconnect?.();

  return { tracker, stop };
}
