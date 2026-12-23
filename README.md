# Podmetrix

Podmetrix turns a long recording into timestamped markers for your editor: YouTube
chapters, Resolve EDL, Premiere CSV, Final Cut XML, CSV or JSON. The web app picks
highlights with a vision model you run yourself. `benchmark/event_index.py` builds the
full index of every stretch, and `podmetrix.mapper` turns that index into markers.
Nothing is uploaded. Try it with no GPU and no model:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
podmetrix-serve --demo        # open http://127.0.0.1:8765
```

The demo shows a bundled 10-second test clip with a hand-written sample index. No model
runs. Needs Python 3.10 to 3.12; ffmpeg is needed for real runs.

---

## The problem

A creator records three hours on Monday and edits on Friday. By Friday they have
forgotten what happened, so before they can cut anything they scrub the whole file
linearly, looking for the moments they already lived through. That pass is pure
overhead, and it scales with recording length rather than with the length of the
finished video.

Existing tools attack a different problem: they pick "highlights" and cut them for
you. That is a taste judgement, and when it is wrong you cannot tell whether a moment
is missing because nothing happened or because the tool dropped it — so you go back
and scrub anyway.

## What this does instead

Podmetrix is a **mapper, not a highlight-cutter.** It indexes the *whole* recording
and never drops a stretch. Dull ones get labelled too — `"walking, nothing happens"` —
so a gap in the index always means "nothing there", never "the model missed it".
You still scrub; you scrub with a map.

Output lands as markers in the software you already use: YouTube chapters, DaVinci
Resolve EDL, Premiere CSV, Final Cut FCPXML, generic CSV, or raw JSON.

## Does it actually work?

This is the part I care about, so it has a measurement harness (`benchmark/`) rather
than a demo reel.

I hand-marked a 30-minute gameplay slice — **114 events, 10 minutes of human
attention**. That set is the only ground truth. An LLM judge then matches machine
output against it, and reports what the machine *missed*, which is the number that
matters for a mapper.

| Configuration | Recall vs 114 human marks |
|---|---:|
| First working version | **41.2%** |
| + frame budget raised, grounded prompt | **74.6%** |

The jump was **budget, not blindness** — the model was not failing to understand the
frames, it was not being shown enough of them. Machine pass on the same slice: **41.5
seconds** against the human's 10 minutes.

**Honest limits.** Recall is measured on one slice of one video; two further slices
are marked but not yet audited. A later multimodal run scored higher still but
contradicted itself several times more often, which for an index is a worse failure
than a miss — so it did not ship. A prompt-variant sweep across four videos
(`prompt_headroom`) came back **statistically insignificant across every arm**: the
prompt was not where the remaining headroom lived. Negative results are kept in the
harness because they are the reason the design is what it is.

### Reproducing the recall numbers

The 41.2% and 74.6% figures come from the harness in `benchmark/`, against my 114 hand marks. The marks, the VOD and the run artifacts are not in this repo (the artifacts contain transcript excerpts from third-party videos), so to reproduce the method you supply your own video and truth file:

1. Mark a truth set by hand with `benchmark/mark_app.html` + `benchmark/mark_server.py`, or bootstrap one from an edited timeline with `benchmark/derive_truth_from_edit.py`.
2. Serve a vision model behind an OpenAI-compatible endpoint (for example `llmw use <model>`).
3. Score one configuration:

```bash
python -m benchmark.run_benchmark \
  --ground-truth truth.json \
  --model <model> \
  --base-url http://localhost:8000/v1 \
  --output result.json
```

4. The frame-budget ablation, where the jump from 41.2% to 74.6% came from, is `python -m benchmark.frame_density frames`, then `run`, then `score`. Pass `--vod` and `--truth` for your own files.

Recall depends on your truth set, so expect different absolute numbers; the claim is the direction (more frames shown per stretch, higher recall), measured on one slice.

## How it works

```
video ─┬─ ffprobe ──────────── duration
       ├─ faster-whisper ───── transcript (VAD, repeat-loop removal)
       ├─ PySceneDetect ────── scene cuts
       └─ ffmpeg RMS ───────── per-second audio energy
                    │
                    ├── candidate spans ── keyframe JPEGs ──┐
                    │                                       ▼
                    └──────────────── vision LLM (your endpoint, OpenAI-compatible)
                                                            │
                                      score → merge (15s gap) → export writers
```

Three modes: `transcript` (fast, audio only), `vision` (frames), `both`.

**Decisions worth defending:**

- **Bring your own model.** Podmetrix ships no weights and operates no server. It
  speaks the OpenAI-compatible API, so vLLM, llama.cpp and Ollama all work. That
  keeps footage on the user's machine and keeps inference cost off my books.
- **No egress, enforced by a test.** `tests/test_no_egress.py` scans the source for
  hardcoded hosts and fails the build if one appears that is not on an allowlist. The
  privacy claim in [`SECURITY.md`](SECURITY.md) is therefore checkable, not a promise.
- **Cheap signals before expensive ones.** Scene cuts and audio RMS come from one
  ffmpeg pass each and narrow where the vision model has to look. The frame budget is
  the dominant cost, so it is the dominant knob.
- **Secrets never touch disk.** The cloud API key lives in the OS keychain on desktop
  and in an environment variable in a container ([`podmetrix/config.py`](podmetrix/config.py)) —
  never in a file, never in localStorage.

## Run it

**Container** — the app, plus ffmpeg. No weights, no CUDA.

```bash
docker compose up --build
# then open http://localhost:8765
```

Point it at a model you run yourself:

```bash
OPENAI_BASE_URL=http://host.docker.internal:8000/v1 \
PODMETRIX_MEDIA_DIR=/path/to/your/footage \
docker compose up
```

Need a model? [`docs/backend-setup.md`](docs/backend-setup.md) has vLLM and Ollama
recipes by VRAM size.

**From source** (Python 3.10 to 3.12, ffmpeg on the PATH, a virtual environment)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
podmetrix-serve                       # headless, http://127.0.0.1:8765
```

A real run needs an OpenAI-compatible model endpoint; enter its address in the page's
settings. The first transcript run also downloads the Whisper `small` model once.

```bash
pip install -r requirements-desktop.txt
python -m podmetrix                   # native window (needs a display)
```

**Markers only**, if you already have an index:

```bash
python -m podmetrix.mapper --index index.jsonl --out markers.fcpxml --format fcpxml
```

## Layout

| Path | |
|---|---|
| `podmetrix/analyzer/` | scene detect, transcribe, keyframe sample, score, merge |
| `podmetrix/backends/` | local + cloud vision backends behind one interface |
| `podmetrix/export/` | the six marker writers |
| `podmetrix/ui/` | FastAPI server + web frontend |
| `podmetrix/serve.py` | headless entry point (the container runs this) |
| `podmetrix/shell.py` | pywebview native window (the desktop entry point) |
| `benchmark/` | the recall harness — see [`benchmark/README.md`](benchmark/README.md) |

## Tests

```bash
pip install pytest
pytest -q
```

They stub Whisper and the network, so they run without a GPU or a model.

## Status

Working, and used on my own recordings. Not packaged for general release: recall is
measured on one slice, and the index has not yet driven a finished edit end to end.

## License

**All rights reserved.** See [`LICENSE`](LICENSE). Published for reading, not for use.
