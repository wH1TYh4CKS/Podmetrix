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

Podmetrix is designed as a **mapper, not a highlight-cutter.** The full index
(`benchmark/event_index.py`) covers the whole recording in fixed 90-second stretches.
Dull ones get labelled too, for example `"walking, nothing happens"`, so a gap in the
index means "nothing there", not "the model missed it". You still scrub; you scrub with
a map.

**The web app is not that mapper.** It runs three highlight modes (`transcript`,
`vision`, `both`) that pick a few moments and drop the rest. To get the full map, run
the indexer and turn its output into markers:

```bash
python -m benchmark.event_index --vod video.mp4 --out index.jsonl \
  --base-url http://localhost:8000/v1 --model <model> --frames 12 --max-events 30
python -m podmetrix.mapper --index index.jsonl --out markers.fcpxml --format fcpxml
```

Output lands as markers in the software you already use: YouTube chapters, DaVinci
Resolve EDL, Premiere CSV, Final Cut FCPXML, generic CSV, or raw JSON.

## Does it actually work?

There is a measurement harness (`benchmark/`) rather than a demo reel.

I hand-marked one **10-minute slice** of a gameplay recording: **114 events**. That set
is the only ground truth. A language model (the judge) then matches machine output
against it and reports what the machine *missed*, which is the number that matters for a
mapper. **Judge not yet checked by hand**, so treat every figure below as unaudited.

Recall against the 114 marks, by frames and events allowed per 90-second stretch
(`benchmark/results/recall-slice1.json`):

| Frames | Events allowed | Recall |
|---:|---:|---:|
| 3 | 6 | 42.1% |
| 12 | 6 | 48.2% |
| 3 | 12 | 63.2% |
| 12 | 12 | 66.7% |
| 12 | 20 | 71.9% |
| 12 | 30 | **74.6%** |
| 24 | 20 | 66.7% |

Most of the gain came from **letting the model write more events** (6 to 30 per
stretch), not from showing it more frames: four times the frames added 3.5 to 6 points,
twice the event limit added 18.5 to 21, and 24 frames did worse than 12. The model name is
not recorded in this repo.

The runs start at 19:30, not 20:00, because the video is cut into 90-second stretches from 0:00
and the stretch holding 20:00 begins at 19:30 (`tiles_in_slices` in `benchmark/event_index.py`).

**Honest limits.** Recall is measured on one 10-minute slice of one video; no other
slice is hand-marked. The benchmark defaults (`benchmark/event_index.py`) are not the
74.6% setting; pass `--frames 12 --max-events 30` to use it. A later multimodal run
contradicted 28 of its 109 claims (25.7%), against 0.9 to 4.5% in the runs of the table.
For an index that is a worse failure than a miss, so it did not ship. A prompt-variant test (`prompt_headroom`) used transcripts
only and measured ranking, not recall: no effect was significant, but its known-worse
control did not come out worse, so that test does not show what the prompt does to
recall. Negative results stay in the harness because they are the reason the design is
what it is.

### Reproducing the recall method

The marks, the recording and the run artifacts are not in this repo (the artifacts hold
transcript excerpts from third-party videos), so to reproduce the method you supply your
own video:

1. Mark a truth set by hand with `python -m benchmark.mark_server --video slice.mp4
   --slice 20:00-30:00 --marks marks.txt`, or bootstrap one from an edited timeline with
   `benchmark/derive_truth_from_edit.py`.
2. Serve a vision model behind an OpenAI-compatible endpoint (vLLM, llama.cpp, Ollama).
3. Build the index on the marked slice: `python -m benchmark.event_index --vod video.mp4
   --marks marks.txt --out index.jsonl --frames 12 --max-events 30 --base-url <url>
   --model <model>`.
4. Score it: `python -m benchmark.verify_index --marks marks.txt --index index.jsonl
   --vod video.mp4 --out rulings.jsonl --audit 20 --audit-out audit.txt --base-url <url>
   --model <model>`, then fill in the audit sheet by hand before quoting any number.

Absolute numbers depend on your truth set; the result to expect is the direction (a
larger event limit raises recall), measured on one slice.

## How it works

```
video ─┬─ ffprobe ──────────── duration
       ├─ faster-whisper ───── transcript (VAD, repeat-loop removal)
       └─ PySceneDetect ────── scene cuts (web app)
                    │
                    ├── candidate spans ── keyframe JPEGs ──┐
                    │                                       ▼
                    └──────────────── vision LLM (your endpoint, OpenAI-compatible)
                                                            │
                                      score → merge (15s gap) → export writers
```

The web app has three modes: `transcript` (fast, audio only), `vision` (frames), `both`.
The full index (`benchmark/event_index.py`) is separate: fixed 90-second stretches, no
scene cuts.

**Decisions worth defending:**

- **Bring your own model.** Podmetrix ships no weights and operates no server. It
  speaks the OpenAI-compatible API, so vLLM, llama.cpp and Ollama all work. That
  keeps footage on the user's machine and keeps inference cost off my books.
- **Few outside hosts, listed.** Apart from the model endpoint you choose, the only
  network access is the one-time Whisper download from Hugging Face
  ([`SECURITY.md`](SECURITY.md)). `tests/test_no_egress.py` scans `.py` files for
  hardcoded `http(s)://` hosts outside an allowlist; it does not watch library traffic,
  so it is a guard against hardcoded hosts, not proof of no egress.
- **The event limit is the dominant knob.** In the measured grid it moved recall far
  more than the frame count (table above).
- **Secrets never touch disk.** The cloud API key (cloud backends are planned, not yet enabled) lives in the OS keychain on desktop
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
| `podmetrix/backends/` | local vision backend (a cloud backend exists but is switched off) |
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
