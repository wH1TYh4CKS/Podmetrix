# benchmark — does the index actually find things?

This is the measurement harness. The run artifacts it produced are not published
(they contain verbatim transcript excerpts from third-party videos), but the code
is, because *how* the thing was measured is the interesting part.

## The ground truth problem

There is no public dataset of "moments a creator would bookmark in their own
gameplay". So the truth set is hand-made: I watched a 10-minute slice and marked
every event, producing **114 marks in ~10 minutes** of human attention
(`mark_app.html` + `mark_server.py` are the marking tool).

Everything else is measured against that.

## The metric

For a mapper, **recall is the metric that matters** — a missed event sends the
creator back to scrubbing, which is the failure the product exists to remove.
Precision matters less: a spurious bookmark costs one wasted jump.

Machine output and human marks are matched by an **LLM judge** (`judges.py`), which
decides whether a machine claim corresponds to a human mark, with a reason. Judge
output is written as an audit sheet so a human can disagree with the judge — the
judge is instrumentation, not an oracle, and it was wrong often enough early on to
need its own vocabulary fix.

## What's here

| File | |
|---|---|
| `mark_app.html`, `mark_server.py`, `mark_*.py` | the hand-marking tool and its writers |
| `judges.py` | LLM judge, multi-provider; **keys are read from the environment only, never argv** |
| `event_index.py`, `verify_index.py` | build an index over a VOD, then check it against truth; the recall gain came mostly from the event limit (`results/recall-slice1.json`) |
| `run_benchmark.py`, `harness.py`, `metrics.py` | the scoring loop |
| `frame_density.py`, `frame_detail.py` | frame-budget and resolution ablations; they score ranking lift, not recall, and `frame_detail.py` finds 0 to 12 frames moves its headline by less than its own noise |
| `prompt_headroom.py`, `gepa_window.py` | prompt-variant sweeps (result: not significant) |
| `weighted_coverage.py`, `pooled_score.py`, `sweep_threshold.py` | coverage scoring and threshold sweeps |
| `taste_probe*.py`, `pair_screen.py` | editorial-taste probes (v2 work, deliberately parked) |
| `audio_signal_check.py` | is audio RMS a real signal or noise? |

## Running one

Every harness reads `OPENAI_BASE_URL` (default `http://localhost:8000/v1`) and takes
`--base-url` / `--model` overrides:

```bash
python -m benchmark.run_benchmark \
  --ground-truth truth.json \
  --model <model> \
  --base-url http://localhost:8000/v1 \
  --output result.json
```

You supply your own videos and your own truth file. `derive_truth_from_edit.py` can
bootstrap one from an already-edited timeline instead of marking by hand.
