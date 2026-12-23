# Podmetrix — Proof of Concept (2026-08-09)

> **Scope note (2026-08-12).** Everything below measures one axis: whether a
> ranking of moments matches what a real editor cut. `docs/CONCEPT.md` is the
> current statement of what the product is, and under it ranking is the least
> severe failure mode — lying and missing come first, and nothing here measures
> either. Read this document as evidence about *rank quality*, not as evidence
> that the product works.

**Claim under test:** a machine can watch a 4-hour VOD and hand an editor a
~30-minute bookmark reel that contains the moments they would have cut
anyway — so they skip the rewatch and start editing.

**Result: works on high-energy gameplay, FAILS on compressed talk-style
content.** On a 3.7h gameplay VOD, 27 minutes of bookmarks cover 87.1% of the
editor's screen time — a ×1.9 lift over random windows of the same size. On a
2.9h cooking stream the same method scores ×1.02: **statistically identical
to picking bookmarks at random.**

> **Correction (2026-08-09, later the same day).** An earlier version of this
> document led with "87.1% coverage, proven" and had no random baseline at
> all. Two things were wrong:
>
> * **No control.** Random windows of the same count and length score 46.0%
>   on the gameplay VOD. The honest gameplay result is a ×1.9 lift, not an
>   87% absolute. The headline number was against an unstated baseline that
>   was already half way there.
> * **n=1 became n=2, and n=2 disagreed.** The cooking stream (sydeon,
>   175min VOD → 28min real edit, pair verified by two independent checks)
>   returns ×1.02. Its audio has 7.4 dB of headroom above median versus the
>   gameplay VOD's 18.4 dB, which predicted the failure before it was run.
>
> Profile tuning does not rescue it: no configuration in the 12-cell sweep
> beat 59.5% against a 58.2% random baseline. There is nothing in that
> stream's loudness envelope to tune toward.

Evidence lives in `benchmark/`; the full validation log with every negative
result is `benchmark/FINDINGS-vod-a-2026-08-09.md`.

---

## 1. The metric, and why the old one was wrong

Ground truth comes from a **real editor's real work**: quarter jade's 3h41m
Subnautica 2 VOD and the 16.6-minute edit they published from it. The edit is
free, scalable (any raw+edit YouTube pair works), and represents labour a
human actually performed — no hand-marking evenings required.

What was wrong was not the source but the scoring:

| | old | new |
|---|---|---|
| unit | segment count recall | **editor screen time covered** |
| target | reproduce the editor's cut list | **land the editor on the moment** |
| budget | 6 picks | **review minutes** |
| attribution | 199s of edit (22%) | **505s (51%)** |

Three fixes, each of which was independently wrong:

1. **Weight by screen time.** An editor's video is not N equal moments. Some
   source moments earned 65 seconds of the final cut; others earned 2 seconds
   of connective tissue. A tool that catches the hero beats and skips the
   tissue is doing its job. Counting segments scored it as failure.
2. **Fix the anchoring.** Match ratio 0.8 attributed only 199s of the edit's
   890s of speech, so moments the editor obviously used were not even in the
   truth set. Ratio 0.6 plus a 4-word minimum on anchors attributes 505s.
   (The word minimum matters more than the ratio: short lines like "Okay."
   fuzzy-match anywhere in a 3.7h transcript. It cuts isolated — likely
   spurious — anchors from 33% to 20%.)
3. **Budget in review time.** The promise is "watch 30 minutes, not four
   hours." So the metric is coverage **at a time budget**, not precision on a
   fixed pick count.

Under the corrected metric the shipped transcript engine scores 50.3%
(26 min) — not the 9.5% the first benchmark reported. Same engine, same
output; the measurement was the failure.

## 2. What we disproved (and it cost weeks of build)

The engine's design assumed a language model reads the transcript and finds
the moments. It does not.

**Taste probes** (`benchmark/taste_probe.py`) show each truth moment to a
model *alone*, blind, shuffled against length-matched random decoys. The
number that matters is the separation, not the yes-rate.

| judge | truth vs decoy (spans) | p | isolated lines |
|---|---|---|---|
| Qwen3.6-27B (local) | 2/21 vs 0/21 | 0.24 | 0/21 vs 0/21 |
| Gemini 3.1 flash-lite | 4/21 vs 1/21 | 0.17 | 4/21 vs 3/21 |
| mistral-large | 12/21 vs 4/21 | **0.012** | 19/21 vs **19/21** |

- The local 27B **cannot tell an editor's moment from random footage.**
- A frontier model can, at span level — so judge capability is real, and the
  local default is on the wrong side of it.
- At **line** granularity nobody can. mistral-large keeps 19 of 21 random
  decoy lines. Per-cue "quote mode" scoring was killed on this evidence
  before a line of it was written.

## 3. What we proved instead

**Audio energy finds the moments the language model cannot.**
`podmetrix/analyzer/audio.py` — one ffmpeg pass, per-second RMS, threshold at
the video's own quantile (a fixed dB or z-score finds nothing: broadcast
audio is limited, median −30 dBFS, loudest second of 3.7 hours only −12).

| quantile | peaks | marks hit | decoys | p | weighted coverage |
|---|---|---|---|---|---|
| 0.95 | 321 | 24/24 | 17/24 | 0.005 | 100% |
| 0.98 | 136 | 21/24 | 12/24 | 0.006 | 93.0% |
| 0.99 | 75 | 17/24 | 4/24 | **<0.001** | 83.2% |

**Confound tested and killed.** Truth marks are speech-derived, so peaks
could be detecting "someone is talking". Against decoys matched for speech
density (97%): 17/24 vs 5/24, **p = 0.001**. It is loud-moment signal, not
speech presence.

Cost: ~20 seconds of CPU on a 3.7-hour file. No model, no GPU.

## 3b. Where it fails, and why (the n=2 result)

`sydeon` cooking stream: 175min VOD, 28min real edit. The pair passed both
independent validity checks (envelope correlation 0.145; anchor offset stdev
34.3 min), so this is genuine editorial selection, not a re-uploaded excerpt.

| title | headroom above median | audio @30min | random @30min | lift |
|---|---|---|---|---|
| vod-a (gameplay) | 18.4 dB | 87.1% | 46.0% | **×1.90** |
| sydeon (cooking) | 7.4 dB | 59.5% | 58.2% | **×1.02** |
| (podcast, no valid pair) | 10.4 dB | — | — | — |

**Dynamic range predicts whether the method works.** Gameplay audio has room
for a scream to stand out. A loudness-normalised cooking stream does not:
every second sits within a few dB of every other second, so a percentile
threshold selects arbitrary seconds, and the result is arithmetically
indistinguishable from random selection.

Two secondary findings that matter for the metric:

* **Random is a strong baseline here.** The editor used 44% of the cooking
  VOD's timeline (43 marks averaging 108s) and 20% of the gameplay VOD's.
  When the editor used half the source, "landing on a moment" is nearly free
  and any-overlap coverage gives credit too easily. The gameplay result needs
  re-testing under a stricter overlap rule before it is trusted either.
* **Always report the random control.** It costs 300 shuffles and no model.
  Absolute coverage without it is not a result.

## 4. The product claim, measured

Peaks are instants; an instant is not reviewable. `peaks_to_windows` expands
each peak (lead longer than tail — the run-up is what makes a moment legible)
and merges overlaps, then `select_within_budget` fills the editor's review
time greedily by peak strength.

| config | bookmarks | review time | % of VOD | **editor screen time covered** |
|---|---|---|---|---|
| q0.99, +15s/−8s | 53 | **27.2 min** | 12.3% | **87.1%** (18/24) |
| q0.98, +15s/−8s | 49 | 29.9 min | 13.5% | 87.1% (18/24) |
| q0.98, +15s/−8s | 92 | 48.8 min | 22% | 97.0% (22/24) |

The q0.99 row is the headline: **the entire bookmark set fits in 27 minutes**
— no selection needed — and covers 87% of what the editor put in their video.

For comparison, the LLM transcript engine needed 36 minutes of bookmarks to
reach 65.6%.

## 5. The architecture this implies

Invert the current design.

```
        OLD                              NEW
  transcript ──► LLM finds ──► picks   audio peaks ──► candidate windows
                                              │         (free, recall-first)
                                              ▼
                                  transcript + frames + profile
                                              │
                                              ▼
                                    LLM explains & classifies
                                   "what happened, which category"
```

- **Audio (+ scene changes) generates candidates.** Recall-first, free, and
  provably better at finding than the model is.
- **The model explains and labels.** Given the window's transcript, sampled
  frames and the active profile, say what happened and which bookmark type it
  is. This is the job models are good at, and it is the part the user sees.
- **Profiles become a taxonomy, not a filter.** As a taste filter the gaming
  profile *subtracts* coverage (19.8% vs 29.2% generic). As categories over
  already-found candidates — gameplay / reaction / story beat / **sponsor** —
  it is additive and cannot lose moments. Sponsors are a bookmark target, not
  noise: the editor has to find them too.

**Vision is available on the existing endpoint.** The served Qwen3.6-27B is
`Qwen3_5ForConditionalGeneration` with a `vision_config`. Given a frame from
5170s it returned: *"a player is exploring an underwater environment in
Subnautica, holding a red and white oxygen tank while observing a large,
glowing orange alien structure above them, with a live streamer visible in
the bottom-left corner reacting to the scene"* — game, scene and webcam
overlay, from one call. No second model, no GPU juggling, no mode toggle.

## 6. What is proven, and what is not

**Proven**
- On high-dynamic-range gameplay: audio peaks beat random window selection
  ×1.9 (87.1% vs 46.0% at a 30-minute budget), and correlate with
  editor-kept moments at p < 0.001 controlled for speech density.
- A transcript-only LLM pass is not the mechanism; the local 27B cannot
  discriminate at all.
- Per-cue/line scoring is a dead end at every model size tested.
- Vision is available in the current stack.
- Pair validity can be screened in ~1 minute of CPU, before any GPU spend
  (`benchmark/pair_screen.py`) — most YouTube "edits" are re-uploaded
  excerpts and produce plausible-looking but meaningless truth.

**Disproven**
- **That the method generalises.** It does not transfer to compressed
  talk-style audio: ×1.02 on the cooking stream. Dynamic range, not genre
  label, appears to be the predictor — measure headroom before promising
  anything about a new content type.
- **That profile tuning can compensate.** 12 configurations, none beat the
  random baseline on the failing title.

**Not proven — do not put these in a pitch**
- **n = 2 titles, one of which failed.** Next: more pairs, and report
  headroom alongside every result.
- **The gameplay result under a stricter overlap rule.** Any-overlap credit
  is generous when the editor used 20-44% of the source timeline.
- **Truth is transcript-derived**, so moments with no speech cannot enter the
  truth set at all. The real ceiling is unknown and probably higher.
- **The explain/classify pass is unbuilt and unmeasured.** Section 5 is a
  design, not a result.
- **Profiles as taxonomy is a hypothesis.** The only profile evidence we have
  is that profiles-as-filters hurt.
- **51% of the edit is still unattributed** — music, editor voiceover,
  non-speech. Coverage percentages are of attributed time.
- **Harness reproducibility (F6)**: temp 0 + seed 0 is not reproducible on
  this vLLM setup, and artifacts have drifted from the runs that scored them.
  Fix before any number goes in front of a customer.

## 6b. Full-flow trial and the precision round (later, same day)

The whole pipeline — uniform 90s tiles, each with transcript + 3 frames +
profile, model returns a bookmark decision, category and explanation.

| arm | kept @≥7 | precision (vs base) | coverage @30m | lift |
|---|---|---|---|---|
| gameplay v1, rescored @≥7 | 12/148 | 66.7% (×2.01) | 56.1% @ **18min** | **×3.12** |
| gameplay v1 @30min | 20/148 | 58.6% (×1.77) | 64.5% | ×2.32 |
| gameplay v1 + creator cues | 20/150 | 50.8% (×1.52) | 59.8% | ×2.16 |
| gameplay v2 rubric prompt | 35/148 | 65.7% (×1.98) | 49.0% | ×1.77 |
| gameplay audio→model | 12/53 | 41.7% (×1.00) | 25.4% @ 7.8min | ×1.77 |
| cooking v1 | 87/117 | 74.7% (×1.09) | 49.6% | ×1.46 |
| cooking v2 rubric | 74/117 | 79.7% (×1.17) | 35.9% | ×1.05 |
| cooking audio→model | 49/112 | 77.6% (×1.28) | 53.7% | ×1.24 |

**What worked:** the multimodal pass generalises where audio does not —
×1.46 on cooking where loudness scores ×1.02. And the single best result in
the project came free: rescoring the *existing* v1 run at score ≥7 gives
×3.12 in 18 minutes. Decoupling the keep/drop decision from generation, so
the threshold is a scoring-time knob, was the whole win.

**What did not work, and should not be repeated:**

* **The rubric prompt backfired.** Anchored score bands plus a stated base
  rate ("one stretch in five") made the model stingy rather than discerning:
  gameplay ×2.32 → ×1.77, cooking ×1.46 → ×1.05. Scores did spread properly
  (they had collapsed to a single value of 6 before), but discovery got
  worse. Revert the wording; keep the threshold selection.
* **Creator-defined cues changed nothing.** ×2.32 → ×2.16, landing on the
  identical 12 of 24 moments. The concept is sound and untested — generic
  tells written by an assistant are not a creator's real signals.
* **Audio → model does not beat model alone.** On gameplay the combined arm
  falls to ×1.00 tile precision: the audio candidate set already sits at a
  41.5% base rate, so the model adds nothing on top of it, and it loses every
  moment the detector missed. Pre-filtering costs more than it saves.

## 6c. Harness (`benchmark/harness.py`)

Built toward the goal of any model plugging in and producing comparable
numbers. Three failures this project actually hit, each now checkable:

* `probe_backend` — asks a backend what it supports (JSON compliance, vision,
  determinism at temperature 0) instead of assuming. A run that completes
  against a backend missing one of these looks finished and means nothing.
  It caught its own bug immediately: the first embedded test image was not
  decodable, so it reported "no vision" for a backend that has it.
* `truth_health` — refuses to let a degenerate truth set pass silently.
  Independently confirmed the cooking problem: base rate 0.69, verdict
  `DEGENERATE`. Gameplay: 0.333, `usable`. Every precision figure from the
  cooking title is therefore unreliable, including the ×1.46 above.
* `run_manifest` — model, backend, profile, prompt SHA, git commit,
  capabilities, timestamp, written beside each artifact. Fixes F6, where
  result files drifted from the runs that produced them.

Not yet wired into `full_flow`; that is step 3 below.

## 6d. Prompt revert + threshold sweep (2026-08-12)

`build_prompt` is back to the v1 wording. The rubric variant's score bands and
stated base rate made the model stingy rather than discerning, and discovery is
the product. Selection stays where it belongs — a number applied at scoring
time, swept for free over runs already on disk (`benchmark/sweep_threshold.py`,
seconds of CPU, no GPU, JSON written to `benchmark/sweep-*.json`).

Every threshold is scored against a random control of **its own footage**: a
high threshold keeps fewer tiles and so spends fewer review minutes, and
coverage rises with minutes for any method at all. Comparing an 18-minute
selection to a 30-minute random baseline would manufacture lift out of the
budget gap.

Vod-a (usable truth, base rate 0.333), 30-minute budget:

| threshold | kept | bookmarks | min | coverage | random | lift |
|---|---|---|---|---|---|---|
| v1 ≥5 | 58 | 20 | 30.0 | 64.5% | 27.7% | ×2.32 |
| v1 ≥7 | 12 | 12 | 18.0 | 56.1% | 18.0% | **×3.12** |
| v1 ≥8 | 2 | 2 | 3.0 | 20.6% | 3.2% | ×6.35 |
| v1 + cues ≥7 | 17 | 17 | 25.5 | 55.8% | 23.7% | ×2.36 |
| v2 rubric, any ≥5–7 | 60/37/35 | 20 | 30.0 | 49.0% | 27.7% | ×1.77 |
| v2 audio→model ≥6 | 13 | 13 | 8.2 | 28.1% | 15.2% | ×1.85 |

Confirms the earlier reads exactly, and adds two things:

* **Lift inflates as the selection shrinks.** ≥8 keeps two tiles, both of them
  hits, and scores ×6.35 while covering a fifth of the edit in three minutes.
  Real signal about ranking quality, useless as a product setting — so the
  sweep's "best" line ignores rows spending under half the budget.
* **≥7 leaves 12 of the 30 budget minutes unspent.** The gain is per-minute
  efficiency, not more coverage: ≥5 still covers more of the edit (64.5%) if
  the editor will sit for the full 30. Backfilling the remainder with the
  next-best tiles below threshold is untested and is the obvious next knob.

Cooking rows were swept too and are in `benchmark/sweep-*vod-b*.json`, but
`truth_health` still says `DEGENERATE` (base rate 0.69) — unchanged, unquotable
until step 2 below.

## 7. Implications for the MVP

1. The expensive part of the pipeline (LLM over the whole transcript) is not
   what produces the value. The cheap part (ffmpeg) is. That changes cost per
   video, latency, and what "runs locally" can promise — audio analysis of a
   4h VOD is 20 seconds of CPU on any laptop.
2. The local-vs-cloud tension is narrower than feared. Candidate generation
   needs no model at all. Only the explain pass wants a good one, and it runs
   over ~50 short windows rather than 100k characters of transcript.
3. The UI is a **bookmark reel with explanations**, not a clip exporter:
   timeline, ~50 entries, each with what happened and a category, jump-to-
   edit. Filtering is the human's job and always was.
4. The demo that sells this is a side-by-side: the VOD, the editor's real
   published video, and our bookmarks landing on the same moments.

## 9. Next session — start here

1. ~~**Revert the rubric prompt in `full_flow.build_prompt`** to the v1 wording,
   keep the scoring-time threshold.~~ **DONE (2026-08-12)** — see §6d. Rubric
   bands, stated base rate and the forced evidence field are gone; the
   `bookmark` boolean is asked for again but nothing selects on it. Sweep run
   on every existing JSONL, no GPU: `benchmark/sweep_threshold.py`.
2. **Re-derive the sydeon truth set** with tighter merge/pad until
   `truth_health` reports base rate < 0.5. Until then every cooking number is
   unreliable and should not be quoted.
3. **Wire `run_manifest` + `probe_backend` into `full_flow`** so every artifact
   is self-describing and no run starts against an unsuitable backend.
4. **Then** run a second model through the same harness — that is the real
   "any model plugs in" claim, and nothing before this step tests it.
5. More raw+edit pairs. `benchmark/pair_screen.py` screens a candidate in about
   a minute of CPU; two of the four tried so far were re-uploaded excerpts.

## 8. Reproduce

```bash
# audio envelope (~20s) -> peaks -> windows -> coverage at budget
~/.venv/bin/python -m benchmark.audio_signal_check
~/.venv/bin/python -m benchmark.coverage_budget

# truth derivation + weighting (cached transcripts, no GPU)
~/.venv/bin/python -m benchmark.weighted_coverage
~/.venv/bin/python -m benchmark.anchor_sweep

# the negative results, if they need re-checking
~/.venv/bin/python -m benchmark.taste_probe --api-key "$(llmw token show)"
~/.venv/bin/python -m benchmark.rescore_pool
```

---

**Note, 2026-12-24.** The four-video prompt test ran on transcripts only (no frames) and
scored ranking lift, not recall. Its known-worse control (the rubric prompt) did not come
out worse than the baseline, so the harness's own rule says that test's other numbers
cannot be trusted. The rubric result in the table above did not repeat across the four
videos.
