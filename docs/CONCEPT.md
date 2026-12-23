# Podmetrix — what the product is (2026-08-13)

This is the reference for what Podmetrix does and how we will know it works.
Where it disagrees with `docs/PROOF-OF-CONCEPT-2026-08-09.md`, this document
wins: that one measured *editorial taste*, which turns out to be the least
important axis of the product.

**v1 is specified for the creator who records and edits their own footage.**
That is the case the idea came from, it is a materially easier target than the
editor-handoff case this document previously specified, and everything below —
the failure order especially — follows from it. The harder case is still the
destination and is marked *post-v1* wherever the two differ.

**v1 is a mapper, not an analyzer, and it runs entirely on the creator's own
machine.** It says what is in the recording and where. Judging what is *worth
using* — ranking quality, taste tuning, cue passes, and the stronger (possibly
cloud) models those would justify — is v2. The practical consequence is that v1
never drops anything: no rank filter, no confidence gate, no "we hid the boring
ones for you". A map with holes in it sends the creator back to the footage,
which is the failure the product exists to remove.

## The promise

Podmetrix watches a long recording and hands back **a timeline of labelled
bookmarks, ranked by how likely each stretch is worth using**, imported
straight into the editing software as markers.

**v1: you never *analyse* your footage again.** You still scrub it — you scrub
it with a map, jumping between marks instead of hunting linearly for what
happened.

**post-v1: you never *watch* it again.** A creator hands the raw file to
someone who was not there, and the index alone is enough for that person to
start editing.

Podmetrix does not cut, clip, assemble, or export an edit. What the creator
does with a moment once they have found it is their business and their taste.
We tell them where things are and what they are.

## Who v1 is for

A solo creator who records and edits their own footage:

* records 1–3 hours of gameplay with live commentary (say, Monday)
* edits it days later (say, Friday)
* by then has forgotten most of what happened, and in what order

Secondary, post-v1: an editor working on footage they did not shoot. Strictly
harder — see *How it fails*.

## The loop

```
Monday    record 1–3h gameplay, commentary on
          → Podmetrix indexes it (unattended, local, overnight if it must)

Friday    open the project, import the marker file
          → timeline shows ranked, labelled markers across the whole recording
          → scrub between markers, skip the flat stretches
          → start cutting
```

The thing handed over is a marker file the NLE already understands, not a
report to read in another window. Wired 2026-08-13:

```
python -m podmetrix.mapper --index index.jsonl --out markers.fcpxml \
       [--format fcpxml|premiere|edl|csv|youtube|json] [--level event|stretch]
```

`podmetrix/mapper.py` turns index rows into `Bookmark`s and `podmetrix/export/`
writes them out. Two levels, because the index carries two useful
granularities: **event** (default — one marker per thing that happened, at the
second it happened; this is the jump-to layer) and **stretch** (one marker per
indexed span, its events in the description; the chapter layer). On the
vod-a slices: 21 stretches → 65 event markers or 21 span markers.

Every stretch reaches the timeline. A stretch with no events becomes a marker
carrying its own label ("walking, nothing happens"), and a stretch the model
failed to answer for becomes an explicit hole marker — an unlabelled minute the
creator knows about costs a scrub, one they do not know about costs the moment
inside it.

## The output

Every stretch of the video gets a bookmark — including the dull ones. A
stretch labelled "walking, nothing happens" is doing its job: it tells the
editor that nothing is hidden there. Silence in the index would be
indistinguishable from failure, so the index is never silent.

Each bookmark carries:

| field | example |
|---|---|
| **span** | jump point plus a window; length is a user setting |
| **label** | "fun time with friends" |
| **rank** | 8 — how likely this is usable content |
| **explanation** | bullets of what actually happens inside |

```
1:04:30 – 1:07:00   fun time with friends            rank 8
                    • caught a fish
                    • masayoshi made a joke about the tank
                    • john died to an attack, everyone screamed
```

One bookmark holds several events on purpose. "Swimming, found a fish, died"
is one stretch of stream, and the bullets are what make it navigable.

In the timeline the rank rides in the marker name, so "show me the 7s and up"
is a sort, and everything below is still there to overrule it.

## Two tiers of ranking

**General.** A profile (gaming, cooking, …) supplies the default ranking.
Someone who just wants a quick video out of a long stream uses this and
nothing else.

**Tuned.** A creator with an established format tells Podmetrix what they care
about, and the ranking bends toward it. Ranking is the *forgiving* axis
precisely because it is user-modifiable — the index underneath is complete
either way.

**Auto-profile (after MVP).** A creator uploads a raw VOD alongside the edit
they published from it, and we derive their taste profile from what they
actually kept. The raw+edit machinery built for benchmarking
(`derive_truth_from_edit.py`, `weighted_coverage.py`) becomes this feature.
It is not v1.

## Cue requests

The creator asks for something specific — *"find every time I said Fish"*, or
*"the times I screamed"*, or *"save 30 seconds around each one"*.

A cue triggers **a second pass over the footage**, not a search of the index.
The index is deliberately coarse: a fish inside a stretch labelled "swimming
around collecting resources" is invisible to any filter, because the index
never wrote it down.

The second pass is a conversation, not an automatic GPU spend:

```
You asked for: fish, screaming

Already in the index:   3 fish mentions, 1 scream
Rerun a full scan of the footage to catch what the index glossed over?
[ Rescan (≈ N min) ]   [ These are enough ]
```

Results merge into the index, tagged by which cue matched, cue hits ranked
above general entries.

## Grounding — what the model knows it is looking at

A vision model can see a frame and cannot know it is Subnautica 2. Without
grounding, labels drift generic ("a large glowing orange structure") or wrong.
Three layers, each optional beyond the first:

1. **Context header from the video itself.** One cheap pass over title,
   description, opening transcript and a few frames produces a fact sheet —
   game, who is present, format, recurring names — injected into every
   subsequent prompt. Offline, ~one model call.
2. **Web lookup**, exposed as a setting and disclosed plainly: the model will
   use the internet to better understand the content. Off by default.
3. **Ask the creator.** Optional pre-run prompt: *"tell me what this video is
   about before I go find the moments."*

## Where it runs

**v1 is local only. Nothing else is offered.**

Mapping a recording is work the machine holding the recording can do by
itself, and a multi-gigabyte capture is the last thing a creator wants to
upload. `build_backend` refuses cloud backends unless a caller explicitly asks
for them, and no v1 path asks. `tests/test_no_egress.py` keeps the host list
honest independently.

**post-v1 (the analyzer):** the stack needs vision, reasoning, writing and
transcription, and one model rarely does all four, so backends become
configurable **per capability**, any of which may be a cloud model added by API
token — Anthropic, Google, xAI, whatever the user already pays for. That is
where a stronger remote model has a job worth the egress. The code path exists
and stays dormant behind `allow_cloud`.

When a model is added we **probe what it can actually do** rather than assume,
and say plainly what is missing:

> `gpt-oss-20b` — JSON ✓, determinism ✓, **vision ✗**. Podmetrix needs a
> vision model to index frames. Add one, or Podmetrix will index from the
> transcript alone and miss anything silent.

`benchmark/harness.py:probe_backend` was written as a benchmark tool. It is
product code now. It has since caught exactly this case on a real model —
DeepSeek-V4-Flash served locally probes JSON ✓, determinism ✓, vision ✗.

## How it fails, in order of severity

**v1 (the creator edits their own footage):**

1. **Missing.** An event with no marker is invisible. It gets skipped and never
   reaches the edit — the one failure that loses a moment permanently.
2. **Lying.** The index claims something that is not there. You are scrubbing
   anyway, so a wrong label costs the two seconds it takes to jump and look.
   Annoying, self-correcting.
3. **Bad ranking.** Everything labelled and true, walking got a 7. You scroll
   past it. Survivable, and user-tunable by design.

The reason the order is this way round is memory: **the creator does not need
the index to be true, they need it to be evocative.** "fabricator stuff, base
building" reloads what they already remember. That is a lower bar than
accuracy, and it is the bar v1 has to clear.

**post-v1 (someone else edits the footage), the first two swap:**

1. **Lying.** A reader who was not there cannot catch it cheaply. One caught
   lie means verifying everything, and verifying means rewatching, which is the
   product's death.
2. **Missing.** Same outcome, different mechanism — back to the footage.
3. **Bad ranking.** Unchanged.

Note what either ordering does to the existing benchmark work: the ×3.12 lift
result measures **ranking**, the most forgiving axis under both. It stays as a
sanity check on rank quality. It is not evidence that the product works.

## The value

The resource being saved is not watching time — footage can already be played
back fast. It is **analysis time**: working out what is in the recording and
what is worth using is the part that costs an evening.

| | today | with Podmetrix |
|---|---|---|
| find what happened in a 2h VOD | scrub/rewatch, 30–60 min, attention-heavy | read an index, minutes |
| remember Monday's good bits on Friday | unreliable, decays with delay | written down at record time |
| decide what to skip | you have to look to know | dull stretches are labelled dull |
| where the footage goes | stays on disk | stays on disk (local models) |

Three things separate this from transcription plus a chat summary:

1. **Completeness.** Every stretch labelled, dull ones included.
2. **Local.** Multi-gigabyte captures never leave the machine.
3. **Editor-native output.** Markers in the timeline, where the work happens.

## How we will know — the measurement

**Ground truth is hand-marked events, not editor cuts.**

* Three 10-minute slices, spread early / middle / late (a stream drifts; one
  slice hides that).
* Every event marked, **including the dull ones** — "walking, nothing" is a
  claim the index makes and therefore a claim we have to check.
* Marked **blind**, before any model output for those slices is seen.
  `benchmark/mark_truth.py` already enforces that protocol.

**Recall is the number that matters most under the v1 failure order**, and it
is still unmeasured. Everything measured so far is about lying.

**The cheapest truth is the creator's own footage.** Hand-marking a stranger's
stream is 40 minutes of tedium; marking a recording you were present for is
fast, and it is also the actual target domain rather than a proxy.

**Both output shapes get scored** against the same marks: the summary-per-90s-
tile index (`flow-vod-a.jsonl`) and the event-list shape.

| shape | lies | events found |
|---|---|---|
| summary per 90s tile | ? | ? |
| span + ranked bullets | ? | ? |

**A model judges the match**, because "caught a fish" and "she spears a fish
while chatting" are the same event and no keyword rule should be trusted to
say so. Each mark is compared against the index entries overlapping its time
and ruled match / missed; each index bullet with no mark near it is a
candidate lie.

**The judge is audited.** ~30 random rulings checked by hand, and the judge's
own error rate published beside every number it produces. A judge that shares
the indexer's blind spots will agree with its hallucinations, and the audit is
the only thing that catches that.

**No thresholds are being invented in advance.** Measure the real
hallucination and miss rates first, then set the ship bar.

## MVP

The whole loop, with quality measured inside it:

```
install → configure models → probe capabilities → index a long VOD
   → ranked bookmarks with bullets → export markers → cut a real video
   → cue second pass → report
```

The MVP exists to answer whether the idea is worth pursuing at all. Its
acceptance test is not a metric: it is **one video actually edited from the
markers, without rewatching the recording to find the moments.**

The risk in building the full loop first is that the index could turn out to
lie or miss badly, in which case none of the surrounding app mattered. The
mitigation is sequencing, not scope: hand-marking is human time and does not
block the build, so the marks and the quality number land *during* the build
rather than after it.

## Where this stands (2026-08-13)

The harness exists and has been run end to end on real footage. Three arms
were indexed over the same three marked slices of the vod-a VOD (30
minutes, tiles 13-19 / 70-76 / 123-129), against Qwen3.6-27B BF16 served TP=4:

| index | claims | contradicted | supported | unverifiable |
|---|---|---|---|---|
| event list + context header | 82 | 2 (2.4%) | 77 | 3 |
| event list, ungrounded | 73 | 1 (1.4%) | 70 | 2 |
| old summary-per-tile | 21 | 0 | 21 | 0 |

Read carefully: the old shape is not the most honest, it is the least
talkative — 21 claims where the new shape makes 82 about the same half hour.
The comparison that matters is not the rate but what survives inspection.

**The new shape earns its cost.** A stretch that was *"gets electrocuted by a
jellyfish plant and subsequently drowns"* becomes three events at 1712, 1759
and 1776. That is the difference between "somewhere in this 90 seconds" and a
time an editor can jump to.

**No fabrication has been confirmed on anything the transcript can check.**
Every contradiction flagged in the first passes turned out to be the judge's
fault, including one this project briefly believed was a genuine catch.

**The harness found three of its own defects by being run**, each of which
inflated the apparent lie rate — the direction that would have had us fixing
an indexer that was fine:

1. reading absence of human marks as evidence of absence;
2. writing a verdict before its reasoning, which then stood even when the
   reasoning pointed the other way;
3. judging a bullet against its own few seconds of speech, so a sentence
   finishing one clause later read as a contradiction.

**Vision earns its place — measured against a noise floor** (2026-08-13). The
same three slices were indexed with frames off, and a second time with frames
on, to price the vision layer against run-to-run variance:

| arm | events | mean score | events unmatched vs run 1 |
|---|---|---|---|
| frames on (run 1) | 65 | 3.48 | — |
| frames **off** | 60 | 3.14 | **21/65 (32%)** |
| frames on (run 2, control) | 67 | 3.38 | **5/65 (8%)** |

Two identical runs disagree on 8% of events; turning vision off moves 32% —
four times the noise floor. Frames buy screen-only facts the transcript cannot
give ("respawns in the bio dehydration facility, confirming the death";
"interacts with a Fabricator menu, selecting water"), and also produced the one
disputed death claim. Which arm is more *correct* is still unmeasured — that
needs marks.

An earlier read of this same data — counting speech verbs against visual words
and concluding vision was dead weight — was wrong, and wrong in a way worth
remembering: the model narrates what it sees in speech-shaped language
("Streamer is at a Fabricator station" is a picture, not a quote). Only the
ablation with a control settled it.

**The open suspicion is invented deaths.** Two of three surviving
contradictions are the index inferring a death from panic noises — "oh my god
i'm gonna die" is fear, not a death. Notably the blind arm did not make that
claim and the seeing arm did, while the seeing arm alone caught the *real*
death via the respawn screen. Hand-marks settle this; nothing else can.

**Frames are undersampled.** Three frames per 90-second tile is one image per
30 seconds of video. That is the cheapest untried lever on the vision arm.

**Recall was unmeasured when this was written (2026-08); since then it has been measured on one 10-minute slice, see README.md and `benchmark/results/recall-slice1.json`.** The original note: Nothing above says anything about events the
index stayed silent on — which under the v1 failure order is now the *worst*
failure, not the second.

**The index-to-timeline path is wired and exercised** (2026-08-13):
`podmetrix/mapper.py` + `podmetrix/export/`, 190 tests passing, marker files
generated from the real vod-a index and validated as parseable FCPXML
(65 markers) and Premiere CSV. Premiere's Description column now carries the
bookmark's context instead of shipping empty, and span markers carry a real
duration.

**No index has been used to cut a real video yet.** Until that happens the
product is unvalidated regardless of what the numbers say.

## What this demotes

* **Chasing more raw+edit YouTube pairs.** That was to strengthen a ranking
  claim. Ranking is the forgiving axis, and the machinery is now a post-MVP
  feature instead of a measurement.
* **Re-deriving the sydeon truth set.** It was blocking a precision number on
  the taste metric. Not on the critical path any more.
* **The 30-minute review budget as a headline.** "Watch 30 minutes instead of
  four hours" describes the value; the specification is that you stop
  *analysing* the recording.
* **Benchmarking on strangers' streams.** A proxy domain with expensive truth,
  kept only for the numbers already banked. The creator's own recordings are
  the cheaper and more relevant test set.
