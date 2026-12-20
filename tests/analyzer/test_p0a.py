"""P0a benchmark logic tests: metrics, gate, baseline, and the chunked path."""

import json
import sys
import types

import pytest

from benchmark.baseline import baseline_picks_for, build_baseline_prompt
from benchmark.metrics import (
    apply_harness_guard,
    f1,
    gate_verdict,
    pooled_precision,
    pooled_recall,
    precision,
    recall,
    relative_lift,
    valid_picks,
)
from podmetrix.analyzer.highlights import (
    WINDOW_CHARS,
    _window_chunks,
    build_ranking_prompt,
    build_window_prompt,
    parse_highlights,
    pick_highlights_windowed,
    should_chunk,
    transcript_chars,
)
from podmetrix.analyzer.progress import Cancelled, Reporter
from podmetrix.analyzer.transcript import TranscriptCue
from podmetrix.backends.mock import MockBackend


def _cues(texts: list[str], start: float = 0.0, step: float = 10.0) -> list[TranscriptCue]:
    cues = []
    t = start
    for text in texts:
        cues.append(TranscriptCue(start=t, end=t + step / 2, text=text))
        t += step
    return cues


def _summary() -> list[dict]:
    # human marks follow the product's own 30-180s highlight rule
    return [
        {"start": 0.0, "end": 40.0},
        {"start": 400.0, "end": 450.0},
    ]


# --- chunked pass ---------------------------------------------------------


def test_should_chunk_small_stays_single():
    cues = _cues(["a" * 100] * 3)
    assert not should_chunk(cues)
    assert transcript_chars(cues) < 60_000


def test_should_chunk_long_goes_windowed():
    cues = _cues(["a" * 5_000] * 20)  # ~100k chars
    assert should_chunk(cues)


def test_window_prompt_says_candidates():
    prompt = build_window_prompt(
        _cues(["hello"]), 120.0, "test", window_total=3
    )
    assert "candidates" in prompt
    assert "1/3" in prompt


def test_ranking_prompt_embeds_candidates_not_transcript():
    cues = _cues(["x" * 500] * 200)
    prompt = build_ranking_prompt(
        [{"start": 1, "end": 40, "title": "a", "reason": "r"}],
        3000.0,
        "long",
    )
    assert "1-40" in prompt
    assert "x" * 500 not in prompt  # full transcript never re-embedded


def test_pick_windowed_two_pass_reply():
    # oversized cues -> N windows -> N window replies + 1 rank reply
    long_cues = _cues(["seg" * 800] * 60)
    assert should_chunk(long_cues)
    n_windows = len(_window_chunks(long_cues))

    window_reply = json.dumps(
        {"candidates": [{"start": 5, "end": 35, "title": "win", "reason": "w"}]}
    )
    rank_reply = json.dumps(
        {
            "video_title": "T",
            "game": "G",
            "description": "D",
            "chapters": [{"t": 0, "label": "s"}],
            "highlights": [
                {"start": 5.0, "end": 35.0, "title": "win", "reason": "w"}
            ],
            "short": {"start": 5, "end": 25, "title": "s"},
            "thumbnail_prompt": "p",
        }
    )
    backend = MockBackend(replies=[window_reply] * n_windows + [rank_reply])
    out = pick_highlights_windowed(long_cues, backend, 600.0, "long")
    assert out["_chunked"] is True
    assert len(out["highlights"]) == 1
    assert len(out["_candidates"]) == n_windows


def test_windows_stay_under_window_chars():
    long_cues = _cues(["seg" * 800] * 60)
    windows = _window_chunks(long_cues)
    assert len(windows) > 1
    for w in windows:
        assert transcript_chars(w) <= WINDOW_CHARS


def test_windowed_pass_reports_progress_per_window():
    long_cues = _cues(["seg" * 800] * 60)
    n_windows = len(_window_chunks(long_cues))
    seen: list[tuple[str, float]] = []
    report = Reporter(on_progress=lambda p, f: seen.append((p, f)))

    win = json.dumps(
        {"candidates": [{"start": 1, "end": 40, "title": "c", "reason": "r"}]}
    )
    rank = json.dumps({"highlights": [{"start": 1, "end": 40, "title": "a", "reason": "r"}]})
    backend = MockBackend(replies=[win] * n_windows + [rank])
    pick_highlights_windowed(long_cues, backend, 600.0, "long", report=report)

    # one tick before each window, then a 0.95 tick, then 1.0 after ranking
    assert len(seen) == n_windows + 2
    assert all(phase == "score" for phase, _ in seen)
    assert [f for _, f in seen] == sorted(f for _, f in seen)
    assert seen[-1][1] == 1.0


def test_windowed_pass_cancels_between_windows():
    long_cues = _cues(["seg" * 800] * 60)
    report = Reporter(is_cancelled=lambda: True)
    backend = MockBackend(replies=[json.dumps({"candidates": []})] * 10)
    with pytest.raises(Cancelled):
        pick_highlights_windowed(long_cues, backend, 600.0, "long", report=report)
    assert backend._j == 0  # cancelled before spending a single model call


def test_rank_highlights_must_be_supported_by_candidates():
    """Rank-pass highlights with no candidate overlap are hallucinations.

    The ranking prompt only ever saw the candidate shortlist, so a final
    highlight that overlaps no candidate has no transcript support and must
    be dropped (architect loop 1, MAJOR). Bounds + 30-180s are enforced too.
    """
    long_cues = _cues(["seg" * 800] * 60)
    n_windows = len(_window_chunks(long_cues))
    win = json.dumps({"candidates": [{"start": 100.0, "end": 150.0, "title": "c",
                                       "reason": "moment"}]})
    rank = json.dumps(
        {
            "video_title": "T",
            "highlights": [
                {"start": 100.0, "end": 150.0, "title": "supported"},  # kept
                {"start": 9000.0, "end": 9050.0, "title": "hallucinated"},  # dropped
                {"start": 10.0, "end": 20.0, "title": "too_short"},  # dropped
            ],
        }
    )
    backend = MockBackend(replies=[win] * n_windows + [rank])
    out = pick_highlights_windowed(long_cues, backend, 10000.0, "long")
    assert [h["title"] for h in out["highlights"]] == ["supported"]


def test_pick_windowed_retries_rank():
    long_cues = _cues(["seg" * 800] * 60)
    n_windows = len(_window_chunks(long_cues))
    rank_ok = json.dumps(
        {
            "video_title": "T",
            "game": None,
            "description": "D",
            "chapters": [],
            "highlights": [{"start": 5, "end": 35, "title": "a", "reason": "r"}],
            "short": None,
            "thumbnail_prompt": "p",
        }
    )
    win_ok = json.dumps(
        {"candidates": [{"start": 5, "end": 35, "title": "c", "reason": "r"}]}
    )
    backend = MockBackend(replies=[win_ok] * n_windows + ["junk", rank_ok])
    _ = pick_highlights_windowed(long_cues, backend, 300.0, "long")
    assert backend._j == n_windows + 2  # windows + 1 junk retry + good rank


def test_windowed_zero_candidates_refuses_rank():
    """All windows empty -> rank would be pure hallucination -> refuse."""
    long_cues = _cues(["seg" * 800] * 60)
    n_windows = len(_window_chunks(long_cues))
    win = json.dumps({"candidates": []})
    backend = MockBackend(replies=[win] * n_windows)
    with pytest.raises(RuntimeError, match="zero candidates"):
        pick_highlights_windowed(long_cues, backend, 600.0, "long")


# --- baseline & metrics ----------------------------------------------------


def test_baseline_prompt_has_transcript_and_shape():
    cues = _cues(["hello world"])
    prompt = build_baseline_prompt(cues, 100.0, "vid")
    assert "hello world" in prompt
    assert "highlights" in prompt
    # parses through the same engine parser
    parsed = parse_highlights(
        '{"video_title":"a","highlights":[{"start":1,"end":30,'
        '"title":"x","reason":"r"}],"chapters":[]}'
    )
    assert parsed["highlights"][0]["start"] == 1


def test_precision_recall_matching():
    picks = [
        {"start": 0.0, "end": 40.0},     # hit mark 0
        {"start": 900.0, "end": 950.0},  # miss
    ]
    human = _summary()
    assert precision(picks, human) == 0.5
    assert recall(picks, human) == 0.5
    assert f1(picks, human) == 0.5


def test_matching_uses_overlap_ratio_and_min_duration():
    # a pick fully inside a human mark covers 100% of itself -> hit
    picks = [{"start": 5.0, "end": 50.0}]
    human = [{"start": 0.0, "end": 60.0}]
    assert precision(picks, human) == 1.0
    # a pick that only grazes the mark covers 0.1 of itself -> miss
    picks2 = [{"start": 25.0, "end": 75.0}]
    human2 = [{"start": 65.0, "end": 70.0}]
    assert precision(picks2, human2) == 0.0
    # sub-30s picks can never match — models must not game precision
    # with instant clips (architect loop 1, CRITICAL-2)
    short = [{"start": 2.0, "end": 8.0}]
    human3 = [{"start": 0.0, "end": 40.0}]
    assert precision(short, human3) == 0.0
    assert recall(short, human3) == 0.0


def test_precision_empty_picks():
    assert precision([], _summary()) == 0.0
    assert recall([], _summary()) == 0.0


def test_relative_lift_and_gate():
    assert relative_lift(0.75, 0.5) == 0.5
    assert gate_verdict(0.75, 0.5, 0.3)["pass"] is True
    v = gate_verdict(0.5, 0.4, 0.2)
    assert v["pass"] is False
    assert any("precision" in f for f in v["failures"])
    v2 = gate_verdict(0.7, 0.7, 0.3)
    assert v2["pass"] is False
    assert any("lift" in f for f in v2["failures"])


def test_gate_zero_base_is_degraded_and_fails():
    # zero baseline precision = harness failure, not an infinite lift win
    # (architect loop 1: inf-lift would rubber-stamp a dead baseline)
    v = gate_verdict(0.75, 0.0, 0.2)
    assert v["checks"]["lift"] is None
    assert v["checks"].get("baseline_degraded") is True
    assert v["pass"] is False
    assert any("baseline" in f for f in v["failures"])


def test_pooling_does_not_match_across_videos():
    # same seconds, different videos: a pick in A must not score off B's mark
    a = ([{"start": 100.0, "end": 160.0}], [])
    b = ([], [{"start": 100.0, "end": 160.0}])
    assert pooled_precision([a, b]) == 0.0
    assert pooled_recall([a, b]) == 0.0
    # concatenating first is what would have inflated it
    assert precision(a[0] + b[0], a[1] + b[1]) == 1.0


def test_pooled_precision_weights_by_pick_count():
    good = ([{"start": 0.0, "end": 40.0}], [{"start": 0.0, "end": 40.0}])
    bad = ([{"start": 900.0, "end": 950.0}] * 3, [{"start": 0.0, "end": 40.0}])
    assert pooled_precision([good, bad]) == 0.25  # 1 hit / 4 picks


# --- runner wiring ---------------------------------------------------------


def test_runner_preflight_rejects_no_long_video(monkeypatch):
    """The A9 long-video case is a gate input, not a wish (loop 1, L1-6)."""
    from benchmark import run_benchmark as rb

    monkeypatch.setattr(rb, "media_duration", lambda path: 1800.0)
    with pytest.raises(RuntimeError, match="2h"):
        rb.preflight(
            [{"file": f"v{i}.mp4", "human_picks": []} for i in range(6)]
        )


def test_runner_preflight_rejects_bad_count():
    from benchmark import run_benchmark as rb

    with pytest.raises(RuntimeError, match="5-8"):
        rb.preflight([{"file": "a.mp4", "human_picks": []}])


def test_runner_main_produces_a_verdict(tmp_path, monkeypatch):
    from benchmark import run_benchmark as rb

    cues = _cues(["a moment worth clipping"] * 3, step=200.0)  # 500s of video
    monkeypatch.setattr(rb, "cues_for", lambda video: cues)

    picks = json.dumps(
        {
            "video_title": "T",
            "highlights": [{"start": 0.0, "end": 60.0, "title": "a", "reason": "r"}],
            "chapters": [],
        }
    )
    monkeypatch.setattr(rb, "LocalBackend", lambda *a, **k: MockBackend(replies=[picks] * 4))

    truth = tmp_path / "truth.json"
    truth.write_text(
        json.dumps(
            {
                "videos": [
                    {"file": "v1.mp4", "human_picks": [{"start": 0.0, "end": 60.0}]},
                    {"file": "v2.mp4", "human_picks": [{"start": 0.0, "end": 60.0}]},
                ]
            }
        )
    )
    out = tmp_path / "result.json"
    code = rb.main(
        [
            "--ground-truth", str(truth),
            "--base-url", "http://stub/v1",
            "--model", "stub",
            "--output", str(out),
            "--skip-preflight",
        ]
    )
    result = json.loads(out.read_text())
    assert code in (0, 1)
    assert len(result["per_video"]) == 2
    assert result["checks"]["pooled_cur_precision"] == 1.0
    assert result["gate"] is verdict_of(result)


def verdict_of(result: dict) -> bool:
    """Gate restated from the written numbers — catches a mislabelled verdict."""
    checks = result["checks"]
    lift = checks.get("lift")
    if lift is None:
        return False  # baseline degraded — never a pass
    if checks["videos_failed"] or checks["videos_scored"] < 5:
        return False  # incomplete run — never a pass
    return checks["precision"] >= checks["precision_threshold"] and (
        lift >= checks["lift_threshold"]
    )


# --- B1: baseline cardinality ---------------------------------------------


def _highlight_reply(n: int, first: float = 0.0, gap: float = 200.0) -> str:
    return json.dumps(
        {
            "video_title": "T",
            "highlights": [
                {"start": first + i * gap, "end": first + i * gap + 60.0,
                 "title": f"h{i}", "reason": "r"}
                for i in range(n)
            ],
            "chapters": [],
        }
    )


def test_baseline_short_transcript_is_one_naive_call():
    cues = _cues(["a moment"] * 5)
    backend = MockBackend(replies=[_highlight_reply(4)])
    picks = baseline_picks_for(cues, backend, 600.0, "v")
    assert backend._j == 1
    assert len(picks) == 4
    assert picks[0]["start"] == 0.0 and picks[0]["end"] == 60.0


def test_baseline_long_transcript_shortlists_back_to_engine_cardinality():
    """A windowed baseline must not out-pick the engine (review B1).

    3-6 highlights PER window means several times the engine's pick count on
    a long video, and precision is matches/picks with each human mark usable
    once — so extra picks alone would manufacture the >=20% lift. The union
    is cut back by one more naive call.
    """
    long_cues = _cues(["seg" * 800] * 60)
    n_windows = len(_window_chunks(long_cues))
    assert n_windows > 1
    backend = MockBackend(
        replies=[_highlight_reply(6)] * n_windows + [_highlight_reply(4)]
    )
    picks = baseline_picks_for(long_cues, backend, 6000.0, "long")
    assert backend._j == n_windows + 1  # windows + one naive shortlist call
    assert len(picks) == 4  # not 6 * n_windows


def test_baseline_uses_the_same_budget_threshold_as_the_engine():
    """Same-budget invariant (L1-1) tied to `should_chunk`, not a literal."""
    short = _cues(["x" * 100] * 5)
    long = _cues(["seg" * 800] * 60)
    assert not should_chunk(short) and should_chunk(long)
    b1 = MockBackend(replies=[_highlight_reply(3)])
    baseline_picks_for(short, b1, 600.0, "v")
    assert b1._j == 1
    b2 = MockBackend(
        replies=[_highlight_reply(3)] * len(_window_chunks(long)) + [_highlight_reply(3)]
    )
    baseline_picks_for(long, b2, 6000.0, "v")
    assert b2._j == len(_window_chunks(long)) + 1


def test_baseline_embeds_criteria_verbatim():
    """Both sides answer the same brief, else the lift is the brief (L1-7)."""
    prompt = build_baseline_prompt(_cues(["hi"]), 100.0, "v", "funny fails only")
    assert "funny fails only" in prompt


def test_baseline_drops_garbled_rows_instead_of_raising():
    backend = MockBackend(
        replies=[json.dumps({"highlights": [{"start": None, "end": 30},
                                            {"start": "x"},
                                            {"start": 10, "end": 70}]})]
    )
    picks = baseline_picks_for(_cues(["a"]), backend, 600.0, "v")
    assert picks == [{"start": 10.0, "end": 70.0, "title": ""}]


# --- B2: symmetric mechanical filter ---------------------------------------


def test_valid_picks_enforces_the_rules_both_prompts_were_given():
    picks = [
        {"start": 0.0, "end": 60.0},      # keep
        {"start": 10.0, "end": 20.0},     # too short
        {"start": 0.0, "end": 400.0},     # too long
        {"start": 500.0, "end": 560.0},   # past the end
        {"start": -5.0, "end": 40.0},     # before the start
        {"start": None, "end": 40.0},     # garbled
    ]
    assert valid_picks(picks, 300.0) == [{"start": 0.0, "end": 60.0}]


def test_valid_picks_caps_pick_count():
    picks = [{"start": i * 200.0, "end": i * 200.0 + 60.0} for i in range(9)]
    assert len(valid_picks(picks, 5000.0)) == 6


def test_runner_filters_engine_and_baseline_identically():
    """Engine output was cleaned by `_validate_highlights`; baseline output
    was not — scoring one against the other credits the engine with a filter
    (review B2). `run` puts both through `valid_picks`."""
    from benchmark import run_benchmark as rb

    cues = _cues(["a moment worth clipping"] * 5, step=200.0)  # 900s of video
    dirty = json.dumps(
        {
            "highlights": [
                {"start": 0.0, "end": 60.0, "title": "good"},
                {"start": 1.0, "end": 5.0, "title": "instant"},      # <30s
                {"start": 9000.0, "end": 9060.0, "title": "beyond"},  # out of range
            ],
            "chapters": [],
        }
    )
    backend = MockBackend(replies=[dirty, dirty])
    cur, base, meta = rb.run(cues, "v", backend)
    assert cur == base == [{"start": 0.0, "end": 60.0}]
    assert meta["cur_raw"] == meta["base_raw"] == 3
    assert meta["cur_dropped"] == meta["base_dropped"] == 2


# --- B3: pinned sampling ---------------------------------------------------


class _CapturingClient:
    def __init__(self):
        self.payload: dict = {}

    def post(self, url, json=None, headers=None):
        self.payload = json or {}
        return self

    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": '{"highlights": []}'}}]}


def test_local_backend_pins_sampling_when_asked():
    """At the server default temperature a 20% lift gate measures noise."""
    from podmetrix.backends.local import LocalBackend

    client = _CapturingClient()
    LocalBackend("http://x/v1", "m", client=client, temperature=0.0, seed=7).chat_text("p")
    assert client.payload["temperature"] == 0.0
    assert client.payload["seed"] == 7


def test_local_backend_leaves_sampling_alone_by_default():
    """The product path must keep the server's own defaults."""
    from podmetrix.backends.local import LocalBackend

    client = _CapturingClient()
    LocalBackend("http://x/v1", "m", client=client).chat_text("p")
    assert "temperature" not in client.payload
    assert "seed" not in client.payload


def test_runner_records_sampling_and_provenance(tmp_path, monkeypatch):
    from benchmark import run_benchmark as rb

    seen = {}

    def fake_backend(base_url, model, api_key, temperature=None, seed=None, extra_body=None):
        seen.update(temperature=temperature, seed=seed)
        return MockBackend(replies=[_highlight_reply(1)] * 2)

    monkeypatch.setattr(rb, "cues_for", lambda video: _cues(["a"] * 3))
    monkeypatch.setattr(rb, "LocalBackend", fake_backend)
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"videos": [{"file": "v1.mp4", "human_picks": []}]}))
    out = tmp_path / "result.json"
    rb.main(["--ground-truth", str(truth), "--base-url", "http://stub/v1",
             "--model", "stub", "--output", str(out), "--skip-preflight"])
    assert seen == {"temperature": 0.0, "seed": 0}
    run = json.loads(out.read_text())["run"]
    assert run["model"] == "stub"
    assert run["temperature"] == 0.0
    assert run["preflight_skipped"] is True


# --- partial-set gate ------------------------------------------------------


def test_harness_guard_fails_a_partial_set():
    passing = gate_verdict(0.9, 0.5, 0.5)
    assert passing["pass"] is True
    assert apply_harness_guard(passing, videos_scored=6, videos_failed=0)["pass"] is True
    partial = apply_harness_guard(passing, videos_scored=3, videos_failed=3)
    assert partial["pass"] is False
    assert any("failed" in f for f in partial["failures"])
    assert any("only 3" in f for f in partial["failures"])
    assert passing["pass"] is True  # guard does not mutate its input


def test_runner_failed_video_is_recorded_and_never_a_pass(tmp_path, monkeypatch):
    """A verdict over the videos that survived is not the gate (review)."""
    from benchmark import run_benchmark as rb

    def flaky(video):
        if video.endswith("v2.mp4"):
            raise RuntimeError("transcription produced no cues")
        return _cues(["a moment worth clipping"] * 3)

    monkeypatch.setattr(rb, "cues_for", flaky)
    engine = _highlight_reply(1)
    monkeypatch.setattr(
        rb, "LocalBackend", lambda *a, **k: MockBackend(replies=[engine] * 2)
    )
    truth = tmp_path / "truth.json"
    truth.write_text(
        json.dumps(
            {
                "videos": [
                    {"file": "v1.mp4", "human_picks": [{"start": 0.0, "end": 60.0}]},
                    {"file": "v2.mp4", "human_picks": [{"start": 0.0, "end": 60.0}]},
                ]
            }
        )
    )
    out = tmp_path / "result.json"
    code = rb.main(["--ground-truth", str(truth), "--base-url", "http://stub/v1",
                    "--model", "stub", "--output", str(out), "--skip-preflight"])
    result = json.loads(out.read_text())
    assert code == 2  # harness error, not a verdict
    assert result["gate"] is False
    assert result["failures"][0]["video"] == "v2"
    assert result["checks"]["videos_failed"] == 1
    assert result["gate"] is verdict_of(result)

def test_unparseable_error_carries_the_last_reply():
    """A failure after minutes of model time must say what came back."""
    from podmetrix.analyzer.highlights import _chat_json

    backend = MockBackend(replies=["<think>reasoning that never ends"] * 3)
    with pytest.raises(RuntimeError, match="reasoning that never ends"):
        _chat_json(backend, "prompt")


def test_local_backend_forwards_extra_body():
    """Reasoning models narrate into `content` unless told not to."""
    from podmetrix.backends.local import LocalBackend

    client = _CapturingClient()
    LocalBackend(
        "http://x/v1", "m", client=client,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    ).chat_text("p")
    assert client.payload["chat_template_kwargs"] == {"enable_thinking": False}


def test_runner_disables_thinking_by_default(tmp_path, monkeypatch):
    from benchmark import run_benchmark as rb

    seen = {}

    def fake_backend(base_url, model, api_key, temperature=None, seed=None, extra_body=None):
        seen["extra_body"] = extra_body
        return MockBackend(replies=[_highlight_reply(1)] * 2)

    monkeypatch.setattr(rb, "cues_for", lambda video: _cues(["a"] * 3, step=200.0))
    monkeypatch.setattr(rb, "LocalBackend", fake_backend)
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"videos": [{"file": "v1.mp4", "human_picks": []}]}))
    rb.main(["--ground-truth", str(truth), "--base-url", "http://stub/v1",
             "--model", "stub", "--output", str(tmp_path / "r.json"), "--skip-preflight"])
    assert seen["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


# --- C1: a window the model never answered is not an empty window ---------


def test_schema_violating_window_is_retried_then_counted_failed():
    """`{}` parses but answers nothing — retry it, then record the loss.

    A live 30-min run had 2 of 4 windows come back `{}`; the old code coerced
    them to zero candidates and ranked a shortlist built from one window,
    reporting a clean result (review C1).
    """
    long_cues = _cues(["seg" * 800] * 60)
    n_windows = len(_window_chunks(long_cues))
    win = json.dumps({"candidates": [{"start": 1, "end": 40, "title": "c", "reason": "r"}]})
    rank = json.dumps({"highlights": [{"start": 1, "end": 40, "title": "a", "reason": "r"}]})
    # first window: three `{}` in a row = one failed window; rest answer
    backend = MockBackend(replies=["{}"] * 3 + [win] * (n_windows - 1) + [rank])
    out = pick_highlights_windowed(long_cues, backend, 600.0, "long")

    assert out["_windows"] == n_windows
    assert out["_windows_failed"] == 1
    assert len(out["_candidates"]) == n_windows - 1


def test_window_recovers_on_retry_and_is_not_counted_failed():
    long_cues = _cues(["seg" * 800] * 60)
    n_windows = len(_window_chunks(long_cues))
    win = json.dumps({"candidates": [{"start": 1, "end": 40, "title": "c", "reason": "r"}]})
    rank = json.dumps({"highlights": [{"start": 1, "end": 40, "title": "a", "reason": "r"}]})
    backend = MockBackend(replies=["{}", win] + [win] * (n_windows - 1) + [rank])
    out = pick_highlights_windowed(long_cues, backend, 600.0, "long")

    assert out["_windows_failed"] == 0
    assert len(out["_candidates"]) == n_windows


def test_explicit_empty_candidates_is_an_answer_not_a_failure():
    """The model can say "nothing here" — that must not count as failed."""
    long_cues = _cues(["seg" * 800] * 60)
    n_windows = len(_window_chunks(long_cues))
    empty = json.dumps({"candidates": []})
    win = json.dumps({"candidates": [{"start": 1, "end": 40, "title": "c", "reason": "r"}]})
    rank = json.dumps({"highlights": [{"start": 1, "end": 40, "title": "a", "reason": "r"}]})
    backend = MockBackend(replies=[empty] + [win] * (n_windows - 1) + [rank])
    out = pick_highlights_windowed(long_cues, backend, 600.0, "long")

    assert out["_windows_failed"] == 0
    assert len(out["_candidates"]) == n_windows - 1


def test_all_windows_failing_raises_and_says_how_many():
    long_cues = _cues(["seg" * 800] * 60)
    backend = MockBackend(replies=["{}"] * 200)
    with pytest.raises(RuntimeError, match="windows failed the schema"):
        pick_highlights_windowed(long_cues, backend, 600.0, "long")


def test_baseline_retries_a_shapeless_reply_like_the_engine():
    """Equal chances on both sides, or the retry itself becomes the lift."""
    cues = _cues(["a"] * 3, step=200.0)
    reply = json.dumps({"highlights": [{"start": 10.0, "end": 60.0, "title": "t"}]})
    backend = MockBackend(replies=["{}", "{}", reply])
    picks = baseline_picks_for(cues, backend, 600.0, "v")
    assert [p["start"] for p in picks] == [10.0]


def test_baseline_whole_video_failure_raises_instead_of_scoring_zero():
    """A silent baseline would read as the engine winning by default."""
    cues = _cues(["a"] * 3, step=200.0)
    backend = MockBackend(replies=["{}"] * 3)
    with pytest.raises(RuntimeError):
        baseline_picks_for(cues, backend, 600.0, "v")


def test_runner_row_carries_window_failure_counts(tmp_path, monkeypatch):
    from benchmark import run_benchmark as rb

    long_cues = _cues(["seg" * 800] * 60)
    n_windows = len(_window_chunks(long_cues))
    win = json.dumps({"candidates": [{"start": 100, "end": 150, "title": "c", "reason": "r"}]})
    rank = json.dumps({"highlights": [{"start": 100, "end": 150, "title": "a", "reason": "r"}]})
    base = json.dumps({"highlights": [{"start": 100, "end": 150, "title": "b"}]})
    n_base_windows = len(_window_chunks(long_cues, WINDOW_CHARS))
    backend = MockBackend(
        replies=["{}"] * 3 + [win] * (n_windows - 1) + [rank]
        + [base] * n_base_windows + [base]
    )
    _cur, _b, meta = rb.run(long_cues, "v", backend)
    assert meta["windows"] == n_windows
    assert meta["windows_failed"] == 1


# --- C2: ASR hallucination loops ------------------------------------------


def test_drop_repeat_loops_cuts_the_silence_phrase():
    """133 of 215 cues on a real capture were one repeated stock phrase."""
    from podmetrix.analyzer.transcript import drop_repeat_loops

    cues = _cues(["real speech"] + ["Terima kasih kerana menonton."] * 20 + ["more"])
    out = drop_repeat_loops(cues)
    assert [c.text for c in out] == ["real speech", "more"]


def test_drop_repeat_loops_keeps_short_honest_repeats():
    """"Okay." three times in a row is speech, not a loop."""
    from podmetrix.analyzer.transcript import drop_repeat_loops

    cues = _cues(["Okay.", "Okay.", "Okay.", "next"])
    assert len(drop_repeat_loops(cues)) == 4


def test_drop_repeat_loops_only_merges_consecutive_cues():
    from podmetrix.analyzer.transcript import drop_repeat_loops

    cues = _cues(["hm", "a", "hm", "b", "hm", "c", "hm", "d"])
    assert len(drop_repeat_loops(cues)) == 8


def test_transcribe_enables_vad_and_filters_loops(monkeypatch):
    """VAD on by default: gameplay is mostly silence, that's the normal case."""
    import podmetrix.analyzer.transcript as tr

    seen = {}

    class _Seg:
        def __init__(self, start, end, text):
            self.start, self.end, self.text = start, end, text

    class _FakeWhisper:
        def __init__(self, *a, **kw):
            pass

        def transcribe(self, path, **kw):
            seen.update(kw)
            segs = [_Seg(0, 1, "hello")] + [_Seg(i, i + 1, "loop") for i in range(2, 12)]
            return segs, None

    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=_FakeWhisper)
    )
    cues = tr.transcribe("v.mp4")
    assert seen["vad_filter"] is True
    assert seen["condition_on_previous_text"] is False
    assert [c.text for c in cues] == ["hello"]


def test_transcript_cache_key_changes_with_the_recipe():
    """Old caches were written without VAD — reusing them re-imports the loops."""
    from benchmark.run_benchmark import TRANSCRIPT_VERSION

    assert TRANSCRIPT_VERSION >= 2


def test_runner_scores_against_media_duration_not_the_last_cue(tmp_path, monkeypatch):
    """VAD trims the silent tail, so the last cue is not the video's end."""
    from benchmark import run_benchmark as rb

    seen = {}

    def fake_run(cues, name, backend, criteria="", duration=None):
        seen["duration"] = duration
        return [], [], {"chunked": False, "duration": duration or 0.0, "cur_raw": 0,
                        "base_raw": 0, "cur_dropped": 0, "base_dropped": 0,
                        "windows": 0, "windows_failed": 0}

    monkeypatch.setattr(rb, "cues_for", lambda video: _cues(["a"] * 3, step=100.0))
    monkeypatch.setattr(rb, "media_duration", lambda video: 1779.0)
    monkeypatch.setattr(rb, "run", fake_run)
    monkeypatch.setattr(rb, "LocalBackend", lambda *a, **kw: MockBackend())
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"videos": [{"file": "v1.mp4", "human_picks": []}]}))
    rb.main(["--ground-truth", str(truth), "--base-url", "http://stub/v1",
             "--model", "stub", "--output", str(tmp_path / "r.json"), "--skip-preflight"])
    assert seen["duration"] == 1779.0


def test_run_falls_back_to_last_cue_without_ffprobe():
    from benchmark import run_benchmark as rb

    cues = _cues(["a"] * 3, step=200.0)
    reply = json.dumps({"highlights": [{"start": 10.0, "end": 60.0, "title": "t"}]})
    backend = MockBackend(replies=[reply, reply])
    _cur, _base, meta = rb.run(cues, "v", backend, duration=None)
    assert meta["duration"] == cues[-1].end


def test_pipeline_scores_against_media_duration(monkeypatch):
    """Product path, not just the benchmark: VAD moved the last cue inward."""
    import podmetrix.analyzer.pipeline as pl

    seen = {}

    def fake_pick(cues, backend, duration, name, criteria=""):
        seen["duration"] = duration
        return {"highlights": [{"start": 10, "end": 60, "title": "t", "reason": "r"}]}

    monkeypatch.setattr(pl, "media_duration", lambda path: 1779.0)
    monkeypatch.setattr(pl, "pick_highlights", fake_pick)
    pl.analyze_transcript("v.mp4", MockBackend(), cues=_cues(["a"] * 3, step=100.0))
    assert seen["duration"] == 1779.0


def test_pipeline_falls_back_when_ffprobe_is_missing(monkeypatch):
    import podmetrix.analyzer.pipeline as pl

    seen = {}

    def fake_pick(cues, backend, duration, name, criteria=""):
        seen["duration"] = duration
        return {"highlights": []}

    monkeypatch.setattr(pl, "media_duration", lambda path: None)
    monkeypatch.setattr(pl, "pick_highlights", fake_pick)
    cues = _cues(["a"] * 3, step=100.0)
    pl.analyze_transcript("v.mp4", MockBackend(), cues=cues)
    assert seen["duration"] == cues[-1].end


def test_media_duration_returns_none_without_ffprobe(monkeypatch):
    from podmetrix.analyzer import media

    def boom(*a, **kw):
        raise FileNotFoundError("ffprobe")

    monkeypatch.setattr(media.subprocess, "run", boom)
    assert media.media_duration("v.mp4") is None
