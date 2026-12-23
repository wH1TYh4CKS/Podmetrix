"""Event-index output shape and the grounding header (no model, no GPU)."""
import json

from benchmark.event_index import MAX_EVENTS, build_prompt, clean_events, row_from_reply
from benchmark.video_context import brief, normalise
from podmetrix.analyzer.profiles import get_profile

SPAN = (1200.0, 1290.0)


def test_events_keep_text_and_time():
    events = clean_events([{"at": 1234.0, "text": "caught a fish"}], *SPAN)
    assert events == [{"at": 1234.0, "text": "caught a fish"}]


def test_time_outside_the_stretch_is_clamped_not_trusted():
    """A timestamp from outside the window the model saw is a guess."""
    assert clean_events([{"at": 9999.0, "text": "died"}], *SPAN)[0]["at"] == 1290.0
    assert clean_events([{"at": 0.0, "text": "died"}], *SPAN)[0]["at"] == 1200.0


def test_missing_or_junk_time_keeps_the_bullet_without_a_time():
    """The event is probably real even when the model gave no usable time."""
    assert clean_events([{"text": "died"}], *SPAN) == [{"at": None, "text": "died"}]
    assert clean_events([{"at": "later", "text": "died"}], *SPAN)[0]["at"] is None


def test_empty_and_malformed_events_are_dropped():
    assert clean_events([{"text": "  "}, "not a dict", {"at": 1210.0}], *SPAN) == []


def test_event_list_is_capped():
    many = [{"at": 1200.0 + i, "text": f"thing {i}"} for i in range(20)]
    assert len(clean_events(many, *SPAN)) == MAX_EVENTS


def test_row_from_a_good_reply():
    reply = json.dumps({
        "label": "shallows, mucking about", "score": 4, "category": "banter",
        "events": [{"at": 1250.0, "text": "caught a fish"}],
    })
    row = row_from_reply(reply, *SPAN, frames=3)
    assert row["label"] == "shallows, mucking about"
    assert row["score"] == 4
    assert row["events"] == [{"at": 1250.0, "text": "caught a fish"}]
    assert "error" not in row


def test_unparseable_reply_becomes_a_row_that_says_so():
    """A failed stretch must stay in the index; a gap would read as 'nothing here'."""
    row = row_from_reply("the model rambled", *SPAN, frames=3)
    assert row["events"] == [] and row["score"] is None
    assert row["error"].startswith("unparseable")


def test_empty_event_list_is_a_valid_answer():
    row = row_from_reply(json.dumps({"label": "walking", "score": 1, "events": []}),
                         *SPAN, frames=3)
    assert row["events"] == [] and row["label"] == "walking" and "error" not in row


def test_context_brief_drops_unknown_fields():
    """'unknown: unknown' printed into a prompt reads as a fact about the video."""
    context = normalise({"what": "Subnautica 2", "who": "unknown", "format": ""})
    text = brief(context)
    assert "Subnautica 2" in text
    assert "unknown" not in text


def test_context_brief_is_empty_when_nothing_is_known():
    assert brief(normalise({})) == ""
    assert brief(None) == ""


def test_prompt_carries_context_and_omits_it_when_absent():
    profile = get_profile("gaming")
    grounded = build_prompt(profile, {"what": "Subnautica 2", "who": "two friends"},
                            "[1210] hi", *SPAN)
    bare = build_prompt(profile, None, "[1210] hi", *SPAN)
    assert "Subnautica 2" in grounded
    assert "WHAT THIS VIDEO IS" not in bare
    assert "do not decide someone is a game character" in bare


def test_blind_prompt_never_claims_the_model_was_shown_pictures():
    """The ablation arm must not invite the model to narrate frames it lacks."""
    profile = get_profile("gaming")
    blind = build_prompt(profile, None, "[1210] hi", *SPAN, has_frames=False)
    assert "frames from it" not in blind
    assert "cannot see this video" in blind


def test_seeing_prompt_still_asks_for_what_is_on_screen():
    profile = get_profile("gaming")
    seeing = build_prompt(profile, None, "[1210] hi", *SPAN)
    assert "see in the frames" in seeing


def test_only_tiles_touching_a_marked_slice_are_indexed():
    """30 marked minutes shouldn't cost an hour of GPU on 3.7h of footage."""
    from benchmark.event_index import tiles_in_slices
    from benchmark.marks import Slice

    tiles = [(0.0, 90.0), (90.0, 180.0), (1200.0, 1290.0), (1290.0, 1380.0)]
    picked = tiles_in_slices(tiles, (Slice(1200.0, 1350.0),))
    assert picked == [(2, (1200.0, 1290.0)), (3, (1290.0, 1380.0))]


def test_slice_filtering_keeps_original_tile_numbers():
    """So a later full run resumes into the same file instead of duplicating."""
    from benchmark.event_index import tiles_in_slices
    from benchmark.marks import Slice

    tiles = [(t * 90.0, t * 90.0 + 90.0) for t in range(20)]
    assert [i for i, _ in tiles_in_slices(tiles, (Slice(900.0, 1000.0),))] == [10, 11]


def test_a_silent_ending_is_indexed_to_the_last_second(monkeypatch):
    """The last cue ends at 600 s but the file runs to 700 s: the last 100 s still count."""
    from benchmark import event_index
    from podmetrix.analyzer.transcript import TranscriptCue

    cues = [TranscriptCue(start=0.0, end=600.0, text="talking")]
    monkeypatch.setattr(event_index, "media_duration", lambda path: 700.0)
    assert event_index.vod_duration("vod.mp4", cues) == 700.0
    assert event_index.tile_bounds(700.0, 90.0)[-1][1] == 700.0


def test_duration_falls_back_to_the_last_cue_when_probing_fails(monkeypatch):
    from benchmark import event_index
    from podmetrix.analyzer.transcript import TranscriptCue

    monkeypatch.setattr(event_index, "media_duration", lambda path: None)
    cues = [TranscriptCue(start=0.0, end=60.0, text="hi")]
    assert event_index.vod_duration("vod.mp4", cues) == 60.0
