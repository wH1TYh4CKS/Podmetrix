"""Index truth-check harness, driven by a scripted judge (no model, no GPU)."""
import json

from benchmark.marks import MarkFile, Mark, Slice
from benchmark.verify_index import (
    audit_sheet,
    check_claims,
    check_recall,
    claims_from_index,
    claims_near,
    summarise,
    verify,
)

SUMMARY_ROW = {
    "start": 1200.0, "end": 1290.0,
    "what_happened": "The streamer catches a fish and laughs.",
}
SPAN_ROW = {
    "start": 1200.0, "end": 1290.0, "label": "shallows, mucking about", "score": 4,
    "events": [
        {"at": 1334.0, "text": "caught a fish"},
        {"text": "chat asks about the base"},
        {"at": 1250.0, "text": ""},
    ],
}


def scripted(answers):
    """A judge that replies with the next canned answer for each prompt."""
    queue = list(answers)
    return lambda prompt: json.dumps(queue.pop(0))


def test_summary_shape_gives_one_claim():
    claims = claims_from_index([SUMMARY_ROW])
    assert [(c.kind, c.text) for c in claims] == [
        ("summary", "The streamer catches a fish and laughs.")
    ]


def test_span_shape_gives_label_plus_bullets_and_drops_empties():
    claims = claims_from_index([SPAN_ROW])
    assert [c.kind for c in claims] == ["label", "event", "event"]
    assert claims[1].start == 1334.0
    # a bullet with no timestamp claims only "somewhere in this span"
    assert (claims[2].start, claims[2].end) == (1200.0, 1290.0)


def test_claims_near_uses_a_pad():
    """A 90s span legitimately describes an event a little outside it."""
    claims = claims_from_index([SUMMARY_ROW])
    assert claims_near(claims, 1310.0, 1320.0)  # 20s past the span end
    assert not claims_near(claims, 3000.0, 3010.0)


def test_recall_counts_a_match_and_a_miss():
    marks = [Mark(1334.0, 1340.0, "caught a fish"), Mark(1400.0, 1410.0, "died")]
    claims = claims_from_index([SUMMARY_ROW])
    judge = scripted([
        {"match": "0S", "why": "same fish"},
        {"match": None, "why": "index says nothing about dying"},
    ])
    rulings = check_recall(judge, marks, claims)
    assert [r["match"] for r in rulings] == ["0S", None]


def test_judge_naming_an_id_that_was_not_offered_is_not_a_match():
    """Otherwise a hallucinated id silently becomes a passing grade."""
    marks = [Mark(1334.0, 1340.0, "caught a fish")]
    claims = claims_from_index([SUMMARY_ROW])
    judge = scripted([{"match": "99Z", "why": "invented"}])
    assert check_recall(judge, marks, claims)[0]["match"] is None


def test_claim_verdicts_are_clamped_to_the_three_buckets():
    claims = claims_from_index([SUMMARY_ROW])
    judge = scripted([{"verdict": "probably fine", "why": "shrug"}])
    ruling = check_claims(judge, claims, [], lambda s, e: "")[0]
    assert ruling["verdict"] == "UNVERIFIABLE"


def test_unparseable_judge_reply_is_recorded_not_counted_as_a_finding():
    claims = claims_from_index([SUMMARY_ROW])
    ruling = check_claims(lambda p: "I'm afraid I can't", claims, [], lambda s, e: "")[0]
    assert ruling["verdict"] == "UNVERIFIABLE"
    assert ruling["judge_error"] == "ValueError"
    assert summarise([ruling])["judge_errors"] == 1


def test_verify_only_judges_material_inside_marked_slices():
    """Footage nobody watched is unjudged, not wrong."""
    marked = MarkFile(
        slices=(Slice(1200.0, 1800.0),),
        marks=(Mark(1334.0, 1340.0, "caught a fish"),),
    )
    outside = {"start": 6000.0, "end": 6090.0, "what_happened": "something later"}
    judge = scripted([
        {"match": "0S", "why": "same fish"},
        {"verdict": "SUPPORTED", "why": "human wrote it"},
    ])
    result = verify(marked, [SUMMARY_ROW, outside], judge, lambda s, e: "")
    assert result["summary"] == {
        "marks": 1, "found": 1, "missed": 0, "recall": 1.0, "claims": 1,
        "supported": 1, "contradicted": 0, "unverifiable": 0,
        "contradicted_rate": 0.0, "judge_errors": 0,
    }


def test_summary_reports_both_failure_modes_separately():
    rulings = [
        {"kind": "recall", "match": None},
        {"kind": "recall", "match": "0S"},
        {"kind": "claim", "verdict": "CONTRADICTED"},
        {"kind": "claim", "verdict": "SUPPORTED"},
        {"kind": "claim", "verdict": "UNVERIFIABLE"},
    ]
    s = summarise(rulings)
    assert (s["missed"], s["recall"]) == (1, 0.5)
    assert (s["contradicted"], s["unverifiable"]) == (1, 1)
    assert round(s["contradicted_rate"], 3) == 0.333


def test_audit_sheet_has_a_blank_per_sampled_ruling():
    rulings = [
        {"kind": "recall", "mark": {"start": 1334.0, "note": "fish"},
         "match": None, "why": "nothing there"},
        {"kind": "claim", "claim": {"start": 1200.0, "text": "she laughs"},
         "verdict": "SUPPORTED", "why": "in the speech"},
    ]
    sheet = audit_sheet(rulings, sample=2)
    assert sheet.count("you: ") == 2
    assert "MISSED" in sheet and "SUPPORTED" in sheet


def test_claim_is_judged_against_a_padded_transcript_window():
    """A bullet timestamped at 6850 describes a sentence finishing after 6865.

    Judging it against its own few seconds convicts the index of words the
    speaker said one clause later — a starved judge looks like an accurate one.
    """
    asked = []
    claims = claims_from_index([{
        "start": 6840.0, "end": 6930.0, "label": "crafting",
        "events": [{"at": 6850.0, "text": "discusses the wake maker"}],
    }])
    event = [c for c in claims if c.kind == "event"]
    check_claims(
        scripted([{"verdict": "SUPPORTED", "why": "said so"}]),
        event, [],
        lambda start, end: asked.append((start, end)) or "",
    )
    window_start, window_end = asked[0]
    assert window_start < 6850.0 and window_end > 6865.0
