from podmetrix.analyzer.bookmarks import Bookmark, select_reel


def test_select_reel_takes_top_scored_in_time_order():
    bms = [
        Bookmark(time=50.0, title="d", score=0.9),
        Bookmark(time=10.0, title="a", score=0.4),
        Bookmark(time=20.0, title="b", score=0.95),
        Bookmark(time=40.0, title="c", score=0.2),
    ]
    # seconds=12, clip=6 -> pick top-2 by score (0.95, 0.9), returned chronologically
    picked = select_reel(bms, seconds=12.0, clip=6.0)
    assert [b.title for b in picked] == ["b", "d"]


def test_select_reel_caps_and_defaults_kind():
    assert Bookmark(time=1.0, title="x", score=0.5).kind == "ai"
    assert select_reel([], seconds=60.0) == []
