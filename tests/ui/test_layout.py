"""Small windows: the highlight rows must stay reachable and toasts must not take clicks.

The rules are read from style.css (no browser in the suite). A headless-browser
check at 1280x720, 1366x768 and 1600x1000 backs them up.
"""

import re
from pathlib import Path

CSS = (Path(__file__).resolve().parents[2] / "podmetrix" / "ui" / "web" / "style.css").read_text()


def rule(selector):
    m = re.search(r"(?m)^" + re.escape(selector) + r"\s*\{([^}]*)\}", CSS)
    assert m, f"no rule for {selector}"
    return m.group(1)


def test_highlight_rows_are_not_squeezed_to_nothing_in_a_short_window():
    row = rule("#moments-row")
    assert re.search(r"flex:\s*1\s+0\s+auto", row), "the highlights block must not shrink below its rows"
    assert "min-height: 0" not in row
    assert "flex-shrink: 0" in rule("#insights-list")
    assert "overflow-y: auto" not in rule("#insights-list")


def test_toasts_let_clicks_through_to_the_controls_below():
    assert "pointer-events: none" in rule("#toasts")
