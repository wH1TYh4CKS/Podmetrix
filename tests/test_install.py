"""A clean install has to start and finish a run: declared dependencies, entry points, packaged UI."""

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _requirements() -> set[str]:
    lines = (ROOT / "requirements.txt").read_text().splitlines()
    return {re.split(r"[=<>~!]", ln)[0].strip().lower() for ln in lines if ln.strip() and not ln.startswith("#")}


def test_requests_is_declared():
    # faster-whisper imports requests without declaring it; without it every
    # default-mode run fails after a clean install.
    assert "requests" in _requirements()


def test_python_range_is_stated():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["requires-python"] == ">=3.10,<3.13"


def test_web_files_ship_in_the_package():
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
    data = cfg["tool"]["setuptools"]["package-data"]["podmetrix"]
    assert any(p.startswith("ui/web") for p in data)
    assert any(p.startswith("demo") for p in data)


def test_missing_whisper_names_the_import_error(monkeypatch, capsys):
    from podmetrix.analyzer.transcript import transcribe

    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    assert transcribe("tests/fixtures/sample.mp4") == []
    err = capsys.readouterr().err
    assert "cannot import faster_whisper" in err


def test_every_recall_figure_in_the_readme_is_in_the_results_file():
    import json

    readme = (ROOT / "README.md").read_text()
    section = readme.split("## Does it actually work?")[1].split("## How it works")[0]
    results = (ROOT / "benchmark" / "results" / "recall-slice1.json").read_text()
    figures = set(re.findall(r"\d+\.\d%", section))
    assert figures, "the results section quotes no recall figure"
    for figure in figures:
        assert figure.rstrip("%") in results, f"{figure} is not in the results file"
    assert json.loads(results)["judge"]["hand_checked"] is False
    assert "not yet checked by hand" in section
