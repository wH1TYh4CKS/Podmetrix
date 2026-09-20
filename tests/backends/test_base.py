from podmetrix.backends.base import VisionBackend, parse_interest
from podmetrix.backends.mock import MockBackend


def test_mock_returns_queued_scores():
    b = MockBackend([0.9, 0.1])
    assert b.score([b"x"], "hi") == 0.9
    assert b.score([b"x"], "hi") == 0.1


def test_mock_is_vision_backend():
    assert isinstance(MockBackend([0.5]), VisionBackend)


def test_parse_interest_extracts_float():
    assert parse_interest('{"interest": 0.8}') == 0.8
    assert parse_interest('blah {"interest":0.42} trailing') == 0.42
    # clamps to 0..1
    assert parse_interest('{"interest": 5}') == 1.0
    assert parse_interest('{"interest": -1}') == 0.0
