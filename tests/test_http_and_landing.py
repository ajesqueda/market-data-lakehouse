import json

import pytest
import requests

from market_lakehouse.http import Client, redact
from market_lakehouse.landing import (
    LandingFile,
    atomic_write_text,
    list_landing,
    write_landing,
)
from tests.conftest import FakeResponse, FakeSession


def test_retries_429_honoring_retry_after_then_succeeds():
    answers = iter([FakeResponse(429, headers={"Retry-After": "7"}), FakeResponse(200, [1])])
    sleeps = []
    http = Client(session=FakeSession([("x", lambda u, p: next(answers))]), sleep=sleeps.append)
    assert http.get("https://x.example").json() == [1]
    assert 7.0 in sleeps


def test_gives_up_after_retries_and_raises():
    http = Client(retries=2, session=FakeSession([("x", FakeResponse(503))]),
                  sleep=lambda s: None)
    with pytest.raises(requests.HTTPError):
        http.get("https://x.example")


def test_client_errors_are_not_retried():
    session = FakeSession([("x", FakeResponse(401))])
    with pytest.raises(requests.HTTPError):
        Client(session=session, sleep=lambda s: None).get("https://x.example")
    assert len(session.calls) == 1


def test_redact_removes_every_kind_of_key():
    assert redact({"api_key": 1, "apikey": 2, "token": 3, "symbol": "SPY"}) == {"symbol": "SPY"}


def test_landing_round_trip_and_layout(tmp_path):
    path = write_landing(tmp_path, "fred", "DGS10", {"observations": []}, {"series_id": "DGS10"})
    assert path.parent == tmp_path / "fred" / "DGS10"
    lf = LandingFile.read(path)
    assert lf.source == "fred" and lf.entity == "DGS10" and lf.payload == {"observations": []}
    assert list_landing(tmp_path) == [path]


def test_entity_names_are_made_safe_for_paths(tmp_path):
    path = write_landing(tmp_path, "edgar", "AAPL:Revenues/../x", {})
    assert path.parent.parent == tmp_path / "edgar"


def test_atomic_write_leaves_old_file_when_interrupted(tmp_path, monkeypatch):
    target = tmp_path / "f.json"
    atomic_write_text(target, json.dumps({"v": 1}))

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", boom)
    with pytest.raises(OSError):
        atomic_write_text(target, json.dumps({"v": 2}))
    assert json.loads(target.read_text()) == {"v": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["f.json"]  # no temp file left behind
