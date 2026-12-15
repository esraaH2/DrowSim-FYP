import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

from app import Settings, create_app  # noqa: E402

OPEN_FACE = [[100.0, 100.0], [140.0, 100.0], [120.0, 125.0], [108.0, 145.0], [132.0, 145.0]]


def make_payload(session_id="driver-aaaa", true_ear=0.30, fps=10.0, landmarks=None):
    return {
        "session_id": session_id,
        "landmarks_5": landmarks or OPEN_FACE,
        "true_ear": true_ear,
        "fps": fps,
    }


@pytest.fixture
def settings():
    return Settings(rate_limit=10_000)


@pytest.fixture
def client(settings):
    return TestClient(create_app(settings))


def calibrate(client, session_id="driver-aaaa", fps=10.0, true_ear=0.30, headers=None):
    """Send enough frames to finish calibration; return the last response body."""
    body = None
    for _ in range(max(20, int(2.0 * fps))):
        r = client.post("/infer", json=make_payload(session_id, true_ear, fps), headers=headers)
        assert r.status_code == 200, r.text
        body = r.json()
    return body
