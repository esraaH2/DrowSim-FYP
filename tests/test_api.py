from app import Settings, create_app
from conftest import calibrate, make_payload
from fastapi.testclient import TestClient

from model import SEQ_LEN


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert "model" not in r.json()  # no file-system paths leaked


def test_state_lifecycle_calibrating_buffering_model(client):
    first = client.post("/infer", json=make_payload()).json()
    assert first["state"] == "calibrating"

    calibrate(client)
    states = [client.post("/infer", json=make_payload()).json() for _ in range(SEQ_LEN)]
    assert states[0]["state"] == "buffering"
    assert states[-1]["source"] == "MODEL"
    assert states[-1]["state"] in ("alert", "yawning")
    assert abs(sum(states[-1]["confidence"]) - 1.0) < 1e-3


def test_microsleep_rule_fires_after_closed_eyes(client):
    calibrate(client, fps=10.0, true_ear=0.30)
    # threshold = 0.75 * 0.30 = 0.225; need int(0.8 * 10) = 8 closed frames
    results = [client.post("/infer", json=make_payload(true_ear=0.10)).json() for _ in range(8)]
    assert results[-1]["state"] == "microsleep"
    assert results[-1]["source"] == "RULE"
    assert all(r["state"] != "microsleep" for r in results[:-1])


def test_blinks_do_not_trigger_microsleep(client):
    calibrate(client, fps=10.0, true_ear=0.30)
    for _ in range(20):  # short blinks: 2 closed, 2 open
        for ear in (0.10, 0.10, 0.30, 0.30):
            assert (
                client.post("/infer", json=make_payload(true_ear=ear)).json()["state"]
                != "microsleep"
            )


def test_sessions_are_isolated(client):
    calibrate(client, session_id="driver-aaaa", true_ear=0.30)
    # A second driver connecting later must start their own calibration...
    r = client.post("/infer", json=make_payload(session_id="driver-bbbb", true_ear=0.50)).json()
    assert r["state"] == "calibrating"
    assert r["debug"]["frames"] == 1
    # ...and must not disturb the first driver's state.
    r = client.post("/infer", json=make_payload(session_id="driver-aaaa")).json()
    assert r["state"] == "buffering"


def test_reset_restarts_calibration(client):
    calibrate(client)
    assert client.post("/session/reset", json={"session_id": "driver-aaaa"}).json() == {
        "reset": True
    }
    assert client.post("/infer", json=make_payload()).json()["state"] == "calibrating"


def test_rejects_invalid_payloads(client):
    bad_payloads = [
        make_payload(landmarks=[[1.0, 2.0]] * 4),  # 4 points
        make_payload(landmarks=[[1.0, 2.0, 3.0]] * 5),  # 3-D points
        make_payload(true_ear=-1.0),  # negative EAR
        make_payload(fps=0.0),  # fps out of range
        make_payload(session_id="x"),  # id too short
        make_payload(session_id="../../etc/passwd"),  # bad characters
        {"landmarks_5": [[1, 2]] * 5, "true_ear": 0.3},  # no session_id
    ]
    for p in bad_payloads:
        assert client.post("/infer", json=p).status_code == 422, p


def test_rejects_non_finite_coordinates(client):
    body = (
        '{"session_id":"driver-aaaa","true_ear":0.3,"landmarks_5":'
        "[[1e400,1],[1,1],[1,1],[1,1],[1,1]]}"
    )
    r = client.post("/infer", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_api_key_required_when_configured():
    c = TestClient(create_app(Settings(api_key="s3cret", rate_limit=10_000)))
    assert c.post("/infer", json=make_payload()).status_code == 401
    assert c.post("/infer", json=make_payload(), headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/infer", json=make_payload(), headers={"X-API-Key": "s3cret"}).status_code == 200
    assert c.get("/health").status_code == 200  # health stays public for monitoring


def test_rate_limit_returns_429():
    c = TestClient(create_app(Settings(rate_limit=1)))  # burst of 2
    codes = [c.post("/infer", json=make_payload()).status_code for _ in range(5)]
    assert 429 in codes
