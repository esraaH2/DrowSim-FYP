import time

from session import DriverSession, SessionStore


def test_calibration_uses_median():
    s = DriverSession(fps=10)
    values = [0.3] * 19 + [5.0]  # one outlier must not move the baseline
    done = [s.add_calibration(v) for v in values]
    assert done[-1] is True and not any(done[:-1])
    assert s.ear_base == 0.3
    assert abs(s.ear_threshold - 0.225) < 1e-9


def test_store_evicts_idle_sessions():
    store = SessionStore(ttl_seconds=0.01)
    store.get("driver-aaaa", fps=10)
    time.sleep(0.02)
    store.get("driver-bbbb", fps=10)
    assert len(store) == 1


def test_store_caps_number_of_sessions():
    store = SessionStore(max_sessions=3)
    for i in range(5):
        store.get(f"driver-{i:04d}", fps=10)
    assert len(store) == 3
