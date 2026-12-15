import math

import pytest
from conftest import OPEN_FACE
from features import compute_features


def test_returns_four_features():
    assert len(compute_features(OPEN_FACE)) == 4


def test_matches_training_formulas():
    # Hand-computed with the formulas in model/training.ipynb
    pts = [[0, 0], [10, 0], [5, 5], [2, 10], [8, 10]]
    eye_nose, mar, nose_angle, eye_angle = compute_features(pts)
    assert eye_nose == pytest.approx(math.hypot(5, 5) / 10, rel=1e-5)
    assert mar == pytest.approx((math.hypot(3, 5) + math.hypot(3, 5)) / 6, rel=1e-5)
    assert nose_angle == pytest.approx(math.atan2(5, 5))
    assert eye_angle == pytest.approx(0.0)


def test_head_roll_changes_eye_angle():
    rolled = [[0, 0], [10, 10], [5, 8], [2, 12], [8, 15]]
    assert compute_features(rolled)[3] == pytest.approx(math.atan2(10, 10))


@pytest.mark.parametrize("bad", [[], [[1, 2]] * 4, [[1, 2, 3]] * 5])
def test_rejects_wrong_shape(bad):
    with pytest.raises(ValueError):
        compute_features(bad)
