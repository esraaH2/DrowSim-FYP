"""Feature extraction shared by training and inference.

The model was trained on 5-point landmarks from the FL3D dataset, in this order:
    [left_eye, right_eye, nose, mouth_left, mouth_right]

It uses four geometric features:

    eye_nose_ratio = dist(left_eye, nose) / dist(left_eye, right_eye)
    MAR            = (dist(nose, mouth_L) + dist(nose, mouth_R)) / dist(mouth_L, mouth_R)
    nose_angle     = atan2(nose - left_eye)
    eye_angle      = atan2(right_eye - left_eye)

Note: the paper and training notebook call the first feature "EAR". With only
eye *centres* available (no eyelid points), it is a head-pose/face-geometry
ratio rather than a true Eye Aspect Ratio. Eye closure is measured separately
on the client (TrueEAR, eyelid landmarks) and drives the rule-based detector.

The formulas must stay identical to model/training.ipynb, or the model will see
inputs it was not trained on.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

FEATURE_NAMES = ("eye_nose_ratio", "MAR", "nose_angle", "eye_angle")
EPS = 1e-6


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def compute_features(points: Sequence[Sequence[float]]) -> list[float]:
    """Return the four model features from five (x, y) landmark points.

    Raises ValueError if the input does not contain exactly five 2-D points.
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (5, 2):
        raise ValueError(f"expected 5 points of shape (x, y), got shape {pts.shape}")

    left_eye, right_eye, nose, mouth_l, mouth_r = pts

    eye_nose_ratio = _dist(left_eye, nose) / (_dist(left_eye, right_eye) + EPS)
    mar = (_dist(nose, mouth_l) + _dist(nose, mouth_r)) / (_dist(mouth_l, mouth_r) + EPS)
    nose_angle = float(np.arctan2(nose[1] - left_eye[1], nose[0] - left_eye[0]))
    eye_angle = float(np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]))

    return [eye_nose_ratio, mar, nose_angle, eye_angle]
