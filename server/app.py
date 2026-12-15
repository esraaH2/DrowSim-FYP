"""
DrowSim — FastAPI inference server.

Pipeline per frame, per driver session:
  1. Calibration  — median TrueEAR over the first ~2 s gives a personal baseline.
  2. Rule         — microsleep if eyes stay below 0.75 x baseline for ~0.8 s.
  3. Model        — BiLSTM-Attention over the last 32 frames: alert / yawning.

Run (from the server/ folder):
    uvicorn app:app --host 127.0.0.1 --port 8000

Configuration (environment variables):
    DROWSIM_MODEL         path to the weights   (default: ../model/bilstm_attention.pth)
    DROWSIM_API_KEY       if set, every /infer and /session call needs header X-API-Key
    DROWSIM_RATE_LIMIT    requests per second per client IP (default: 40)
    DROWSIM_TRUST_PROXY   "1" when running behind Nginx, to rate-limit by X-Real-IP
    DROWSIM_SESSION_TTL   seconds before an idle session is dropped (default: 600)
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from features import compute_features
from pydantic import BaseModel, Field, field_validator
from security import RateLimiter, make_api_key_dependency, make_rate_limit_dependency
from session import SessionStore

from model import CLASS_NAMES, SEQ_LEN, BiLSTMAttention, load_model

log = logging.getLogger("drowsim")

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "bilstm_attention.pth"


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
@dataclass(frozen=True)
class Settings:
    model_path: Path = DEFAULT_MODEL_PATH
    api_key: str | None = None
    rate_limit: float = 40.0
    trust_proxy: bool = False
    session_ttl: float = 600.0
    max_sessions: int = 1000

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            model_path=Path(os.environ.get("DROWSIM_MODEL", DEFAULT_MODEL_PATH)),
            api_key=os.environ.get("DROWSIM_API_KEY") or None,
            rate_limit=float(os.environ.get("DROWSIM_RATE_LIMIT", 40)),
            trust_proxy=os.environ.get("DROWSIM_TRUST_PROXY", "0") == "1",
            session_ttl=float(os.environ.get("DROWSIM_SESSION_TTL", 600)),
        )


# ──────────────────────────────────────────────
# Request / response schemas
# ──────────────────────────────────────────────
Point = Annotated[list[float], Field(min_length=2, max_length=2)]


class InferRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    landmarks_5: list[Point] = Field(
        min_length=5, max_length=5,
        description="[left_eye, right_eye, nose, mouth_L, mouth_R] as (x, y) pixels",
    )
    true_ear: float = Field(gt=0.0, le=5.0)
    fps: float = Field(default=30.0, ge=1.0, le=120.0)

    @field_validator("landmarks_5")
    @classmethod
    def coordinates_are_finite(cls, v: list[list[float]]) -> list[list[float]]:
        for x, y in v:
            if not (math.isfinite(x) and math.isfinite(y)) or abs(x) > 1e5 or abs(y) > 1e5:
                raise ValueError("landmark coordinates must be finite pixel values")
        return v


State = Literal["calibrating", "buffering", "alert", "microsleep", "yawning"]
Source = Literal["CALIB", "BUFFER", "RULE", "MODEL"]


class InferResponse(BaseModel):
    state: State
    source: Source
    confidence: list[float]
    debug: dict


class ResetRequest(BaseModel):
    session_id: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


# ──────────────────────────────────────────────
# App factory
# ──────────────────────────────────────────────
def create_app(settings: Settings | None = None, model: BiLSTMAttention | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model is None:
        model = load_model(settings.model_path, device)
        log.info("model loaded from %s on %s", settings.model_path, device)
    if settings.api_key is None:
        log.warning("DROWSIM_API_KEY is not set: /infer is open to anyone who can reach it")

    sessions = SessionStore(ttl_seconds=settings.session_ttl, max_sessions=settings.max_sessions)
    limiter = RateLimiter(settings.rate_limit, burst=int(settings.rate_limit * 2))
    protected = [
        Depends(make_api_key_dependency(settings.api_key)),
        Depends(make_rate_limit_dependency(limiter, settings.trust_proxy)),
    ]

    app = FastAPI(title="DrowSim Inference Server", version="2.0.0")
    app.state.sessions = sessions

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Report where and why, but never echo the client's input back: it may hold
        # values (inf/NaN) that cannot be serialised and would turn a 422 into a 500.
        errors = [{"loc": e.get("loc"), "msg": e.get("msg")} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.post("/infer", response_model=InferResponse, dependencies=protected)
    def infer(req: InferRequest) -> InferResponse:
        session = sessions.get(req.session_id, req.fps)
        with session.lock:
            # Phase 1 — calibration
            if session.ear_base is None:
                session.add_calibration(req.true_ear)
                return InferResponse(
                    state="calibrating", source="CALIB", confidence=[0.0, 0.0, 0.0],
                    debug={"frames": len(session.calib_values), "need": session.calib_frames},
                )

            # Phase 2 — rule-based microsleep (safety-critical, never overridden by the model)
            if session.update_closed_counter(req.true_ear):
                session.predictions.clear()
                return InferResponse(
                    state="microsleep", source="RULE", confidence=[0.0, 1.0, 0.0],
                    debug={
                        "true_ear": round(req.true_ear, 4),
                        "ear_threshold": round(session.ear_threshold, 4),
                        "closed_frames": session.closed_counter,
                        "needed": session.microsleep_frames,
                    },
                )

            # Phase 3 — BiLSTM for alert / yawning
            session.features.append(compute_features(req.landmarks_5))
            if len(session.features) < SEQ_LEN:
                return InferResponse(
                    state="buffering", source="BUFFER", confidence=[0.0, 0.0, 0.0],
                    debug={"frames": len(session.features), "need": SEQ_LEN},
                )

            x = torch.from_numpy(np.asarray(session.features, dtype=np.float32)).unsqueeze(0)
            with torch.inference_mode():
                probs = torch.softmax(model(x.to(device)), dim=1)[0].cpu().numpy()

            raw_state = CLASS_NAMES[int(np.argmax(probs))]
            if raw_state == "microsleep":   # only the rule may declare microsleep
                raw_state = "alert"
            session.predictions.append(raw_state)
            smooth_state = max(set(session.predictions), key=session.predictions.count)

            return InferResponse(
                state=smooth_state, source="MODEL",
                confidence=[round(float(p), 4) for p in probs],
                debug={"true_ear": round(req.true_ear, 4), "model_raw": raw_state},
            )

    @app.post("/session/reset", dependencies=protected)
    def reset_session(req: ResetRequest) -> dict:
        """Forget a driver's calibration and buffers, e.g. when the driver changes."""
        return {"reset": sessions.reset(req.session_id)}

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "device": str(device), "active_sessions": len(sessions)}

    return app


# Module-level app for `uvicorn app:app`; tests build their own with create_app().
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
