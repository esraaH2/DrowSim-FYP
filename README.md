# 🚗💤 DrowSim

> **Real-time driver drowsiness detection** using a privacy-preserving edge-cloud architecture — Raspberry Pi 4 client + BiLSTM-Attention inference server on AWS EC2.

[![CI](https://github.com/esraaH2/DrowSim-FYP/actions/workflows/ci.yml/badge.svg)](https://github.com/esraaH2/DrowSim-FYP/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-0097A7?style=flat-square&logo=google&logoColor=white)](https://mediapipe.dev)
[![AWS](https://img.shields.io/badge/AWS-EC2-FF9900?style=flat-square&logo=amazonaws&logoColor=white)](https://aws.amazon.com)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Model Architecture](#-model-architecture)
- [Performance Results](#-performance-results)
- [Limitations](#-limitations)
- [Project Structure](#-project-structure)
- [Setup & Installation](#-setup--installation)
- [Testing](#-testing)
- [API Reference](#-api-reference)
- [Cloud Deployment](#-cloud-deployment)
- [How It Works](#-how-it-works)
- [Dataset](#-dataset)
- [Publication](#-publication)

---

## 🌟 Overview

DrowSim is a final-year project (FYP) system that detects driver drowsiness in real time using a **hybrid detection pipeline** combining deterministic rule-based logic with a deep learning **BiLSTM + Attention** classifier.

The **Raspberry Pi 4** client runs the computer-vision pipeline locally and sends only **11 numbers per frame** (five 2-D landmark points and one eye-openness value) to a **FastAPI server on AWS EC2**, which returns the driver state in under **500 ms** end-to-end. No video or images ever leave the car.

**Detected states:**
| State | Detection Method | Alert |
|---|---|---|
| 🟢 Alert | BiLSTM model | — |
| 🔴 Microsleep | Rule-based (TrueEAR threshold) | 1500 Hz alarm |
| 🟡 Yawning | BiLSTM model | 900 Hz warning |

![System overview](docs/system-overview.jpeg)

---

## ✨ Key Features

- **Privacy-preserving** — only 5 landmark coordinates + 1 TrueEAR value per frame (~200 bytes); no images or video are transmitted or stored
- **Hybrid detection** — deterministic rule-based microsleep detector (safety-critical, interpretable) + learned BiLSTM classifier for alert/yawning
- **Per-driver sessions** — every client has its own calibration, counters and sequence buffer, so simultaneous drivers never interfere; idle sessions expire automatically
- **Per-driver calibration** — TrueEAR baseline = median of the first ~2 s, to account for natural differences in eye openness
- **TrueEAR** — eye aspect ratio from 8 eyelid landmarks (4 per eye), averaged over both eyes
- **Temporal smoothing** — 9-frame majority vote removes single-frame flicker
- **Hysteresis counter** — `+1 if closed, −2 if open` so normal blinks never trigger an alarm
- **Hardened API** — optional API-key auth, per-client rate limiting, strict input validation (shape, range, finite values)
- **Production deployment** — HTTPS via Let's Encrypt, Nginx reverse proxy, systemd, custom domain `drowsim.fyp.systems`; Docker image available
- **Tested** — unit and API tests run on every push through GitHub Actions
- **Graceful degradation** — client keeps running and reports status when the server is unreachable

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Raspberry Pi 4 (Client)                    │
│                                                                 │
│  Camera → OpenCV (160×120) → MediaPipe Face Mesh                │
│       ↓                                                         │
│  5 points [33, 263, 1, 78, 308]  +  TrueEAR (8 eyelid points)   │
│       ↓                                                         │
│  HTTPS POST /infer  {session_id, landmarks_5, true_ear, fps}    │
│       ↓                                                         │
│  State + Confidence ← JSON Response                             │
│       ↓                                                         │
│  Audio Alert (pygame) + Visual Overlay (OpenCV)                 │
└─────────────────────────────────────────────────────────────────┘
                              │  TLS/HTTPS
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    AWS EC2 (Cloud Server)                       │
│                                                                 │
│  Nginx (reverse proxy + SSL termination)                        │
│       ↓                                                         │
│  FastAPI /infer — API key · rate limit · validation             │
│       ↓                                                         │
│  Session store (per session_id)                                 │
│  Phase 1: TrueEAR calibration (first ~2 s)                      │
│  Phase 2: Rule-based microsleep (TrueEAR < 0.75 × baseline)     │
│  Phase 3: 4 features → BiLSTM-Attention (alert / yawning)       │
│       ↓                                                         │
│  {"state": "alert|microsleep|yawning", "confidence": [...]}     │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🧠 Model Architecture

```
Input: (batch, 32 frames, 4 features)
           ↓
    BiLSTM (hidden=64, layers=2, bidirectional)
      → output: (batch, 32, 128)
           ↓
    Attention Layer  [Linear(128→1) + Softmax over time]
      → weighted context vector: (batch, 128)
           ↓
    Dropout (p=0.3)
           ↓
    Fully Connected  128 → 3
           ↓
    Softmax
           ↓
    Output: [P(alert), P(microsleep), P(yawning)]
```

| Parameter | Value |
|---|---|
| Input features | 4 — eye–nose ratio (`EAR` in the paper), MAR, nose\_angle, eye\_angle |
| Sequence length | 32 frames |
| Hidden size | 64 |
| LSTM layers | 2 |
| Directions | Bidirectional |
| Attention | Single-head (learned weights) |
| Dropout | 0.3 |
| Output classes | 3 (alert, microsleep, yawning) |
| Loss function | Focal Loss (γ=2) |
| Optimizer | Adam (lr = 1e-3) |
| Parameters | 135,684 |

The four features are computed on the server from the five landmark points, with exactly the same formulas used in training (`server/features.py`, checked by unit tests). The model is trained on three classes, but at inference **only the rule may declare microsleep**: a model prediction of microsleep is mapped to alert.

---

## 📊 Performance Results

### Model Validation (Person-Disjoint Test Set)

Evaluated on **1,094 sequences** from **7 drivers** never seen in training (split by `person_id`: 30 train / 7 val / 7 test):

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Alert | 0.9645 | 0.9645 | 0.9645 | 844 |
| Microsleep | 0.8466 | 0.8466 | 0.8466 | 163 |
| Yawning | 0.9425 | 0.9425 | 0.9425 | 87 |
| **Macro avg** | **0.9179** | **0.9179** | **0.9179** | 1094 |
| **Weighted avg** | **0.9452** | **0.9452** | **0.9452** | 1094 |

**Overall accuracy: 94.52%** ✅ (requirement: ≥ 85%)

<img src="docs/confusion-matrix.png" width="420" alt="Confusion matrix on the test set">

> **Why precision equals recall for every class:** the confusion matrix happens to be symmetric — 25 alert↔microsleep errors in each direction, 5 alert↔yawning in each direction, and none between microsleep and yawning. Each class is therefore predicted exactly as many times as it occurs, which makes precision = recall = F1. This is what the data produced, not a calculation shortcut; see `model/training.ipynb`, cells 18–19.

### Robustness Testing (Gaussian Noise, σ = 0.02)

| Condition | Accuracy |
|---|---|
| Clean features | 0.9452 |
| With noise (σ=0.02) | 0.9461 |

Accuracy drift < 0.1% — model is stable under sensor perturbation and does not overfit to exact numerical values.

### Latency & Performance

| Metric | Measured | Requirement |
|---|---|---|
| BiLSTM inference (CPU) | **1.77 ± 0.15 ms** | < 500 ms |
| Max inference latency | 2.73 ms | < 500 ms |
| RPi landmark extraction @ 10 FPS | ~30 ms/frame | < 100 ms |
| HTTPS round-trip (AWS) | 200–400 ms | < 5 s timeout |
| End-to-end alert latency | **< 500 ms** | < 500 ms ✅ |

### End-to-End Integration Tests

| Test | Scenario | Result |
|---|---|---|
| E2E-01 | Face detection → state display | ✅ PASS |
| E2E-02 | HTTPS transmission (Wireshark verified) | ✅ PASS |
| E2E-03 | Microsleep → RULE path | ✅ PASS |
| E2E-04 | Yawning → MODEL path (confidence > 0.5) | ✅ PASS |
| E2E-05 | Audio alert playback (1500 Hz / 900 Hz) | ✅ PASS |
| E2E-06 | `/health` endpoint returns 200 OK | ✅ PASS |
| E2E-07 | HTTPS certificate (Let's Encrypt, verified via openssl) | ✅ PASS |
| E2E-08 | Privacy: no raw data on disk after shutdown | ✅ PASS |

---

## ⚠️ Limitations

- **Small test population.** The test set has 7 drivers. Test accuracy (94.5%) is higher than the best validation accuracy (89.7%, a different 7 drivers), so expect several points of variance across splits; a cross-validated estimate over driver groups would be more reliable.
- **Landmark definitions at train vs. inference time.** The model was trained on FL3D's 5-point landmarks. At inference the client uses MediaPipe points `[33, 263, 1, 78, 308]` (outer eye corners, nose tip, inner lip corners). If these are not the same anatomical points as FL3D's, the feature distribution shifts. A recorded on-device evaluation would confirm the real-world accuracy.
- **Rule thresholds were set by hand** (0.75 × baseline, 0.8 s). They are not yet tuned on labelled microsleep events.
- **In-memory state.** Sessions and rate-limit counters live in one process. Running several workers would need a shared store such as Redis.

---

## 📁 Project Structure

```
DrowSim-FYP/
│
├── server/                    # FastAPI inference server
│   ├── app.py                 # API: /infer, /session/reset, /health
│   ├── features.py            # 4 geometric features (identical to training)
│   ├── model.py               # BiLSTM-Attention definition + loader
│   ├── session.py             # Per-driver calibration, counters, buffers
│   ├── security.py            # API-key check + rate limiter
│   └── requirements.txt
│
├── client/                    # Raspberry Pi 4 client
│   ├── client.py              # Capture → landmarks → TrueEAR → send → alert
│   └── requirements.txt
│
├── model/
│   ├── bilstm_attention.pth   # Trained weights (loaded by the server)
│   └── training.ipynb         # Training & evaluation notebook (Kaggle)
│
├── tests/                     # pytest: features, sessions, API, security
├── docs/                      # Figures
├── .github/workflows/ci.yml   # Lint + tests + Docker build on every push
├── Dockerfile
├── pyproject.toml             # pytest + ruff configuration
└── requirements-dev.txt
```

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.10+
- Raspberry Pi 4 (4 GB RAM recommended) with a camera module — for the client
- Any Linux server (e.g. AWS EC2, Ubuntu 22.04) — for the server

### 🖥️ Server

```bash
git clone https://github.com/esraaH2/DrowSim-FYP.git
cd DrowSim-FYP

# CPU-only PyTorch is enough and much smaller
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r server/requirements.txt

cd server
export DROWSIM_API_KEY="$(openssl rand -hex 32)"   # strongly recommended
uvicorn app:app --host 127.0.0.1 --port 8000
```

**Or with Docker:**

```bash
docker build -t drowsim-server .
docker run -p 8000:8000 -e DROWSIM_API_KEY=your-key drowsim-server
```

| Environment variable | Default | Purpose |
|---|---|---|
| `DROWSIM_API_KEY` | *(unset)* | If set, `/infer` and `/session/reset` require header `X-API-Key` |
| `DROWSIM_RATE_LIMIT` | `40` | Requests per second per client IP |
| `DROWSIM_TRUST_PROXY` | `0` | Set to `1` behind Nginx so limits apply to `X-Real-IP` |
| `DROWSIM_SESSION_TTL` | `600` | Seconds before an idle session is dropped |
| `DROWSIM_MODEL` | `model/bilstm_attention.pth` | Path to the weights |

### 🍓 Client (Raspberry Pi 4)

```bash
git clone https://github.com/esraaH2/DrowSim-FYP.git
cd DrowSim-FYP/client
pip install -r requirements.txt

export DROWSIM_SERVER_URL=https://drowsim.fyp.systems/infer   # or http://<your-ip>:8000/infer
export DROWSIM_API_KEY=your-key
python client.py
```

Each run creates a new random `session_id`, so every drive starts with a fresh calibration.

### 🧪 Training (optional — reproduce the model)

1. Create a Kaggle notebook and import `model/training.ipynb`.
2. Attach the [FL3D dataset](https://www.kaggle.com/datasets/matjazmuc/frame-level-driver-drowsiness-detection-fl3d).
3. Select **Run All** (a GPU is optional; the model is small).
4. Copy the saved weights to `model/bilstm_attention.pth`.

---

## ✅ Testing

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements-dev.txt
ruff check .
pytest -v
```

The suite covers the feature formulas against hand-computed values, calibration and session expiry, the full calibrating → buffering → model lifecycle, the microsleep rule and blink hysteresis, isolation between concurrent sessions, input validation (wrong shapes, out-of-range and non-finite values), API-key enforcement and rate limiting. GitHub Actions runs it on Python 3.10 and 3.12 and builds the Docker image on every push.

---

## 📡 API Reference

Base URL: `https://drowsim.fyp.systems`

### `POST /infer`

Headers: `Content-Type: application/json`, `X-API-Key: <key>` (when the server has a key)

```json
{
  "session_id": "3f9c2a7e5b1d4c8e9a0b6f2d1e7c4a55",
  "landmarks_5": [[61.2, 48.0], [98.7, 47.5], [80.1, 66.3], [68.4, 84.9], [92.0, 84.2]],
  "true_ear": 0.312,
  "fps": 10.0
}
```

| Field | Type | Rules |
|---|---|---|
| `session_id` | string | 8–64 characters, `A-Z a-z 0-9 _ -`; one per driver / drive |
| `landmarks_5` | 5 × [x, y] | Pixel coordinates of [left\_eye, right\_eye, nose, mouth\_L, mouth\_R] (MediaPipe [33, 263, 1, 78, 308]); must be finite |
| `true_ear` | float | 0 < value ≤ 5 |
| `fps` | float, optional | 1–120, default 30; scales calibration and microsleep windows |

**Response**

```json
{
  "state": "alert",
  "source": "MODEL",
  "confidence": [0.9512, 0.0231, 0.0257],
  "debug": {"true_ear": 0.312, "model_raw": "alert"}
}
```

| Field | Values |
|---|---|
| `state` | `calibrating` · `buffering` · `alert` · `microsleep` · `yawning` |
| `source` | `CALIB` · `BUFFER` · `RULE` · `MODEL` |
| `confidence` | Softmax probabilities for [alert, microsleep, yawning] |

**Errors:** `401` missing/wrong API key · `422` invalid body · `429` rate limit exceeded

**Lifecycle per session:** `calibrating` (~2 s) → `buffering` (32 frames) → `alert` / `microsleep` / `yawning`

### `POST /session/reset`

Body `{"session_id": "..."}`. Forgets that driver's calibration and buffers (e.g. when the driver changes). Returns `{"reset": true|false}`.

### `GET /health`

Public, for monitoring: `{"status": "ok", "device": "cpu", "active_sessions": 3}`

---

## ☁️ Cloud Deployment

```
Internet → DNS → Elastic IP → EC2
                                ↓
                     Nginx (443, Let's Encrypt)
                                ↓
                    uvicorn (127.0.0.1:8000)
                                ↓
                         FastAPI app
```

### Nginx (`/etc/nginx/sites-available/drowsim`)

```nginx
server {
    listen 443 ssl;
    server_name drowsim.fyp.systems;

    ssl_certificate     /etc/letsencrypt/live/drowsim.fyp.systems/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/drowsim.fyp.systems/privkey.pem;

    client_max_body_size 4k;   # an /infer request is ~300 bytes

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}

server {
    listen 80;
    server_name drowsim.fyp.systems;
    return 301 https://$host$request_uri;
}
```

```bash
sudo apt install certbot python3-certbot-nginx
sudo certbot --nginx -d drowsim.fyp.systems
```

### systemd (`/etc/systemd/system/drowsim.service`)

```ini
[Unit]
Description=DrowSim FastAPI Server
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/DrowSim-FYP/server
EnvironmentFile=/etc/drowsim.env          # DROWSIM_API_KEY=...  DROWSIM_TRUST_PROXY=1
ExecStart=/usr/bin/python3 -m uvicorn app:app --host 127.0.0.1 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
```

```bash
sudo chmod 600 /etc/drowsim.env
sudo systemctl enable --now drowsim
```

Keep uvicorn bound to `127.0.0.1` so it is reachable only through Nginx, and close port 8000 in the EC2 security group.

---

## 🔬 How It Works

### Phase 1 — Calibration
For the first ~2 seconds of a session, the server collects TrueEAR values and takes their **median** as the driver's personal baseline. The closed-eye threshold is `0.75 × baseline`.

### Phase 2 — Rule-Based Microsleep Detection
Every frame, if `TrueEAR < threshold` a counter goes up by 1, otherwise it goes down by 2 (hysteresis, so blinks are ignored). When the counter reaches `0.8 × fps` frames, the server returns `microsleep` with `source="RULE"` and skips the model.

### Phase 3 — BiLSTM Temporal Classification
The four features of each frame go into a 32-frame sliding window. Once it is full, the BiLSTM-Attention model classifies the window, and a 9-frame majority vote smooths the output. The model cannot override a microsleep verdict from Phase 2.

### TrueEAR vs. the model's `EAR` feature
The project uses two different eye measures:

| | Computed on | Landmarks | Formula | Used by |
|---|---|---|---|---|
| **TrueEAR** | Client | 8 eyelid points (MediaPipe 33/133/159/145 and 263/362/386/374) | mean over both eyes of eyelid height / eye width | Calibration + microsleep rule |
| **`EAR` model feature** | Server | Eye centres + nose | `dist(left_eye, nose) / dist(left_eye, right_eye)` | BiLSTM |

FL3D only provides eye centres, so the model's feature (called `EAR` in the paper and notebook) describes face geometry and head pose rather than eyelid opening. This is why eye closure is handled by the TrueEAR rule.

---

## 📂 Dataset

The model was trained on **FL3D (Frame-Level Driver Drowsiness Detection)**: 53,331 labelled night-time driving frames from 44 drivers, each with 5 facial landmarks.

- **Split:** person-disjoint 70 / 15 / 15 by driver
- **Classes:** alert 38,954 · microsleep 8,880 · yawning 5,497 frames
- **Imbalance handling:** Focal Loss (γ=2)

The dataset is not redistributed here; get it from [Kaggle](https://www.kaggle.com/datasets/matjazmuc/frame-level-driver-drowsiness-detection-fl3d).

---

## 🎓 Academic Context

This project was developed as a Final Year Project (FYP) for the degree of **Bachelor of Information Technology** at **Universiti Kebangsaan Malaysia (UKM)**, Faculty of Information Science and Technology (FTSM), under the course code **TK/TM/TU/TH4086**.

---

## 📄 Publication

This work was published at **IEEE ICSPC 2026**:

E. Halboup, A. H. M. Aman, A. Algumaei, M. Halboup, "DrowSim: A Privacy-Preserving Client-Server Framework for Real-Time Driver Drowsiness Detection Using Hybrid Rule-Based and BiLSTM-Attention Learning," *2026 IEEE 14th Conference on Systems, Process & Control (ICSPC)*, pp. 108–113. DOI: [10.1109/icspc71691.2026.11790684](https://doi.org/10.1109/icspc71691.2026.11790684)

```bibtex
@inproceedings{halboup2026drowsim,
  author    = {Halboup, E. and Aman, A. H. M. and Algumaei, A. and Halboup, M.},
  title     = {{DrowSim}: A Privacy-Preserving Client-Server Framework for Real-Time Driver Drowsiness Detection Using Hybrid Rule-Based and {BiLSTM}-Attention Learning},
  booktitle = {2026 IEEE 14th Conference on Systems, Process \& Control (ICSPC)},
  year      = {2026},
  pages     = {108--113},
  publisher = {IEEE},
  doi       = {10.1109/icspc71691.2026.11790684}
}
```

---

## 🙏 Acknowledgements

- [MediaPipe](https://mediapipe.dev) — facial landmark detection
- [FL3D Dataset](https://www.kaggle.com/datasets/matjazmuc/frame-level-driver-drowsiness-detection-fl3d) — drowsiness detection benchmark
- [FastAPI](https://fastapi.tiangolo.com) — API framework
- [PyTorch](https://pytorch.org) — deep learning framework
- [Let's Encrypt](https://letsencrypt.org) — free SSL certificates

---

<div align="center">
  <sub>Built with ❤️ as a Final Year Project @ UKM FTSM</sub>
</div>
