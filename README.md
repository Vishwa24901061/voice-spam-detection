# Voice Scam Detection Prototype (MVP)

**Project Title:**  
*Polyphonic Anomaly Attribution via Prosodic-Semantic Divergence Heuristics for Real-Time Telephonic Threat Vector Interdiction*

## Overview

This repository implements an end-to-end **uploaded WAV recording** analysis prototype combining:

1. **Speech-to-Text (`speech_nlp/transcription.py`):** `faster-whisper` (`base` model, CPU `int8`, lazy loaded).
2. **Semantic NLP Analysis (`speech_nlp/scam_classifier.py`):** Scikit-learn TF-IDF + Logistic Regression pipeline paired with negation-aware semantic indicator rules.
3. **Supporting Prosodic Audio Analysis (`audio_analysis/feature_extraction.py`):** Bandpass conditioning, energy-based Voice Activity Detection (VAD), YIN pitch estimation (`librosa.yin`), RMS energy, pause ratio, and estimated speaking rate (WPM).
4. **Explainable Risk Engine (`backend/risk_engine.py`):** Transparent weighted baseline (`0.75 * text_risk + 0.25 * prosodic_anomaly`) with configurable thresholds (`LOW < 0.40`, `MEDIUM 0.40–0.69`, `HIGH >= 0.70`).
5. **Backend API (`backend/main.py`):** FastAPI service with `GET /health`, `POST /api/analyze`, `GET /api/result/{analysis_id}`, strict WAV validation, temporary file cleanup, sanitised error handling, and SQLite analysis history.
6. **Frontend Dashboard (`frontend/`):** Responsive React + Vite cybersecurity UI that displays backend-calculated results only.

> **Important Scope & Ethical Limitations:**  
> - This MVP analyses **uploaded WAV recordings locally** and does **not** perform live phone-call interception.  
> - Pitch, loudness, pauses, and speaking rate do **not** independently prove fraud or deception. They are surfaced strictly as *supporting audio characteristics*.  
> - `datasets/processed/synthetic_dev_dataset.csv` is **synthetic development data only**, not real-world collected calls. Metrics recorded in `speech_nlp/models/evaluation_metrics.json` apply only to that synthetic test split.

## Repository Structure

```text
voice-spam-detection/
├── backend/          # FastAPI app, schemas, risk engine, requirements.txt
├── speech_nlp/       # Whisper transcription, preprocessing, TF-IDF+LR trainer/classifier
├── audio_analysis/   # Bandpass noise conditioning, VAD, Librosa/YIN feature extraction
├── frontend/         # React + Vite dashboard
├── datasets/         # raw/, processed/ (synthetic dev CSV), labels/ (documentation)
├── tests/            # Pytest unit and integration tests
└── docs/             # Project documentation
```

## Setup & Running Locally (Windows PowerShell)

### 1. Python Backend, NLP & Audio

```powershell
# Create and activate virtual environment (using Python 3.11)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install all Python dependencies
pip install -r backend/requirements.txt -r speech_nlp/requirements.txt -r audio_analysis/requirements.txt

# Train the baseline NLP classifier on the synthetic dev dataset
python -m speech_nlp.train

# Start the FastAPI server
uvicorn backend.main:app --reload
```

API docs will be available at `http://127.0.0.1:8000/docs`.

*(Note: The first real call to `POST /api/analyze` using `faster-whisper` downloads the Whisper `base` model weights locally unless already cached.)*

### Option A — Integrated Single-Server Mode (Recommended)

Build the React frontend once and serve **both** the dashboard and the FastAPI API from `http://127.0.0.1:8000`:

```powershell
# Build frontend into frontend/dist/
npm --prefix frontend run build

# Start integrated FastAPI server (serves UI at / and API at /api/*)
.\.venv\Scripts\uvicorn.exe backend.main:app --reload
```

Open **`http://127.0.0.1:8000`** (Swagger API docs at `http://127.0.0.1:8000/docs`).

### Option B — Separate Development Mode (Hot Reload)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api` and `/health` requests to `http://127.0.0.1:8000`.

## Running Tests & Build Checks

```powershell
# Python unit and integration tests
.\.venv\Scripts\python.exe -m pytest -v

# Frontend production build check
npm --prefix frontend run build

# Phase 9 comparative evaluation (once you have a labelled paired audio/text CSV)
python -m speech_nlp.evaluate_baselines --dataset datasets/processed/paired_calls.csv --output speech_nlp/models/baseline_comparison.json
```

## Module Integration Contracts

| Module | Function | Output Keys |
| :--- | :--- | :--- |
| `speech_nlp/transcription.py` | `transcribe_audio(audio_path: str)` | `language`, `transcript`, `segments` |
| `speech_nlp/scam_classifier.py` | `classify_text(transcript: str)` | `text_risk_score`, `text_risk_level`, `text_reasons` |
| `audio_analysis/feature_extraction.py` | `extract_audio_features(audio_path: str, transcript: str = "")` | `duration_seconds`, `pitch_mean_hz`, `pitch_std_hz`, `rms_mean`, `pause_ratio`, `speech_rate_wpm` |
| `backend/risk_engine.py` | `calculate_final_risk(text_analysis: dict, audio_features: dict)` | `risk_score`, `risk_level`, `reasons` |

## Privacy & Security

- Audio processing runs locally during the prototype.
- Uploads are restricted to valid WAV files and capped at 25 MB (`MAX_UPLOAD_SIZE_MB`).
- Temporary WAV files are deleted immediately after processing inside `finally`.
- Raw audio and original filenames are never saved to SQLite or logged.
- Internal stack traces and private file paths are never returned to API clients.
