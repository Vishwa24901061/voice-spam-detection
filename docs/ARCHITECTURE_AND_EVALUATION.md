# Architecture, Integration Contracts & Evaluation Notes

**Project Title:**  
*Polyphonic Anomaly Attribution via Prosodic-Semantic Divergence Heuristics for Real-Time Telephonic Threat Vector Interdiction*

---

## 1. System Architecture (MVP — Uploaded WAV Pipeline)

```text
React + Vite Dashboard (frontend/)
        │  multipart/form-data (field: "file")
        ▼
FastAPI Backend (backend/main.py)
   ├─ 1. Chunked size check (MAX_UPLOAD_SIZE_MB, default 25 MB)
   ├─ 2. RIFF/WAVE header + stdlib wave validation
   ├─ 3. Write temporary .wav (guaranteed cleanup in finally)
   ├─ 4. speech_nlp.transcription.transcribe_audio(path)     [faster-whisper base, CPU int8]
   ├─ 5. speech_nlp.scam_classifier.classify_text(transcript) [TF-IDF + Logistic Regression + rules]
   ├─ 6. audio_analysis.feature_extraction.extract_audio_features(path, transcript)
   │        ├─ noise_reduction.reduce_noise()  (DC removal + 80–3800 Hz bandpass)
   │        ├─ vad.detect_speech_activity()    (adaptive RMS energy VAD)
   │        └─ librosa.yin()                   (65–400 Hz pitch estimation)
   ├─ 7. backend.risk_engine.calculate_prosodic_anomaly() & calculate_final_risk()
   └─ 8. SQLite persistence (backend/db.sqlite3 — JSON result only, no raw audio)
        │
        ▼
JSON AnalysisResponse → Displayed verbatim in React Dashboard
```

## 2. Module Integration Contracts

| Module | Function Signature | Output JSON Keys |
| :--- | :--- | :--- |
| `speech_nlp/transcription.py` | `transcribe_audio(audio_path: str) -> dict` | `language`, `transcript`, `segments[{start, end, text}]` |
| `speech_nlp/scam_classifier.py` | `classify_text(transcript: str) -> dict` | `text_risk_score`, `text_risk_level`, `text_reasons` |
| `audio_analysis/feature_extraction.py` | `extract_audio_features(audio_path: str, transcript: str = "") -> dict` | `duration_seconds`, `pitch_mean_hz`, `pitch_std_hz`, `rms_mean`, `pause_ratio`, `speech_rate_wpm` |
| `backend/risk_engine.py` | `calculate_final_risk(text_analysis: dict, audio_features: dict) -> dict` | `risk_score`, `risk_level`, `reasons` |

All contracts are enforced at runtime using Pydantic v2 models in `backend/schemas.py`. If a module is missing or a dependency fails to import, the backend returns HTTP `503`. If a module returns data violating its contract, the backend returns HTTP `502`.

## 3. Baseline Risk Engine Design

$$\text{Risk Index} = (0.75 \times \text{Text Risk Score}) + (0.25 \times \text{Prosodic Anomaly Score})$$

- **Default Tier Thresholds:** `LOW < 0.40`, `MEDIUM: 0.40–0.6999`, `HIGH >= 0.70`.
- **Prosodic Normalisation:** Linear deviation outside broad conversational reference bands (`speech_rate_wpm: 100–170`, `pitch_std_hz: 15–65 Hz`, `pause_ratio: 0.10–0.40`, `rms_mean: 0.015–0.12`). Missing/silent/unvoiced signals are skipped rather than penalised.
- **Fairness & Ethics Safeguard:** Even with maximum prosodic anomaly (`1.0`), a benign transcript (`text_risk_score = 0.0`) yields `0.25` (`LOW`). Unusual pitch, energy, pauses, or speaking rate **never** independently prove fraud or deception.
- **High-Severity Semantic Floor:** Conversely, calm audio (`prosodic_anomaly_score = 0.0`) never downgrades an active OTP/UPI PIN/ATM PIN/CVV/password disclosure request (`>= 0.85`, `HIGH`) or bank impersonation paired with a credential request or urgent financial threat (`>= 0.92`, `HIGH`, flagged as `CRITICAL WARNING`) to `MEDIUM`. Protective warnings (e.g., *"we will never ask for your OTP"*) are analysed clause-by-clause and remain `LOW` (capped at `0.20` when purely protective).
- **Dashboard Alert Tiers:** `HIGH` displays a red critical alert with a short Web Audio API buzzer, **Mute / Unmute**, and **Acknowledge** controls; `MEDIUM` shows an orange warning with no buzzer; `LOW` shows a normal green status.
- **Experimental Status:** Both weights and reference bands are **initial uncalibrated baselines** to be benchmarked against a trained fusion classifier once labelled real-world audio data is available.

## 4. Recorded Experimental & Smoke-Test Results

### 4.1 Baseline NLP Classifier (`speech_nlp/models/evaluation_metrics.json`)

> **WARNING:** Measured strictly on `datasets/processed/synthetic_dev_dataset.csv` (**synthetic development data only** — not real-world collected phone calls).

| Metric | Value |
| :--- | :---: |
| Dataset rows (raw / after near-dup check) | 120 / 120 |
| Stratified split (train / held-out test) | 90 / 30 |
| Accuracy | `0.8667` |
| Precision | `0.8235` |
| Recall | `0.9333` |
| F1-score | `0.8750` |
| False-positive rate (FPR) | `0.2000` |
| Confusion Matrix (`TN, FP, FN, TP`) | `12, 3, 1, 14` |

**Academic Discussion Point:** All 3 false positives reflect legitimate security/work phrasing overlapping with scam vocabulary (a known trade-off of small-sample TF-IDF models). Adding larger, lawfully collected, deduplicated datasets and experimenting with negation features or transformer embeddings should be evaluated next.

### 4.2 Real End-to-End Pipeline Smoke Test (Local Windows TTS WAVs)

Executed with zero mocks (`faster-whisper` `base` CPU `int8` + trained TF-IDF/LR model + Librosa/YIN/VAD + Risk Engine + SQLite round-trip):

| Synthetic TTS Sample | Transcript (Whisper `base`) | Text Risk | Prosodic Anomaly | Final Score | Level | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `scam_test.wav` | *"Hello this is the Fraud Department at your bank. Please read back the 6-digit OTP sent to your phone immediately or your account will be blocked."* | `0.9200` | `0.0000` | `0.9200` | `HIGH` | 10,309 ms (cold) |
| `benign_test.wav` | *"Hi, can we move our project review meeting from 3 o'clock to 4.30 tomorrow afternoon? Thanks for sending the slides."* | `0.3668` | `0.0000` | `0.2751` | `LOW` | 2,772 ms (warm) |

## 5. Known Limitations & Future Evaluation Protocol

1. **No Live-Call Interception:** MVP supports uploaded `.wav` files only.
2. **Dataset Scope:** Synthetic English-only text dataset; lacks real telephonic compression artefacts, background noise, diverse accents, and code-switching.
3. **Unvalidated Fusion:** Acoustic-plus-semantic weighting has not yet been experimentally compared against text-only and audio-only baselines on labelled paired audio/transcript recordings.
4. **Recommended Phase 9 Experiment (Once Consented Data Is Collected):**
   - Run the comparative harness implemented in `speech_nlp/evaluate_baselines.py`:
     ```powershell
     python -m speech_nlp.evaluate_baselines --dataset datasets/processed/paired_calls.csv --output speech_nlp/models/baseline_comparison.json
     ```
   - Compares **Text-only** (TF-IDF + LR), **Audio-only** (scaled prosodic LR), **Weighted Fusion** (`backend.risk_engine`), and **Trained Fusion** (out-of-fold text probability + scaled prosodic features) on the exact same deduplicated stratified test split.
   - Report Accuracy, Precision, Recall, F1, Confusion Matrix, and False-Positive Rate with confidence intervals or k-fold cross-validation.
   - Evaluate robustness across SNR noise levels and Whisper transcription error rates (WER).

## 6. Environment & Compatibility Notes (Windows)

- Pinned `ctranslate2==4.6.0` in `speech_nlp/requirements.txt` because `ctranslate2==4.9.4` caused a native Windows access violation inside `WhisperModel.__init__`.
- Defaulted `WHISPER_VAD_FILTER=false` in `speech_nlp/transcription.py` because `faster-whisper`'s internal Silero VAD imports `onnxruntime`, which triggered a native Windows access violation alongside `ctranslate2`. Energy-based VAD runs separately in `audio_analysis/vad.py`.
