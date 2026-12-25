# Multi-stage build: builds React frontend and serves it via FastAPI + Whisper + Librosa

# Stage 1: Build React + Vite frontend
FROM node:20-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python 3.11 backend + ML/audio pipeline + built frontend
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    PORT=8000

WORKDIR /app

# System audio library required by soundfile/librosa
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./backend/requirements.txt
COPY speech_nlp/requirements.txt ./speech_nlp/requirements.txt
COPY audio_analysis/requirements.txt ./audio_analysis/requirements.txt

RUN pip install --no-cache-dir -r backend/requirements.txt \
    -r speech_nlp/requirements.txt \
    -r audio_analysis/requirements.txt

COPY backend/ ./backend/
COPY speech_nlp/ ./speech_nlp/
COPY audio_analysis/ ./audio_analysis/
COPY datasets/ ./datasets/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
