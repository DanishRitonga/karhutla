#!/usr/bin/env sh
set -e

# Tarik data 2023 + checkpoint model lalu proses jadi parquet lokal
# (predictions.parquet, weather_forecast.parquet) sebelum server start.
echo "==> prepare.sh: menyiapkan artefak prakiraan..."
/app/prepare.sh

if [ ! -f "rag/index/rag_index.json" ]; then
  echo "==> Building RAG index before start (local fastembed)..."
  python -m rag.main build || echo "WARN: RAG index build failed; starting without regulation context."
else
  echo "==> RAG index already exists, skipping build."
fi

if [ -n "${GEMINI_API_KEY:-}" ]; then
  echo "==> Warming fastembed model..."
  python -c "from rag.embeddings import LocalEmbedder; LocalEmbedder()" \
    || echo "WARN: fastembed warmup failed; model will download on first request."
fi

exec uvicorn main:app --host 0.0.0.0 --port "${PORT:-7860}"