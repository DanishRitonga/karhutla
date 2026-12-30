"""
Konfigurasi backend. Semua yang bisa berubah saat deploy (path data, repo
HuggingFace untuk model & dataset asli) diatur lewat environment variable,
supaya container yang sama bisa dipakai di localhost maupun di deployment
tanpa ubah kode.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))

# Grid statis (hasil ekstraksi dari prototype). Nanti bisa diganti file
# grid_cells.geojson asli dari pipeline pengolahan data.
GRID_PATH = DATA_DIR / "grid_data.json"

# Artefak prakiraan lokal yang dihasilkan prepare.sh di container start.
# predictor.py / weather.py membaca file ini DULU; HF hanya fallback kalau
# file lokal tidak ada (mis. belum pernah prepare di dev localhost).
LOCAL_PREDICTIONS_PATH = DATA_DIR / "predictions.parquet"
LOCAL_WEATHER_PATH = DATA_DIR / "weather_forecast.parquet"
LOCAL_WIND_DIR_PATH = DATA_DIR / "weather_wind_dir.parquet"

# ── Sumber data/model asli di HuggingFace (dipakai belakangan) ──────────
# Set env var ini setelah model & dataset di-upload ke HF Hub. Selama env
# var ini kosong, backend otomatis pakai mode simulasi (persis seperti
# prototype) supaya dashboard tetap bisa jalan tanpa model asli.
HF_DATASET_REPO = os.getenv("HF_DATASET_REPO", "")     # contoh: "username/karhutla-dataset"
HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "")          # contoh: "username/karhutla-risk-model"
HF_TOKEN = os.getenv("HF_TOKEN", "")                     # perlu kalau repo private

USE_REAL_DATA = bool(HF_DATASET_REPO)
USE_REAL_MODEL = bool(HF_MODEL_REPO)

# ── LLM / RAG (opsional) untuk AI Weekly Insight & Ask AI ───────────────
# Kosong = pakai ringkasan berbasis template (tetap akurat, deterministik,
# tanpa perlu API key). Isi GEMINI_API_KEY untuk ringkasan/jawaban dalam
# bahasa natural yang dihasilkan Gemini, dengan fallback otomatis ke template
# kalau panggilan API gagal (rate limit, network, dst).
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_BASE_URL = os.getenv(
    "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
)
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3-flash-preview")
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "low")
USE_LLM_SUMMARY = bool(GEMINI_API_KEY)

# ── Embedding lokal (fastembed) untuk RAG ────────────────────────────────
# Tidak butuh API key / kuota; model diunduh sekali ke cache.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))
FASTEMBED_CACHE_DIR = os.getenv("FASTEMBED_CACHE_DIR", "")

# Kalau diset, endpoint admin butuh header X-Admin-Key yang cocok.
# Kosong = endpoint tetap terbuka (nyaman untuk demo/dev), TAPI harus diisi
# sebelum deploy publik -- lihat README bagian "Keamanan endpoint admin".
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")

# CORS: origin frontend yang boleh akses backend ini
ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(",")
