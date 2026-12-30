# RAG Gemini untuk dokumen di rag/context

Implementasi ini membuat pipeline RAG sederhana:
- ekstraksi teks PDF dari `rag/context`
- chunking teks
- embedding lokal via `fastembed` (`intfloat/multilingual-e5-small`)
- retrieval top-k dengan cosine similarity
- jawaban akhir menggunakan model chat Gemini (`gemini-3-flash-preview`, thinking level `low`)

## Prasyarat

- Python 3.12+
- Environment variable `GEMINI_API_KEY` sudah diset (hanya untuk chat; build/retrieve index tidak butuh)
- Paket Python:

```bash
pip install pypdf fastembed
```

Untuk deploy ke Hugging Face Space via git, file PDF konteks sebaiknya lewat Git LFS.
Script deploy `scripts/deploy_space.sh` sekarang akan stop otomatis kalau `git-lfs` belum terpasang.

## Menjalankan

Dari root project:

```bash
python -m rag.main build
```

Tanya ke sistem RAG:

```bash
python -m rag.main ask "Apa kewajiban perusahaan sawit terkait pencegahan karhutla?"
```

Lihat chunk retrieval saja:

```bash
python -m rag.main retrieve "Apa sanksi pidana pembakaran hutan?"
```

Jalankan banyak pertanyaan dari file `.txt` (satu pertanyaan per baris):

```bash
python -m rag.main batch --input-file rag/questions.txt
```

Contoh siap pakai tersedia di `rag/questions_example.txt`.

Atau dari file `.csv` (dengan kolom `question`):

```bash
python -m rag.main batch --input-file rag/questions.csv --output-file rag/output/hasil.csv
```

## Opsi penting

- `--index-file`: lokasi file index JSON (default: `rag/index/rag_index.json`)
- `--embedding-model`: default `intfloat/multilingual-e5-small`
- `--embedding-dim`: dimensi embedding (default 384)
- `--generation-model`: default `gemini-3-flash-preview`
- `--thinking-level`: level thinking Gemini (default `low`)
- `--top-k`: jumlah chunk yang diambil (default 5)
- `--rebuild`: paksa build index ulang saat `ask`
- `batch --input-file`: proses pertanyaan massal dari `.txt`/`.csv`
- `batch --question-column`: nama kolom pertanyaan untuk input CSV
