#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

PORT="${1:-8501}"
echo "Menjalankan dashboard lokal di http://localhost:${PORT}"
echo "Tekan Ctrl+C untuk menghentikan dashboard."

if [[ -x "$PROJECT_DIR/.venv/bin/streamlit" ]]; then
  STREAMLIT_BIN="$PROJECT_DIR/.venv/bin/streamlit"
elif command -v streamlit >/dev/null 2>&1; then
  STREAMLIT_BIN="$(command -v streamlit)"
else
  echo "Error: streamlit tidak ditemukan di .venv/bin/streamlit maupun PATH." >&2
  echo "Jalankan 'pip install -r requirements.txt' terlebih dahulu." >&2
  exit 1
fi

exec "$STREAMLIT_BIN" run "$PROJECT_DIR/dashboard/app.py" \
  --server.address localhost \
  --server.port "$PORT" \
  --server.headless true
