#!/usr/bin/env bash
# Kūrimo režimas: FastAPI su --reload (:8000) + Vite dev serveris su karštu perkrovimu (:5173).
#   ./dev.sh        → atidarykite http://localhost:5173
set -euo pipefail
cd "$(dirname "$0")"
PY="${VENV:-$PWD/.venv}/bin/python"
[[ -x "$PY" ]] || { echo "Pirmiausia paleiskite ./serve.sh (sukuria .venv)"; exit 1; }
[[ -d frontend/node_modules ]] || (cd frontend && npm ci --no-audit --no-fund --loglevel=error)

API_PORT="${API_PORT:-8000}"
"$PY" -m uvicorn backend.app.main:app --host 127.0.0.1 --port "$API_PORT" --reload --reload-dir backend &
API_PID=$!
trap 'kill $API_PID 2>/dev/null || true' EXIT INT TERM
cd frontend
NT_API_URL="http://127.0.0.1:$API_PORT" npm run dev -- --host 127.0.0.1
