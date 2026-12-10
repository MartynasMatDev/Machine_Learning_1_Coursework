#!/usr/bin/env bash
# Produkcinis paleidimas: paruošia Python aplinką, sukompiliuoja frontend'ą ir paleidžia FastAPI serverį,
# kuris pateikia ir API (/api), ir puslapį (/).
#
#   ./serve.sh                    # http://127.0.0.1:8000
#   HOST=0.0.0.0 PORT=8080 ./serve.sh
#   NO_BROWSER=1 ./serve.sh       # neatidaryti naršyklės
#   SKIP_BUILD=1 ./serve.sh       # naudoti jau sukompiliuotą frontend/dist
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
WORKERS="${WORKERS:-1}"
VENV="${VENV:-$ROOT/.venv}"
PY="$VENV/bin/python"

log() { printf '\033[1;36m▸ %s\033[0m\n' "$*"; }
die() { printf '\033[1;31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- Python
if [[ ! -x "$PY" ]]; then
  log "Kuriama Python aplinka ($VENV)"
  if command -v uv >/dev/null; then uv venv -q "$VENV"; else python3 -m venv "$VENV"; fi
fi
pip_install() {
  if command -v uv >/dev/null; then uv pip install -q --python "$PY" "$@"; else "$PY" -m pip install -q "$@"; fi
}
STAMP="$VENV/.nt-deps"
HASH="$(cat requirements.txt backend/requirements.txt | sha256sum | cut -d' ' -f1)"
if [[ ! -f "$STAMP" || "$(cat "$STAMP")" != "$HASH" ]]; then
  log "Diegiamos Python bibliotekos (pirmą kartą gali užtrukti)"
  "$PY" -c "import torch" 2>/dev/null || pip_install torch --index-url https://download.pytorch.org/whl/cpu
  pip_install -r requirements.txt -r backend/requirements.txt
  echo "$HASH" > "$STAMP"
fi
[[ -f models/main/nn_main.pt ]] || die "Nėra models/main/nn_main.pt — paleiskite: python run_all.py --skip-images"

# ---------------------------------------------------------------- Frontend
if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  command -v npm >/dev/null || die "Reikia Node.js 20+ (npm), arba SKIP_BUILD=1 su jau sukompiliuotu frontend/dist"
  pushd frontend >/dev/null
  if [[ ! -d node_modules || package-lock.json -nt node_modules/.package-lock.json ]]; then
    log "Diegiamos frontend bibliotekos"
    npm ci --no-audit --no-fund --loglevel=error
  fi
  log "Kompiliuojamas frontend"
  npm run build --silent
  popd >/dev/null
fi
[[ -f frontend/dist/index.html ]] || die "Nėra frontend/dist — paleiskite be SKIP_BUILD"

# ---------------------------------------------------------------- Serveris
URL="http://$([[ "$HOST" == "0.0.0.0" ]] && echo 127.0.0.1 || echo "$HOST"):$PORT"
if [[ "${NO_BROWSER:-0}" != "1" ]]; then
  (
    for _ in $(seq 1 120); do
      if curl -fsS "$URL/api/health" 2>/dev/null | grep -q '"ok"'; then
        if command -v xdg-open >/dev/null; then xdg-open "$URL" >/dev/null 2>&1
        elif command -v open >/dev/null; then open "$URL"; fi
        break
      fi
      sleep 1
    done
  ) &
fi
log "Serveris: $URL   (API dokumentacija: $URL/api/docs)"
exec "$PY" -m uvicorn backend.app.main:app --host "$HOST" --port "$PORT" --workers "$WORKERS" \
  --proxy-headers --no-server-header --log-level "${NT_LOG_LEVEL:-info}"
