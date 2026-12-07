#!/usr/bin/env bash
set -euo pipefail

# Lightweight local SearXNG launcher strictly for the local Qwen4-35B-A3B OpenCode agent.
# Does NOT run automatically on boot or pollute global services; start/stop on demand.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SEARXNG_DIR="${PROJECT_ROOT}/searxng-data"
CONTAINER_NAME="qwen4-searxng"
PORT="${SEARXNG_PORT:-8888}"

ACTION="${1:-start}"

write_settings() {
    mkdir -p "${SEARXNG_DIR}"
    local secret_key
    secret_key="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
    cat > "${SEARXNG_DIR}/settings.yml" << EOF
use_default_settings: true

general:
  instance_name: "Qwen4 Local SearXNG"
  debug: false

server:
  port: 8080
  bind_address: "0.0.0.0"
  secret_key: "${secret_key}"
  limiter: false
  image_proxy: false

search:
  safe_search: 0
  autocomplete: ""
  default_lang: "en"
  formats:
    - html
    - json
EOF
    echo "[setup_searxng] Generated ${SEARXNG_DIR}/settings.yml (JSON output enabled)"
}

case "${ACTION}" in
    init)
        write_settings
        ;;
    start)
        if [[ ! -f "${SEARXNG_DIR}/settings.yml" ]]; then
            write_settings
        fi
        if ! command -v docker >/dev/null 2>&1; then
            echo "[setup_searxng] ERROR: docker not found. Install docker or run SearXNG manually on 127.0.0.1:${PORT}." >&2
            exit 1
        fi
        if docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
            echo "[setup_searxng] ${CONTAINER_NAME} is already running on http://127.0.0.1:${PORT}"
            exit 0
        fi
        docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
        docker run -d \
            --name "${CONTAINER_NAME}" \
            -p "127.0.0.1:${PORT}:8080" \
            -v "${SEARXNG_DIR}/settings.yml:/etc/searxng/settings.yml:ro" \
            --memory=256m \
            --cpus=1 \
            searxng/searxng:latest >/dev/null
        echo "[setup_searxng] Started ${CONTAINER_NAME} on http://127.0.0.1:${PORT} (bound to loopback only, 256MB cap)"
        echo "[setup_searxng] Test JSON API: curl -s 'http://127.0.0.1:${PORT}/search?q=test&format=json' | jq '.results[0].title'"
        ;;
    stop)
        if command -v docker >/dev/null 2>&1; then
            docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
            echo "[setup_searxng] Stopped ${CONTAINER_NAME}"
        fi
        ;;
    status)
        if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
            echo "[setup_searxng] RUNNING on http://127.0.0.1:${PORT}"
        else
            echo "[setup_searxng] STOPPED"
        fi
        ;;
    *)
        echo "Usage: $0 {init|start|stop|status}"
        exit 1
        ;;
esac
