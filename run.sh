#!/bin/zsh
set -eu
cd -- "${0:A:h}"

.venv/bin/python -m uvicorn rag.api:app --host 127.0.0.1 --port 8000 &
api_pid=$!
trap 'kill "$api_pid" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for attempt in {1..40}; do
    if curl --fail --silent --max-time 1 http://127.0.0.1:8000/health >/dev/null; then
        break
    fi
    if ! kill -0 "$api_pid" 2>/dev/null; then
        exit 1
    fi
    sleep 0.25
done
curl --fail --silent --show-error http://127.0.0.1:8000/health >/dev/null
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
