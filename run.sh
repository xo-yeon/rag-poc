#!/bin/zsh
set -eu
cd -- "${0:A:h}"
exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
