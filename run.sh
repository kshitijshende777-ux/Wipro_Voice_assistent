#!/usr/bin/env bash
# Install (first time) and start the voice agent on macOS/Linux.
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
[ -f .env ] || cp .env.example .env
echo "Open http://localhost:8000 and press Start"
exec uvicorn app.server:app --host 127.0.0.1 --port 8000
