@echo off
REM Double-click to install (first time only) and start the voice agent on Windows.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  py -3 -m venv .venv 2>nul || python -m venv .venv
)
call ".venv\Scripts\activate.bat"
python -m pip install --disable-pip-version-check -q -r requirements.txt
if not exist ".env" copy ".env.example" ".env" >nul
echo.
echo Starting server. Open http://localhost:8000 in Chrome or Edge, then press Start.
echo Press Ctrl+C in this window to stop.
start "" http://localhost:8000
python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
pause
