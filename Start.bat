@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || python -m venv .venv || goto fail
)
if not exist ".venv\studio-ready" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
  echo ready > ".venv\studio-ready"
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check Python 3.12 and your internet connection. See README.md.
pause
exit /b 1
