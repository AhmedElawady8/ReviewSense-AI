@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto check
py -3.12 -m venv .venv
if not errorlevel 1 goto check
if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" (
  "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m venv .venv
)
if not exist "%PY%" (
  echo Please install Python 3.12 for Windows.
  pause
  exit /b 1
)
:check
if exist ".venv\ready.txt" goto launch
"%PY%" -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 goto fail
echo ready>.venv\ready.txt
:launch
if not exist "data\processed\reviews.csv.gz" (
  "%PY%" prepare_data.py
  if errorlevel 1 goto fail
)
"%PY%" -m streamlit run app.py --server.headless=false
if errorlevel 1 goto fail
exit /b 0
:fail
echo ReviewSense stopped. Please check the message above.
pause
exit /b 1
