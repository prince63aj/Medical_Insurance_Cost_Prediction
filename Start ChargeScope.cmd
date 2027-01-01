@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Follow the first-time setup in README.md before launching ChargeScope.
  pause
  exit /b 1
)
if not exist "frontend\dist\index.html" (
  pushd frontend
  call npm.cmd ci && call npm.cmd run build
  if errorlevel 1 (
    pause
    exit /b 1
  )
  popd
)
".venv\Scripts\python.exe" serve_ui.py --open
if errorlevel 1 pause
