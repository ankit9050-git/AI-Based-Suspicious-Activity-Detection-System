@echo off
setlocal

set "PY_EXE=C:\Users\ankit\anaconda3\envs\tfgpu\python.exe"

if not exist "%PY_EXE%" (
  echo [ERROR] tfgpu python not found at:
  echo %PY_EXE%
  pause
  exit /b 1
)

cd /d "%~dp0"
"%PY_EXE%" app.py

if errorlevel 1 (
  echo.
  echo [ERROR] App failed to start.
  pause
  exit /b 1
)
