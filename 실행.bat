@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo 처음 실행이라 준비합니다. 몇 분 걸릴 수 있습니다.
  uv venv .venv --python 3.12 || goto :bad
  uv pip install --python .venv\Scripts\python.exe -r requirements.txt || goto :bad
)
.venv\Scripts\python.exe -m headcast.server
if errorlevel 1 pause
exit /b
:bad
echo 준비하지 못했습니다. uv가 설치되어 있는지 확인해 주세요.
pause
