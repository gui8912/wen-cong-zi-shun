@echo off
setlocal
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
cd /d "%~dp0"

rem 解释器探测：环境变量 > 项目内 venv > PATH 里的 python
set "PY="
if defined PDF2WORD_PYTHON set "PY=%PDF2WORD_PYTHON%"
if not defined PY if exist "%~dp0..\.venv\Scripts\python.exe" set "PY=%~dp0..\.venv\Scripts\python.exe"
if not defined PY if exist "%~dp0..\venv\Scripts\python.exe" set "PY=%~dp0..\venv\Scripts\python.exe"
if not defined PY set "PY=python"

rem 本机独立 OCR 环境的兜底（仅当该目录真的存在）；别的机器不会命中
if not defined PDF2WORD_PYTHON_FALLBACK if exist "D:\OCR\env\Scripts\python.exe" set "PDF2WORD_PYTHON_FALLBACK=D:\OCR\env\Scripts\python.exe"

echo Starting PDF to Word workbench ...
"%PY%" "%~dp0server.py" --port 9800 --open
if errorlevel 1 (
  echo.
  echo Server exited with an error. Press any key to close.
  pause >nul
)
endlocal
