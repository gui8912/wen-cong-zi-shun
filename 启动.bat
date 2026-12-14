@echo off
setlocal
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
cd /d "%~dp0"

rem 端口可改：启动.bat 9801
set "PORT=9800"
if not "%~1"=="" set "PORT=%~1"

rem 解释器探测：环境变量 > 项目内 venv > 本机独立 OCR 环境（存在时） > PATH 里的 python
rem 服务台的预览/版面叠加/成稿对照也要 fitz/docx，不能只用"标准库解释器"启动。
set "PY="
if defined PDF2WORD_PYTHON set "PY=%PDF2WORD_PYTHON%"
if not defined PY if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "%~dp0venv\Scripts\python.exe" set "PY=%~dp0venv\Scripts\python.exe"
if not defined PY if exist "D:\OCR\env\Scripts\python.exe" set "PY=D:\OCR\env\Scripts\python.exe"
if not defined PY set "PY=python"

rem 本机权重目录（仅当目录真的存在才设）；别的机器不会命中，代码里不留绝对路径
if not defined PDF2WORD_MODELS_FALLBACK if exist "D:\OCR\models\PP-OCRv6" set "PDF2WORD_MODELS_FALLBACK=D:\OCR\models\PP-OCRv6"

echo WenCongZiShun - local PDF-to-Word workbench
echo Port %PORT%. Close this window to stop.
echo.

"%PY%" "%~dp0app\server.py" --port %PORT% --open
if errorlevel 1 (
  echo.
  echo Server exited with an error. Press any key to close.
  pause >nul
)
endlocal
