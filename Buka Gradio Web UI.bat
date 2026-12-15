@echo off
title DA3 - Gradio Web UI
cd /d "%~dp0Depth-Anything-3"
start "" /b cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:7860"
".venv\Scripts\da3.exe" gradio --model-dir depth-anything/DA3-SMALL
if errorlevel 1 pause
