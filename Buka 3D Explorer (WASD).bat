@echo off
title DA3 - 3D Explorer (WASD)
cd /d "%~dp0Depth-Anything-3"
".venv\Scripts\da3.exe" explore
if errorlevel 1 pause
