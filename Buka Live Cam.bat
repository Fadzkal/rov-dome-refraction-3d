@echo off
title DA3 - Live Cam
cd /d "%~dp0Depth-Anything-3"
".venv\Scripts\da3.exe" live-cam
if errorlevel 1 pause
