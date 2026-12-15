@echo off
setlocal
title DA3 - Kalibrasi Kamera Udara Checkerboard
cd /d "%~dp0Depth-Anything-3"

echo ============================================================================
echo   KALIBRASI KAMERA UDARA (CHECKERBOARD) -^> JSON KONFIGURASI DOME PORT
echo ============================================================================
echo Tips: Drag-and-drop folder berisi 30-50 foto checkerboard udara ke sini.
echo.

:ask_dir
set "IMG_DIR="
set /p "IMG_DIR=1. Path folder foto checkerboard udara: "
if not defined IMG_DIR goto ask_dir
set "IMG_DIR=%IMG_DIR:"=%"
if not exist "%IMG_DIR%" (
    echo [ERROR] Folder tidak ditemukan: "%IMG_DIR%"
    goto ask_dir
)

set "COLS=8"
set /p "COLS=2. Jumlah sudut dalam horizontal (cols) [Enter = 8]: "
if not defined COLS set "COLS=8"

set "ROWS=6"
set /p "ROWS=3. Jumlah sudut dalam vertikal (rows) [Enter = 6]: "
if not defined ROWS set "ROWS=6"

set "SQ_MM=25.0"
set /p "SQ_MM=4. Ukuran 1 kotak checkerboard dalam mm [Enter = 25.0]: "
if not defined SQ_MM set "SQ_MM=25.0"

set "OUT_JSON=..\configs\calib_rov.json"
set /p "OUT_JSON=5. Simpan file kalibrasi JSON ke [Enter = ..\configs\calib_rov.json]: "
if not defined OUT_JSON set "OUT_JSON=..\configs\calib_rov.json"
set "OUT_JSON=%OUT_JSON:"=%"

echo.
echo Menjalankan da3 dome-calibrate-air ...
".venv\Scripts\da3.exe" dome-calibrate-air "%IMG_DIR%" --cols %COLS% --rows %ROWS% --square-mm %SQ_MM% --out "%OUT_JSON%"

if errorlevel 1 (
    echo.
    echo [GAGAL] Kalibrasi gagal. Pastikan jumlah sudut dalam cols x rows benar.
    pause
    exit /b 1
)

echo.
echo ============================================================================
echo File kalibrasi tersimpan ke: %OUT_JSON%
echo Jangan lupa isi nilai decentering kubah (dome_center_m: [Cx, Cy, Cz])
echo dari hasil Calibmar tahap air sebelum menjalankan uji 3D bawah air!
echo ============================================================================
pause
