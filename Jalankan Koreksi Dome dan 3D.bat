@echo off
setlocal
title DA3 - Koreksi Dome Port dan Rekonstruksi 3D
cd /d "%~dp0Depth-Anything-3"

echo ============================================================================
echo   DA3-SMALL : KOREKSI REFRAKSI DOME PORT DAN REKONSTRUKSI 3D BAWAH AIR
echo ============================================================================
echo Tips: Anda bisa drag-and-drop file video atau folder dari File Explorer ke sini.
echo.

:ask_input
set "INPUT_PATH="
set /p "INPUT_PATH=1. Path video (.mp4/.avi) atau folder gambar: "
if not defined INPUT_PATH goto ask_input
set "INPUT_PATH=%INPUT_PATH:"=%"
if not exist "%INPUT_PATH%" (
    echo [ERROR] Path tidak ditemukan: "%INPUT_PATH%"
    goto ask_input
)

set "CALIB_PATH=..\configs\dome_calib_template.json"
if exist "..\configs\calib_rov.json" set "CALIB_PATH=..\configs\calib_rov.json"
echo.
set "USER_CALIB="
set /p "USER_CALIB=2. File kalibrasi .json / cameras.txt [Enter = %CALIB_PATH%]: "
if defined USER_CALIB set "CALIB_PATH=%USER_CALIB:"=%"
if not exist "%CALIB_PATH%" (
    echo [ERROR] File kalibrasi tidak ditemukan: "%CALIB_PATH%"
    pause
    exit /b 1
)

echo.
echo 3. Pilih Mode Pengujian:
echo    [1] Uji 2D saja (--rectify-only, tanpa 3D - cocok untuk Data 1)
echo    [2] Uji 3D Air-1 saja (koreksi dome + scene.glb)
echo    [3] Uji 3D Lengkap: Air-1 vs Air-0 (--compare-raw, default)
set "MODE_CHOICE="
set /p "MODE_CHOICE=   Pilih [1/2/3, Enter = 3]: "
if not defined MODE_CHOICE set "MODE_CHOICE=3"

set "Z_REF=1.0"
set /p "Z_REF=4. Jarak fokus acuan Z_ref meter [0.5 / 1.0 / 1.5, Enter = 1.0]: "
if not defined Z_REF set "Z_REF=1.0"

set "FPS_VAL=1.0"
set /p "FPS_VAL=5. Sampling FPS jika input berupa video [Enter = 1.0]: "
if not defined FPS_VAL set "FPS_VAL=1.0"

set "MAX_FRAMES=20"
set /p "MAX_FRAMES=6. Maksimal frame diolah CPU [15-30 disarankan, Enter = 20]: "
if not defined MAX_FRAMES set "MAX_FRAMES=20"

set "PROC_RES=336"
if not "%MODE_CHOICE%"=="1" (
    set /p "PROC_RES=7. Resolusi proses DA3 [336 cepat CPU / 504 detail, Enter = 336]: "
)
if not defined PROC_RES set "PROC_RES=336"

set "RUN_NAME="
set /p "RUN_NAME=8. Nama folder hasil (kosongkan = otomatis timestamp): "
if defined RUN_NAME set "RUN_NAME=%RUN_NAME:"=%"

set "EXTRA_FLAGS="
if "%MODE_CHOICE%"=="1" set "EXTRA_FLAGS=--rectify-only"
if "%MODE_CHOICE%"=="3" set "EXTRA_FLAGS=--compare-raw"

echo.
echo ----------------------------------------------------------------------------
echo Menjalankan da3 dome-recon ...
echo Input     : "%INPUT_PATH%"
echo Kalibrasi : "%CALIB_PATH%"
echo Mode      : %MODE_CHOICE% (%EXTRA_FLAGS%) ^| Z_ref=%Z_REF%m ^| Res=%PROC_RES% ^| Max=%MAX_FRAMES%
echo ----------------------------------------------------------------------------
echo.

if defined RUN_NAME (
    ".venv\Scripts\da3.exe" dome-recon "%INPUT_PATH%" --calib "%CALIB_PATH%" --fps %FPS_VAL% --max-frames %MAX_FRAMES% --process-res %PROC_RES% --z-ref %Z_REF% --run-name "%RUN_NAME%" %EXTRA_FLAGS%
) else (
    ".venv\Scripts\da3.exe" dome-recon "%INPUT_PATH%" --calib "%CALIB_PATH%" --fps %FPS_VAL% --max-frames %MAX_FRAMES% --process-res %PROC_RES% --z-ref %Z_REF% %EXTRA_FLAGS%
)

if errorlevel 1 (
    echo.
    echo [GAGAL] Proses berhenti dengan error. Periksa pesan di atas.
    pause
    exit /b 1
)

echo.
echo ============================================================================
echo Selesai! Semua hasil tersimpan di: workspace\dome_runs\
echo  - Gambar 2D Air-0 vs Air-1 : ...\air1_rectified\previews\compare_*.jpg
echo  - Model 3D (.glb)          : ...\air1_rectified\scene.glb
echo  - Laporan waktu dan metrik : ...\run_report.json
echo ============================================================================
echo.

if not "%MODE_CHOICE%"=="1" (
    set "OPEN_WEB="
    set /p "OPEN_WEB=Buka Web 3D Explorer sekarang? [Y/N, Enter = N]: "
    if not defined OPEN_WEB set "OPEN_WEB=N"
    if /i "%OPEN_WEB%"=="Y" (
        ".venv\Scripts\da3.exe" explore
    )
)
pause
