# Panduan Cepat Uji Koreksi Refraksi Dome Port & 3D (ROV)

Lokasi kerja utama: folder root repositori ini (`rov-dome-refraction-3d`).

---

## Shortcut Siap Klik (Windows)

| File Shortcut | Fungsi |
| :--- | :--- |
| **`Kalibrasi Udara Checkerboard.bat`** | Menghitung intrinsik lensa udara (`fx, fy, cx, cy, k1, k2, p1, p2`) dari foto checkerboard darat jika belum memakai Calibmar. |
| **`Jalankan Koreksi Dome dan 3D.bat`** | Menu interaktif (cukup *drag-and-drop* video/folder + file kalibrasi) untuk **Uji 2D (`--rectify-only`)**, **Uji 3D `Air-1`**, atau **Perbandingan `Air-1` vs `Air-0` (`--compare-raw`)**. |
| **`Buka 3D Explorer (WASD).bat`** | Membuka Web 3D Explorer (`http://127.0.0.1:8090`) untuk menjelajahi semua hasil `scene.glb` secara interaktif (`W A S D`, `Space/C`, *mouse drag*, `Top Map POV`, serta tombol `Elevation (V)` untuk peta warna ketinggian Merah–Kuning–Hijau–Biru). |
| **`Buka Live Cam.bat`** | Pratinjau depth real-time webcam (`3–6 FPS` di CPU) + snap keyframe (`SPACE`) -> `R` untuk 3D cepat. |
| **`Buka Gradio Web UI.bat`** | Studio Web upload foto/video cepat (hindari ratusan foto sekaligus di CPU; ideal 5–20 foto). |

---

## Alur Singkat dari Data Kolam hingga Hasil

### 1. Siapkan File Kalibrasi (`calib_rov.json` atau `cameras.txt`)
- **Jika pakai Calibmar (disarankan untuk dapat $C_d$):**
  1. Tahap 1 Calibmar: masukkan 30–50 foto checkerboard **udara**.
  2. Tahap 2 Calibmar: masukkan hasil udara + data kubah BlueROV2 (`n_air=1.0`, `n_glass=1.490`, `n_water=1.333`, `radius` & `thickness` kubah) + 30–50 foto checkerboard **air** untuk mendapatkan pergeseran pusat lensa $C_d = (c_x, c_y, c_z)$.
  3. Simpan hasilnya ke file konfigurasi (boleh pakai format `cameras.txt` dari Refractive COLMAP, atau salin angkanya ke template [`configs/dome_calib_template.json`](configs/dome_calib_template.json) dan simpan sebagai `configs/calib_rov.json`).
- Jika baru mau kalibrasi udara saja dulu:
  - Klik `Kalibrasi Udara Checkerboard.bat` dan *drag-and-drop* folder foto checkerboard darat.

---

### 2. Jalankan Uji via Shortcut `.bat` atau Perintah Terminal
*(Jika lewat terminal, buka PowerShell lalu masuk ke subfolder `Depth-Anything-3`)*

#### A. Uji Kelurusan 2D (`Data 1` — jarak 0,5 m / 1,0 m / 1,5 m)
- Lewat shortcut: klik `Jalankan Koreksi Dome dan 3D.bat` → pilih mode **`[1]` Uji 2D saja** → isi `Z_ref` sesuai jarak (`0.5`, `1.0`, atau `1.5`).
- Atau lewat CLI:
  ```powershell
  .\.venv\Scripts\da3.exe dome-recon "PATH_VIDEO_ATAU_FOLDER" --calib "..\configs\calib_rov.json" --z-ref 1.0 --rectify-only --run-name uji2d_1m
  ```

#### B. Uji 3D `Air-1` + Pembanding `Air-0` (`Data 2` Kubus & `Data 3` Kolam)
- Lewat shortcut: klik `Jalankan Koreksi Dome dan 3D.bat` → pilih mode **`[3]` Perbandingan Lengkap (`Air-1` vs `Air-0`)**.
- Atau lewat CLI:
  ```powershell
  .\.venv\Scripts\da3.exe dome-recon "PATH_VIDEO_KOLAM.mp4" --calib "..\configs\calib_rov.json" --fps 1.0 --max-frames 20 --process-res 336 --z-ref 1.0 --compare-raw --run-name kubus_take1
  ```
- **Rekomendasi aman CPU laptop:**
  - `--max-frames`: **`15` – `25`** frame (jangan 100+ sekaligus di CPU agar tidak memakan puluhan menit).
  - `--process-res`: **`336`** untuk uji cepat (~5–15 detik), atau **`504`** untuk detail lebih rapat di run final Bab IV.
  - Jika sudut foto terlihat ada pinggir hitam melengkung setelah koreksi, tambahkan `--focal-scale 1.1`, gunakan `--auto-focal-scale` untuk mencari skala fokus virtual optimal ($s^*$) otomatis, atau naikkan `--crop-margin-pct 7`.
  - Jika membaca file `cameras.txt` yang memakai radius luar kubah (bukan radius dalam), tambahkan `--radius-type outer`.

#### C. Uji 3D `Darat` (Udara Bebas Bias — `Data 2` di Darat)
Untuk video kubus di darat (tanpa air & koreksi kubah), jalankan langsung lewat `da3`:
```powershell
.\.venv\Scripts\da3.exe auto "PATH_VIDEO_DARAT.mp4" --model-dir depth-anything/DA3-SMALL --device cpu --fps 1.0 --process-res 336 --export-format glb-mini_npz --export-dir workspace\dome_runs\kubus_darat
```

---

### 3. Di Mana Semua Hasil Disimpan & Cara Membukanya
Setiap eksekusi tersimpan rapi di `Depth-Anything-3\workspace\dome_runs\<nama_uji>\`:

- **Gambar Perbandingan 2D (`Air-0` vs `Air-1`):**
  `air1_rectified\previews\compare_0000.jpg` (buka langsung lewat File Explorer).
- **Model 3D Interaktif Web (`WASD`, `Top Map POV`, `Depth Maps`):**
  Klik **`Buka 3D Explorer (WASD).bat`**, lalu di dropdown kiri atas pilih `dome_runs/<nama_uji>/air1_rectified` dan bandingkan dengan `dome_runs/<nama_uji>/air0_raw`.
- **Viewer Desktop Open3D:**
  `.\.venv\Scripts\da3.exe view workspace\dome_runs\<nama_uji>\air1_rectified\scene.glb`
- **Laporan Waktu CPU & Statistik:**
  `run_report.json` (berisi waktu koreksi, waktu inferensi `DA3-SMALL`, `mean_conf`, `K_virtual`, dan residual LUT).
- **Tabel Data & Grafik Otomatis (Siap Buka di Excel / Bab IV):**
  Folder `reports_csv\`:
  - `00_statistik_koreksi_lut.csv`, `00b_sensitivitas_optik_dome.csv` (profil warp Inverse LUT + sensitivitas parameter $Z_{\text{ref}}$, desenter $C_d$, ketebalan, $n_w$, dan skala optimal $s^*$)
  - `01_ringkasan_perbandingan.csv` (ringkasan `Air-0` vs `Air-1`: jumlah titik, confidence, focal, RANSAC RMS, kurvatur radial $\kappa$, sudut, waktu CPU)
  - `02_detail_per_frame.csv` (statistik depth, confidence, focal, & posisi kamera tiap frame)
  - `03_evaluasi_bidang_ransac.csv` (bidang datar RANSAC: jumlah inlier, RMS ternormalisasi, $\kappa$, vektor normal, & sudut antar-bidang)
  - `chart_00`..`chart_05`: grafik otomatis termasuk sensitivitas optik (`chart_00b`), ringkasan (`chart_01..04`), dan peta deviasi *planarity* 3D (`chart_05`)
  *(Untuk menghitung ulang CSV & chart: `.\.venv\Scripts\da3.exe dome-eval workspace\dome_runs\<nama_uji>`; untuk kelurusan 2D checkerboard Data 1 + chart: `.\.venv\Scripts\da3.exe dome-eval-2d <folder_raw> <folder_rect> --cols 8 --rows 6`)*
- **Data Array Mentah Depth/Conf/Pose:**
  `air1_rectified\exports\mini_npz\results.npz` (dan `air0_raw\exports\mini_npz\results.npz`).
