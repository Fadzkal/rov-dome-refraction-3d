# ROV Dome-Port 3D Reconstruction (`rov-dome-refraction-3d`)

Pipeline rekonstruksi 3D bawah air monokular dan multi-view dengan **koreksi refraksi *dome port* sferis 3-medium** (*udara → kaca akrilik dome → air*) di ruang gambar (*image space*), terintegrasi langsung dengan mesin kedalaman neural **Depth Anything 3 (`DA3-SMALL`)** serta modul evaluasi kuantitatif 2D/3D otomatis.

![Arsitektur Sistem ROV Dome-Port 3D](arsitektur_sistem_ieee_id.png)

---

## Fitur Utama

1. **Kalibrasi & Pemodelan Fisik *Dome Port* 3-Medium (`dome_refraction.py`):**
   - Mendukung kalibrasi kamera udara berbasis papan catur (`da3 dome-calibrate-air`) dan pembacaan format **JSON** maupun **`cameras.txt` Calibmar / Refractive COLMAP** (`SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, `OPENCV`, `OPENCV_FISHEYE`).
   - *Ray tracing* 3D Hukum Snellius melewati dua antarmuka bola dengan **desenter posisi lensa $\mathbf{C}_d = (c_x, c_y, c_z)$** dan distorsi lensa.
   - Solver pembalik **Inverse LUT** berbasis *fixed-point iteration* menuju kamera *pinhole* virtual ($\mathbf{K}_{\text{virtual}}$) + `cv2.remap` interaktif, dilengkapi pencari **skala fokus virtual optimal ($s^*$)** (`--auto-focal-scale`) serta kurva **sensitivitas parameter optik** ($Z_{\text{ref}}, \Delta C_d, \Delta t_g, n_w$).
2. **Rekonstruksi 3D & Komparasi Terisolasi Before/After (`da3 dome-recon`):**
   - Menjalankan jalur **`Air-1`** (citra terkoreksi refraksi dome port) dan **`Air-0`** (citra mentah tanpa koreksi via `--compare-raw`) pada frame yang sama.
   - Dilengkapi filter *pose outlier* kamera 180° (`detect_pose_outliers`) serta perataan lantai otomatis pada ekspor `.glb` (`auto_level_floor`).
3. **Evaluasi Kuantitatif 2D/3D & Grafik Otomatis (`dome_metrics.py`):**
   - Ekspor otomatis tabel `.csv` siap olah (`00_statistik_koreksi_lut`, `00b_sensitivitas_optik_dome`, `01_ringkasan_perbandingan`, `02_detail_per_frame`, `03_evaluasi_bidang_ransac`).
   - Metrik kelurusan garis 2D (`dome-eval-2d`), kerataan bidang RANSAC & kesikuan 90°, serta **kurvatur radial tak-berdimensi $\kappa = c_3 D$** dan **Peta Deviasi *Planarity* 2D** (`chart_00`..`chart_05`).
4. **Antarmuka Interaktif:**
   - **ROV Dome 3D Explorer (`da3 explore`):** Penjelajah WebGL2 cepat (kontrol WASD, mode *Top-Down Map*, mode peta elevasi batimetri Merah–Kuning–Hijau–Biru, dan pratinjau *depth map*).
   - **Gradio Web Studio (`da3 gradio`)** & **Live Webcam 3D (`da3 live-cam`)**.

![Perancangan Kalibrasi dan Modul Koreksi Refraksi Dome Port](perancangan_kalibrasi_refraksi_ieee_id.png)

---

## Struktur Direktori

```text
├── configs/                                  # Profil kalibrasi JSON (template & simulasi)
├── Depth-Anything-3/                         # Paket inti & engine DA3-SMALL + modul kustom
│   ├── src/depth_anything_3/
│   │   ├── services/dome_refraction.py       # Ray tracing 3-media, Inverse LUT, sensitivitas optik
│   │   ├── services/dome_metrics.py          # RANSAC, kurvatur kappa, peta planarity, ekspor CSV/chart
│   │   ├── services/explorer.py              # WebGL2 3D Scene Explorer (FastAPI)
│   │   ├── services/live_cam.py              # Pratinjau webcam real-time & ekspor 3D cepat
│   │   └── cli.py                            # Perintah CLI (dome-calibrate-air, dome-recon, dome-eval, ...)
│   └── pyproject.toml
├── markers_aruco/                            # Aset marker ArUco siap cetak untuk uji simetri kolam
├── tests/                                    # Suite unit test & integrasi otomatis (unittest)
├── PANDUAN_TEST_DOME_ROV.md                  # Panduan penggunaan cepat berbasis CLI & batch
└── *.bat                                     # Pintasan siap klik untuk Windows
```

---

## Instalasi

```bash
cd Depth-Anything-3
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install torch torchvision
pip install -e ".[app]"
```

*(Unduhan bobot model `depth-anything/DA3-SMALL` berjalan otomatis saat inferensi pertama kali dari Hugging Face Hub).*

---

## Contoh Penggunaan Cepat

### 1. Kalibrasi Kamera Udara (Checkerboard)
```bash
da3 dome-calibrate-air path/ke/foto_checkerboard --cols 8 --rows 6 --square-mm 25.0 --out configs/calib_rov.json
```

### 2. Koreksi Dome Port + Rekonstruksi 3D & Komparasi `Air-1` vs `Air-0`
```bash
da3 dome-recon path/ke/video_atau_folder --calib configs/calib_rov.json --compare-raw --run-name uji_kolam_01
```
Tambahkan `--auto-focal-scale` untuk mencari skala fokus virtual optimal ($s^*$) secara otomatis, atau `--rectify-only` jika hanya ingin mengevaluasi kelurusan gambar 2D.

### 3. Evaluasi Ulang CSV & Grafik / Penjelajah 3D
```bash
da3 dome-eval Depth-Anything-3/workspace/dome_runs/uji_kolam_01
da3 dome-eval-2d folder_raw folder_rectified --cols 8 --rows 6
da3 explore
```

---

## Pengujian Otomatis

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## Lisensi & Atribusi

- Kode modul rekonstruksi dome port, evaluator metrik optik, *explorer*, dan pengujian berlisensi **Apache 2.0**.
- Mesin estimasi kedalaman & pose neural menggunakan backbone **Depth Anything 3 (`DA3-SMALL`)** di bawah lisensi **Apache 2.0** (lihat [`Depth-Anything-3/LICENSE`](Depth-Anything-3/LICENSE)).
- Evaluasi kurvatur radial ($\kappa = c_3 D$), peta *planarity*, dan analisis sensitivitas skala terinspirasi serta diadaptasi untuk optik kubah sferis dari **Lim et al. (2026)** (*Image-Space Refraction Correction for Underwater 3D Reconstruction*).
