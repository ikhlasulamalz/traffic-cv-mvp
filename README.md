# Traffic Anomaly Detection for Indonesian CCTV

> Portfolio MVP untuk mendeteksi kendaraan salah arah dan berhenti di zona
> larangan dari video CCTV lokal menggunakan YOLOv8, ByteTrack, dan Streamlit.

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-15%20passing-2ea44f)](#verifikasi)

**Status: MVP portofolio, bukan sistem produksi atau kontribusi riset penuh.**

## Ringkasan untuk portofolio

| Area | Implementasi |
| --- | --- |
| Masalah | Memantau dua anomali lalu lintas yang dapat didefinisikan secara eksplisit: salah arah dan berhenti ilegal. |
| Computer vision | Deteksi kendaraan dengan YOLOv8 COCO, lalu pelacakan identitas menggunakan ByteTrack. |
| Keputusan anomali | Aturan geometri dan trajectory yang memiliki ambang konfirmasi untuk mengurangi false positive. |
| Produk | Dashboard Streamlit, ekspor CSV, konfigurasi per kamera, dan OCR plat lokal opsional. |
| Kualitas kode | Pipeline dipisahkan dari UI, konfigurasi tervalidasi, serta unit test untuk aturan dan utilitas utama. |

### Alur sistem

```mermaid
flowchart LR
    A[Video CCTV] --> B[YOLOv8 vehicle detection]
    B --> C[ByteTrack]
    C --> D[Trajectory & zone rules]
    D --> E[Violation events]
    E --> F[Streamlit dashboard / CSV]
    C -. crop kendaraan .-> G[Ollama OCR opsional]
```

## Ide inti
Model deteksi objek pretrained (YOLOv8/COCO) dilatih di dataset Barat,
sementara kondisi jalan Indonesia (motor dominan, marka tidak jelas,
kepadatan tinggi) berbeda secara sistematis. Proyek ini:
1. Menjalankan baseline pretrained di footage CCTV Indonesia dan
   mendokumentasikan di mana ia gagal (domain gap).
2. Membangun deteksi anomali **rule-based** di atas hasil tracking
   (salah arah, berhenti di zona larangan) — bukan model deep learning
   baru, karena percobaan sebelumnya (Convolutional Autoencoder di
   MVTec AD, AUROC ~0.61–0.67) menunjukkan pendekatan itu tidak robust
   untuk timeline pendek.
3. (Stretch goal, jika waktu cukup) Fine-tuning ringan pakai subset
   kecil footage lokal berlabel, untuk menunjukkan peningkatan
   kuantitatif dibanding baseline.

## Yang SENGAJA tidak dikerjakan (dan kenapa)
- **Deteksi lampu merah**: butuh kalibrasi ROI lampu per kamera, risiko
  tinggi molor dari 2–3 minggu.
- **Kalibrasi zona otomatis**: arah lajur & zona larangan di
  `config.yaml` diisi manual per video. Sistem ini TIDAK general-purpose
  — jangan diklaim begitu di CV/portofolio.
- **Anomaly detection deep learning**: sudah dicoba di proyek
  sebelumnya dan underperform untuk kasus ini; rule-based lebih sesuai
  untuk anomali dengan definisi jelas seperti ini.

## Dataset (sudah diverifikasi tersedia publik)
Belum ada dataset CCTV Indonesia yang spesifik dan siap pakai
ditemukan — ini perlu dikumpulkan/dianotasi sendiri untuk bagian
domain-gap. Untuk baseline helm (opsional, kelas tambahan), dataset
publik yang tersedia:
- Roboflow Universe — "Bike Helmet Detection" (traffic violation,
  ~1,371 gambar, 2 kelas)
- Roboflow Universe — "Motorcycle Helmet Detection" (Data Science 173,
  ~2,215 gambar, termasuk kelas full-faced/half-faced/no helmet)
- Kaggle — "Helmet Detection" (andrewmvd, 764 gambar, format PASCAL VOC)

**[Perlu verifikasi]**: kualitas anotasi dan lisensi tiap dataset di
atas — cek langsung sebelum commit ke salah satu.

## Struktur proyek
```
traffic-cv-mvp/
├── app.py                  # Dashboard Streamlit (entry point demo)
├── config.yaml             # Kalibrasi manual per video (WAJIB diisi ulang per kamera)
├── requirements.txt
├── src/
│   ├── config.py           # Konfigurasi bertipe + validasi saat startup
│   ├── detector.py         # Wrapper YOLOv8 pretrained
│   ├── tracker.py          # ByteTrack + riwayat posisi per track_id
│   ├── anomaly_rules.py    # Logika salah-arah & berhenti-ilegal
│   └── pipeline.py         # Orkestrasi pemrosesan video, tanpa Streamlit
├── tests/                  # Unit test geometri, aturan, dan trajectory
└── data/                   # Taruh video CCTV di sini (gitignore)
```

Arsitektur dipisahkan agar mudah dipelihara: `app.py` hanya menangani UI,
`src/pipeline.py` mengorkestrasi pembacaan video/deteksi/tracking, dan
`src/config.py` memvalidasi konfigurasi sebelum video diproses. Dengan begitu,
pipeline dapat dipanggil ulang dari CLI, API, atau batch job tanpa bergantung
pada Streamlit.

## Cara menjalankan
```bash
pip install -r requirements.txt
# Isi config.yaml sesuai video Anda (arah lajur, zona larangan)
streamlit run app.py
```

Dashboard menerima MP4/AVI/MOV, menampilkan progress dan timestamp
pelanggaran, serta menyediakan hasil dalam CSV. Model dimuat satu kali
melalui cache Streamlit. File upload diproses sebagai temporary file unik
dan dihapus setelah pemrosesan selesai.

## OCR plat dengan Ollama

OCR plat bersifat opsional dan menggunakan `qwen3-vl:8b` secara lokal.
Siapkan Ollama sebelum membuka dashboard:

```bash
ollama pull qwen3-vl:8b
ollama serve
```

Pada instalasi desktop, service Ollama biasanya sudah berjalan sehingga
`ollama serve` tidak diperlukan. Pastikan model terlihat melalui:

```bash
ollama list
```

Pipeline OCR tidak mengirim seluruh video ke model. Sistem mengambil crop
kendaraan berdasarkan hasil YOLO/ByteTrack, menolak crop yang terlalu kecil
atau blur, lalu mengirim maksimal satu crop per frame ke API lokal Ollama.
Hasil harus lolos pola plat Indonesia dan voting beberapa frame sebelum
ditampilkan. Atur interval, timeout, jumlah percobaan, dan quality gate di
bagian `plate_recognition` pada `config.yaml`.

Jika Ollama atau model belum tersedia, OCR dinonaktifkan untuk proses tersebut
tanpa mematikan deteksi kendaraan dan anomali. Nomor plat disamarkan secara
default pada video, tabel, dan CSV; pengguna harus mengaktifkan tampilan lengkap
secara eksplisit pada sidebar.

## Cara kalibrasi

- `allowed_direction_deg`: arah kendaraan yang benar pada sumbu gambar
  OpenCV (`0` kanan, `90` bawah, `180` kiri, `270` atas).
- `wrong_way_angle_tolerance_deg`: lebar toleransi di sekitar arah yang
  berlawanan.
- `wrong_way_min_displacement_px`: perpindahan minimum sebelum arah dinilai.
- `wrong_way_confirmation_frames`: jumlah frame berturut-turut sebelum
  pelanggaran salah arah diterbitkan.
- `stationary_seconds`: durasi diam; otomatis dikonversi memakai FPS sumber.
- `stationary_pixel_threshold`: radius jitter yang masih dianggap diam.

Zona larangan menggunakan koordinat relatif 0–1 agar tetap konsisten bila
resolusi video berubah:

```yaml
no_stopping_zone_normalized:
  - [0.05, 0.37]
  - [0.26, 0.37]
  - [0.26, 0.44]
  - [0.05, 0.44]
```

Sistem memakai titik bawah-tengah bounding box sebagai perkiraan titik
kendaraan menyentuh jalan.

## Verifikasi

```bash
python3 -m unittest discover -v
PYTHONPYCACHEPREFIX=/tmp/traffic-cv-pycache python3 -m compileall -q app.py src tests
```

Test mencakup point-in-polygon, sudut 0/360 derajat, gerakan minimum,
konfirmasi multi-frame, stationary window penuh, estimasi arah trajectory,
normalisasi format plat, quality gate crop, dan voting OCR.

## Roadmap 2–3 minggu
- **Minggu 1**: kumpulkan 3–5 klip CCTV Indonesia (YouTube publik/rekam
  sendiri), jalankan baseline, screenshot failure case sebagai bukti
  domain gap, kalibrasi `config.yaml` untuk tiap klip.
- **Minggu 2**: label subset kecil (pre-label pakai Grounding
  DINO/SAM lalu koreksi manual, jangan label dari nol), fine-tune
  ringan jika waktu memungkinkan, uji rule anomali di klip nyata.
- **Minggu 3**: poles dashboard, deploy ke HuggingFace Spaces/Streamlit
  Cloud, **blur wajah & plat nomor sebelum publikasi demo** (wajib,
  bukan opsional — isu privasi), tulis case-study dengan angka
  before/after, rekam video demo untuk portofolio.

## Privasi
Footage CCTV publik memuat wajah dan plat nomor orang. Sebelum
mempublikasikan demo (link publik, video portofolio), wajib
anonimisasi (blur) elemen tersebut.

## Materi demo

Untuk membuat repositori ini lebih mudah dinilai recruiter, tambahkan satu GIF
atau screenshot dashboard setelah menjalankan demo pada video yang sudah
dianonimkan. Simpan aset kecil di `docs/` dan tautkan di bagian ini; jangan
unggah footage CCTV mentah atau data pribadi.
