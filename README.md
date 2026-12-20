# MotoMatch Banten — Sistem Rekomendasi Sepeda Motor Baru Resmi

Proyek UAS Kecerdasan Artifisial 2026 (**Tema 04: Intelligent Recommendation**) menggunakan integrasi **2 metode AI**:
1. **Fuzzy Logic** — mengubah input `jarak kerja (km/hari)` dan `budget` menjadi derajat keanggotaan fuzzy dan menghasilkan **bobot dinamis** serta toleransi budget lembut (*soft constraint*).
2. **Case-Based Reasoning (CBR)** — menghitung skor kemiripan (*Weighted Similarity*) antara kebutuhan pengguna dan database **61 motor baru resmi**, menampilkan alasan (*Explainable AI*), dan mendukung siklus **Retrieve–Reuse–Revise–Retain**.

---

## Struktur Folder
```text
rekomendasi-motor-banten/
├── app.py                           # Aplikasi web utama (Streamlit, alur 3 langkah)
├── requirements.txt                 # Daftar library Python
├── README.md                        # Panduan ini
├── data/
│   ├── data_motor.csv               # 61 motor baru resmi (Honda, Yamaha, Suzuki, Kawasaki, Vespa)
│   ├── data_dealer.csv              # 84 dealer resmi se-Banten + link Google Maps
│   └── skenario_uji.csv             # 25 skenario uji komuter Banten (Tugas 04)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py             # Load CSV, cleaning, normalisasi Min-Max, kalkulator BBM & cicilan
│   ├── fuzzy_engine.py              # Fungsi keanggotaan Fuzzy & bobot dinamis
│   ├── cbr_engine.py                # Mesin ranking CBR + Explainable AI
│   └── evaluate.py                  # Uji Baseline vs Improved + grafik evaluasi SVG/PNG
└── outputs/
    ├── evaluasi_hasil.csv           # Hasil pengujian per skenario
    ├── evaluasi_ringkasan.json      # Ringkasan metrik JSON
    └── evaluasi_perbandingan.svg    # Grafik perbandingan siap presentasi
```

---

## Cara Menjalankan di Laptop (VS Code / Terminal)

1. Buka terminal di folder `rekomendasi-motor-banten`.
2. Install library yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Opsional)* Jalankan evaluasi model & buat grafik PNG/SVG:
   ```bash
   python src/evaluate.py
   ```
4. Jalankan website Streamlit:
   ```bash
   streamlit run app.py
   ```
5. Browser akan otomatis terbuka di `http://localhost:8501`.

---

## Ringkasan Hasil Evaluasi (Tugas 04 — 25 Skenario Banten)

| Metrik | Baseline (CBR Statis) | Improved (Fuzzy + CBR) | Perubahan |
|---|---:|---:|---:|
| Top-1 Accuracy | 72.0% | **80.0%** | **+8.0%** |
| Hit Rate@3 | 96.0% | **100.0%** | **+4.0%** |
| Hit Rate@5 | 96.0% | **100.0%** | **+4.0%** |
| MRR | 0.8267 | **0.8933** | **+0.0666** |
| Kesesuaian Budget@3 | 87.67% | 86.30% | -1.37%* |

*\*Catatan analisis kesalahan:* penurunan kecil pada `Budget Match@3` terjadi pada skenario dengan filter brand tertentu (Kawasaki/Vespa/Suzuki) yang jumlah unit di bawah budget-nya kurang dari 3, sehingga slot ke-3 diisi unit terdekat dengan toleransi lembut Fuzzy (+12%).

---

## Sumber Data & Batasan (Tugas 02 & 05)
- **Sumber:** Pricelist OTR & spesifikasi resmi/dealer pabrikan (AHM, Yamaha Motor Indonesia, Suzuki, Kawasaki, Piaggio/Vespa) serta portal otomotif per Desember 2026.
- **Batasan ruang lingkup:** Khusus motor baru resmi wilayah Banten; tidak memasukkan motor bekas marketplace karena stok/kondisi/lokasi cepat berubah.
- **Simulasi cicilan & BBM:** Menggunakan estimasi bunga flat tahunan dan asumsi harga Pertalite yang dapat diubah pengguna di aplikasi.
