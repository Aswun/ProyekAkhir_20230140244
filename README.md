# Analisis dan Klasifikasi Alamat Bitcoin yang Terindikasi Ransomware Menggunakan Random Forest Berbasis Apache Spark

**Penyusun:** Aswin Lutfian Prasetyo (NIM: 20230140244, Kelas: B)  
**Mata Kuliah:** Analisis Big Data  

---

## 1. Tujuan Proyek

Proyek ini bertujuan membangun pipeline analisis dan klasifikasi big data secara *end-to-end* untuk:

1. Menyimpan dan membaca dataset transaksi alamat Bitcoin skala besar pada **Hadoop HDFS** menggunakan **Apache Spark (PySpark)**.
2. Melakukan analisis eksploratif (EDA), pemeriksaan kualitas data, dan penanganan ketidakseimbangan kelas (*class imbalance*).
3. Menerapkan pembagian data **train–validation–test** berbasis alamat (`address`) tanpa kebocoran entitas (*zero address overlap*).
4. Membangun, mengkalibrasi, dan mengevaluasi model klasifikasi biner **Random Forest (Spark MLlib)** menggunakan metrik khusus data tidak seimbang (*Precision*, *Recall*, *F1-Score*, *PR-AUC*, *Balanced Accuracy*, *False Positive*, dan *False Negative*).
5. Mengekspor hasil eksperimen ke bentuk tabel CSV, visualisasi akademik (PNG 300 DPI), dan paket data **Tableau lokal**.

---

## 2. Sumber dan Karakteristik Dataset

| Informasi | Keterangan |
| :--- | :--- |
| **Nama Dataset** | Bitcoin Heist Ransomware Address Dataset |
| **Sumber** | UCI Machine Learning Repository |
| **Tautan Resmi** | https://archive.ics.uci.edu/dataset/526/bitcoinheist+ransomware+address+dataset |
| **Lisensi** | CC BY 4.0 |
| **Format & Ukuran** | CSV, sekitar 225 MB |
| **Jumlah Baris** | **2.916.697** baris catatan aktivitas alamat Bitcoin |
| **Jumlah Kolom** | **10** kolom (`address`, `year`, `day`, `length`, `weight`, `count`, `looped`, `neighbors`, `income`, `label`) |
| **Alamat Unik** | **2.631.095** alamat Bitcoin unik |
| **Periode Data** | 2009–2018 (sesuai dokumentasi dataset UCI) |

Validasi kualitas data pada `02_eda_kualitas.py` dan `03_persiapan_label.py` memastikan tidak terdapat nilai *null* pada kolom `label` maupun `address` (`0` baris null).

---

## 3. Penjelasan Label Biner dan Catatan Penting Label `white`

Label asli dataset terdiri atas nama-nama keluarga ransomware dan label `white`. Pada `03_persiapan_label.py`, label dikonversi menjadi skema biner (`label_bin`):

- **`0` (`white`)**: **2.875.284 baris (`98,58%`)** — alamat yang **belum diketahui terkait ransomware**.
- **`1` (`ransomware`)**: **41.413 baris (`1,42%`)** — gabungan seluruh keluarga ransomware yang tercatat pada dataset.
- **Rasio ketidakseimbangan kelas:** **69,43 : 1**.

> **Catatan Penting Mengenai Label `white`:**  
> Label `white` berarti **belum diketahui terkait ransomware** berdasarkan data yang tersedia pada dataset. Label `white` **bukan bukti bahwa alamat Bitcoin tersebut pasti aman** atau bebas dari aktivitas ilegal di luar catatan dataset.

---

## 4. Fitur yang Digunakan

Kolom `address` hanya digunakan untuk pengelompokan split (bukan sebagai fitur model), dan kolom `label` asli tidak digunakan sebagai fitur.

1. **8 Fitur Asli (Model Utama & Baseline):**
   - `year`, `day` (fitur temporal);
   - `length`, `weight`, `count`, `looped`, `neighbors`, `income` (fitur perilaku graf transaksi dan penerimaan dalam satuan satoshi).
2. **3 Fitur Rasio Graf Tambahan (Model 11 Fitur, Tahap 7):**
   - `income_per_neighbor`, `loop_ratio`, `length_per_count` (dihitung baris-per-baris dengan proteksi pembagian nol melalui `SQLTransformer` di dalam `Pipeline`).
3. **Uji Ablasi Fitur Waktu (Tahap 7):**
   - 6 fitur perilaku tanpa `year` & `day`, serta 9 fitur (6 perilaku + 3 rasio graf tanpa `year` & `day`).

---

## 5. Pembagian Data Berdasarkan `address`

Untuk mencegah *data leakage* akibat kemunculan alamat yang sama di lebih dari satu partisi (karena satu alamat dapat muncul pada beberapa hari berbeda), `04_split_alamat.py` membagi data secara deterministik menggunakan `xxhash64(address)`:

| Partisi | Jumlah Baris | Proporsi Baris | Alamat Unik | `white` (`0`) | `ransomware` (`1`) | Prevalensi Positif |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | 1.867.747 | 64,04% | 1.683.519 | 1.840.049 | 27.698 | 1,48% |
| **Validation** | 466.170 | 15,98% | 420.004 | 459.738 | 6.432 | 1,38% |
| **Test** | 582.780 | 19,98% | 527.572 | 575.497 | 7.283 | 1,25% |
| **Total** | **2.916.697** | **100,00%** | **2.631.095** | **2.875.284** | **41.413** | **1,42%** |

Verifikasi dari `results/tahap2_split_summary.json`:
- Overlap alamat `train–validation` = **`0`**, `train–test` = **`0`**, `validation–test` = **`0`**.
- `baseline_test_identical = true` (seluruh model dievaluasi pada *test set* yang identik).
- Bobot kelas dihitung **hanya dari partisi `train`** untuk menghindari kebocoran distribusi.

---

## 6. Struktur Folder Proyek

```text
proyek-bigdata/
├── 01_cek_hdfs.py                     # Verifikasi pembacaan dataset mentah dari HDFS
├── 02_eda_kualitas.py                 # EDA, pemeriksaan null/NaN, distribusi label & fitur
├── 03_persiapan_label.py              # Validasi null & binerisasi label (tanpa leakage bobot)
├── 04_split_alamat.py                 # Split deterministik 3-arah berdasarkan address
├── 05_train_rf.py                     # Reproduksi baseline RF (Train 80% & Train 64% Pipeline)
├── 06_export_hasil.py                 # Ekspor metrik & ringkasan prediksi per tahun (baseline)
├── 07_eksperimen_threshold.py         # Tahap 4: Kalibrasi threshold pada validation set
├── 08_eksperimen_bobot_kelas.py       # Tahap 5: Eksperimen rasio bobot kelas (1:1 s.d. 66,43:1)
├── 09_eksperimen_parameter_rf.py      # Tahap 6: Tuning maxBins, maxDepth, minInst, numTrees
├── 10_eksperimen_fitur_ablasi.py      # Tahap 7: Fitur rasio graf (11 fitur) & ablasi year/day
├── 11_simpan_hasil_final.py           # Kompilasi hasil final, titik operasi Max-F1, ekspor CSV/JSON
├── 12_visualisasi_hasil.py            # Pembuatan 7 grafik PNG 300 DPI & tabel ringkas final
├── .gitignore                         # Pengecualian .venv/ dan __pycache__/ untuk Git/ZIP
├── .streamlit/                        # Konfigurasi tema dashboard lokal (Warm Espresso)
│   └── config.toml
├── README.md                          # Dokumentasi proyek ini
├── requirements.txt                   # Dependensi Python terverifikasi dari lingkungan lokal
├── backup_original/                   # Arsip 6 skrip versi awal sebelum perbaikan bertahap
├── dashboard/                         # Dashboard visualisasi interaktif lokal (Streamlit + Plotly)
│   ├── app.py
│   ├── README_DASHBOARD.md
│   └── run_dashboard.sh
├── doc/                               # Dokumen referensi tugas (panduan & proposal PDF)
├── docs/                              # Diagram arsitektur pipeline & panduan presentasi
│   ├── diagram_pipeline.png
│   ├── diagram_pipeline.svg
│   ├── PANDUAN_PRESENTASI.md
│   └── ISTILAH_DAN_KONSEP_PENTING.md
├── deliverables/                      # Luaran laporan akhir PDF
│   └── ProyekAkhir_20230140244_Laporan.pdf
├── results/                           # Artefak hasil eksperimen (CSV, JSON, ringkasan MD)
└── visualizations/                    # 7 grafik PNG 300 DPI, tabel final, ringkasan & paket data
    ├── 01_distribusi_kelas.png ... 07_perbandingan_fp_fn.png
    ├── tabel_hasil_final.csv
    ├── RINGKASAN_HASIL_UNTUK_LAPORAN.md
    ├── tableau/                       # Arsip paket CSV awal (4 CSV)
    └── tableau_local/                 # Paket aktif (7 CSV + panduan) yang dipakai dashboard lokal
```

---

## 7. Infrastruktur HDFS dan Dependensi Lingkungan

### Penyimpanan HDFS
Dataset mentah diunggah secara *batch* ke Hadoop HDFS dan seluruh artefak antara serta model disimpan pada direktori HDFS berikut:

- **Data mentah:** `hdfs:///user/aswin/bitcoin-heist/raw/BitcoinHeistData.csv`
- **Data hasil preprocessing & split:** `hdfs:///user/aswin/bitcoin-heist/processed/` (termasuk `binary_clean` dan `split_v2/{train,val,test}`)
- **Model & artefak eksperimen:** `hdfs:///user/aswin/bitcoin-heist/experiments/` (termasuk `best_model`)

### Kebutuhan Perangkat Lunak & Dependensi Python
Proyek dijalankan pada lingkungan Linux (Fedora) dengan **Hadoop HDFS aktif**, **Java (JDK 11)**, dan virtual environment Python `.venv` (`Python 3.15.2`). Dependensi Python yang terverifikasi pada `.venv` tercatat pada `requirements.txt`:

- `pyspark==3.5.7` (beserta `py4j==0.10.9.7`)
- `numpy==2.5.5`
- `matplotlib==3.11.2`
- `pillow==13.0.0`
- `pandas==3.1.2`
- `plotly==7.2.0`
- `streamlit==1.68.0`

**Catatan instalasi:** Jika `pyspark` atau pustaka tertentu sudah disediakan oleh instalasi lokal / lingkungan praktikum Spark di mesin Anda, Anda tidak perlu memasangnya ulang melalui `pip`; cukup aktifkan lingkungan tersebut dan pasang paket visualisasi/dashboard (`matplotlib`, `pillow`, `pandas`, `plotly`, `streamlit`) bila belum tersedia:

```bash
pip install -r requirements.txt
```

**Catatan prasyarat path untuk eksekusi ulang di mesin lain:** Skrip eksperimen Spark (`01`–`11`) menyimpan referensi path lingkungan lokal asli (`/home/aswin/Documents/Code/Etc/proyek-bigdata/results` dan `hdfs:///user/aswin/bitcoin-heist/...`), serta `04`, `05`, dan `06` merujuk artefak baseline pra-eksperimen (`processed/{train,test}` dan `models/random_forest_baseline`) di HDFS. Jika dijalankan ulang dari nol di mesin berbeda, sesuaikan path lokal/HDFS tersebut. Sementara itu, `12_visualisasi_hasil.py` dan `dashboard/app.py` sudah menggunakan path relatif dan dapat dijalankan langsung tanpa HDFS/Spark.

---

## 8. Urutan Menjalankan Skrip (`01` sampai `12`)

Pastikan layanan Hadoop/HDFS aktif dan `BitcoinHeistData.csv` telah tersedia di `hdfs:///user/aswin/bitcoin-heist/raw/BitcoinHeistData.csv`:

```bash
# 1. Verifikasi dataset di HDFS & EDA
.venv/bin/python 01_cek_hdfs.py
.venv/bin/python 02_eda_kualitas.py

# 2. Binerisasi label & split deterministik berbasis address (Train/Val/Test)
.venv/bin/python 03_persiapan_label.py
.venv/bin/python 04_split_alamat.py

# 3. Baseline Random Forest & ekspor bersih baseline
.venv/bin/python 05_train_rf.py
.venv/bin/python 06_export_hasil.py

# 4. Eksperimen bertahap (Kalibrasi threshold -> Bobot kelas -> Tuning RF -> Fitur & Ablasi)
.venv/bin/python 07_eksperimen_threshold.py
.venv/bin/python 08_eksperimen_bobot_kelas.py
.venv/bin/python 09_eksperimen_parameter_rf.py
.venv/bin/python 10_eksperimen_fitur_ablasi.py

# 5. Kompilasi hasil final & pembuatan 7 grafik visualisasi
.venv/bin/python 11_simpan_hasil_final.py
.venv/bin/python 12_visualisasi_hasil.py

# 6. Menjalankan dashboard visualisasi interaktif lokal (tanpa perlu Spark/HDFS)
bash dashboard/run_dashboard.sh
# Buka di browser: http://localhost:8501
```

### Pengemasan ZIP Bersih untuk Pengumpulan
Folder `.venv/` (`~991 MB`) dan `__pycache__/` sudah dikecualikan di `.gitignore`. Jika membuat arsip ZIP dari folder proyek, kecualikan kedua folder tersebut agar ukuran arsip tetap ringan:

```bash
zip -r ProyekAkhir_20230140244.zip . -x ".venv/*" "__pycache__/*" "*.pyc"
```

---

## 9. Lokasi Hasil Eksperimen dan Visualisasi

- **Hasil eksperimen mentah (CSV & JSON):** `results/` (utama: `ringkasan_seluruh_eksperimen.csv`, `konfigurasi_model_terbaik.json`, `tahap2_split_summary.json`, `tahap4_threshold_validation.csv`, `tahap5_weights_validation_calibrated.csv`, `tahap7_feature_ablation_test.csv`).
- **Diagram arsitektur pipeline:** `docs/diagram_pipeline.png` dan `docs/diagram_pipeline.svg`.
- **Visualisasi PNG 300 DPI & tabel ringkas:** `visualizations/01_distribusi_kelas.png` s.d. `07_perbandingan_fp_fn.png`, `visualizations/tabel_hasil_final.csv`, dan `visualizations/RINGKASAN_HASIL_UNTUK_LAPORAN.md`.
- **Dashboard interaktif lokal:** `dashboard/app.py` (jalankan via `bash dashboard/run_dashboard.sh` → `http://localhost:8501`; panduan lengkap di `dashboard/README_DASHBOARD.md`).
- **Paket data dashboard & Tableau lokal (aktif):** `visualizations/tableau_local/` (**7 berkas CSV**: 4 CSV evaluasi model + 3 CSV ringkasan EDA + `README_TABLEAU_LOCAL.md`). Folder `visualizations/tableau/` merupakan arsip paket awal (4 CSV).
- **Laporan akhir PDF:** `deliverables/ProyekAkhir_20230140244_Laporan.pdf`.

---

## 10. Ringkasan Hasil Eksperimen Aktual (Test Set, `N = 582.780`)

| Konfigurasi | Fitur | Bobot Kelas | Threshold | Precision | Recall | F1-Score | PR-AUC | Balanced Acc | FP | FN |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline Asli (Train 80%)** | 8 asli | 67,38:1 | 0,50 | 0,04699 | 0,91075 | 0,08936 | 0,13079 | 0,83849 | 134.533 | 650 |
| **Baseline Pipeline (Train 64%)** | 8 asli | 66,43:1 | 0,50 | 0,04602 | 0,91391 | 0,08762 | 0,14719 | 0,83707 | 137.990 | 627 |
| **Model Utama Terpilih (RF Tuned)** | **8 asli** | **10:1** | **0,27** | **0,13775** | **0,77042** | **0,23372** | **0,37831** | **0,85470** | **35.121** | **1.672** |
| **Model 11 Fitur (PR-AUC Tertinggi)** | 11 fitur | 10:1 | 0,25 | 0,13625 | 0,76713 | 0,23141 | **0,41405** | 0,85279 | 35.417 | 1.696 |
| **Titik Operasi Presisi Tinggi (Max-F1 Val)** | 8 asli | 10:1 | 0,58 | **0,40976** | 0,41617 | **0,41294** | 0,37831 | 0,70429 | **4.366** | 4.252 |
| **Ablasi Tanpa `year` & `day`** | 6 perilaku | 10:1 | 0,12 | 0,02972 | 0,78786 | 0,05728 | 0,11316 | 0,73118 | 187.320 | 1.545 |

### Sorotan Peningkatan Model Utama vs Baseline Asli
- **Precision** meningkat **2,93x** (`0,04699` → `0,13775`).
- **F1-Score** meningkat **2,62x** (`0,08936` → `0,23372`).
- **PR-AUC** meningkat **2,89x** (`0,13079` → `0,37831`; hingga **3,17x** / `0,41405` pada Model 11 Fitur).
- **Balanced Accuracy** meningkat (`0,83849` → `0,85470`).
- **False Positive** turun sebesar **99.412 kasus (`-73,89%`)**, dari `134.533` menjadi `35.121`, dengan Recall tetap terjaga di `0,77042`.

---

## 11. Keterbatasan Ketergantungan pada Fitur `year` dan `day`

Hasil uji ablasi pada `results/tahap7_feature_ablation_test.csv` menunjukkan bahwa penghapusan fitur temporal `year` dan `day` menurunkan PR-AUC uji secara drastis dari **`0,37831`** menjadi **`0,11316`** (`-70,09%`), menurunkan Precision menjadi `0,02972`, dan meningkatkan False Positive menjadi **`187.320`**. Dengan tambahan 3 fitur rasio graf tanpa waktu (9 fitur), PR-AUC hanya mencapai `0,12915` (`FP = 174.793`).

Hal ini menunjukkan bahwa performa tinggi model pada dataset historis BitcoinHeist sangat dipengaruhi oleh sinyal waktu gelombang kampanye ransomware. Untuk penerapan pada periode transaksi baru di luar rentang historis pelatihan, model perlu dievaluasi dan dilatih ulang secara berkala serta diperkaya dengan fitur graf perilaku tambahan.
