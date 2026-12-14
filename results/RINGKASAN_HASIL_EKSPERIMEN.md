# Ringkasan Eksperimen Perbaikan & Pengujian Random Forest — Bitcoin Heist Ransomware

**Judul Proyek:** Analisis dan Klasifikasi Alamat Bitcoin yang Terindikasi Ransomware Menggunakan Random Forest Berbasis Apache Spark  
**Lingkungan Eksekusi:** Fedora Linux (8 CPU thread, 7,3 GiB RAM), PySpark 3.5.x (`.venv`), Hadoop/HDFS Aktif

---

## 1. Pemisahan Kategori Temuan & Perbaikan

1. **Bug Wajib Diperbaiki (Tahap 1 & 2):**
   - `02_eda_kualitas.py`: Pembatasan `isnan()` hanya pada kolom *floating-point* (`income`, `weight`) agar tidak memicu *implicit cast* `CAST(string AS DOUBLE)` pada `address` dan `label`.
   - `03_persiapan_label.py`: Validasi eksplisit `label` dan `address` non-null (terverifikasi `0` null) serta penghapusan perhitungan `classWeight` pra-split pada seluruh data untuk menghilangkan jebakan *data leakage* laten.
   - `04_split_alamat.py`: Penambahan **validation set** berbasis hash alamat deterministik independen (`train` 64,04%, `validation` 15,98%, `test` 19,98% identik dengan baseline) dengan seluruh *overlap* alamat bernilai `0`.
   - `06_export_hasil.py`: Penghapusan duplikasi kolom `year` pada `test_vec`, penambahan pelindung pembagian nol, serta penggantian `prediction_summary` dari duplikat `confusion_matrix` menjadi ringkasan TP/FP/TN/FN per tahun (`prediction_summary_by_year`).
2. **Keputusan Metodologis:**
   - Pembagian grup berdasarkan `address` (`xxhash64` + `pmod`) mencegah kebocoran entitas lintas hari.
   - Pemilihan *threshold*, rasio bobot kelas, parameter pohon, dan himpunan fitur dilakukan **murni pada validation set** (kriteria utama: maksimalkan *Precision* dengan syarat $\text{Recall}_{\text{val}} \ge 0,75$).
   - Pembungkusan tahap pra-pemrosesan fitur dan `RandomForestClassifier` ke dalam `pyspark.ml.Pipeline`.
3. **Eksperimen Opsional / Peningkatan Model (Tahap 4–7):**
   - Kalibrasi *threshold* probabilitas pasca-pelatihan (`0,50` s.d. `0,90`).
   - Pelunakan rasio bobot kelas dari `balanced` penuh (`66,43:1`) ke `8:1`, `10:1`, dan `12:1` (serta pembanding `1:1`).
   - Penyetelan bertahap `maxBins` (`32`, `128`), `maxDepth` (`10`, `12`, `14`), `minInstancesPerNode` (`1`, `10`), dan `numTrees` (`20`, `50`, `100`).
   - Rekayasa 3 fitur rasio graf (`income_per_neighbor`, `loop_ratio`, `length_per_count`) melalui `SQLTransformer` dengan proteksi pembagian nol, serta uji ablasi fitur waktu (`year`, `day`).

---

## 2. Verifikasi Pembagian Data Tiga Arah (Tahap 2)

| Bagian | Jumlah Baris | Proporsi Baris | Alamat Unik | White (`0`) | Ransomware (`1`) | Prevalensi Positif |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | 1.867.747 | 64,0364% | 1.683.519 | 1.840.049 | 27.698 | 1,4830% |
| **Validation** | 466.170 | 15,9828% | 420.004 | 459.738 | 6.432 | 1,3798% |
| **Test (Identik Baseline)** | 582.780 | 19,9808% | 527.572 | 575.497 | 7.283 | 1,2497% |
| **Total** | **2.916.697** | **100,0000%** | **2.631.095** | **2.875.284** | **41.413** | **1,4199%** |

- Overlap `train - validation`: **0**
- Overlap `train - test`: **0**
- Overlap `validation - test`: **0**
- Selisih alamat unik `test` baru vs `processed/test` baseline: **0**

---

## 3. Tabel Perbandingan Seluruh Eksperimen pada Test Set (`N = 582.780`)

| Tahap / Konfigurasi | Fitur | Bobot Kelas | T / D / Bins / MinInst | Thr | Waktu Latih (s) | Precision | Recall | F1-score | PR-AUC | Balanced Acc | FP | FN | TP | TN |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0. Baseline Asli (Train 80%)** | 8 asli | 67,38:1 | 20 / 10 / 32 / 1 | 0,50 | 53,47 | 0,04699 | 0,91075 | 0,08936 | 0,13079 | 0,83849 | 134.533 | 650 | 6.633 | 440.964 |
| **3. Baseline Pipeline (Train 64%)** | 8 asli | 66,43:1 | 20 / 10 / 32 / 1 | 0,50 | 45,95 | 0,04602 | 0,91391 | 0,08762 | 0,14719 | 0,83707 | 137.990 | 627 | 6.656 | 437.507 |
| **4. Baseline + Threshold Val** | 8 asli | 66,43:1 | 20 / 10 / 32 / 1 | 0,65 | 45,95 | 0,08172 | 0,78608 | 0,14805 | 0,14719 | 0,83715 | 64.332 | 1.558 | 5.725 | 511.165 |
| **5. Bobot Kelas 10:1 + Thr Val** | 8 asli | 10:1 | 20 / 10 / 32 / 1 | 0,20 | 40,12 | 0,08135 | 0,77372 | 0,14722 | 0,17387 | 0,83157 | 63.633 | 1.648 | 5.635 | 511.864 |
| **6 & 7.1 Model Terpilih Utama (RF Tuned, 8 Fitur)** | **8 asli** | **10:1** | **50 / 14 / 128 / 10** | **0,27** | **254,22** | **0,13775** | **0,77042** | **0,23372** | **0,37831** | **0,85470** | **35.121** | **1.672** | **5.611** | **540.376** |
| **7.2 Ablasi Tanpa `year` & `day`** | 6 perilaku | 10:1 | 50 / 14 / 128 / 10 | 0,12 | 335,48 | 0,02972 | 0,78786 | 0,05728 | 0,11316 | 0,73118 | 187.320 | 1.545 | 5.738 | 388.177 |
| **7.3 Fitur Asli + 3 Rasio Graf (PR-AUC Tertinggi)** | **11 fitur** | **10:1** | **50 / 14 / 128 / 10** | **0,25** | **289,19** | **0,13625** | **0,76713** | **0,23141** | **0,41405** | **0,85279** | **35.417** | **1.696** | **5.587** | **540.080** |
| **7.4 6 Perilaku + 3 Rasio Graf (Tanpa Waktu)** | 9 perilaku | 10:1 | 50 / 14 / 128 / 10 | 0,12 | 380,50 | 0,03177 | 0,78745 | 0,06107 | 0,12915 | 0,74186 | 174.793 | 1.548 | 5.735 | 400.704 |
| **8. Titik Operasi Alternatif (@ Max-F1 Val)** | 8 asli | 10:1 | 50 / 14 / 128 / 10 | 0,58 | 254,22 | 0,40976 | 0,41617 | 0,41294 | 0,37831 | 0,70429 | 4.366 | 4.252 | 3.031 | 571.131 |

---

## 4. Kesimpulan Trade-off Precision vs Recall & Penggunaan Sumber Daya

1. **Akar Masalah Precision Rendah pada Baseline (`0,04699`):** Terbukti **bukan akibat bug metrik**, melainkan gabungan (a) bobot kelas `balanced` penuh (`67,38:1`) dengan threshold `0,50` yang memicu prediksi positif pada daun dengan proporsi ransomware $>1,46\%$ (terutama menyapu ~50% transaksi normal pada tahun puncak 2013, 2014, dan 2016), serta (b) rendahnya kapasitas pemisahan pohon awal (`numTrees=20, maxDepth=10, maxBins=32`, `PR-AUC=0,13079`).
2. **Dampak Perbaikan Bertahap:**
   - Pada titik operasi cakupan tinggi ($\text{Recall}_{\text{val}} \ge 0,75$), model terpilih menaikkan **PR-AUC hampir 3x** (`0,13079 -> 0,37831`, dan hingga **`0,41405` / 3,17x** dengan 3 fitur rasio graf), menaikkan **Precision 2,93x** (`0,04699 -> 0,13775`), menaikkan **F1-score 2,62x** (`0,08936 -> 0,23372`), menaikkan **Balanced Accuracy** (`0,83849 -> 0,85470`), dan memangkas **False Positive sebesar 99.412 kasus (-73,90%)** dengan `Recall` tetap terjaga di **`0,77042`**.
   - Bila kapasitas investigasi menuntut presisi tinggi (titik operasi `Max-F1` validation pada `threshold=0,58`), model yang sama mencapai **`Precision = 0,40976` (`40,98%`)** dan **`F1 = 0,41294`** (`FP` turun **-96,75%** menjadi `4.366`), namun dengan konsekuensi `Recall` turun ke `0,41617` (`FN = 4.252`).
3. **Temuan Penting Ablasi Waktu (`year`, `day`):** Penghapusan `year` dan `day` menurunkan `PR-AUC` uji dari `0,37831` ke `0,11316` (dan dengan fitur rasio membaik ke `0,12915`), membuktikan secara empiris bahwa pada benchmark statis BitcoinHeist (2011–2018), fitur waktu menyumbang sinyal lokalisasi gelombang kampanye ransomware yang sangat dominan, sedangkan penambahan 3 fitur rasio graf (`income_per_neighbor`, `loop_ratio`, `length_per_count`) konsisten meningkatkan `PR-AUC` baik dengan waktu (`0,37831 -> 0,41405`) maupun tanpa waktu (`0,11316 -> 0,12915`).
4. **Sumber Daya Komputasi:** Pada mesin 8 thread / 7,3 GiB RAM, menjalankan `.master("local[*]")` dengan `maxMemoryInMB=256` pada `maxDepth=14, numTrees=50` melampaui heap `1600m`. Penggunaan `.master("local[4]")`, `spark.driver.memory=2200m`, `maxMemoryInMB=64`, dan `StorageLevel.MEMORY_AND_DISK` menjaga pemakaian heap JVM stabil di `241–1.300 MB` dengan waktu latih ~`254–289 detik` untuk model terbaik (`T=50, D=14, Bins=128`).
