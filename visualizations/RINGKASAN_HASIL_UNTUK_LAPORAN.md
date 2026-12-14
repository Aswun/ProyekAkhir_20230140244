# Ringkasan Hasil Eksperimen untuk Laporan

**Judul Proyek:** Analisis dan Klasifikasi Alamat Bitcoin yang Terindikasi Ransomware Menggunakan Random Forest Berbasis Apache Spark

Seluruh angka pada dokumen ini bersumber langsung dari berkas hasil eksperimen pada direktori `results/` tanpa estimasi maupun pelatihan ulang model. Tabel ringkas numerik tersedia pada `visualizations/tabel_hasil_final.csv`, sedangkan tujuh grafik pendukung tersedia pada direktori `visualizations/`.

---

## 1. Dataset dan Ketidakseimbangan Kelas

Berdasarkan `tahap2_split_summary.json`, dataset BitcoinHeist yang digunakan terdiri atas **2.916.697 baris transaksi** yang merepresentasikan **2.631.095 alamat Bitcoin unik**. Distribusi kelas biner pada keseluruhan dataset menunjukkan ketidakseimbangan kelas (*class imbalance*) yang sangat ekstrem:

| Kelas | Jumlah Baris | Proporsi |
| :--- | ---: | ---: |
| **White (`0`)** — Belum diketahui terkait ransomware | 2.875.284 | 98,58% |
| **Ransomware (`1`)** — Terindikasi Ransomware | 41.413 | 1,42% |
| **Total** | **2.916.697** | **100,00%** |

Rasio ketidakseimbangan antara kelas mayoritas (`white`) dan kelas minoritas (`ransomware`) mencapai **69,43 : 1**. Kondisi ini menyebabkan metrik *accuracy* standar tidak representatif, sehingga evaluasi utama difokuskan pada **Precision**, **Recall**, **F1-Score**, **PR-AUC** (*Precision-Recall Area Under Curve*), **Balanced Accuracy**, serta jumlah **False Positive (FP)** dan **False Negative (FN)**.

- Grafik pendukung: `visualizations/01_distribusi_kelas.png`

---

## 2. Pembagian Train–Validation–Test Berdasarkan `address`

Untuk mencegah kebocoran data (*data leakage*) akibat kemunculan alamat Bitcoin yang sama di lebih dari satu partisi (misalnya transaksi dari alamat yang sama pada hari berbeda), pembagian dataset dilakukan secara deterministik berdasarkan kolom **`address`** menjadi tiga himpunan: *train*, *validation*, dan *test*.

| Partisi | Jumlah Baris | Proporsi Baris | Alamat Unik | White (`0`) | Ransomware (`1`) | Prevalensi Ransomware |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | 1.867.747 | 64,04% | 1.683.519 | 1.840.049 | 27.698 | 1,48% |
| **Validation** | 466.170 | 15,98% | 420.004 | 459.738 | 6.432 | 1,38% |
| **Test** | 582.780 | 19,98% | 527.572 | 575.497 | 7.283 | 1,25% |
| **Total** | **2.916.697** | **100,00%** | **2.631.095** | **2.875.284** | **41.413** | **1,42%** |

Verifikasi integritas pembagian data (`tahap2_split_summary.json`):
- **Overlap alamat `train` – `validation`:** `0`
- **Overlap alamat `train` – `test`:** `0`
- **Overlap alamat `validation` – `test`:** `0`
- **Kesamaan *test set* dengan baseline (`baseline_test_identical`):** `true` (seluruh eksperimen dievaluasi pada *test set* yang identik, yaitu `582.780` baris dengan `575.497` *white* dan `7.283` *ransomware*).

Seluruh pemilihan *threshold*, rasio bobot kelas, parameter Random Forest, dan pemilihan model dilakukan pada **validation set** agar evaluasi pada **test set** tetap objektif dan bebas bias seleksi.

---

## 3. Alasan Penggunaan Label Biner

Pada tahap persiapan label (`03_persiapan_label.py`), label asli dataset dikonversi menjadi label biner (`label_bin`): kelas `white` diberi nilai **`0`**, sedangkan seluruh label keluarga ransomware digabung menjadi nilai **`1`**. Alasan metodologis penggunaan skema biner adalah:

1. **Kesesuaian dengan tujuan klasifikasi:** Fokus utama proyek adalah mengidentifikasi apakah suatu alamat Bitcoin terindikasi ransomware atau tidak (deteksi/penyaringan alamat berisiko), bukan membedakan antar-keluarga ransomware.
2. **Mitigasi fragmentasi kelas minoritas:** Total keseluruhan kasus ransomware hanya mencakup **1,42%** (`41.413` dari `2.916.697` baris). Pemecahan ke banyak kelas keluarga ransomware akan membuat jumlah sampel per kelas jauh lebih kecil dan memperparah ketidakseimbangan.
3. **Kemudahan kalibrasi probabilitas dan *threshold*:** Skema biner memungkinkan penggunaan skor probabilitas kelas positif secara langsung untuk mengkalibrasi *threshold* keputusan serta mengevaluasi *trade-off* Precision–Recall dan PR-AUC secara terukur.

---

## 4. Evaluasi Baseline

Dua acuan *baseline* dicatat pada `ringkasan_seluruh_eksperimen.csv`:

1. **Baseline Asli (Train 80%, `0_baseline_80`):** 8 fitur asli, pembobotan kelas seimbang penuh (`67,38:1`), `numTrees=20`, `maxDepth=10`, `maxBins=32`, `minInstancesPerNode=1`, `threshold=0,50`, waktu latih `53,47` detik.
   - **Test Precision:** `0,0470` (`4,70%`)
   - **Test Recall:** `0,9108` (`91,08%`)
   - **Test F1-Score:** `0,0894`
   - **Test PR-AUC:** `0,1308`
   - **Test Balanced Accuracy:** `0,8385`
   - **Confusion Matrix Test:** `TN = 440.964`, `FP = 134.533`, `FN = 650`, `TP = 6.633`
2. **Baseline Pipeline (Train 64%, `3_baseline_64`):** Konfigurasi pohon identik namun dilatih pada partisi *train* 64% (bobot `66,43:1`) dengan *validation set* terpisah, waktu latih `45,95` detik.
   - **Test Precision:** `0,0460`, **Recall:** `0,9139`, **F1-Score:** `0,0876`, **PR-AUC:** `0,1472`, **Balanced Accuracy:** `0,8371`
   - **Confusion Matrix Test:** `TN = 437.507`, `FP = 137.990`, `FN = 627`, `TP = 6.656`

Sesuai kesimpulan pada `konfigurasi_model_terbaik.json`, rendahnya Precision pada *baseline* (`0,0470`) bukan disebabkan oleh kesalahan perhitungan metrik, melainkan konsekuensi matematis dari pembobotan kelas seimbang penuh (`67,38:1`) dengan *threshold* bawaan `0,50` yang dipadukan dengan kapasitas pohon yang dangkal (`numTrees=20`, `maxDepth=10`, `maxBins=32`), sehingga memicu **134.533 False Positive** pada *test set*.

- Grafik pendukung: `visualizations/02_confusion_matrix_baseline.png`

---

## 5. Perbaikan Model Bertahap

Perbaikan dilakukan secara terstruktur melalui empat tahap eksperimen dengan kriteria pemilihan utama pada *validation set*: memaksimalkan Precision dengan syarat $\text{Recall}_{\text{val}} \ge 0,75$.

### a. Tahap 4 — Kalibrasi Threshold pada Validation Set (`tahap4_threshold_validation.csv`)
Penyisiran *threshold* dari `0,50` hingga `0,90` pada *Baseline Pipeline* (PR-AUC validasi konstan `0,1684`) menunjukkan bahwa menaikkan *threshold* ke **`0,65`** mempertahankan $\text{Recall}_{\text{val}} = 0,7836$ sekaligus meningkatkan $\text{Precision}_{\text{val}}$ dari `0,0515` menjadi `0,0896` (dan $\text{F1}_{\text{val}}$ dari `0,0975` menjadi `0,1608`). Pada *test set*, konfigurasi ini (`4_threshold_065`) meningkatkan Precision menjadi **`0,0817`**, F1-Score menjadi **`0,1480`**, serta menurunkan False Positive dari `134.533` menjadi **`64.332`** (**-52,18%** vs Baseline Asli) dengan Recall `0,7861`.

### b. Tahap 5 — Pelunakan Rasio Bobot Kelas (`tahap5_weights_validation_calibrated.csv`)
Pengujian lima rasio bobot kelas yang dikalibrasi pada *validation set* menunjukkan hasil sebagai berikut:

| Konfigurasi Bobot | Threshold Val | Val Precision | Val Recall | Val F1 | Val PR-AUC | Val Balanced Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tanpa pembobotan (`1:1`) | 0,15 | 0,4637 | 0,0129 | 0,0251 | 0,1315 | 0,5063 |
| Seimbang penuh (`66,43:1`) | 0,65 | 0,0896 | 0,7836 | 0,1608 | 0,1684 | 0,8361 |
| Rasio bobot `8:1` | 0,15 | 0,0653 | 0,8459 | 0,1212 | 0,1893 | 0,8382 |
| **Rasio bobot `10:1` (Terpilih)** | **0,20** | **0,0898** | **0,7749** | **0,1609** | **0,1891** | **0,8325** |
| Rasio bobot `12:1` | 0,20 | 0,0645 | 0,8563 | 0,1200 | 0,1763 | 0,8413 |

Pelunakan bobot kelas ke **`10:1`** (`5_weight_10_1`) meningkatkan PR-AUC pada *test set* dari `0,1472` menjadi **`0,1739`** dengan FP turun menjadi **`63.633`** (**-52,70%** vs Baseline Asli).

### c. Tahap 6 — Tuning Parameter Random Forest (Model Utama Terpilih)
Peningkatan kapasitas pohon dan resolusi *binning* menjadi `numTrees=50`, `maxDepth=14`, `maxBins=128`, `minInstancesPerNode=10` dengan bobot `10:1` dan `threshold=0,27` menghasilkan lonjakan performa paling signifikan (`6_rf_tuned` / `7_1_fitur_asli_8`, waktu latih `254,22` detik):
- **Test Precision:** `0,1378` (**2,93x** Baseline Asli)
- **Test Recall:** `0,7704` (memenuhi cakupan tinggi)
- **Test F1-Score:** `0,2337` (**2,62x** Baseline Asli)
- **Test PR-AUC:** `0,3783` (**2,89x** Baseline Asli)
- **Test Balanced Accuracy:** `0,8547` (tertinggi di seluruh eksperimen)
- **Confusion Matrix Test:** `TN = 540.376`, `FP = 35.121` (**turun 99.412 kasus atau -73,89%** vs Baseline Asli), `FN = 1.672`, `TP = 5.611`.

### d. Tahap 7 — Rekayasa Fitur Rasio Graf (Model 11 Fitur)
Penambahan 3 fitur rasio graf pada 8 fitur asli (`7_3_fitur_tambahan_dengan_waktu_11`, `threshold=0,25`, waktu latih `289,19` detik) menghasilkan **PR-AUC tertinggi di seluruh eksperimen**, yakni **`0,4141`** (**3,17x** Baseline Asli), dengan Precision `0,1363`, Recall `0,7671`, F1-Score `0,2314`, Balanced Accuracy `0,8528`, `FP = 35.417` (**-73,67%** vs Baseline Asli), dan `FN = 1.696`.

- Grafik pendukung: `visualizations/03_confusion_matrix_model_utama.png`, `visualizations/04_perbandingan_metrik.png`, `visualizations/07_perbandingan_fp_fn.png`

---

## 6. Trade-off Precision dan Recall

Pada masalah deteksi ransomware dengan prevalensi `1,25%` pada *test set*, terdapat *trade-off* langsung antara cakupan deteksi (*Recall*) dan efisiensi alarm (*Precision*):

| Konfigurasi / Titik Operasi | Threshold | Precision | Recall | F1-Score | PR-AUC | Balanced Acc | FP | FN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline Asli** (`0_baseline_80`) | 0,50 | 0,0470 | 0,9108 | 0,0894 | 0,1308 | 0,8385 | 134.533 | 650 |
| **Model Utama** (`7_1_fitur_asli_8`) | 0,27 | 0,1378 | 0,7704 | 0,2337 | 0,3783 | 0,8547 | 35.121 | 1.672 |
| **Model 11 Fitur** (`7_3_fitur_tambahan_dengan_waktu_11`) | 0,25 | 0,1363 | 0,7671 | 0,2314 | 0,4141 | 0,8528 | 35.417 | 1.696 |
| **Titik Operasi Presisi Tinggi** (`8_1_fitur_asli_8_at_val_max_f1`) | 0,58 | 0,4098 | 0,4162 | 0,4129 | 0,3783 | 0,7043 | 4.366 | 4.252 |

Analisis *trade-off*:
- **Mode Cakupan Tinggi (`Model Utama`, `thr=0,27`):** Menangkap **77,04%** (`5.611` dari `7.283`) transaksi ransomware sambil memangkas hampir 100 ribu alarm palsu dibanding *baseline* (`134.533 -> 35.121`), dengan risiko `1.672` kasus ransomware lolos (*False Negative*).
- **Mode Presisi Tinggi (`Model Utama @ Max-F1 Validation`, `thr=0,58`):** Menggunakan model Random Forest yang sama persis (`PR-AUC = 0,3783`), menaikkan *threshold* ke `0,58` meningkatkan Precision hampir tiga kali lipat lagi menjadi **40,98%** (`0,4098`) dan F1-Score menjadi **`0,4129`**, serta menekan False Positive hingga **`4.366`** (**-96,75%** vs Baseline Asli). Namun, konsekuensinya adalah Recall turun menjadi **41,62%** (`3.031` TP) dan False Negative meningkat menjadi **`4.252`**.

- Grafik pendukung: `visualizations/04_perbandingan_metrik.png`, `visualizations/05_precision_recall_vs_threshold.png`, `visualizations/07_perbandingan_fp_fn.png`

---

## 7. Pengaruh Fitur `year` dan `day` (Uji Ablasi)

Hasil eksperimen ablasi fitur pada *test set* (`tahap7_feature_ablation_test.csv`) dengan arsitektur Random Forest yang identik (`T=50, D=14, Bins=128, MinInst=10`, bobot `10:1`) menunjukkan dampak yang sangat besar dari fitur waktu (`year` dan `day`):

| Eksperimen Fitur | Jumlah Fitur | Threshold | Test Precision | Test Recall | Test F1 | Test PR-AUC | Test Bal. Acc | Test FP | Test FN |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Model Utama (dengan `year` & `day`)** | 8 | 0,27 | 0,1378 | 0,7704 | 0,2337 | **0,3783** | 0,8547 | 35.121 | 1.672 |
| **Ablasi Tanpa `year` & `day`** | 6 | 0,12 | 0,0297 | 0,7879 | 0,0573 | **0,1132** | 0,7312 | 187.320 | 1.545 |
| **Model 11 Fitur (dengan `year` & `day`)** | 11 | 0,25 | 0,1363 | 0,7671 | 0,2314 | **0,4141** | 0,8528 | 35.417 | 1.696 |
| **Ablasi 9 Fitur (tanpa `year` & `day`)** | 9 | 0,12 | 0,0318 | 0,7875 | 0,0611 | **0,1292** | 0,7419 | 174.793 | 1.548 |

Temuan utama uji ablasi:
1. **Dominasi sinyal temporal:** Menghapus `year` dan `day` dari Model Utama menurunkan PR-AUC sebesar **-70,09%** (dari `0,3783` menjadi `0,1132`), menurunkan Precision dari `0,1378` menjadi `0,0297`, dan menyebabkan False Positive melonjak menjadi **`187.320`** (**+39,24%** lebih buruk dibanding Baseline Asli). Hal ini membuktikan secara empiris bahwa fitur waktu membawa sinyal dominan terkait periode gelombang kampanye ransomware pada dataset historis BitcoinHeist.
2. **Konsistensi kontribusi fitur rasio graf:** Penambahan 3 fitur rasio graf secara konsisten meningkatkan PR-AUC baik **dengan fitur waktu** (`0,3783 -> 0,4141`) maupun **tanpa fitur waktu** (`0,1132 -> 0,1292`), sekaligus menurunkan FP pada skenario tanpa waktu dari `187.320` menjadi `174.793`.

- Grafik pendukung: `visualizations/06_perbandingan_pr_auc_ablasi.png`

---

## 8. Keterbatasan Model

1. **Ketergantungan tinggi pada fitur waktu (`year`, `day`):** Penurunan tajam PR-AUC ketika `year` dan `day` dihilangkan (`0,3783 -> 0,1132`) menunjukkan bahwa performa tinggi model sangat ditopang oleh konteks waktu historis dataset. Jika diterapkan pada data transaksi tahun-tahun baru di luar rentang historis pelatihan, performa fitur perilaku murni (`6` atau `9` fitur) masih terbatas (`PR-AUC = 0,1132–0,1292`).
2. **Beban False Positive pada rezim cakupan tinggi:** Meskipun telah dipangkas `-73,89%` dari *baseline*, Model Utama (`thr=0,27`) masih menghasilkan `35.121` False Positive pada `582.780` baris uji (`Precision = 13,78%`) akibat prevalensi positif yang sangat rendah (`1,25%`).
3. **Klasifikasi biner tanpa atribusi keluarga:** Penggabungan seluruh jenis ransomware ke satu kelas positif membuat model tidak dapat membedakan karakteristik antar-keluarga ransomware secara spesifik.
4. **Peningkatan biaya waktu pelatihan:** Peningkatan kapasitas Random Forest (`T=50, D=14, Bins=128`) meningkatkan waktu latih dari `53,47` detik (Baseline Asli) menjadi `254,22` detik (Model Utama) dan `289,19` detik (Model 11 Fitur).

---

## 9. Rekomendasi Model Utama

Berdasarkan keseluruhan evaluasi pada *validation set* dan *test set* (`konfigurasi_model_terbaik.json` dan `ringkasan_seluruh_eksperimen.csv`):

1. **Rekomendasi Utama (Penyaringan / *Screening* Cakupan Tinggi):** Gunakan **Model Utama Terpilih (`1_fitur_asli_8` / `7_1_fitur_asli_8`)** dengan 8 fitur asli (`year`, `day`, `length`, `weight`, `count`, `looped`, `neighbors`, `income`), bobot kelas **`10:1`**, hyperparameter `numTrees=50`, `maxDepth=14`, `maxBins=128`, `minInstancesPerNode=10`, dan **`threshold=0,27`**. Model ini mencapai **Precision `0,1378`**, **Recall `0,7704`**, **F1-Score `0,2337`**, **PR-AUC `0,3783`**, dan **Balanced Accuracy tertinggi (`0,8547`)** dengan skema fitur yang lebih sederhana dan waktu latih lebih singkat (`254,22` detik) dibanding Model 11 Fitur (`289,19` detik).
2. **Alternatif untuk Prioritas Peringkat Skor (*Ranking*):** Bila sistem membutuhkan kualitas pemeringkatan probabilitas tertinggi (misalnya untuk antrean investigasi berbasis *top-k*), **Model 11 Fitur (`7_3_fitur_tambahan_dengan_waktu_11`, `thr=0,25`)** layak dipertimbangkan karena mencapai **PR-AUC tertinggi (`0,4141`)**.
3. **Alternatif untuk Kapasitas Investigasi Terbatas (Presisi Tinggi):** Tanpa perlu melatih ulang model, **Model Utama** dapat dioperasikan pada **`threshold=0,58`** (*Titik Operasi Presisi Tinggi / Max-F1 Validation*) untuk memperoleh **Precision `40,98%`** dan **F1-Score `0,4129`** dengan hanya **`4.366` False Positive**, dengan catatan penerimaannya terhadap penurunan Recall menjadi `41,62%`.

---

## Daftar Keluaran Visualisasi dan Tabel

| File | Deskripsi |
| :--- | :--- |
| `visualizations/01_distribusi_kelas.png` | Distribusi kelas *white* dan *ransomware* (total & per partisi split berbasis alamat) |
| `visualizations/02_confusion_matrix_baseline.png` | Confusion matrix Baseline Asli pada *test set* |
| `visualizations/03_confusion_matrix_model_utama.png` | Confusion matrix Model Utama Terpilih pada *test set* |
| `visualizations/04_perbandingan_metrik.png` | Perbandingan Precision, Recall, F1-Score, PR-AUC, dan Balanced Accuracy |
| `visualizations/05_precision_recall_vs_threshold.png` | Kurva Precision, Recall, dan F1-Score terhadap *threshold* (validation set) |
| `visualizations/06_perbandingan_pr_auc_ablasi.png` | Perbandingan PR-AUC: Baseline, Model Utama, Model 11 Fitur, dan Ablasi tanpa `year` & `day` |
| `visualizations/07_perbandingan_fp_fn.png` | Perbandingan jumlah False Positive (FP) dan False Negative (FN) pada *test set* |
| `visualizations/tabel_hasil_final.csv` | Tabel ringkas seluruh konfigurasi utama dan ablasi (angka aktual dari file hasil) |
