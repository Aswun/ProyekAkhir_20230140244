# Panduan Pembuatan Dashboard Tableau Lokal

**Judul Proyek:** Analisis dan Klasifikasi Alamat Bitcoin yang Terindikasi Ransomware Menggunakan Random Forest Berbasis Apache Spark  
**Status Publikasi:** **Belum dipublikasikan** (disiapkan khusus untuk pembuatan dashboard secara lokal; belum diunggah ke Tableau Public dan belum memiliki tautan publik).  
**Status Perangkat Lunak Tableau pada Lingkungan Ini:** Perangkat lunak Tableau Desktop tidak terpasang pada sistem Linux ini, sehingga folder ini menyediakan empat berkas CSV siap pakai dan panduan rancangan empat sheet tanpa membuat workbook `.twb`/`.twbx` tiruan.

---

## 1. Berkas Data Lokal (`visualizations/tableau_local/`)

Seluruh berkas CSV berikut dibangkitkan langsung dari hasil eksperimen aktual pada `results/` (seluruh evaluasi model berasal dari **test set yang sama dan identik**, `N = 582.780` baris; `575.497` `white` dan `7.283` `ransomware`):

1. **`class_distribution.csv`** — Distribusi kelas `White (belum diketahui terkait ransomware)` dan `Ransomware (terindikasi)` pada partisi `Train`, `Validation`, dan `Test` (dari `tahap2_split_summary.json`).
2. **`model_comparison.csv`** — Perbandingan **9 konfigurasi model unik** (tanpa duplikasi baris model identik `6_rf_tuned` vs `7_1_fitur_asli_8`), mencakup `Baseline`, `Tahap Perbaikan`, `Model Utama`, `Model 11 Fitur`, `Titik Operasi Presisi Tinggi`, dan `Ablasi Tanpa Waktu`.
3. **`threshold_validation.csv`** — Perubahan metrik `precision`, `recall`, `f1`, `f2`, `pr_auc`, `balanced_accuracy`, serta `tn`, `fp`, `fn`, `tp` terhadap `threshold` (`0,50`–`0,90`) pada *validation set* (dari `tahap4_threshold_validation.csv`).
4. **`confusion_matrix.csv`** — Empat sel *confusion matrix* (`TN`, `FP`, `FN`, `TP`) beserta proporsi terhadap kelas aktual untuk `Baseline Asli` (`0_baseline_80`) dan `Model Utama` (`7_1_fitur_asli_8`).

> **Catatan Penting Label `white`:** Label `white` ditulis sebagai **`White (belum diketahui terkait ransomware)`** dan **tidak boleh ditafsirkan sebagai bukti bahwa alamat tersebut pasti aman**.

---

## 2. Rancangan Empat Sheet Utama di Tableau

Buka Tableau Desktop (lokal), impor keempat file CSV di atas melalui *Connect → Text File*, lalu buat empat sheet berikut:

### Sheet 1 — Distribusi Kelas (Bar Chart)
- **Sumber data:** `class_distribution.csv`
- **Columns:** `partisi` (urutkan: `Train`, `Validation`, `Test`) dan `label`
- **Rows:** `SUM(jumlah_baris)` (opsional: aktifkan skala logaritmik pada sumbu Y agar batang `Ransomware (terindikasi)` terlihat jelas di samping `White`)
- **Color:** `label` (biru untuk `White (belum diketahui terkait ransomware)`, merah untuk `Ransomware (terindikasi)`)
- **Label:** Tampilkan `SUM(jumlah_baris)` dan `AVG(proporsi_partisi)` dalam format persentase (`0,00%`).
- **Pertanyaan yang dijawab:** Seberapa besar ketidakseimbangan kelas pada dataset (`98,58%` vs `1,42%`) dan apakah proporsinya konsisten pada ketiga partisi split?

### Sheet 2 — Perbandingan Model (Grouped / Horizontal Bar Chart)
- **Sumber data:** `model_comparison.csv`
- **Rows:** `nama_konfigurasi` (urutkan berdasarkan `test_pr_auc` atau `kategori_model`)
- **Columns:** `Measure Values` dengan filter *Measure Names* berisi `AVG(test_precision)`, `AVG(test_recall)`, `AVG(test_f1)`, `AVG(test_pr_auc)`, dan `AVG(test_bal_acc)` (atau gunakan parameter pemilih metrik).
- **Color:** `kategori_model` (membedakan secara visual antara `Baseline`, `Model Utama`, `Model 11 Fitur`, `Titik Operasi Presisi Tinggi`, dan `Ablasi Tanpa Waktu`).
- **Filter Interaktif:** Tambahkan filter `kategori_model` agar pengguna dapat membandingkan 4 konfigurasi kunci maupun seluruh 9 konfigurasi unik.
- **Catatan:** File ini sudah bebas duplikasi model identik; seluruh angka berasal dari *test set* yang sama (`N = 582.780`).

### Sheet 3 — Precision dan Recall terhadap Threshold (Multi-Line Chart)
- **Sumber data:** `threshold_validation.csv`
- **Columns:** `threshold` (ubah menjadi *Continuous Dimension*)
- **Rows:** `Measure Values` dengan filter *Measure Names* memilih **`AVG(precision)` dan `AVG(recall)` secara bersama-sama** (opsional: tambahkan `AVG(f1)` sebagai garis ketiga).
- **Color:** `Measure Names` (mis. biru navy untuk `recall`, oranye untuk `precision`, hijau untuk `f1`).
- **Reference Line:** Tambahkan garis referensi horizontal pada nilai `0,75` (batas syarat `Recall >= 0,75`) dan garis vertikal pada `threshold = 0,65` (titik terpilih Tahap 4).
- **Pertanyaan yang dijawab:** Bagaimana *trade-off* kenaikan Precision dan penurunan Recall saat *threshold* probabilitas dinaikkan dari `0,50` ke `0,90`?

### Sheet 4 — Confusion Matrix (Heatmap)
- **Sumber data:** `confusion_matrix.csv`
- **Columns:** `label_prediksi`
- **Rows:** `label_aktual`
- **Marks:** `Square`
- **Color:** `AVG(proporsi_kelas_aktual)` (gunakan palet warna tunggal bergradasi seperti *Blue* atau *Blue-Teal* agar sel kelas minoritas tetap kontras).
- **Text / Label:** Tampilkan `jenis` (`TN`/`FP`/`FN`/`TP`), `SUM(jumlah)`, dan `AVG(proporsi_kelas_aktual)` (`0,00%`).
- **Filter Interaktif:** `nama_model` (*Single Value List* / *Dropdown*) untuk beralih antara `Baseline Asli` (`FP = 134.533`) dan `Model Utama` (`FP = 35.121`, turun `73,89%`).

---

## 3. Penyusunan Dashboard Lokal

1. Buat satu *Dashboard* berukuran *Desktop Browser* (`1366 × 768` atau *Automatic*).
2. Tambahkan judul persis di bagian atas:
   **Analisis dan Klasifikasi Alamat Bitcoin yang Terindikasi Ransomware Menggunakan Random Forest Berbasis Apache Spark**
3. Tambahkan kartu KPI ringkas di bawah judul menggunakan angka aktual:
   - Total Dataset: **2.916.697 baris** | **2.631.095 alamat unik**
   - Prevalensi Ransomware: **41.413 baris (1,42%)**
   - Model Utama (`thr=0,27`): **Precision 13,78%**, **Recall 77,04%**, **F1 23,37%**, **PR-AUC 0,3783**, **Bal. Acc 85,47%**
   - Penurunan False Positive vs Baseline: **-73,89%** (`134.533` → `35.121`)
   - PR-AUC Tertinggi (Model 11 Fitur): **0,4141**
4. Susun keempat sheet dalam tata letak 2×2 dan sertakan catatan kaki:
   *“Catatan: Label `white` berarti belum diketahui terkait ransomware, bukan berarti alamat tersebut pasti aman. Seluruh metrik evaluasi model berasal dari test set identik (N = 582.780).”*
5. Simpan workbook secara lokal (`File → Save As` ke `visualizations/tableau_local/`). **Jangan dipublikasikan** sampai seluruh tahap final disetujui.
