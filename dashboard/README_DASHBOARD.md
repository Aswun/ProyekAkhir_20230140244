# Panduan Dashboard Visualisasi Interaktif Lokal

**Judul Proyek:** Analisis dan Klasifikasi Alamat Bitcoin yang Terindikasi Ransomware Menggunakan Random Forest Berbasis Apache Spark  
**Jenis Dashboard:** Dashboard demonstrasi lokal berbasis web (**Streamlit + Plotly + pandas**), dijalankan melalui `localhost`.  
**Status Publikasi:** **Belum dipublikasikan ke Tableau Public** (tidak membuat akun dan tidak membuat tautan publik).

---

## 1. Dependensi

Dashboard menggunakan virtual environment proyek (`.venv`) dengan pustaka Python berikut (tercatat pada `requirements.txt` di root proyek):

- `streamlit`
- `plotly`
- `pandas`

Konfigurasi tema visual (Warm Espresso — Coklat Gelap, Coklat, dan Krem) tersimpan pada `.streamlit/config.toml` di root proyek dan diselaraskan dengan seluruh diagram Plotly pada `dashboard/app.py`.

Dashboard **tidak menjalankan Apache Spark** dan **tidak membaca dataset mentah** (`BitcoinHeistData.csv`); seluruh angka dibaca langsung dari 7 file CSV ringkasan (4 CSV hasil eksperimen + 3 CSV ringkasan EDA) yang sudah diekspor.

---

## 2. Perintah Menjalankan Dashboard

Dari direktori root proyek (`/home/aswin/Documents/Code/Etc/proyek-bigdata`):

```bash
bash dashboard/run_dashboard.sh
```

Atau secara langsung melalui Streamlit di `.venv`:

```bash
.venv/bin/streamlit run dashboard/app.py --server.address localhost --server.port 8501
```

Anda juga dapat menentukan port lain (misalnya `8502`):

```bash
bash dashboard/run_dashboard.sh 8502
```

---

## 3. Alamat Localhost

Setelah perintah dijalankan, buka browser ke alamat:

```text
http://localhost:8501
```

---

## 4. Sumber Data CSV

Seluruh angka pada dashboard dibaca dari direktori relatif `visualizations/tableau_local/` di root proyek. Path relatif ini membuat dokumentasi tetap berlaku saat proyek dipindahkan atau di-clone ke direktori lain:

1. `class_distribution.csv` — distribusi kelas pada partisi `Train`, `Validation`, dan `Test`.
2. `activity_by_year.csv` — tren jumlah dan proporsi aktivitas `White (belum diketahui terkait ransomware)` vs `Ransomware (terindikasi)` per tahun (2011–2018).
3. `feature_summary_by_class.csv` — ringkasan statistik (`Q25`, `median`, `Q75`, `mean`, `P90`, `max`) 6 fitur transaksi per kategori kelas.
4. `top_ransomware_families.csv` — distribusi 28 keluarga ransomware pada dataset.
5. `model_comparison.csv` — perbandingan konfigurasi model unik pada *test set* identik (`N = 582.780`, tanpa duplikasi baris model identik).
6. `threshold_validation.csv` — perubahan `precision`, `recall`, `f1`, dan `balanced_accuracy` terhadap `threshold` (`0,50`–`0,90`) pada *validation set* (Tahap 4).
7. `confusion_matrix.csv` — sel `TN`, `FP`, `FN`, dan `TP` untuk `Baseline Asli` dan `Model Utama` pada *test set*.

> **Catatan Metodologis:** Label `white` ditulis sebagai **`White (belum diketahui terkait ransomware)`** dan bukan bukti bahwa alamat Bitcoin tersebut pasti aman.

---

## 5. Penjelasan Setiap Tab

1. **Ringkasan (Bagian Atas):** Kartu KPI interaktif menampilkan jumlah baris (`2.916.697`), alamat unik (`2.631.095`), proporsi ransomware (`1,42%`), False Positive model utama (`35.121`, turun `73,89%`), Precision (`13,78%`), Recall (`77,04%`), PR-AUC (`0,3783`), dan Balanced Accuracy (`85,47%`).
2. **Tab 1 — Distribusi Kelas & Tren Tahunan (Analisis):** Distribusi total & per partisi (`Train`, `Validation`, `Test`) dengan filter dinamis + grafik tren aktivitas per tahun (2011–2018).
3. **Tab 2 — Karakteristik Fitur & Keluarga Ransomware (Analisis):** Profil statistik 6 fitur transaksi (`income`, `weight`, `length`, `count`, `looped`, `neighbors`) antara `white` dan `ransomware` + distribusi keluarga ransomware teratas (alasan binerisasi).
4. **Tab 3 — Hasil Klasifikasi Random Forest (Klasifikasi):** Heatmap Confusion Matrix (`TN`, `FP`, `FN`, `TP`) dengan mode **Bandingkan Berdampingan** maupun tunggal (`Model Utama` / `Baseline Asli`).
5. **Tab 4 — Evaluasi Threshold & Pengaruh Fitur (Evaluasi):** Kurva *trade-off* Precision–Recall terhadap threshold (`0,27` & `0,58`) + ringkasan peningkatan Baseline → Model Utama, Model 11 Fitur, dan ablasi `year`/`day`.

---

## 6. Cara Menghentikan Dashboard

Tekan **`Ctrl + C`** pada terminal tempat `run_dashboard.sh` atau `streamlit run` sedang berjalan.

---

## 7. Cara Memindahkan Data ke Tableau Public (Jika Nanti Diperlukan)

Empat berkas CSV evaluasi model utama (`class_distribution.csv`, `model_comparison.csv`, `threshold_validation.csv`, `confusion_matrix.csv`) beserta 3 berkas CSV ringkasan EDA yang dipakai dashboard ini berada di `visualizations/tableau_local/` dan sudah siap diimpor ke Tableau:

1. Buka aplikasi **Tableau Public Desktop** (pada Windows/macOS).
2. Pilih *Connect → Text File*, lalu impor file CSV yang dibutuhkan dari `visualizations/tableau_local/`. Empat CSV evaluasi mendukung empat sheet yang dijelaskan di bawah; tiga CSV EDA mendukung analisis tren tahunan, profil fitur, dan keluarga ransomware.
3. Ikuti panduan penyusunan 4 sheet yang telah disiapkan di `visualizations/tableau_local/README_TABLEAU_LOCAL.md` (Distribusi Kelas, Perbandingan Model, Precision & Recall terhadap Threshold, serta Confusion Matrix).
4. Setelah tata letak dashboard selesai, gunakan menu *File → Save to Tableau Public As...* dan pastikan visibilitas diatur ke publik agar tautan dapat diakses dosen.
