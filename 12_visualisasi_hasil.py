#!/usr/bin/env python3
"""
12_visualisasi_hasil.py

Menghasilkan 7 grafik akademik (PNG 300 DPI) dan tabel ringkas CSV
dari hasil eksperimen yang sudah tersedia di folder results/.
Tidak menjalankan ulang pelatihan model dan tidak mengubah file hasil eksperimen.
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# ==============================================================================
# KONFIGURASI PATH & GAYA AKADEMIK
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
VIZ_DIR = BASE_DIR / "visualizations"

PROJECT_TITLE = (
    "Analisis dan Klasifikasi Alamat Bitcoin yang Terindikasi Ransomware\n"
    "Menggunakan Random Forest Berbasis Apache Spark"
)

# Palet warna akademik yang kontras dan ramah buta warna (Okabe-Ito / Tol inspired)
COLORS = {
    "baseline": "#6C757D",          # Abu-abu gelap (Baseline)
    "baseline_light": "#ADB5BD",    # Abu-abu terang
    "utama": "#1B4F72",             # Biru navy akademik (Model Utama)
    "fitur11": "#117A65",           # Hijau teal akademik (Model 11 Fitur)
    "presisi_tinggi": "#D35400",    # Oranye bata (Titik Operasi Presisi Tinggi)
    "ablasi": "#A93226",            # Merah marun (Ablasi Tanpa year & day)
    "ablasi_9": "#CB4335",          # Merah lebih cerah (Ablasi 9 fitur)
    "white_cls": "#2E86AB",         # Biru sedang (Kelas White)
    "ransom_cls": "#C0392B",        # Merah (Kelas Ransomware)
    "accent": "#7D3C98",            # Ungu aksen (F1 / referensi)
    "grid": "#D5DBDB",
    "text": "#1C2833",
}


def setup_academic_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "axes.edgecolor": "#4D5656",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def fmt_int_id(val: int) -> str:
    """Format bilangan bulat dengan pemisah ribuan titik (gaya Indonesia)."""
    return f"{int(round(val)):,}".replace(",", ".")


def fmt_dec_id(val: float, digits: int = 4) -> str:
    """Format bilangan desimal dengan koma (gaya Indonesia)."""
    return f"{val:.{digits}f}".replace(".", ",")


def fmt_pct_id(val: float, digits: int = 2) -> str:
    """Format persentase dengan koma (gaya Indonesia)."""
    return f"{val * 100:.{digits}f}%".replace(".", ",")


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def add_header(fig, subtitle: str, top_margin: float = 0.86):
    fig.suptitle(
        PROJECT_TITLE,
        fontsize=12.5,
        fontweight="bold",
        color=COLORS["text"],
        y=0.975,
        linespacing=1.25,
    )
    fig.text(
        0.5,
        top_margin + 0.035,
        subtitle,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#2C3E50",
    )


# ==============================================================================
# GRAFIK 1: DISTRIBUSI KELAS WHITE DAN RANSOMWARE
# ==============================================================================
def plot_01_distribusi_kelas(split_data: dict):
    dist = split_data["label_distribution"]
    rows = split_data["rows"]
    uniq = split_data["unique_addresses"]

    train_w, train_r = dist["train"]["0"], dist["train"]["1"]
    val_w, val_r = dist["validation"]["0"], dist["validation"]["1"]
    test_w, test_r = dist["test"]["0"], dist["test"]["1"]

    total_w = train_w + val_w + test_w
    total_r = train_r + val_r + test_r
    total_all = rows["total"]
    imbalance_ratio = total_w / total_r

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8))
    fig.subplots_adjust(top=0.80, bottom=0.15, left=0.08, right=0.97, wspace=0.28)
    add_header(
        fig,
        "1. Distribusi Kelas White (0) dan Ransomware (1) pada Dataset BitcoinHeist",
        top_margin=0.84,
    )

    # Panel A: Total Dataset (Skala Linear)
    classes = ["White (0)\n[Belum diketahui terkait\nransomware]", "Ransomware (1)\n[Terindikasi]"]
    counts = [total_w, total_r]
    pcts = [total_w / total_all, total_r / total_all]
    bar_colors = [COLORS["white_cls"], COLORS["ransom_cls"]]

    bars1 = ax1.bar(classes, counts, width=0.52, color=bar_colors, edgecolor="#2C3E50", linewidth=0.8)
    ax1.set_title("A. Distribusi Total Seluruh Dataset (Skala Linear)", pad=10)
    ax1.set_ylabel("Jumlah Baris Transaksi")
    ax1.set_ylim(0, total_w * 1.18)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_int_id(x)))
    ax1.grid(axis="y", linestyle="--", color=COLORS["grid"], alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for bar, cnt, pct in zip(bars1, counts, pcts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total_w * 0.02,
            f"{fmt_int_id(cnt)}\n({fmt_pct_id(pct, 2)})",
            ha="center",
            va="bottom",
            fontsize=9.8,
            fontweight="bold",
            color=COLORS["text"],
        )

    info_text = (
        f"Total baris: {fmt_int_id(total_all)}\n"
        f"Alamat unik: {fmt_int_id(uniq['total'])}\n"
        f"Rasio ketidakseimbangan: {fmt_dec_id(imbalance_ratio, 2)} : 1"
    )
    ax1.text(
        0.97,
        0.82,
        info_text,
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=9.0,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8F9F9", edgecolor="#BDC3C7"),
    )

    # Panel B: Distribusi per Split Berbasis Alamat (Skala Logaritmik)
    splits = [
        f"Train\n({fmt_pct_id(rows['train']/total_all, 2)} baris)\n{fmt_int_id(uniq['train'])} alamat",
        f"Validation\n({fmt_pct_id(rows['validation']/total_all, 2)} baris)\n{fmt_int_id(uniq['validation'])} alamat",
        f"Test\n({fmt_pct_id(rows['test']/total_all, 2)} baris)\n{fmt_int_id(uniq['test'])} alamat",
    ]
    w_vals = [train_w, val_w, test_w]
    r_vals = [train_r, val_r, test_r]
    x = np.arange(len(splits))
    w_bar = 0.35

    b_w = ax2.bar(x - w_bar / 2, w_vals, width=w_bar, label="White (0)", color=COLORS["white_cls"], edgecolor="#2C3E50", linewidth=0.8)
    b_r = ax2.bar(x + w_bar / 2, r_vals, width=w_bar, label="Ransomware (1)", color=COLORS["ransom_cls"], edgecolor="#2C3E50", linewidth=0.8)

    ax2.set_yscale("log")
    ax2.set_ylim(1000, total_w * 4.0)
    ax2.set_title("B. Distribusi per Bagian Split Berbasis Alamat (Skala Log)", pad=10)
    ax2.set_ylabel("Jumlah Baris (Skala Logaritmik)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(splits, fontsize=9.0)
    ax2.grid(axis="y", linestyle="--", color=COLORS["grid"], alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#BDC3C7")

    split_totals = [rows["train"], rows["validation"], rows["test"]]
    for bar, cnt in zip(b_w, w_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.15,
            fmt_int_id(cnt),
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=COLORS["white_cls"],
        )
    for bar, cnt, tot in zip(b_r, r_vals, split_totals):
        prev = cnt / tot
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.15,
            f"{fmt_int_id(cnt)}\n({fmt_pct_id(prev, 2)})",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color=COLORS["ransom_cls"],
        )

    overlaps = split_data["overlaps"]
    fig.text(
        0.5,
        0.025,
        f"Sumber: tahap2_split_summary.json | Overlap alamat antar-split = "
        f"{overlaps['train_validation']} (Train-Val), {overlaps['train_test']} (Train-Test), "
        f"{overlaps['validation_test']} (Val-Test).",
        ha="center",
        fontsize=8.8,
        color="#566573",
        style="italic",
    )

    out_path = VIZ_DIR / "01_distribusi_kelas.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ==============================================================================
# HELPER CONFUSION MATRIX (GRAFIK 2 & 3)
# ==============================================================================
def plot_confusion_matrix_single(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    subtitle: str,
    config_note: str,
    metrics_note: str,
    source_note: str,
    cmap_name: str,
    out_path: Path,
):
    cm = np.array([[tn, fp], [fn, tp]], dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = cm / row_sums

    fig, ax = plt.subplots(figsize=(9.4, 7.2))
    fig.subplots_adjust(top=0.79, bottom=0.22, left=0.15, right=0.89)
    add_header(fig, subtitle, top_margin=0.85)

    # Warna berdasar proporsi per baris aktual agar kedua kelas terbaca seimbang
    im = ax.imshow(cm_pct, interpolation="nearest", cmap=cmap_name, vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Proporsi terhadap Kelas Aktual", fontsize=9.5, fontweight="bold")
    cbar.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_pct_id(x, 0)))

    labels = ["White (0)", "Ransomware (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_yticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Label Prediksi", labelpad=10)
    ax.set_ylabel("Label Aktual", labelpad=10)
    ax.set_title(config_note, fontsize=9.8, fontweight="normal", color="#34495E", pad=12)

    cell_names = [
        ["True Negative (TN)", "False Positive (FP)"],
        ["False Negative (FN)", "True Positive (TP)"],
    ]

    for i in range(2):
        for j in range(2):
            val_int = int(cm[i, j])
            val_pct = cm_pct[i, j]
            text_color = "white" if val_pct >= 0.55 else COLORS["text"]
            ax.text(
                j,
                i,
                f"{cell_names[i][j]}\n\n{fmt_int_id(val_int)}\n({fmt_pct_id(val_pct, 2)} kelas aktual)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.8,
                fontweight="bold",
                linespacing=1.25,
            )

    # Garis pemisah sel
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    fig.text(
        0.5,
        0.10,
        metrics_note,
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=COLORS["text"],
        linespacing=1.4,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F4F6F7", edgecolor="#BDC3C7"),
    )
    fig.text(
        0.5,
        0.025,
        source_note,
        ha="center",
        fontsize=8.5,
        color="#566573",
        style="italic",
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_02_cm_baseline(exp_by_id: dict):
    row = exp_by_id["0_baseline_80"]
    tn, fp = int(row["test_tn"]), int(row["test_fp"])
    fn, tp = int(row["test_fn"]), int(row["test_tp"])
    total = tn + fp + fn + tp

    config_note = (
        f"Konfigurasi: {row['fitur']} | Bobot {row['bobot_kelas']} | "
        f"T={row['numTrees']}, D={row['maxDepth']}, Bins={row['maxBins']}, "
        f"MinInst={row['minInst']} | Threshold={fmt_dec_id(float(row['threshold']), 2)}"
    )
    metrics_note = (
        f"Test Set (N = {fmt_int_id(total)})   |   "
        f"Precision = {fmt_dec_id(float(row['test_precision']), 4)}   |   "
        f"Recall = {fmt_dec_id(float(row['test_recall']), 4)}\n"
        f"F1-Score = {fmt_dec_id(float(row['test_f1']), 4)}   |   "
        f"PR-AUC = {fmt_dec_id(float(row['test_pr_auc']), 4)}   |   "
        f"Balanced Accuracy = {fmt_dec_id(float(row['test_bal_acc']), 4)}"
    )
    return plot_confusion_matrix_single(
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        subtitle="2. Confusion Matrix Baseline Asli (Test Set)",
        config_note=config_note,
        metrics_note=metrics_note,
        source_note="Sumber: ringkasan_seluruh_eksperimen.csv (model_id: 0_baseline_80)",
        cmap_name="Blues",
        out_path=VIZ_DIR / "02_confusion_matrix_baseline.png",
    )


def plot_03_cm_model_utama(best_cfg: dict, exp_by_id: dict):
    tm = best_cfg["test_metrics_primary"]
    hp = best_cfg["hyperparameters"]
    base_fp = int(exp_by_id["0_baseline_80"]["test_fp"])

    tn, fp = int(tm["tn"]), int(tm["fp"])
    fn, tp = int(tm["fn"]), int(tm["tp"])
    total = tn + fp + fn + tp
    fp_diff = fp - base_fp
    fp_pct = (fp_diff / base_fp) * 100.0

    config_note = (
        f"Konfigurasi: {best_cfg['num_features']} fitur asli | Bobot {int(hp['weight_ratio'])}:1 | "
        f"T={hp['numTrees']}, D={hp['maxDepth']}, Bins={hp['maxBins']}, "
        f"MinInst={hp['minInstancesPerNode']} | Threshold={fmt_dec_id(float(tm['locked_val_threshold']), 2)}"
    )
    metrics_note = (
        f"Test Set (N = {fmt_int_id(total)})   |   "
        f"Precision = {fmt_dec_id(float(tm['precision']), 4)}   |   "
        f"Recall = {fmt_dec_id(float(tm['recall']), 4)}   |   "
        f"F1 = {fmt_dec_id(float(tm['f1']), 4)}\n"
        f"PR-AUC = {fmt_dec_id(float(tm['pr_auc']), 4)}   |   "
        f"Balanced Acc = {fmt_dec_id(float(tm['balanced_accuracy']), 4)}   |   "
        f"FP vs Baseline: {fmt_int_id(fp_diff)} ({fmt_dec_id(fp_pct, 2)}%)"
    )
    return plot_confusion_matrix_single(
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        subtitle="3. Confusion Matrix Model Utama Terpilih (Test Set)",
        config_note=config_note,
        metrics_note=metrics_note,
        source_note="Sumber: konfigurasi_model_terbaik.json & ringkasan_seluruh_eksperimen.csv (model_id: 7_1_fitur_asli_8)",
        cmap_name="YlGnBu",
        out_path=VIZ_DIR / "03_confusion_matrix_model_utama.png",
    )


# ==============================================================================
# GRAFIK 4: PERBANDINGAN METRIK UTAMA (TEST SET)
# ==============================================================================
def plot_04_perbandingan_metrik(exp_by_id: dict):
    models = [
        ("0_baseline_80", "Baseline Asli\n(8 fitur, bobot 67,38:1, thr=0,50)", COLORS["baseline"]),
        ("7_1_fitur_asli_8", "Model Utama\n(8 fitur, bobot 10:1, thr=0,27)", COLORS["utama"]),
        ("7_3_fitur_tambahan_dengan_waktu_11", "Model 11 Fitur\n(8 fitur + 3 rasio graf, thr=0,25)", COLORS["fitur11"]),
        ("8_1_fitur_asli_8_at_val_max_f1", "Titik Operasi Presisi Tinggi\n(Model Utama @ Max-F1 Val, thr=0,58)", COLORS["presisi_tinggi"]),
    ]

    metrics = [
        ("test_precision", "Precision"),
        ("test_recall", "Recall"),
        ("test_f1", "F1-Score"),
        ("test_pr_auc", "PR-AUC"),
        ("test_bal_acc", "Balanced Accuracy"),
    ]

    fig, ax = plt.subplots(figsize=(12.8, 6.4))
    fig.subplots_adjust(top=0.80, bottom=0.18, left=0.07, right=0.98)
    add_header(
        fig,
        "4. Perbandingan Metrik Evaluasi pada Test Set (N = 582.780)",
        top_margin=0.85,
    )

    x = np.arange(len(metrics))
    width = 0.19
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(models))

    for (mid, label, color), offset in zip(models, offsets):
        row = exp_by_id[mid]
        vals = [float(row[col]) for col, _ in metrics]
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=label,
            color=color,
            edgecolor="#2C3E50",
            linewidth=0.7,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.014,
                fmt_dec_id(v, 3),
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=COLORS["text"],
                rotation=0,
            )

    ax.set_ylabel("Nilai Metrik (0,00 – 1,00)")
    ax.set_ylim(0, 1.07)
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=10.5, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: fmt_dec_id(y, 2)))
    ax.grid(axis="y", linestyle="--", color=COLORS["grid"], alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=4,
        frameon=True,
        facecolor="#F8F9F9",
        edgecolor="#BDC3C7",
        fontsize=8.8,
    )

    fig.text(
        0.5,
        0.018,
        "Sumber: ringkasan_seluruh_eksperimen.csv & konfigurasi_model_terbaik.json (Evaluasi Test Set identik)",
        ha="center",
        fontsize=8.5,
        color="#566573",
        style="italic",
    )

    out_path = VIZ_DIR / "04_perbandingan_metrik.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ==============================================================================
# GRAFIK 5: PRECISION DAN RECALL TERHADAP THRESHOLD (VALIDATION SET)
# ==============================================================================
def plot_05_precision_recall_threshold(thr_rows: list[dict], weight_rows: list[dict]):
    thresholds = [float(r["threshold"]) for r in thr_rows]
    precisions = [float(r["precision"]) for r in thr_rows]
    recalls = [float(r["recall"]) for r in thr_rows]
    f1s = [float(r["f1"]) for r in thr_rows]

    # Cari titik terpilih (thr=0.65) dan titik max F1 (thr=0.80) dari data
    idx_sel = min(range(len(thresholds)), key=lambda i: abs(thresholds[i] - 0.65))
    idx_max_f1 = max(range(len(f1s)), key=lambda i: f1s[i])

    fig, ax = plt.subplots(figsize=(11.4, 6.5))
    fig.subplots_adjust(top=0.80, bottom=0.18, left=0.09, right=0.96)
    add_header(
        fig,
        "5. Kurva Precision, Recall, dan F1-Score terhadap Threshold Probabilitas (Validation Set — Tahap 4)",
        top_margin=0.85,
    )

    ax.plot(
        thresholds,
        recalls,
        marker="o",
        linewidth=2.4,
        markersize=7,
        color=COLORS["utama"],
        label="Recall (Sensitivitas)",
    )
    ax.plot(
        thresholds,
        precisions,
        marker="s",
        linewidth=2.4,
        markersize=7,
        color=COLORS["presisi_tinggi"],
        label="Precision",
    )
    ax.plot(
        thresholds,
        f1s,
        marker="^",
        linewidth=2.0,
        linestyle="--",
        markersize=6.5,
        color=COLORS["fitur11"],
        label="F1-Score",
    )

    # Garis syarat Recall >= 0,75
    ax.axhline(
        0.75,
        color="#7F8C8D",
        linestyle=":",
        linewidth=1.5,
        label="Batas Syarat Recall ≥ 0,75",
    )

    # Garis vertikal threshold terpilih (0,65) dan Max-F1 (0,80)
    thr_sel = thresholds[idx_sel]
    thr_f1 = thresholds[idx_max_f1]
    ax.axvline(thr_sel, color=COLORS["utama"], linestyle="-.", linewidth=1.3, alpha=0.75)
    ax.axvline(thr_f1, color=COLORS["fitur11"], linestyle="-.", linewidth=1.3, alpha=0.75)

    # Anotasi titik terpilih (0,65)
    ax.annotate(
        f"Threshold Terpilih (Recall ≥ 0,75): {fmt_dec_id(thr_sel, 2)}\n"
        f"Recall = {fmt_dec_id(recalls[idx_sel], 4)} | Precision = {fmt_dec_id(precisions[idx_sel], 4)}\n"
        f"F1 = {fmt_dec_id(f1s[idx_sel], 4)}",
        xy=(thr_sel, recalls[idx_sel]),
        xytext=(0.515, 0.52),
        fontsize=8.8,
        fontweight="bold",
        color=COLORS["text"],
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#EBF5FB", edgecolor=COLORS["utama"]),
        arrowprops=dict(arrowstyle="->", color=COLORS["utama"], lw=1.3),
    )

    # Anotasi titik Max-F1 Validation Tahap 4 (0,80)
    ax.annotate(
        f"Max-F1 Validasi (Tahap 4): thr = {fmt_dec_id(thr_f1, 2)}\n"
        f"Precision = {fmt_dec_id(precisions[idx_max_f1], 4)} | Recall = {fmt_dec_id(recalls[idx_max_f1], 4)}\n"
        f"F1 = {fmt_dec_id(f1s[idx_max_f1], 4)}",
        xy=(thr_f1, f1s[idx_max_f1]),
        xytext=(0.715, 0.42),
        fontsize=8.8,
        fontweight="bold",
        color=COLORS["text"],
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#E8F8F5", edgecolor=COLORS["fitur11"]),
        arrowprops=dict(arrowstyle="->", color=COLORS["fitur11"], lw=1.3),
    )

    # Label nilai pada setiap titik Precision & Recall agar mudah dibaca
    for t, p, r in zip(thresholds, precisions, recalls):
        offset_r = -0.052 if abs(t - 0.85) < 1e-6 else 0.025
        ax.text(t, r + offset_r, fmt_dec_id(r, 3), ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=COLORS["utama"])
        offset_p = -0.052 if t in (0.50, 0.55, 0.80) else 0.024
        ax.text(t, p + offset_p, fmt_dec_id(p, 3), ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=COLORS["presisi_tinggi"])

    # Catatan konteks dari tahap5_weights_validation_calibrated.csv
    w10 = next(r for r in weight_rows if r["config_name"] == "4_ratio_10_1")
    wbal = next(r for r in weight_rows if r["config_name"] == "2_balanced_full")
    ax.set_title(
        f"Model Baseline Pipeline (Train 64%, Bobot {fmt_dec_id(float(wbal['weight_ratio']), 2)}:1) — "
        f"PR-AUC Validasi Konstan = {fmt_dec_id(float(thr_rows[0]['pr_auc']), 4)}",
        fontsize=9.8,
        fontweight="normal",
        color="#34495E",
        pad=10,
    )

    ax.set_xlabel("Threshold Probabilitas Kelas Ransomware")
    ax.set_ylabel("Nilai Metrik (0,00 – 1,00)")
    ax.set_xlim(0.48, 0.92)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xticks(thresholds)
    ax.set_xticklabels([fmt_dec_id(t, 2) for t in thresholds])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: fmt_dec_id(y, 2)))
    ax.grid(True, linestyle="--", color=COLORS["grid"], alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#BDC3C7")

    fig.text(
        0.5,
        0.022,
        f"Sumber: tahap4_threshold_validation.csv & tahap5_weights_validation_calibrated.csv\n"
        f"Catatan Tahap 5: Pelunakan bobot ke 10:1 (thr={fmt_dec_id(float(w10['threshold']), 2)}) "
        f"menaikkan PR-AUC Validasi dari {fmt_dec_id(float(wbal['pr_auc']), 4)} menjadi {fmt_dec_id(float(w10['pr_auc']), 4)}.",
        ha="center",
        fontsize=8.4,
        color="#566573",
        style="italic",
        linespacing=1.35,
    )

    out_path = VIZ_DIR / "05_precision_recall_vs_threshold.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ==============================================================================
# GRAFIK 6: PERBANDINGAN PR-AUC (BASELINE, MODEL UTAMA, 11 FITUR, ABLASI)
# ==============================================================================
def plot_06_pr_auc_ablasi(exp_by_id: dict, ablation_rows: list[dict]):
    abl_by_id = {r["exp_id"]: r for r in ablation_rows}

    base_pr = float(exp_by_id["0_baseline_80"]["test_pr_auc"])
    utama_pr = float(abl_by_id["1_fitur_asli_8"]["pr_auc"])
    fitur11_pr = float(abl_by_id["3_fitur_tambahan_dengan_waktu_11"]["pr_auc"])
    abl6_pr = float(abl_by_id["2_tanpa_year_day_6"]["pr_auc"])
    abl9_pr = float(abl_by_id["4_fitur_tambahan_tanpa_waktu_9"]["pr_auc"])

    items = [
        ("Ablasi Tanpa year & day\n(6 Fitur Perilaku, RF Tuned)", abl6_pr, COLORS["ablasi"]),
        ("Ablasi Tanpa year & day\n(6 Perilaku + 3 Rasio Graf = 9 Fitur)", abl9_pr, COLORS["ablasi_9"]),
        ("Baseline Asli\n(8 Fitur Asli, T=20/D=10, Bobot 67,38:1)", base_pr, COLORS["baseline"]),
        ("Model Utama Terpilih\n(8 Fitur Asli + year & day, RF Tuned)", utama_pr, COLORS["utama"]),
        ("Model 11 Fitur\n(8 Fitur Asli + 3 Rasio Graf, RF Tuned)", fitur11_pr, COLORS["fitur11"]),
    ]

    labels = [it[0] for it in items]
    values = [it[1] for it in items]
    colors = [it[2] for it in items]

    fig, ax = plt.subplots(figsize=(11.8, 6.2))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.31, right=0.95)
    add_header(
        fig,
        "6. Perbandingan PR-AUC pada Test Set: Baseline, Model Utama, Model 11 Fitur, dan Ablasi Waktu",
        top_margin=0.85,
    )

    y = np.arange(len(items))
    bars = ax.barh(y, values, height=0.58, color=colors, edgecolor="#2C3E50", linewidth=0.8)

    # Garis vertikal acuan Baseline Asli
    ax.axvline(base_pr, color=COLORS["baseline"], linestyle="--", linewidth=1.3, alpha=0.8)

    for idx, (bar, v) in enumerate(zip(bars, values)):
        ratio_vs_base = v / base_pr
        if idx == 2:
            note = f"{fmt_dec_id(v, 4)}  (Acuan Baseline)"
        elif idx in (0, 1):
            drop_vs_utama = ((v - utama_pr) / utama_pr) * 100.0
            note = f"{fmt_dec_id(v, 4)}  ({fmt_dec_id(drop_vs_utama, 1)}% vs Model Utama)"
        else:
            note = f"{fmt_dec_id(v, 4)}  ({fmt_dec_id(ratio_vs_base, 2)}x Baseline)"
        ax.text(
            v + 0.008,
            bar.get_y() + bar.get_height() / 2,
            note,
            va="center",
            ha="left",
            fontsize=9.3,
            fontweight="bold",
            color=COLORS["text"],
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.6, fontweight="bold")
    ax.set_xlabel("Nilai PR-AUC pada Test Set (Semakin Tinggi Semakin Baik)")
    ax.set_xlim(0, 0.56)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_dec_id(x, 2)))
    ax.grid(axis="x", linestyle="--", color=COLORS["grid"], alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.025,
        "Sumber: ringkasan_seluruh_eksperimen.csv & tahap7_feature_ablation_test.csv | "
        "Penghapusan fitur year & day menurunkan PR-AUC secara drastis dari 0,3783 menjadi 0,1132.",
        ha="center",
        fontsize=8.5,
        color="#566573",
        style="italic",
    )

    out_path = VIZ_DIR / "06_perbandingan_pr_auc_ablasi.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ==============================================================================
# GRAFIK 7: PERBANDINGAN FALSE POSITIVE DAN FALSE NEGATIVE (TEST SET)
# ==============================================================================
def plot_07_perbandingan_fp_fn(exp_by_id: dict):
    configs = [
        ("0_baseline_80", "Baseline\nAsli\n(thr=0,50)", COLORS["baseline"]),
        ("4_threshold_065", "Baseline +\nThr Val\n(thr=0,65)", COLORS["baseline_light"]),
        ("7_1_fitur_asli_8", "Model\nUtama\n(thr=0,27)", COLORS["utama"]),
        ("7_3_fitur_tambahan_dengan_waktu_11", "Model\n11 Fitur\n(thr=0,25)", COLORS["fitur11"]),
        ("8_1_fitur_asli_8_at_val_max_f1", "Presisi\nTinggi\n(thr=0,58)", COLORS["presisi_tinggi"]),
        ("7_2_tanpa_year_day_6", "Ablasi\n6 Fitur\n(thr=0,12)", COLORS["ablasi"]),
    ]

    labels = [c[1] for c in configs]
    colors = [c[2] for c in configs]
    fps = [int(exp_by_id[c[0]]["test_fp"]) for c in configs]
    fns = [int(exp_by_id[c[0]]["test_fn"]) for c in configs]
    base_fp = fps[0]
    base_fn = fns[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.5))
    fig.subplots_adjust(top=0.80, bottom=0.20, left=0.07, right=0.98, wspace=0.20)
    add_header(
        fig,
        "7. Perbandingan False Positive (FP) dan False Negative (FN) pada Test Set (N = 582.780)",
        top_margin=0.85,
    )

    x = np.arange(len(configs))

    # Panel A: False Positive
    b_fp = ax1.bar(x, fps, width=0.58, color=colors, edgecolor="#2C3E50", linewidth=0.8)
    ax1.set_title("A. False Positive — Alarm Palsu (Lebih Rendah Lebih Baik)", fontsize=10.8, pad=10)
    ax1.set_ylabel("Jumlah Kasus False Positive (FP)")
    ax1.set_ylim(0, max(fps) * 1.22)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: fmt_int_id(v)))
    ax1.grid(axis="y", linestyle="--", color=COLORS["grid"], alpha=0.85)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for i, (bar, fp) in enumerate(zip(b_fp, fps)):
        if i == 0:
            lbl = f"{fmt_int_id(fp)}\n(Acuan)"
        else:
            pct = ((fp - base_fp) / base_fp) * 100.0
            sign = "+" if pct > 0 else ""
            lbl = f"{fmt_int_id(fp)}\n({sign}{fmt_dec_id(pct, 1)}%)"
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(fps) * 0.02,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=COLORS["text"],
        )

    # Panel B: False Negative
    b_fn = ax2.bar(x, fns, width=0.58, color=colors, edgecolor="#2C3E50", linewidth=0.8)
    ax2.set_title("B. False Negative — Ransomware Lolos (Lebih Rendah Lebih Baik)", fontsize=10.8, pad=10)
    ax2.set_ylabel("Jumlah Kasus False Negative (FN)")
    ax2.set_ylim(0, max(fns) * 1.24)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: fmt_int_id(v)))
    ax2.grid(axis="y", linestyle="--", color=COLORS["grid"], alpha=0.85)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for i, (bar, fn) in enumerate(zip(b_fn, fns)):
        diff = fn - base_fn
        if i == 0:
            lbl = f"{fmt_int_id(fn)}\n(Acuan)"
        else:
            sign = "+" if diff > 0 else ""
            lbl = f"{fmt_int_id(fn)}\n({sign}{fmt_int_id(diff)})"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(fns) * 0.02,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=COLORS["text"],
        )

    fig.text(
        0.5,
        0.025,
        "Sumber: ringkasan_seluruh_eksperimen.csv | Total kelas aktual pada Test Set: "
        "White = 575.497, Ransomware = 7.283.",
        ha="center",
        fontsize=8.5,
        color="#566573",
        style="italic",
    )

    out_path = VIZ_DIR / "07_perbandingan_fp_fn.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ==============================================================================
# TABEL RINGKAS FINAL (CSV)
# ==============================================================================
def export_tabel_hasil_final(exp_rows: list[dict]) -> Path:
    kategori_map = {
        "0_baseline_80": ("Baseline", "Baseline Asli (Train 80%)"),
        "3_baseline_64": ("Baseline", "Baseline Pipeline (Train 64%)"),
        "4_threshold_065": ("Tahap Perbaikan", "Baseline + Kalibrasi Threshold (Tahap 4)"),
        "5_weight_10_1": ("Tahap Perbaikan", "Pelunakan Bobot Kelas 10:1 + Thr Val (Tahap 5)"),
        "7_1_fitur_asli_8": ("Model Utama", "Model Utama Terpilih (RF Tuned, 8 Fitur Asli)"),
        "7_3_fitur_tambahan_dengan_waktu_11": ("Model 11 Fitur", "Model 11 Fitur (8 Fitur Asli + 3 Rasio Graf)"),
        "8_1_fitur_asli_8_at_val_max_f1": ("Titik Operasi Presisi Tinggi", "Titik Operasi Presisi Tinggi (Model Utama @ Max-F1 Val)"),
        "7_2_tanpa_year_day_6": ("Ablasi Tanpa Waktu", "Ablasi Tanpa year & day (6 Fitur Perilaku)"),
        "7_4_fitur_tambahan_tanpa_waktu_9": ("Ablasi Tanpa Waktu", "Ablasi Tanpa year & day (6 Perilaku + 3 Rasio Graf)"),
    }

    selected_order = [
        "0_baseline_80",
        "3_baseline_64",
        "4_threshold_065",
        "5_weight_10_1",
        "7_1_fitur_asli_8",
        "7_3_fitur_tambahan_dengan_waktu_11",
        "8_1_fitur_asli_8_at_val_max_f1",
        "7_2_tanpa_year_day_6",
        "7_4_fitur_tambahan_tanpa_waktu_9",
    ]
    exp_by_id = {r["model_id"]: r for r in exp_rows}
    base_fp = int(exp_by_id["0_baseline_80"]["test_fp"])

    out_path = VIZ_DIR / "tabel_hasil_final.csv"
    fieldnames = [
        "kategori_model",
        "model_id",
        "nama_konfigurasi",
        "fitur",
        "bobot_kelas",
        "numTrees",
        "maxDepth",
        "maxBins",
        "minInst",
        "threshold",
        "train_seconds",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_pr_auc",
        "test_bal_acc",
        "test_tn",
        "test_fp",
        "test_fn",
        "test_tp",
        "perubahan_fp_vs_baseline",
        "perubahan_fp_persen_vs_baseline",
    ]

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for mid in selected_order:
            r = exp_by_id[mid]
            kat, nama = kategori_map[mid]
            fp = int(r["test_fp"])
            fp_diff = fp - base_fp
            fp_pct = (fp_diff / base_fp) * 100.0
            writer.writerow({
                "kategori_model": kat,
                "model_id": mid,
                "nama_konfigurasi": nama,
                "fitur": r["fitur"],
                "bobot_kelas": r["bobot_kelas"],
                "numTrees": r["numTrees"],
                "maxDepth": r["maxDepth"],
                "maxBins": r["maxBins"],
                "minInst": r["minInst"],
                "threshold": r["threshold"],
                "train_seconds": r["train_seconds"],
                "test_precision": f"{float(r['test_precision']):.6f}",
                "test_recall": f"{float(r['test_recall']):.6f}",
                "test_f1": f"{float(r['test_f1']):.6f}",
                "test_pr_auc": f"{float(r['test_pr_auc']):.6f}",
                "test_bal_acc": f"{float(r['test_bal_acc']):.6f}",
                "test_tn": r["test_tn"],
                "test_fp": r["test_fp"],
                "test_fn": r["test_fn"],
                "test_tp": r["test_tp"],
                "perubahan_fp_vs_baseline": fp_diff,
                "perubahan_fp_persen_vs_baseline": f"{fp_pct:.2f}",
            })

    return out_path


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    setup_academic_style()

    # Baca seluruh 6 file hasil eksperimen yang ditentukan
    exp_rows = read_csv_rows(RESULTS_DIR / "ringkasan_seluruh_eksperimen.csv")
    thr_rows = read_csv_rows(RESULTS_DIR / "tahap4_threshold_validation.csv")
    weight_rows = read_csv_rows(RESULTS_DIR / "tahap5_weights_validation_calibrated.csv")
    ablation_rows = read_csv_rows(RESULTS_DIR / "tahap7_feature_ablation_test.csv")
    split_data = read_json(RESULTS_DIR / "tahap2_split_summary.json")
    best_cfg = read_json(RESULTS_DIR / "konfigurasi_model_terbaik.json")

    exp_by_id = {r["model_id"]: r for r in exp_rows}

    outputs = [
        plot_01_distribusi_kelas(split_data),
        plot_02_cm_baseline(exp_by_id),
        plot_03_cm_model_utama(best_cfg, exp_by_id),
        plot_04_perbandingan_metrik(exp_by_id),
        plot_05_precision_recall_threshold(thr_rows, weight_rows),
        plot_06_pr_auc_ablasi(exp_by_id, ablation_rows),
        plot_07_perbandingan_fp_fn(exp_by_id),
        export_tabel_hasil_final(exp_rows),
    ]

    print("=== VISUALISASI & TABEL FINAL BERHASIL DIBUAT ===")
    for p in outputs:
        print(f"- {p}")


if __name__ == "__main__":
    main()
