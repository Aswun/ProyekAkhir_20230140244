#!/usr/bin/env python3
"""
Dashboard Visualisasi Interaktif Lokal (Streamlit + Plotly + pandas)
Judul: Analisis dan Klasifikasi Alamat Bitcoin yang Terindikasi Ransomware
       Menggunakan Random Forest Berbasis Apache Spark

Struktur 4 tab seimbang (50% Analisis Data, 50% Klasifikasi & Evaluasi Random Forest).
Membaca hanya berkas CSV ringkasan di visualizations/tableau_local/.
"""

from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN & PALET TEMA WARM ESPRESSO — COKLAT & KREM
# ==============================================================================
PROJECT_TITLE = (
    "Analisis dan Klasifikasi Alamat Bitcoin yang Terindikasi Ransomware "
    "Menggunakan Random Forest Berbasis Apache Spark"
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "visualizations" / "tableau_local"

COLORS = {
    "Baseline": "#A1887F",
    "Tahap Perbaikan": "#BCAAA4",
    "Model Utama": "#4E342E",
    "Model 11 Fitur": "#8C6239",
    "Titik Operasi Presisi Tinggi": "#C65D21",
    "Ablasi Tanpa Waktu": "#9E2A2B",
    "White (belum diketahui terkait ransomware)": "#7F5539",
    "Ransomware (terindikasi)": "#C65D21",
}

st.set_page_config(
    page_title="Dashboard BitcoinHeist Ransomware — Spark RF",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# CUSTOM CSS — WARM ESPRESSO, COKLAT GELAP & KREM
# ==============================================================================
def inject_custom_css():
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 3.4rem;
            padding-bottom: 2.2rem;
            max-width: 1380px;
        }
        .hero-card {
            background: linear-gradient(135deg, #3E2723 0%, #5D4037 55%, #6F4E37 100%);
            color: #FFFDF9;
            padding: 1.5rem 1.8rem;
            border-radius: 12px;
            margin-top: 0.35rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 16px rgba(62, 39, 35, 0.14);
        }
        .hero-badge {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            background: rgba(250, 246, 240, 0.18);
            color: #F5E6D3;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }
        .hero-title {
            font-size: 1.45rem;
            font-weight: 700;
            line-height: 1.32;
            margin: 0;
            color: #FFFDF9;
        }
        .method-note {
            background: #F4E9DC;
            border: 1px solid #DFCBB6;
            border-left: 4px solid #8D5524;
            border-radius: 8px;
            padding: 0.78rem 1rem;
            font-size: 0.88rem;
            color: #2C1E16;
            line-height: 1.5;
            margin-bottom: 1.1rem;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFDF9;
            border: 1px solid #E5D6C5;
            border-top: 3px solid #6F4E37;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 5px rgba(62, 39, 35, 0.06);
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.82rem;
            font-weight: 600;
            color: #6D5547;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.45rem;
            font-weight: 700;
            color: #2C1E16;
        }
        button[data-baseweb="tab"] {
            font-weight: 600;
            font-size: 0.92rem;
            padding: 0.6rem 1.05rem;
            color: #6D5547;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #3E2723;
            border-bottom-color: #6F4E37;
        }
        section[data-testid="stSidebar"] {
            border-right: 1px solid #E5D6C5;
        }
        .sidebar-box {
            background: #FFFDF9;
            border: 1px solid #E5D6C5;
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            font-size: 0.84rem;
            color: #3E2723;
            line-height: 1.55;
            margin-bottom: 0.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# HELPER FORMAT ANGKA & PLOTLY
# ==============================================================================
def fmt_int(val) -> str:
    return f"{int(round(float(val))):,}".replace(",", ".")


def fmt_dec(val, digits: int = 4) -> str:
    return f"{float(val):.{digits}f}".replace(".", ",")


def fmt_pct(val, digits: int = 2) -> str:
    return f"{float(val) * 100:.{digits}f}%".replace(".", ",")


def fmt_compact(val: float) -> str:
    v = float(val)
    if abs(v) >= 1e9:
        return f"{fmt_dec(v / 1e9, 2)} M"
    if abs(v) >= 1e6:
        return f"{fmt_dec(v / 1e6, 2)} Jt"
    if abs(v) >= 1e3:
        return fmt_int(v)
    return fmt_dec(v, 2)


def style_plotly(fig, height: int = 430):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFDF9",
        font=dict(family="Inter, DejaVu Sans, sans-serif", size=12, color="#2C1E16"),
        title_font=dict(size=14, color="#3E2723"),
        height=height,
        margin=dict(l=52, r=28, t=58, b=52),
        hoverlabel=dict(bgcolor="#3E2723", font_color="#FFFDF9", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor="#D5C4B2", tickfont=dict(color="#3E2723"))
    fig.update_yaxes(gridcolor="#EAE0D5", linecolor="#D5C4B2", tickfont=dict(color="#3E2723"))
    return fig


def build_cm_figure(sub_cm: pd.DataFrame, model_name: str, height: int = 400):
    lbl_w = "White (belum diketahui terkait ransomware)"
    lbl_r = "Ransomware (terindikasi)"
    short_w = "White<br>(belum diketahui)"
    short_r = "Ransomware<br>(terindikasi)"

    def get_cell(aktual, pred):
        row = sub_cm[(sub_cm["label_aktual"] == aktual) & (sub_cm["label_prediksi"] == pred)].iloc[0]
        return int(row["jumlah"]), float(row["proporsi_kelas_aktual"])

    tn_n, tn_p = get_cell(lbl_w, lbl_w)
    fp_n, fp_p = get_cell(lbl_w, lbl_r)
    fn_n, fn_p = get_cell(lbl_r, lbl_w)
    tp_n, tp_p = get_cell(lbl_r, lbl_r)

    z_vals = [[tn_p, fp_p], [fn_p, tp_p]]
    z_text = [
        [
            f"True Negative (TN)<br><b>{fmt_int(tn_n)}</b><br>({fmt_pct(tn_p, 2)})",
            f"False Positive (FP)<br><b>{fmt_int(fp_n)}</b><br>({fmt_pct(fp_p, 2)})",
        ],
        [
            f"False Negative (FN)<br><b>{fmt_int(fn_n)}</b><br>({fmt_pct(fn_p, 2)})",
            f"True Positive (TP)<br><b>{fmt_int(tp_n)}</b><br>({fmt_pct(tp_p, 2)})",
        ],
    ]

    warm_scale = (
        [[0.0, "#FAF3E8"], [0.45, "#D7B899"], [1.0, "#6D4C41"]]
        if model_name == "Baseline Asli"
        else [[0.0, "#FAF3E8"], [0.45, "#C68B59"], [1.0, "#3E2723"]]
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=[short_w, short_r],
            y=[short_w, short_r],
            text=z_text,
            texttemplate="%{text}",
            textfont={"size": 12.5},
            colorscale=warm_scale,
            zmin=0.0,
            zmax=1.0,
            colorbar=dict(title="Proporsi", tickformat=".0%", thickness=14),
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Proporsi kelas aktual: %{z:.2%}<extra></extra>",
        )
    )
    style_plotly(fig, height=height)
    fig.update_layout(
        title=f"Confusion Matrix — {model_name}",
        xaxis_title="Label Prediksi",
        yaxis_title="Label Aktual",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=95, r=20, t=50, b=55),
    )
    return fig, (tn_n, fp_n, fn_n, tp_n)


@st.cache_data
def load_data():
    df_class = pd.read_csv(DATA_DIR / "class_distribution.csv")
    df_model = pd.read_csv(DATA_DIR / "model_comparison.csv").drop_duplicates(subset=["model_id"])
    df_thr = pd.read_csv(DATA_DIR / "threshold_validation.csv")
    df_cm = pd.read_csv(DATA_DIR / "confusion_matrix.csv")
    df_year = pd.read_csv(DATA_DIR / "activity_by_year.csv")
    df_feat = pd.read_csv(DATA_DIR / "feature_summary_by_class.csv")
    df_fam = pd.read_csv(DATA_DIR / "top_ransomware_families.csv")
    return df_class, df_model, df_thr, df_cm, df_year, df_feat, df_fam


def main():
    inject_custom_css()
    df_class, df_model, df_thr, df_cm, df_year, df_feat, df_fam = load_data()

    # ==========================================================================
    # HEADER BANNER & CATATAN METODOLOGIS
    # ==========================================================================
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-badge">Dashboard Demonstrasi Lokal • Apache Spark MLlib</div>
            <h1 class="hero-title">{PROJECT_TITLE}</h1>
        </div>
        <div class="method-note">
            <strong>Catatan Metodologis:</strong> Label <strong>White (0)</strong> berarti <strong>belum diketahui terkait ransomware</strong>
            berdasarkan pelabelan dataset BitcoinHeist, <strong>bukan bukti bahwa alamat tersebut pasti aman</strong>.
            Seluruh evaluasi klasifikasi menggunakan <em>test set</em> identik (582.780 baris; overlap alamat antar-partisi = 0).
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ==========================================================================
    # KARTU KPI RINGKASAN AKTUAL
    # ==========================================================================
    total_rows = int(df_class["jumlah_baris"].sum())
    unique_addr = int(df_class.drop_duplicates(subset=["partisi"])["alamat_unik_partisi"].sum())
    total_ransom = int(df_class.loc[df_class["label_bin"] == 1, "jumlah_baris"].sum())
    ransom_prop = total_ransom / total_rows

    row_utama = df_model.loc[df_model["model_id"] == "7_1_fitur_asli_8"].iloc[0]
    row_base = df_model.loc[df_model["model_id"] == "0_baseline_80"].iloc[0]
    fp_utama = int(row_utama["test_fp"])
    fp_base = int(row_base["test_fp"])
    fp_pct = ((fp_utama - fp_base) / fp_base) * 100.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Baris Dataset", fmt_int(total_rows))
    c2.metric("Alamat Bitcoin Unik", fmt_int(unique_addr))
    c3.metric("Proporsi Ransomware", fmt_pct(ransom_prop, 2), f"{fmt_int(total_ransom)} baris")
    c4.metric(
        "False Positive Model Utama",
        fmt_int(fp_utama),
        f"{fmt_dec(fp_pct, 2)}% vs Baseline ({fmt_int(fp_base)})",
        delta_color="inverse",
    )

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Precision Model Utama", fmt_pct(row_utama["test_precision"], 2))
    c6.metric("Recall Model Utama", fmt_pct(row_utama["test_recall"], 2))
    c7.metric("PR-AUC Model Utama", fmt_dec(row_utama["test_pr_auc"], 4))
    c8.metric("Balanced Accuracy Utama", fmt_pct(row_utama["test_bal_acc"], 2))

    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

    # ==========================================================================
    # SIDEBAR RINGKASAN
    # ==========================================================================
    with st.sidebar:
        st.markdown("### Informasi Proyek")
        st.markdown(
            """
            <div class="sidebar-box">
                <strong>Fokus:</strong> Analisis pola alamat Bitcoin dan klasifikasi indikasi ransomware<br/>
                <strong>Dataset:</strong> BitcoinHeist UCI (2011–2018)<br/>
                <strong>Keluarga Ransomware:</strong> 28 keluarga (digabung ke label biner 1)<br/>
                <strong>Split Anti-Leakage:</strong> Berdasarkan address (overlap = 0)
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### Model Random Forest Utama")
        st.markdown(
            """
            <div class="sidebar-box">
                <strong>Fitur:</strong> 8 fitur asli (year, day, length, weight, count, looped, neighbors, income)<br/>
                <strong>Bobot Kelas:</strong> 10:1 (hanya di data latih)<br/>
                <strong>Parameter:</strong> 50 pohon, maxDepth 14, maxBins 128, minInst 10<br/>
                <strong>Threshold:</strong> 0,27 (utama) • 0,58 (presisi tinggi)
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ==========================================================================
    # 4 TAB SEIMBANG: 2 TAB ANALISIS DATA + 2 TAB KLASIFIKASI & EVALUASI RF
    # ==========================================================================
    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Distribusi Kelas & Tren Tahunan",
        "2. Karakteristik Fitur & Keluarga Ransomware",
        "3. Hasil Klasifikasi Random Forest",
        "4. Evaluasi Threshold & Pengaruh Fitur",
    ])

    # --------------------------------------------------------------------------
    # TAB 1: ANALISIS — DISTRIBUSI KELAS & TREN AKTIVITAS TAHUNAN
    # --------------------------------------------------------------------------
    with tab1:
        st.subheader("A. Distribusi Kelas pada Dataset dan Partisi Split Berbasis Alamat")

        col_opt1, col_opt2 = st.columns([3, 1.3])
        partisi_pilihan = col_opt1.multiselect(
            "Filter Partisi Split Berbasis Alamat",
            options=["Train", "Validation", "Test"],
            default=["Train", "Validation", "Test"],
        )
        skala_log = col_opt2.toggle("Skala logaritmik (sumbu Y)", value=True)

        if not partisi_pilihan:
            st.info("Pilih minimal satu partisi (Train, Validation, atau Test) untuk menampilkan distribusi kelas.")
        else:
            ordered_partisi = [p for p in ["Train", "Validation", "Test"] if p in partisi_pilihan]
            df_cls_filt = df_class[df_class["partisi"].isin(ordered_partisi)].copy()

            df_total_cls = df_cls_filt.groupby(["label_bin", "label"], as_index=False)["jumlah_baris"].sum()
            tot_sel = df_total_cls["jumlah_baris"].sum()
            df_total_cls["proporsi"] = df_total_cls["jumlah_baris"] / tot_sel if tot_sel else 0.0
            df_total_cls["teks"] = df_total_cls.apply(
                lambda r: f"{fmt_int(r['jumlah_baris'])}<br>({fmt_pct(r['proporsi'], 2)})", axis=1
            )

            col_g1, col_g2 = st.columns(2)
            with col_g1:
                fig_tot = px.bar(
                    df_total_cls,
                    x="label",
                    y="jumlah_baris",
                    color="label",
                    text="teks",
                    color_discrete_map=COLORS,
                    title="Distribusi Total Kelas (Partisi Terpilih)",
                    labels={"label": "Kategori Label", "jumlah_baris": "Jumlah Baris"},
                )
                fig_tot.update_traces(
                    textposition="outside",
                    textfont=dict(size=11, color="#2C1E16"),
                    cliponaxis=False,
                )
                style_plotly(fig_tot, height=440)
                fig_tot.update_layout(
                    showlegend=False,
                    bargap=0.38,
                    yaxis_type="log" if skala_log else "linear",
                    margin=dict(l=52, r=24, t=64, b=80),
                )
                if skala_log:
                    fig_tot.update_yaxes(range=[3.0, 7.3])
                st.plotly_chart(fig_tot, width="stretch")

            with col_g2:
                df_cls_filt["teks"] = df_cls_filt.apply(
                    lambda r: f"{fmt_int(r['jumlah_baris'])}<br>({fmt_pct(r['proporsi_partisi'], 2)})", axis=1
                )
                fig_split = px.bar(
                    df_cls_filt,
                    x="partisi",
                    y="jumlah_baris",
                    color="label",
                    barmode="group",
                    text="teks",
                    category_orders={"partisi": ordered_partisi},
                    color_discrete_map=COLORS,
                    title="Distribusi Kelas per Partisi Terpilih",
                    labels={"partisi": "Partisi", "jumlah_baris": "Jumlah Baris", "label": "Kategori Label"},
                )
                fig_split.update_traces(
                    textposition="outside",
                    textangle=0,
                    textfont=dict(size=10, color="#2C1E16"),
                    cliponaxis=False,
                )
                style_plotly(fig_split, height=440)
                fig_split.update_layout(
                    bargap=0.30,
                    bargroupgap=0.16,
                    yaxis_type="log" if skala_log else "linear",
                    legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, title_text=""),
                    margin=dict(l=52, r=24, t=64, b=95),
                )
                if skala_log:
                    fig_split.update_yaxes(range=[3.0, 7.3])
                st.plotly_chart(fig_split, width="stretch")

        st.divider()
        st.subheader("B. Tren Aktivitas Alamat Bitcoin per Tahun (2011–2018)")

        mode_tren = st.radio(
            "Tampilan Grafik Tren Tahunan",
            options=[
                "Jumlah Kasus Ransomware per Tahun",
                "Proporsi (%) Ransomware per Tahun",
                "Perbandingan White dan Ransomware (Skala Log)",
            ],
            horizontal=True,
        )

        df_yr_r = df_year[df_year["label_bin"] == 1].copy()
        if mode_tren == "Jumlah Kasus Ransomware per Tahun":
            fig_yr = px.line(
                df_yr_r,
                x="year",
                y="jumlah_baris",
                markers=True,
                text=df_yr_r["jumlah_baris"].apply(fmt_int),
                title="Jumlah Catatan Aktivitas Terindikasi Ransomware per Tahun",
                labels={"year": "Tahun", "jumlah_baris": "Jumlah Baris Ransomware"},
            )
            fig_yr.update_traces(
                line=dict(color="#C65D21", width=3),
                marker=dict(size=9, color="#3E2723"),
                textposition="top center",
                textfont=dict(size=10.5, color="#2C1E16"),
            )
            style_plotly(fig_yr, height=410)
            fig_yr.update_xaxes(dtick=1)
            fig_yr.update_yaxes(range=[0, 18200])
            st.plotly_chart(fig_yr, width="stretch")
        elif mode_tren == "Proporsi (%) Ransomware per Tahun":
            df_yr_r["persen"] = df_yr_r["proporsi_tahun"] * 100.0
            fig_yr = px.bar(
                df_yr_r,
                x="year",
                y="persen",
                text=df_yr_r["proporsi_tahun"].apply(lambda v: fmt_pct(v, 2)),
                title="Persentase Aktivitas Terindikasi Ransomware per Tahun",
                labels={"year": "Tahun", "persen": "Proporsi Ransomware (%)"},
            )
            fig_yr.update_traces(
                marker_color="#8C6239",
                textposition="outside",
                textfont=dict(size=10.5, color="#2C1E16"),
                cliponaxis=False,
            )
            style_plotly(fig_yr, height=410)
            fig_yr.update_xaxes(dtick=1)
            fig_yr.update_yaxes(range=[0, 4.9])
            st.plotly_chart(fig_yr, width="stretch")
        else:
            fig_yr = px.line(
                df_year,
                x="year",
                y="jumlah_baris",
                color="kategori",
                markers=True,
                color_discrete_map=COLORS,
                title="Tren Tahunan White vs Ransomware (Skala Logaritmik)",
                labels={"year": "Tahun", "jumlah_baris": "Jumlah Baris (Skala Log)", "kategori": "Kategori"},
            )
            fig_yr.update_traces(line=dict(width=2.8), marker=dict(size=8))
            style_plotly(fig_yr, height=410)
            fig_yr.update_xaxes(dtick=1)
            fig_yr.update_yaxes(type="log")
            fig_yr.update_layout(
                legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, title_text=""),
                margin=dict(l=52, r=24, t=58, b=85),
            )
            st.plotly_chart(fig_yr, width="stretch")

        st.markdown(
            """
            <div class="method-note">
                <strong>Insight Temporal:</strong> Aktivitas terindikasi ransomware memuncak tajam pada <strong>2013 (7.494 baris)</strong>,
                <strong>2014 (10.319 baris)</strong>, dan <strong>2016 (15.631 baris atau 4,11%)</strong>, lalu turun drastis pada
                <strong>2018 (3 baris)</strong>. Pola gelombang kampanye inilah yang menjelaskan mengapa fitur waktu
                <strong>year</strong> dan <strong>day</strong> sangat berpengaruh dalam klasifikasi.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------------------------
    # TAB 2: ANALISIS — KARAKTERISTIK FITUR & KELUARGA RANSOMWARE
    # --------------------------------------------------------------------------
    with tab2:
        st.subheader("A. Perbandingan Karakteristik Fitur Transaksi Bitcoin antar Kategori")

        fitur_desc = {
            "income": "Penerimaan alamat (satoshi)",
            "weight": "Bobot fraksi koin dari transaksi induk",
            "length": "Panjang jalur transaksi dari koin awal",
            "count": "Jumlah transaksi yang terhubung pada jalur",
            "looped": "Jumlah jalur bercabang yang kembali bertemu",
            "neighbors": "Jumlah alamat tetangga yang mengirim transaksi",
        }
        sel_fitur = st.selectbox(
            "Pilih Fitur Numerik yang Ingin Dianalisis",
            options=list(fitur_desc.keys()),
            format_func=lambda f: f"{f} — {fitur_desc[f]}",
        )

        sub_f = df_feat[df_feat["fitur"] == sel_fitur].copy()
        stat_cols = ["q25", "median", "q75", "mean", "p90"]
        stat_labels = {
            "q25": "Kuartil 1 (Q25)",
            "median": "Median (Q50)",
            "q75": "Kuartil 3 (Q75)",
            "mean": "Rata-rata (Mean)",
            "p90": "Persentil 90 (P90)",
        }
        df_f_melt = sub_f.melt(
            id_vars=["kategori"],
            value_vars=stat_cols,
            var_name="stat_key",
            value_name="nilai",
        )
        df_f_melt["Statistik"] = df_f_melt["stat_key"].map(stat_labels)
        df_f_melt["teks"] = df_f_melt["nilai"].apply(fmt_compact)

        col_f1, col_f2 = st.columns([1.45, 1])
        with col_f1:
            fig_f = px.bar(
                df_f_melt,
                x="Statistik",
                y="nilai",
                color="kategori",
                barmode="group",
                text="teks",
                color_discrete_map=COLORS,
                title=f"Profil Distribusi Fitur {sel_fitur} ({fitur_desc[sel_fitur]})",
                labels={"nilai": f"Nilai {sel_fitur}", "Statistik": "", "kategori": "Kategori"},
            )
            fig_f.update_traces(
                textposition="outside",
                textangle=0,
                textfont=dict(size=10, color="#2C1E16"),
                cliponaxis=False,
            )
            style_plotly(fig_f, height=430)
            fig_f.update_layout(
                bargap=0.28,
                bargroupgap=0.14,
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, title_text=""),
                margin=dict(l=52, r=24, t=58, b=95),
            )
            st.plotly_chart(fig_f, width="stretch")

        with col_f2:
            st.markdown(f"**Ringkasan Angka Aktual Fitur {sel_fitur}**")
            r_w = sub_f[sub_f["label_bin"] == 0].iloc[0]
            r_r = sub_f[sub_f["label_bin"] == 1].iloc[0]
            tbl_stat = pd.DataFrame({
                "Statistik": ["Q25", "Median (Q50)", "Q75", "Mean", "Persentil 90", "Maksimum"],
                "White (belum diketahui)": [
                    fmt_compact(r_w["q25"]), fmt_compact(r_w["median"]), fmt_compact(r_w["q75"]),
                    fmt_compact(r_w["mean"]), fmt_compact(r_w["p90"]), fmt_compact(r_w["max"]),
                ],
                "Ransomware (terindikasi)": [
                    fmt_compact(r_r["q25"]), fmt_compact(r_r["median"]), fmt_compact(r_r["q75"]),
                    fmt_compact(r_r["mean"]), fmt_compact(r_r["p90"]), fmt_compact(r_r["max"]),
                ],
            })
            st.dataframe(tbl_stat, width="stretch", hide_index=True)
            st.caption(
                "Catatan: Nilai fitur pada transaksi Bitcoin memiliki sebaran sangat miring (skewed), "
                "sehingga perbandingan kuartil (Q25, Median, Q75, P90) lebih informatif daripada rata-rata saja."
            )

        st.divider()
        st.subheader("B. Sebaran Keluarga Ransomware pada Dataset (Alasan Label Biner)")

        top_n = st.slider("Tampilkan berapa keluarga ransomware teratas?", min_value=5, max_value=20, value=10)
        df_top_fam = df_fam.head(top_n).copy()
        df_top_fam["teks"] = df_top_fam.apply(
            lambda r: f"{fmt_int(r['jumlah_baris'])} ({fmt_pct(r['proporsi_dari_ransomware'], 2)})", axis=1
        )
        fig_fam = px.bar(
            df_top_fam.sort_values("jumlah_baris", ascending=True),
            x="jumlah_baris",
            y="keluarga_ransomware",
            orientation="h",
            text="teks",
            title=f"Top {top_n} Keluarga Ransomware dari Total 28 Keluarga (41.413 Baris)",
            labels={"jumlah_baris": "Jumlah Baris", "keluarga_ransomware": ""},
        )
        fig_fam.update_traces(
            marker_color="#6F4E37",
            textposition="outside",
            textfont=dict(size=10.5, color="#2C1E16"),
            cliponaxis=False,
        )
        style_plotly(fig_fam, height=430)
        fig_fam.update_xaxes(range=[0, 15800])
        fig_fam.update_layout(margin=dict(l=20, r=70, t=58, b=48))
        st.plotly_chart(fig_fam, width="stretch")

        top5_pct = df_fam.head(5)["proporsi_dari_ransomware"].sum()
        st.markdown(
            f"""
            <div class="method-note">
                <strong>Mengapa Label Biner Digunakan?</strong> Lima keluarga ransomware terbesar mencakup
                <strong>{fmt_pct(top5_pct, 2)}</strong> dari seluruh kasus positif, sedangkan banyak keluarga lain hanya
                memiliki 1 hingga 10 baris transaksi. Menggabungkan seluruh 28 keluarga ke kelas biner <strong>1</strong>
                menjaga fokus deteksi alamat terindikasi ransomware tanpa fragmentasi kelas minoritas yang ekstrem.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------------------------
    # TAB 3: KLASIFIKASI — HASIL KLASIFIKASI RANDOM FOREST (CONFUSION MATRIX)
    # --------------------------------------------------------------------------
    with tab3:
        st.subheader("Hasil Klasifikasi Random Forest pada Test Set Identik (582.780 Baris)")

        cm_mode = st.radio(
            "Tampilan Hasil Klasifikasi",
            options=["Bandingkan Berdampingan (Baseline vs Model Utama)", "Model Utama", "Baseline Asli"],
            horizontal=True,
        )

        if cm_mode == "Bandingkan Berdampingan (Baseline vs Model Utama)":
            col_cm1, col_cm2 = st.columns(2)
            with col_cm1:
                fig_b, (tn_b, fp_b, fn_b, tp_b) = build_cm_figure(
                    df_cm[df_cm["nama_model"] == "Baseline Asli"], "Baseline Asli", height=390
                )
                st.plotly_chart(fig_b, width="stretch")
                b1, b2 = st.columns(2)
                b1.metric("FP Baseline Asli", fmt_int(fp_b))
                b2.metric("FN Baseline Asli", fmt_int(fn_b))
            with col_cm2:
                fig_u, (tn_u, fp_u, fn_u, tp_u) = build_cm_figure(
                    df_cm[df_cm["nama_model"] == "Model Utama"], "Model Utama", height=390
                )
                st.plotly_chart(fig_u, width="stretch")
                u1, u2 = st.columns(2)
                u1.metric("FP Model Utama", fmt_int(fp_u), f"{fmt_dec(((fp_u - fp_b)/fp_b)*100, 2)}%", delta_color="inverse")
                u2.metric("FN Model Utama", fmt_int(fn_u), f"+{fmt_int(fn_u - fn_b)}", delta_color="inverse")
        else:
            fig_s, (tn_n, fp_n, fn_n, tp_n) = build_cm_figure(
                df_cm[df_cm["nama_model"] == cm_mode], cm_mode, height=430
            )
            st.plotly_chart(fig_s, width="stretch")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("True Negative (TN)", fmt_int(tn_n))
            m2.metric("False Positive (FP)", fmt_int(fp_n))
            m3.metric("False Negative (FN)", fmt_int(fn_n))
            m4.metric("True Positive (TP)", fmt_int(tp_n))

        st.markdown(
            """
            <div class="method-note">
                <strong>Ringkasan Hasil Klasifikasi:</strong> Model Random Forest Utama (8 fitur asli, bobot 10:1,
                50 pohon, kedalaman 14, threshold 0,27) berhasil mendeteksi <strong>5.611 dari 7.283 kasus ransomware (Recall 77,04%)</strong>
                sambil memangkas alarm palsu (False Positive) sebesar <strong>73,89%</strong> dibanding konfigurasi baseline
                (turun 99.412 kasus, dari 134.533 menjadi 35.121) dengan Precision meningkat 2,93x menjadi <strong>13,78%</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------------------------
    # TAB 4: EVALUASI — THRESHOLD & RINGKASAN PENGARUH FITUR / PENINGKATAN
    # --------------------------------------------------------------------------
    with tab4:
        st.subheader("A. Trade-off Precision dan Recall terhadap Threshold Probabilitas")
        st.caption(
            "Kurva menampilkan hasil penyisiran threshold pada Validation Set (Tahap 4, rentang 0,50–0,90). "
            "Garis vertikal 0,27 menandai threshold Model Utama (cakupan tinggi) dan 0,58 menandai titik operasi presisi tinggi (Max-F1 Validation)."
        )

        fig_thr = go.Figure()
        series_cfg = [
            ("precision", "Precision", "#C65D21", "solid"),
            ("recall", "Recall", "#3E2723", "solid"),
            ("f1", "F1-Score", "#8C6239", "dash"),
            ("balanced_accuracy", "Balanced Accuracy", "#B08968", "dot"),
        ]
        for col_name, lbl, clr, dash_style in series_cfg:
            fig_thr.add_trace(
                go.Scatter(
                    x=df_thr["threshold"],
                    y=df_thr[col_name],
                    mode="lines+markers",
                    name=lbl,
                    line=dict(color=clr, width=2.8, dash=dash_style),
                    marker=dict(size=8),
                    hovertemplate=f"<b>{lbl}</b><br>Threshold: %{{x:.2f}}<br>Nilai: %{{y:.4f}}<extra></extra>",
                )
            )
        fig_thr.add_vline(
            x=0.27, line_width=2, line_dash="dashdot", line_color="#3E2723",
            annotation_text="0,27 — Model Utama", annotation_position="top right",
        )
        fig_thr.add_vline(
            x=0.58, line_width=2, line_dash="dashdot", line_color="#C65D21",
            annotation_text="0,58 — Presisi Tinggi", annotation_position="bottom right",
        )
        fig_thr.add_hline(
            y=0.75, line_width=1.4, line_dash="dot", line_color="#8D7B68",
            annotation_text="Batas Syarat Recall ≥ 0,75", annotation_position="top left",
        )
        style_plotly(fig_thr, height=420)
        fig_thr.update_layout(
            title="Perubahan Metrik terhadap Threshold (Validation Set)",
            xaxis_title="Threshold Probabilitas Kelas Ransomware",
            yaxis_title="Nilai Metrik (0,00 – 1,00)",
            xaxis=dict(range=[0.20, 0.93], dtick=0.05),
            yaxis=dict(range=[0.0, 1.06]),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
            margin=dict(l=52, r=24, t=54, b=82),
        )
        st.plotly_chart(fig_thr, width="stretch")

        sel_thr = st.select_slider(
            "Inspeksi Nilai Aktual pada Data Validasi Threshold (Tahap 4)",
            options=df_thr["threshold"].tolist(),
            value=0.65,
            format_func=lambda x: fmt_dec(x, 2),
        )
        r_thr = df_thr.loc[df_thr["threshold"] == sel_thr].iloc[0]
        t1, t2, t3, t4, t5, t6 = st.columns(6)
        t1.metric("Precision (Val)", fmt_dec(r_thr["precision"], 4))
        t2.metric("Recall (Val)", fmt_dec(r_thr["recall"], 4))
        t3.metric("F1-Score (Val)", fmt_dec(r_thr["f1"], 4))
        t4.metric("Balanced Acc (Val)", fmt_dec(r_thr["balanced_accuracy"], 4))
        t5.metric("FP (Val)", fmt_int(r_thr["fp"]))
        t6.metric("FN (Val)", fmt_int(r_thr["fn"]))

        st.divider()
        st.subheader("B. Ringkasan Peningkatan Random Forest & Pengaruh Fitur Waktu (year, day)")

        ringkas_ids = [
            "0_baseline_80",
            "7_1_fitur_asli_8",
            "7_3_fitur_tambahan_dengan_waktu_11",
            "8_1_fitur_asli_8_at_val_max_f1",
            "7_2_tanpa_year_day_6",
        ]
        label_ringkas = {
            "0_baseline_80": "Baseline Asli (8 fitur, thr 0,50)",
            "7_1_fitur_asli_8": "Model Utama (8 fitur, thr 0,27)",
            "7_3_fitur_tambahan_dengan_waktu_11": "Model 11 Fitur (+3 rasio graf, thr 0,25)",
            "8_1_fitur_asli_8_at_val_max_f1": "Titik Operasi Presisi Tinggi (thr 0,58)",
            "7_2_tanpa_year_day_6": "Ablasi Tanpa year & day (6 fitur)",
        }
        df_ringkas = df_model[df_model["model_id"].isin(ringkas_ids)].copy()
        df_ringkas["label_grafik"] = df_ringkas["model_id"].map(label_ringkas)

        metrik_opt = {
            "test_pr_auc": ("PR-AUC (Lebih Tinggi Lebih Baik)", False),
            "test_fp": ("False Positive (Lebih Rendah Lebih Baik)", True),
            "test_precision": ("Precision (Lebih Tinggi Lebih Baik)", False),
            "test_recall": ("Recall (Lebih Tinggi Lebih Baik)", False),
            "test_f1": ("F1-Score (Lebih Tinggi Lebih Baik)", False),
            "test_bal_acc": ("Balanced Accuracy (Lebih Tinggi Lebih Baik)", False),
        }
        sel_m_key = st.selectbox(
            "Pilih Metrik Ringkasan Evaluasi (Test Set)",
            options=list(metrik_opt.keys()),
            format_func=lambda k: metrik_opt[k][0],
        )
        m_title, is_int_m = metrik_opt[sel_m_key]
        df_plot_r = df_ringkas.sort_values(sel_m_key, ascending=not is_int_m).copy()
        df_plot_r["teks"] = df_plot_r[sel_m_key].apply(fmt_int if is_int_m else lambda v: fmt_dec(v, 4))

        fig_r = px.bar(
            df_plot_r,
            x=sel_m_key,
            y="label_grafik",
            color="kategori_model",
            orientation="h",
            text="teks",
            color_discrete_map=COLORS,
            title=f"Ringkasan Evaluasi Random Forest — {m_title}",
            labels={sel_m_key: m_title.split(" (")[0], "label_grafik": ""},
        )
        fig_r.update_traces(textposition="outside", textfont=dict(size=10.5, color="#2C1E16"), cliponaxis=False)
        style_plotly(fig_r, height=380)
        if is_int_m:
            fig_r.update_xaxes(range=[0, 225000])
        else:
            fig_r.update_xaxes(range=[0, max(df_plot_r[sel_m_key]) * 1.24])
        fig_r.update_layout(showlegend=False, margin=dict(l=20, r=60, t=54, b=45))
        st.plotly_chart(fig_r, width="stretch")

        st.markdown(
            """
            <div class="method-note">
                <strong>Keterbatasan Fitur Waktu:</strong> Penghapusan fitur <strong>year</strong> dan <strong>day</strong>
                menurunkan PR-AUC dari <strong>0,3783</strong> menjadi <strong>0,1132 (-70,09%)</strong> dan menaikkan
                False Positive menjadi <strong>187.320</strong>. Sementara itu, penambahan 3 fitur rasio graf (Model 11 Fitur)
                mencapai PR-AUC tertinggi sebesar <strong>0,4141</strong>, dan menaikkan threshold ke <strong>0,58</strong>
                menghasilkan Precision <strong>40,98%</strong> dengan hanya <strong>4.366</strong> False Positive.
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
