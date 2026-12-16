import html
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pipeline import (
    load_artifacts,
    sanitize_csv_for_export,
    score_applicants,
    validate_batch_dataframe,
    validate_uploaded_file,
)

st.set_page_config(
    page_title="SILENT-SLIK | Credit & Paylater Risk Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURE_LABELS_ID = {
    "MAX_PAY_DELAY_6M": "Keterlambatan Terparah (6 Bln)",
    "PAY_0": "Status Bayar Bulan Terakhir (PAY_0)",
    "AVG_PAY_DELAY_6M": "Rata-Rata Skor Telat (6 Bln)",
    "PAY_2": "Status Bayar 2 Bulan Lalu (PAY_2)",
    "PAY_3": "Status Bayar 3 Bulan Lalu (PAY_3)",
    "PAY_4": "Status Bayar 4 Bulan Lalu (PAY_4)",
    "PAY_5": "Status Bayar 5 Bulan Lalu (PAY_5)",
    "PAY_6": "Status Bayar 6 Bulan Lalu (PAY_6)",
    "UTILIZATION_RATIO_1": "Rasio Pemakaian Limit Terakhir",
    "AVG_UTILIZATION_6M": "Rata-Rata Pemakaian Limit (6 Bln)",
    "PAY_TO_BILL_RATIO_6M": "Rasio Pelunasan terhadap Tagihan",
    "PAYMENT_DEFICIT_1": "Selisih Tagihan vs Bayar Bulan 1",
    "LIMIT_BAL": "Plafon Limit Kredit",
    "PAY_AMT1": "Nominal Pembayaran Bulan 1",
    "PAY_AMT2": "Nominal Pembayaran Bulan 2",
    "PAY_AMT3": "Nominal Pembayaran Bulan 3",
    "PAY_AMT4": "Nominal Pembayaran Bulan 4",
    "PAY_AMT5": "Nominal Pembayaran Bulan 5",
    "PAY_AMT6": "Nominal Pembayaran Bulan 6",
    "BILL_AMT1": "Tagihan Bulan 1",
    "BILL_AMT2": "Tagihan Bulan 2",
    "BILL_AMT3": "Tagihan Bulan 3",
    "BILL_AMT4": "Tagihan Bulan 4",
    "BILL_AMT5": "Tagihan Bulan 5",
    "BILL_AMT6": "Tagihan Bulan 6",
    "AGE": "Usia Nasabah",
    "EDUCATION": "Tingkat Pendidikan",
    "MARRIAGE": "Status Pernikahan",
    "SEX": "Jenis Kelamin",
}


def esc(value) -> str:
    return html.escape(str(value), quote=True)


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');

    :root {
        --bg-canvas: #0B0F19;
        --bg-surface: #111827;
        --bg-elevated: #161F33;
        --border-subtle: rgba(148, 163, 184, 0.16);
        --text-primary: #F8FAFC;
        --text-secondary: #CBD5E1;
        --text-muted: #94A3B8;
        --accent-sky: #38BDF8;
        --accent-emerald: #10B981;
        --status-low: #22C55E;
        --status-med: #F59E0B;
        --status-high: #EF4444;
    }

    html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: #0B0F19 !important;
        color: #F8FAFC !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    [data-testid="stHeader"] {
        background-color: rgba(11, 15, 25, 0.85) !important;
        backdrop-filter: blur(8px);
    }

    [data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid rgba(148, 163, 184, 0.16) !important;
    }

    [data-testid="stSidebar"] * {
        color: #CBD5E1;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #F8FAFC !important;
    }

    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 3rem;
        max-width: 1260px;
    }

    /* Hero Header */
    .hero-shell {
        background: linear-gradient(135deg, #111827 0%, #161F33 58%, #0F172A 100%);
        border: 1px solid rgba(56, 189, 248, 0.26);
        box-shadow: 0 12px 32px rgba(2, 6, 23, 0.55), inset 0 1px 0 rgba(248, 250, 252, 0.06);
        border-radius: 12px;
        padding: 1.4rem 1.65rem;
        margin-bottom: 1.15rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1.25rem;
        animation: fadeSlideIn 220ms cubic-bezier(0.16, 1, 0.3, 1);
    }

    .hero-left {
        flex: 1 1 540px;
        min-width: 0;
    }

    .hero-badge-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.55rem;
        margin-bottom: 0.55rem;
    }

    .badge-live {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.35);
        color: #34D399 !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
    }

    .badge-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: #10B981;
        box-shadow: 0 0 8px #10B981;
    }

    .badge-tag {
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.28);
        color: #38BDF8 !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
    }

    .hero-title {
        color: #F8FAFC !important;
        font-size: clamp(1.35rem, 2.3vw, 1.75rem);
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1.25;
        margin: 0 0 0.4rem 0;
    }

    .hero-desc {
        color: #CBD5E1 !important;
        font-size: 0.92rem;
        line-height: 1.55;
        margin: 0;
    }

    .hero-stats {
        display: flex;
        gap: 0.75rem;
        flex: 0 1 auto;
    }

    .hero-stat-pill {
        background: rgba(11, 15, 25, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 0.7rem 1rem;
        min-width: 128px;
    }

    .hero-stat-label {
        color: #94A3B8 !important;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.2rem;
    }

    .hero-stat-val {
        color: #38BDF8 !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.2rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
    }

    .hero-stat-sub {
        color: #94A3B8 !important;
        font-size: 0.72rem;
        margin-top: 0.15rem;
    }

    /* Panduan Cepat */
    .guide-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
        gap: 0.9rem;
        margin-top: 0.35rem;
    }

    .guide-card {
        background: #161F33;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 1rem 1.1rem;
    }

    .guide-step-num {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        color: #38BDF8 !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.3rem;
    }

    .guide-card h4 {
        color: #F8FAFC !important;
        font-size: 0.96rem;
        font-weight: 600;
        margin: 0 0 0.45rem 0;
    }

    .guide-card p, .guide-card li {
        color: #CBD5E1 !important;
        font-size: 0.85rem;
        line-height: 1.5;
        margin: 0;
    }

    .guide-card ul {
        padding-left: 1.1rem;
        margin: 0.25rem 0 0 0;
    }

    .code-chip {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        background: rgba(56, 189, 248, 0.14);
        color: #38BDF8 !important;
        padding: 0.1rem 0.38rem;
        border-radius: 4px;
    }

    /* Scenario Cards */
    .preset-card {
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        margin-top: 0.35rem;
        margin-bottom: 0.65rem;
        transition: border-color 180ms ease, background-color 180ms ease;
    }

    .preset-card-active {
        background: #161F33;
        border: 1px solid rgba(56, 189, 248, 0.55);
        box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.18);
    }

    .preset-card-title {
        color: #F8FAFC !important;
        font-size: 0.84rem;
        font-weight: 600;
        margin-bottom: 0.2rem;
    }

    .preset-card-desc {
        color: #94A3B8 !important;
        font-size: 0.77rem;
        line-height: 1.4;
        margin: 0;
    }

    /* Decision Banner & Business Translation */
    .decision-card {
        border-radius: 10px;
        padding: 1.05rem 1.2rem;
        border: 1px solid;
        margin: 0.5rem 0 1rem 0;
    }

    .decision-high {
        background: rgba(239, 68, 68, 0.11);
        border-color: rgba(239, 68, 68, 0.38);
    }

    .decision-med {
        background: rgba(245, 158, 11, 0.11);
        border-color: rgba(245, 158, 11, 0.38);
    }

    .decision-low {
        background: rgba(34, 197, 94, 0.11);
        border-color: rgba(34, 197, 94, 0.38);
    }

    .decision-header-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.45rem;
    }

    .decision-badge-high {
        color: #FCA5A5 !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }

    .decision-badge-med {
        color: #FCD34D !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }

    .decision-badge-low {
        color: #86EFAC !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }

    .decision-headline {
        color: #F8FAFC !important;
        font-size: 0.94rem;
        font-weight: 600;
        line-height: 1.45;
        margin: 0 0 0.55rem 0;
    }

    .decision-actions {
        margin: 0;
        padding-left: 1.15rem;
        color: #CBD5E1 !important;
        font-size: 0.84rem;
        line-height: 1.5;
    }

    .decision-actions li {
        margin-bottom: 0.25rem;
        color: #CBD5E1 !important;
    }

    /* Bento Grid KPI Cards */
    .bento-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.75rem;
        margin-top: 0.25rem;
    }

    .bento-card {
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.9rem 1rem;
        transition: transform 180ms cubic-bezier(0.16, 1, 0.3, 1), border-color 180ms ease;
    }

    .bento-card:hover {
        border-color: rgba(56, 189, 248, 0.35);
        transform: translateY(-1px);
    }

    .bento-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.4rem;
        margin-bottom: 0.35rem;
    }

    .bento-label {
        color: #94A3B8 !important;
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    .pill-ok {
        background: rgba(34, 197, 94, 0.15);
        color: #4ADE80 !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.66rem;
        font-weight: 700;
        padding: 0.12rem 0.45rem;
        border-radius: 999px;
    }

    .pill-warn {
        background: rgba(245, 158, 11, 0.16);
        color: #FBBF24 !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.66rem;
        font-weight: 700;
        padding: 0.12rem 0.45rem;
        border-radius: 999px;
    }

    .pill-danger {
        background: rgba(239, 68, 68, 0.16);
        color: #F87171 !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.66rem;
        font-weight: 700;
        padding: 0.12rem 0.45rem;
        border-radius: 999px;
    }

    .bento-val {
        color: #F8FAFC !important;
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.25rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        margin-bottom: 0.2rem;
    }

    .bento-foot {
        color: #94A3B8 !important;
        font-size: 0.76rem;
        line-height: 1.35;
    }

    /* Empty State & Sidebar Card */
    .empty-dropzone {
        background: #111827;
        border: 1px dashed rgba(56, 189, 248, 0.35);
        border-radius: 10px;
        padding: 1.75rem 1.25rem;
        text-align: center;
        margin-top: 0.75rem;
    }

    .empty-dropzone-title {
        color: #F8FAFC !important;
        font-size: 0.96rem;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }

    .empty-dropzone-sub {
        color: #94A3B8 !important;
        font-size: 0.84rem;
        margin: 0;
    }

    .sidebar-spec-card {
        background: #161F33;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 8px;
        padding: 0.85rem 0.95rem;
        margin-top: 0.5rem;
    }

    .sidebar-spec-row {
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        padding: 0.28rem 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.1);
    }

    .sidebar-spec-row:last-child {
        border-bottom: none;
    }

    /* Streamlit Native Component Overrides */
    div[data-testid="stTabs"] button[role="tab"] {
        color: #94A3B8 !important;
        font-weight: 600;
        font-size: 0.9rem;
        padding: 0.65rem 1.05rem;
    }

    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #38BDF8 !important;
        border-bottom-color: #38BDF8 !important;
    }

    div[data-testid="stExpander"] {
        background-color: #111827 !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 10px !important;
    }

    div[data-testid="stExpander"] summary p {
        color: #F8FAFC !important;
        font-weight: 600 !important;
    }

    div[data-testid="stMetric"] {
        background-color: #111827 !important;
        border: 1px solid rgba(148, 163, 184, 0.16) !important;
        border-radius: 10px !important;
        padding: 0.85rem 1rem !important;
    }

    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-family: 'JetBrains Mono', monospace;
    }

    div.stButton > button, div.stDownloadButton > button {
        background-color: #161F33 !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(148, 163, 184, 0.24) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: border-color 160ms ease, transform 160ms ease, background-color 160ms ease;
    }

    div.stButton > button:hover, div.stDownloadButton > button:hover {
        border-color: #38BDF8 !important;
        background-color: #1E293B !important;
        color: #38BDF8 !important;
    }

    div.stButton > button:active {
        transform: scale(0.98);
    }

    @keyframes fadeSlideIn {
        from { opacity: 0; transform: translateY(6px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @media (prefers-reduced-motion: reduce) {
        .hero-shell, .bento-card, div.stButton > button {
            animation: none !important;
            transition: none !important;
        }
    }

    @media (max-width: 768px) {
        .block-container {
            padding-top: 1rem;
            padding-left: 0.85rem;
            padding-right: 0.85rem;
        }
        .hero-shell {
            padding: 1.1rem;
        }
        .hero-stats {
            width: 100%;
        }
        .hero-stat-pill {
            flex: 1 1 0;
            min-width: 0;
        }
        .bento-grid {
            grid-template-columns: 1fr;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model penilaian risiko kredit...")
def init_engine():
    return load_artifacts()


try:
    model, feature_columns, metadata = init_engine()
except Exception:
    st.error("Gagal memuat berkas model prediksi. Periksa ketersediaan file artefak di repositori.")
    st.stop()

# Ambil metrik performa model dari metadata evaluasi
roc_auc_display = "0.7815"
recall_display = "62.8%"
for row in metadata.get("benchmark", []):
    if "XGBoost" in str(row.get("Algoritma", "")):
        if "ROC_AUC" in row:
            roc_auc_display = f"{float(row['ROC_AUC']):.4f}"
        if "Recall" in row:
            recall_display = f"{float(row['Recall']) * 100:.1f}%"

# --- SIDEBAR: KALIBRASI KEBIJAKAN KREDIT ---
with st.sidebar:
    st.markdown("### Kebijakan Risiko Kredit")
    threshold = st.slider(
        "Ambang Batas Risiko Tinggi (Threshold)",
        min_value=0.15,
        max_value=0.85,
        value=0.50,
        step=0.05,
        help=(
            "Batas toleransi risiko perusahaan. Jika skor prediksi nasabah melewati angka ini, "
            "sistem otomatis menandainya sebagai Risiko Tinggi (perlu tindakan pencegahan)."
        ),
    )

    med_cutoff = threshold * 60.0
    high_cutoff = threshold * 100.0
    st.markdown(
        f"""
        <div class="sidebar-spec-card">
            <div class="sidebar-spec-row">
                <span style="color:#4ADE80;font-weight:600;">Risiko Rendah</span>
                <span style="font-family:'JetBrains Mono',monospace;">&lt; {med_cutoff:.0f}%</span>
            </div>
            <div class="sidebar-spec-row">
                <span style="color:#FBBF24;font-weight:600;">Risiko Menengah</span>
                <span style="font-family:'JetBrains Mono',monospace;">{med_cutoff:.0f}% – {high_cutoff - 0.1:.1f}%</span>
            </div>
            <div class="sidebar-spec-row">
                <span style="color:#F87171;font-weight:600;">Risiko Tinggi</span>
                <span style="font-family:'JetBrains Mono',monospace;">&ge; {high_cutoff:.0f}%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Spesifikasi Engine")
    st.markdown(
        f"""
        <div class="sidebar-spec-card">
            <div class="sidebar-spec-row">
                <span style="color:#94A3B8;">Algoritma</span>
                <span style="color:#F8FAFC;font-weight:600;">XGBoost</span>
            </div>
            <div class="sidebar-spec-row">
                <span style="color:#94A3B8;">Jumlah Indikator</span>
                <span style="color:#F8FAFC;font-family:'JetBrains Mono',monospace;">{len(feature_columns)} fitur</span>
            </div>
            <div class="sidebar-spec-row">
                <span style="color:#94A3B8;">Data Latih</span>
                <span style="color:#F8FAFC;font-family:'JetBrains Mono',monospace;">{int(metadata.get('dataset_rows', 30000)):,} nasabah</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- HERO HEADER ---
st.markdown(
    f"""
    <div class="hero-shell">
        <div class="hero-left">
            <div class="hero-badge-row">
                <span class="badge-live"><span class="badge-dot"></span>MODEL AKTIF</span>
                <span class="badge-tag">CREDIT &amp; PAYLATER EARLY WARNING</span>
            </div>
            <h1 class="hero-title">SILENT-SLIK Early Warning Engine</h1>
            <p class="hero-desc">
                Sistem deteksi dini untuk memperkirakan potensi nasabah menunggak cicilan bulan depan
                berdasarkan kebiasaan pemakaian limit, besaran cicilan, dan riwayat keterlambatan 6 bulan terakhir.
            </p>
        </div>
        <div class="hero-stats">
            <div class="hero-stat-pill">
                <div class="hero-stat-label">Skor ROC-AUC</div>
                <div class="hero-stat-val">{esc(roc_auc_display)}</div>
                <div class="hero-stat-sub">Daya pisah risiko</div>
            </div>
            <div class="hero-stat-pill">
                <div class="hero-stat-label">Recall Macet</div>
                <div class="hero-stat-val" style="color:#10B981 !important;">{esc(recall_display)}</div>
                <div class="hero-stat-sub">Kasus terdeteksi dini</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- PANDUAN CEPAT UNTUK PENGGUNA AWAM ---
with st.expander("Panduan Cepat: Apa Ini & Cara Pakainya?", expanded=False):
    st.markdown(
        """
        <div class="guide-grid">
            <div class="guide-card">
                <div class="guide-step-num">01 • Fungsi Utama</div>
                <h4>Mencegah Kredit Macet Lebih Awal</h4>
                <p>
                    Aplikasi ini membantu analis kredit maupun pengguna umum melihat sinyal bahaya
                    <strong>sebelum</strong> nasabah benar-benar gagal bayar bulan depan, cukup dari pola
                    tagihan dan cicilan 6 bulan terakhir.
                </p>
            </div>
            <div class="guide-card">
                <div class="guide-step-num">02 • Cara Pakai 3 Langkah</div>
                <h4>Simulasi Satuan atau Massal</h4>
                <ul>
                    <li><strong>Langkah 1:</strong> Klik salah satu tombol <em>Skenario Uji Cepat</em> atau isi data nasabah secara manual.</li>
                    <li><strong>Langkah 2:</strong> Lihat jarum <em>Probabilitas Gagal Bayar</em> dan rekomendasi tindakan di panel kanan.</li>
                    <li><strong>Langkah 3:</strong> Buka tab <em>Audit Portofolio (CSV)</em> untuk mengecek ratusan nasabah sekaligus.</li>
                </ul>
            </div>
            <div class="guide-card">
                <div class="guide-step-num">03 • Kamus Kode &amp; Istilah</div>
                <h4>Cara Membaca Status Pembayaran</h4>
                <ul>
                    <li><span class="code-chip">-2</span> Kartu tidak dipakai / tanpa tagihan.</li>
                    <li><span class="code-chip">-1</span> Bayar lunas penuh tepat waktu.</li>
                    <li><span class="code-chip">0</span> Bayar sebagian / cicilan minimum (<em>revolving</em>).</li>
                    <li><span class="code-chip">1, 2..</span> Telat bayar 1 bulan, 2 bulan, dst.</li>
                    <li><strong>Threshold:</strong> Batas persen risiko untuk memicu peringatan dini.</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

tab_single, tab_batch, tab_validation = st.tabs([
    "Simulasi Nasabah Tunggal",
    "Audit Portofolio (CSV)",
    "Validasi Model & Fitur",
])


# --- TAB 1: SIMULASI NASABAH TUNGGAL ---
with tab_single:
    presets = {
        "lancar": {
            "label": "Profil Lancar",
            "desc": "Limit besar, pemakaian rendah (<10%), tagihan selalu lunas penuh tiap bulan.",
            "limit": 240000, "age": 35, "sex": 2, "edu": 1, "mar": 1,
            "pay": [-1, -1, -1, -1, -1, -1],
            "bill": [16000, 14500, 15000, 12000, 11000, 9500],
            "pamt": [16000, 14500, 15000, 12000, 11000, 9500],
        },
        "menengah": {
            "label": "Profil Revolving",
            "desc": "Pemakaian limit ~76%, hanya membayar cicilan minimum, pernah telat 1 bulan.",
            "limit": 100000, "age": 29, "sex": 1, "edu": 2, "mar": 2,
            "pay": [0, 0, 1, 0, 0, 0],
            "bill": [76000, 74000, 71000, 68000, 64000, 60000],
            "pamt": [3200, 3000, 2500, 2800, 2600, 2500],
        },
        "macet": {
            "label": "Profil Menunggak",
            "desc": "Limit hampir habis (>98%), menunggak 2–3 bulan berturut-turut, bayar minim.",
            "limit": 50000, "age": 26, "sex": 1, "edu": 3, "mar": 2,
            "pay": [2, 2, 3, 2, 2, 2],
            "bill": [49200, 48500, 47900, 47000, 46200, 45000],
            "pamt": [0, 800, 0, 500, 0, 1000],
        },
    }

    if "active_preset" not in st.session_state:
        st.session_state.active_preset = "menengah"

    st.markdown("**Skenario Uji Cepat** — Klik salah satu profil contoh untuk mengisi formulir otomatis:")
    p_cols = st.columns(3, gap="medium")
    preset_keys = ["lancar", "menengah", "macet"]

    for col_box, p_key in zip(p_cols, preset_keys):
        item = presets[p_key]
        with col_box:
            if st.button(item["label"], key=f"btn_preset_{p_key}", use_container_width=True):
                st.session_state.active_preset = p_key

    cur_key = st.session_state.active_preset
    for col_box, p_key in zip(p_cols, preset_keys):
        item = presets[p_key]
        active_cls = "preset-card preset-card-active" if cur_key == p_key else "preset-card"
        status_tag = " • AKTIF" if cur_key == p_key else ""
        with col_box:
            st.markdown(
                f"""
                <div class="{active_cls}">
                    <div class="preset-card-title">{esc(item["label"])}{esc(status_tag)}</div>
                    <p class="preset-card-desc">{esc(item["desc"])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    cur = presets[cur_key]

    col_input, col_output = st.columns([1.2, 1], gap="large")

    with col_input:
        st.subheader("Data & Histori Transaksi Nasabah")
        r1c1, r1c2 = st.columns(2)
        limit_bal = r1c1.number_input(
            "Limit Kredit (NT$)",
            min_value=10000,
            max_value=1000000,
            value=cur["limit"],
            step=10000,
            help="Total plafon atau batas maksimal pinjaman/kartu kredit yang diberikan kepada nasabah.",
        )
        age = r1c2.number_input(
            "Usia Nasabah (Tahun)",
            min_value=21,
            max_value=75,
            value=cur["age"],
            step=1,
            help="Usia pemegang rekening kredit saat ini dalam tahun.",
        )

        r2c1, r2c2, r2c3 = st.columns(3)
        sex = r2c1.selectbox(
            "Jenis Kelamin",
            options=[1, 2],
            index=0 if cur["sex"] == 1 else 1,
            format_func=lambda v: "Laki-laki" if v == 1 else "Perempuan",
            help="Jenis kelamin nasabah sesuai data identitas pengajuan kredit.",
        )
        education = r2c2.selectbox(
            "Pendidikan Terakhir",
            options=[1, 2, 3, 4],
            index=cur["edu"] - 1,
            format_func=lambda v: {1: "Pascasarjana", 2: "Sarjana", 3: "SMA", 4: "Lainnya"}[v],
            help="Jenjang pendidikan formal terakhir yang diselesaikan nasabah.",
        )
        marriage = r2c3.selectbox(
            "Status Pernikahan",
            options=[1, 2, 3],
            index=cur["mar"] - 1,
            format_func=lambda v: {1: "Menikah", 2: "Lajang", 3: "Lainnya"}[v],
            help="Status perkawinan nasabah saat ini.",
        )

        st.markdown(
            "**Status Keterlambatan 6 Bulan Terakhir** "
            "`(-2: Tanpa Tagihan, -1: Lunas Penuh, 0: Cicil Minimum, 1-8: Telat Bulan)`"
        )
        pay_row1 = st.columns(3)
        pay_0 = pay_row1[0].number_input(
            "Bulan 1 (Terbaru)",
            min_value=-2,
            max_value=8,
            value=cur["pay"][0],
            help="Status pembayaran tagihan bulan terakhir (-1 = lunas tepat waktu, 0 = bayar minimum, >=1 = telat sekian bulan).",
        )
        pay_2 = pay_row1[1].number_input(
            "Bulan 2",
            min_value=-2,
            max_value=8,
            value=cur["pay"][1],
            help="Status pembayaran 2 bulan lalu (-1 = lunas, 0 = cicil minimum, >=1 = telat sekian bulan).",
        )
        pay_3 = pay_row1[2].number_input(
            "Bulan 3",
            min_value=-2,
            max_value=8,
            value=cur["pay"][2],
            help="Status pembayaran 3 bulan lalu (-1 = lunas, 0 = cicil minimum, >=1 = telat sekian bulan).",
        )

        pay_row2 = st.columns(3)
        pay_4 = pay_row2[0].number_input(
            "Bulan 4",
            min_value=-2,
            max_value=8,
            value=cur["pay"][3],
            help="Status pembayaran 4 bulan lalu (-1 = lunas, 0 = cicil minimum, >=1 = telat sekian bulan).",
        )
        pay_5 = pay_row2[1].number_input(
            "Bulan 5",
            min_value=-2,
            max_value=8,
            value=cur["pay"][4],
            help="Status pembayaran 5 bulan lalu (-1 = lunas, 0 = cicil minimum, >=1 = telat sekian bulan).",
        )
        pay_6 = pay_row2[2].number_input(
            "Bulan 6",
            min_value=-2,
            max_value=8,
            value=cur["pay"][5],
            help="Status pembayaran 6 bulan lalu (-1 = lunas, 0 = cicil minimum, >=1 = telat sekian bulan).",
        )

        with st.expander("Rincian Tagihan (BILL_AMT) dan Pembayaran (PAY_AMT) 6 Bulan", expanded=False):
            bills = []
            pamts = []
            for idx in range(6):
                b_col, p_col = st.columns(2)
                b_val = b_col.number_input(
                    f"Tagihan Bulan {idx + 1}",
                    min_value=-50000.0,
                    max_value=2000000.0,
                    value=float(cur["bill"][idx]),
                    step=1000.0,
                    help=f"Total tagihan pada lembar penagihan bulan ke-{idx + 1} (NT$).",
                )
                p_val = p_col.number_input(
                    f"Pembayaran Bulan {idx + 1}",
                    min_value=0.0,
                    max_value=2000000.0,
                    value=float(cur["pamt"][idx]),
                    step=500.0,
                    help=f"Jumlah uang yang benar-benar dibayarkan nasabah pada bulan ke-{idx + 1} (NT$).",
                )
                bills.append(b_val)
                pamts.append(p_val)

    applicant_df = pd.DataFrame([{
        "LIMIT_BAL": limit_bal, "SEX": sex, "EDUCATION": education, "MARRIAGE": marriage, "AGE": age,
        "PAY_0": pay_0, "PAY_2": pay_2, "PAY_3": pay_3, "PAY_4": pay_4, "PAY_5": pay_5, "PAY_6": pay_6,
        "BILL_AMT1": bills[0], "BILL_AMT2": bills[1], "BILL_AMT3": bills[2],
        "BILL_AMT4": bills[3], "BILL_AMT5": bills[4], "BILL_AMT6": bills[5],
        "PAY_AMT1": pamts[0], "PAY_AMT2": pamts[1], "PAY_AMT3": pamts[2],
        "PAY_AMT4": pamts[3], "PAY_AMT5": pamts[4], "PAY_AMT6": pamts[5],
    }])

    scored = score_applicants(model, feature_columns, applicant_df, threshold=threshold).iloc[0]
    prob = float(scored["PROBABILITAS_MACET"])
    tier = str(scored["TIER_RISIKO"])
    est_per_100 = max(1, min(99, round(prob * 100)))

    with col_output:
        st.subheader("Keputusan Underwriting")

        bar_color = "#EF4444" if tier == "TINGGI" else ("#F59E0B" if tier == "MENENGAH" else "#22C55E")
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(prob * 100, 1),
            number={
                "suffix": "%",
                "font": {"family": "JetBrains Mono, monospace", "size": 38, "color": "#F8FAFC"},
            },
            title={
                "text": "Probabilitas Gagal Bayar Bulan Depan",
                "font": {"family": "Inter, sans-serif", "size": 14, "color": "#E2E8F0"},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#94A3B8",
                    "tickfont": {"color": "#E2E8F0", "size": 11},
                },
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "rgba(17, 24, 39, 0.85)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.25)",
                "steps": [
                    {"range": [0, threshold * 60], "color": "rgba(34, 197, 94, 0.16)"},
                    {"range": [threshold * 60, threshold * 100], "color": "rgba(245, 158, 11, 0.18)"},
                    {"range": [threshold * 100, 100], "color": "rgba(239, 68, 68, 0.20)"},
                ],
                "threshold": {"line": {"color": "#38BDF8", "width": 3}, "value": threshold * 100},
            },
        ))
        fig_gauge.update_layout(
            height=245,
            margin=dict(l=24, r=24, t=44, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
        )
        st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})

        if tier == "TINGGI":
            card_cls, badge_cls = "decision-high", "decision-badge-high"
            action_items = [
                "Tahan pengajuan kenaikan limit kredit atau pencairan fasilitas tambahan.",
                "Hubungi nasabah secara proaktif sebelum tanggal jatuh tempo untuk konfirmasi arus kas.",
                "Tawarkan opsi restrukturisasi cicilan lebih ringan jika rasio pemakaian limit sudah di atas 85%.",
            ]
        elif tier == "MENENGAH":
            card_cls, badge_cls = "decision-med", "decision-badge-med"
            action_items = [
                "Kirim pengingat pembayaran otomatis H-5 dan H-2 sebelum jatuh tempo.",
                "Pantau rasio pemakaian limit agar tidak terus meningkat di siklus tagihan berikutnya.",
                "Pertahankan limit saat ini tanpa penambahan plafon hingga riwayat lunas penuh kembali stabil.",
            ]
        else:
            card_cls, badge_cls = "decision-low", "decision-badge-low"
            action_items = [
                "Pertahankan status rekening aktif dengan fasilitas normal.",
                "Layak masuk daftar penawaran kenaikan limit bertahap atau program retensi bunga rendah.",
                "Lakukan evaluasi berkala setiap 3 bulan tanpa perlu intervensi penagihan.",
            ]

        actions_html = "".join(f"<li>{esc(act)}</li>" for act in action_items)
        business_summary = (
            f"Dari 100 nasabah dengan pola transaksi seperti ini, sekitar {est_per_100} orang "
            f"berpotensi menunggak cicilan bulan depan."
        )

        st.markdown(
            f"""
            <div class="decision-card {card_cls}">
                <div class="decision-header-row">
                    <span class="{badge_cls}">KLASIFIKASI: RISIKO {esc(tier)}</span>
                    <span style="color:#94A3B8;font-size:0.75rem;font-family:'JetBrains Mono',monospace;">
                        CUTOFF {threshold * 100:.0f}%
                    </span>
                </div>
                <p class="decision-headline">{esc(business_summary)}</p>
                <ul class="decision-actions">{actions_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Bento Grid 4 Metrik Perilaku Utama
        util_pct = float(scored["UTILIZATION_RATIO_1"]) * 100.0
        deficit_val = float(scored["PAYMENT_DEFICIT_1"])
        avg_delay = float(scored["AVG_PAY_DELAY_6M"])
        max_delay = int(scored["MAX_PAY_DELAY_6M"])

        util_pill = ("pill-danger", "TINGGI") if util_pct >= 80 else (("pill-warn", "WASPADA") if util_pct >= 50 else ("pill-ok", "AMAN"))
        def_pill = ("pill-danger", "DEFISIT BESAR") if deficit_val > 20000 else (("pill-warn", "TERTUNGAK") if deficit_val > 0 else ("pill-ok", "LUNAS"))
        avg_pill = ("pill-danger", "MENUNGGAK") if avg_delay >= 1.0 else (("pill-warn", "REVOLVING") if avg_delay >= 0 else ("pill-ok", "DISIPLIN"))
        max_pill = ("pill-danger", "KRITIS") if max_delay >= 2 else (("pill-warn", "PERNAH TELAT") if max_delay == 1 else ("pill-ok", "TEPAT WAKTU"))

        st.markdown(
            f"""
            <div class="bento-grid">
                <div class="bento-card">
                    <div class="bento-top">
                        <span class="bento-label">Utilisasi Limit</span>
                        <span class="{util_pill[0]}">{util_pill[1]}</span>
                    </div>
                    <div class="bento-val">{util_pct:.1f}%</div>
                    <div class="bento-foot">Porsi limit terpakai pada tagihan terakhir.</div>
                </div>
                <div class="bento-card">
                    <div class="bento-top">
                        <span class="bento-label">Defisit Tagihan Bln 1</span>
                        <span class="{def_pill[0]}">{def_pill[1]}</span>
                    </div>
                    <div class="bento-val">NT$ {deficit_val:,.0f}</div>
                    <div class="bento-foot">Sisa tagihan yang belum terbayar bulan lalu.</div>
                </div>
                <div class="bento-card">
                    <div class="bento-top">
                        <span class="bento-label">Rata-Rata Telat (6B)</span>
                        <span class="{avg_pill[0]}">{avg_pill[1]}</span>
                    </div>
                    <div class="bento-val">{avg_delay:.2f}</div>
                    <div class="bento-foot">Skor rata-rata ketepatan bayar 6 bulan.</div>
                </div>
                <div class="bento-card">
                    <div class="bento-top">
                        <span class="bento-label">Telat Terparah (6B)</span>
                        <span class="{max_pill[0]}">{max_pill[1]}</span>
                    </div>
                    <div class="bento-val">{max_delay} bln</div>
                    <div class="bento-foot">Durasi keterlambatan terlama 6 bulan terakhir.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --- TAB 2: AUDIT PORTOFOLIO MASSAL ---
with tab_batch:
    st.subheader("Penilaian Risiko Portofolio Massal (CSV)")
    st.write(
        "Unggah berkas CSV berisi 23 kolom data dasar nasabah (maksimum 10 MB / 10.000 baris) "
        "untuk menghitung skor risiko gagal bayar secara serentak."
    )

    sample_rows = pd.DataFrame([
        {
            "LIMIT_BAL": p["limit"], "SEX": p["sex"], "EDUCATION": p["edu"], "MARRIAGE": p["mar"], "AGE": p["age"],
            "PAY_0": p["pay"][0], "PAY_2": p["pay"][1], "PAY_3": p["pay"][2],
            "PAY_4": p["pay"][3], "PAY_5": p["pay"][4], "PAY_6": p["pay"][5],
            "BILL_AMT1": p["bill"][0], "BILL_AMT2": p["bill"][1], "BILL_AMT3": p["bill"][2],
            "BILL_AMT4": p["bill"][3], "BILL_AMT5": p["bill"][4], "BILL_AMT6": p["bill"][5],
            "PAY_AMT1": p["pamt"][0], "PAY_AMT2": p["pamt"][1], "PAY_AMT3": p["pamt"][2],
            "PAY_AMT4": p["pamt"][3], "PAY_AMT5": p["pamt"][4], "PAY_AMT6": p["pamt"][5],
        }
        for p in presets.values()
    ])

    st.download_button(
        label="Unduh Contoh Format CSV (3 Nasabah)",
        data=sanitize_csv_for_export(sample_rows),
        file_name="template_nasabah_silentslik.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader(
        "Pilih berkas CSV nasabah",
        type=["csv"],
        help="Unggah file .csv dengan pemisah koma (,) dan 23 kolom sesuai templat di atas.",
    )

    if uploaded is None:
        st.markdown(
            """
            <div class="empty-dropzone">
                <div class="empty-dropzone-title">Belum ada berkas portofolio yang diunggah</div>
                <p class="empty-dropzone-sub">
                    Unduh templat CSV di atas jika belum memiliki format baku, lalu seret berkas ke kotak unggah.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        file_ok, file_err = validate_uploaded_file(uploaded)
        if not file_ok:
            st.error(file_err)
        else:
            try:
                raw_batch = pd.read_csv(uploaded)
                df_ok, df_err = validate_batch_dataframe(raw_batch)
                if not df_ok:
                    st.error(df_err)
                else:
                    with st.spinner("Menganalisis risiko seluruh portofolio nasabah..."):
                        scored_batch = score_applicants(model, feature_columns, raw_batch, threshold=threshold)

                    high_cnt = int((scored_batch["TIER_RISIKO"] == "TINGGI").sum())
                    med_cnt = int((scored_batch["TIER_RISIKO"] == "MENENGAH").sum())
                    low_cnt = int((scored_batch["TIER_RISIKO"] == "RENDAH").sum())

                    s1, s2, s3, s4 = st.columns(4)
                    s1.metric("Total Nasabah", f"{len(scored_batch):,}")
                    s2.metric("Risiko Tinggi", f"{high_cnt:,}")
                    s3.metric("Risiko Menengah", f"{med_cnt:,}")
                    s4.metric("Risiko Rendah", f"{low_cnt:,}")

                    preview_cols = [
                        "LIMIT_BAL", "PAY_0", "UTILIZATION_RATIO_1",
                        "AVG_PAY_DELAY_6M", "SKOR_RISIKO_PERSEN", "TIER_RISIKO", "REKOMENDASI_TINDAKAN",
                    ]
                    st.dataframe(scored_batch[preview_cols], use_container_width=True, hide_index=True)

                    st.download_button(
                        label="Unduh Laporan Hasil Audit (CSV)",
                        data=sanitize_csv_for_export(scored_batch),
                        file_name="hasil_audit_silentslik.csv",
                        mime="text/csv",
                    )
            except Exception:
                st.error("Berkas CSV tidak dapat diproses. Pastikan format file valid dan menggunakan pemisah koma (,).")


# --- TAB 3: VALIDASI MODEL & FITUR ---
with tab_validation:
    st.subheader("Evaluasi Komparatif Model pada Data Uji (6.000 Nasabah)")
    st.caption(
        "Pada deteksi risiko kredit, metrik Recall diprioritaskan agar nasabah yang berpotensi macet "
        "dapat terdeteksi sedini mungkin sebelum menimbulkan kerugian pokok."
    )

    benchmark_data = metadata.get("benchmark", [])
    if benchmark_data:
        df_bench = pd.DataFrame(benchmark_data)
        st.dataframe(df_bench, use_container_width=True, hide_index=True)
    else:
        st.info("Data ringkasan benchmark belum tersedia pada model_metadata.json.")

    st.subheader("10 Indikator Paling Berpengaruh dalam Keputusan Model (XGBoost)")
    fi_records = metadata.get("feature_importance", [])
    if fi_records and len(fi_records) == len(feature_columns):
        df_imp = pd.DataFrame(fi_records)
    else:
        importances = list(model.feature_importances_)
        df_imp = pd.DataFrame({
            "fitur": feature_columns[:len(importances)],
            "importance": importances[:len(feature_columns)],
        })

    df_imp["label_indikator"] = df_imp["fitur"].map(
        lambda code: FEATURE_LABELS_ID.get(code, code)
    )
    df_top10 = df_imp.sort_values("importance", ascending=True).tail(10)

    fig_imp = px.bar(
        df_top10,
        x="importance",
        y="label_indikator",
        orientation="h",
        color="importance",
        color_continuous_scale=["#0284C7", "#38BDF8", "#10B981"],
        labels={
            "importance": "Tingkat Pengaruh Fitur (Gain Score)",
            "label_indikator": "Indikator Perilaku Nasabah",
        },
        title="Top 10 Faktor Penentu Risiko Gagal Bayar",
    )
    fig_imp.update_layout(
        height=440,
        margin=dict(l=16, r=24, t=48, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0", family="Inter, sans-serif", size=12),
        title=dict(font=dict(color="#F8FAFC", size=15)),
        coloraxis_showscale=False,
        xaxis=dict(
            title=dict(text="Tingkat Pengaruh Fitur (Gain Score)", font=dict(color="#E2E8F0", size=12)),
            tickfont=dict(color="#CBD5E1", size=11),
            gridcolor="rgba(148, 163, 184, 0.14)",
            zerolinecolor="rgba(148, 163, 184, 0.2)",
        ),
        yaxis=dict(
            title=dict(text="", font=dict(color="#E2E8F0")),
            tickfont=dict(color="#F8FAFC", size=12),
            gridcolor="rgba(0,0,0,0)",
        ),
    )
    fig_imp.update_traces(
        hovertemplate="<b>%{y}</b><br>Skor Pengaruh: %{x:.4f}<extra></extra>"
    )
    st.plotly_chart(fig_imp, use_container_width=True, config={"displayModeBar": False})
