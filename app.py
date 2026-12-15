import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pipeline import (
    MAX_CSV_BYTES,
    load_artifacts,
    sanitize_csv_for_export,
    score_applicants,
    validate_batch_dataframe,
)

st.set_page_config(
    page_title="SILENT-SLIK | Credit Risk Underwriting Desk",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styling CSS statis untuk hierarki tipografi, kartu berbatas tegas, dan tata letak responsif
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #0F172A;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1240px;
    }

    .desk-header {
        background: #FFFFFF;
        border: 1px solid #DCE1E8;
        border-left: 4px solid #1E3A8A;
        border-radius: 6px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.5rem;
    }

    .desk-eyebrow {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #1E3A8A;
        margin-bottom: 0.35rem;
    }

    .desk-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.35rem 0;
        line-height: 1.25;
    }

    .desk-subtitle {
        font-size: 0.92rem;
        color: #475569;
        margin: 0;
        line-height: 1.5;
    }

    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #DCE1E8;
        border-radius: 6px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
    }

    .kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }

    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.25rem;
        font-weight: 600;
        color: #0F172A;
        font-variant-numeric: tabular-nums;
    }

    .decision-box {
        border-radius: 6px;
        padding: 1rem 1.15rem;
        border: 1px solid;
        margin: 0.75rem 0 1rem 0;
    }

    .decision-high {
        background: #FEF2F2;
        border-color: #FECACA;
        color: #7F1D1D;
    }

    .decision-med {
        background: #FFFBEB;
        border-color: #FDE68A;
        color: #78350F;
    }

    .decision-low {
        background: #ECFDF5;
        border-color: #A7F3D0;
        color: #064E3B;
    }

    .decision-title {
        font-weight: 700;
        font-size: 0.95rem;
        margin-bottom: 0.25rem;
    }

    .decision-desc {
        font-size: 0.87rem;
        line-height: 1.45;
        margin: 0;
    }

    .empty-panel {
        background: #FFFFFF;
        border: 1px dashed #CBD5E1;
        border-radius: 6px;
        padding: 1.75rem 1.5rem;
        text-align: center;
        color: #475569;
        margin-top: 0.75rem;
    }

    div[data-testid="stTabs"] button[role="tab"] {
        font-weight: 600;
        font-size: 0.9rem;
        padding: 0.6rem 1rem;
    }

    @media (max-width: 640px) {
        .block-container {
            padding-top: 1.1rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }
        .desk-title {
            font-size: 1.25rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat mesin penilaian risiko...")
def init_engine():
    return load_artifacts()


try:
    model, feature_columns, metadata = init_engine()
except Exception:
    st.error("Gagal memuat model prediksi. Periksa ketersediaan file artefak pada repositori.")
    st.stop()


# --- SIDEBAR: PARAMETER KEBIJAKAN KREDIT ---
with st.sidebar:
    st.markdown("### Parameter Kebijakan")
    threshold = st.slider(
        "Ambang Batas Risiko Tinggi (Threshold)",
        min_value=0.15,
        max_value=0.85,
        value=0.50,
        step=0.05,
        help="Nasabah dengan probabilitas gagal bayar >= nilai ini diklasifikasikan sebagai Risiko Tinggi.",
    )
    st.caption(
        f"Cutoff aktif: **>= {threshold * 100:.0f}%** (Tinggi) | "
        f"**{threshold * 60:.0f}%–{threshold * 100 - 0.1:.1f}%** (Menengah) | "
        f"**< {threshold * 60:.0f}%** (Rendah)."
    )

    st.divider()
    st.markdown("### Spesifikasi Model")
    st.markdown(
        f"""
        - **Estimator:** XGBoost Classifier
        - **Dimensi Input:** {len(feature_columns)} fitur terverifikasi
        - **Basis Data:** UCI Credit Card ({metadata.get('dataset_rows', 30000):,} rekaman)
        """
    )


# --- HEADER UTAMA ---
st.markdown(
    """
    <div class="desk-header">
        <div class="desk-eyebrow">Credit & Paylater Risk Assessment</div>
        <h1 class="desk-title">SILENT-SLIK Early Warning Engine</h1>
        <p class="desk-subtitle">
            Evaluasi probabilitas gagal bayar bulan berikutnya berdasarkan rasio pemakaian limit,
            defisit pelunasan, dan tren keterlambatan 6 bulan terakhir.
        </p>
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
            "limit": 240000, "age": 35, "sex": 2, "edu": 1, "mar": 1,
            "pay": [-1, -1, -1, -1, -1, -1],
            "bill": [16000, 14500, 15000, 12000, 11000, 9500],
            "pamt": [16000, 14500, 15000, 12000, 11000, 9500],
        },
        "menengah": {
            "label": "Profil Revolving",
            "limit": 100000, "age": 29, "sex": 1, "edu": 2, "mar": 2,
            "pay": [0, 0, 1, 0, 0, 0],
            "bill": [76000, 74000, 71000, 68000, 64000, 60000],
            "pamt": [3200, 3000, 2500, 2800, 2600, 2500],
        },
        "macet": {
            "label": "Profil Menunggak",
            "limit": 50000, "age": 26, "sex": 1, "edu": 3, "mar": 2,
            "pay": [2, 2, 3, 2, 2, 2],
            "bill": [49200, 48500, 47900, 47000, 46200, 45000],
            "pamt": [0, 800, 0, 500, 0, 1000],
        },
    }

    if "active_preset" not in st.session_state:
        st.session_state.active_preset = "menengah"

    st.markdown("**Skenario Uji Cepat**")
    p_cols = st.columns([1, 1, 1, 2])
    if p_cols[0].button("Profil Lancar", width="stretch"):
        st.session_state.active_preset = "lancar"
    if p_cols[1].button("Profil Revolving", width="stretch"):
        st.session_state.active_preset = "menengah"
    if p_cols[2].button("Profil Menunggak", width="stretch"):
        st.session_state.active_preset = "macet"

    cur = presets[st.session_state.active_preset]

    col_input, col_output = st.columns([1.2, 1], gap="large")

    with col_input:
        st.subheader("Data & Histori Transaksi Nasabah")
        r1c1, r1c2 = st.columns(2)
        limit_bal = r1c1.number_input(
            "Limit Kredit (NT$)", min_value=10000, max_value=1000000, value=cur["limit"], step=10000
        )
        age = r1c2.number_input("Usia (Tahun)", min_value=21, max_value=75, value=cur["age"], step=1)

        r2c1, r2c2, r2c3 = st.columns(3)
        sex = r2c1.selectbox(
            "Jenis Kelamin",
            options=[1, 2],
            index=0 if cur["sex"] == 1 else 1,
            format_func=lambda v: "Laki-laki" if v == 1 else "Perempuan",
        )
        education = r2c2.selectbox(
            "Pendidikan",
            options=[1, 2, 3, 4],
            index=cur["edu"] - 1,
            format_func=lambda v: {1: "Pascasarjana", 2: "Sarjana", 3: "SMA", 4: "Lainnya"}[v],
        )
        marriage = r2c3.selectbox(
            "Status Pernikahan",
            options=[1, 2, 3],
            index=cur["mar"] - 1,
            format_func=lambda v: {1: "Menikah", 2: "Lajang", 3: "Lainnya"}[v],
        )

        st.markdown("**Status Keterlambatan 6 Bulan Terakhir** `(-1: Lunas, 0: Revolving, >=1: Telat Bulan)`")
        pay_row1 = st.columns(3)
        pay_0 = pay_row1[0].number_input("Bulan 1 (Terbaru)", min_value=-2, max_value=8, value=cur["pay"][0])
        pay_2 = pay_row1[1].number_input("Bulan 2", min_value=-2, max_value=8, value=cur["pay"][1])
        pay_3 = pay_row1[2].number_input("Bulan 3", min_value=-2, max_value=8, value=cur["pay"][2])

        pay_row2 = st.columns(3)
        pay_4 = pay_row2[0].number_input("Bulan 4", min_value=-2, max_value=8, value=cur["pay"][3])
        pay_5 = pay_row2[1].number_input("Bulan 5", min_value=-2, max_value=8, value=cur["pay"][4])
        pay_6 = pay_row2[2].number_input("Bulan 6", min_value=-2, max_value=8, value=cur["pay"][5])

        with st.expander("Rincian Tagihan (BILL_AMT) dan Pembayaran (PAY_AMT) 6 Bulan"):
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
                )
                p_val = p_col.number_input(
                    f"Pembayaran Bulan {idx + 1}",
                    min_value=0.0,
                    max_value=2000000.0,
                    value=float(cur["pamt"][idx]),
                    step=500.0,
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

    with col_output:
        st.subheader("Keputusan Underwriting")

        bar_color = "#B91C1C" if tier == "TINGGI" else ("#B45309" if tier == "MENENGAH" else "#047857")
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(prob * 100, 1),
            number={"suffix": "%", "font": {"family": "JetBrains Mono", "size": 36, "color": "#0F172A"}},
            title={"text": "Probabilitas Gagal Bayar", "font": {"size": 14, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#F8FAFC",
                "borderwidth": 1,
                "bordercolor": "#DCE1E8",
                "steps": [
                    {"range": [0, threshold * 60], "color": "#ECFDF5"},
                    {"range": [threshold * 60, threshold * 100], "color": "#FFFBEB"},
                    {"range": [threshold * 100, 100], "color": "#FEF2F2"},
                ],
                "threshold": {"line": {"color": "#0F172A", "width": 2}, "value": threshold * 100},
            },
        ))
        fig_gauge.update_layout(
            height=245,
            margin=dict(l=20, r=20, t=40, b=10),
            paper_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_gauge, width="stretch", config={"displayModeBar": False})

        css_class = (
            "decision-high" if tier == "TINGGI"
            else ("decision-med" if tier == "MENENGAH" else "decision-low")
        )
        st.markdown(
            f"""
            <div class="decision-box {css_class}">
                <div class="decision-title">KLASIFIKASI: RISIKO {tier}</div>
                <p class="decision-desc">{scored["REKOMENDASI_TINDAKAN"]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        k1, k2 = st.columns(2)
        k1.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Utilisasi Limit Terakhir</div>
                <div class="kpi-value">{scored["UTILIZATION_RATIO_1"] * 100:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        k2.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Defisit Tagihan Bulan 1</div>
                <div class="kpi-value">NT$ {scored["PAYMENT_DEFICIT_1"]:,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        k3, k4 = st.columns(2)
        k3.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Rata-Rata Telat 6 Bulan</div>
                <div class="kpi-value">{scored["AVG_PAY_DELAY_6M"]:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        k4.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Keterlambatan Terparah</div>
                <div class="kpi-value">{int(scored["MAX_PAY_DELAY_6M"])} bln</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --- TAB 2: AUDIT PORTOFOLIO MASSAL ---
with tab_batch:
    st.subheader("Penilaian Risiko Portofolio Massal")
    st.write(
        "Unggah berkas CSV berisi 23 kolom fitur dasar nasabah (maksimum 5 MB / 10.000 baris) "
        "untuk menghasilkan skor risiko secara serentak."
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

    uploaded = st.file_uploader("Pilih file CSV portofolio", type=["csv"])

    if uploaded is None:
        st.markdown(
            """
            <div class="empty-panel">
                <strong>Belum ada berkas portofolio yang diunggah.</strong><br>
                Gunakan tombol di atas untuk mengunduh templat CSV 23 kolom, lalu unggah kembali di sini.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        if uploaded.size > MAX_CSV_BYTES:
            st.error("Ukuran file melebihi batas maksimum 5 MB.")
        else:
            try:
                raw_batch = pd.read_csv(uploaded)
                is_valid, err_msg = validate_batch_dataframe(raw_batch)
                if not is_valid:
                    st.error(err_msg)
                else:
                    with st.spinner("Menghitung skor risiko portofolio..."):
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
                    st.dataframe(scored_batch[preview_cols], width="stretch", hide_index=True)

                    st.download_button(
                        label="Unduh Hasil Audit Risiko (CSV)",
                        data=sanitize_csv_for_export(scored_batch),
                        file_name="hasil_audit_silentslik.csv",
                        mime="text/csv",
                    )
            except Exception:
                st.error("Berkas CSV tidak dapat dibaca. Pastikan pemisah kolom menggunakan tanda koma (,).")


# --- TAB 3: VALIDASI MODEL & FITUR ---
with tab_validation:
    st.subheader("Evaluasi Komparatif pada Data Uji")

    benchmark_data = metadata.get("benchmark", [])
    if benchmark_data:
        df_bench = pd.DataFrame(benchmark_data)
        st.dataframe(df_bench, width="stretch", hide_index=True)
    else:
        st.info("Jalankan ulang notebook pelatihan untuk menyertakan tabel metrik evaluasi terbaru.")

    st.subheader("Kontribusi 10 Fitur Teratas (XGBoost)")
    fi_records = metadata.get("feature_importance", [])
    if fi_records and len(fi_records) == len(feature_columns):
        df_imp = pd.DataFrame(fi_records)
    else:
        importances = list(model.feature_importances_)
        df_imp = pd.DataFrame({
            "fitur": feature_columns[:len(importances)],
            "importance": importances[:len(feature_columns)],
        })

    df_top10 = df_imp.sort_values("importance", ascending=True).tail(10)

    fig_imp = px.bar(
        df_top10,
        x="importance",
        y="fitur",
        orientation="h",
        color_discrete_sequence=["#1E3A8A"],
        labels={"importance": "Skor Kepentingan (Gain)", "fitur": "Variabel"},
    )
    fig_imp.update_layout(
        height=400,
        margin=dict(l=10, r=20, t=20, b=20),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        xaxis=dict(gridcolor="#E2E8F0"),
        yaxis=dict(gridcolor="#FFFFFF"),
    )
    st.plotly_chart(fig_imp, width="stretch", config={"displayModeBar": False})
