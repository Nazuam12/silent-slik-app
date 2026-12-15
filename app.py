import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pipeline import (
    RAW_REQUIRED_COLUMNS,
    load_model_artifacts,
    validate_raw_dataframe,
    predict_risk,
)

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="SILENT-SLIK | Credit & Paylater Risk Scoring",
    page_icon="🛡️",
    layout="wide",
)

@st.cache_resource
def init_engine():
    return load_model_artifacts()

try:
    model, feature_columns = init_engine()
except Exception as e:
    st.error(
        f"Artefak model gagal dimuat. Pastikan `model_xgb_silentslik.pkl` dan "
        f"`feature_columns_silentslik.pkl` berada di folder utama. Detail: {e}"
    )
    st.stop()

# ==========================================
# 2. PRESET SKENARIO DEMO
# ==========================================
PRESETS = {
    "aman": {
        "LIMIT_BAL": 250000, "SEX": 2, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 34,
        "PAY_0": -1, "PAY_2": -1, "PAY_3": -1, "PAY_4": -1, "PAY_5": -1, "PAY_6": -1,
        "BILL_AMT1": 18000, "BILL_AMT2": 16500, "BILL_AMT3": 19000,
        "BILL_AMT4": 15000, "BILL_AMT5": 14000, "BILL_AMT6": 12500,
        "PAY_AMT1": 18000, "PAY_AMT2": 16500, "PAY_AMT3": 19000,
        "PAY_AMT4": 15000, "PAY_AMT5": 14000, "PAY_AMT6": 12500,
    },
    "waspada": {
        "LIMIT_BAL": 80000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 26,
        "PAY_0": 0, "PAY_2": 0, "PAY_3": 1, "PAY_4": 0, "PAY_5": 0, "PAY_6": -1,
        "BILL_AMT1": 64000, "BILL_AMT2": 60000, "BILL_AMT3": 56000,
        "BILL_AMT4": 49000, "BILL_AMT5": 43000, "BILL_AMT6": 36000,
        "PAY_AMT1": 3200, "PAY_AMT2": 3000, "PAY_AMT3": 2500,
        "PAY_AMT4": 3000, "PAY_AMT5": 4000, "PAY_AMT6": 5000,
    },
    "tinggi": {
        "LIMIT_BAL": 30000, "SEX": 1, "EDUCATION": 3, "MARRIAGE": 2, "AGE": 23,
        "PAY_0": 2, "PAY_2": 2, "PAY_3": 3, "PAY_4": 2, "PAY_5": 2, "PAY_6": 2,
        "BILL_AMT1": 29500, "BILL_AMT2": 29000, "BILL_AMT3": 28500,
        "BILL_AMT4": 27800, "BILL_AMT5": 26500, "BILL_AMT6": 25000,
        "PAY_AMT1": 0, "PAY_AMT2": 500, "PAY_AMT3": 0,
        "PAY_AMT4": 500, "PAY_AMT5": 0, "PAY_AMT6": 1000,
    },
}

def load_preset(key: str):
    for col, val in PRESETS[key].items():
        st.session_state[col] = val

if "LIMIT_BAL" not in st.session_state:
    load_preset("waspada")

# ==========================================
# 3. SIDEBAR: KALIBRASI KEBIJAKAN RISIKO
# ==========================================
with st.sidebar:
    st.header("⚙️ Kalibrasi Kebijakan Kredit")
    threshold = st.slider(
        "Ambang Batas Keputusan (Threshold)",
        min_value=0.20,
        max_value=0.80,
        value=0.50,
        step=0.05,
        help="Menurunkan threshold memperketat seleksi (Recall naik, lebih banyak calon gagal bayar tertangkap).",
    )
    st.caption(
        f"Nasabah dengan probabilitas gagal bayar **>= {threshold*100:.0f}%** "
        "otomatis diklasifikasikan sebagai **Risiko Tinggi**."
    )
    st.divider()
    st.markdown("**Spesifikasi Engine Aktif**")
    st.markdown("- **Algoritma:** XGBoost Classifier")
    st.markdown("- **Dimensi Input:** 26 Fitur (23 Dasar + 3 Rekayasa)")
    st.markdown("- **ROC-AUC:** `0.7804` | **Recall:** `0.6300`")

# ==========================================
# 4. HEADER & NAVIGASI TAB
# ==========================================
st.title("🛡️ SILENT-SLIK: Early Warning System Risiko Gagal Bayar")
st.markdown(
    "Platform analitik skoring kredit dan *paylater* berbasis perilaku transaksi 6 bulan terakhir "
    "untuk mendeteksi potensi gagal bayar sebelum pencairan limit."
)

tab1, tab2, tab3 = st.tabs([
    "🔍 Simulasi Nasabah Tunggal",
    "📂 Audit Portofolio Massal (CSV)",
    "📊 Arsitektur & Performa Model",
])

# ==========================================
# TAB 1: SIMULASI NASABAH TUNGGAL
# ==========================================
with tab1:
    st.markdown("**Pilih Profil Simulasi Cepat:**")
    b1, b2, b3, _ = st.columns([1.2, 1.3, 1.4, 2.1])
    b1.button("🟢 Nasabah Sehat", on_click=load_preset, args=("aman",), use_container_width=True)
    b2.button("🟡 Nasabah Waspada", on_click=load_preset, args=("waspada",), use_container_width=True)
    b3.button("🔴 Risiko Gagal Bayar", on_click=load_preset, args=("tinggi",), use_container_width=True)

    st.divider()
    col_form, col_result = st.columns([1.3, 1], gap="large")

    sex_labels = {1: "Laki-laki", 2: "Perempuan"}
    edu_labels = {1: "Pascasarjana (S2/S3)", 2: "Sarjana (S1/Diploma)", 3: "SMA / Sederajat", 4: "Lainnya"}
    mar_labels = {1: "Menikah", 2: "Lajang", 3: "Lainnya"}
    pay_labels = {
        -2: "-2 (Tanpa Pemakaian)",
        -1: "-1 (Bayar Penuh Tepat Waktu)",
        0: "0 (Bayar Minimal / Revolving)",
        1: "1 (Telat 1 Bulan)",
        2: "2 (Telat 2 Bulan)",
        3: "3 (Telat 3 Bulan)",
        4: "4 (Telat 4 Bulan)",
        5: "5 (Telat 5 Bulan)",
        6: "6 (Telat 6 Bulan)",
        7: "7 (Telat 7 Bulan)",
        8: "8 (Telat >= 8 Bulan)",
    }

    with col_form:
        with st.container(border=True):
            st.markdown("#### A. Profil Demografis & Plafon Kredit")
            c1, c2 = st.columns(2)
            limit_bal = c1.number_input("Plafon Kredit (LIMIT_BAL)", 1000, 2000000, step=5000, key="LIMIT_BAL")
            age = c2.number_input("Usia (Tahun)", 18, 85, step=1, key="AGE")

            c3, c4, c5 = st.columns(3)
            sex = c3.selectbox("Jenis Kelamin", list(sex_labels.keys()), format_func=lambda x: sex_labels[x], key="SEX")
            edu = c4.selectbox("Pendidikan", list(edu_labels.keys()), format_func=lambda x: edu_labels[x], key="EDUCATION")
            mar = c5.selectbox("Pernikahan", list(mar_labels.keys()), format_func=lambda x: mar_labels[x], key="MARRIAGE")

        with st.container(border=True):
            st.markdown("#### B. Riwayat Status Ketepatan Bayar (6 Bulan)")
            p1, p2 = st.columns(2)
            pay_0 = p1.selectbox("Bulan Terakhir (PAY_0)", list(pay_labels.keys()), format_func=lambda x: pay_labels[x], key="PAY_0")
            pay_2 = p2.selectbox("2 Bulan Lalu (PAY_2)", list(pay_labels.keys()), format_func=lambda x: pay_labels[x], key="PAY_2")
            pay_3 = p1.selectbox("3 Bulan Lalu (PAY_3)", list(pay_labels.keys()), format_func=lambda x: pay_labels[x], key="PAY_3")
            pay_4 = p2.selectbox("4 Bulan Lalu (PAY_4)", list(pay_labels.keys()), format_func=lambda x: pay_labels[x], key="PAY_4")
            pay_5 = p1.selectbox("5 Bulan Lalu (PAY_5)", list(pay_labels.keys()), format_func=lambda x: pay_labels[x], key="PAY_5")
            pay_6 = p2.selectbox("6 Bulan Lalu (PAY_6)", list(pay_labels.keys()), format_func=lambda x: pay_labels[x], key="PAY_6")

        with st.expander("C. Rincian Tagihan (BILL_AMT) & Pembayaran (PAY_AMT)", expanded=False):
            col_b, col_p = st.columns(2)
            with col_b:
                bill_1 = st.number_input("Tagihan Bulan 1", step=1000, key="BILL_AMT1")
                bill_2 = st.number_input("Tagihan Bulan 2", step=1000, key="BILL_AMT2")
                bill_3 = st.number_input("Tagihan Bulan 3", step=1000, key="BILL_AMT3")
                bill_4 = st.number_input("Tagihan Bulan 4", step=1000, key="BILL_AMT4")
                bill_5 = st.number_input("Tagihan Bulan 5", step=1000, key="BILL_AMT5")
                bill_6 = st.number_input("Tagihan Bulan 6", step=1000, key="BILL_AMT6")
            with col_p:
                pay_amt_1 = st.number_input("Bayar Bulan 1", min_value=0, step=1000, key="PAY_AMT1")
                pay_amt_2 = st.number_input("Bayar Bulan 2", min_value=0, step=1000, key="PAY_AMT2")
                pay_amt_3 = st.number_input("Bayar Bulan 3", min_value=0, step=1000, key="PAY_AMT3")
                pay_amt_4 = st.number_input("Bayar Bulan 4", min_value=0, step=1000, key="PAY_AMT4")
                pay_amt_5 = st.number_input("Bayar Bulan 5", min_value=0, step=1000, key="PAY_AMT5")
                pay_amt_6 = st.number_input("Bayar Bulan 6", min_value=0, step=1000, key="PAY_AMT6")

    input_df = pd.DataFrame([{
        "LIMIT_BAL": limit_bal, "SEX": sex, "EDUCATION": edu, "MARRIAGE": mar, "AGE": age,
        "PAY_0": pay_0, "PAY_2": pay_2, "PAY_3": pay_3, "PAY_4": pay_4, "PAY_5": pay_5, "PAY_6": pay_6,
        "BILL_AMT1": bill_1, "BILL_AMT2": bill_2, "BILL_AMT3": bill_3,
        "BILL_AMT4": bill_4, "BILL_AMT5": bill_5, "BILL_AMT6": bill_6,
        "PAY_AMT1": pay_amt_1, "PAY_AMT2": pay_amt_2, "PAY_AMT3": pay_amt_3,
        "PAY_AMT4": pay_amt_4, "PAY_AMT5": pay_amt_5, "PAY_AMT6": pay_amt_6,
    }])

    res = predict_risk(model, feature_columns, input_df, threshold=threshold).iloc[0]
    prob = float(res["PROBABILITAS_GAGAL_BAYAR"])

    with col_result:
        with st.container(border=True):
            st.markdown("#### Skor Probabilitas Gagal Bayar")
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%", "font": {"size": 42}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#E63946" if prob >= threshold else ("#F4A261" if prob >= threshold * 0.6 else "#2A9D8F")},
                        "steps": [
                            {"range": [0, threshold * 60], "color": "rgba(42, 157, 143, 0.2)"},
                            {"range": [threshold * 60, threshold * 100], "color": "rgba(244, 162, 97, 0.2)"},
                            {"range": [threshold * 100, 100], "color": "rgba(230, 57, 70, 0.25)"},
                        ],
                        "threshold": {
                            "line": {"color": "white", "width": 3},
                            "thickness": 0.8,
                            "value": threshold * 100,
                        },
                    },
                )
            )
            fig_gauge.update_layout(height=240, margin=dict(l=20, r=20, t=20, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)

            if prob >= threshold:
                st.error(f"🚨 **{res['STATUS_KEPUTUSAN']}**")
                st.markdown(
                    "**Tindakan Rekomendasi:** Tolak pencairan limit baru / bekukan fasilitas *paylater* "
                    "sementara, lalu lakukan verifikasi arus kas manual."
                )
            elif prob >= threshold * 0.6:
                st.warning(f"⚠️ **{res['STATUS_KEPUTUSAN']}**")
                st.markdown(
                    "**Tindakan Rekomendasi:** Berikan limit bertahap (plafon konservatif) dan aktifkan "
                    "notifikasi pengingat jatuh tempo H-3."
                )
            else:
                st.success(f"✅ **{res['STATUS_KEPUTUSAN']}**")
                st.markdown(
                    "**Tindakan Rekomendasi:** Layak disetujui otomatis (*auto-approve*) sesuai plafon "
                    "yang diajukan."
                )

        st.markdown("#### Indikator Kesehatan Finansial (Fitur Rekayasa)")
        m1, m2, m3 = st.columns(3)
        m1.metric("Utilisasi Limit", f"{res['UTILIZATION_RATIO_1']*100:.1f}%")
        m2.metric("Rata-Rata Delay", f"{res['AVG_PAY_DELAY_6M']:.2f} bln")
        m3.metric("Defisit Bayar Bln-1", f"{res['PAYMENT_DEFICIT_1']:,.0f}")

        with st.expander("Inspeksi Vektor 26 Fitur Aktual"):
            st.dataframe(res[feature_columns].to_frame(name="Nilai Masuk Model"), use_container_width=True)

# ==========================================
# TAB 2: AUDIT PORTOFOLIO MASSAL (CSV)
# ==========================================
with tab2:
    st.subheader("Skoring Massal Calon Peminjam / Pengguna Paylater")
    st.markdown(
        "Unggah file `.csv` berisi daftar nasabah untuk melakukan prediksi risiko secara massal. "
        "Gunakan tombol di bawah untuk mengunduh contoh template CSV yang sesuai skema."
    )

    sample_df = pd.DataFrame([PRESETS["aman"], PRESETS["waspada"], PRESETS["tinggi"]])
    st.download_button(
        label="⬇️ Unduh Template CSV (3 Contoh Nasabah)",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="template_nasabah_silentslik.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload File CSV Nasabah", type=["csv"])
    if uploaded_file is not None:
        df_upload = pd.read_csv(uploaded_file)
        is_valid, missing_cols = validate_raw_dataframe(df_upload)
        if not is_valid:
            st.error(f"Struktur CSV tidak sesuai. Kolom berikut belum ada: `{missing_cols}`")
        else:
            df_scored = predict_risk(model, feature_columns, df_upload, threshold=threshold)
            total_rows = len(df_scored)
            high_risk_count = int((df_scored["PROBABILITAS_GAGAL_BAYAR"] >= threshold).sum())

            k1, k2, k3 = st.columns(3)
            k1.metric("Total Nasabah Dianalisis", f"{total_rows:,}")
            k2.metric("Terdeteksi Risiko Tinggi", f"{high_risk_count:,} nasabah")
            k3.metric("Rasio Portofolio Berisiko", f"{(high_risk_count/total_rows)*100:.1f}%")

            st.dataframe(
                df_scored[[
                    "LIMIT_BAL", "AGE", "UTILIZATION_RATIO_1", "AVG_PAY_DELAY_6M",
                    "SKOR_RISIKO_PERSEN", "STATUS_KEPUTUSAN"
                ]],
                use_container_width=True,
            )

            st.download_button(
                label="💾 Unduh Hasil Skoring Lengkap (.CSV)",
                data=df_scored.to_csv(index=False).encode("utf-8"),
                file_name="hasil_skoring_silentslik.csv",
                mime="text/csv",
            )

# ==========================================
# TAB 3: ARSITEKTUR & PERFORMA MODEL
# ==========================================
with tab3:
    st.subheader("Komparasi Eksperimen Model Klasifikasi (Test Set)")
    df_benchmark = pd.DataFrame({
        "Algoritma": ["Logistic Regression (Baseline)", "Random Forest", "XGBoost Classifier (Terpilih)"],
        "ROC-AUC": [0.7520, 0.7745, 0.7804],
        "Recall (Gagal Bayar)": [0.5652, 0.5599, 0.6300],
        "F1-Score": [0.5180, 0.5310, 0.5376],
        "Kasus Terdeteksi (dari 1.327)": [750, 743, 836],
    })
    st.dataframe(df_benchmark, use_container_width=True, hide_index=True)

    st.markdown("### Peringkat Kontribusi Fitur Utama (Feature Importance)")
    if hasattr(model, "feature_importances_"):
        df_imp = pd.DataFrame({
            "Fitur": feature_columns,
            "Importance": model.feature_importances_,
        }).sort_values("Importance", ascending=True).tail(10)

        fig_imp = px.bar(
            df_imp,
            x="Importance",
            y="Fitur",
            orientation="h",
            color="Importance",
            color_continuous_scale="Reds",
            title="Top 10 Indikator Penentu Risiko Gagal Bayar (XGBoost)",
        )
        fig_imp.update_layout(showlegend=False, height=420)
        st.plotly_chart(fig_imp, use_container_width=True)
