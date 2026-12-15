import numpy as np
import pandas as pd
import joblib

RAW_REQUIRED_COLUMNS = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]


def load_model_artifacts(
    model_path: str = "model_xgb_silentslik.pkl",
    features_path: str = "feature_columns_silentslik.pkl",
):
    """Memuat model XGBoost dan daftar urutan 26 kolom fitur."""
    model = joblib.load(model_path)
    feature_columns = joblib.load(features_path)
    return model, feature_columns


def validate_raw_dataframe(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Memeriksa kelengkapan 23 kolom input mentah sebelum rekayasa fitur."""
    missing = [col for col in RAW_REQUIRED_COLUMNS if col not in df.columns]
    return len(missing) == 0, missing


def transform_features(df_raw: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """
    Menjalankan pembersihan kategori & rekayasa 3 fitur domain:
    1. UTILIZATION_RATIO_1 : Rasio pemakaian limit bulan terakhir
    2. PAYMENT_DEFICIT_1   : Selisih tagihan dan pembayaran bulan terakhir
    3. AVG_PAY_DELAY_6M    : Rata-rata status keterlambatan 6 bulan terakhir
    """
    df = df_raw.copy()

    # 1. Konsistensi pembersihan kategori (mencegah training-serving skew)
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    # 2. Rekayasa fitur finansial (dengan proteksi pembagian nol)
    df["UTILIZATION_RATIO_1"] = np.where(
        df["LIMIT_BAL"] > 0,
        df["BILL_AMT1"] / df["LIMIT_BAL"],
        0.0,
    )
    df["PAYMENT_DEFICIT_1"] = df["BILL_AMT1"] - df["PAY_AMT1"]

    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    df["AVG_PAY_DELAY_6M"] = df[pay_cols].mean(axis=1)

    # 3. Pastikan urutan 26 kolom identik dengan X_train
    return df[feature_columns]


def predict_risk(
    model,
    feature_columns: list[str],
    df_raw: pd.DataFrame,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Menghasilkan probabilitas gagal bayar, status keputusan, dan indikator kunci."""
    X_processed = transform_features(df_raw, feature_columns)
    probs = model.predict_proba(X_processed)[:, 1]

    result = X_processed.copy()
    result["PROBABILITAS_GAGAL_BAYAR"] = probs
    result["SKOR_RISIKO_PERSEN"] = np.round(probs * 100, 2)
    result["STATUS_KEPUTUSAN"] = np.where(
        probs >= threshold,
        "RISIKO TINGGI (GAGAL BAYAR)",
        np.where(probs >= threshold * 0.6, "RISIKO MENENGAH (WASPADA)", "RISIKO RENDAH (AMAN)"),
    )
    return result
