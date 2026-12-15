import json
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


def transform_features(df_raw: pd.DataFrame, feature_columns: list[str], model=None) -> pd.DataFrame:
    """
    Menjalankan pembersihan kategori, rekayasa 3 fitur domain,
    serta penyelarasan urutan dan tipe data sesuai booster XGBoost.
    """
    df = df_raw.copy()

    # 1. Konsistensi pembersihan kategori
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    # 2. Rekayasa fitur finansial
    df["UTILIZATION_RATIO_1"] = np.where(
        df["LIMIT_BAL"] > 0,
        df["BILL_AMT1"] / df["LIMIT_BAL"],
        0.0,
    )
    df["PAYMENT_DEFICIT_1"] = df["BILL_AMT1"] - df["PAY_AMT1"]

    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    df["AVG_PAY_DELAY_6M"] = df[pay_cols].mean(axis=1)

    # 3. Selaraskan urutan 26 kolom dengan booster XGBoost
    target_cols = feature_columns
    feature_types = None
    pandas_cats = None

    if model is not None and hasattr(model, "get_booster"):
        booster = model.get_booster()
        if booster.feature_names:
            target_cols = list(booster.feature_names)
        if booster.feature_types:
            feature_types = list(booster.feature_types)
        raw_cats = booster.attr("pandas_categorical")
        if raw_cats:
            try:
                pandas_cats = json.loads(raw_cats)
            except Exception:
                pandas_cats = None

    df = df[target_cols].copy()

    if feature_types and "c" in feature_types:
        cat_idx = 0
        for col, ftype in zip(target_cols, feature_types):
            if ftype == "c":
                if pandas_cats and cat_idx < len(pandas_cats):
                    df[col] = pd.Categorical(df[col], categories=pandas_cats[cat_idx])
                    cat_idx += 1
                else:
                    df[col] = df[col].astype("category")
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    else:
        for col in target_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df


def predict_risk(
    model,
    feature_columns: list[str],
    df_raw: pd.DataFrame,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Menghasilkan probabilitas gagal bayar, status keputusan, dan indikator kunci."""
    X_processed = transform_features(df_raw, feature_columns, model=model)

    try:
        probs = model.predict_proba(X_processed)[:, 1]
    except ValueError:
        # Fallback ke array NumPy murni jika XGBoost 3.x menolak metadata DataFrame
        X_numeric = (
            X_processed.apply(lambda s: s.cat.codes if hasattr(s, "cat") else pd.to_numeric(s, errors="coerce"))
            .fillna(0)
            .to_numpy(dtype=np.float32)
        )
        probs = model.predict_proba(X_numeric)[:, 1]

    result = X_processed.copy()
    result["PROBABILITAS_GAGAL_BAYAR"] = probs
    result["SKOR_RISIKO_PERSEN"] = np.round(probs * 100, 2)
    result["STATUS_KEPUTUSAN"] = np.where(
        probs >= threshold,
        "RISIKO TINGGI (GAGAL BAYAR)",
        np.where(probs >= threshold * 0.6, "RISIKO MENENGAH (WASPADA)", "RISIKO RENDAH (AMAN)"),
    )
    return result
