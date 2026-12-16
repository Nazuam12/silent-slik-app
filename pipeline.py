import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

RAW_REQUIRED_COLUMNS = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]

MAX_CSV_BYTES = 10 * 1024 * 1024  # Batas unggahan maksimum 10 MB
MAX_BATCH_ROWS = 10_000
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def load_artifacts(
    model_path: str = "model_xgb_silentslik.pkl",
    features_path: str = "feature_columns_silentslik.pkl",
    metadata_path: str = "model_metadata.json",
):
    """Memuat model XGBoost, skema 29 fitur, dan metadata evaluasi terverifikasi."""
    model = joblib.load(model_path)
    feature_columns = list(joblib.load(features_path))

    if hasattr(model, "n_features_in_") and len(feature_columns) != int(model.n_features_in_):
        raise ValueError(
            f"Skema fitur tidak sinkron: artefak={len(feature_columns)}, model={model.n_features_in_}"
        )

    metadata = {}
    meta_file = Path(metadata_path)
    if meta_file.exists():
        metadata = json.loads(meta_file.read_text(encoding="utf-8"))

    return model, feature_columns, metadata


def validate_uploaded_file(uploaded_file) -> tuple[bool, str]:
    """Validasi ekstensi berkas dan batas ukuran unggahan di trust boundary."""
    if uploaded_file is None:
        return False, "Tidak ada berkas yang dipilih."

    filename = str(getattr(uploaded_file, "name", "")).strip().lower()
    if not filename.endswith(".csv"):
        return False, "Format berkas ditolak. Unggah berkas berekstensi .csv yang dipisahkan koma."

    file_size = int(getattr(uploaded_file, "size", 0))
    if file_size <= 0:
        return False, "Berkas CSV kosong (0 byte). Pastikan berkas berisi header dan data nasabah."

    if file_size > MAX_CSV_BYTES:
        return False, "Ukuran berkas melebihi batas maksimum 10 MB."

    return True, ""


def validate_batch_dataframe(df: pd.DataFrame) -> tuple[bool, str]:
    """Validasi struktur 23 kolom wajib, batas baris, dan integritas angka."""
    if df.empty:
        return False, "Berkas CSV tidak memiliki baris data. Isi minimal 1 baris data nasabah."

    if len(df) > MAX_BATCH_ROWS:
        return False, f"Jumlah baris melebihi batas maksimum ({MAX_BATCH_ROWS:,} nasabah per unggahan)."

    missing = [col for col in RAW_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        return False, f"Kolom wajib belum lengkap: {', '.join(missing)}"

    numeric_subset = df[RAW_REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if numeric_subset.isnull().any().any():
        bad_cols = numeric_subset.columns[numeric_subset.isnull().any()].tolist()
        return False, f"Ditemukan nilai kosong atau bukan angka pada kolom: {', '.join(bad_cols)}"

    if (numeric_subset["LIMIT_BAL"] <= 0).any():
        return False, "Nilai LIMIT_BAL harus lebih besar dari 0 pada semua baris nasabah."

    return True, ""


def transform_features(df_raw: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Transformasi deterministik 23 kolom dasar menjadi 29 fitur siap inferensi."""
    df = df_raw[RAW_REQUIRED_COLUMNS].copy()

    for col in RAW_REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["LIMIT_BAL"] = df["LIMIT_BAL"].clip(lower=1.0)
    df["AGE"] = df["AGE"].clip(lower=18, upper=100)
    df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin([1, 2, 3, 4]), 4)
    df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin([1, 2, 3]), 3)

    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    pay_amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]
    pay_status_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

    safe_limit = df["LIMIT_BAL"]
    df["UTILIZATION_RATIO_1"] = df["BILL_AMT1"] / safe_limit
    df["AVG_UTILIZATION_6M"] = df[bill_cols].mean(axis=1) / safe_limit
    df["PAYMENT_DEFICIT_1"] = df["BILL_AMT1"] - df["PAY_AMT1"]

    total_bill_6m = df[bill_cols].clip(lower=0.0).sum(axis=1)
    total_pay_6m = df[pay_amt_cols].clip(lower=0.0).sum(axis=1)
    df["PAY_TO_BILL_RATIO_6M"] = total_pay_6m / (total_bill_6m + 1.0)

    df["AVG_PAY_DELAY_6M"] = df[pay_status_cols].mean(axis=1)
    df["MAX_PAY_DELAY_6M"] = df[pay_status_cols].max(axis=1)

    for col in feature_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(np.float32)

    return df[feature_columns]


def score_applicants(
    model,
    feature_columns: list[str],
    df_raw: pd.DataFrame,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Menghitung probabilitas gagal bayar dan tier keputusan underwriting."""
    X_features = transform_features(df_raw, feature_columns)
    X_matrix = X_features.to_numpy(dtype=np.float32)
    probs = model.predict_proba(X_matrix)[:, 1]

    out = X_features.copy()
    out["PROBABILITAS_MACET"] = np.round(probs, 4)
    out["SKOR_RISIKO_PERSEN"] = np.round(probs * 100.0, 2)
    out["TIER_RISIKO"] = np.where(
        probs >= threshold,
        "TINGGI",
        np.where(probs >= threshold * 0.60, "MENENGAH", "RENDAH"),
    )
    out["REKOMENDASI_TINDAKAN"] = np.where(
        probs >= threshold,
        "Bekukan kenaikan limit sementara & jadwalkan penagihan preventif",
        np.where(
            probs >= threshold * 0.60,
            "Aktifkan pengingat jatuh tempo H-5 & batasi penarikan tunai",
            "Pertahankan fasilitas aktif & tawarkan kenaikan limit bertahap",
        ),
    )
    return out


def sanitize_csv_for_export(df: pd.DataFrame) -> bytes:
    """Mencegah CSV Formula Injection sebelum berkas diunduh ke aplikasi spreadsheet."""
    safe_df = df.copy()
    for col in safe_df.select_dtypes(include=["object", "string"]).columns:
        safe_df[col] = safe_df[col].astype(str).apply(
            lambda val: f"'{val}" if val.startswith(FORMULA_PREFIXES) else val
        )
    return safe_df.to_csv(index=False).encode("utf-8")
