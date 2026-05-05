import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os

CLEAN_PATH  = "data/telco_cleaned.csv"
MODEL_PATH  = "data/telco_model_ready.csv"

COX_FEATURES = [
    "tenure", "churn", "gender", "age", "senior_citizen", "married",
    "number_of_dependents", "referred_a_friend", "number_of_referrals",
    "offer", "phone_service", "multiple_lines", "internet_service",
    "internet_type", "online_security", "online_backup",
    "device_protection_plan", "premium_tech_support", "streaming_tv",
    "streaming_movies", "streaming_music", "unlimited_data",
    "contract", "paperless_billing", "payment_method",
    "monthly_charges", "total_charges", "total_refunds",
    "total_extra_data_charges", "total_long_distance_charges",
    "total_revenue", "satisfaction_score", "cltv",
    "avg_monthly_long_distance_charges", "avg_monthly_gb_download"
]

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    binary_map = {"Yes": 1, "No": 0}
    binary_cols = [
        "gender", "senior_citizen", "married", "dependents",
        "referred_a_friend", "phone_service", "multiple_lines",
        "online_security", "online_backup", "device_protection_plan",
        "premium_tech_support", "streaming_tv", "streaming_movies",
        "streaming_music", "unlimited_data", "paperless_billing"
    ]
    for col in binary_cols:
        if col in df.columns:
            if col == "gender":
                df[col] = df[col].map({"Male": 1, "Female": 0})
            else:
                df[col] = df[col].map(binary_map)

    multi_cols = ["offer", "internet_service", "internet_type",
                  "contract", "payment_method"]
    for col in multi_cols:
        if col in df.columns:
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    print("Categoricals encoded")
    return df

def select_features(df: pd.DataFrame) -> pd.DataFrame:
    available = [c for c in COX_FEATURES if c in df.columns]
    df = df[available]
    print(f"Selected {len(available)} features for modeling")
    return df

def validate(df: pd.DataFrame):
    nulls = df.isnull().sum().sum()
    assert nulls == 0, f"Found {nulls} nulls in model-ready data"
    print("Validation passed — no nulls")

def save_data(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False)
    print(f"Saved model-ready data to {path}")

if __name__ == "__main__":
    df = load_data(CLEAN_PATH)
    df = encode_categoricals(df)
    df = select_features(df)
    validate(df)
    save_data(df, MODEL_PATH)
    print(f"\nFinal shape: {df.shape}")
    print(df.head(3))