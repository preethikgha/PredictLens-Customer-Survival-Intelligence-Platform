import pandas as pd
import numpy as np

RAW_PATH   = "data/telco.csv"
CLEAN_PATH = "data/telco_cleaned.csv"

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    df = df.rename(columns={
        "tenure_in_months" : "tenure",
        "churn_label"      : "churn",
        "monthly_charge"   : "monthly_charges"
    })

    drop_cols = [
        "country", "state", "zip_code", "latitude", "longitude",
        "population", "quarter", "churn_score", "churn_category",
        "customer_status", "cltv_category", "satisfaction_score_label"
    ]
    drop_cols = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=drop_cols)

    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    df = df.dropna(subset=["total_charges"])

    df["churn"] = df["churn"].map({"Yes": 1, "No": 0}).astype(int)

    str_cols = df.select_dtypes(include="object").columns
    df[str_cols] = df[str_cols].apply(lambda col: col.str.strip())

    df["churn_reason"] = df["churn_reason"].fillna("Not Churned")

    print(f"Cleaned: {df.shape[0]} rows, {df.shape[1]} columns remaining")
    return df

def validate_survival_columns(df: pd.DataFrame):
    assert df["tenure"].min() >= 0
    assert df["churn"].isin([0, 1]).all()
    assert df["tenure"].isna().sum() == 0
    print("Survival columns validated")

def save_data(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False)
    print(f"Saved cleaned data to {path}")

if __name__ == "__main__":
    df = load_data(RAW_PATH)
    df = clean_data(df)
    validate_survival_columns(df)
    save_data(df, CLEAN_PATH)
    print(list(df.columns))
    print(df.dtypes)
    print(df.head(3))