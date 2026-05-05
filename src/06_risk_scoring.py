import pandas as pd
import pickle
import os
from lifelines import CoxPHFitter

MODEL_PATH  = "data/telco_model_ready.csv"
CLEAN_PATH  = "data/telco_cleaned.csv"
OUTPUT_PATH = "data/telco_risk_scores.csv"
MODELS_PATH = "outputs/models"

FEATURES = [
    "tenure", "churn", "gender", "age", "senior_citizen", "married",
    "number_of_dependents", "number_of_referrals", "phone_service",
    "multiple_lines", "internet_service", "online_security",
    "online_backup", "device_protection_plan", "premium_tech_support",
    "streaming_tv", "streaming_movies", "streaming_music",
    "unlimited_data", "contract", "paperless_billing", "payment_method",
    "monthly_charges", "total_refunds", "satisfaction_score", "cltv",
    "avg_monthly_long_distance_charges", "avg_monthly_gb_download"
]

def load_data() -> tuple:
    model_df = pd.read_csv(MODEL_PATH)
    clean_df = pd.read_csv(CLEAN_PATH)
    available = [c for c in FEATURES if c in model_df.columns]
    model_df  = model_df[available].dropna()
    print(f"Loaded: {model_df.shape[0]} rows")
    return model_df, clean_df

def load_model(path: str) -> CoxPHFitter:
    with open(path, "rb") as f:
        cph = pickle.load(f)
    print("Cox model loaded")
    return cph

def compute_survival_at_90_days(cph: CoxPHFitter, df: pd.DataFrame) -> pd.Series:
    survival_df = cph.predict_survival_function(df)
    time_points = survival_df.index.tolist()
    target      = min(time_points, key=lambda t: abs(t - 90))
    survival_90 = survival_df.loc[target]
    return survival_90

def assign_risk_label(survival_prob: float) -> str:
    if survival_prob < 0.40:
        return "High Risk"
    elif survival_prob < 0.70:
        return "Medium Risk"
    else:
        return "Low Risk"

def build_risk_table(model_df: pd.DataFrame, clean_df: pd.DataFrame, cph: CoxPHFitter) -> pd.DataFrame:
    survival_90 = compute_survival_at_90_days(cph, model_df)

    risk_df = pd.DataFrame({
        "customer_id"      : clean_df.loc[model_df.index, "customer_id"].values,
        "tenure"           : model_df["tenure"].values,
        "contract"         : clean_df.loc[model_df.index, "contract"].values,
        "monthly_charges"  : model_df["monthly_charges"].values,
        "satisfaction_score": model_df["satisfaction_score"].values,
        "churn_actual"     : model_df["churn"].values,
        "survival_prob_90d": survival_90.values.round(4),
        "churn_reason"     : clean_df.loc[model_df.index, "churn_reason"].values
    })

    risk_df["risk_label"] = risk_df["survival_prob_90d"].apply(assign_risk_label)
    return risk_df

def print_risk_summary(risk_df: pd.DataFrame):
    print("\nRisk Distribution:")
    print(risk_df["risk_label"].value_counts().to_string())
    print(f"\nAvg survival probability at 90 days: {risk_df['survival_prob_90d'].mean():.4f}")
    print("\nSample High Risk Customers:")
    high_risk = risk_df[risk_df["risk_label"] == "High Risk"].head(5)
    print(high_risk[["customer_id", "tenure", "contract", "satisfaction_score",
                      "survival_prob_90d", "churn_reason"]].to_string())

def save_risk_table(risk_df: pd.DataFrame, path: str):
    risk_df.to_csv(path, index=False)
    print(f"\nRisk scores saved to {path}")

if __name__ == "__main__":
    model_df, clean_df = load_data()
    cph               = load_model(f"{MODELS_PATH}/cox_model.pkl")
    risk_df           = build_risk_table(model_df, clean_df, cph)
    print_risk_summary(risk_df)
    save_risk_table(risk_df, OUTPUT_PATH)
    print("Risk scoring complete.")