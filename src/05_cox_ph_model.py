import pandas as pd
import matplotlib.pyplot as plt
import pickle
from lifelines import CoxPHFitter

MODEL_PATH  = "data/telco_model_ready.csv"
PLOTS_PATH  = "outputs/plots"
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

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    available = [c for c in FEATURES if c in df.columns]
    df = df[available].dropna()
    print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def fit_cox_model(df: pd.DataFrame) -> CoxPHFitter:
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(df, duration_col="tenure", event_col="churn")
    print("Cox PH model fitted")
    print(f"Concordance Index: {cph.concordance_index_:.4f}")
    return cph

def plot_hazard_ratios(cph: CoxPHFitter):
    summary = cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].copy()
    summary = summary[summary["p"] < 0.05]
    summary = summary.sort_values("exp(coef)", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(summary.index, summary["exp(coef)"], color="steelblue", alpha=0.8)
    ax.axvline(x=1.0, color="red", linestyle="--", linewidth=1.2, label="No Effect (HR=1)")
    ax.set_title("Cox PH — Significant Hazard Ratios (p < 0.05)")
    ax.set_xlabel("Hazard Ratio (exp(coef))")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOTS_PATH}/cox_hazard_ratios.png", dpi=150)
    plt.close()
    print("Saved cox_hazard_ratios.png")

def plot_baseline_survival(cph: CoxPHFitter):
    fig, ax = plt.subplots(figsize=(9, 5))
    cph.baseline_survival_.plot(ax=ax)
    ax.set_title("Cox PH — Baseline Survival Function")
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Survival Probability")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_PATH}/cox_baseline_survival.png", dpi=150)
    plt.close()
    print("Saved cox_baseline_survival.png")

def print_top_hazards(cph: CoxPHFitter):
    summary = cph.summary[["exp(coef)", "p"]].copy()
    summary = summary[summary["p"] < 0.05].sort_values("exp(coef)", ascending=False)
    print("\nTop Risk Factors (Hazard Ratio > 1, p < 0.05):")
    print(summary[summary["exp(coef)"] > 1].head(10).to_string())
    print("\nTop Protective Factors (Hazard Ratio < 1, p < 0.05):")
    print(summary[summary["exp(coef)"] < 1].tail(10).to_string())

def save_model(cph: CoxPHFitter):
    with open(f"{MODELS_PATH}/cox_model.pkl", "wb") as f:
        pickle.dump(cph, f)
    print(f"Model saved to {MODELS_PATH}/cox_model.pkl")

if __name__ == "__main__":
    df = load_data(MODEL_PATH)
    cph = fit_cox_model(df)
    plot_hazard_ratios(cph)
    plot_baseline_survival(cph)
    print_top_hazards(cph)
    save_model(cph)
    print("\nCox PH modeling complete.")