import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
import os

MODEL_PATH = "data/telco_model_ready.csv"
CLEAN_PATH = "data/telco_cleaned.csv"
PLOTS_PATH = "outputs/plots"

def load_data() -> tuple:
    model_df = pd.read_csv(MODEL_PATH)
    clean_df = pd.read_csv(CLEAN_PATH)
    print(f"Loaded: {model_df.shape[0]} rows")
    return model_df, clean_df

def plot_overall_survival(df: pd.DataFrame):
    kmf = KaplanMeierFitter()
    kmf.fit(df["tenure"], event_observed=df["churn"], label="All Customers")
    fig, ax = plt.subplots(figsize=(9, 5))
    kmf.plot_survival_function(ax=ax, ci_show=True)
    ax.set_title("Overall Customer Survival Curve")
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Survival Probability")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_PATH}/km_overall.png", dpi=150)
    plt.close()
    print("Saved km_overall.png")

def plot_survival_by_contract(model_df: pd.DataFrame, clean_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 5))
    contracts = clean_df["contract"].unique()
    for contract in contracts:
        mask = clean_df["contract"] == contract
        kmf = KaplanMeierFitter()
        kmf.fit(model_df.loc[mask, "tenure"],
                event_observed=model_df.loc[mask, "churn"],
                label=contract)
        kmf.plot_survival_function(ax=ax, ci_show=False)
    ax.set_title("Survival Curve by Contract Type")
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Survival Probability")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_PATH}/km_by_contract.png", dpi=150)
    plt.close()
    print("Saved km_by_contract.png")

def plot_survival_by_internet(model_df: pd.DataFrame, clean_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 5))
    for itype in clean_df["internet_service"].unique():
        mask = clean_df["internet_service"] == itype
        kmf = KaplanMeierFitter()
        kmf.fit(model_df.loc[mask, "tenure"],
                event_observed=model_df.loc[mask, "churn"],
                label=itype)
        kmf.plot_survival_function(ax=ax, ci_show=False)
    ax.set_title("Survival Curve by Internet Service")
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Survival Probability")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_PATH}/km_by_internet.png", dpi=150)
    plt.close()
    print("Saved km_by_internet.png")

def plot_survival_by_satisfaction(model_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 5))
    for score in sorted(model_df["satisfaction_score"].unique()):
        mask = model_df["satisfaction_score"] == score
        kmf = KaplanMeierFitter()
        kmf.fit(model_df.loc[mask, "tenure"],
                event_observed=model_df.loc[mask, "churn"],
                label=f"Score {score}")
        kmf.plot_survival_function(ax=ax, ci_show=False)
    ax.set_title("Survival Curve by Satisfaction Score")
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Survival Probability")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_PATH}/km_by_satisfaction.png", dpi=150)
    plt.close()
    print("Saved km_by_satisfaction.png")

def print_median_survival(model_df: pd.DataFrame, clean_df: pd.DataFrame):
    print("\nMedian Survival by Contract Type:")
    for contract in clean_df["contract"].unique():
        mask = clean_df["contract"] == contract
        kmf = KaplanMeierFitter()
        kmf.fit(model_df.loc[mask, "tenure"],
                event_observed=model_df.loc[mask, "churn"])
        median = kmf.median_survival_time_
        print(f"  {contract}: {median} months")

if __name__ == "__main__":
    os.makedirs(PLOTS_PATH, exist_ok=True)
    model_df, clean_df = load_data()
    plot_overall_survival(model_df)
    plot_survival_by_contract(model_df, clean_df)
    plot_survival_by_internet(model_df, clean_df)
    plot_survival_by_satisfaction(model_df)
    print_median_survival(model_df, clean_df)
    print("\nKaplan-Meier complete. All plots saved to outputs/plots/")