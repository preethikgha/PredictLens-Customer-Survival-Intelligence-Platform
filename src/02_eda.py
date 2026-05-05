import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

CLEAN_PATH  = "data/telco_cleaned.csv"
PLOTS_PATH  = "outputs/plots"

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def plot_churn_by_contract(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    churn_rate = df.groupby("contract")["churn"].mean().reset_index()
    churn_rate["churn"] = churn_rate["churn"] * 100
    sns.barplot(data=churn_rate, x="contract", y="churn", ax=ax, palette="Blues_d")
    ax.set_title("Churn Rate by Contract Type")
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, 100)
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.1f}%",
                    (p.get_x() + p.get_width() / 2, p.get_height() + 1),
                    ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_PATH}/churn_by_contract.png", dpi=150)
    plt.close()
    print("Saved churn_by_contract.png")

def plot_tenure_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, group in df.groupby("churn"):
        ax.hist(group["tenure"], bins=30, alpha=0.6,
                label="Churned" if label == 1 else "Retained", density=True)
    ax.set_title("Tenure Distribution — Churned vs Retained")
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Density")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOTS_PATH}/tenure_distribution.png", dpi=150)
    plt.close()
    print("Saved tenure_distribution.png")

def plot_monthly_charges(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, group in df.groupby("churn"):
        ax.hist(group["monthly_charges"], bins=30, alpha=0.6,
                label="Churned" if label == 1 else "Retained", density=True)
    ax.set_title("Monthly Charges — Churned vs Retained")
    ax.set_xlabel("Monthly Charges ($)")
    ax.set_ylabel("Density")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOTS_PATH}/monthly_charges_distribution.png", dpi=150)
    plt.close()
    print("Saved monthly_charges_distribution.png")

def plot_satisfaction_vs_churn(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    churn_rate = df.groupby("satisfaction_score")["churn"].mean().reset_index()
    churn_rate["churn"] = churn_rate["churn"] * 100
    sns.barplot(data=churn_rate, x="satisfaction_score", y="churn", ax=ax, palette="Reds_d")
    ax.set_title("Churn Rate by Satisfaction Score")
    ax.set_xlabel("Satisfaction Score (1=Low, 5=High)")
    ax.set_ylabel("Churn Rate (%)")
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.1f}%",
                    (p.get_x() + p.get_width() / 2, p.get_height() + 1),
                    ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_PATH}/satisfaction_vs_churn.png", dpi=150)
    plt.close()
    print("Saved satisfaction_vs_churn.png")

def print_summary(df: pd.DataFrame):
    total = len(df)
    churned = df["churn"].sum()
    print(f"\nTotal customers  : {total}")
    print(f"Churned          : {churned} ({churned/total*100:.1f}%)")
    print(f"Retained         : {total - churned} ({(total-churned)/total*100:.1f}%)")
    print(f"Avg tenure       : {df['tenure'].mean():.1f} months")
    print(f"Avg monthly charge: ${df['monthly_charges'].mean():.2f}")

if __name__ == "__main__":
    os.makedirs(PLOTS_PATH, exist_ok=True)
    df = load_data(CLEAN_PATH)
    print_summary(df)
    plot_churn_by_contract(df)
    plot_tenure_distribution(df)
    plot_monthly_charges(df)
    plot_satisfaction_vs_churn(df)
    print("\nEDA complete. All plots saved to outputs/plots/")