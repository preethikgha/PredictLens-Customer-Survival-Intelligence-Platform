import pandas as pd
import os

RISK_PATH   = "data/telco_risk_scores.csv"
OUTPUT_PATH = "data/telco_recommendations.csv"

REASON_ACTION_MAP = {
    "Competitor offered more data"     : "Upgrade data plan or offer unlimited data add-on at discounted rate",
    "Competitor made better offer"     : "Trigger personalized retention offer — 10% monthly discount for 6 months",
    "Competitor had better devices"    : "Offer device upgrade program or partnership deal",
    "Limited range of services"        : "Upsell premium tech support and device protection bundle",
    "Extra data charges"               : "Switch customer to unlimited data plan immediately",
    "Attitude of support person"       : "Escalate to senior support — assign dedicated account manager",
    "Long distance charges"            : "Offer long distance charge cap or flat-rate international plan",
    "Network reliability"              : "Flag for network quality team — offer service credit",
    "Product dissatisfaction"          : "Schedule customer satisfaction call — offer service review",
    "Price too high"                   : "Offer loyalty discount — 15% off for annual contract switch",
    "Not Churned"                      : "Monitor quarterly — reward loyalty with referral bonus",
}

DEFAULT_HIGH_RISK   = "Immediate outreach required — offer contract upgrade and loyalty discount"
DEFAULT_MEDIUM_RISK = "Schedule proactive check-in — highlight unused service benefits"
DEFAULT_LOW_RISK    = "Maintain engagement — send quarterly satisfaction survey"

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded: {df.shape[0]} rows")
    return df

def assign_recommendation(row: pd.Series) -> str:
    reason = str(row["churn_reason"]).strip()
    label  = row["risk_label"]

    if reason in REASON_ACTION_MAP:
        return REASON_ACTION_MAP[reason]
    if label == "High Risk":
        return DEFAULT_HIGH_RISK
    elif label == "Medium Risk":
        return DEFAULT_MEDIUM_RISK
    else:
        return DEFAULT_LOW_RISK

def assign_priority(row: pd.Series) -> str:
    if row["risk_label"] == "High Risk" and row["monthly_charges"] > 70:
        return "P1 — Urgent"
    elif row["risk_label"] == "High Risk":
        return "P2 — High"
    elif row["risk_label"] == "Medium Risk":
        return "P3 — Medium"
    else:
        return "P4 — Low"

def build_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    df["recommendation"] = df.apply(assign_recommendation, axis=1)
    df["priority"]       = df.apply(assign_priority, axis=1)
    return df

def print_summary(df: pd.DataFrame):
    print("\nPriority Distribution:")
    print(df["priority"].value_counts().to_string())
    print("\nSample P1 Urgent Customers:")
    p1 = df[df["priority"] == "P1 — Urgent"].head(5)
    print(p1[["customer_id", "tenure", "monthly_charges",
              "survival_prob_90d", "recommendation"]].to_string())

def save_output(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False)
    print(f"\nRecommendations saved to {path}")

if __name__ == "__main__":
    df = load_data(RISK_PATH)
    df = build_recommendations(df)
    print_summary(df)
    save_output(df, OUTPUT_PATH)
    print("Recommendations complete.")