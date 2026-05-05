import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle
from lifelines import KaplanMeierFitter

st.set_page_config(
    page_title="PredictLens",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .block-container { padding: 2rem 3rem; }

    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252a3a);
        border: 1px solid #2e3450;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
    }
    .metric-label {
        color: #8b95b0;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        color: #e8eaf6;
        font-size: 1.9rem;
        font-weight: 700;
        line-height: 1.1;
    }
    .metric-sub {
        color: #5c6bc0;
        font-size: 0.8rem;
        margin-top: 0.2rem;
    }

    .risk-high   { background: linear-gradient(135deg, #2d1515, #3d1a1a); border: 1px solid #c62828; border-radius: 10px; padding: 0.8rem 1.2rem; margin: 0.3rem 0; }
    .risk-medium { background: linear-gradient(135deg, #2d2515, #3d2e1a); border: 1px solid #ef6c00; border-radius: 10px; padding: 0.8rem 1.2rem; margin: 0.3rem 0; }
    .risk-low    { background: linear-gradient(135deg, #152d1a, #1a3d20); border: 1px solid #2e7d32; border-radius: 10px; padding: 0.8rem 1.2rem; margin: 0.3rem 0; }

    .risk-badge-high   { background:#c62828; color:white; padding:0.2rem 0.7rem; border-radius:20px; font-size:0.75rem; font-weight:700; }
    .risk-badge-medium { background:#ef6c00; color:white; padding:0.2rem 0.7rem; border-radius:20px; font-size:0.75rem; font-weight:700; }
    .risk-badge-low    { background:#2e7d32; color:white; padding:0.2rem 0.7rem; border-radius:20px; font-size:0.75rem; font-weight:700; }

    .section-title {
        color: #7986cb;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 1rem;
        border-bottom: 1px solid #2e3450;
        padding-bottom: 0.5rem;
    }
    .sidebar-brand {
        font-size: 1.4rem;
        font-weight: 800;
        color: #7986cb;
        letter-spacing: 0.05em;
        margin-bottom: 0.2rem;
    }
    .sidebar-sub {
        font-size: 0.75rem;
        color: #5c6bc0;
        margin-bottom: 1.5rem;
    }
    div[data-testid="stSelectbox"] label { color: #8b95b0; font-size: 0.8rem; }
    div[data-testid="stDataFrame"] { border-radius: 10px; }
    h1, h2, h3 { color: #e8eaf6; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    clean_df = pd.read_csv("data/telco_cleaned.csv")
    model_df = pd.read_csv("data/telco_model_ready.csv")
    risk_df  = pd.read_csv("data/telco_risk_scores.csv")
    reco_df  = pd.read_csv("data/telco_recommendations.csv")
    return clean_df, model_df, risk_df, reco_df

@st.cache_resource
def load_model():
    with open("outputs/models/cox_model.pkl", "rb") as f:
        return pickle.load(f)

clean_df, model_df, risk_df, reco_df = load_data()
cph = load_model()

with st.sidebar:
    st.markdown('<div class="sidebar-brand">PredictLens</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">Customer Survival Intelligence Platform</div>', unsafe_allow_html=True)
    page = st.radio("Navigation", [
        "Overview",
        "Survival Curves",
        "Cox Model Insights",
        "Customer Risk",
        "Recommendations"
    ], label_visibility="collapsed")

if page == "Overview":
    st.markdown("## Overview")
    st.markdown('<div class="section-title">Platform Summary</div>', unsafe_allow_html=True)

    total     = len(risk_df)
    churned   = int(risk_df["churn_actual"].sum())
    high_risk = int((risk_df["risk_label"] == "High Risk").sum())
    avg_surv  = risk_df["survival_prob_90d"].mean()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Total Customers</div><div class="metric-value">{total:,}</div><div class="metric-sub">California Q3</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Churn Rate</div><div class="metric-value">{churned/total*100:.1f}%</div><div class="metric-sub">{churned:,} customers lost</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">High Risk</div><div class="metric-value">{high_risk:,}</div><div class="metric-sub">Immediate intervention needed</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Avg Survival @ 90d</div><div class="metric-value">{avg_surv:.1%}</div><div class="metric-sub">Across all customers</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-title">Risk Distribution</div>', unsafe_allow_html=True)
        risk_counts = risk_df["risk_label"].value_counts()
        fig, ax = plt.subplots(figsize=(5, 3), facecolor="#0e1117")
        colors = {"High Risk": "#c62828", "Medium Risk": "#ef6c00", "Low Risk": "#2e7d32"}
        ax.barh(risk_counts.index, risk_counts.values,
                color=[colors.get(l, "#7986cb") for l in risk_counts.index])
        ax.set_facecolor("#0e1117")
        ax.tick_params(colors="#8b95b0")
        ax.spines[:].set_color("#2e3450")
        for i, v in enumerate(risk_counts.values):
            ax.text(v + 20, i, str(v), color="#e8eaf6", va="center", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.markdown('<div class="section-title">Churn Reasons — Top 8</div>', unsafe_allow_html=True)
        top_reasons = clean_df[clean_df["churn"] == 1]["churn_reason"].value_counts().head(8)
        fig, ax = plt.subplots(figsize=(5, 3), facecolor="#0e1117")
        ax.barh(top_reasons.index[::-1], top_reasons.values[::-1], color="#5c6bc0")
        ax.set_facecolor("#0e1117")
        ax.tick_params(colors="#8b95b0", labelsize=7)
        ax.spines[:].set_color("#2e3450")
        plt.tight_layout()
        st.pyplot(fig)

elif page == "Survival Curves":
    st.markdown("## Survival Curves")
    segment = st.selectbox("Segment by", ["Contract Type", "Internet Service", "Satisfaction Score"])

    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#0e1117")
    ax.set_facecolor("#1e2130")
    ax.spines[:].set_color("#2e3450")
    ax.tick_params(colors="#8b95b0")
    ax.set_xlabel("Tenure (Months)", color="#8b95b0")
    ax.set_ylabel("Survival Probability", color="#8b95b0")
    ax.set_ylim(0, 1)

    colors = ["#7986cb", "#ef6c00", "#2e7d32", "#c62828", "#00acc1"]

    if segment == "Contract Type":
        groups = clean_df["contract"].unique()
        col    = "contract"
        ax.set_title("Survival by Contract Type", color="#e8eaf6")
    elif segment == "Internet Service":
        groups = clean_df["internet_service"].unique()
        col    = "internet_service"
        ax.set_title("Survival by Internet Service", color="#e8eaf6")
    else:
        groups = sorted(model_df["satisfaction_score"].unique())
        col    = None
        ax.set_title("Survival by Satisfaction Score", color="#e8eaf6")

    if col:
        for i, grp in enumerate(groups):
            mask = clean_df[col] == grp
            kmf  = KaplanMeierFitter()
            kmf.fit(model_df.loc[mask, "tenure"],
                    event_observed=model_df.loc[mask, "churn"],
                    label=str(grp))
            kmf.plot_survival_function(ax=ax, ci_show=False, color=colors[i % len(colors)])
    else:
        for i, score in enumerate(groups):
            mask = model_df["satisfaction_score"] == score
            kmf  = KaplanMeierFitter()
            kmf.fit(model_df.loc[mask, "tenure"],
                    event_observed=model_df.loc[mask, "churn"],
                    label=f"Score {score}")
            kmf.plot_survival_function(ax=ax, ci_show=False, color=colors[i % len(colors)])

    ax.legend(facecolor="#1e2130", edgecolor="#2e3450", labelcolor="#e8eaf6")
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown('<div class="section-title">Median Survival Times</div>', unsafe_allow_html=True)
    if col:
        rows = []
        for grp in groups:
            mask = clean_df[col] == grp
            kmf  = KaplanMeierFitter()
            kmf.fit(model_df.loc[mask, "tenure"], event_observed=model_df.loc[mask, "churn"])
            rows.append({"Segment": grp, "Median Survival (Months)": kmf.median_survival_time_,
                         "Customers": mask.sum()})
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

elif page == "Cox Model Insights":
    st.markdown("## Cox Model Insights")
    st.markdown(f'<div class="metric-card"><div class="metric-label">Concordance Index</div><div class="metric-value">0.9291</div><div class="metric-sub">Model correctly ranks 93% of customer pairs by churn risk</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">Hazard Ratios — Significant Covariates (p < 0.05)</div>', unsafe_allow_html=True)

    summary = cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].copy()
    summary = summary[summary["p"] < 0.05].sort_values("exp(coef)")

    fig, ax = plt.subplots(figsize=(10, 7), facecolor="#0e1117")
    ax.set_facecolor("#1e2130")
    ax.spines[:].set_color("#2e3450")
    ax.tick_params(colors="#8b95b0")
    colors_bar = ["#c62828" if v > 1 else "#2e7d32" for v in summary["exp(coef)"]]
    ax.barh(summary.index, summary["exp(coef)"], color=colors_bar, alpha=0.85)
    ax.axvline(x=1.0, color="#7986cb", linestyle="--", linewidth=1.5, label="No Effect (HR=1)")
    ax.set_xlabel("Hazard Ratio", color="#8b95b0")
    ax.set_title("Hazard Ratios — Red = Increases Churn Risk, Green = Protective", color="#e8eaf6")
    ax.legend(facecolor="#1e2130", edgecolor="#2e3450", labelcolor="#e8eaf6")
    plt.tight_layout()
    st.pyplot(fig)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">Top Risk Drivers (HR > 1)</div>', unsafe_allow_html=True)
        risk_factors = summary[summary["exp(coef)"] > 1][["exp(coef)", "p"]].sort_values("exp(coef)", ascending=False)
        risk_factors.columns = ["Hazard Ratio", "p-value"]
        st.dataframe(risk_factors.round(4), use_container_width=True)
    with col2:
        st.markdown('<div class="section-title">Top Protective Factors (HR < 1)</div>', unsafe_allow_html=True)
        prot_factors = summary[summary["exp(coef)"] < 1][["exp(coef)", "p"]].sort_values("exp(coef)")
        prot_factors.columns = ["Hazard Ratio", "p-value"]
        st.dataframe(prot_factors.round(4), use_container_width=True)

elif page == "Customer Risk":
    st.markdown("## Customer Risk Profiles")

    col1, col2, col3 = st.columns(3)
    with col1:
        risk_filter = st.selectbox("Filter by Risk", ["All", "High Risk", "Medium Risk", "Low Risk"])
    with col2:
        contract_filter = st.selectbox("Filter by Contract", ["All"] + list(clean_df["contract"].unique()))
    with col3:
        sort_by = st.selectbox("Sort by", ["survival_prob_90d", "tenure", "monthly_charges"])

    display_df = reco_df.copy()
    if risk_filter != "All":
        display_df = display_df[display_df["risk_label"] == risk_filter]
    if contract_filter != "All":
        display_df = display_df[display_df["contract"] == contract_filter]
    display_df = display_df.sort_values(sort_by)

    st.markdown(f'<div class="section-title">{len(display_df):,} customers matching filters</div>', unsafe_allow_html=True)
    st.dataframe(
        display_df[["customer_id", "tenure", "contract", "monthly_charges",
                    "satisfaction_score", "survival_prob_90d", "risk_label", "priority"]].reset_index(drop=True),
        use_container_width=True
    )

elif page == "Recommendations":
    st.markdown("## Business Recommendations")

    p1 = reco_df[reco_df["priority"] == "P1 — Urgent"]
    p2 = reco_df[reco_df["priority"] == "P2 — High"]
    p3 = reco_df[reco_df["priority"] == "P3 — Medium"]
    p4 = reco_df[reco_df["priority"] == "P4 — Low"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">P1 Urgent</div><div class="metric-value">{len(p1):,}</div><div class="metric-sub">Immediate action</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">P2 High</div><div class="metric-value">{len(p2):,}</div><div class="metric-sub">Act this week</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">P3 Medium</div><div class="metric-value">{len(p3):,}</div><div class="metric-sub">Monitor closely</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">P4 Low</div><div class="metric-value">{len(p4):,}</div><div class="metric-sub">Routine engagement</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    priority_view = st.selectbox("View Priority Group", ["P1 — Urgent", "P2 — High", "P3 — Medium", "P4 — Low"])
    view_df = reco_df[reco_df["priority"] == priority_view].sort_values("survival_prob_90d")

    st.markdown(f'<div class="section-title">{len(view_df):,} customers — {priority_view}</div>', unsafe_allow_html=True)
    st.dataframe(
        view_df[["customer_id", "tenure", "contract", "monthly_charges",
                 "survival_prob_90d", "churn_reason", "recommendation"]].reset_index(drop=True),
        use_container_width=True
    )