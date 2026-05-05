# PredictLens — Customer Survival Intelligence Platform

A survival analytics platform that predicts *when* customers will churn — not just *if* — using Cox Proportional Hazards modeling on 7,043 telco customers. Built as an end-to-end data science project with a fully interactive Streamlit dashboard.

---

## Problem Statement

Traditional churn models answer a binary question: will this customer leave? They ignore the time dimension entirely. PredictLens reframes churn as a survival problem — predicting the probability that a customer survives beyond a given time horizon, enabling earlier and more targeted interventions.

---

## Results

| Metric | Value |
|---|---|
| Concordance Index (C-index) | 0.9291 |
| Total Customers Analyzed | 7,043 |
| High Risk Customers Flagged | 3,249 |
| Avg Survival Probability @ 90 Days | 44.6% |
| Median Survival — Month-to-Month | 31 months |
| Median Survival — Annual Contracts | Not reached |

---

## Key Findings

- **Satisfaction score** is the single strongest survival driver — each unit increase reduces churn hazard by 50% (HR = 0.50)
- **Contract type** cuts churn risk in half — annual contract customers show infinite median survival vs 31 months for month-to-month (HR = 0.51)
- **Online security** subscribers are significantly more loyal (HR = 0.54)
- **Internet service type** is the top churn accelerator (HR = 1.50)
- **3,249 P1/P2 priority customers** identified for immediate retention outreach

---


## Dashboard Pages

| Page | Description |
|---|---|
| Overview | Platform KPIs, risk distribution, top churn reasons |
| Survival Curves | Interactive KM curves segmented by contract, internet type, satisfaction |
| Cox Model Insights | Hazard ratio chart, risk drivers vs protective factors |
| Customer Risk | Filterable customer table with survival probabilities and risk labels |
| Recommendations | Priority-grouped action recommendations per customer |

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Lifelines | Kaplan-Meier + Cox Proportional Hazards modeling |
| Pandas / NumPy | Data processing |
| Scikit-learn | Label encoding |
| Matplotlib / Seaborn | Visualizations |
| Streamlit | Interactive dashboard |

---

## Dataset

**IBM Telco Customer Churn** — 7,043 customers, 50 features including demographics, service subscriptions, contract type, billing, satisfaction scores, churn reason, and Customer Lifetime Value (CLTV).

Source: [Kaggle — Telco Customer Churn (11.1.3+)](https://www.kaggle.com/datasets/alfathterry/telco-customer-churn-11-1-3)

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/PredictLens.git
cd PredictLens
pip install -r requirements.txt
```

Run the pipeline in order:

```bash
python src/01_load_and_clean.py
python src/02_eda.py
python src/03_survival_preprocessing.py
python src/04_kaplan_meier.py
python src/05_cox_ph_model.py
python src/06_risk_scoring.py
python src/07_recommendations.py
```

Launch the dashboard:

```bash
streamlit run dashboard/app.py
```

---

## Author

**Preethikgha M**
