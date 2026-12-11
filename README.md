# Industry4.0_Vector5
# Data-Driven Supplier Risk Classification Using Purchase-Order Telemetry

**Industry 4.0 Course Project — Team Vector5 (IIT Madras BS in Data Science and Applications)**  
**Team Members:** Harsh Kumar (`22f3001316`), Prajakta Chinavalkar (`21f3001858`), Tanmay Malhotra (`23f1002693`), Jatin Chakrabarty (`23f2001704`), Niraj Kumar (`21f1006589`)

---

## Overview
Traditional procurement teams rely on retrospective, periodic vendor scorecards that react only after defective batches or late deliveries disrupt assembly lines. This project reframes supplier evaluation as a **pre-shipment, order-level binary classification problem** at Purchase Order (PO) creation. Using strictly leak-free chronological telemetry, the pipeline predicts whether an incoming PO is `High_Risk` and routes it through an automated **Three-Tier ERP Decision Policy** tailored to a **10:1 cost asymmetry** (`$5,000` unflagged stoppage loss vs. `$500` pre-shipment quality audit).

---

## Dataset & Problem Definition
* **Source:** *Procurement KPI Analysis Dataset* (Shahriar Kabir, Kaggle) — **777 purchase orders** spanning **2022-01-01 to 2024-01-01** across **5 suppliers** (`Delta_Logistics`, `Beta_Supplies`, `Gamma_Co`, `Epsilon_Group`, `Alpha_Inc`) and **5 item categories** (`Office Supplies`, `MRO`, `Electronics`, `Packaging`, `Raw Materials`).
* **Operational Risk Target (`High_Risk = 1`):** A PO is labeled `High_Risk` (`489 / 777` POs, **62.93%**) if it triggers **at least one** of four operational failure conditions:
  1. **High Defect Rate (`> 5%`):** `42.21%` incidence (`Defective_Units / Quantity > 0.05`)
  2. **Lead-Time SLA Breach (`> 15 days`):** `22.78%` incidence (`Delivery_Date - Order_Date > 15`)
  3. **Policy Non-Compliance:** `17.63%` incidence (`Compliance == "No"`)
  4. **Order Cancellation:** `8.11%` incidence (`Order_Status` contains `"cancel"`)
* **Supplier Risk Bifurcation:** Failure rates vary sharply across vendors—from `Delta_Logistics` (**90.06%**) and `Beta_Supplies` (**89.74%**) down to `Gamma_Co` (**62.24%**), `Epsilon_Group` (**37.35%**), and `Alpha_Inc` (**31.21%**).

---

## Zero-Leakage Chronological Pipeline
To ensure predictions reflect real-world deployment at PO creation time, all post-delivery outcomes are excluded as direct features and temporal isolation is enforced:
1. **Chronological Sort & `70 / 15 / 15` Time Split:** Sorted by `(Order_Date, PO_ID)` into **Train (`543` POs, `60.77%` risk)**, **Validation (`117` POs, `64.96%` risk)**, and **Held-Out Test (`117` POs, `70.94%` risk)**.
2. **Pre-Order Feature Engineering:** Computes `Discount_Pct = ((Unit_Price - Negotiated_Price) / Unit_Price) * 100` (mean `7.97%`) and `Total_Order_Value = Quantity * Negotiated_Price` (mean `$58,396.01`).
3. **Strict `.shift(1)` Lagged Supplier Telemetry:** Trailing supplier risk rate, defect rate, and lead time are computed per supplier via `.shift(1).expanding().mean()` so no PO peeks at its own outcome.
4. **Train-Only Imputation & `ColumnTransformer`:** Missing/negative lead times are imputed with the **training-set median (`11.0` days)**; numeric scaling (`StandardScaler`) and one-hot encoding (`OneHotEncoder(handle_unknown="ignore")`) are encapsulated inside scikit-learn `Pipeline` objects.
5. **Cost-Sensitive Model Selection:** Evaluated with 5-fold `TimeSeriesSplit` cross-validation and selected via **F2-Score** ($\beta = 2$), weighting recall twice as heavily as precision.

---

## Key Statistical & Modeling Results

### Hypothesis Testing
* **H1 — Negotiated Discount vs. Risk Class:** Low-Risk mean discount (`8.19%`) vs. High-Risk mean (`7.84%`) shows no statistically significant difference under either **Mann–Whitney $U$** ($U = 73,770.0, p = 0.2671$) or **Welch's $t$-test** ($t = 1.1343, p = 0.2571$).
* **H2 — Historical Supplier Risk Persistence:** Point-biserial correlation confirms a strong positive association between trailing supplier failure rate and current PO risk (**$r = 0.4978, p < 0.0001$**).

### Held-Out Chronological Test Performance (`n = 117` POs)
| Model | Test Accuracy | Precision | Recall | F2-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline (`DummyClassifier`) | 70.94% | 70.94% | 100.00% | 0.9243 | 0.5000 | 0.7094 |
| **Logistic Regression (`class_weight="balanced"`)** | **74.36%** | **83.54%** | **79.52%** | **0.8029** | **0.7488** | **0.8855** |
| Random Forest (`n_estimators=300, max_depth=6`) | 72.65% | 82.28% | 78.31% | 0.7908 | 0.7236 | 0.8590 |
| Decision Tree (`max_depth=4`) | 66.67% | 83.33% | 66.27% | 0.6910 | 0.6607 | 0.7829 |

* **Test Confusion Matrix (Logistic Regression):** `TP = 66`, `TN = 21`, `FP = 13`, `FN = 17` (`79.52%` failure interception).
* **Top Predictors (Validation Permutation Importance):** `Supplier` identity, `Supplier_Hist_Defect_Rate`, `Quantity`, `Unit_Price`, and `Supplier_Hist_Risk_Rate`.

---

## Managerial Implications: Three-Tier ERP Routing Policy
Lowering the alert cutoff on the validation set from `0.50` to `0.35` boosts recall to `86.84%` and reduces expected disruption cost by **29%** (`$79,500` $\rightarrow$ `$56,500` under a `10:1` stoppage-to-audit cost ratio):

| Risk Tier | Predicted Probability $P(\text{High Risk})$ | Automated ERP Action |
| :--- | :---: | :--- |
| **Tier 1 — Low Risk** | $p < 0.35$ | **Auto-Approve:** Straight-through dock-to-stock release with zero audit overhead. |
| **Tier 2 — Conditional Risk** | $0.35 \le p < 0.65$ | **Pre-Shipment Audit:** Mandatory quality inspection and lead-time buffer prior to dispatch. |
| **Tier 3 — High Risk** | $p \ge 0.65$ | **Dual-Source Reallocate:** Escalate and split volume toward reliable Tier-1 vendors (`Alpha_Inc`, `Epsilon_Group`). |

---

## Repository Structure & Quickstart
```text
├── Procurement KPI Analysis Dataset.csv      # Raw dataset (777 POs, 11 attributes)
├── Industry_4.0_Supplier_Risk_v2.ipynb       # Full Google Colab notebook with EDA, tests & plots
├── supplier_risk_classification.py           # Standalone reproducible Python pipeline
└── README.md                                 # Project documentation


Run Locally
pip install numpy pandas scipy scikit-learn matplotlib seaborn
python supplier_risk_classification.py
