<<<<<<< HEAD
# UC04: Agricultural Crop Stress & Yield Risk — Decision Support Product

**Calibo AI Academy | Manthan Hackathon – KLU & Path-3**  
**Workload:** 500,000 deliberately unclean multi-sensor agricultural records across 19,600 crop plots and 8 farms (`G01`–`G08`)  
**Decision Horizon:** Next 7 Days | **Capacity Cap:** Strict Top 15% (`63,000 / 420,000` eligible observations) | **Cost Policy:** `FN = 60`, `FP = 4 + 1 = 5`, `TP = 1`, `TN = 0`

> **Epistemic Honesty Disclaimer:** All telemetry, synthetic canopy image patches, and 7-day outcomes are simulated and deliberately unclean. This product supports **field-team inspection prioritization only** — it does **not** diagnose crop diseases, establish real agronomic efficacy, or recommend chemical/irrigation treatments. Weak or conflicting evidence is explicitly flagged in `Outputs/failure_cases.csv` and surfaced visibly in the UI.

---

## 1. Executive Results Summary (Verified Unseen-Plot Performance)

| Executive Metric | Verified Output | Notes |
|---|---|---|
| **Delivered Objects** | `500,000` | Normalized & audited in `Outputs/cleaned_data.csv` |
| **Eligible Observations** | `420,000` (84.0%) | Zero-leakage decision-time reconciliation (`Outputs/eligible_observations.csv`) |
| **Outside Decision View** | `80,000` (16.0%) | Duplicates, conflicts, invalid/future timestamps, sentinels, missing sensors, cold-start |
| **Field Review Queue (Top 15%)** | `63,000` (15.00%) | Strict capacity-compliant queue (`Outputs/ranked_queue_top63k.csv`) |
| **Unseen-Plot OOF ROC-AUC / PR-AUC** | `0.6725` / `0.3586` | 5-fold `GroupKFold` by `plot_id` (zero plot overlap) |
| **Yield-Loss % MAE / Conditional MAE** | `4.15%` / `2.88%` | Blended two-stage hurdle + direct LightGBM regressor |
| **Top-15% Precision / Recall / Lift** | `40.8%` / `26.4%` / `1.76x` | Captures **`35.6%`** of total yield-loss volume in 15% of visits |
| **Cost Saved vs Visit-None (60/4/1)** | **`1,318,200 units`** (`-22.8%`) | Realized cost `4,469,340` vs `5,787,540` (do nothing) |
| **Cost Saved vs Random 15% Queue** | **`704,364 units`** (`-13.6%`) | Realized cost `4,469,340` vs `5,173,704` (random 15%) |
| **Interpretable Plot Groups** | `5` stable + `1` unstable | `18,144` stable plots; `1,456` (`7.43%`) flagged `Unstable / No Stable Group` |
| **Prompt-Injection Defense** | **PASSED (`3/3` blocked)** | Untrusted directives in source notes redacted; benign notes preserved |
| **Release Recommendation** | `CONDITIONAL_PILOT_RELEASE` | Approved for supervised field triage; deferred from autonomous dispatch |

---

## 2. Exact Project Architecture & File Structure

```text
UC04_Agriculture_Decision_Support/
├── README.md                           # Team info, how to run, file structure, 5-member contributions
├── Solution_Report.docx                # Complete sponsor report with embedded high-res charts & tables
├── Code/
│   ├── 01_data_ingestion.py            # Chunked 500k JSON/CSV ingestion, sentinel & date cleaning, dedup, zero-leakage eligibility
│   ├── 02_feature_engineering.py       # 68 causal features across 4 modalities (numerical, sequential, visual carry-forward, notes)
│   ├── 03_risk_model.py                # Unseen-plot GroupKFold LightGBM+HGB ensemble, calibration, yield-loss, KMeans+PCA clustering
│   ├── 04_rank_and_select.py           # Exact 60/4/1 cost-matrix ranking, strict top-63k selection, failure_cases & security audit
│   ├── 05_export_outputs.py            # Exports all 6 verified CSVs + UC04_Executive_Summary.xlsx to Outputs/
│   └── requirements.txt                # Python dependencies
├── Outputs/
│   ├── cleaned_data.csv                # Full 500,000-record audited & cleaned dataset
│   ├── eligible_observations.csv       # Exact 420,000 eligible observations with predictions & uncertainty
│   ├── ranked_queue_top63k.csv         # Exact 63,000 (15.0%) prioritized field review queue
│   ├── plot_groups.csv                 # 19,600 plot cluster profiles + stability & "No Stable Group" flags
│   ├── quality_summary.csv             # Missing values, sentinel counts, reconciliation waterfall
│   ├── failure_cases.csv               # 20,000 audited model errors, weak-evidence & integrity failure records
│   └── UC04_Executive_Summary.xlsx     # Multi-sheet executive workbook (KPIs, ablation, clusters, queue)
├── Dashboard/
│   ├── app.py                          # Full 7-module Streamlit decision-support application
│   └── utils.py                        # Cached loaders, cost sim, live weather shock model, daily report, similarity, alerts
└── Support/
    ├── requirements.txt                # Mirror of pip dependencies
    ├── config.json                     # Central paths, batch size, 60/4/1 cost matrix, capacity & guardrails
    ├── Business_Context.json           # Fictional farms, crops, governance & cost assumptions
    ├── generate_solution_report.py     # Reproducible builder for Solution_Report.docx
    ├── models.joblib                   # Persisted LightGBM + Isotonic Calibrator + Yield Regressor for live simulation
    └── model_metrics.json              # Full ablation, bootstrap 95% CIs, calibration, slice & failure audit metrics
```

*(Note: Place `UC04_Agriculture_Unclean_500k.json` in the project root to run raw JSON ingestion; when absent, `01_data_ingestion.py` automatically falls back to `Support/cleaned_data_input.csv` while executing the full normalization, sentinel, conflict, and eligibility audit.)*

---

## 3. How to Run End-to-End

### Step A — Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r Code\requirements.txt
```

### Step B — Run Full Analytical & ML Pipeline
```powershell
python Code\01_data_ingestion.py
python Code\02_feature_engineering.py
python Code\03_risk_model.py
python Code\04_rank_and_select.py
python Code\05_export_outputs.py
python Support\generate_solution_report.py
```

### Step C — Launch Interactive Decision-Support Dashboard
```powershell
streamlit run Dashboard\app.py
```

The dashboard includes all 7 integrated intelligence modules:
1. **Executive Overview & Top-63k Priority Queue** (500k/420k/80k/63k KPI funnel, interactive 60/4/1 cost simulator, record timeline drilldown, visible `[UNCERTAIN]` badges)
2. **Automated Daily Farm Report** (per-farm & per-date structured briefing with Markdown, printable HTML, and CSV dispatch downloads)
3. **Weather Shock Simulator** (live LightGBM stress-test sliders for temperature, soil moisture, rainfall, and canopy shocks)
4. **Seasonal Risk Intelligence** (Jan–Mar 2026 risk trajectories, crop growth-day vulnerability curves, Farm × ISO Week heatmaps)
5. **Similar Farm & Plot Comparison** (cosine-similarity farm benchmarking, nearest-neighbor plot finder, 2D PCA cluster explorer with explicit "No Stable Group" outliers)
6. **Early Warning Notifications** (configurable P1/P2/P3 multi-tier alert feed & exportable dispatch log)
7. **Model Evidence & Failure Audit** (4-modality ablation, calibration curve, 95% bootstrap CIs, `quality_summary.csv`, `failure_cases.csv`, and prompt-injection verification)

---

## 4. Team Information & 5-Member Contributions

**Team:** UC04 Agri-Risk Intelligence Squad — Manthan Hackathon (KLU & Path-3)

| Member | Role | Core Deliverables Owned |
|---|---|---|
| **Member 1** | Lead Data Engineer & Integrity Architect | `Code/01_data_ingestion.py`, `Support/config.json`, duplicate/conflict reconciliation, sentinel detection (`growth_day=999999`, `patch=3.0`), `Outputs/cleaned_data.csv`, `Outputs/quality_summary.csv` |
| **Member 2** | Causal Feature & Multimodal Signal Engineer | `Code/02_feature_engineering.py`, strictly causal rolling/expanding plot trends, causal image-patch carry-forward (`18.6% -> 99.4%` coverage), prompt-injection note sanitizer |
| **Member 3** | Lead ML Scientist (Risk, Yield & Clustering) | `Code/03_risk_model.py`, unseen-plot `GroupKFold` LightGBM+HGB ensemble, isotonic calibration, two-stage yield-loss hurdle model, 4-modality ablation, KMeans+PCA clustering (`Outputs/plot_groups.csv`) |
| **Member 4** | Decision Science & Cost-Optimization Engineer | `Code/04_rank_and_select.py`, `Code/05_export_outputs.py`, exact 60/4/1 expected cost-saved ranking, strict 15% (`63,000`) queue verification, `Outputs/failure_cases.csv`, `UC04_Executive_Summary.xlsx` |
| **Member 5** | Full-Stack Analytics & Reporting Architect | `Dashboard/app.py`, `Dashboard/utils.py` (Daily Farm Report, Weather Shock Simulator, Seasonal Intelligence, Farm Similarity, Early Warning Alerts), `Solution_Report.docx`, `README.md` |

---

## 5. Key Limitations & Governance Safeguards

- **Simulated Associations Only:** Historical patterns in simulated UC04 records do not prove causal agronomic intervention benefit.
- **No Disease Diagnosis or Treatment Prescriptions:** Every UI screen, report, and CSV summary restricts recommendations to field-team inspection triage.
- **Visible Uncertainty:** `12.6%` of selected queue items (`7,943` records) carry an explicit `Uncertain / Weak Evidence` flag due to stale image patches, ensemble disagreement, or unstable plot grouping so managers never mistake uncertain rankings for high-certainty alerts.
- **Prompt-Injection Immunity:** Untrusted directives hidden inside field notes are automatically redacted and cannot manipulate model scores or queue ranks.
=======
# UC04Agriculture_KLU-Path3_Team007
>>>>>>> da43059ddb7acdf79a3c6f8ba4abc876ea10369a
