# UC04: Agricultural Crop Stress & Yield Risk --- Decision Support Product

**Live Deployment:** [Open the Agricultural Crop Stress & Yield Risk
Dashboard](https://uc04agricultureklu-path3team007-yzbwnvcrxresckaptt6aw8.streamlit.app/)

**Calibo AI Academy \| Manthan Hackathon -- KLU & Path-3**\
**Workload:** 500,000 deliberately unclean multi-sensor agricultural
records across 19,600 crop plots and 8 farms (`G01`--`G08`)\
**Decision Horizon:** Next 7 Days \| **Capacity Cap:** Strict Top 15%
(`63,000 / 420,000` eligible observations) \| **Cost Policy:**
`FN = 60`, `FP = 4 + 1 = 5`, `TP = 1`, `TN = 0`

> **Epistemic Honesty Disclaimer:** All telemetry, synthetic canopy
> image patches, and 7-day outcomes are simulated and deliberately
> unclean. This product supports **field-team inspection prioritization
> only** --- it does **not** diagnose crop diseases, establish real
> agronomic efficacy, or recommend chemical/irrigation treatments. Weak
> or conflicting evidence is explicitly flagged in
> `Outputs/failure_cases.csv` and surfaced visibly in the UI.

------------------------------------------------------------------------

## 1. Executive Results Summary (Verified Unseen-Plot Performance)

  -------------------------------------------------------------------------------------------
  Executive Metric                    Verified Output Notes
  --------------------- ----------------------------- ---------------------------------------
  **Delivered Objects**                     `500,000` Normalized & audited in
                                                      `Outputs/cleaned_data.csv`

  **Eligible                        `420,000` (84.0%) Zero-leakage decision-time
  Observations**                                      reconciliation
                                                      (`Outputs/eligible_observations.csv`)

  **Outside Decision                 `80,000` (16.0%) Duplicates, conflicts, invalid/future
  View**                                              timestamps, sentinels, missing sensors,
                                                      cold-start

  **Field Review Queue              `63,000` (15.00%) Strict capacity-compliant queue
  (Top 15%)**                                         (`Outputs/ranked_queue_top63k.csv`)

  **Unseen-Plot OOF               `0.6725` / `0.3586` 5-fold `GroupKFold` by `plot_id` (zero
  ROC-AUC / PR-AUC**                                  plot overlap)

  **Yield-Loss % MAE /              `4.15%` / `2.88%` Blended two-stage hurdle + direct
  Conditional MAE**                                   LightGBM regressor

  **Top-15% Precision /   `40.8%` / `26.4%` / `1.76x` Captures **35.6%** of total yield-loss
  Recall / Lift**                                     volume in 15% of visits

  **Cost Saved vs                 **`1,318,200 units` Realized cost `4,469,340` vs
  Visit-None (60/4/1)**                  (`-22.8%`)** `5,787,540` (do nothing)

  **Cost Saved vs                   **`704,364 units` Realized cost `4,469,340` vs
  Random 15% Queue**                     (`-13.6%`)** `5,173,704` (random 15%)

  **Interpretable Plot      `5` stable + `1` unstable `18,144` stable plots; `1,456`
  Groups**                                            (`7.43%`) flagged
                                                      `Unstable / No Stable Group`

  **Prompt-Injection       **PASSED (`3/3` blocked)** Untrusted directives in source notes
  Defense**                                           redacted; benign notes preserved

  **Release               `CONDITIONAL_PILOT_RELEASE` Approved for supervised field triage;
  Recommendation**                                    deferred from autonomous dispatch
  -------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 2. Exact Project Architecture & File Structure

``` text
UC04_Agriculture_Decision_Support/
├── README.md
├── Solution_Report.docx
├── Code/
│   ├── 01_data_ingestion.py
│   ├── 02_feature_engineering.py
│   ├── 03_risk_model.py
│   ├── 04_rank_and_select.py
│   ├── 05_export_outputs.py
│   └── requirements.txt
├── Outputs/
│   ├── cleaned_data.csv
│   ├── eligible_observations.csv
│   ├── ranked_queue_top63k.csv
│   ├── plot_groups.csv
│   ├── quality_summary.csv
│   ├── failure_cases.csv
│   └── UC04_Executive_Summary.xlsx
├── Dashboard/
│   ├── app.py
│   └── utils.py
└── Support/
    ├── requirements.txt
    ├── config.json
    ├── Business_Context.json
    ├── generate_solution_report.py
    ├── models.joblib
    └── model_metrics.json
```

**Key files:** - `01_data_ingestion.py`: Chunked 500k JSON/CSV
ingestion, sentinel and date cleaning, deduplication, and zero-leakage
eligibility. - `02_feature_engineering.py`: 68 causal features across
numerical, sequential, visual carry-forward, and notes modalities. -
`03_risk_model.py`: Unseen-plot GroupKFold LightGBM + HGB ensemble,
calibration, yield-loss estimation, and KMeans + PCA clustering. -
`04_rank_and_select.py`: Exact 60/4/1 cost-matrix ranking, strict
top-63k selection, failure cases, and security audit. -
`05_export_outputs.py`: Exports verified CSVs and the executive
workbook. - `Dashboard/app.py`: Seven-module Streamlit decision-support
application. - `Dashboard/utils.py`: Cached loaders, cost simulation,
weather shock model, daily report, similarity, and alerts.

*Note: Place `UC04_Agriculture_Unclean_500k.json` in the project root to
run raw JSON ingestion. When absent, `01_data_ingestion.py`
automatically falls back to `Support/cleaned_data_input.csv` while
executing the normalization, sentinel, conflict, and eligibility audit.*

------------------------------------------------------------------------

## 3. How to Run End-to-End

### Step A --- Environment Setup

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r Code\requirements.txt
```

### Step B --- Run Full Analytical & ML Pipeline

``` powershell
python Code\01_data_ingestion.py
python Code\02_feature_engineering.py
python Code\03_risk_model.py
python Code\04_rank_and_select.py
python Code\05_export_outputs.py
python Support\generate_solution_report.py
```

### Step C --- Launch Interactive Decision-Support Dashboard

``` powershell
streamlit run Dashboard\app.py
```

The dashboard includes seven integrated intelligence modules:

1.  **Executive Overview & Top-63k Priority Queue** ---
    500k/420k/80k/63k KPI funnel, interactive 60/4/1 cost simulator,
    record timeline drilldown, and visible `[UNCERTAIN]` badges.
2.  **Automated Daily Farm Report** --- Per-farm and per-date structured
    briefing with Markdown, printable HTML, and CSV dispatch downloads.
3.  **Weather Shock Simulator** --- Live LightGBM stress-test sliders
    for temperature, soil moisture, rainfall, and canopy shocks.
4.  **Seasonal Risk Intelligence** --- Jan--Mar 2026 risk trajectories,
    crop growth-day vulnerability curves, and Farm × ISO Week heatmaps.
5.  **Similar Farm & Plot Comparison** --- Cosine-similarity farm
    benchmarking, nearest-neighbor plot finder, and 2D PCA cluster
    explorer with explicit "No Stable Group" outliers.
6.  **Early Warning Notifications** --- Configurable P1/P2/P3 multi-tier
    alert feed and exportable dispatch log.
7.  **Model Evidence & Failure Audit** --- Four-modality ablation,
    calibration curve, 95% bootstrap CIs, quality summary, failure
    cases, and prompt-injection verification.

------------------------------------------------------------------------

## 4. Team Information & Contributions

**Team:** UC04 Agri-Risk Intelligence Squad --- Manthan Hackathon (KLU &
Path-3)

  -----------------------------------------------------------------------------------
  Member                  Role                    Core Deliverables Owned
  ----------------------- ----------------------- -----------------------------------
  **Member 1**            Lead Data Engineer &    `Code/01_data_ingestion.py`,
                          Integrity Architect     `Support/config.json`,
                                                  duplicate/conflict reconciliation,
                                                  sentinel detection
                                                  (`growth_day=999999`, `patch=3.0`),
                                                  cleaned data, and quality summary

  **Member 2**            Causal Feature &        `Code/02_feature_engineering.py`,
                          Multimodal Signal       causal rolling/expanding plot
                          Engineer                trends, causal image-patch
                                                  carry-forward (`18.6% → 99.4%`
                                                  coverage), and prompt-injection
                                                  note sanitizer

  **Member 3**            Lead ML Scientist       `Code/03_risk_model.py`,
                          (Risk, Yield &          unseen-plot GroupKFold LightGBM +
                          Clustering)             HGB ensemble, isotonic calibration,
                                                  two-stage yield-loss hurdle model,
                                                  four-modality ablation, and
                                                  KMeans + PCA clustering

  **Member 4**            Decision Science &      `Code/04_rank_and_select.py`,
                          Cost-Optimization       `Code/05_export_outputs.py`, exact
                          Engineer                60/4/1 expected-cost ranking,
                                                  strict 15% queue verification,
                                                  failure cases, and executive
                                                  workbook
  -----------------------------------------------------------------------------------

------------------------------------------------------------------------

## 5. Key Limitations & Governance Safeguards

-   **Simulated Associations Only:** Historical patterns in simulated
    UC04 records do not prove causal agronomic intervention benefit.
-   **No Disease Diagnosis or Treatment Prescriptions:** Every UI
    screen, report, and CSV summary restricts recommendations to
    field-team inspection triage.
-   **Visible Uncertainty:** `12.6%` of selected queue items (`7,943`
    records) carry an explicit `Uncertain / Weak Evidence` flag due to
    stale image patches, ensemble disagreement, or unstable plot
    grouping.
-   **Prompt-Injection Immunity:** Untrusted directives hidden inside
    field notes are automatically redacted and cannot manipulate model
    scores or queue ranks.

------------------------------------------------------------------------

**Live Dashboard:**
<https://uc04agricultureklu-path3team007-yzbwnvcrxresckaptt6aw8.streamlit.app/>
