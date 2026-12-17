"""
UC04: Agricultural Crop Stress and Yield Risk
Dashboard Shared Utilities (Dashboard/utils.py)

Provides cached data loaders, 60/4/1 cost-matrix simulation, live Weather Shock Simulator
powered by the trained LightGBM + Isotonic Calibrator bundle, Automated Daily Farm Report
generator (Markdown & HTML), Cosine-Similarity Farm/Plot Comparator, Seasonal Risk
Intelligence aggregator, and Early Warning Notification engine.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "Support" / "config.json"


@st.cache_data(show_spinner=False)
def load_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_business_context() -> Dict[str, Any]:
    cfg = load_config()
    ctx_path = ROOT_DIR / cfg["paths"]["business_context"]
    with open(ctx_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_metrics() -> Dict[str, Any]:
    cfg = load_config()
    with open(ROOT_DIR / cfg["paths"]["model_metrics_json"], "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_quality_summary() -> pd.DataFrame:
    cfg = load_config()
    return pd.read_csv(ROOT_DIR / cfg["paths"]["quality_summary_csv"])


@st.cache_data(show_spinner=False)
def load_plot_groups() -> pd.DataFrame:
    cfg = load_config()
    return pd.read_csv(ROOT_DIR / cfg["paths"]["plot_groups_csv"])


@st.cache_data(show_spinner=False)
def load_failure_cases() -> pd.DataFrame:
    cfg = load_config()
    return pd.read_csv(ROOT_DIR / cfg["paths"]["failure_cases_csv"], low_memory=False)


@st.cache_data(show_spinner=False)
def load_eligible_data() -> pd.DataFrame:
    """Load 420k scored eligible observations (prefer fast parquet cache, fallback to CSV)."""
    cfg = load_config()
    pq_path = ROOT_DIR / cfg["paths"]["intermediate_dir"] / "ranked_eligible_420k.parquet"
    if pq_path.exists():
        df = pd.read_parquet(pq_path)
        if "observed_at_clean" in df.columns:
            df["observed_date"] = pd.to_datetime(df["observed_at_clean"], utc=True).dt.strftime("%Y-%m-%d")
        else:
            df["observed_date"] = pd.to_datetime(df["observed_at"], utc=True).dt.strftime("%Y-%m-%d")
        if "growth_day_clean" in df.columns:
            df["growth_day"] = df["growth_day_clean"]
        return df

    csv_path = ROOT_DIR / cfg["paths"]["eligible_observations_csv"]
    df = pd.read_csv(csv_path, low_memory=False)
    df["observed_date"] = pd.to_datetime(df["observed_at"], utc=True).dt.strftime("%Y-%m-%d")
    return df


@st.cache_data(show_spinner=False)
def load_queue_data() -> pd.DataFrame:
    cfg = load_config()
    pq_path = ROOT_DIR / cfg["paths"]["intermediate_dir"] / "ranked_queue_top63k.parquet"
    if pq_path.exists():
        df = pd.read_parquet(pq_path)
        if "observed_at_clean" in df.columns:
            df["observed_date"] = pd.to_datetime(df["observed_at_clean"], utc=True).dt.strftime("%Y-%m-%d")
        if "growth_day_clean" in df.columns:
            df["growth_day"] = df["growth_day_clean"]
        return df
    df = pd.read_csv(ROOT_DIR / cfg["paths"]["ranked_queue_csv"], low_memory=False)
    df["observed_date"] = pd.to_datetime(df["observed_at"], utc=True).dt.strftime("%Y-%m-%d")
    return df


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> Dict[str, Any]:
    cfg = load_config()
    return joblib.load(ROOT_DIR / cfg["paths"]["model_artifacts"])


def compute_cost_simulation(
    df: pd.DataFrame,
    capacity_pct: float,
    cost_fn: float,
    cost_fp_add: float,
    cost_insp: float,
) -> Dict[str, Any]:
    """Simulate 60/4/1 (or custom) cost matrix across any capacity share on labeled eligible rows."""
    labeled = df[df["stress_event_next_7d"].notna()]
    y = labeled["stress_event_next_7d"].astype(int).to_numpy()
    p = labeled["stress_prob_7d"].to_numpy()
    yl = labeled["yield_loss_pct_next_7d"].to_numpy()

    n = len(y)
    k = max(1, min(n, int(round(n * capacity_pct))))
    c_fp = cost_fp_add + cost_insp
    c_tp = cost_insp

    expected_saved = (cost_fn + cost_fp_add) * p - c_fp
    order = np.argsort(-expected_saved, kind="mergesort")
    sel = np.zeros(n, dtype=bool)
    sel[order[:k]] = True

    tp = int(((y == 1) & sel).sum())
    fp = int(((y == 0) & sel).sum())
    fn = int(((y == 1) & (~sel)).sum())
    tn = int(((y == 0) & (~sel)).sum())

    total_cost = fn * cost_fn + fp * c_fp + tp * c_tp
    visit_none = int((y == 1).sum()) * cost_fn
    visit_all = int((y == 1).sum()) * c_tp + int((y == 0).sum()) * c_fp
    prev = float(y.mean())
    rand_cost = ((n - k) * prev) * cost_fn + (k * (1.0 - prev)) * c_fp + (k * prev) * c_tp

    captured_yl_pct = 100.0 * float(yl[sel].sum()) / max(1e-9, float(yl.sum()))
    cutoff_p = float(p[order[k - 1]])
    bayes_p = c_fp / max(1e-9, cost_fn + cost_fp_add)

    return {
        "n_eval": n,
        "k_selected": k,
        "capacity_pct": round(100.0 * k / n, 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(tp / max(1, k), 4),
        "recall": round(tp / max(1, tp + fn), 4),
        "lift": round((tp / max(1, k)) / max(1e-9, prev), 2),
        "yield_loss_captured_pct": round(captured_yl_pct, 2),
        "total_cost": round(float(total_cost), 1),
        "visit_none_cost": round(float(visit_none), 1),
        "visit_all_cost": round(float(visit_all), 1),
        "random_cost": round(float(rand_cost), 1),
        "cost_saved_vs_none": round(float(visit_none - total_cost), 1),
        "cost_saved_vs_random": round(float(rand_cost - total_cost), 1),
        "cutoff_prob": round(cutoff_p, 4),
        "bayes_optimal_prob": round(bayes_p, 4),
    }


def simulate_weather_shock(
    elig_df: pd.DataFrame,
    model_bundle: Dict[str, Any],
    delta_temp_c: float,
    delta_moisture_pct: float,
    delta_rain_pct: float,
    delta_canopy: float,
    cap_pct: float,
    cost_fn: float,
    cost_fp_add: float,
    cost_insp: float,
    sample_n: int = 20000,
    farm_filter: str = "ALL",
    crop_filter: str = "ALL",
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Live Weather Shock Stress-Test powered by the trained LightGBM + Isotonic Calibrator
    + Conditional Yield-Loss Regressor.
    """
    sub = elig_df
    if farm_filter != "ALL":
        sub = sub[sub["farm_id"] == farm_filter]
    if crop_filter != "ALL":
        sub = sub[sub["crop_type"] == crop_filter]
    if len(sub) > sample_n:
        sub = sub.sample(n=sample_n, random_state=42).copy()
    else:
        sub = sub.copy()

    feat_cols = model_bundle["feature_cols"]
    clf = model_bundle["classifier"]
    cal = model_bundle["calibrator"]
    cond_reg = model_bundle["cond_yield_regressor"]

    # Baseline predictions via the exact same model bundle for apples-to-apples delta
    X_base = sub[feat_cols].copy()
    p_base = cal.predict(clf.predict_proba(X_base)[:, 1])
    yl_base = np.clip(p_base * np.clip(cond_reg.predict(X_base), 0.0, 35.0), 0.0, 35.0)

    # Apply physically consistent weather & drought shock to input features
    X_shock = X_base.copy()
    new_sm = np.clip(X_shock["soil_moisture_pct"] + delta_moisture_pct, 2.0, 60.0)
    new_temp = np.clip(X_shock["air_temperature_c"] + delta_temp_c, 5.0, 50.0)
    rain_mult = max(0.0, 1.0 + delta_rain_pct / 100.0)
    new_rain = np.clip(X_shock["rainfall_mm"] * rain_mult, 0.0, 80.0)
    new_ci = np.clip(X_shock["canopy_index"] + delta_canopy, 0.12, 1.0)

    X_shock["soil_moisture_pct"] = new_sm
    X_shock["air_temperature_c"] = new_temp
    X_shock["rainfall_mm"] = new_rain
    X_shock["canopy_index"] = new_ci

    # Propagate shock cleanly to derived instantaneous & rolling proxies
    X_shock["soil_moisture_deficit"] = np.maximum(0.0, 32.0 - new_sm)
    X_shock["severe_dry_soil_flag"] = (new_sm < 22.0).astype(float)
    X_shock["temp_stress_index"] = np.maximum(0.0, new_temp - 30.0)
    X_shock["cold_stress_index"] = np.maximum(0.0, 18.0 - new_temp)
    X_shock["heat_drought_index"] = new_temp / (new_sm + 5.0)
    X_shock["evap_demand_proxy"] = new_temp * (1.0 - np.clip(new_sm, 0.0, 60.0) / 60.0) - 0.3 * new_rain
    X_shock["canopy_moisture_product"] = new_ci * new_sm
    X_shock["canopy_moisture_ratio"] = new_ci / (new_sm + 5.0)
    X_shock["canopy_deficit"] = np.maximum(0.0, 0.70 - new_ci)

    # Propagate multi-day shock into rolling averages and deltas
    for c_m in ["moisture_3d_mean", "moisture_7d_mean", "moisture_7d_min"]:
        if c_m in X_shock.columns:
            X_shock[c_m] = np.clip(X_shock[c_m] + 0.75 * delta_moisture_pct, 2.0, 60.0)
    for c_t in ["temp_3d_mean", "temp_7d_mean"]:
        if c_t in X_shock.columns:
            X_shock[c_t] = np.clip(X_shock[c_t] + 0.75 * delta_temp_c, 5.0, 50.0)
    for c_ci in ["canopy_3d_mean", "canopy_7d_mean", "canopy_7d_min"]:
        if c_ci in X_shock.columns:
            X_shock[c_ci] = np.clip(X_shock[c_ci] + 0.70 * delta_canopy, 0.12, 1.0)
    if "canopy_drop_from_peak" in X_shock.columns:
        X_shock["canopy_drop_from_peak"] = np.maximum(0.0, X_shock["canopy_drop_from_peak"] - delta_canopy)
    if "rain_3d_sum" in X_shock.columns:
        X_shock["rain_3d_sum"] = X_shock["rain_3d_sum"] * rain_mult
    if "rain_7d_sum" in X_shock.columns:
        X_shock["rain_7d_sum"] = X_shock["rain_7d_sum"] * rain_mult
    if "patch_to_canopy_ratio" in X_shock.columns:
        X_shock["patch_to_canopy_ratio"] = X_shock["patch_mean_last_known"] / (new_ci + 0.1)

    p_shock = cal.predict(clf.predict_proba(X_shock)[:, 1])
    yl_shock = np.clip(p_shock * np.clip(cond_reg.predict(X_shock), 0.0, 35.0), 0.0, 35.0)

    k = max(1, int(round(len(sub) * cap_pct)))
    base_top = np.zeros(len(sub), dtype=bool)
    base_top[np.argsort(-p_base)[:k]] = True
    shock_top = np.zeros(len(sub), dtype=bool)
    shock_top[np.argsort(-p_shock)[:k]] = True

    c_fp = cost_fp_add + cost_insp
    # Expected cost under baseline vs shocked stress rates (scaled to full 420,000 eligible universe)
    scale = len(elig_df) / max(1, len(sub))
    exp_cost_base = float(np.sum(np.where(base_top, cost_insp * p_base + c_fp * (1 - p_base), cost_fn * p_base))) * scale
    exp_cost_shock = float(np.sum(np.where(shock_top, cost_insp * p_shock + c_fp * (1 - p_shock), cost_fn * p_shock))) * scale

    res_df = sub[["record_id", "plot_id", "farm_id", "crop_type", "observed_date", "soil_moisture_pct", "canopy_index"]].copy()
    res_df["base_prob"] = np.round(p_base, 4)
    res_df["shock_prob"] = np.round(p_shock, 4)
    res_df["prob_delta"] = np.round(p_shock - p_base, 4)
    res_df["base_yield_loss"] = np.round(yl_base, 2)
    res_df["shock_yield_loss"] = np.round(yl_shock, 2)
    res_df["newly_entered_queue"] = (~base_top) & shock_top

    summary = {
        "sample_size": len(sub),
        "scale_factor": round(scale, 2),
        "mean_prob_base": round(float(p_base.mean()), 4),
        "mean_prob_shock": round(float(p_shock.mean()), 4),
        "prob_delta_pp": round(100.0 * float(p_shock.mean() - p_base.mean()), 2),
        "mean_yield_loss_base": round(float(yl_base.mean()), 2),
        "mean_yield_loss_shock": round(float(yl_shock.mean()), 2),
        "high_risk_gt50_base_pct": round(100.0 * float((p_base >= 0.50).mean()), 2),
        "high_risk_gt50_shock_pct": round(100.0 * float((p_shock >= 0.50).mean()), 2),
        "queue_churn_pct": round(100.0 * float(res_df["newly_entered_queue"].sum()) / max(1, k), 2),
        "scaled_expected_cost_base": round(exp_cost_base, 0),
        "scaled_expected_cost_shock": round(exp_cost_shock, 0),
        "scaled_cost_increase": round(exp_cost_shock - exp_cost_base, 0),
    }
    return summary, res_df


def generate_daily_farm_report(
    elig_df: pd.DataFrame,
    queue_df: pd.DataFrame,
    failure_df: pd.DataFrame,
    farm_id: str,
    report_date: str,
    biz_ctx: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Tuple[str, str, pd.DataFrame]:
    """Generate automated executive Daily Farm Report (Markdown + styled HTML + priority table)."""
    farm_name = biz_ctx.get("farms", {}).get(farm_id, farm_id)
    day_elig = elig_df[(elig_df["farm_id"] == farm_id) & (elig_df["observed_date"] == report_date)].copy()
    day_queue = queue_df[(queue_df["farm_id"] == farm_id) & (queue_df["observed_date"] == report_date)].copy()
    day_fail = failure_df[failure_df["farm_id"] == farm_id].copy()

    n_obs = len(day_elig)
    n_queued = len(day_queue)
    n_critical = int((day_queue["risk_tier"] == "CRITICAL").sum()) if n_queued > 0 else 0
    n_uncertain = int(day_queue["is_uncertain_state"].sum()) if n_queued > 0 else 0
    mean_prob = float(day_elig["stress_prob_7d"].mean()) if n_obs > 0 else 0.0
    mean_yl = float(day_elig["pred_yield_loss_pct"].mean()) if n_obs > 0 else 0.0
    mean_sm = float(day_elig["soil_moisture_pct"].mean()) if n_obs > 0 else 0.0
    mean_temp = float(day_elig["air_temperature_c"].mean()) if n_obs > 0 else 0.0
    mean_ci = float(day_elig["canopy_index"].mean()) if n_obs > 0 else 0.0
    exp_saved_total = float(day_queue["expected_cost_saved"].sum()) if n_queued > 0 else 0.0

    crop_summary = (
        day_elig.groupby("crop_type")
        .agg(
            observations=("record_id", "size"),
            queued=("selected_for_review", "sum"),
            avg_stress_prob=("stress_prob_7d", "mean"),
            avg_pred_yield_loss=("pred_yield_loss_pct", "mean"),
            avg_moisture=("soil_moisture_pct", "mean"),
        )
        .reset_index()
        if n_obs > 0
        else pd.DataFrame()
    )

    top_plots = (
        day_queue.sort_values("queue_rank")
        .head(15)[
            [
                "queue_rank",
                "plot_id",
                "crop_type",
                "stress_prob_7d",
                "pred_yield_loss_pct",
                "expected_cost_saved",
                "soil_moisture_pct",
                "canopy_index",
                "evidence_confidence",
                "evidence_summary",
            ]
        ]
        if n_queued > 0
        else pd.DataFrame()
    )

    md_lines = [
        f"# Automated Daily Farm Risk Briefing — {farm_id} ({farm_name})",
        f"**Observation Date:** `{report_date}` | **Forecast Horizon:** Next 7 Days | **Cost Policy:** FN={cfg['cost_matrix']['missed_stress']} / FP={cfg['cost_matrix']['unnecessary_visit'] + cfg['cost_matrix']['inspection']} / Visit={cfg['cost_matrix']['inspection']}",
        "",
        "> **Epistemic Guardrail Notice:** This automated report summarizes simulated sensor, sequential, and synthetic image-patch evidence for field-team triage only. It does **not** establish real agronomic efficacy, diagnose crop disease, or prescribe chemical/irrigation treatments.",
        "",
        "## 1. Executive Farm Snapshot",
        f"- **Eligible Plot Observations Today:** `{n_obs:,}`",
        f"- **Selected for Field Review (Capacity Queue):** `{n_queued:,}` ({(100.0 * n_queued / max(1, n_obs)):.1f}% of today's farm observations)",
        f"- **Critical-Tier Priority Plots:** `{n_critical:,}`",
        f"- **Queued Plots with Uncertain / Weak Evidence:** `{n_uncertain:,}` (require explicit local verification)",
        f"- **Mean 7-Day Stress Probability:** `{100.0 * mean_prob:.1f}%` | **Mean Expected Yield Loss:** `{mean_yl:.2f}%`",
        f"- **Mean Telemetry Conditions:** Soil Moisture `{mean_sm:.1f}%` | Air Temp `{mean_temp:.1f}°C` | Canopy Index `{mean_ci:.3f}`",
        f"- **Expected Net Cost Units Saved by Today's Farm Visits:** `{exp_saved_total:,.1f} units`",
        "",
        "## 2. Risk Breakdown by Crop",
    ]
    if len(crop_summary) > 0:
        md_lines.append("| Crop | Eligible Obs | Queued | Avg 7d Stress Risk | Avg Exp. Yield Loss | Avg Moisture |")
        md_lines.append("|---|---:|---:|---:|---:|---:|")
        for _, r in crop_summary.iterrows():
            md_lines.append(
                f"| {r['crop_type'].title()} | {int(r['observations']):,} | {int(r['queued']):,} | "
                f"{100*r['avg_stress_prob']:.1f}% | {r['avg_pred_yield_loss']:.2f}% | {r['avg_moisture']:.1f}% |"
            )
    else:
        md_lines.append("_No eligible observations recorded for this farm on the selected date._")

    md_lines.extend(["", "## 3. Top Priority Field Dispatch Queue (Up to 15 Plots)"])
    if len(top_plots) > 0:
        md_lines.append("| Global Rank | Plot | Crop | 7d Risk | Exp. Yield Loss | Net Saved | Confidence | Evidence Signals |")
        md_lines.append("|---:|---|---|---:|---:|---:|---|---|")
        for _, r in top_plots.iterrows():
            md_lines.append(
                f"| #{int(r['queue_rank']):,} | `{r['plot_id']}` | {r['crop_type']} | "
                f"{100*r['stress_prob_7d']:.1f}% | {r['pred_yield_loss_pct']:.1f}% | "
                f"{r['expected_cost_saved']:.1f} | {r['evidence_confidence']} | {r['evidence_summary']} |"
            )
    else:
        md_lines.append("_No plots from this farm entered the global Top 15% queue on this date._")

    md_lines.extend(
        [
            "",
            "## 4. Data Integrity & Sensor Health Advisory",
            f"- Historical audit records flagged in `failure_cases.csv` for `{farm_id}`: `{len(day_fail):,}` across season (includes missed stress audits, uncertain queue items, and telemetry anomalies).",
            "- Field teams should verify soil moisture probe calibration on any plot flagged `[UNCERTAIN EVIDENCE]` before escalating.",
        ]
    )

    md_text = "\n".join(md_lines)
    html_text = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Daily Farm Report - {farm_id} ({report_date})</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 32px; color: #1b262c; line-height: 1.5; }}
h1 {{ color: #1b4332; border-bottom: 3px solid #2d6a4f; padding-bottom: 8px; }}
h2 {{ color: #2d6a4f; margin-top: 24px; }}
.banner {{ background: #fff8e6; border-left: 4px solid #d97706; padding: 12px 16px; border-radius: 4px; margin: 16px 0; }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0; }}
.kpi {{ background: #f0fdf4; border: 1px solid #bbf7d0; padding: 12px; border-radius: 8px; }}
.kpi-val {{ font-size: 22px; font-weight: 700; color: #14532d; }}
.kpi-lbl {{ font-size: 12px; color: #4b5563; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 10px; }}
th {{ background: #1b4332; color: white; padding: 8px; text-align: left; }}
td {{ border-bottom: 1px solid #e5e7eb; padding: 7px; }}
tr:nth-child(even) {{ background: #f9fafb; }}
</style></head><body>
<h1>Daily Farm Risk Briefing &mdash; {farm_id} ({farm_name})</h1>
<p><strong>Date:</strong> {report_date} | <strong>Horizon:</strong> Next 7 Days | <strong>Capacity Cap:</strong> 15% Global Queue</p>
<div class="banner"><strong>Epistemic Honesty Guardrail:</strong> Decision-support triage only (simulated dataset). Does not diagnose crop disease or recommend treatments.</div>
<div class="kpi-grid">
  <div class="kpi"><div class="kpi-val">{n_obs:,}</div><div class="kpi-lbl">Eligible Observations</div></div>
  <div class="kpi"><div class="kpi-val">{n_queued:,}</div><div class="kpi-lbl">Queued for Field Review</div></div>
  <div class="kpi"><div class="kpi-val">{100*mean_prob:.1f}%</div><div class="kpi-lbl">Mean 7-Day Stress Risk</div></div>
  <div class="kpi"><div class="kpi-val">{exp_saved_total:,.0f}</div><div class="kpi-lbl">Expected Net Cost Saved</div></div>
</div>
<h2>Top Priority Field Dispatch Plots</h2>
{top_plots.to_html(index=False) if len(top_plots) > 0 else '<p>No queued plots for this farm on this date.</p>'}
</body></html>"""
    return md_text, html_text, top_plots


def compute_similar_farms_and_plots(
    elig_df: pd.DataFrame,
    plot_groups_df: pd.DataFrame,
    target_farm: str,
    target_plot: str,
    top_n: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute standardized cosine similarity across farms (G01-G08) and individual plots."""
    # 1. Farm-level comparison matrix
    farm_agg = (
        elig_df.groupby("farm_id")
        .agg(
            eligible_obs=("record_id", "size"),
            queued_pct=("selected_for_review", lambda s: 100.0 * s.mean()),
            mean_moisture=("soil_moisture_pct", "mean"),
            mean_temp=("air_temperature_c", "mean"),
            mean_rain=("rainfall_mm", "mean"),
            mean_canopy=("canopy_index", "mean"),
            mean_patch=("patch_mean_last_known", "mean"),
            mean_stress_prob=("stress_prob_7d", "mean"),
            mean_yield_loss=("pred_yield_loss_pct", "mean"),
            uncertain_pct=("is_uncertain_state", lambda s: 100.0 * s.mean()),
        )
        .reset_index()
    )
    sim_cols = ["mean_moisture", "mean_temp", "mean_rain", "mean_canopy", "mean_patch", "mean_stress_prob", "mean_yield_loss"]
    M = farm_agg[sim_cols].to_numpy(dtype=float)
    M_std = (M - M.mean(axis=0)) / np.maximum(M.std(axis=0), 1e-9)
    norms = np.maximum(np.linalg.norm(M_std, axis=1, keepdims=True), 1e-9)
    M_unit = M_std / norms

    idx_f = farm_agg.index[farm_agg["farm_id"] == target_farm]
    if len(idx_f) > 0:
        sims = M_unit @ M_unit[idx_f[0]]
        farm_agg["similarity_to_target"] = np.round(sims, 4)
    else:
        farm_agg["similarity_to_target"] = np.nan
    farm_agg = farm_agg.sort_values("similarity_to_target", ascending=False).round(3)

    # 2. Plot-level nearest-neighbor similarity finder
    p_cols = [
        "mean_soil_moisture",
        "mean_air_temp",
        "mean_rainfall",
        "mean_canopy_index",
        "mean_patch_intensity",
        "mean_pred_stress_prob",
        "mean_pred_yield_loss_pct",
    ]
    pg = plot_groups_df.copy()
    P = pg[p_cols].fillna(pg[p_cols].median()).to_numpy(dtype=float)
    P_std = (P - P.mean(axis=0)) / np.maximum(P.std(axis=0), 1e-9)
    P_unit = P_std / np.maximum(np.linalg.norm(P_std, axis=1, keepdims=True), 1e-9)

    idx_p = pg.index[pg["plot_id"] == target_plot]
    if len(idx_p) > 0:
        p_sims = P_unit @ P_unit[idx_p[0]]
        pg["cosine_similarity"] = np.round(p_sims, 4)
        similar_plots = pg.sort_values("cosine_similarity", ascending=False).head(top_n + 1)[
            [
                "plot_id",
                "farm_id",
                "crop_type",
                "group_name",
                "cosine_similarity",
                "mean_soil_moisture",
                "mean_air_temp",
                "mean_canopy_index",
                "mean_pred_stress_prob",
                "mean_pred_yield_loss_pct",
                "is_stable_group",
            ]
        ].round(3)
    else:
        similar_plots = pd.DataFrame()

    return farm_agg, similar_plots


@st.cache_data(show_spinner=False)
def compute_seasonal_intelligence(elig_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute daily seasonal trajectories, growth-day risk curves by crop, and farm x week risk matrix."""
    daily = (
        elig_df.groupby("observed_date")
        .agg(
            observations=("record_id", "size"),
            queued=("selected_for_review", "sum"),
            mean_stress_prob=("stress_prob_7d", "mean"),
            observed_stress_rate=("stress_event_next_7d", "mean"),
            mean_pred_yield_loss=("pred_yield_loss_pct", "mean"),
            mean_moisture=("soil_moisture_pct", "mean"),
            mean_canopy=("canopy_index", "mean"),
            mean_temp=("air_temperature_c", "mean"),
        )
        .reset_index()
        .sort_values("observed_date")
    )

    gd_df = elig_df.copy()
    gd_df["growth_day_bin"] = (np.floor(gd_df["growth_day"] / 3.0) * 3).astype(int)
    growth_curve = (
        gd_df.groupby(["crop_type", "growth_day_bin"])
        .agg(
            observations=("record_id", "size"),
            mean_stress_prob=("stress_prob_7d", "mean"),
            observed_stress_rate=("stress_event_next_7d", "mean"),
            mean_pred_yield_loss=("pred_yield_loss_pct", "mean"),
            mean_canopy=("canopy_index", "mean"),
        )
        .reset_index()
    )

    wk_df = elig_df[["farm_id", "observed_date", "stress_prob_7d", "pred_yield_loss_pct", "selected_for_review"]].copy()
    wk_df["week"] = pd.to_datetime(wk_df["observed_date"]).dt.strftime("W%U (%b %d)")
    # Group cleanly by ISO week number
    dt_s = pd.to_datetime(wk_df["observed_date"])
    wk_df["iso_week"] = "2026-W" + dt_s.dt.isocalendar().week.astype(str).str.zfill(2)
    farm_week = (
        wk_df.groupby(["farm_id", "iso_week"])
        .agg(
            mean_stress_prob=("stress_prob_7d", "mean"),
            queue_rate_pct=("selected_for_review", lambda s: 100.0 * s.mean()),
            mean_yield_loss=("pred_yield_loss_pct", "mean"),
        )
        .reset_index()
    )
    return daily, growth_curve, farm_week


def build_early_warning_alerts(
    queue_df: pd.DataFrame,
    prob_thresh: float = 0.65,
    canopy_drop_thresh: float = 0.15,
    moisture_thresh: float = 20.0,
    dry_days_thresh: int = 3,
    farm_filter: str = "ALL",
    date_filter: str = "ALL",
) -> pd.DataFrame:
    """Multi-tier Early Warning Notification Engine over the priority queue."""
    df = queue_df
    if farm_filter != "ALL":
        df = df[df["farm_id"] == farm_filter]
    if date_filter != "ALL":
        df = df[df["observed_date"] == date_filter]

    cond_crit = df["stress_prob_7d"] >= prob_thresh
    cond_canopy = df["canopy_drop_from_peak"] >= canopy_drop_thresh
    cond_drought = (df["soil_moisture_pct"] <= moisture_thresh) & (df["consec_dry_days"] >= dry_days_thresh)
    cond_unc = df["is_uncertain_state"] == True

    mask_any = cond_crit | cond_canopy | cond_drought | cond_unc
    alerts = df.loc[mask_any].copy()

    alerts["alert_type"] = np.select(
        [cond_crit.loc[mask_any], cond_drought.loc[mask_any], cond_canopy.loc[mask_any], cond_unc.loc[mask_any]],
        [
            "CRITICAL_STRESS_SURGE",
            "COMPOUND_MOISTURE_DROUGHT",
            "RAPID_CANOPY_DECLINE",
            "UNCERTAIN_EVIDENCE_REVIEW",
        ],
        default="WATCH_ADVISORY",
    )
    alerts["alert_severity"] = np.select(
        [
            alerts["alert_type"] == "CRITICAL_STRESS_SURGE",
            alerts["alert_type"].isin(["COMPOUND_MOISTURE_DROUGHT", "RAPID_CANOPY_DECLINE"]),
        ],
        ["P1 - IMMEDIATE", "P2 - ELEVATED"],
        default="P3 - VERIFY EVIDENCE",
    )
    alerts["recommended_protocol"] = np.where(
        alerts["alert_type"] == "UNCERTAIN_EVIDENCE_REVIEW",
        "Inspect sensor/patch validity on-site; weak evidence precludes agronomic conclusions.",
        "Prioritize scout inspection within 48h to verify moisture/canopy status (non-prescriptive triage).",
    )
    cols = [
        "alert_severity",
        "alert_type",
        "queue_rank",
        "observed_date",
        "farm_id",
        "plot_id",
        "crop_type",
        "stress_prob_7d",
        "pred_yield_loss_pct",
        "soil_moisture_pct",
        "canopy_index",
        "canopy_drop_from_peak",
        "consec_dry_days",
        "evidence_confidence",
        "recommended_protocol",
    ]
    return alerts[cols].sort_values(["alert_severity", "queue_rank"]).head(500)
