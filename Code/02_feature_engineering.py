"""
UC04: Agricultural Crop Stress and Yield Risk
Step 02 - Causal Feature Engineering (Zero Data Leakage)

Engineers four distinct evidence modalities for explicit ablation testing:
  1. Numerical Instantaneous: moisture buckets, temperature stress, compound heat-drought index,
     evaporative demand proxy, crop & growth-stage encodings, same-day cross-sectional z-scores.
  2. Sequential Plot History (strictly causal <= t): rolling 3d/7d moisture, temperature, rainfall,
     canopy trends & slopes, deviation from expanding plot baseline, consecutive dry days,
     canopy drop from plot expanding peak.
  3. Synthetic Visual Image-Patch: cleaned patch mean/median (sentinel <=20 masked), patch skew,
     causal forward-fill of last valid plot patch, patch delta vs prior capture, days since patch,
     visual-to-canopy divergence ratio.
  4. Textual Field-Note Signals: prompt-injection-guarded keyword indicators (gracefully zeroed
     with explicit has_field_note=0 when structured CSV extract lacks free-text notes).

STRICT ZERO LEAKAGE GUARANTEE:
  - Future 7-day targets (stress_event_next_7d, yield_loss_pct_next_7d) are NEVER read during
    feature construction.
  - All rolling/expanding/ffill statistics are computed chronologically per plot_id using past
    and current observations ONLY.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "Support" / "config.json"


def load_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _compute_consecutive_dry_days(dry_flags: np.ndarray, plot_codes: np.ndarray) -> np.ndarray:
    """Fast vectorized causal count of consecutive dry days within each plot_id."""
    n = len(dry_flags)
    out = np.zeros(n, dtype=np.int16)
    streak = 0
    prev_plot = -1
    for i in range(n):
        p = plot_codes[i]
        if p != prev_plot:
            streak = 0
            prev_plot = p
        if dry_flags[i] == 1:
            streak += 1
        else:
            streak = 0
        out[i] = streak
    return out


def _extract_note_keywords(notes: pd.Series) -> pd.DataFrame:
    """Extract safe domain keyword counts from sanitized field notes."""
    s = notes.fillna("").astype(str).str.lower()
    has_note = (s.str.len() > 0).astype(np.int8)
    kw_groups = {
        "note_drought_kw": r"\b(dry|drought|parched|cracked|moisture|arid|dehydrat)\w*",
        "note_wilting_kw": r"\b(wilt|yellow|chlorosis|scorch|droop|browning|stress|stunt)\w*",
        "note_sensor_fault_kw": r"\b(sensor|fault|calibrat|offline|drift|missing|corrupt|erratic)\w*",
        "note_weather_kw": r"\b(heatwave|hot|storm|flood|hail|wind|rain|frost)\w*",
    }
    res = pd.DataFrame({"has_field_note": has_note, "note_char_len": s.str.len().astype(np.int16)}, index=notes.index)
    for col, pattern in kw_groups.items():
        if has_note.any():
            res[col] = s.str.count(pattern, flags=re.IGNORECASE).astype(np.int8)
        else:
            res[col] = np.int8(0)
    return res


def engineer_features() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    inter_dir = ROOT_DIR / cfg["paths"]["intermediate_dir"]

    df_all = pd.read_parquet(inter_dir / "ingested_500k.parquet")
    print(f"[02_features] Loaded ingested dataset: {df_all.shape}")

    # Sort chronologically within each plot so ALL sequential transforms are strictly causal.
    # For non-duplicate valid-timestamp records we build full plot timelines so even day-2 eligible
    # rows benefit from day-1 historical sensor context (zero future leakage!).
    df_all["_orig_idx"] = np.arange(len(df_all))

    # Work on non-duplicate, valid-timestamp records for clean causal time-series history
    valid_ts_mask = (~df_all["is_duplicate_delivery"]) & df_all["observed_at_clean"].notna()
    ts_df = df_all.loc[valid_ts_mask].sort_values(["plot_id", "observed_at_clean", "record_id"]).copy()

    # -------------------------------------------------------------------------
    # MODALITY 1: NUMERICAL INSTANTANEOUS FEATURES
    # -------------------------------------------------------------------------
    sm = ts_df["soil_moisture_pct"]
    temp = ts_df["air_temperature_c"]
    rain = ts_df["rainfall_mm"]
    canopy = ts_df["canopy_index"]
    gday = ts_df["growth_day_clean"]

    # Moisture buckets (ordinal 0..4)
    ts_df["moisture_bucket"] = pd.cut(
        sm,
        bins=[-np.inf, 18.0, 25.0, 33.0, 40.0, np.inf],
        labels=[0, 1, 2, 3, 4],
    ).astype("float32")
    ts_df["soil_moisture_deficit"] = np.maximum(0.0, 32.0 - sm).astype("float32")
    ts_df["severe_dry_soil_flag"] = (sm < 22.0).astype("int8")

    # Temperature & compound heat-drought stress
    ts_df["temp_stress_index"] = np.maximum(0.0, temp - 30.0).astype("float32")
    ts_df["cold_stress_index"] = np.maximum(0.0, 18.0 - temp).astype("float32")
    ts_df["heat_drought_index"] = (temp / (sm + 5.0)).astype("float32")
    ts_df["evap_demand_proxy"] = (temp * (1.0 - np.clip(sm, 0.0, 60.0) / 60.0) - 0.3 * rain.fillna(0.0)).astype("float32")
    ts_df["canopy_moisture_product"] = (canopy * sm).astype("float32")
    ts_df["canopy_moisture_ratio"] = (canopy / (sm + 5.0)).astype("float32")
    ts_df["canopy_deficit"] = np.maximum(0.0, 0.70 - canopy).astype("float32")

    # Growth stage encoding & calendar position
    ts_df["growth_stage_code"] = pd.cut(
        gday,
        bins=[-np.inf, 35.0, 50.0, 65.0, np.inf],
        labels=[0, 1, 2, 3],
    ).astype("float32")
    season_start = pd.Timestamp(cfg["ingestion"]["decision_window_start"])
    ts_df["day_of_season"] = ((ts_df["observed_at_clean"] - season_start).dt.total_seconds() / 86400.0).astype("float32")

    # One-hot crop & farm codes (numerical representation)
    for crop in cfg["ingestion"]["valid_crops"]:
        ts_df[f"crop_is_{crop}"] = (ts_df["crop_type"] == crop).astype("int8")

    farm_map = {f: i for i, f in enumerate(cfg["ingestion"]["valid_farms"])}
    ts_df["farm_code"] = ts_df["farm_id"].map(farm_map).fillna(-1).astype("int8")

    # Cross-sectional same-day peer comparison (strictly same timestamp t -> zero future leakage)
    day_key = ts_df["observed_at_clean"].dt.floor("D")
    same_day_crop_sm = ts_df.groupby([day_key, "crop_type"])["soil_moisture_pct"].transform("mean")
    same_day_crop_ci = ts_df.groupby([day_key, "crop_type"])["canopy_index"].transform("mean")
    same_day_farm_temp = ts_df.groupby([day_key, "reconciled_farm_id"])["air_temperature_c"].transform("mean")

    ts_df["moisture_vs_peer_day"] = (sm - same_day_crop_sm).astype("float32")
    ts_df["canopy_vs_peer_day"] = (canopy - same_day_crop_ci).astype("float32")
    ts_df["temp_vs_farm_day"] = (temp - same_day_farm_temp).astype("float32")

    # -------------------------------------------------------------------------
    # MODALITY 2: CAUSAL SEQUENTIAL PLOT HISTORY FEATURES (strictly <= t)
    # -------------------------------------------------------------------------
    grp = ts_df.groupby("plot_id", sort=False)

    ts_df["plot_obs_count_so_far"] = (grp.cumcount() + 1).astype("int16")

    # Rolling 3d and 7d causal windows (Cythonized groupby.rolling/expanding -> ~100x faster than Python lambda!)
    for col, prefix in [
        ("soil_moisture_pct", "moisture"),
        ("canopy_index", "canopy"),
        ("air_temperature_c", "temp"),
        ("rainfall_mm", "rain"),
    ]:
        r3 = grp[col].rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32)
        r7 = grp[col].rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
        exp_mean = grp[col].expanding(min_periods=1).mean().to_numpy(dtype=np.float32)
        vals = ts_df[col].to_numpy(dtype=np.float32)
        ts_df[f"{prefix}_3d_mean"] = r3
        ts_df[f"{prefix}_7d_mean"] = r7
        ts_df[f"{prefix}_vs_plot_baseline"] = vals - exp_mean
        ts_df[f"{prefix}_3d_delta"] = vals - r3
        ts_df[f"{prefix}_1d_diff"] = grp[col].diff(1).fillna(0.0).to_numpy(dtype=np.float32)

    # Rain accumulations & consecutive dry days
    ts_df["rain_3d_sum"] = grp["rainfall_mm"].rolling(3, min_periods=1).sum().to_numpy(dtype=np.float32)
    ts_df["rain_7d_sum"] = grp["rainfall_mm"].rolling(7, min_periods=1).sum().to_numpy(dtype=np.float32)
    ts_df["moisture_7d_std"] = grp["soil_moisture_pct"].rolling(7, min_periods=2).std().fillna(0.0).to_numpy(dtype=np.float32)
    ts_df["canopy_7d_std"] = grp["canopy_index"].rolling(7, min_periods=2).std().fillna(0.0).to_numpy(dtype=np.float32)

    # Canopy trajectory: drop from causal expanding peak & 5-day slope
    canopy_exp_max = grp["canopy_index"].expanding(min_periods=1).max().to_numpy(dtype=np.float32)
    ts_df["canopy_drop_from_peak"] = canopy_exp_max - ts_df["canopy_index"].to_numpy(dtype=np.float32)
    ts_df["canopy_5d_diff"] = grp["canopy_index"].diff(5).fillna(ts_df["canopy_3d_delta"]).to_numpy(dtype=np.float32)
    ts_df["moisture_5d_diff"] = grp["soil_moisture_pct"].diff(5).fillna(ts_df["moisture_3d_delta"]).to_numpy(dtype=np.float32)
    ts_df["canopy_7d_min"] = grp["canopy_index"].rolling(7, min_periods=1).min().to_numpy(dtype=np.float32)
    ts_df["moisture_7d_min"] = grp["soil_moisture_pct"].rolling(7, min_periods=1).min().to_numpy(dtype=np.float32)

    # Causal consecutive dry days (< 2mm rain)
    dry_flags = (ts_df["rainfall_mm"].fillna(0.0) < 2.0).astype(np.int8).to_numpy()
    plot_codes = pd.Categorical(ts_df["plot_id"]).codes
    ts_df["consec_dry_days"] = _compute_consecutive_dry_days(dry_flags, plot_codes)

    # -------------------------------------------------------------------------
    # MODALITY 3: SYNTHETIC VISUAL IMAGE-PATCH FEATURES (Causal Carry-Forward)
    # -------------------------------------------------------------------------
    ts_df["has_patch_today"] = ts_df["canopy_patch_mean_clean"].notna().astype("int8")
    ts_df["patch_skew_today"] = (ts_df["canopy_patch_mean_clean"] - ts_df["canopy_patch_median_clean"]).astype("float32")

    # Causal forward-fill of last valid patch within each plot_id (zero future leakage!)
    ts_df["patch_mean_last_known"] = grp["canopy_patch_mean_clean"].ffill().astype("float32")
    ts_df["patch_median_last_known"] = grp["canopy_patch_median_clean"].ffill().astype("float32")
    ts_df["patch_skew_last_known"] = (ts_df["patch_mean_last_known"] - ts_df["patch_median_last_known"]).astype("float32")
    ts_df["has_any_past_patch"] = ts_df["patch_mean_last_known"].notna().astype("int8")

    # Days since last valid patch capture (causal)
    patch_day = ts_df["day_of_season"].where(ts_df["has_patch_today"] == 1, np.nan)
    last_patch_day = patch_day.groupby(ts_df["plot_id"], sort=False).ffill()
    ts_df["days_since_valid_patch"] = (ts_df["day_of_season"] - last_patch_day).fillna(99.0).astype("float32")

    # Causal delta between current valid patch and previous valid patch of same plot
    prev_patch_mean = grp["patch_mean_last_known"].shift(1)
    # Track expanding mean of valid patches per plot (Cythonized!)
    ts_df["patch_plot_expanding_mean"] = grp["canopy_patch_mean_clean"].expanding(min_periods=1).mean().to_numpy(dtype=np.float32)
    ts_df["patch_vs_plot_baseline"] = (ts_df["patch_mean_last_known"] - ts_df["patch_plot_expanding_mean"]).fillna(0.0).astype("float32")
    ts_df["patch_step_change"] = (ts_df["patch_mean_last_known"] - prev_patch_mean).fillna(0.0).astype("float32")
    ts_df["patch_to_canopy_ratio"] = (ts_df["patch_mean_last_known"] / (canopy + 0.1)).astype("float32")

    # -------------------------------------------------------------------------
    # MODALITY 4: TEXTUAL FIELD-NOTE SIGNALS (Sanitized)
    # -------------------------------------------------------------------------
    note_feats = _extract_note_keywords(ts_df["field_notes_sanitized"])
    for c in note_feats.columns:
        ts_df[c] = note_feats[c]

    # -------------------------------------------------------------------------
    # EVIDENCE COMPLETENESS SCORE (Decision-Time Epistemic Confidence)
    # -------------------------------------------------------------------------
    sensor_score = 1.0 - (ts_df["missing_sensor_count"] / 4.0)
    history_score = np.clip(ts_df["plot_obs_count_so_far"] / 5.0, 0.2, 1.0)
    patch_score = np.where(
        ts_df["days_since_valid_patch"] == 0,
        1.0,
        np.where(ts_df["days_since_valid_patch"] <= 5, 0.85, np.where(ts_df["days_since_valid_patch"] <= 15, 0.65, 0.45)),
    )
    ts_df["evidence_completeness_score"] = np.round(
        0.50 * sensor_score + 0.25 * history_score + 0.25 * patch_score, 4
    ).astype("float32")

    # Feature group registry for Step 03 ablation analysis
    feature_groups: Dict[str, List[str]] = {
        "numerical": [
            "soil_moisture_pct",
            "air_temperature_c",
            "rainfall_mm",
            "canopy_index",
            "growth_day_clean",
            "moisture_bucket",
            "soil_moisture_deficit",
            "severe_dry_soil_flag",
            "temp_stress_index",
            "cold_stress_index",
            "heat_drought_index",
            "evap_demand_proxy",
            "canopy_moisture_product",
            "canopy_moisture_ratio",
            "canopy_deficit",
            "growth_stage_code",
            "day_of_season",
            "crop_is_maize",
            "crop_is_wheat",
            "crop_is_soybean",
            "farm_code",
            "moisture_vs_peer_day",
            "canopy_vs_peer_day",
            "temp_vs_farm_day",
        ],
        "sequential": [
            "plot_obs_count_so_far",
            "moisture_3d_mean",
            "moisture_7d_mean",
            "moisture_vs_plot_baseline",
            "moisture_3d_delta",
            "moisture_1d_diff",
            "moisture_5d_diff",
            "moisture_7d_std",
            "moisture_7d_min",
            "canopy_3d_mean",
            "canopy_7d_mean",
            "canopy_vs_plot_baseline",
            "canopy_3d_delta",
            "canopy_1d_diff",
            "canopy_5d_diff",
            "canopy_7d_std",
            "canopy_7d_min",
            "canopy_drop_from_peak",
            "temp_3d_mean",
            "temp_7d_mean",
            "temp_vs_plot_baseline",
            "temp_3d_delta",
            "temp_1d_diff",
            "rain_3d_mean",
            "rain_7d_mean",
            "rain_3d_sum",
            "rain_7d_sum",
            "consec_dry_days",
        ],
        "visual": [
            "has_patch_today",
            "has_any_past_patch",
            "days_since_valid_patch",
            "patch_mean_last_known",
            "patch_median_last_known",
            "patch_skew_last_known",
            "patch_plot_expanding_mean",
            "patch_vs_plot_baseline",
            "patch_step_change",
            "patch_to_canopy_ratio",
        ],
        "textual": [
            "has_field_note",
            "note_char_len",
            "note_drought_kw",
            "note_wilting_kw",
            "note_sensor_fault_kw",
            "note_weather_kw",
        ],
    }

    # Filter exact 420,000 eligible rows for modeling & ranking
    elig_df = ts_df.loc[ts_df["eligible"]].sort_values(["observed_at_clean", "record_id"]).reset_index(drop=True)
    assert len(elig_df) == cfg["volume_and_capacity"]["eligible_observations"], (
        f"Expected {cfg['volume_and_capacity']['eligible_observations']} eligible rows, got {len(elig_df)}"
    )

    elig_df.to_parquet(inter_dir / "features_eligible_420k.parquet", index=False)
    with open(inter_dir / "feature_groups.json", "w", encoding="utf-8") as f:
        json.dump(feature_groups, f, indent=2)

    elapsed = time.perf_counter() - t0
    all_feats = sum(len(v) for v in feature_groups.values())
    print(
        f"[02_features] DONE in {elapsed:.2f}s | Eligible shape={elig_df.shape} | "
        f"Engineered {all_feats} causal features across 4 modalities | "
        f"Patch coverage boosted from {100*elig_df['has_patch_today'].mean():.1f}% (today) "
        f"to {100*elig_df['has_any_past_patch'].mean():.1f}% (causal carry-forward)!"
    )


if __name__ == "__main__":
    engineer_features()
