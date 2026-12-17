"""
UC04: Agricultural Crop Stress and Yield Risk — Production Decision Support Dashboard
Launch with: streamlit run Dashboard/app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    build_early_warning_alerts,
    compute_cost_simulation,
    compute_seasonal_intelligence,
    compute_similar_farms_and_plots,
    generate_daily_farm_report,
    load_business_context,
    load_config,
    load_eligible_data,
    load_failure_cases,
    load_metrics,
    load_model_bundle,
    load_plot_groups,
    load_quality_summary,
    load_queue_data,
    simulate_weather_shock,
)


st.set_page_config(
    page_title="Plant Field — UC04 Crop Stress & Yield Risk Decision Support",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Agritech Executive Styling
st.markdown(
    """
    <style>
    header[data-testid="stHeader"] {
        background: transparent !important;
    }
    [data-testid="stMainBlockContainer"],
    .block-container {
        padding-top: 4.5rem !important;
    }
    .project-brand-bar {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-top: 0;
        margin-bottom: 1rem;
        padding: 0.5rem 0 0.75rem 0;
        border-bottom: 2px solid #d8f3dc;
        overflow: visible !important;
    }
    .project-brand-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 40px;
        height: 40px;
        border-radius: 10px;
        background: linear-gradient(135deg, #1b4332 0%, #40916c 100%);
        flex-shrink: 0;
    }
    .project-brand-name {
        font-size: 2rem;
        font-weight: 800;
        color: #1b4332;
        letter-spacing: -0.02em;
        line-height: 1.4;
        margin: 0;
        padding: 0;
    }
    .project-brand-badge {
        background: #d8f3dc;
        color: #1b4332;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .hero-banner {
        background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 65%, #40916c 100%);
        color: white;
        padding: 1.25rem 1.6rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .hero-title { font-size: 1.65rem; font-weight: 700; margin: 0; }
    .hero-sub { font-size: 0.92rem; opacity: 0.92; margin-top: 0.3rem; }
    .epistemic-box {
        background-color: #fffbeb;
        border-left: 5px solid #d97706;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        color: #78350f;
        font-size: 0.88rem;
        margin-bottom: 1rem;
    }
    .uncertain-pill {
        display: inline-block;
        background: #fef3c7;
        color: #92400e;
        border: 1px solid #f59e0b;
        padding: 2px 10px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.82rem;
    }
    .confident-pill {
        display: inline-block;
        background: #dcfce7;
        color: #166534;
        border: 1px solid #22c55e;
        padding: 2px 10px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.82rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def main() -> None:
    cfg = load_config()
    biz_ctx = load_business_context()
    metrics = load_metrics()
    quality_df = load_quality_summary()
    plot_groups_df = load_plot_groups()
    failure_df = load_failure_cases()
    elig_df = load_eligible_data()
    queue_df = load_queue_data()

    # Top Project Brand Header
    st.markdown(
        """
        <div class="project-brand-bar">
            <span class="project-brand-icon" aria-hidden="true">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M7 20h10"/>
                    <path d="M12 20v-9"/>
                    <path d="M12 11c0-4.5 3.5-7 8-7 0 4.5-2.5 8-8 8"/>
                    <path d="M12 13c0-3.5-3-6-7-6 0 3.5 2 6.5 7 6.5"/>
                </svg>
            </span>
            <span class="project-brand-name">Plant Field</span>
            <span class="project-brand-badge">Agri-Risk Intelligence</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Hero Header
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🌾 UC04: Agricultural Crop Stress &amp; Yield Risk Decision Support</div>
            <div class="hero-sub">
                7-Day Emerging Stress Risk • Expected Yield-Loss % • Interpretable Plot Groups • Strict 15% Capacity Queue (63,000 / 420,000) • 60/4/1 Cost Matrix
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="epistemic-box">
            <strong>Epistemic Honesty Guardrail:</strong> All telemetry, synthetic canopy image patches, and 7-day outcomes are
            simulated and deliberately unclean. Rankings prioritize <em>field-team inspection triage only</em> — this product
            <strong>does not</strong> diagnose crop diseases, establish agronomic efficacy, or prescribe treatments. Records resting on
            weak or conflicting evidence are visibly flagged as <strong>Uncertain / Weak Evidence</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Navigation & Global Cost Policy Display
    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select Intelligence Module",
            [
                "1. Executive Overview & Priority Queue",
                "2. Automated Daily Farm Report",
                "3. Weather Shock Simulator",
                "4. Seasonal Risk Intelligence",
                "5. Similar Farm & Plot Comparison",
                "6. Early Warning Notifications",
                "7. Model Evidence & Failure Audit",
            ],
            index=0,
        )
        st.divider()
        st.subheader("Governance & Cost Matrix")
        cm = cfg["cost_matrix"]
        st.caption(
            f"- **Missed Stress (FN):** `{cm['missed_stress']} units`\n"
            f"- **Unnecessary Visit (FP add):** `{cm['unnecessary_visit']} units`\n"
            f"- **Base Inspection Cost:** `{cm['inspection']} unit`\n"
            f"- **Total:** `FN=60 | FP=5 | TP=1 | TN=0`\n"
            f"- **Capacity Cap:** `15.0%` (`63,000 / 420,000`)"
        )
        st.divider()
        st.info(
            f"**Release Status:** `{metrics['failure_audit']['release_recommendation']}`\n\n"
            f"Unseen-Plot OOF ROC-AUC: **{metrics['oof_full_summary']['roc_auc']:.4f}**\n\n"
            f"Prompt-Injection Guard: **{'PASSED (3/3 blocked)' if metrics['failure_audit']['prompt_injection_stress_test']['all_passed'] else 'CHECK'}**"
        )

    qa = metrics["queue_and_cost_audit"]
    oof = metrics["oof_full_summary"]

    # =========================================================================
    # MODULE 1: EXECUTIVE OVERVIEW & PRIORITY QUEUE
    # =========================================================================
    if page.startswith("1."):
        st.subheader("Executive Decision Funnel & Capacity Compliance")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Delivered Objects", "500,000", "100% audited")
        c2.metric("Eligible Observations", f"{qa['eligible_observations']:,}", "84.0% decision view")
        c3.metric("Outside Decision View", "80,000", "Explicitly reconciled")
        c4.metric("Field Review Queue", f"{qa['queue_capacity_count']:,}", f"{qa['queue_capacity_pct']:.1f}% cap compliant")
        c5.metric(
            "Cost Saved vs Random 15%",
            f"{qa['cost_saved_vs_random']:,.0f}",
            f"-{qa['cost_reduction_pct_vs_random']:.1f}% total cost",
        )

        col_l, col_r = st.columns([1.2, 1.0])
        with col_l:
            st.markdown("#### Cost-Matrix What-If & Capacity Simulator (60/4/1)")
            sc1, sc2, sc3, sc4 = st.columns(4)
            sim_cap = sc1.slider("Capacity Cap (%)", 5, 40, 15, 1) / 100.0
            sim_fn = sc2.number_input("Missed Stress (FN)", 10, 200, int(cm["missed_stress"]), 5)
            sim_fp_add = sc3.number_input("Unnecessary Visit (+FP)", 1, 30, int(cm["unnecessary_visit"]), 1)
            sim_insp = sc4.number_input("Inspection Cost", 1, 10, int(cm["inspection"]), 1)

            sim_res = compute_cost_simulation(elig_df, sim_cap, sim_fn, sim_fp_add, sim_insp)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Precision @ Cap", f"{100*sim_res['precision']:.1f}%", f"{sim_res['lift']:.2f}x lift")
            m2.metric("Recall @ Cap", f"{100*sim_res['recall']:.1f}%", f"TP={sim_res['tp']:,}")
            m3.metric("Yield Loss Captured", f"{sim_res['yield_loss_captured_pct']:.1f}%", f"Cutoff P={sim_res['cutoff_prob']:.3f}")
            m4.metric("Total Realized Cost", f"{sim_res['total_cost']:,.0f}", f"Saved {sim_res['cost_saved_vs_none']:,.0f} vs None")

            cost_comp = pd.DataFrame(
                {
                    "Strategy": ["Visit None (Do Nothing)", "Random Queue (Same Cap)", "ML Ranked Queue (Ours)", "Visit All (Unconstrained)"],
                    "Total Cost (Units)": [
                        sim_res["visit_none_cost"],
                        sim_res["random_cost"],
                        sim_res["total_cost"],
                        sim_res["visit_all_cost"],
                    ],
                }
            )
            fig_cost = px.bar(
                cost_comp,
                x="Strategy",
                y="Total Cost (Units)",
                color="Strategy",
                color_discrete_sequence=["#dc2626", "#f59e0b", "#15803d", "#64748b"],
                text_auto=",.0f",
                title=f"Total Decision Cost Comparison at {sim_res['capacity_pct']:.0f}% Field Capacity",
            )
            fig_cost.update_layout(showlegend=False, height=340, margin=dict(t=45, b=20))
            st.plotly_chart(fig_cost, use_container_width=True)

        with col_r:
            st.markdown("#### Queue Allocation & Uncertain-State Exposure by Farm")
            farm_alloc = pd.DataFrame(qa["farm_allocation"])
            fig_farm = px.bar(
                farm_alloc,
                x="farm_id",
                y=["selected_obs", "uncertain_obs"],
                barmode="group",
                labels={"value": "Observations", "farm_id": "Farm ID", "variable": "Metric"},
                color_discrete_map={"selected_obs": "#2d6a4f", "uncertain_obs": "#d97706"},
                title="Selected Queue Volume vs Uncertain-Evidence Records per Farm",
            )
            fig_farm.update_layout(height=425, margin=dict(t=45, b=20))
            st.plotly_chart(fig_farm, use_container_width=True)

        st.divider()
        st.subheader("Interactive Top-63,000 Ranked Field Review Queue & Record Drilldown")
        f1, f2, f3, f4 = st.columns(4)
        sel_farm = f1.selectbox("Filter Farm", ["ALL"] + sorted(queue_df["farm_id"].unique().tolist()))
        sel_crop = f2.selectbox("Filter Crop", ["ALL"] + sorted(queue_df["crop_type"].unique().tolist()))
        sel_conf = f3.selectbox("Evidence Confidence", ["ALL", "High Confidence", "Moderate Confidence", "Uncertain / Weak Evidence"])
        sel_tier = f4.selectbox("Risk Tier", ["ALL", "CRITICAL", "HIGH_PRIORITY"])

        q_view = queue_df
        if sel_farm != "ALL":
            q_view = q_view[q_view["farm_id"] == sel_farm]
        if sel_crop != "ALL":
            q_view = q_view[q_view["crop_type"] == sel_crop]
        if sel_conf != "ALL":
            q_view = q_view[q_view["evidence_confidence"] == sel_conf]
        if sel_tier != "ALL":
            q_view = q_view[q_view["risk_tier"] == sel_tier]

        st.caption(f"Showing top 200 of **{len(q_view):,}** matching queued observations (sorted by Expected Net Cost Saved).")
        disp_cols = [
            "queue_rank",
            "risk_tier",
            "record_id",
            "plot_id",
            "farm_id",
            "crop_type",
            "observed_date",
            "stress_prob_7d",
            "pred_yield_loss_pct",
            "expected_cost_saved",
            "soil_moisture_pct",
            "canopy_index",
            "patch_mean_last_known",
            "evidence_confidence",
            "plot_group_name",
            "evidence_summary",
        ]
        st.dataframe(q_view[disp_cols].head(200), use_container_width=True, height=340)

        # Record-Level Evidence & Plot History Drilldown
        st.markdown("#### Record-Level Evidence Inspector (Traceable Plot Timeline)")
        sample_records = q_view["record_id"].head(50).tolist()
        if sample_records:
            pick_rid = st.selectbox("Inspect Queued Record ID", sample_records)
            rec = q_view[q_view["record_id"] == pick_rid].iloc[0]
            badge = (
                '<span class="uncertain-pill">⚠️ UNCERTAIN / WEAK EVIDENCE — VERIFY ON-SITE</span>'
                if rec["is_uncertain_state"]
                else '<span class="confident-pill">✅ VERIFIED MULTIMODAL EVIDENCE</span>'
            )
            st.markdown(
                f"**Record `{rec['record_id']}` | Plot `{rec['plot_id']}` ({rec['farm_id']} · {rec['crop_type'].title()}) | Date `{rec['observed_date']}`** &nbsp; {badge}",
                unsafe_allow_html=True,
            )
            st.write(f"**Evidence Breakdown:** {rec['evidence_summary']}")
            d1, d2, d3, d4, d5 = st.columns(5)
            d1.metric("7-Day Stress Prob", f"{100*rec['stress_prob_7d']:.1f}%", f"Rank #{int(rec['queue_rank']):,}")
            d2.metric("Expected Yield Loss", f"{rec['pred_yield_loss_pct']:.1f}%", f"Net Saved: {rec['expected_cost_saved']:.1f}u")
            d3.metric("Soil Moisture", f"{rec['soil_moisture_pct']:.1f}%", f"7d Avg: {rec['moisture_7d_mean']:.1f}%")
            d4.metric("Canopy Index", f"{rec['canopy_index']:.3f}", f"Drop from Peak: -{rec['canopy_drop_from_peak']:.3f}")
            d5.metric("Uncertainty Score", f"{rec['uncertainty_score']:.2f}", f"Patch Age: {int(rec['days_since_valid_patch'])}d")

            plot_hist = elig_df[elig_df["plot_id"] == rec["plot_id"]].sort_values("observed_date")
            fig_hist = go.Figure()
            fig_hist.add_trace(
                go.Scatter(x=plot_hist["observed_date"], y=plot_hist["stress_prob_7d"] * 100, name="7-Day Stress Risk (%)", line=dict(color="#dc2626", width=3))
            )
            fig_hist.add_trace(
                go.Scatter(x=plot_hist["observed_date"], y=plot_hist["soil_moisture_pct"], name="Soil Moisture (%)", line=dict(color="#2563eb", dash="dot"))
            )
            fig_hist.add_trace(
                go.Scatter(x=plot_hist["observed_date"], y=plot_hist["canopy_index"] * 100, name="Canopy Index (x100)", line=dict(color="#16a34a"))
            )
            fig_hist.update_layout(
                title=f"Plot {rec['plot_id']} Historical Telemetry & Predicted Stress Risk Trajectory",
                height=300,
                margin=dict(t=40, b=20),
                yaxis_title="Value / Percent",
            )
            st.plotly_chart(fig_hist, use_container_width=True)

    # =========================================================================
    # MODULE 2: AUTOMATED DAILY FARM REPORT
    # =========================================================================
    elif page.startswith("2."):
        st.subheader("Automated Daily Farm Risk Report Generator")
        st.caption("Generates an evidence-linked, non-prescriptive daily operational briefing for any farm and monitoring date.")
        r1, r2 = st.columns(2)
        farm_list = sorted(elig_df["farm_id"].unique().tolist())
        date_list = sorted(elig_df["observed_date"].unique().tolist(), reverse=True)
        rep_farm = r1.selectbox("Select Farm", farm_list, format_func=lambda f: f"{f} — {biz_ctx['farms'].get(f, f)}")
        rep_date = r2.selectbox("Select Report Date", date_list, index=min(15, len(date_list) - 1))

        md_rep, html_rep, top_tbl = generate_daily_farm_report(elig_df, queue_df, failure_df, rep_farm, rep_date, biz_ctx, cfg)

        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button(
            "⬇️ Download Markdown Report (.md)",
            data=md_rep,
            file_name=f"Daily_Farm_Report_{rep_farm}_{rep_date}.md",
            mime="text/markdown",
            use_container_width=True,
        )
        dl2.download_button(
            "⬇️ Download Printable HTML Report (.html)",
            data=html_rep,
            file_name=f"Daily_Farm_Report_{rep_farm}_{rep_date}.html",
            mime="text/html",
            use_container_width=True,
        )
        if len(top_tbl) > 0:
            dl3.download_button(
                "⬇️ Download Farm Dispatch List (.csv)",
                data=top_tbl.to_csv(index=False),
                file_name=f"Dispatch_Queue_{rep_farm}_{rep_date}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.divider()
        st.markdown(md_rep)

    # =========================================================================
    # MODULE 3: WEATHER SHOCK SIMULATOR
    # =========================================================================
    elif page.startswith("3."):
        st.subheader("Live Weather Shock & Agronomic Stress-Test Simulator")
        st.caption(
            "Perturbs soil moisture, air temperature, rainfall, and canopy health, then runs live inference through the trained "
            "LightGBM + Isotonic Calibration + Yield-Loss model bundle to forecast queue shifts and financial exposure."
        )

        preset = st.selectbox(
            "Quick Scenario Presets",
            [
                "Custom Sliders",
                "Severe Heatwave & Drought (+5°C Temp, -8% Moisture, -60% Rain, -0.06 Canopy)",
                "Flash Dry Spell (+2.5°C Temp, -5% Moisture, -80% Rain, -0.03 Canopy)",
                "Recovery Rainfall Relief (-2°C Temp, +6% Moisture, +80% Rain, +0.02 Canopy)",
            ],
        )
        if preset.startswith("Severe"):
            d_t, d_m, d_r, d_c = 5.0, -8.0, -60, -0.06
        elif preset.startswith("Flash"):
            d_t, d_m, d_r, d_c = 2.5, -5.0, -80, -0.03
        elif preset.startswith("Recovery"):
            d_t, d_m, d_r, d_c = -2.0, 6.0, 80, 0.02
        else:
            d_t, d_m, d_r, d_c = 3.0, -5.0, -40, -0.04

        w1, w2, w3, w4 = st.columns(4)
        delta_temp = w1.slider("Air Temp Shock (Δ°C)", -6.0, 10.0, float(d_t), 0.5)
        delta_moist = w2.slider("Soil Moisture Shock (Δ%)", -15.0, 12.0, float(d_m), 0.5)
        delta_rain = w3.slider("Rainfall Change (%)", -100, 150, int(d_r), 10)
        delta_canopy = w4.slider("Canopy Index Shock (ΔNDVI)", -0.15, 0.10, float(d_c), 0.01)

        s1, s2, s3 = st.columns(3)
        shock_farm = s1.selectbox("Target Farm Scope", ["ALL"] + sorted(elig_df["farm_id"].unique().tolist()))
        shock_crop = s2.selectbox("Target Crop Scope", ["ALL"] + sorted(elig_df["crop_type"].unique().tolist()))
        shock_cap = s3.slider("Field Queue Capacity (%)", 5, 35, 15, 1) / 100.0

        with st.spinner("Running live LightGBM weather-shock inference across 20,000 stratified observations..."):
            model_bundle = load_model_bundle()
            shock_sum, shock_df = simulate_weather_shock(
                elig_df,
                model_bundle,
                delta_temp,
                delta_moist,
                delta_rain,
                delta_canopy,
                shock_cap,
                float(cm["missed_stress"]),
                float(cm["unnecessary_visit"]),
                float(cm["inspection"]),
                sample_n=20000,
                farm_filter=shock_farm,
                crop_filter=shock_crop,
            )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Mean 7d Stress Prob", f"{100*shock_sum['mean_prob_shock']:.1f}%", f"{shock_sum['prob_delta_pp']:+.2f} pp")
        k2.metric("Mean Expected Yield Loss", f"{shock_sum['mean_yield_loss_shock']:.2f}%", f"{shock_sum['mean_yield_loss_shock'] - shock_sum['mean_yield_loss_base']:+.2f} pp")
        k3.metric("Plots ≥50% Risk", f"{shock_sum['high_risk_gt50_shock_pct']:.1f}%", f"{shock_sum['high_risk_gt50_shock_pct'] - shock_sum['high_risk_gt50_base_pct']:+.1f} pp")
        k4.metric("Queue Turnover (Churn)", f"{shock_sum['queue_churn_pct']:.1f}%", "New plots entering Top cap")
        k5.metric(
            "Scaled Expected Cost (420k)",
            f"{shock_sum['scaled_expected_cost_shock']:,.0f}",
            f"{shock_sum['scaled_cost_increase']:+,.0f} units",
            delta_color="inverse",
        )

        sc_l, sc_r = st.columns(2)
        with sc_l:
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(x=shock_df["base_prob"], name="Baseline Risk", opacity=0.6, marker_color="#2d6a4f", nbinsx=40))
            fig_dist.add_trace(go.Histogram(x=shock_df["shock_prob"], name="Post-Shock Risk", opacity=0.6, marker_color="#dc2626", nbinsx=40))
            fig_dist.update_layout(
                barmode="overlay",
                title="Stress Probability Distribution Shift (Baseline vs Weather Shock)",
                xaxis_title="Predicted 7-Day Stress Probability",
                yaxis_title="Observation Count (Sample)",
                height=350,
            )
            st.plotly_chart(fig_dist, use_container_width=True)

        with sc_r:
            crop_shock = (
                shock_df.groupby("crop_type")[["base_prob", "shock_prob", "base_yield_loss", "shock_yield_loss"]]
                .mean()
                .reset_index()
            )
            fig_cs = px.bar(
                crop_shock,
                x="crop_type",
                y=["base_yield_loss", "shock_yield_loss"],
                barmode="group",
                color_discrete_map={"base_yield_loss": "#40916c", "shock_yield_loss": "#b91c1c"},
                labels={"value": "Mean Expected Yield Loss (%)", "crop_type": "Crop"},
                title="Expected Yield-Loss % Impact by Crop Type",
            )
            fig_cs.update_layout(height=350)
            st.plotly_chart(fig_cs, use_container_width=True)

        st.markdown("#### Most Shock-Sensitive Plots (Largest Risk Surge)")
        st.dataframe(
            shock_df.sort_values("prob_delta", ascending=False).head(50),
            use_container_width=True,
            height=260,
        )

    # =========================================================================
    # MODULE 4: SEASONAL RISK INTELLIGENCE
    # =========================================================================
    elif page.startswith("4."):
        st.subheader("Seasonal Risk Intelligence & Phenological Vulnerability")
        daily, growth_curve, farm_week = compute_seasonal_intelligence(elig_df)

        fig_ts = go.Figure()
        fig_ts.add_trace(
            go.Scatter(x=daily["observed_date"], y=daily["mean_stress_prob"] * 100, name="Predicted 7d Stress Risk (%)", line=dict(color="#1b4332", width=3))
        )
        fig_ts.add_trace(
            go.Scatter(x=daily["observed_date"], y=daily["observed_stress_rate"] * 100, name="Realized 7d Stress Rate (%)", line=dict(color="#dc2626", dash="dot", width=2))
        )
        fig_ts.update_layout(
            title="Jan–Mar 2026 Daily Seasonal Risk Trajectory (Predicted vs Realized Stress Rate)",
            xaxis_title="Observation Date",
            yaxis_title="Stress Rate (%)",
            height=360,
        )
        st.plotly_chart(fig_ts, use_container_width=True)

        sr1, sr2 = st.columns(2)
        with sr1:
            fig_gd = px.line(
                growth_curve,
                x="growth_day_bin",
                y="mean_pred_yield_loss",
                color="crop_type",
                markers=True,
                title="Expected Yield-Loss % Across Crop Growth Days (Phenology Curve)",
                labels={"growth_day_bin": "Growth Day", "mean_pred_yield_loss": "Mean Expected Yield Loss (%)", "crop_type": "Crop"},
            )
            fig_gd.update_layout(height=360)
            st.plotly_chart(fig_gd, use_container_width=True)

        with sr2:
            hm_piv = farm_week.pivot(index="farm_id", columns="iso_week", values="queue_rate_pct").fillna(0.0)
            fig_hm = px.imshow(
                hm_piv,
                color_continuous_scale="YlOrRd",
                text_auto=".1f",
                aspect="auto",
                title="Farm × ISO Week Priority Queue Capture Rate (%)",
                labels=dict(x="ISO Week (2026)", y="Farm ID", color="Queued %"),
            )
            fig_hm.update_layout(height=360)
            st.plotly_chart(fig_hm, use_container_width=True)

    # =========================================================================
    # MODULE 5: SIMILAR FARM & PLOT COMPARISON
    # =========================================================================
    elif page.startswith("5."):
        st.subheader("Similar Farm Benchmarking, Nearest-Neighbor Plots & Cluster Profiles")
        sf1, sf2 = st.columns(2)
        target_farm = sf1.selectbox(
            "Anchor Farm for Peer Similarity",
            sorted(elig_df["farm_id"].unique().tolist()),
            format_func=lambda f: f"{f} — {biz_ctx['farms'].get(f, f)}",
        )
        sample_plots = sorted(plot_groups_df[plot_groups_df["farm_id"] == target_farm]["plot_id"].head(200).tolist())
        target_plot = sf2.selectbox("Anchor Plot for Nearest-Neighbor Search", sample_plots)

        farm_sim_df, plot_sim_df = compute_similar_farms_and_plots(elig_df, plot_groups_df, target_farm, target_plot, top_n=12)

        st.markdown(f"#### Farm-Level Similarity Benchmark (Anchored on `{target_farm}`)")
        st.dataframe(farm_sim_df, use_container_width=True, height=290)

        st.markdown(f"#### Top 12 Most Agronomically Similar Peer Plots to `{target_plot}` (Cosine Similarity)")
        st.dataframe(plot_sim_df, use_container_width=True, height=300)

        st.divider()
        st.subheader("Interpretable Plot Operating Groups (Including Explicit 'No Stable Group')")
        cm_meta = metrics["clustering_meta"]
        st.caption(
            f"Optimal KMeans clustering: **K = {cm_meta['selected_k']}** (Silhouette Score = **{cm_meta['selected_silhouette']:.4f}**) "
            f"| Stable Plots: **{cm_meta['stable_plots']:,}** | **Unstable / No Stable Group:** **{cm_meta['unstable_plots']:,} ({cm_meta['unstable_pct']}%)**"
        )
        cp_df = pd.DataFrame(metrics["cluster_profiles"])
        st.dataframe(cp_df, use_container_width=True)

        pg_sample = plot_groups_df.sample(n=min(5000, len(plot_groups_df)), random_state=42)
        fig_pca = px.scatter(
            pg_sample,
            x="pca_x",
            y="pca_y",
            color="group_name",
            hover_data=["plot_id", "farm_id", "crop_type", "mean_soil_moisture", "mean_canopy_index", "mean_pred_stress_prob"],
            opacity=0.68,
            title="2D PCA Projection of 19,600 Plot Operating Groups (5,000 Sampled Plots)",
            labels={"pca_x": f"PC1 ({100*cm_meta['pca_explained_variance_ratio'][0]:.1f}% var)", "pca_y": f"PC2 ({100*cm_meta['pca_explained_variance_ratio'][1]:.1f}% var)"},
        )
        fig_pca.update_layout(height=440)
        st.plotly_chart(fig_pca, use_container_width=True)

    # =========================================================================
    # MODULE 6: EARLY WARNING NOTIFICATIONS
    # =========================================================================
    elif page.startswith("6."):
        st.subheader("Early Warning Notification & Alert Dispatch Center")
        st.caption("Configurable multi-tier alerting over the 63,000 priority review queue for emerging drought, canopy collapse, and weak-evidence escalations.")

        a1, a2, a3, a4 = st.columns(4)
        p_thr = a1.slider("Critical Stress Prob ≥", 0.40, 0.90, 0.68, 0.02)
        c_thr = a2.slider("Canopy Drop from Peak ≥", 0.05, 0.35, 0.16, 0.01)
        m_thr = a3.slider("Dry Soil Moisture ≤ (%)", 10.0, 30.0, 20.0, 1.0)
        d_thr = a4.slider("Consecutive Dry Days ≥", 1, 10, 3, 1)

        af1, af2 = st.columns(2)
        al_farm = af1.selectbox("Filter Alert Farm", ["ALL"] + sorted(queue_df["farm_id"].unique().tolist()))
        al_date = af2.selectbox("Filter Alert Date", ["ALL"] + sorted(queue_df["observed_date"].unique().tolist(), reverse=True))

        alerts_df = build_early_warning_alerts(queue_df, p_thr, c_thr, m_thr, d_thr, al_farm, al_date)

        ac1, ac2, ac3, ac4 = st.columns(4)
        ac1.metric("Active Alerts (Top 500)", f"{len(alerts_df):,}")
        ac2.metric("P1 - IMMEDIATE", f"{int((alerts_df['alert_severity']=='P1 - IMMEDIATE').sum()):,}")
        ac3.metric("P2 - ELEVATED", f"{int((alerts_df['alert_severity']=='P2 - ELEVATED').sum()):,}")
        ac4.metric("P3 - VERIFY EVIDENCE", f"{int((alerts_df['alert_severity']=='P3 - VERIFY EVIDENCE').sum()):,}")

        if len(alerts_df) > 0:
            al_counts = alerts_df["alert_type"].value_counts().reset_index()
            al_counts.columns = ["alert_type", "count"]
            fig_al = px.bar(
                al_counts,
                x="alert_type",
                y="count",
                color="alert_type",
                color_discrete_sequence=["#b91c1c", "#ea580c", "#d97706", "#0284c7"],
                title="Active Alert Breakdown by Trigger Type",
            )
            fig_al.update_layout(showlegend=False, height=290)
            st.plotly_chart(fig_al, use_container_width=True)

            st.download_button(
                "⬇️ Export Alert Dispatch Log (.csv)",
                data=alerts_df.to_csv(index=False),
                file_name="UC04_Early_Warning_Alerts.csv",
                mime="text/csv",
            )
            st.dataframe(alerts_df, use_container_width=True, height=360)
        else:
            st.success("No plots breach the configured early-warning thresholds for the current filter.")

    # =========================================================================
    # MODULE 7: MODEL EVIDENCE, RELIABILITY & FAILURE AUDIT
    # =========================================================================
    elif page.startswith("7."):
        st.subheader("Evidence Modality Ablation, Held-Out Calibration & Failure Case Audit")

        st.markdown("#### 1. Evidence Modality Ablation & Model Comparison (Held-Out Unseen Plots)")
        ab_df = pd.DataFrame(metrics["ablation_and_model_comparison"])
        st.dataframe(
            ab_df[
                [
                    "model_name",
                    "modality",
                    "n_features",
                    "roc_auc",
                    "pr_auc",
                    "precision_at_15pct",
                    "recall_at_15pct",
                    "cost_saved_vs_random",
                    "train_seconds",
                    "infer_ms_per_10k",
                ]
            ],
            use_container_width=True,
        )
        st.info(metrics["textual_modality_note"])

        e1, e2 = st.columns(2)
        with e1:
            fig_ab = px.bar(
                ab_df,
                x="model_name",
                y=["roc_auc", "pr_auc"],
                barmode="group",
                title="Held-Out Unseen-Plot Discrimination Across Evidence Modalities",
                color_discrete_map={"roc_auc": "#1b4332", "pr_auc": "#40916c"},
            )
            fig_ab.update_layout(xaxis_tickangle=-25, height=370)
            st.plotly_chart(fig_ab, use_container_width=True)

        with e2:
            cal_df = pd.DataFrame(metrics["oof_calibration_bins"])
            fig_cal = go.Figure()
            fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line=dict(dash="dash", color="#64748b")))
            fig_cal.add_trace(
                go.Scatter(
                    x=cal_df["mean_predicted_prob"],
                    y=cal_df["observed_stress_rate"],
                    mode="lines+markers",
                    name=f"Calibrated Ensemble (ECE={oof['ece']:.4f})",
                    line=dict(color="#15803d", width=3),
                )
            )
            fig_cal.update_layout(
                title="OOF Probability Calibration Reliability Curve (420k Eligible)",
                xaxis_title="Mean Predicted Probability",
                yaxis_title="Observed 7-Day Stress Rate",
                height=370,
            )
            st.plotly_chart(fig_cal, use_container_width=True)

        st.markdown("#### 2. Top Predictive Drivers & 95% Bootstrap Confidence Intervals")
        f_col1, f_col2 = st.columns([1.3, 1.0])
        with f_col1:
            imp_df = pd.DataFrame(metrics["top_feature_importances"]).head(15)
            fig_imp = px.bar(
                imp_df.iloc[::-1],
                x="importance_share_pct",
                y="feature",
                orientation="h",
                title="Top 15 Feature Importances (LightGBM Gain Share %)",
                color="importance_share_pct",
                color_continuous_scale="Greens",
            )
            fig_imp.update_layout(height=380, coloraxis_showscale=False)
            st.plotly_chart(fig_imp, use_container_width=True)

        with f_col2:
            ci = metrics["bootstrap_95ci_heldout"]
            ci_df = pd.DataFrame(
                [{"Metric": k, "Mean": v["mean"], "95% CI Low": v["ci_low_95"], "95% CI High": v["ci_high_95"]} for k, v in ci.items()]
            )
            st.markdown("**Held-Out Unseen-Plot 95% Bootstrap CIs (200 Resamples)**")
            st.dataframe(ci_df, use_container_width=True)

            st.markdown("**Prompt-Injection Security Verification**")
            pi = metrics["failure_audit"]["prompt_injection_stress_test"]
            st.success(
                f"Adversarial Note Guard: **{pi['malicious_blocked']}/{pi['malicious_cases']}** prompt-injection attacks blocked; "
                f"normal field notes preserved without false-positive redaction."
            )
            st.caption(f"**Release Decision (`{metrics['failure_audit']['release_recommendation']}`):** {metrics['failure_audit']['release_rationale']}")

        st.divider()
        st.markdown("#### 3. Data Quality Audit (`quality_summary.csv`) & Failure Cases (`failure_cases.csv`)")
        q_tab, f_tab = st.tabs(["Data Quality Waterfall & Sentinels", "Failure Cases & Weak Evidence Explorer"])
        with q_tab:
            st.dataframe(quality_df, use_container_width=True, height=340)
        with f_tab:
            fc_cats = ["ALL"] + sorted(failure_df["failure_category"].dropna().unique().tolist())
            sel_fc = st.selectbox("Filter Failure / Integrity Category", fc_cats)
            fv = failure_df if sel_fc == "ALL" else failure_df[failure_df["failure_category"] == sel_fc]
            st.caption(f"Showing top 200 of **{len(fv):,}** audited failure/weak-evidence cases.")
            st.dataframe(fv.head(200), use_container_width=True, height=340)


if __name__ == "__main__":
    main()
