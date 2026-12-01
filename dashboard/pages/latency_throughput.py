"""Page 3: Latency & Throughput — separated TTFT, TPOT, and latency budget."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dashboard.services.db_service import DashboardDB

from llmops_governance.context_scaling import compute_scaling_by_prompt_length
from llmops_governance.metrics.latency_budget import (
    compute_backend_ttft_tpot_summary,
    compute_latency_budget_breakdown,
)


def _fmt_ms(val: float | None) -> str:
    return f"{val:.1f} ms" if val is not None else "N/A"


def render() -> None:
    """Render latency, TTFT/TPOT, latency budget, and throughput page."""
    st.title("⏱️ Latency, TTFT vs TPOT & Throughput")

    st.info(
        "Note: Banking77 outputs are very short (~1–10 tokens), so per-request TPOT there is noisy "
        "(and 1-token outputs have null TPOT). Use `scripts/benchmark_roofline.py` (Task 1) for "
        "controlled decode TPOT measurements."
    )

    db = DashboardDB()
    df = db.get_latency_by_route()

    if df.empty:
        st.info("No latency data available yet.")
        return

    rows = df.replace({float("nan"): None}).to_dict(orient="records")
    summary_rows = compute_backend_ttft_tpot_summary(rows)

    st.subheader("TTFT vs TPOT by Backend (p50 / p95)")
    if summary_rows:
        cols = st.columns(len(summary_rows))
        for col, item in zip(cols, summary_rows, strict=False):
            with col:
                st.markdown(f"**Backend: `{item['backend']}`** ({item['count']} requests)")
                st.metric(
                    "TTFT p50 / p95",
                    f"{_fmt_ms(item['p50_ttft_ms'])} / {_fmt_ms(item['p95_ttft_ms'])}",
                )
                st.metric(
                    "TPOT p50 / p95",
                    f"{_fmt_ms(item['p50_tpot_ms'])} / {_fmt_ms(item['p95_tpot_ms'])}",
                )
                st.metric(
                    "Total p50 / p95",
                    f"{_fmt_ms(item['p50_total_ms'])} / {_fmt_ms(item['p95_total_ms'])}",
                )

        summary_df = pd.DataFrame(summary_rows)
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # Stacked Latency Budget View: total ≈ TTFT + (n_tokens - 1) * TPOT
    st.subheader("Latency Budget Breakdown: total ≈ TTFT + (n_tokens − 1) × TPOT")
    budget_rows = compute_latency_budget_breakdown(rows)
    if budget_rows:
        fig_budget = go.Figure(
            data=[
                go.Bar(
                    name="Prefill (TTFT)",
                    x=[b["backend"] for b in budget_rows],
                    y=[b["prefill_ttft_ms"] for b in budget_rows],
                    marker_color="#3182CE",
                ),
                go.Bar(
                    name="Decode ((n_tokens - 1) * TPOT)",
                    x=[b["backend"] for b in budget_rows],
                    y=[b["decode_tokens_tpot_ms"] for b in budget_rows],
                    marker_color="#38A169",
                ),
                go.Bar(
                    name="Dispatch / Overhead",
                    x=[b["backend"] for b in budget_rows],
                    y=[b["overhead_ms"] for b in budget_rows],
                    marker_color="#A0AEC0",
                ),
            ]
        )
        fig_budget.update_layout(
            barmode="stack",
            yaxis_title="Median Latency (ms)",
            xaxis_title="Backend",
            height=360,
        )
        st.plotly_chart(fig_budget, use_container_width=True)
    else:
        st.info("No streaming TTFT/TPOT samples logged yet for latency budget decomposition.")

    # Legacy backward-compatible latency distribution by route
    st.subheader("End-to-End Latency Distribution by Route")
    fig = px.histogram(
        df,
        x="latency_ms",
        color="route",
        nbins=50,
        barmode="overlay",
        opacity=0.7,
        color_discrete_map={"baseline": "#636EFA", "local": "#00CC96"},
    )
    fig.update_layout(xaxis_title="Latency (ms)", yaxis_title="Count", height=360)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Tokens Per Second")
    full_df = db.get_requests_df(limit=2000)
    if not full_df.empty and "tokens_per_second" in full_df.columns:
        tps_df = full_df.dropna(subset=["tokens_per_second"])
        if not tps_df.empty:
            fig = px.histogram(
                tps_df, x="tokens_per_second", color="route", nbins=30, barmode="overlay"
            )
            fig.update_layout(xaxis_title="Tokens/Second", height=320)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No tokens-per-second data recorded.")

    st.subheader("Prompt-Length Context Scaling (KV Cache Effect)")
    scaling = compute_scaling_by_prompt_length(rows)
    if scaling["scatter"]:
        sc_df = pd.DataFrame(scaling["scatter"])
        c1, c2 = st.columns(2)
        with c1:
            tpot_pts = sc_df.dropna(subset=["tpot_ms"])
            if not tpot_pts.empty:
                fig_tpot_ctx = px.scatter(
                    tpot_pts,
                    x="n_prompt_tokens",
                    y="tpot_ms",
                    color="backend",
                    title="Decode TPOT vs Prompt Tokens",
                )
                fig_tpot_ctx.update_layout(
                    xaxis_title="Prompt Tokens", yaxis_title="TPOT (ms)", height=320
                )
                st.plotly_chart(fig_tpot_ctx, use_container_width=True)
        with c2:
            ttft_pts = sc_df.dropna(subset=["ttft_ms"])
            if not ttft_pts.empty:
                fig_ttft_ctx = px.scatter(
                    ttft_pts,
                    x="n_prompt_tokens",
                    y="ttft_ms",
                    color="backend",
                    title="Prefill TTFT vs Prompt Tokens",
                )
                fig_ttft_ctx.update_layout(
                    xaxis_title="Prompt Tokens", yaxis_title="TTFT (ms)", height=320
                )
                st.plotly_chart(fig_ttft_ctx, use_container_width=True)
        if scaling["buckets"]:
            st.dataframe(pd.DataFrame(scaling["buckets"]), use_container_width=True, hide_index=True)
    else:
        st.info("No prompt-token scaling telemetry recorded yet.")
