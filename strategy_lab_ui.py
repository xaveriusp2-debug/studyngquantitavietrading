"""
Strategy Lab UI — Walk-Forward Out-of-Sample Backtest, Kelly Log-Growth & Monte Carlo Stress Test.

Renders Tab 7 of Xpinontoan Quant Desk using native Streamlit 1.60 institutional layout:
  1. Multi-stock Kompas100 Walk-Forward Portfolio Backtest (Next-Bar Open + BEI Fee 0.46%
     + ATR Trailing Profit Stop + Time-Stop + IHSG Regime Gate)
  2. Kelly Criterion & Expected Log-Growth (g) RRR Optimization (1.5R .. 4.0R)
  3. Vectorized Monte Carlo Stress Simulation (5,000 - 10,000 iterations) for Risk-of-Ruin
"""

from __future__ import annotations

from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from kompas_quant_engine import (
    BEI_BUY_FEE,
    BEI_SELL_FEE,
    DEFAULT_STRATEGY_CONFIG,
    KOMPAS100_CORE,
    run_monte_carlo_simulation,
    run_portfolio_walkforward_backtest,
)
from emiten_dossier_ui import handle_table_emiten_selection
from ticker_logos import build_logo_column_config, enrich_dataframe_with_logos


@st.cache_data(ttl=900, show_spinner=False)
def _cached_portfolio_backtest(
    universe_size: int,
    period: str,
    take_profit_r: float,
    atr_stop_mult: float,
    max_hold_bars: int,
    risk_pct: float,
) -> Dict[str, Any]:
    cfg = {
        **DEFAULT_STRATEGY_CONFIG,
        "take_profit_r": take_profit_r,
        "atr_stop_mult": atr_stop_mult,
        "max_hold_bars": max_hold_bars,
        "risk_pct": risk_pct,
    }
    return run_portfolio_walkforward_backtest(
        KOMPAS100_CORE[:universe_size],
        period=period,
        initial_capital=100_000_000.0,
        cfg=cfg,
    )


def render_strategy_lab(style_fn: Callable) -> None:
    """Render the complete Strategy Lab validation & risk-stress workbench."""
    with st.container(border=True):
        st.subheader("Strategy Lab — Walk-Forward, Kelly Log-Growth & Monte Carlo", anchor=False)
        st.caption(
            f"Validasi anti-lookahead (eksekusi Open[t+1]), potongan komisi riil BEI "
            f"(beli {BEI_BUY_FEE * 100:.2f}% · jual {BEI_SELL_FEE * 100:.2f}%), "
            "ATR trailing profit stop, time-stop, serta uji stres Monte Carlo pada Kompas100."
        )

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            period_choice = st.selectbox("Periode uji", ["2y", "5y", "10y"], index=1, key="lab_period")
        with c2:
            uni_size = st.selectbox("Konstituen Kompas100", [20, 30, 45, 60], index=1, key="lab_uni_size")
        with c3:
            tp_r = st.selectbox("Target RRR", [2.0, 2.5, 3.0, 3.5], index=2, key="lab_tp_r")
        with c4:
            atr_m = st.selectbox("Stop ATR", [1.2, 1.35, 1.5, 1.8], index=1, key="lab_atr_m")
        with c5:
            mc_iters = st.selectbox("Iterasi Monte Carlo", [2000, 5000, 10000], index=2, key="lab_mc_iters")

        btn_col1, btn_col2 = st.columns([1.2, 3.8], vertical_alignment="center")
        with btn_col1:
            run_lab = st.button("Jalankan validasi lab", icon=":material/science:", type="primary", width="stretch", key="lab_run_btn")
        with btn_col2:
            st.caption("Split Walk-Forward: 70% Train vs 30% Out-of-Sample Test · Ranking Robust Calmar = min(Calmar Train, Calmar Test).")

    if run_lab:
        with st.status("Menjalankan Walk-Forward Backtest & 10.000 iterasi Monte Carlo...", expanded=False) as st_lab:
            res = _cached_portfolio_backtest(uni_size, period_choice, tp_r, atr_m, 20, 1.0)
            st.session_state["strategy_lab_result"] = res
            st_lab.update(label="Validasi Strategy Lab selesai", state="complete")

    res = st.session_state.get("strategy_lab_result")
    if not res:
        with st.container(border=True):
            st.markdown("**Lab validasi siap dijalankan**")
            st.caption(
                "Klik **Jalankan validasi lab** untuk menguji Dual-Engine (Mean Reversion BB Reclaim + Trend Pullback ADX/OBV) "
                "pada konstituen Kompas100 beserta kalkulasi Kelly Log-Growth dan Monte Carlo Risk of Ruin."
            )
        return

    if not res.get("ok"):
        st.warning(res.get("error", "Data backtest tidak mencukupi."))
        return

    # ── 1. WALK-FORWARD PORTFOLIO PERFORMANCE KPIs ────────────────────────────
    with st.container(border=True):
        st.markdown("**1. Kinerja walk-forward portofolio (nett fee BEI 0,46%)**")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("CAGR bersih", f"{res['cagr']:+.2f}%", delta=f"{res['alpha_cagr']:+.2f}% vs IHSG ({res['bench_cagr']:+.2f}%)", border=True)
        k2.metric("Win rate", f"{res['win_rate']:.1f}%", delta=f"{res['wins_count']}W / {res['losses_count']}L ({res['total_trades']} trade)", delta_color="off", border=True)
        k3.metric("Profit factor & payoff", f"{res['profit_factor']:.2f}", delta=f"Payoff {res['payoff_ratio']:.2f}x", delta_color="off", border=True)
        k4.metric("Robust Calmar (OOS)", f"{res['robust_calmar']:.2f}", delta=f"Train {res['train_calmar']:.2f} · Test {res['test_calmar']:.2f}", delta_color="off", border=True)

        k5, k6, k7, k8 = st.columns(4)
        k5.metric("Ekuitas akhir (modal 100Jt)", f"Rp {res['final_equity'] / 1e6:,.2f} Jt", border=True)
        k6.metric("Max drawdown", f"-{res['max_dd_pct']:.2f}%", delta=f"Test DD -{res['test_dd']:.2f}%", delta_color="inverse", border=True)
        k7.metric("Sharpe ratio", f"{res['sharpe']:.2f}", delta=f"Avg Win +{res['avg_win_pct']:.2f}% / Loss {res['avg_loss_pct']:.2f}%", delta_color="off", border=True)
        k8.metric("Total fee BEI dibayar", f"Rp {res['total_fees_paid']:,.0f}", delta="0,18% beli · 0,28% jual", delta_color="off", border=True)

        # Equity curve vs IHSG benchmark + Drawdown chart
        df_eq = res["equity_df"]
        c_eq1, c_eq2 = st.columns([2.2, 1.2])
        with c_eq1:
            fig_eq = go.Figure()
            fig_eq.add_trace(
                go.Scatter(
                    x=df_eq["Date"],
                    y=df_eq["Equity"] / 1e6,
                    name="Dual-Engine Kompas100 (Nett Fee)",
                    line=dict(color="#22C55E", width=2.2),
                )
            )
            if "IHSG_Equity" in df_eq.columns:
                fig_eq.add_trace(
                    go.Scatter(
                        x=df_eq["Date"],
                        y=df_eq["IHSG_Equity"] / 1e6,
                        name="Benchmark IHSG (^JKSE)",
                        line=dict(color="#64748B", width=1.6, dash="dash"),
                    )
                )
            style_fn(fig_eq, title="Kurva ekuitas bersih vs IHSG (Rp Juta)", y_title="Rp Juta", height=320)
            st.plotly_chart(fig_eq, width="stretch")

        with c_eq2:
            fig_dd = go.Figure()
            fig_dd.add_trace(
                go.Scatter(
                    x=df_eq["Date"],
                    y=df_eq["Drawdown_Pct"],
                    name="Drawdown (%)",
                    fill="tozeroy",
                    line=dict(color="#EF4444", width=1.6),
                    fillcolor="rgba(239, 68, 68, 0.14)",
                )
            )
            style_fn(fig_dd, title="Kurva drawdown portofolio (%)", y_title="DD (%)", height=320)
            st.plotly_chart(fig_dd, width="stretch")

        # Dual-Engine breakdown table
        if not res["engine_breakdown_df"].empty:
            st.markdown("**Perbandingan kinerja antar-engine (Mean Reversion vs Trend Pullback)**")
            st.dataframe(
                res["engine_breakdown_df"],
                hide_index=True,
                width="stretch",
                column_config={
                    "Win Rate (%)": st.column_config.ProgressColumn("Win Rate", min_value=0, max_value=100, format="%.1f%%"),
                    "Nett PnL (Rp)": st.column_config.NumberColumn("Nett PnL", format="Rp %,.0f"),
                },
            )

    # ── 2. KELLY CRITERION & LOG-GROWTH OPTIMIZATION ──────────────────────────
    kelly_sum = res["kelly_summary"]
    kelly_df = res["kelly_table_df"]
    with st.container(border=True):
        st.markdown("**2. Optimasi Kelly Criterion & pertumbuhan logaritmik (Log-Growth g)**")
        st.caption(
            "Menghitung fraksi modal optimal f* dan Half-Kelly (f*/2) serta mencari titik RRR dengan "
            "pertumbuhan eksponensial tertinggi tanpa memicu whipsaw berlebih."
        )

        kl1, kl2, kl3, kl4 = st.columns(4)
        kl1.metric("Full Kelly (f*)", f"{kelly_sum['full_kelly_pct']:.2f}%", border=True)
        kl2.metric("Half-Kelly (rekomendasi)", f"{kelly_sum['half_kelly_pct']:.2f}%", border=True)
        kl3.metric("Payoff ratio aktual (b)", f"{kelly_sum['payoff_ratio']:.2f}x", border=True)
        kl4.metric("RRR optimal (max g)", kelly_sum["optimal_rrr"], delta=f"g = {kelly_sum['max_log_growth']:.4f}", delta_color="off", border=True)

        kc1, kc2 = st.columns([1.45, 1.55])
        with kc1:
            fig_g = go.Figure()
            fig_g.add_trace(
                go.Bar(
                    x=kelly_df["RRR Target"],
                    y=kelly_df["Log-Growth (g)"],
                    name="Log-Growth (g)",
                    marker_color=[
                        "#22C55E" if "Optimal" in s else "#3B82F6"
                        for s in kelly_df["Status"]
                    ],
                )
            )
            style_fn(fig_g, title="Kurva Kelly Log-Growth (g) per target RRR", y_title="Log-Growth (g)", height=270)
            st.plotly_chart(fig_g, width="stretch")
        with kc2:
            disp_kelly = kelly_df.drop(columns=["RRR_Num"], errors="ignore")
            st.dataframe(
                disp_kelly,
                hide_index=True,
                width="stretch",
                column_config={
                    "Win Rate Est (%)": st.column_config.NumberColumn("Win Rate Est", format="%.1f%%"),
                    "Kelly f* (%)": st.column_config.NumberColumn("Kelly f*", format="%.1f%%"),
                    "Half-Kelly (%)": st.column_config.NumberColumn("Half-Kelly", format="%.1f%%"),
                    "Log-Growth (g)": st.column_config.NumberColumn("Log-Growth (g)", format="%.4f"),
                },
            )

    # ── 3. MONTE CARLO STRESS TEST (RISK OF RUIN) ─────────────────────────────
    trade_rets = res["trades_df"]["return_pct"].tolist() if not res["trades_df"].empty else []
    mc_weight = min(0.25, max(0.10, (kelly_sum["half_kelly_pct"] / 100.0) if kelly_sum["half_kelly_pct"] >= 10 else 0.20))
    mc = run_monte_carlo_simulation(trade_rets, position_weight=mc_weight, n_iterations=mc_iters, n_trades_horizon=100)

    with st.container(border=True):
        st.markdown(f"**3. Simulasi stres Monte Carlo ({mc['iterations']:,} iterasi · horizon 100 trade · bobot {mc_weight * 100:.0f}%/posisi)**")
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Risk of Ruin P(DD > 50%)", f"{mc['prob_dd_50']:.2f}%", border=True)
        mc2.metric("Probabilitas DD > 20%", f"{mc['prob_dd_20']:.2f}%", delta=f"P(DD > 35%): {mc['prob_dd_35']:.2f}%", delta_color="off", border=True)
        mc3.metric("Median / P95 Max DD", f"-{mc['median_max_dd']:.1f}%", delta=f"P95 terburuk -{mc['p95_max_dd']:.1f}%", delta_color="inverse", border=True)
        mc4.metric("Median kelipatan ekuitas", f"{mc['median_multiple']:.2f}x", delta=f"P05 {mc['p05_multiple']:.2f}x · P95 {mc['p95_multiple']:.2f}x", delta_color="off", border=True)

        if not mc["fan_df"].empty:
            m_col1, m_col2 = st.columns([1.6, 1.4])
            fan = mc["fan_df"]
            with m_col1:
                fig_fan = go.Figure()
                fig_fan.add_trace(go.Scatter(x=fan["Trade"], y=fan["P95"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
                fig_fan.add_trace(go.Scatter(x=fan["Trade"], y=fan["P05"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(59,130,246,0.12)", name="Rentang P5–P95"))
                fig_fan.add_trace(go.Scatter(x=fan["Trade"], y=fan["P75"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
                fig_fan.add_trace(go.Scatter(x=fan["Trade"], y=fan["P25"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(34,197,94,0.18)", name="Rentang P25–P75"))
                fig_fan.add_trace(go.Scatter(x=fan["Trade"], y=fan["Median"], mode="lines", line=dict(color="#22C55E", width=2.2), name="Median (P50)"))
                fig_fan.add_hline(y=1.0, line=dict(color="#64748B", width=1, dash="dot"))
                style_fn(fig_fan, title="Fan chart simulasi ekuitas (100 trade ke depan)", y_title="Kelipatan modal (x)", height=290)
                st.plotly_chart(fig_fan, width="stretch")
            with m_col2:
                dd_samples = mc["max_dd_samples"]
                if len(dd_samples) > 0:
                    fig_hist = go.Figure()
                    fig_hist.add_trace(go.Histogram(x=dd_samples, nbinsx=30, marker_color="#3B82F6", opacity=0.85, name="Max DD"))
                    fig_hist.add_vline(x=mc["p95_max_dd"], line=dict(color="#EF4444", width=1.6, dash="dash"), annotation_text=f"P95: {mc['p95_max_dd']:.1f}%", annotation_position="top right")
                    style_fn(fig_hist, title="Distribusi max drawdown (Monte Carlo)", y_title="Frekuensi", height=290)
                    st.plotly_chart(fig_hist, width="stretch")

    # ── 4. PER-EMITEN WALK-FORWARD BREAKDOWN WITH OFFICIAL LOGOS ──────────────
    if not res["symbol_stats_df"].empty:
        with st.container(border=True):
            st.markdown("**4. Evaluasi out-of-sample per emiten Kompas100**")
            st.caption("Klik baris emiten mana saja untuk membuka dossier prospek kinerja & memilih opsi keputusan Anda.")
            df_sym_disp = enrich_dataframe_with_logos(res["symbol_stats_df"], ticker_col="Ticker", include_emiten_name=True)
            ev_lab = st.dataframe(
                df_sym_disp,
                hide_index=True,
                width="stretch",
                on_select="rerun",
                selection_mode="single-row",
                key="tbl_lab_sym_select",
                column_config=build_logo_column_config(
                    extra_config={
                        "Emiten": st.column_config.TextColumn("Nama emiten", width="medium"),
                        "Win Rate (%)": st.column_config.ProgressColumn("Win Rate", min_value=0, max_value=100, format="%.1f%%"),
                        "Profit Factor": st.column_config.NumberColumn("PF", format="%.2f"),
                        "Payoff": st.column_config.NumberColumn("Payoff", format="%.2fx"),
                        "Robust Calmar": st.column_config.NumberColumn("Robust Calmar", format="%.2f"),
                        "Nett Return (%)": st.column_config.NumberColumn("Nett Return", format="%+.2f%%"),
                    },
                    ticker_col="Ticker",
                ),
            )
            handle_table_emiten_selection(ev_lab, df_sym_disp, "tbl_lab_sym_select", ticker_col="Ticker")
