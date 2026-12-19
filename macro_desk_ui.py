"""
Institutional Indonesia Macro, Real-Time Regime & Monetary Policy Forecast Desk UI.

Renders Tab 4 of the Quant Terminal:
  1. Real-Time Indonesia Market Regime (IHSG ^JKSE GaussianHMM + EIDO offshore flow)
  2. Real-Time Indonesian Monetary Indicators (live Bank Indonesia & BPS)
  3. Forecast-Based Monetary Policy (Open-Economy Taylor Rule, Next-RDG probabilities,
     4-quarter trajectory chart, and dynamic policy-driven sector rotation with logos)
  4. Micro Fundamental Sector Tables (every emiten rendered with official logo)
"""

from __future__ import annotations

from typing import Any, Callable, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from emiten_dossier_ui import handle_table_emiten_selection
from ticker_logos import (
    build_logo_column_config,
    enrich_dataframe_with_logos,
    get_ticker_logo_url,
)


def _render_ihsg_regime_chart(regime_info: Dict[str, Any], style_fn: Callable) -> None:
    """Plot 180-day IHSG (^JKSE) price & moving averages shaded by real-time HMM regime."""
    hist_df = regime_info.get("history_df")
    if hist_df is None or hist_df.empty:
        st.caption("Data historis IHSG untuk visualisasi rezim belum tersedia.")
        return

    fig = go.Figure()

    # Highlight regime segments using subtle marker points / colored segments
    regime_colors = {
        "BULLISH": "#22C55E",
        "SIDEWAYS": "#D97706",
        "BEARISH": "#EF4444",
    }

    # Base continuous IHSG line (neutral slate)
    fig.add_trace(
        go.Scatter(
            x=hist_df.index,
            y=hist_df["Close"],
            mode="lines",
            name="IHSG (^JKSE)",
            line=dict(color="#64748B", width=1.4),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Colored overlay points per regime so transitions are crystal clear
    for key, label in [
        ("BULLISH", "Ekspansi (Risk-On)"),
        ("SIDEWAYS", "Konsolidasi (Netral)"),
        ("BEARISH", "Kontraksi (Risk-Off)"),
    ]:
        sub = hist_df[hist_df["Regime_Key"] == key]
        if not sub.empty:
            fig.add_trace(
                go.Scatter(
                    x=sub.index,
                    y=sub["Close"],
                    mode="markers",
                    name=label,
                    marker=dict(color=regime_colors[key], size=4.5, opacity=0.9),
                    hovertemplate="%{x|%d %b %Y}<br>IHSG: %{y:,.1f}<br>" + label + "<extra></extra>",
                )
            )

    if "MA_20" in hist_df.columns:
        fig.add_trace(
            go.Scatter(
                x=hist_df.index,
                y=hist_df["MA_20"],
                mode="lines",
                name="MA 20",
                line=dict(color="#60A5FA", width=1.3, dash="dot"),
            )
        )
    if "MA_50" in hist_df.columns:
        fig.add_trace(
            go.Scatter(
                x=hist_df.index,
                y=hist_df["MA_50"],
                mode="lines",
                name="MA 50",
                line=dict(color="#A78BFA", width=1.3, dash="dash"),
            )
        )

    style_fn(fig, title="Rezim pasar IHSG real-time (180 hari bursa — Gaussian HMM)", y_title="Indeks IHSG", height=350)
    st.plotly_chart(fig, width="stretch")


def _render_policy_forecast_chart(forecast_info: Dict[str, Any], style_fn: Callable) -> None:
    """Plot 4-quarter BI-Rate forecast path with Hawkish/Dovish band + inflation projection."""
    traj_df = forecast_info.get("trajectory_df")
    if traj_df is None or traj_df.empty:
        return

    fig = go.Figure()

    # Confidence band (Hawkish upper -> Dovish lower)
    fig.add_trace(
        go.Scatter(
            x=traj_df["Horizon"],
            y=traj_df["BI_Rate_Hawkish"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=traj_df["Horizon"],
            y=traj_df["BI_Rate_Dovish"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(59, 130, 246, 0.14)",
            name="Rentang Skenario (Dovish–Hawkish)",
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=traj_df["Horizon"],
            y=traj_df["BI_Rate_Base"],
            mode="lines+markers",
            name="Proyeksi BI-Rate (Base)",
            line=dict(color="#3B82F6", width=2.4),
            marker=dict(size=7, color="#60A5FA"),
            hovertemplate="%{x}<br>BI-Rate Base: %{y:.2f}%<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=traj_df["Horizon"],
            y=traj_df["Inflasi_Forecast"],
            mode="lines+markers",
            name="Proyeksi Inflasi IHK (%)",
            line=dict(color="#D97706", width=2.0, dash="dash"),
            marker=dict(size=6, color="#F59E0B"),
            hovertemplate="%{x}<br>Inflasi Forecast: %{y:.2f}%<extra></extra>",
        )
    )

    # BI inflation target midpoint reference line
    fig.add_hline(
        y=2.50,
        line=dict(color="#22C55E", width=1, dash="dot"),
        annotation_text="Target tengah inflasi BI (2.50%)",
        annotation_font=dict(size=10, color="#86EFAC"),
        annotation_position="bottom right",
    )

    style_fn(fig, title="Proyeksi jalur BI-Rate & inflasi 12 bulan ke depan", y_title="Persen (%)", height=330)
    st.plotly_chart(fig, width="stretch")


def _render_bi_history_chart(macro_info: Dict[str, Any], style_fn: Callable) -> None:
    """Plot official historical BI-Rate & IHK Inflation pulled live from bi.go.id."""
    bi_hist = macro_info.get("bi_rate_history") or []
    inf_hist = macro_info.get("inflation_history") or []
    if not bi_hist and not inf_hist:
        return

    fig = go.Figure()
    if bi_hist:
        df_bi = pd.DataFrame(bi_hist).iloc[::-1].reset_index(drop=True)
        fig.add_trace(
            go.Scatter(
                x=df_bi["Tanggal"],
                y=df_bi["BI_Rate"],
                mode="lines+markers",
                name="BI-Rate Resmi (%)",
                line=dict(color="#3B82F6", width=2.2, shape="hv"),
                marker=dict(size=6),
            )
        )
    if inf_hist:
        df_inf = pd.DataFrame(inf_hist).iloc[::-1].reset_index(drop=True)
        fig.add_trace(
            go.Scatter(
                x=df_inf["Tanggal"],
                y=df_inf["Inflasi"],
                mode="lines+markers",
                name="Inflasi IHK YoY (%)",
                line=dict(color="#22C55E", width=1.8),
                marker=dict(size=5),
            )
        )

    style_fn(fig, title="Riwayat resmi BI-Rate & inflasi IHK (sumber: Bank Indonesia)", y_title="Persen (%)", height=310)
    st.plotly_chart(fig, width="stretch")


def render_macro_desk(
    macro_info: Dict[str, Any],
    regime_info: Dict[str, Any],
    forecast_info: Dict[str, Any],
    style_fn: Callable,
    on_refresh_callback: Callable,
) -> None:
    """Render the complete Real-Time Indonesia Macro, Regime, and Policy Forecast Desk."""

    # ── Top bar ───────────────────────────────────────────────────────────────
    h_left, h_right = st.columns([3.2, 1], vertical_alignment="center")
    with h_left:
        st.subheader("Desk makro, rezim Indonesia & forecast moneter", anchor=False)
        st.caption(
            f"Sinkronisasi langsung: Bank Indonesia (BI-Rate, IHK, JISDOR, Devisa, M0/NFA), "
            f"World Bank API, serta pasar real-time (^JKSE, IDR=X, EIDO, US10Y, DXY). "
            f"Pembaruan terakhir: {macro_info['last_tick_time']}."
        )
    with h_right:
        if st.button("Perbarui data makro", icon=":material/sync:", type="secondary", width="stretch", key="tab4_sync_btn"):
            on_refresh_callback()

    # ── 1. REAL-TIME INDONESIA MARKET REGIME ──────────────────────────────────
    with st.container(border=True):
        r_head1, r_head2 = st.columns([2.5, 1.5], vertical_alignment="center")
        with r_head1:
            st.markdown("**1. Rezim pasar Indonesia real-time (IHSG & aliran modal asing)**")
        with r_head2:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.badge(
                    f"Rezim: {regime_info['regime_label']}",
                    color=regime_info.get("regime_badge_color", "orange"),
                    icon=":material/analytics:",
                )
                st.badge(
                    f"Skor Makro {macro_info['macro_score']}/100 · {macro_info['risk_status']}",
                    color=macro_info.get("risk_badge", "orange"),
                )

        rk1, rk2, rk3, rk4 = st.columns(4)
        rk1.metric(
            "IHSG (^JKSE)",
            f"{regime_info['ihsg_last']:,.2f}",
            delta=f"{regime_info['ihsg_change_pct']:+.2f}% harian",
            border=True,
            chart_data=regime_info.get("sparkline") or None,
            chart_type="line",
        )
        rk2.metric(
            "MSCI Indonesia (EIDO)",
            f"${macro_info['eido_price']:.2f}",
            delta=f"{macro_info['eido_change_pct']:+.2f}% offshore",
            border=True,
            chart_data=macro_info.get("eido_sparkline") or None,
            chart_type="line",
        )
        rk3.metric(
            "Volatilitas IHSG (20D)",
            f"{regime_info['ihsg_vol_20d_ann']:.1f}%",
            delta=f"20D Ret {regime_info['ihsg_ret_20d']:+.2f}%",
            border=True,
        )
        rk4.metric(
            "Jarak IHSG vs MA50",
            f"{regime_info['ihsg_vs_ma50_pct']:+.2f}%",
            delta=f"vs MA20 {regime_info['ihsg_vs_ma20_pct']:+.2f}%",
            border=True,
        )

        col_reg_chart, col_reg_prob = st.columns([2.4, 1.1])
        with col_reg_chart:
            _render_ihsg_regime_chart(regime_info, style_fn)
        with col_reg_prob:
            with st.container(border=True):
                st.markdown("**Distribusi probabilitas rezim (HMM)**")
                st.caption("Probabilitas posterior saat ini vs transisi 5 hari bursa (Markov P⁵).")

                prob_rows = pd.DataFrame(
                    [
                        {
                            "Rezim": "Ekspansi (Bullish)",
                            "Saat Ini (%)": regime_info["prob_bull"],
                            "Forecast 5H (%)": regime_info["next5d_prob_bull"],
                        },
                        {
                            "Rezim": "Konsolidasi (Netral)",
                            "Saat Ini (%)": regime_info["prob_sideways"],
                            "Forecast 5H (%)": regime_info["next5d_prob_sideways"],
                        },
                        {
                            "Rezim": "Kontraksi (Bearish)",
                            "Saat Ini (%)": regime_info["prob_bear"],
                            "Forecast 5H (%)": regime_info["next5d_prob_bear"],
                        },
                    ]
                )
                st.dataframe(
                    prob_rows,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Saat Ini (%)": st.column_config.ProgressColumn("Saat ini", min_value=0, max_value=100, format="%.1f%%"),
                        "Forecast 5H (%)": st.column_config.ProgressColumn("5H ke depan", min_value=0, max_value=100, format="%.1f%%"),
                    },
                )
                st.caption(
                    f"Mode strategi otomatis: **{regime_info['adaptive_config'].get('Mode', 'NETRAL')}** · "
                    f"Alokasi {regime_info['adaptive_config'].get('Alokasi', '60% Kelly')} · "
                    f"Stop-loss {regime_info['adaptive_config'].get('SL', '2x ATR')}."
                )
                st.caption(macro_info["risk_summary"])

    # ── 2. REAL-TIME INDONESIAN MONETARY INDICATORS ───────────────────────────
    with st.container(border=True):
        st.markdown("**2. Indikator moneter Indonesia real-time (Bank Indonesia & BPS)**")
        st.caption(macro_info.get("rdg_headline", ""))

        bi_delta_str = (
            f"{macro_info['bi_rate_delta_bps']:+d} bps ({macro_info['bi_rate_date']})"
            if macro_info.get("bi_rate_delta_bps", 0) != 0
            else f"Tetap ({macro_info['bi_rate_date']})"
        )
        inf_delta_str = f"{macro_info['inflation_delta']:+.2f}% MoM ({macro_info['inflation_date']})"

        row1_c1, row1_c2, row1_c3, row1_c4 = st.columns(4)
        row1_c1.metric(
            "BI-Rate (Resmi BI)",
            f"{macro_info['bi_rate']:.2f}%",
            delta=bi_delta_str,
            delta_color="inverse",
            border=True,
            help=f"Deposit Facility: {macro_info['deposit_facility']:.2f}% | Lending Facility: {macro_info['lending_facility']:.2f}%",
        )
        row1_c2.metric(
            "Inflasi IHK (YoY)",
            f"{macro_info['inflation']:.2f}%",
            delta=inf_delta_str,
            delta_color="inverse",
            border=True,
            help=f"Rentang target inflasi Bank Indonesia: {macro_info['inflation_target']}",
        )
        row1_c3.metric(
            "Real policy rate",
            f"{forecast_info['real_policy_rate']:+.2f}%",
            delta=f"Spread vs US10Y {forecast_info['bi_us10y_spread_bps']:+d} bps",
            border=True,
            help="Selisih BI-Rate dikurangi Inflasi IHK YoY; penyangga imbal hasil riil Rupiah.",
        )
        row1_c4.metric(
            "USD / IDR spot & JISDOR",
            f"Rp {macro_info['usd_idr']:,.0f}",
            delta=f"JISDOR Rp {macro_info['jisdor']:,.0f} ({macro_info['usd_change_%']:+.2f}%)",
            delta_color="inverse",
            border=True,
            chart_data=macro_info.get("usd_sparkline") or None,
            chart_type="line",
        )

        row2_c1, row2_c2, row2_c3, row2_c4 = st.columns(4)
        row2_c1.metric(
            "Cadangan devisa BI",
            f"${macro_info['cadangan_devisa']:.2f}B",
            delta=f"Posisi {macro_info['cadangan_devisa_date']}",
            delta_color="off",
            border=True,
        )
        row2_c2.metric(
            "Uang primer (M0 BI)",
            f"Rp {macro_info['m0_triliun']:,.1f}T",
            delta=f"{macro_info['m0_mom_pct']:+.2f}% MoM ({macro_info['moneter_period']})",
            border=True,
        )
        row2_c3.metric(
            "Aktiva luar negeri bersih",
            f"Rp {macro_info['nfa_triliun']:,.1f}T",
            delta=f"{macro_info['nfa_mom_pct']:+.2f}% MoM",
            border=True,
        )
        row2_c4.metric(
            "PDB riil & transaksi berjalan",
            f"{macro_info['wb_gdp_growth']:.2f}% YoY",
            delta=f"CA {macro_info['wb_current_account']:+.2f}% PDB (WB)",
            border=True,
        )

        # Compact global cross-market strip
        g1, g2, g3, g4, g5 = st.columns(5)
        g1.metric("US 10Y yield", f"{macro_info['us10y_yield']:.2f}%", delta=f"{macro_info['us10y_change_pct']:+.2f}%", delta_color="inverse", border=True)
        g2.metric("Indeks Dolar (DXY)", f"{macro_info['dxy']:.2f}", delta=f"{macro_info['dxy_change_pct']:+.2f}%", delta_color="inverse", border=True)
        g3.metric("Indeks VIX", f"{macro_info['vix']:.2f}", delta=f"{macro_info['vix_change_pct']:+.2f}%", delta_color="inverse", border=True)
        g4.metric("Minyak Brent", f"${macro_info['brent_oil']:.2f}", delta=f"{macro_info['brent_change_pct']:+.2f}%", border=True)
        g5.metric("Emas spot (COMEX)", f"${macro_info['gold_price']:,.1f}", delta=f"{macro_info['gold_change_pct']:+.2f}%", border=True)

        _render_bi_history_chart(macro_info, style_fn)

    # ── 3. FORECAST-BASED MONETARY POLICY ENGINE ──────────────────────────────
    with st.container(border=True):
        f_head1, f_head2 = st.columns([2.5, 1.5], vertical_alignment="center")
        with f_head1:
            st.markdown("**3. Kebijakan moneter berbasis forecast (Open-Economy Taylor Rule)**")
        with f_head2:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.badge(
                    f"Stance: {forecast_info['stance_short']}",
                    color=forecast_info.get("stance_color", "orange"),
                    icon=":material/trending_up:",
                )

        st.write(forecast_info["policy_narrative"])

        fc1, fc2, fc3, fc4 = st.columns(4)
        fc1.metric(
            "Taylor implied BI-Rate",
            f"{forecast_info['taylor_implied_rate']:.2f}%",
            delta=f"{forecast_info['rate_gap_bps']:+d} bps vs aktual",
            delta_color="inverse",
            border=True,
        )
        fc2.metric("Prob. RDG naik +25 bps", f"{forecast_info['prob_hike_25']:.1f}%", border=True)
        fc3.metric("Prob. RDG tahan (hold)", f"{forecast_info['prob_hold']:.1f}%", border=True)
        fc4.metric("Prob. RDG turun -25 bps", f"{forecast_info['prob_cut_25']:.1f}%", border=True)

        # Clean horizontal probability distribution bar
        p_h = forecast_info["prob_hike_25"]
        p_o = forecast_info["prob_hold"]
        p_c = forecast_info["prob_cut_25"]
        st.markdown(
            f"""
            <div style="margin: 6px 0 4px 0; font-size: 0.78rem; color: #8B95A5; display: flex; justify-content: space-between;">
                <span>Proyeksi RDG berikutnya: <b style="color:#E6EAF2;">{forecast_info['next_rdg_call']}</b></span>
                <span style="font-family:'JetBrains Mono',monospace;">
                    <span style="color:#EF4444;">Hike {p_h:.1f}%</span> ·
                    <span style="color:#D97706;">Hold {p_o:.1f}%</span> ·
                    <span style="color:#22C55E;">Cut {p_c:.1f}%</span>
                </span>
            </div>
            <div class="prob-bar-track">
                <div style="width:{p_h}%; background:#EF4444;"></div>
                <div style="width:{p_o}%; background:#D97706;"></div>
                <div style="width:{p_c}%; background:#22C55E;"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_fc_chart, col_fc_sec = st.columns([1.35, 1.65])
        with col_fc_chart:
            _render_policy_forecast_chart(forecast_info, style_fn)
        with col_fc_sec:
            st.markdown("**Rotasi sektor otomatis berbasis forecast kebijakan**")
            st.caption("Klik baris sektor untuk membuka dossier & opsi emiten pemimpin sektor.")
            sec_df = forecast_info["sector_policy_df"].copy()
            sec_df.insert(0, "Logo", sec_df["Lead_Ticker"].apply(get_ticker_logo_url))
            sec_disp = sec_df[["Logo", "Sektor", "Skor Kebijakan", "Stance", "Emiten Utama", "Transmisi Forecast"]]
            ev_rot = st.dataframe(
                sec_disp,
                hide_index=True,
                width="stretch",
                on_select="rerun",
                selection_mode="single-row",
                key="tbl_macro_rot_select",
                column_config={
                    "Logo": st.column_config.ImageColumn("Lead", width="small"),
                    "Skor Kebijakan": st.column_config.ProgressColumn("Skor", min_value=0, max_value=100, format="%d/100"),
                },
            )
            handle_table_emiten_selection(ev_rot, sec_df, "tbl_macro_rot_select", ticker_col="Lead_Ticker")

    # ── 4. MICRO FUNDAMENTAL SECTOR TABLES (WITH OFFICIAL EMITEN LOGOS) ───────
    with st.container(border=True):
        st.markdown("**4. Fundamental mikro per sektor & emiten BEI**")
        sec_tab1, sec_tab2, sec_tab3, sec_tab4, sec_tab5 = st.tabs([
            "Perbankan",
            "Tambang & Energi",
            "CPO & Agribisnis",
            "Konsumer & Telko",
            "Properti & Industri",
        ])

        def _render_sector_table(rows, note, tbl_key):
            df_sec = enrich_dataframe_with_logos(pd.DataFrame(rows), ticker_col="Ticker")
            ev_sec = st.dataframe(
                df_sec,
                hide_index=True,
                width="stretch",
                on_select="rerun",
                selection_mode="single-row",
                key=tbl_key,
                column_config=build_logo_column_config(ticker_col="Ticker"),
            )
            handle_table_emiten_selection(ev_sec, df_sec, tbl_key, ticker_col="Ticker")
            st.caption(f"{note} · Klik baris emiten untuk membuka dossier prospek & opsi keputusan.")

        with sec_tab1:
            _render_sector_table(
                [
                    {"Ticker": "BBCA.JK", "Nama Emiten": "Bank Central Asia", "P/E": "13.2x", "P/BV": "3.1x", "ROE": "21.8%", "NIM": "5.8%", "NPL": "1.9%", "Stance": "ACCUMULATE"},
                    {"Ticker": "BMRI.JK", "Nama Emiten": "Bank Mandiri", "P/E": "10.5x", "P/BV": "2.1x", "ROE": "20.4%", "NIM": "5.4%", "NPL": "1.2%", "Stance": "BUY"},
                    {"Ticker": "BBRI.JK", "Nama Emiten": "Bank Rakyat Indonesia", "P/E": "11.8x", "P/BV": "2.3x", "ROE": "19.2%", "NIM": "6.4%", "NPL": "2.8%", "Stance": "BUY"},
                    {"Ticker": "BBNI.JK", "Nama Emiten": "Bank Negara Indonesia", "P/E": "8.9x", "P/BV": "1.2x", "ROE": "15.1%", "NIM": "4.6%", "NPL": "2.1%", "Stance": "BUY"},
                ],
                f"Transmisi kebijakan BI: BI-Rate {macro_info['bi_rate']:.2f}% (real rate {forecast_info['real_policy_rate']:+.2f}%) mendukung bank berbiaya dana murah (CASA kuat) dengan kualitas kredit terjaga.",
                "tbl_sec_bank",
            )

        with sec_tab2:
            _render_sector_table(
                [
                    {"Ticker": "PTBA.JK", "Nama Emiten": "Bukit Asam", "P/E": "6.8x", "P/BV": "1.5x", "ROE": "22.5%", "Div Yield": "12.4%", "Cash Cost": "$58/t", "Stance": "OVERWEIGHT"},
                    {"Ticker": "ADRO.JK", "Nama Emiten": "Alamtri Resources", "P/E": "5.2x", "P/BV": "1.1x", "ROE": "24.1%", "Div Yield": "14.2%", "Cash Cost": "$48/t", "Stance": "BUY"},
                    {"Ticker": "AMMN.JK", "Nama Emiten": "Amman Mineral", "P/E": "28.4x", "P/BV": "5.8x", "ROE": "18.9%", "Div Yield": "0.8%", "Cash Cost": "$1.2/lb", "Stance": "ACCUMULATE"},
                    {"Ticker": "BREN.JK", "Nama Emiten": "Barito Renewables", "P/E": "85.2x", "P/BV": "18.4x", "ROE": "25.6%", "Div Yield": "0.3%", "Cash Cost": "-", "Stance": "HOLD"},
                ],
                f"Katalis eksternal: Brent ${macro_info['brent_oil']:.1f}/bbl, proxy batu bara ${macro_info['coal_price']:.1f}, dan kurs USD/IDR Rp {macro_info['usd_idr']:,.0f} menjadi lindung nilai alami eksportir.",
                "tbl_sec_mining",
            )

        with sec_tab3:
            _render_sector_table(
                [
                    {"Ticker": "AALI.JK", "Nama Emiten": "Astra Agro Lestari", "P/E": "9.4x", "P/BV": "0.7x", "ROE": "8.2%", "Div Yield": "5.6%", "DER": "0.2x", "Stance": "OVERWEIGHT"},
                    {"Ticker": "LSIP.JK", "Nama Emiten": "PP London Sumatra", "P/E": "8.1x", "P/BV": "0.6x", "ROE": "7.9%", "Div Yield": "6.1%", "DER": "0.0x", "Stance": "BUY"},
                    {"Ticker": "TAPG.JK", "Nama Emiten": "Triputra Agro Persada", "P/E": "7.2x", "P/BV": "1.3x", "ROE": "18.4%", "Div Yield": "7.2%", "DER": "0.3x", "Stance": "BUY"},
                ],
                f"Katalis agribisnis: Proxy CPO {macro_info['cpo_price']:,.0f} MYR dan pendapatan berbasis ekspor USD memperkuat margin bersih emiten perkebunan.",
                "tbl_sec_cpo",
            )

        with sec_tab4:
            _render_sector_table(
                [
                    {"Ticker": "TLKM.JK", "Nama Emiten": "Telkom Indonesia", "P/E": "12.4x", "P/BV": "2.2x", "ROE": "17.8%", "Gross Margin": "68.2%", "Rev Growth": "+4.8%", "Stance": "BUY"},
                    {"Ticker": "ICBP.JK", "Nama Emiten": "Indofood CBP", "P/E": "14.1x", "P/BV": "2.8x", "ROE": "19.5%", "Gross Margin": "36.4%", "Rev Growth": "+6.2%", "Stance": "BUY"},
                    {"Ticker": "AMRT.JK", "Nama Emiten": "Sumber Alfaria Trijaya", "P/E": "26.8x", "P/BV": "6.5x", "ROE": "26.1%", "Gross Margin": "21.5%", "Rev Growth": "+10.4%", "Stance": "ACCUMULATE"},
                ],
                f"Daya beli domestik: Inflasi IHK {macro_info['inflation']:.2f}% ({macro_info['inflation_date']}) yang terkendali dalam target BI menopang margin sektor defensif.",
                "tbl_sec_cons",
            )

        with sec_tab5:
            _render_sector_table(
                [
                    {"Ticker": "SMRA.JK", "Nama Emiten": "Summarecon Agung", "P/E": "11.2x", "P/BV": "1.1x", "ROE": "9.8%", "Pre-Sales": "+14.2%", "Sensitivitas BI": "Tinggi", "Stance": "SELECTIVE" if forecast_info["stance_short"] == "HAWKISH" else "BUY"},
                    {"Ticker": "CTRA.JK", "Nama Emiten": "Ciputra Development", "P/E": "10.8x", "P/BV": "1.2x", "ROE": "11.4%", "Pre-Sales": "+16.8%", "Sensitivitas BI": "Tinggi", "Stance": "SELECTIVE" if forecast_info["stance_short"] == "HAWKISH" else "BUY"},
                    {"Ticker": "BSDE.JK", "Nama Emiten": "Bumi Serpong Damai", "P/E": "9.6x", "P/BV": "0.7x", "ROE": "8.9%", "Pre-Sales": "+11.5%", "Sensitivitas BI": "Tinggi", "Stance": "SELECTIVE" if forecast_info["stance_short"] == "HAWKISH" else "ACCUMULATE"},
                ],
                f"Sensitivitas suku bunga: Dengan probabilitas pemangkasan BI-Rate {forecast_info['prob_cut_25']:.1f}% pada RDG berikutnya, pendekatan selektif pada neraca kas kuat direkomendasikan.",
                "tbl_sec_prop",
            )
