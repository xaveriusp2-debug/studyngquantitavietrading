"""
Interactive Clickable Emiten Dossier Dialog & User Decision Workbench UI.

Clicking any emiten row in any dataframe, any card action button, or the global
ticker search opens this modal dialog showing:
  1. Live Company Prospect & Operating Performance Summary (fundamentals + technicals + mini chart)
  2. Next Corporate Strategic Decisions / Scenarios for the issuer
  3. Multiple Concrete Action Options with full user control over prices, lot size,
     portfolio execution, trailing-stop/close management, and personal decision logging.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from emiten_dossier_engine import (
    build_decision_options_for_dossier,
    fetch_emiten_dossier,
    load_decision_log,
    save_decision_entry,
)
from kompas_quant_engine import BEI_BUY_FEE, BEI_SELL_FEE, compute_nett_return_pct
from macro_indonesia_engine import WIB_TZ
from ticker_logos import clean_idx_code, render_ticker_logo_html


@st.cache_data(ttl=900, show_spinner=False)
def _cached_fetch_emiten_dossier(
    ticker: str,
    bi_rate: float,
    inflation: float,
    usd_idr: float,
    macro_score: int,
    regime_key: str,
    stance_short: str,
) -> Dict[str, Any]:
    macro_stub = {
        "bi_rate": bi_rate,
        "inflation": inflation,
        "usd_idr": usd_idr,
        "macro_score": macro_score,
    }
    regime_stub = {"regime_key": regime_key}
    forecast_stub = {"stance_short": stance_short}
    return fetch_emiten_dossier(ticker, macro_stub, regime_stub, forecast_stub)


def request_open_emiten_dossier(ticker: str) -> None:
    """Queue the Emiten Dossier dialog to open on the current rerun."""
    if not ticker:
        return
    sym = str(ticker).strip().upper()
    if not sym.endswith(".JK") and not sym.startswith("^"):
        sym = f"{sym}.JK"
    st.session_state["active_dossier_ticker"] = sym
    st.session_state["open_dossier_modal"] = True


def handle_table_emiten_selection(
    event: Any,
    df_displayed: pd.DataFrame,
    state_key: str,
    ticker_col: str = "Ticker",
) -> None:
    """
    Detect a new single-row click in an st.dataframe(..., on_select='rerun')
    and open the clicked emiten's Dossier dialog without infinite re-opening.
    """
    if event is None or df_displayed is None or df_displayed.empty or ticker_col not in df_displayed.columns:
        return
    rows = event.selection.rows if hasattr(event, "selection") and event.selection else []
    mem_key = f"_last_row_sel_{state_key}"
    prev_sel = st.session_state.get(mem_key)

    if not rows:
        st.session_state[mem_key] = None
        return

    row_idx = int(rows[0])
    if prev_sel != row_idx and 0 <= row_idx < len(df_displayed):
        st.session_state[mem_key] = row_idx
        clicked_ticker = str(df_displayed.iloc[row_idx][ticker_col])
        request_open_emiten_dossier(clicked_ticker)


def _fmt_metric_or_na(val: Optional[float], suffix: str = "", prefix: str = "", signed: bool = False) -> str:
    if val is None:
        return "N/A"
    fmt = f"{val:+.1f}" if signed else f"{val:,.2f}" if abs(val) < 100 else f"{val:,.1f}"
    return f"{prefix}{fmt}{suffix}"


def _render_mini_price_chart(dossier: Dict[str, Any], style_fn: Callable) -> None:
    df_h = dossier.get("history_df")
    if df_h is None or df_h.empty:
        return
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_h.index,
            y=df_h["Close"].squeeze(),
            name="Harga",
            line=dict(color="#E6EAF2", width=1.8),
        )
    )
    if "SMA_Mid" in df_h.columns:
        fig.add_trace(
            go.Scatter(
                x=df_h.index,
                y=df_h["SMA_Mid"],
                name="SMA 20",
                line=dict(color="#3B82F6", width=1.2, dash="dot"),
            )
        )
    if "SMA_Trend" in df_h.columns:
        fig.add_trace(
            go.Scatter(
                x=df_h.index,
                y=df_h["SMA_Trend"],
                name="SMA 100",
                line=dict(color="#8B5CF6", width=1.3, dash="dash"),
            )
        )
    if "BB_Lower_K" in df_h.columns:
        fig.add_trace(
            go.Scatter(
                x=df_h.index,
                y=df_h["BB_Lower_K"],
                name="Lower BB",
                line=dict(color="#22C55E", width=1.0, dash="dot"),
            )
        )
    style_fn(fig, title=f"Pergerakan harga 6 bulan — {dossier['code']}", y_title="Rp", height=235)
    st.plotly_chart(fig, width="stretch")


@st.dialog("Dossier emiten, prospek & keputusan", width="large")
def show_emiten_dossier_dialog(
    ticker: str,
    macro_info: Dict[str, Any],
    regime_info: Dict[str, Any],
    forecast_info: Dict[str, Any],
    df_journal: pd.DataFrame,
    save_journal_fn: Callable,
    style_fn: Callable,
) -> None:
    """Modal dialog displaying live fundamentals, corporate scenarios, and user decision controls."""
    with st.spinner(f"Memuat fundamental & prospek real-time {clean_idx_code(ticker)}..."):
        dossier = _cached_fetch_emiten_dossier(
            ticker=ticker,
            bi_rate=float(macro_info.get("bi_rate", 6.25)),
            inflation=float(macro_info.get("inflation", 3.01)),
            usd_idr=float(macro_info.get("usd_idr", 16500.0)),
            macro_score=int(macro_info.get("macro_score", 50)),
            regime_key=str(regime_info.get("regime_key", "SIDEWAYS")),
            stance_short=str(forecast_info.get("stance_short", "NETRAL")),
        )

    code = dossier["code"]
    fund = dossier["fund"]
    dual = dossier["dual_info"]
    wf = dossier["wf_stats"]
    chg_cls = "up" if dossier["daily_chg"] >= 0 else "down"

    # Check if user already holds an OPEN position in this emiten
    open_match = (
        df_journal[(df_journal["Status"] == "OPEN") & (df_journal["Ticker"] == dossier["ticker"])]
        if (df_journal is not None and not df_journal.empty)
        else pd.DataFrame()
    )
    has_open = not open_match.empty
    open_pos_info = open_match.iloc[-1].to_dict() if has_open else None

    # ── 1. ISSUER HEADER WITH LOGO & BADGES ───────────────────────────────────
    st.markdown(
        f"""
        <div class="emiten-row" style="margin-bottom:8px;">
            <div class="emiten-id">
                {render_ticker_logo_html(dossier['ticker'], size=44)}
                <div>
                    <div class="emiten-code" style="font-size:1.22rem;">{code} · {dossier['long_name']}</div>
                    <div class="emiten-name" style="max-width:520px;">{dossier['sector']} — {dossier['industry']} · Data {dossier['fetched_at']}</div>
                </div>
            </div>
            <div class="emiten-price" style="font-size:1.25rem;">
                Rp {dossier['last_close']:,.0f}
                <div class="level-val {chg_cls}" style="font-size:0.82rem;">{dossier['daily_chg']:+.2f}% harian</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(horizontal=True):
        f_col = "green" if dossier["fund_score"] >= 68 else ("orange" if dossier["fund_score"] >= 48 else "red")
        st.badge(f"Skor Fundamental {dossier['fund_score']}/100", color=f_col, icon=":material/fact_check:")
        st.badge(f"Valuasi: {dossier['valuation_label']}", color="blue")
        st.badge(f"Setup: {dual['engine_type']}", color="green" if dual["signal_active"] else "gray")
        if has_open:
            st.badge("Sedang Dipegang di Portofolio", color="orange", icon=":material/account_balance_wallet:")

    # ── 2. SUMMARY PROSPEK KINERJA PERUSAHAAN SEKARANG ────────────────────────
    with st.container(border=True):
        st.markdown("**Ringkasan prospek & kinerja perusahaan saat ini**")
        st.write(dossier["current_prospect_summary"])

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Market Cap", _fmt_metric_or_na(fund["market_cap_t"], " T", "Rp "), border=True)
        k2.metric("P/E · P/BV", _fmt_metric_or_na(fund["pe_trailing"], "x"), delta=f"PBV {_fmt_metric_or_na(fund['pbv'], 'x')}", delta_color="off", border=True)
        k3.metric("ROE", _fmt_metric_or_na(fund["roe_pct"], "%"), delta=f"NPM {_fmt_metric_or_na(fund['net_margin_pct'], '%')}", delta_color="off", border=True)
        k4.metric("Rev / Laba YoY", _fmt_metric_or_na(fund["rev_growth_pct"], "%", signed=True), delta=f"Laba {_fmt_metric_or_na(fund['earn_growth_pct'], '%', signed=True)}", delta_color="off", border=True)
        k5.metric("Dividen · DER", _fmt_metric_or_na(fund["div_yield_pct"], "%"), delta=f"DER {_fmt_metric_or_na(fund['der_pct'], '%')}", delta_color="off", border=True)
        k6.metric("Return 1B / 3B", f"{dossier['ret_1m']:+.1f}%", delta=f"3B {dossier['ret_3m']:+.1f}% · 52W {dossier['pos_52w'] or 0:.0f}%", delta_color="off", border=True)

        _render_mini_price_chart(dossier, style_fn)

    # ── 3. ARAH & KEPUTUSAN KORPORASI EMITEN SELANJUTNYA ──────────────────────
    with st.container(border=True):
        st.markdown("**Prospek arah & kemungkinan keputusan korporasi emiten selanjutnya**")
        st.caption(
            f"Disintesis dari neraca kas/utang, margin, sektor {dossier['sector']}, serta proyeksi kebijakan "
            f"BI-Rate {macro_info.get('bi_rate', 6.25):.2f}% ({forecast_info.get('stance_short', 'NETRAL')})."
        )
        scenarios = dossier["corporate_scenarios"]
        sc_cols = st.columns(len(scenarios))
        for idx_sc, sc in enumerate(scenarios):
            with sc_cols[idx_sc]:
                with st.container(border=True):
                    st.markdown(f"**{idx_sc + 1}. {sc['keputusan']}**")
                    st.caption(f"Peluang: **{sc['probabilitas']}**")
                    st.markdown(f"<div style='font-size:0.8rem; color:#CBD5E1; margin-bottom:6px;'><b>Pemicu:</b> {sc['pemicu']}</div>", unsafe_allow_html=True)
                    st.markdown(f"<div style='font-size:0.8rem; color:#86EFAC; margin-bottom:6px;'><b>Dampak:</b> {sc['dampak']}</div>", unsafe_allow_html=True)
                    st.markdown(f"<div style='font-size:0.78rem; color:#8B95A5;'><b>Pantau:</b> {sc['pantauan']}</div>", unsafe_allow_html=True)

    # ── 4. OPSI KEPUTUSAN ANDA (FULL USER CHOICE) ─────────────────────────────
    options = build_decision_options_for_dossier(dossier, has_open_position=has_open, open_pos_info=open_pos_info)
    option_labels = [o["judul"] for o in options]

    with st.container(border=True):
        st.markdown("**Pilih keputusan Anda untuk emiten ini**")
        st.caption("Semua opsi di bawah hanyalah skenario terstruktur — Anda bebas mengubah level harga, lot, dan memilih sendiri tindakan yang ingin dijalankan.")

        chosen_label = st.radio(
            "Opsi keputusan yang tersedia",
            option_labels,
            index=0,
            key=f"dossier_opt_{code}",
            label_visibility="collapsed",
        )
        chosen_opt = next(o for o in options if o["judul"] == chosen_label)

        # Show structured rationale for selected option
        st.markdown(
            f"""
            <div style="background:#0B0E14; border:1px solid #1F2633; border-radius:6px; padding:12px 14px; margin:8px 0 12px 0; font-size:0.83rem;">
                <div style="color:#E6EAF2; margin-bottom:4px;"><b>Rencana:</b> {chosen_opt['ringkasan']}</div>
                <div style="color:#86EFAC; margin-bottom:4px;"><b>Cocok bila:</b> {chosen_opt['cocok_bila']}</div>
                <div style="color:#FCA5A5;"><b>Catatan risiko:</b> {chosen_opt['risiko']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # User-editable parameters (full autonomy)
        ed1, ed2, ed3, ed4 = st.columns(4)
        with ed1:
            user_entry = st.number_input(
                "Harga Entry / Pemicu (Rp)",
                min_value=1.0,
                value=float(max(1.0, chosen_opt["entry"])),
                step=10.0,
                key=f"dos_entry_{code}_{chosen_opt['key']}",
            )
        with ed2:
            user_tp = st.number_input(
                "Target TP (Rp)",
                min_value=1.0,
                value=float(max(1.0, chosen_opt["tp"])),
                step=10.0,
                key=f"dos_tp_{code}_{chosen_opt['key']}",
            )
        with ed3:
            user_sl = st.number_input(
                "Stop Loss / Trail (Rp)",
                min_value=1.0,
                value=float(max(1.0, chosen_opt["sl"])),
                step=10.0,
                key=f"dos_sl_{code}_{chosen_opt['key']}",
            )
        with ed4:
            user_lots = st.number_input(
                "Jumlah Lot (1 lot = 100 lbr)",
                min_value=1,
                max_value=100000,
                value=10,
                step=1,
                key=f"dos_lot_{code}_{chosen_opt['key']}",
            )

        scenario_titles = [s["keputusan"] for s in scenarios]
        watched_scenario = st.selectbox(
            "Skenario keputusan emiten yang paling Anda pantau",
            scenario_titles,
            key=f"dos_sc_{code}",
        )
        user_note = st.text_input(
            "Catatan & rencana pribadi Anda (mis. apa yang akan dilakukan jika harga tembus/turun)",
            placeholder="Contoh: Masuk 50% dulu, tambah 50% bila RUPS setujui dividen / breakout resistance...",
            key=f"dos_note_{code}",
        )

        # Live Nett Fee preview
        est_value = user_entry * user_lots * 100
        est_rrr = (user_tp - user_entry) / max(1.0, user_entry - user_sl) if user_entry > user_sl else 0.0
        est_nett_up = compute_nett_return_pct(user_entry, user_tp)
        est_nett_dn = compute_nett_return_pct(user_entry, user_sl)
        st.caption(
            f"Nilai order ({user_lots} lot): **Rp {est_value:,.0f}** · "
            f"Estimasi Nett Upside: **{est_nett_up:+.1f}%** · Nett Risiko: **{est_nett_dn:.1f}%** · "
            f"RRR: **1 : {est_rrr:.2f}** (sudah memperhitungkan fee BEI 0,46%)."
        )

        act1, act2 = st.columns([2, 1])
        with act1:
            confirm_btn = st.button(
                "Simpan & jalankan pilihan saya",
                icon=":material/check_circle:",
                type="primary",
                width="stretch",
                key=f"dos_confirm_{code}",
            )
        with act2:
            if st.button("Tutup", width="stretch", key=f"dos_close_{code}"):
                st.session_state["open_dossier_modal"] = False
                st.rerun()

        if confirm_btn:
            now_str = datetime.now(WIB_TZ).strftime("%Y-%m-%d %H:%M")
            today_str = datetime.now(WIB_TZ).strftime("%Y-%m-%d")
            action_type = chosen_opt["tipe_aksi"]
            vol_shares = float(user_lots * 100)

            # Execute chosen portfolio action if requested
            if action_type == "DEPLOY_PORTFOLIO":
                new_trade = {
                    "ID": f"USER-{datetime.now(WIB_TZ).strftime('%H%M%S')}-{code}",
                    "Tanggal Entry": today_str,
                    "Tanggal Exit": "-",
                    "Ticker": dossier["ticker"],
                    "Tipe": "LONG",
                    "Status": "OPEN",
                    "Harga Entry": float(user_entry),
                    "Target TP": float(user_tp),
                    "Stop Loss": float(user_sl),
                    "Harga Closing/Exit": float(dossier["last_close"]),
                    "Volume": vol_shares,
                    "PnL (Rp)": 0.0,
                    "Keterangan Sistem": f"Pilihan User: {chosen_opt['key']}" + (f" | {user_note}" if user_note else ""),
                    "Sesuai Rule?": "Ya",
                }
                df_updated = pd.concat([df_journal, pd.DataFrame([new_trade])], ignore_index=True)
                save_journal_fn(df_updated)
                status_dec = "DIEKSEKUSI KE PORTOFOLIO"
            elif action_type == "UPDATE_TRAIL_SL" and has_open:
                df_updated = df_journal.copy()
                mask = (df_updated["Status"] == "OPEN") & (df_updated["Ticker"] == dossier["ticker"])
                df_updated.loc[mask, "Stop Loss"] = float(user_sl)
                df_updated.loc[mask, "Target TP"] = float(user_tp)
                df_updated.loc[mask, "Keterangan Sistem"] = f"Trailing SL User (Rp {user_sl:,.0f})"
                save_journal_fn(df_updated)
                status_dec = "TRAILING SL DIPERBARUI"
            elif action_type == "CLOSE_POSITION" and has_open:
                df_updated = df_journal.copy()
                mask = (df_updated["Status"] == "OPEN") & (df_updated["Ticker"] == dossier["ticker"])
                for r_i in df_updated[mask].index:
                    e_px = float(df_updated.at[r_i, "Harga Entry"])
                    v_sh = float(df_updated.at[r_i, "Volume"])
                    exit_px = float(dossier["last_close"])
                    nett_pnl = (exit_px * v_sh * (1.0 - BEI_SELL_FEE)) - (e_px * v_sh * (1.0 + BEI_BUY_FEE))
                    df_updated.at[r_i, "Status"] = "CLOSED"
                    df_updated.at[r_i, "Tanggal Exit"] = today_str
                    df_updated.at[r_i, "Harga Closing/Exit"] = exit_px
                    df_updated.at[r_i, "PnL (Rp)"] = round(nett_pnl, 0)
                    df_updated.at[r_i, "Keterangan Sistem"] = f"Tutup Manual User" + (f" | {user_note}" if user_note else "")
                save_journal_fn(df_updated)
                status_dec = "POSISI DITUTUP"
            elif action_type == "WATCHLIST_PLAN":
                status_dec = "WATCHLIST / RENCANA ORDER"
            else:
                status_dec = "DILEWATI (PASS)"

            save_decision_entry(
                {
                    "ID": f"DEC-{datetime.now(WIB_TZ).strftime('%Y%m%d-%H%M%S')}-{code}",
                    "Waktu": now_str,
                    "Ticker": dossier["ticker"],
                    "Emiten": dossier["long_name"],
                    "Opsi Dipilih": chosen_opt["judul"],
                    "Tipe Aksi": action_type,
                    "Harga Saat Keputusan": dossier["last_close"],
                    "Target Entry / Pemicu": user_entry,
                    "Target TP": user_tp,
                    "Stop Loss": user_sl,
                    "Skenario Korporasi Dipantau": watched_scenario,
                    "Catatan Pengguna": user_note or "-",
                    "Status": status_dec,
                }
            )
            st.session_state["open_dossier_modal"] = False
            st.toast(f"Keputusan untuk {code} ({status_dec}) berhasil disimpan.", icon=":material/check_circle:")
            st.rerun()
