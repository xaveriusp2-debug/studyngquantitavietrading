"""
Live Emiten Dossier, Company Performance Prospect & Decision Options Engine.

Given any IDX ticker (e.g., 'BBCA.JK'), fetches real-time fundamentals (Yahoo Finance),
1-year OHLCV technical & Dual-Engine confluence, Walk-Forward OOS reliability,
corporate strategic outlook (next likely issuer decisions), and tailored investor
decision options so the user has full control over every action.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from kompas_quant_engine import (
    BEI_BUY_FEE,
    BEI_SELL_FEE,
    compute_dual_engine_indicators,
    compute_nett_return_pct,
    detect_latest_dual_engine_setup,
    evaluate_symbol_walkforward,
)
from macro_indonesia_engine import WIB_TZ
from ticker_logos import clean_idx_code, get_emiten_name

DECISION_LOG_FILE = "emiten_decisions_v1.csv"
_DECISION_COLS = [
    "ID",
    "Waktu",
    "Ticker",
    "Emiten",
    "Opsi Dipilih",
    "Tipe Aksi",
    "Harga Saat Keputusan",
    "Target Entry / Pemicu",
    "Target TP",
    "Stop Loss",
    "Skenario Korporasi Dipantau",
    "Catatan Pengguna",
    "Status",
]


def load_decision_log() -> pd.DataFrame:
    if os.path.exists(DECISION_LOG_FILE):
        try:
            df = pd.read_csv(DECISION_LOG_FILE)
            for c in _DECISION_COLS:
                if c not in df.columns:
                    df[c] = ""
            return df[_DECISION_COLS]
        except Exception as exc:
            logging.warning("Failed reading decision log: %s", exc)
    return pd.DataFrame(columns=_DECISION_COLS)


def save_decision_entry(entry: Dict[str, Any]) -> pd.DataFrame:
    df = load_decision_log()
    row = {c: entry.get(c, "") for c in _DECISION_COLS}
    df = pd.concat([pd.DataFrame([row]), df], ignore_index=True)
    df.to_csv(DECISION_LOG_FILE, index=False)
    return df


def _fmt_pct_ratio(val: Optional[float], already_pct_threshold: float = 1.5) -> Optional[float]:
    if val is None or not np.isfinite(val):
        return None
    v = float(val)
    return round(v if abs(v) > already_pct_threshold else v * 100.0, 2)


def _safe_float(val: Any) -> Optional[float]:
    try:
        if val is None:
            return None
        f = float(val)
        return f if np.isfinite(f) else None
    except Exception:
        return None


def _build_corporate_outlook_scenarios(
    code: str,
    sector: str,
    industry: str,
    fund: Dict[str, Any],
    macro_info: Dict[str, Any],
    forecast_info: Dict[str, Any],
) -> List[Dict[str, str]]:
    """
    Generate realistic upcoming corporate decision scenarios for the issuer based on
    live balance sheet, profitability, dividend yield, sector, and Indonesia macro policy.
    """
    sec_low = f"{sector} {industry}".lower()
    roe = fund.get("roe_pct")
    rev_g = fund.get("rev_growth_pct")
    earn_g = fund.get("earn_growth_pct")
    div_y = fund.get("div_yield_pct")
    der = fund.get("der_pct")
    cash_t = fund.get("total_cash_t")
    debt_t = fund.get("total_debt_t")
    bi_rate = float(macro_info.get("bi_rate", 6.25))
    usd_idr = float(macro_info.get("usd_idr", 16500.0))
    stance = str(forecast_info.get("stance_short", "NETRAL"))

    scenarios: List[Dict[str, str]] = []

    # 1. Capital Allocation: Dividend / Buyback vs Reinvestment
    if (div_y is not None and div_y >= 4.0) or (cash_t and debt_t is not None and cash_t > debt_t):
        scenarios.append(
            {
                "keputusan": "Distribusi Dividen Tinggi / Program Buyback Saham",
                "probabilitas": "Tinggi" if (div_y or 0) >= 5.0 else "Menengah",
                "pemicu": (
                    f"Dividend yield {div_y:.2f}% " if div_y else "Posisi kas bersih kuat "
                ) + (f"dengan kas Rp {cash_t:,.1f}T vs utang Rp {debt_t:,.1f}T." if cash_t and debt_t is not None else "dan arus kas operasional solid."),
                "dampak": "Positif untuk floor harga (dividend cushion) & menarik akumulasi investor institusi jangka menengah.",
                "pantauan": "Pengumuman jadwal RUPS Tahunan, payout ratio, serta rencana buyback bila P/BV terdiskon.",
            }
        )
    else:
        scenarios.append(
            {
                "keputusan": "Retensi Laba untuk Ekspansi Capex / Pertumbuhan Organik",
                "probabilitas": "Menengah–Tinggi",
                "pemicu": (
                    f"Pertumbuhan pendapatan {rev_g:+.1f}% YoY" if rev_g is not None else "Kebutuhan investasi aset produktif"
                ) + " menuntut alokasi modal untuk memperluas pangsa pasar.",
                "dampak": "Katalis re-rating valuasi jika ROIC/ROE mampu bertahan tinggi; jangka pendek dividen cenderung moderat.",
                "pantauan": "Realisasi penyerapan capex kuartalan dan tren margin operasional.",
            }
        )

    # 2. Sector-specific strategic decision under live Indonesia Macro Regime
    if any(k in sec_low for k in ("bank", "financial")):
        scenarios.append(
            {
                "keputusan": "Penyesuaian Suku Bunga Kredit & Efisiensi Cost of Fund (CASA)",
                "probabilitas": "Tinggi",
                "pemicu": f"BI-Rate aktual {bi_rate:.2f}% dengan stance forecast {stance} menekan biaya dana pasar uang.",
                "dampak": "Bank dengan rasio CASA dominan mempertahankan NIM stabil; bank berbiaya dana mahal rentan kompresi margin.",
                "pantauan": "Rasio NIM kuartalan, pertumbuhan kredit segmen korporasi/UMKM, dan tren CKPN/NPL.",
            }
        )
    elif any(k in sec_low for k in ("energy", "coal", "oil", "gas", "mining", "metal", "basic", "material")):
        scenarios.append(
            {
                "keputusan": "Hilirisasi, Diversifikasi Aset Non-Komoditas & Optimalisasi Ekspor USD",
                "probabilitas": "Tinggi",
                "pemicu": f"Kurs USD/IDR di Rp {usd_idr:,.0f} memberi windfall pendapatan USD sekaligus tuntutan transisi energi.",
                "dampak": "Margin kas jangka pendek terjaga; ekspansi smelter/energi baru menentukan kelanjutan valuasi jangka panjang.",
                "pantauan": "Volume produksi/stripping ratio, kontrak harga jual rata-rata (ASP), dan progres proyek hilirisasi.",
            }
        )
    elif any(k in sec_low for k in ("real estate", "property", "construction", "industrial")):
        scenarios.append(
            {
                "keputusan": "Peluncuran Klaster Baru & Strategi Pendanaan di Tengah Suku Bunga Ketat",
                "probabilitas": "Menengah–Tinggi",
                "pemicu": f"Sensitivitas KPR terhadap BI-Rate {bi_rate:.2f}% ({stance}) dan perpanjangan insentif properti.",
                "dampak": "Marketing sales cepat berakselerasi bila probabilitas pemangkasan BI-Rate meningkat; waspadai beban bunga utang.",
                "pantauan": "Realisasi pre-sales kuartalan, rasio recurring income, dan profil jatuh tempo obligasi.",
            }
        )
    elif any(k in sec_low for k in ("consumer", "food", "retail", "health", "communication", "telecom")):
        scenarios.append(
            {
                "keputusan": "Penyesuaian Harga Jual (ASP) & Ekspansi Margin Operasional",
                "probabilitas": "Tinggi",
                "pemicu": f"Inflasi IHK domestik {macro_info.get('inflation', 3.0):.2f}% dan tekanan bahan baku impor saat USD/IDR Rp {usd_idr:,.0f}.",
                "dampak": "Emiten dengan pricing power kuat mampu menjaga gross margin; persaingan ketat dapat menekan pertumbuhan volume.",
                "pantauan": "Same-store sales growth (SSSG) / ARPU, gross margin kuartalan, dan efisiensi opex.",
            }
        )
    else:
        scenarios.append(
            {
                "keputusan": "Optimalisasi Efisiensi Operasional & Ekspansi Pasar Inti",
                "probabilitas": "Menengah",
                "pemicu": f"Dinamika biaya modal (BI-Rate {bi_rate:.2f}%) dan nilai tukar Rp {usd_idr:,.0f}.",
                "dampak": "Menentukan keberlanjutan pertumbuhan laba bersih dalam 2–4 kuartal ke depan.",
                "pantauan": "Rilis laporan keuangan kuartalan, pertumbuhan EBITDA, dan panduan manajemen (guidance).",
            }
        )

    # 3. Balance Sheet / Corporate Action Risk (Deleveraging / Refinancing / M&A)
    if (der is not None and der > 110.0) or (earn_g is not None and earn_g < -10.0):
        scenarios.append(
            {
                "keputusan": "Refinancing Utang, Deleveraging, atau Potensi Aksi Korporasi (Right Issue / Divestasi)",
                "probabilitas": "Perlu Diwaspadai",
                "pemicu": (
                    f"DER {der:.0f}% " if der is not None else "Tekanan struktur modal "
                ) + (f"dan pertumbuhan laba {earn_g:+.1f}% YoY " if earn_g is not None else "") + f"di rezim suku bunga {bi_rate:.2f}%.",
                "dampak": "Jangka pendek berisiko dilusi atau tekanan sentimen; jangka panjang menyehatkan neraca jika berhasil.",
                "pantauan": "Keterbukaan informasi IDX terkait penerbitan obligasi, HMETD (right issue), atau restrukturisasi.",
            }
        )
    else:
        scenarios.append(
            {
                "keputusan": "Akuisisi Strategis / Kolaborasi Ekosistem & Penguatan Neraca",
                "probabilitas": "Menengah",
                "pemicu": (
                    f"Profitabilitas terjaga (ROE {roe:.1f}%)" if roe is not None else "Struktur neraca relatif sehat"
                ) + " memberi fleksibilitas aksi korporasi tanpa membebani likuiditas.",
                "dampak": "Berpotensi menjadi katalis pertumbuhan anorganik jika akuisisi bersifat earnings-accretive.",
                "pantauan": "Keterbukaan informasi BEI, publikasi paparan publik (public expose), dan transaksi afiliasi.",
            }
        )

    return scenarios


def _build_investor_decision_options(
    ticker: str,
    last_close: float,
    support_px: float,
    resistance_px: float,
    atr_val: float,
    dual_info: Dict[str, Any],
    wf_stats: Dict[str, Any],
    fund: Dict[str, Any],
    fund_score: int,
    has_open_position: bool,
    open_pos_info: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Build concrete decision options with exact price levels for the user to choose freely."""
    risk_unit = min(last_close * 0.035, max(last_close * 0.015, 1.35 * atr_val))
    sl_now = round(max(last_close * 0.92, last_close - risk_unit), 0)
    if sl_now >= last_close:
        sl_now = round(last_close * 0.965, 0)
    tp_now = round(max(resistance_px, last_close + 3.0 * (last_close - sl_now)), 0)
    trail_now = round(last_close + 1.5 * (last_close - sl_now), 0)
    rrr_now = round((tp_now - last_close) / max(1.0, last_close - sl_now), 2)

    # Buy on Weakness (pullback near support / lower BB)
    bow_entry = round(max(last_close * 0.94, min(last_close * 0.98, support_px * 1.005)), 0)
    bow_sl = round(max(bow_entry * 0.94, bow_entry - risk_unit), 0)
    bow_tp = round(max(tp_now, bow_entry + 3.0 * (bow_entry - bow_sl)), 0)
    rrr_bow = round((bow_tp - bow_entry) / max(1.0, bow_entry - bow_sl), 2)

    # Breakout confirmation level
    bo_trigger = round(max(last_close * 1.02, resistance_px * 1.005), 0)
    bo_sl = round(bo_trigger - risk_unit, 0)
    bo_tp = round(bo_trigger + 3.0 * risk_unit, 0)

    options: List[Dict[str, Any]] = [
        {
            "key": "ENTER_NOW",
            "judul": "Opsi 1 · Eksekusi Masuk Sekarang (Market / Next-Open)",
            "tipe_aksi": "DEPLOY_PORTFOLIO",
            "ringkasan": (
                f"Masuk pada area Rp {last_close:,.0f} dengan proteksi SL Rp {sl_now:,.0f}, "
                f"Trailing Lock di Rp {trail_now:,.0f} (1.5R), dan Target TP Rp {tp_now:,.0f} (RRR 1:{rrr_now:.1f})."
            ),
            "cocok_bila": f"Anda yakin momentum {dual_info['engine_type']} & arus OBV berlanjut tanpa menunggu koreksi.",
            "risiko": f"Nett risiko sekitar {abs(compute_nett_return_pct(last_close, sl_now)):.1f}% jika support jebol.",
            "entry": last_close,
            "tp": tp_now,
            "sl": sl_now,
            "weight_hint": 10.0,
        },
        {
            "key": "BUY_ON_WEAKNESS",
            "judul": "Opsi 2 · Antri Cicil di Support (Buy on Weakness)",
            "tipe_aksi": "WATCHLIST_PLAN",
            "ringkasan": (
                f"Tunggu koreksi wajar ke zona support Rp {bow_entry:,.0f}, SL Rp {bow_sl:,.0f}, "
                f"TP Rp {bow_tp:,.0f} (RRR lebih lebar 1:{rrr_bow:.1f})."
            ),
            "cocok_bila": "Anda ingin margin of safety lebih tinggi dan menghindari beli di harga pucuk harian.",
            "risiko": "Berpotensi tertinggal kereta jika harga langsung breakout tanpa pullback.",
            "entry": bow_entry,
            "tp": bow_tp,
            "sl": bow_sl,
            "weight_hint": 10.0,
        },
        {
            "key": "WAIT_BREAKOUT",
            "judul": "Opsi 3 · Pantau Bersyarat (Tunggu Konfirmasi Breakout / Rilis Kinerja)",
            "tipe_aksi": "WATCHLIST_PLAN",
            "ringkasan": (
                f"Simpan ke watchlist pemicu breakout di atas Rp {bo_trigger:,.0f} (atau setelah rilis laporan/RUPS berikutnya), "
                f"dengan rencana SL Rp {bo_sl:,.0f} dan TP Rp {bo_tp:,.0f}."
            ),
            "cocok_bila": "Anda ingin bukti tren kuat / katalis korporasi nyata sebelum menempatkan modal.",
            "risiko": "Harga entry sedikit lebih tinggi demi kepastian arah tren.",
            "entry": bo_trigger,
            "tp": bo_tp,
            "sl": bo_sl,
            "weight_hint": 8.0,
        },
        {
            "key": "DEFENSIVE_INCOME",
            "judul": "Opsi 4 · Akumulasi Defensif / Dividend & Value Hold",
            "tipe_aksi": "DEPLOY_PORTFOLIO",
            "ringkasan": (
                f"Masuk porsi konservatif (Half-Kelly ringan) di Rp {last_close:,.0f} untuk horizon menengah, "
                f"SL longgar Rp {round(last_close * 0.92, 0):,.0f}, fokus skor fundamental ({fund_score}/100)"
                + (f" & dividen {fund['div_yield_pct']:.2f}%." if fund.get("div_yield_pct") else ".")
            ),
            "cocok_bila": "Anda memprioritaskan ketahanan fundamental/dividen dibanding fluktuasi swing pendek.",
            "risiko": "Modal tertahan lebih lama bila pasar masih dalam fase konsolidasi.",
            "entry": last_close,
            "tp": round(last_close * 1.18, 0),
            "sl": round(last_close * 0.92, 0),
            "weight_hint": 6.0,
        },
        {
            "key": "PASS_SKIP",
            "judul": "Opsi 5 · Lewati / Tunda Sementara (Pass)",
            "tipe_aksi": "PASS_LOG",
            "ringkasan": "Tidak melakukan transaksi saat ini dan mencatat alasan disiplin ke log keputusan pribadi.",
            "cocok_bila": "Setup teknikal, valuasi, atau kondisi makro belum sesuai dengan profil risiko Anda.",
            "risiko": "Opportunity cost jika saham reli, namun modal 100% aman dari drawdown.",
            "entry": last_close,
            "tp": tp_now,
            "sl": sl_now,
            "weight_hint": 0.0,
        },
    ]

    if has_open_position and open_pos_info:
        entry_o = float(open_pos_info.get("Harga Entry", last_close))
        sl_o = float(open_pos_info.get("Stop Loss", sl_now))
        tp_o = float(open_pos_info.get("Target TP", tp_now))
        trail_suggest = round(max(sl_o, entry_o * (1.0 + BEI_BUY_FEE + BEI_SELL_FEE + 0.004), last_close * 0.965), 0)
        options.insert(
            0,
            {
                "key": "MANAGE_HOLD_TRAIL",
                "judul": "Posisi Aktif · Tahan & Kunci Trailing Stop",
                "tipe_aksi": "UPDATE_TRAIL_SL",
                "ringkasan": (
                    f"Anda sudah memegang posisi (avg Rp {entry_o:,.0f}). Naikkan Stop Loss ke Rp {trail_suggest:,.0f} "
                    f"dan biarkan profit berjalan menuju TP Rp {tp_o:,.0f}."
                ),
                "cocok_bila": "Tren masih sehat dan Anda ingin mengamankan modal/laba sambil tetap terbuka ke upside.",
                "risiko": "Bisa tersentuh trailing stop saat volatilitas harian melebar.",
                "entry": entry_o,
                "tp": tp_o,
                "sl": trail_suggest,
                "weight_hint": 0.0,
            },
        )
        options.insert(
            1,
            {
                "key": "MANAGE_CLOSE_NOW",
                "judul": "Posisi Aktif · Realisasi / Tutup Posisi Sekarang",
                "tipe_aksi": "CLOSE_POSITION",
                "ringkasan": (
                    f"Tutup posisi terbuka pada harga terkini Rp {last_close:,.0f} "
                    f"(estimasi nett return {compute_nett_return_pct(entry_o, last_close):+.2f}% pasca-fee BEI 0,46%)."
                ),
                "cocok_bila": "Target personal tercapai, prospek berubah, atau Anda ingin rotasi kas ke emiten lebih kuat.",
                "risiko": "Tidak ikut menikmati kenaikan lanjutan pasca-penutupan.",
                "entry": entry_o,
                "tp": tp_o,
                "sl": sl_o,
                "weight_hint": 0.0,
            },
        )

    return options


def fetch_emiten_dossier(
    ticker: str,
    macro_info: Dict[str, Any],
    regime_info: Dict[str, Any],
    forecast_info: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Fetch complete real-time company fundamentals, 1Y price & technicals,
    Walk-Forward OOS reliability, corporate outlook scenarios, and investor decision options.
    """
    sym = ticker.strip().upper()
    if not sym.endswith(".JK") and not sym.startswith("^"):
        sym = f"{sym}.JK"
    code = clean_idx_code(sym)

    # 1. Live Fundamentals via yfinance.Ticker.info
    info: Dict[str, Any] = {}
    try:
        info = yf.Ticker(sym).info or {}
    except Exception as exc:
        logging.warning("Ticker.info fetch warning (%s): %s", sym, exc)

    long_name = info.get("longName") or info.get("shortName") or get_emiten_name(sym)
    sector = info.get("sector") or "Bursa Efek Indonesia"
    industry = info.get("industry") or "Emiten Publik"

    mcap_raw = _safe_float(info.get("marketCap"))
    mcap_t = round(mcap_raw / 1e12, 2) if mcap_raw and mcap_raw > 0 else None
    cash_raw = _safe_float(info.get("totalCash"))
    debt_raw = _safe_float(info.get("totalDebt"))
    fcf_raw = _safe_float(info.get("freeCashflow"))

    fund: Dict[str, Any] = {
        "market_cap_t": mcap_t,
        "pe_trailing": round(_safe_float(info.get("trailingPE")), 2) if _safe_float(info.get("trailingPE")) else None,
        "pe_forward": round(_safe_float(info.get("forwardPE")), 2) if _safe_float(info.get("forwardPE")) else None,
        "pbv": round(_safe_float(info.get("priceToBook")), 2) if _safe_float(info.get("priceToBook")) else None,
        "roe_pct": _fmt_pct_ratio(_safe_float(info.get("returnOnEquity"))),
        "roa_pct": _fmt_pct_ratio(_safe_float(info.get("returnOnAssets"))),
        "net_margin_pct": _fmt_pct_ratio(_safe_float(info.get("profitMargins"))),
        "op_margin_pct": _fmt_pct_ratio(_safe_float(info.get("operatingMargins"))),
        "gross_margin_pct": _fmt_pct_ratio(_safe_float(info.get("grossMargins"))),
        "rev_growth_pct": _fmt_pct_ratio(_safe_float(info.get("revenueGrowth"))),
        "earn_growth_pct": _fmt_pct_ratio(_safe_float(info.get("earningsGrowth"))),
        "div_yield_pct": _fmt_pct_ratio(_safe_float(info.get("dividendYield")), already_pct_threshold=0.35),
        "der_pct": round(_safe_float(info.get("debtToEquity")), 1) if _safe_float(info.get("debtToEquity")) is not None else None,
        "current_ratio": round(_safe_float(info.get("currentRatio")), 2) if _safe_float(info.get("currentRatio")) else None,
        "total_cash_t": round(cash_raw / 1e12, 2) if cash_raw is not None else None,
        "total_debt_t": round(debt_raw / 1e12, 2) if debt_raw is not None else None,
        "fcf_t": round(fcf_raw / 1e12, 2) if fcf_raw is not None else None,
        "high_52w": _safe_float(info.get("fiftyTwoWeekHigh")),
        "low_52w": _safe_float(info.get("fiftyTwoWeekLow")),
        "beta": round(_safe_float(info.get("beta")), 2) if _safe_float(info.get("beta")) is not None else None,
    }

    # 2. Live 1.5-Year OHLCV + Dual-Engine Technicals + Walk-Forward OOS
    df_hist = pd.DataFrame()
    last_close = _safe_float(info.get("currentPrice")) or _safe_float(info.get("regularMarketPrice")) or 0.0
    daily_chg = 0.0
    ret_1m = 0.0
    ret_3m = 0.0
    ret_6m = 0.0
    support_20d = last_close * 0.96
    resist_20d = last_close * 1.06
    dual_info = detect_latest_dual_engine_setup(None, regime_info.get("regime_key", "SIDEWAYS"))
    wf_stats = {"trades_count": 0, "win_rate": 0.0, "profit_factor": 0.0, "payoff_ratio": 0.0, "robust_calmar": 0.0}

    try:
        raw = yf.download(sym, period="2y", interval="1d", progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.dropna(subset=["Close", "Open", "High", "Low"])
        if len(raw) >= 30:
            df_k = compute_dual_engine_indicators(raw)
            df_hist = df_k.tail(150).copy()
            close_s = df_k["Close"].squeeze()
            last_close = float(close_s.iloc[-1])
            prev_close = float(close_s.iloc[-2]) if len(close_s) >= 2 else last_close
            daily_chg = round(((last_close - prev_close) / prev_close) * 100.0, 2) if prev_close > 0 else 0.0
            ret_1m = round(((last_close / float(close_s.iloc[-22])) - 1.0) * 100.0, 2) if len(close_s) >= 22 else 0.0
            ret_3m = round(((last_close / float(close_s.iloc[-65])) - 1.0) * 100.0, 2) if len(close_s) >= 65 else 0.0
            ret_6m = round(((last_close / float(close_s.iloc[-126])) - 1.0) * 100.0, 2) if len(close_s) >= 126 else 0.0
            support_20d = float(df_k["Low"].tail(20).min())
            resist_20d = float(df_k["High"].tail(20).max())
            dual_info = detect_latest_dual_engine_setup(df_k, ihsg_regime_key=regime_info.get("regime_key", "SIDEWAYS"))
            wf_stats = evaluate_symbol_walkforward(sym, df_k)
            if not fund["high_52w"]:
                fund["high_52w"] = float(df_k["High"].tail(252).max())
            if not fund["low_52w"]:
                fund["low_52w"] = float(df_k["Low"].tail(252).min())
    except Exception as exc:
        logging.warning("Dossier history warning (%s): %s", sym, exc)

    # 3. Fundamental Quality Score (0-100)
    f_score = 50
    if fund["roe_pct"] is not None:
        f_score += 14 if fund["roe_pct"] >= 15 else (6 if fund["roe_pct"] >= 8 else -8)
    if fund["rev_growth_pct"] is not None:
        f_score += 10 if fund["rev_growth_pct"] >= 8 else (4 if fund["rev_growth_pct"] > 0 else -8)
    if fund["earn_growth_pct"] is not None:
        f_score += 10 if fund["earn_growth_pct"] >= 10 else (4 if fund["earn_growth_pct"] > 0 else -8)
    if fund["pe_trailing"] is not None:
        if 0 < fund["pe_trailing"] <= 14:
            f_score += 8
        elif fund["pe_trailing"] > 35 or fund["pe_trailing"] < 0:
            f_score -= 8
    if fund["div_yield_pct"] is not None and fund["div_yield_pct"] >= 3.5:
        f_score += 6
    if fund["der_pct"] is not None and fund["der_pct"] > 150:
        f_score -= 8
    fund_score = int(max(15, min(95, f_score)))

    # Valuation label
    pe = fund["pe_trailing"]
    pbv = fund["pbv"]
    if pe is not None and pe > 0 and pe <= 11 and (pbv is None or pbv <= 1.5):
        val_label = "Terdiskon (Value)"
    elif pe is not None and pe > 28:
        val_label = "Premium (Growth Priced-In)"
    elif pe is not None and pe < 0:
        val_label = "Rugi Bersih (Turnaround)"
    else:
        val_label = "Wajar (Fair Value)"

    # 52W range position %
    pos_52w = None
    if fund["high_52w"] and fund["low_52w"] and fund["high_52w"] > fund["low_52w"] and last_close > 0:
        pos_52w = round(((last_close - fund["low_52w"]) / (fund["high_52w"] - fund["low_52w"])) * 100.0, 1)

    # 4. Executive Prospect Summary (Now -> Next)
    roe_txt = f"ROE {fund['roe_pct']:.1f}%" if fund["roe_pct"] is not None else "ROE belum dipublikasi"
    rev_txt = f"pertumbuhan pendapatan {fund['rev_growth_pct']:+.1f}% YoY" if fund["rev_growth_pct"] is not None else "pertumbuhan pendapatan stabil"
    earn_txt = f"laba {fund['earn_growth_pct']:+.1f}% YoY" if fund["earn_growth_pct"] is not None else "margin operasional terjaga"
    pe_txt = f"P/E {pe:.1f}x" if pe is not None else "P/E N/A"
    pbv_txt = f"P/BV {pbv:.2f}x" if pbv is not None else "P/BV N/A"

    current_prospect_summary = (
        f"**{long_name} ({code})** bergerak di sektor *{sector} — {industry}* dengan profil valuasi **{val_label}** "
        f"({pe_txt}, {pbv_txt}). Kinerja operasional terkini mencatat {roe_txt}, {rev_txt}, dan {earn_txt}. "
        f"Secara teknikal, harga di **Rp {last_close:,.0f}** ({daily_chg:+.2f}% harian; 1B {ret_1m:+.1f}%; 3B {ret_3m:+.1f}%) "
        f"berada pada fase **{dual_info['engine_type']}** dengan arus dana **{'Akumulasi OBV 5H' if dual_info['obv_5d_accum'] else 'Netral'}** "
        f"serta rekam jejak walk-forward OOS (nett fee BEI 0,46%) Win Rate **{wf_stats['win_rate']:.1f}%** (PF **{wf_stats['profit_factor']:.2f}**)."
    )

    corporate_scenarios = _build_corporate_outlook_scenarios(code, sector, industry, fund, macro_info, forecast_info)

    return {
        "ticker": sym,
        "code": code,
        "long_name": long_name,
        "sector": sector,
        "industry": industry,
        "last_close": round(last_close, 0),
        "daily_chg": daily_chg,
        "ret_1m": ret_1m,
        "ret_3m": ret_3m,
        "ret_6m": ret_6m,
        "pos_52w": pos_52w,
        "support_20d": round(support_20d, 0),
        "resist_20d": round(resist_20d, 0),
        "fund": fund,
        "fund_score": fund_score,
        "valuation_label": val_label,
        "dual_info": dual_info,
        "wf_stats": wf_stats,
        "current_prospect_summary": current_prospect_summary,
        "corporate_scenarios": corporate_scenarios,
        "history_df": df_hist,
        "fetched_at": datetime.now(WIB_TZ).strftime("%H:%M:%S WIB"),
    }


def build_decision_options_for_dossier(
    dossier: Dict[str, Any],
    has_open_position: bool = False,
    open_pos_info: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Build user-selectable decision options from a fetched dossier + current portfolio state."""
    return _build_investor_decision_options(
        ticker=dossier["ticker"],
        last_close=float(dossier["last_close"]),
        support_px=float(dossier["support_20d"]),
        resistance_px=float(dossier["resist_20d"]),
        atr_val=float(dossier["dual_info"].get("atr_14") or dossier["last_close"] * 0.02),
        dual_info=dossier["dual_info"],
        wf_stats=dossier["wf_stats"],
        fund=dossier["fund"],
        fund_score=dossier["fund_score"],
        has_open_position=has_open_position,
        open_pos_info=open_pos_info,
    )
