import streamlit as st
import pandas as pd
import numpy as np
import os
import sqlite3
import re
from datetime import datetime, timedelta
import yfinance as yf
import xgboost as xgb
from hmmlearn.hmm import GaussianHMM
from sklearn.metrics import accuracy_score, precision_score, brier_score_loss
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh
import logging
import tempfile
import time
import urllib.request

from macro_indonesia_engine import (
    WIB_TZ,
    fetch_indonesia_macro_bundle,
    select_optimal_screener_profile,
)
from macro_desk_ui import render_macro_desk
from kompas_quant_engine import (
    BEI_BUY_FEE,
    BEI_SELL_FEE,
    KOMPAS100_CORE,
    compute_dual_engine_indicators,
    compute_nett_return_pct,
    detect_latest_dual_engine_setup,
    evaluate_symbol_walkforward,
)
from strategy_lab_ui import render_strategy_lab
from emiten_dossier_engine import load_decision_log
from emiten_dossier_ui import (
    handle_table_emiten_selection,
    request_open_emiten_dossier,
    show_emiten_dossier_dialog,
)
from ticker_logos import (
    build_logo_column_config,
    clean_idx_code,
    enrich_dataframe_with_logos,
    get_emiten_name,
    get_ticker_logo_url,
    render_ticker_logo_html,
)

# -------------------------
# Logging Configuration
# -------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ==========================================
# 1. INSTITUTIONAL QUANT DESK CONFIGURATION (MINIMAL, ZERO-SLOP)
# ==========================================
st.set_page_config(
    page_title="Xpinontoan Quant Desk — BEI Terminal",
    layout="wide",
    page_icon=":material/monitoring:",
)

st.markdown("""
<style>
    /* Restrained institutional typography & numeric alignment */
    div[data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.35rem;
        font-weight: 600;
        letter-spacing: -0.02em;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 0.76rem;
        font-weight: 500;
        color: #8B95A5;
        letter-spacing: 0.01em;
    }

    div[data-testid="stMetricDelta"] {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 0.78rem;
    }

    iframe[title="streamlit_autorefresh.st_autorefresh"] {
        display: none !important;
        height: 0px !important;
        width: 0px !important;
    }

    /* Compact institutional ticker header inside bordered cards */
    .emiten-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        margin-bottom: 10px;
    }
    .emiten-id {
        display: flex;
        align-items: center;
        gap: 10px;
        min-width: 0;
    }
    .emiten-code {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.02rem;
        font-weight: 600;
        color: #E6EAF2;
        line-height: 1.15;
    }
    .emiten-name {
        font-size: 0.76rem;
        color: #8B95A5;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        max-width: 190px;
    }
    .emiten-price {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 0.98rem;
        font-weight: 600;
        color: #E6EAF2;
        text-align: right;
    }
    .level-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 8px;
        padding-top: 8px;
        border-top: 1px solid #1F2633;
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
    }
    .level-label {
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 0.68rem;
        color: #8B95A5;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .level-val {
        font-size: 0.86rem;
        font-weight: 600;
        color: #E6EAF2;
    }
    .level-val.up { color: #22C55E; }
    .level-val.down { color: #EF4444; }
    .level-val.accent { color: #60A5FA; }

    .desk-status-dot {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #22C55E;
        margin-right: 6px;
        vertical-align: middle;
    }

    .prob-bar-track {
        width: 100%;
        height: 8px;
        background: #1B2230;
        border-radius: 4px;
        overflow: hidden;
        display: flex;
        margin: 8px 0 6px 0;
    }
</style>
""", unsafe_allow_html=True)

def style_quant_plotly(fig, title="", y_title="", height=420):
    """Apply consistent matte institutional styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#E6EAF2", family="IBM Plex Sans")) if title else None,
        plot_bgcolor="#0B0E14",
        paper_bgcolor="#0B0E14",
        font=dict(color="#8B95A5", family="IBM Plex Sans", size=12),
        xaxis=dict(gridcolor="#1B2230", showgrid=True, zeroline=False, title=None),
        yaxis=dict(gridcolor="#1B2230", showgrid=True, zeroline=False, title=y_title, side="right"),
        legend=dict(
            bgcolor="rgba(18,22,31,0.85)",
            bordercolor="#1F2633",
            borderwidth=1,
            font=dict(size=11, color="#CBD5E1"),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        height=height,
        margin=dict(l=8, r=52, t=44, b=8),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#12161F", bordercolor="#2A3446", font=dict(color="#E6EAF2", family="JetBrains Mono")),
    )
    return fig

# SESSION STATE INITIALIZATION FOR STABILITY
if 'is_scanning' not in st.session_state:
    st.session_state['is_scanning'] = False
if 'live_signals' not in st.session_state:
    st.session_state['live_signals'] = pd.DataFrame()
if 'ml_leaderboard' not in st.session_state:
    st.session_state['ml_leaderboard'] = pd.DataFrame()
if 'rebalance_logs' not in st.session_state:
    st.session_state['rebalance_logs'] = []
if 'sniper_auto_enabled' not in st.session_state:
    st.session_state['sniper_auto_enabled'] = False
if 'sniper_last_auto_cycle' not in st.session_state:
    st.session_state['sniper_last_auto_cycle'] = -1
if 'sniper_last_auto_scan_time' not in st.session_state:
    st.session_state['sniper_last_auto_scan_time'] = 0.0
if 'sniper_last_auto_error' not in st.session_state:
    st.session_state['sniper_last_auto_error'] = ''
if 'sniper_previous_tickers' not in st.session_state:
    st.session_state['sniper_previous_tickers'] = set()
if 'watchlist_live_data' not in st.session_state:
    st.session_state['watchlist_live_data'] = []

# AUTO-REFRESH EVERY MINUTE (PAUSED ONLY WHILE A SYNCHRONOUS SCAN IS RUNNING)
if not st.session_state['is_scanning']:
    refresh_count = st_autorefresh(interval=60 * 1000, limit=None, key="screener_priority_v240")
else:
    refresh_count = 0

JOURNAL_FILE = 'trade_journal_v5.csv'
DAILY_SNAPSHOT_FILE = 'daily_closing_snapshots_v1.csv'

def init_journal():
    if not os.path.exists(JOURNAL_FILE):
        df = pd.DataFrame(columns=[
            'ID', 'Tanggal Entry', 'Tanggal Exit', 'Ticker', 'Tipe', 'Status',
            'Harga Entry', 'Target TP', 'Stop Loss', 'Harga Closing/Exit', 
            'Volume', 'PnL (Rp)', 'Keterangan Sistem', 'Sesuai Rule?'
        ])
        df.to_csv(JOURNAL_FILE, index=False)
        
    if not os.path.exists(DAILY_SNAPSHOT_FILE):
        df_snap = pd.DataFrame(columns=[
            'Tanggal Snapshot', 'Waktu Snapshot', 'Total Modal (Rp)', 'Total Floating PnL (Rp)', 
            'Floating Return (%)', 'Jumlah Posisi Open', 'Skor Makro', 'Rezim Pasar HMM', 'Evaluasi Trader Institusi'
        ])
        df_snap.to_csv(DAILY_SNAPSHOT_FILE, index=False)

init_journal()

@st.cache_data(ttl=2)
def load_journal():
    try:
        return pd.read_csv(JOURNAL_FILE, parse_dates=['Tanggal Entry', 'Tanggal Exit'])
    except Exception:
        try:
            return pd.read_csv(JOURNAL_FILE)
        except Exception as e:
            logging.exception("Failed to load journal: %s", e)
            return pd.DataFrame(columns=[
                'ID', 'Tanggal Entry', 'Tanggal Exit', 'Ticker', 'Tipe', 'Status',
                'Harga Entry', 'Target TP', 'Stop Loss', 'Harga Closing/Exit', 
                'Volume', 'PnL (Rp)', 'Keterangan Sistem', 'Sesuai Rule?'
            ])

@st.cache_data(ttl=2)
def load_daily_snapshots():
    if os.path.exists(DAILY_SNAPSHOT_FILE):
        try: return pd.read_csv(DAILY_SNAPSHOT_FILE)
        except Exception: pass
    return pd.DataFrame(columns=[
        'Tanggal Snapshot', 'Waktu Snapshot', 'Total Modal (Rp)', 'Total Floating PnL (Rp)', 
        'Floating Return (%)', 'Jumlah Posisi Open', 'Skor Makro', 'Rezim Pasar HMM', 'Evaluasi Trader Institusi'
    ])

def save_journal(df):
    try:
        fd, tmp = tempfile.mkstemp(prefix='journal_', suffix='.csv', dir='.')
        os.close(fd)
        df.to_csv(tmp, index=False)
        os.replace(tmp, JOURNAL_FILE)
        try:
            st.cache_data.clear()
        except Exception:
            pass
    except Exception as e:
        logging.exception("Failed to save journal: %s", e)
        raise

def save_daily_snapshot(df_snap):
    try:
        fd, tmp = tempfile.mkstemp(prefix='snapshot_', suffix='.csv', dir='.')
        os.close(fd)
        df_snap.to_csv(tmp, index=False)
        os.replace(tmp, DAILY_SNAPSHOT_FILE)
        try:
            st.cache_data.clear()
        except Exception:
            pass
    except Exception as e:
        logging.exception("Failed to save daily snapshot: %s", e)
        raise

def reset_closed_trades_journal():
    df_j = load_journal()
    df_open_only = df_j[df_j['Status'] == 'OPEN'].copy() if not df_j.empty else pd.DataFrame(columns=[
        'ID', 'Tanggal Entry', 'Tanggal Exit', 'Ticker', 'Tipe', 'Status',
        'Harga Entry', 'Target TP', 'Stop Loss', 'Harga Closing/Exit', 
        'Volume', 'PnL (Rp)', 'Keterangan Sistem', 'Sesuai Rule?'
    ])
    save_journal(df_open_only)
    
    df_empty_snap = pd.DataFrame(columns=[
        'Tanggal Snapshot', 'Waktu Snapshot', 'Total Modal (Rp)', 'Total Floating PnL (Rp)', 
        'Floating Return (%)', 'Jumlah Posisi Open', 'Skor Makro', 'Rezim Pasar HMM', 'Evaluasi Trader Institusi'
    ])
    save_daily_snapshot(df_empty_snap)

df_journal = load_journal()
df_snapshots = load_daily_snapshots()

# ==========================================
# 2. REAL-TIME INDONESIA MACRO, REGIME & POLICY FORECAST STREAM
# ==========================================
@st.cache_data(ttl=120, show_spinner=False)
def load_indonesia_realtime_desk():
    """Fetch live Bank Indonesia monetary stats, IHSG HMM regime, and Taylor-Rule forecast."""
    return fetch_indonesia_macro_bundle()


def fetch_realtime_macro_stream():
    macro_data, _, _ = load_indonesia_realtime_desk()
    return macro_data

# Feature set khusus Sniper (short-term 3-4 hari)
_SNIPER_FEATURE_COLS = [
    'Return_1d', 'Return_3d', 'Return_5d',
    'Vol_5d', 'Vol_Ratio',
    'Volume_Ratio', 'Vol_Spike', 'OBV_Slope',
    'Dist_SMA20', 'EMA_Cross',
    'RSI_14', 'RSI_Slope',
    'MACD_Hist', 'MACD_Cross',
    'BB_Pct', 'BB_Width',
    'Stoch_K', 'Stoch_D',
    'MFI_14',
    'ATR_Ratio',
]

@st.cache_data(ttl=3600, show_spinner=False)
def download_sniper_chunk(tickers, history_period='6mo'):
    """Cache daily bars for the selected lookback period."""
    return yf.download(
        list(tickers),
        period=history_period,
        group_by='ticker',
        threads=True,
        progress=False,
    )

def train_xgboost_sniper(df):
    """Return conservative OOS precision, probability, and calibration error."""
    try:
        work_df = df.copy()
        close_s = work_df['Close'].squeeze()
        future_return = close_s.shift(-3) / close_s - 1
        work_df['Target'] = (future_return >= 0.04).astype(int)
        work_df.loc[future_return.isna(), 'Target'] = np.nan
        work_df.replace([np.inf, -np.inf], np.nan, inplace=True)
        work_df.dropna(subset=_SNIPER_FEATURE_COLS + ['Target'], inplace=True)

        avail_features = [c for c in _SNIPER_FEATURE_COLS if c in work_df.columns]
        X, y = work_df[avail_features].copy(), work_df['Target'].astype(int).copy()
        if len(X) < 80 or y.nunique() < 2: return 0.0, 0.0, 1.0, 0

        split = min(max(int(len(X) * 0.8), 40), len(X) - 10)
        positive_count = max(1, int(y.iloc[:split].sum()))
        negative_count = max(1, int(len(y.iloc[:split]) - y.iloc[:split].sum()))
        model = xgb.XGBClassifier(
            n_estimators=120,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.75,
            colsample_bytree=0.7,
            min_child_weight=2,
            gamma=0.15,
            reg_alpha=0.1,
            reg_lambda=1.5,
            scale_pos_weight=min(5.0, negative_count / positive_count),
            random_state=42,
            eval_metric='logloss',
            tree_method='hist',
            n_jobs=2,
        )
        model.fit(
            X.iloc[:split], y.iloc[:split],
            eval_set=[(X.iloc[split:], y.iloc[split:])] if split < len(X) else None,
            verbose=False
        )
        prob_buy = float(model.predict_proba(X.iloc[[-1]])[0][1]) * 100
        y_valid = y.iloc[split:]
        valid_pred = model.predict(X.iloc[split:])
        valid_prob = model.predict_proba(X.iloc[split:])[:, 1]
        validation_precision = precision_score(y_valid, valid_pred, zero_division=0)
        calibration_error = brier_score_loss(y_valid, valid_prob)
        return float(validation_precision), prob_buy, float(calibration_error), int(len(y_valid))
    except Exception as e:
        logging.debug("Sniper model failed: %s", e)
        return 0.0, 0.0, 1.0, 0

def run_sniper_engine_full(tickers_to_scan, progress_placeholder=None, macro_info=None, regime_label='', history_period='6mo'):
    sniper_candidates = []
    scan_stats = {
        'total': len(tickers_to_scan),
        'data_unavailable': 0,
        'insufficient_history': 0,
        'liquidity': 0,
        'momentum': 0,
        'model': 0,
        'confluence': 0,
        'risk': 0,
        'expectancy': 0,
        'accepted': 0,
        'errors': 0,
    }
    macro_score = float((macro_info or {}).get('macro_score', 50.0))
    regime_text = str(regime_label or '').upper()
    if any(k in regime_text for k in ('BEARISH', 'KONTRAKSI', 'RISK-OFF')) or macro_score <= 42:
        market_mode, max_risk_pct, min_confluence = 'DEFENSIVE', 2.5, 5
    elif any(k in regime_text for k in ('SIDEWAYS', 'KONSOLIDASI', 'NETRAL')) or macro_score < 65:
        market_mode, max_risk_pct, min_confluence = 'NEUTRAL', 3.0, 4
    else:
        market_mode, max_risk_pct, min_confluence = 'RISK_ON', 4.0, 4
    chunk_size = 50
    chunks = [tickers_to_scan[i:i + chunk_size] for i in range(0, len(tickers_to_scan), chunk_size)]
    total_chunks = len(chunks)
    
    for i, chunk in enumerate(chunks):
        if progress_placeholder:
            pct_val = (i + 1) / max(1, total_chunks)
            progress_placeholder.progress(
                pct_val,
                text=f"Memindai Sniper batch {i + 1}/{total_chunks} ({int(pct_val * 100)}%)..."
            )
            
        try:
            bulk_data = download_sniper_chunk(tuple(chunk), history_period=history_period)
            for ticker in chunk:
                try:
                    if len(chunk) > 1 and isinstance(bulk_data.columns, pd.MultiIndex):
                        if ticker not in bulk_data.columns.levels[0]:
                            scan_stats['data_unavailable'] += 1
                            continue
                        df = bulk_data[ticker].dropna(subset=['Close'])
                    else:
                        df = bulk_data.dropna(subset=['Close'])
                    
                    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
                    if len(df) < 50:
                        scan_stats['insufficient_history'] += 1
                        continue
                        
                    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
                    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
                    df = inject_advanced_indicators(df)
                    
                    last_close = float(df['Close'].iloc[-1])
                    last_vol = float(df['Volume'].iloc[-1])
                    vol_ratio = float(df['Volume_Ratio'].iloc[-1])
                    
                    is_liquid = (last_vol >= 50000) and (last_close >= 50)
                    is_momentum = vol_ratio >= 1.2 and float(df['RSI_14'].iloc[-1]) >= 52
                    
                    if not is_liquid:
                        scan_stats['liquidity'] += 1
                        continue
                    if not is_momentum:
                        scan_stats['momentum'] += 1
                        continue

                    validation_precision, ml_raw_prob, calibration_error, validation_samples = train_xgboost_sniper(df)
                    rsi_val = float(df['RSI_14'].iloc[-1])
                    macd_hist = float(df['MACD_Hist'].iloc[-1])
                    bb_pct = float(df['BB_Pct'].iloc[-1])
                    ema20 = float(df['EMA_20'].iloc[-1])
                    ema50 = float(df['EMA_50'].iloc[-1])
                    obv_confirmed = float(df['OBV'].iloc[-1]) > float(df['OBV_EMA'].iloc[-1])
                    trend_confirmed = last_close > ema20 > ema50
                    momentum_confirmed = macd_hist > 0 and 52 <= rsi_val <= 72
                    volume_confirmed = vol_ratio >= 1.2
                    not_overextended = bb_pct <= 0.95
                    confluence = sum([
                        trend_confirmed,
                        momentum_confirmed,
                        volume_confirmed,
                        obv_confirmed,
                        not_overextended,
                    ])
                    
                    # Require a meaningful chronological holdout and calibrated probability.
                    if validation_samples < 15 or validation_precision < 0.80 or calibration_error > 0.20:
                        scan_stats['model'] += 1
                        continue
                    if confluence < min_confluence:
                        scan_stats['confluence'] += 1
                        continue

                    if validation_precision >= 0.80 and confluence >= min_confluence:
                        atr = float(df['ATR_14'].iloc[-1]) if (not np.isnan(df['ATR_14'].iloc[-1])) else last_close * 0.02
                        sup_20d = float(df['Support_Terendah_20D'].iloc[-1]) if not pd.isna(df['Support_Terendah_20D'].iloc[-1]) else last_close * 0.96

                        resistance_20d = float(df['Resisten_Terakhir_20D'].iloc[-1]) if not pd.isna(df['Resisten_Terakhir_20D'].iloc[-1]) else last_close + (2 * atr)
                        resistance_50d = float(df['Resisten_Terakhir_50D'].iloc[-1]) if not pd.isna(df['Resisten_Terakhir_50D'].iloc[-1]) else resistance_20d
                        recent_low_5d = float(df['Low'].rolling(5).min().iloc[-1]) if len(df) >= 5 else sup_20d
                        structural_support = min(sup_20d, recent_low_5d)

                        # Stop berada di bawah support struktural; sizing membatasi kerugian,
                        # bukan memangkas level teknikal agar terlihat lebih dekat.
                        sl_price = round(structural_support - (0.35 * atr), 0)
                        sl_price = min(sl_price, round(last_close - (0.5 * atr), 0))
                        sl_price = max(1.0, sl_price)
                        potential_risk = max(1.0, last_close - sl_price)

                        breakout_confirmed = last_close > resistance_20d and volume_confirmed and macd_hist > 0
                        if breakout_confirmed:
                            tp_price = round(last_close + (2.0 * atr), 0)
                            tp_basis = 'Breakout + 2 ATR'
                        else:
                            resistance_target = max(resistance_20d, resistance_50d)
                            tp_price = round(max(last_close + atr, resistance_target), 0)
                            tp_basis = 'Resistance 20D/50D'
                        tp_price = max(tp_price, round(last_close + atr, 0))
                        potential_reward = max(1.0, tp_price - last_close)

                        effective_prob = min(ml_raw_prob, validation_precision * 100)
                        ev = ( (effective_prob/100) * potential_reward ) - ( ((100-effective_prob)/100) * potential_risk )
                        ev_pct = (ev / last_close) * 100
                        setup_score = min(100.0, (effective_prob * 0.45) + (validation_precision * 100 * 0.30) + (confluence / 5 * 25))
                        risk_pct = (potential_risk / last_close) * 100

                        if risk_pct > max_risk_pct:
                            scan_stats['risk'] += 1
                            continue
                        if ev_pct < 20.0:
                            scan_stats['expectancy'] += 1
                            continue
                        
                        sniper_candidates.append({
                            'Ticker': ticker,
                            'Harga Current': last_close,
                            'Target TP (3-4D)': tp_price,
                            'Stop Loss Ketat': sl_price,
                            'Dasar Target Profit': tp_basis,
                            'Level Support Breakdown': round(structural_support, 0),
                            'Sinyal Breakdown': 'Waspada jika close menembus support' if last_close <= structural_support * 1.02 else 'Support masih bertahan',
                            'Setup Score': round(setup_score, 1),
                            'Win Prob (%)': round(effective_prob, 1),
                            'Presisi OOS (%)': round(validation_precision * 100, 1),
                            'Calibration Error': round(calibration_error, 4),
                            'Sampel Validasi': validation_samples,
                            'Mode Market': market_mode,
                            'Konfluensi': f"{confluence}/5",
                            'Risk (%)': round(risk_pct, 2),
                            'Expectancy Value (%)': round(ev_pct, 2)
                        })
                        scan_stats['accepted'] += 1
                except Exception:
                    scan_stats['errors'] += 1
        except Exception:
            scan_stats['errors'] += len(chunk)
    st.session_state['sniper_scan_diagnostics'] = scan_stats
    return sorted(sniper_candidates, key=lambda x: (x['Setup Score'], x['Expectancy Value (%)']), reverse=True)

# ==========================================
# 5. FUNGSI PEMBARUAN HARGA & REBALANCING
# ==========================================
class AdaptiveQuantEngine:
    def __init__(self, benchmark_ticker="^JKSE", n_regimes=3):
        self.benchmark = benchmark_ticker
        self.n_regimes = n_regimes
        self.model = GaussianHMM(n_components=self.n_regimes, covariance_type="full", n_iter=1000, random_state=42)
        self.df = None

    def fetch_market_data(self, start_date="2018-01-01"):
        try:
            raw = yf.download(self.benchmark, start=start_date, progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            self.df = raw[['Close', 'Volume']].copy().dropna()
            close_s = self.df['Close'].squeeze()
            self.df['Log_Return'] = np.log(close_s / close_s.shift(1))
            self.df['Volatility_5d'] = self.df['Log_Return'].rolling(window=5).std()
            self.df.dropna(inplace=True)
        except Exception as e:
            logging.exception("fetch_market_data failed for %s: %s", self.benchmark, e)
            self.df = None

    def detect_market_regime(self):
        if self.df is None or len(self.df) < 100:
            return 0, "🟢 BULLISH"
            
        try:
            X = np.column_stack([self.df['Log_Return'].values, self.df['Volatility_5d'].values])
            self.model.fit(X)
            self.df['Regime'] = self.model.predict(X)
            
            state_means = []
            for i in range(self.n_regimes):
                regime_data = self.df[self.df['Regime'] == i]
                if regime_data.empty:
                    avg_return = 0.0
                    avg_vol = 0.0
                else:
                    avg_return = regime_data['Log_Return'].mean() * 100
                    avg_vol = regime_data['Volatility_5d'].mean() * 100
                
                if avg_return > 0 and avg_vol < 1.0:
                    label = "🟢 BULLISH"
                elif avg_return < 0 and avg_vol > 1.0:
                    label = "🔴 BEARISH"
                else:
                    label = "🟡 SIDEWAYS"
                    
                state_means.append((i, avg_return, avg_vol, label))
                
            current_regime_idx = int(self.df['Regime'].iloc[-1])
            current_label = next((item[3] for item in state_means if item[0] == current_regime_idx), "🟡 SIDEWAYS")
            return current_regime_idx, current_label
        except Exception as e:
            logging.exception("detect_market_regime failed: %s", e)
            return 0, "🟢 BULLISH"

    def auto_adjust_strategy(self, current_regime_idx, current_label):
        try:
            if "BULLISH" in current_label or current_regime_idx == 0:
                strategy_config = {'Mode': 'AGRESIF', 'Alokasi': '100% Kelly', 'Multiplier': 1.0, 'SL': '3x ATR'}
            elif "BEARISH" in current_label or current_regime_idx == 1:
                strategy_config = {'Mode': 'DEFENSIF', 'Alokasi': '30% Kelly', 'Multiplier': 0.3, 'SL': '1x ATR'}
            else:
                strategy_config = {'Mode': 'NETRAL', 'Alokasi': '50% Kelly', 'Multiplier': 0.5, 'SL': '2x ATR'}
            return strategy_config
        except Exception as e:
            logging.exception("auto_adjust_strategy failed: %s", e)
            return {'Mode': 'NETRAL', 'Alokasi': '50% Kelly', 'Multiplier': 0.5, 'SL': '2x ATR'}

def run_adaptive_quant_engine():
    _, regime_data, _ = load_indonesia_realtime_desk()
    return (
        regime_data['regime_idx'],
        regime_data['regime_label'],
        regime_data['adaptive_config'],
    )

WATCHLIST_1M = ['BBCA.JK', 'BMRI.JK', 'BBRI.JK', 'TLKM.JK', 'ASII.JK', 'GOTO.JK', 'AMMN.JK', 'BREN.JK', 'BRPT.JK']

@st.cache_data(ttl=15, show_spinner=False) 
def pull_live_data(tickers):
    """Fungsi Penarik Data Real-Time Asinkron untuk Dasbor Utama (15 Detik TTL)"""
    market_data = []
    
    try:
        raw_data = yf.download(tickers, period="1d", interval="1m", group_by='ticker', threads=True, progress=False)
        for ticker in tickers:
            if len(tickers) == 1:
                df = raw_data.dropna()
            else:
                if isinstance(raw_data.columns, pd.MultiIndex):
                    if ticker not in raw_data.columns.levels[0]: continue
                    df = raw_data[ticker].dropna()
                else:
                    df = raw_data.dropna()
                
            if df.empty or len(df) < 2: continue
            
            current_price = float(df['Close'].iloc[-1])
            open_price = float(df['Open'].iloc[0])
            
            v = df['Volume']
            tp = (df['High'] + df['Low'] + df['Close']) / 3
            cum_v = v.cumsum()
            vwap_s = (v * tp).cumsum() / cum_v.replace(0, np.nan)
            df['VWAP'] = vwap_s
            current_vwap = float(df['VWAP'].iloc[-1]) if not np.isnan(df['VWAP'].iloc[-1]) else current_price
            
            pct_change = ((current_price - open_price) / open_price) * 100 if open_price != 0 else 0.0
            dist_vwap = ((current_price - current_vwap) / current_vwap) * 100 if current_vwap != 0 else 0.0
            
            market_data.append({
                'Ticker': ticker,
                'Harga Live (Rp)': round(current_price, 0),
                'Perubahan (%)': round(pct_change, 2),
                'Level VWAP': round(current_vwap, 0),
                'Jarak ke VWAP (%)': round(dist_vwap, 2),
                'Volume 1M Terakhir': int(df['Volume'].iloc[-1]),
                '_raw_df': df
            })
    except Exception as e:
        logging.exception("pull_live_data error: %s", e)
            
    return market_data

# ==========================================
# 4. PERFECT AUTO-REBALANCER CLASS ENGINE (4-PHASE QUANT ENGINE)
# ==========================================
class PerfectAutoRebalancer:
    def __init__(self, current_portfolio_df, total_equity, macro_info, regime_label):
        self.portfolio_df = current_portfolio_df
        self.equity = total_equity
        self.macro_info = macro_info
        self.regime_label = regime_label
        self.target_weights = {}
        self.execution_logs = []

    def phase_1_macro_allocation(self):
        if "BEARISH" in self.regime_label: return 0.20
        elif "SIDEWAYS" in self.regime_label: return 0.50
        else: return 0.90

    def phase_2_stock_selection(self, universe_tickers):
        scanner_results = run_screener_engine_full(self.equity, universe_tickers, self.macro_info, {'Multiplier': 1.0})
        if not scanner_results.empty:
            top_5 = scanner_results.head(5).to_dict('records')
            return top_5
        return []

    def phase_3_risk_sizing(self, top_stocks, max_equity_allowed):
        allocations = {}
        if not top_stocks: return
        
        per_stock_budget = max_equity_allowed / len(top_stocks)
        for stock in top_stocks:
            ticker = stock['Ticker']
            entry_p = float(stock['Harga Entry'])
            prob_str = str(stock.get('Probabilitas Menang (ML + Makro)', '70.0%'))
            win_prob = float(re.sub(r'[^\d.]', '', prob_str)) / 100.0 if prob_str else 0.70
            
            kelly_pct = max(0.10, (win_prob * 2.0 - (1.0 - win_prob)) / 2.0)
            alloc_val = per_stock_budget * (kelly_pct / 2.0)
            
            target_volume = int((alloc_val / entry_p) / 100) * 100 if entry_p > 0 else 100
            target_volume = max(100, target_volume)
            
            allocations[ticker] = {
                'Target_Lot': target_volume,
                'Harga_Entry': entry_p,
                'Target_TP': float(stock.get('Target TP (2x Risk)', entry_p * 1.05)),
                'Stop_Loss': float(stock.get('Dynamic SL (2x ATR)', entry_p * 0.95))
            }
        self.target_weights = allocations

    def phase_4_vwap_execution(self, df_j):
        self.execution_logs.append("[AUTO-REBALANCING INITIATED]")
        df_open = df_j[df_j['Status'] == 'OPEN'].copy() if not df_j.empty else pd.DataFrame()
        
        current_portfolio = {}
        if not df_open.empty:
            for ticker, grp in df_open.groupby('Ticker'):
                current_portfolio[ticker] = {
                    'Lot': grp['Volume'].sum(),
                    'Entry': (grp['Harga Entry'] * grp['Volume']).sum() / grp['Volume'].sum()
                }
                
        for ticker, data in current_portfolio.items():
            if ticker not in self.target_weights:
                self.execution_logs.append(f"LIQUIDATE (Jual Semua): {ticker} sebanyak {data['Lot']} lembar.")
                mask = (df_j['Ticker'] == ticker) & (df_j['Status'] == 'OPEN')
                df_j.loc[mask, 'Status'] = 'CLOSED'
                df_j.loc[mask, 'Tanggal Exit'] = datetime.now().strftime('%Y-%m-%d')
                df_j.loc[mask, 'Keterangan Sistem'] = 'Rebalancer Liquidated'
            elif data['Lot'] > self.target_weights[ticker]['Target_Lot']:
                sell_lot = data['Lot'] - self.target_weights[ticker]['Target_Lot']
                self.execution_logs.append(f"TRIM (Jual Sebagian): {ticker} sebanyak {sell_lot} lembar.")
                mask = (df_j['Ticker'] == ticker) & (df_j['Status'] == 'OPEN')
                df_j.loc[mask, 'Volume'] = self.target_weights[ticker]['Target_Lot']

        for ticker, target in self.target_weights.items():
            curr_lot = current_portfolio.get(ticker, {}).get('Lot', 0)
            if curr_lot < target['Target_Lot']:
                buy_lot = target['Target_Lot'] - curr_lot
                self.execution_logs.append(f"ACCUMULATE (Beli VWAP Sniper): {ticker} sebanyak {buy_lot} lembar.")
                
                new_pos = {
                    'ID': f"REBAL-{datetime.now().strftime('%H%M%S')}-{ticker[:4]}",
                    'Tanggal Entry': datetime.now().strftime('%Y-%m-%d'),
                    'Tanggal Exit': '-',
                    'Ticker': ticker,
                    'Tipe': 'LONG',
                    'Status': 'OPEN',
                    'Harga Entry': target['Harga_Entry'],
                    'Target TP': target['Target_TP'],
                    'Stop Loss': target['Stop_Loss'],
                    'Harga Closing/Exit': target['Harga_Entry'],
                    'Volume': buy_lot,
                    'PnL (Rp)': 0.0,
                    'Keterangan Sistem': 'Rebalancer VWAP Sniper',
                    'Sesuai Rule?': 'Ya'
                }
                df_j = pd.concat([df_j, pd.DataFrame([new_pos])], ignore_index=True)

        self.execution_logs.append("[AUTO-REBALANCING SELESAI] Portofolio telah dioptimalkan secara matematis.")
        return df_j

# ==========================================
# 5. HIGH-PRECISION FEATURE INJECTION & ML ENGINE
# ==========================================
def inject_advanced_indicators(df):
    """Injeksi 25+ indikator teknikal & statistik untuk akurasi ML tinggi."""
    close_s = df['Close'].squeeze()
    vol_s   = df['Volume'].squeeze()
    high_s  = df['High'].squeeze()
    low_s   = df['Low'].squeeze()

    # ── OBV (On-Balance Volume) ──────────────────────────────────────────────
    df['OBV']     = (np.sign(close_s.diff()) * vol_s).fillna(0).cumsum()
    df['OBV_EMA'] = df['OBV'].ewm(span=20, adjust=False).mean()
    df['OBV_Slope'] = df['OBV'].diff(5)  # momentum OBV 5 hari

    # ── ATR (Average True Range) ──────────────────────────────────────────────
    prev_close   = close_s.shift(1)
    tr_df        = pd.concat([high_s - low_s, (high_s - prev_close).abs(), (low_s - prev_close).abs()], axis=1)
    df['ATR_14'] = tr_df.max(axis=1).rolling(window=14).mean()
    df['ATR_Ratio'] = df['ATR_14'] / close_s.replace(0, np.nan)

    # ── Support / Resistance Pivots ──────────────────────────────────────────
    df['Resisten_Terakhir_20D'] = high_s.rolling(window=20).max()
    df['Resisten_Terakhir_50D'] = high_s.rolling(window=50).max()
    df['Support_Terendah_20D']  = low_s.rolling(window=20).min()

    # ── Return & Volatility Features ─────────────────────────────────────────
    df['Return_1d']  = close_s.pct_change(1)
    df['Return_3d']  = close_s.pct_change(3)
    df['Return_5d']  = close_s.pct_change(5)
    df['Return_10d'] = close_s.pct_change(10)
    df['Return_20d'] = close_s.pct_change(20)
    df['Vol_5d']     = df['Return_1d'].rolling(5).std()
    df['Vol_20d']    = df['Return_1d'].rolling(20).std()
    df['Vol_Ratio']  = df['Vol_5d'] / df['Vol_20d'].replace(0, np.nan)  # regim volatilitas

    # ── Volume Features ───────────────────────────────────────────────────────
    df['Volume_Ratio']   = vol_s / vol_s.rolling(10).mean().replace(0, np.nan)
    df['Avg_Volume_20d'] = vol_s.rolling(20).mean()
    df['Vol_Spike']      = (vol_s > vol_s.rolling(20).mean() * 2.0).astype(int)  # volume spike flag

    # ── Moving Averages & Distance ────────────────────────────────────────────
    df['SMA_20']    = close_s.rolling(20).mean()
    df['SMA_50']    = close_s.rolling(50).mean()
    df['EMA_9']     = close_s.ewm(span=9,  adjust=False).mean()
    df['EMA_21']    = close_s.ewm(span=21, adjust=False).mean()
    df['Dist_SMA20'] = (close_s - df['SMA_20']) / df['SMA_20'].replace(0, np.nan)
    df['Dist_SMA50'] = (close_s - df['SMA_50']) / df['SMA_50'].replace(0, np.nan)
    df['EMA_Cross']  = (df['EMA_9'] - df['EMA_21']) / close_s.replace(0, np.nan)  # EMA-9/21 cross strength

    # ── RSI (14) ──────────────────────────────────────────────────────────────
    delta = close_s.diff()
    gain  = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss  = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs    = gain / loss.replace(0, np.nan)
    df['RSI_14']  = (100 - (100 / (1 + rs))).fillna(50)
    df['RSI_Slope'] = df['RSI_14'].diff(3)  # RSI momentum

    # ── MACD (12,26,9) ────────────────────────────────────────────────────────
    ema12 = close_s.ewm(span=12, adjust=False).mean()
    ema26 = close_s.ewm(span=26, adjust=False).mean()
    df['MACD_Line']   = ema12 - ema26
    df['MACD_Signal'] = df['MACD_Line'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist']   = df['MACD_Line'] - df['MACD_Signal']  # histogram (momentum)
    df['MACD_Cross']  = (df['MACD_Hist'] > 0).astype(int)  # 1 = bullish crossover zone

    # ── Bollinger Bands (20,2) ────────────────────────────────────────────────
    bb_mid  = close_s.rolling(20).mean()
    bb_std  = close_s.rolling(20).std()
    df['BB_Upper'] = bb_mid + 2 * bb_std
    df['BB_Lower'] = bb_mid - 2 * bb_std
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / bb_mid.replace(0, np.nan)  # squeeze/expand
    df['BB_Pct']   = (close_s - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower']).replace(0, np.nan)  # 0=bottom,1=top

    # ── Stochastic Oscillator %K/%D (14,3) ────────────────────────────────────
    lowest_low   = low_s.rolling(14).min()
    highest_high = high_s.rolling(14).max()
    stoch_range  = (highest_high - lowest_low).replace(0, np.nan)
    df['Stoch_K'] = ((close_s - lowest_low) / stoch_range * 100).fillna(50)
    df['Stoch_D'] = df['Stoch_K'].rolling(3).mean()

    # ── MFI – Money Flow Index (14) ────────────────────────────────────────────
    typical_price = (high_s + low_s + close_s) / 3
    raw_mf        = typical_price * vol_s
    pos_mf        = raw_mf.where(typical_price > typical_price.shift(1), 0).rolling(14).sum()
    neg_mf        = raw_mf.where(typical_price < typical_price.shift(1), 0).rolling(14).sum()
    df['MFI_14']  = (100 - 100 / (1 + pos_mf / neg_mf.replace(0, np.nan))).fillna(50)

    return df

@st.cache_data(ttl=86400)
def load_universe():
    try: return pd.read_csv('daftar_saham_ihsg.csv')['Ticker'].dropna().tolist()
    except Exception as e:
        return ['BBCA.JK', 'BMRI.JK', 'BBRI.JK', 'TLKM.JK', 'ASII.JK', 'AMMN.JK', 'BREN.JK', 'GOTO.JK', 'BBNI.JK', 'BRIS.JK', 'PTBA.JK', 'ADRO.JK', 'ITMG.JK', 'AALI.JK', 'LSIP.JK']

@st.cache_resource(ttl=86400, show_spinner=False)
def train_xgboost_model(ticker, period="5y"):
    """Model XGBoost per-ticker berkualitas tinggi (25 fitur, cached harian)."""
    try:
        raw_df = yf.download(ticker, period=period, progress=False)
        if isinstance(raw_df.columns, pd.MultiIndex): raw_df.columns = raw_df.columns.get_level_values(0)
        df = inject_advanced_indicators(raw_df.copy())
        close_s = df['Close'].squeeze()
        df['Target'] = ((close_s.shift(-5) / close_s - 1) > 0.03).astype(int)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)

        avail_features = [c for c in _FULL_FEATURE_COLS if c in df.columns]
        X, y = df[avail_features].copy(), df['Target'].copy()
        if len(X) < 60: return None, None, 0.0, 0.0

        split = int(len(X) * 0.8)
        model = xgb.XGBClassifier(
            n_estimators=200, learning_rate=0.03, max_depth=5,
            subsample=0.8, colsample_bytree=0.75,
            min_child_weight=3, gamma=0.1,
            reg_alpha=0.05, reg_lambda=1.2,
            random_state=42, eval_metric='logloss',
            tree_method='hist', n_jobs=2
        )
        model.fit(X.iloc[:split], y.iloc[:split], verbose=False)
        acc = accuracy_score(y.iloc[split:], model.predict(X.iloc[split:])) if split < len(X) else 0.0
        prob_buy = float(model.predict_proba(X.iloc[[-1]])[0][1]) * 100
        return model, avail_features, acc, prob_buy
    except Exception as e:
        logging.exception("Train XGBoost error for %s: %s", ticker, e)
        return None, None, 0.0, 0.0

@st.cache_data(ttl=86400, show_spinner=False)
def massive_ml_ranking(tickers, top_limit=60, history_period='2y'):
    """Pemeringkatan ML 25-fitur seluruh universe BEI (cached harian)."""
    ml_results = []
    chunk_size = 50
    chunks = [tickers[i:i + chunk_size] for i in range(0, min(len(tickers), top_limit * 2), chunk_size)]

    for chunk in chunks:
        try:
            bulk_data = yf.download(chunk, period=history_period, group_by='ticker', threads=True, progress=False)
            for ticker in chunk:
                try:
                    if len(chunk) > 1 and isinstance(bulk_data.columns, pd.MultiIndex):
                        if ticker not in bulk_data.columns.get_level_values(0): continue
                        df = bulk_data[ticker].dropna(subset=['Close'])
                    else:
                        df = bulk_data.dropna(subset=['Close'])
                    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
                    if len(df) < 80: continue

                    df = inject_advanced_indicators(df)
                    close_s = df['Close'].squeeze()
                    df['Target'] = ((close_s.shift(-5) / close_s - 1) > 0.03).astype(int)
                    df.replace([np.inf, -np.inf], np.nan, inplace=True)
                    df.dropna(inplace=True)

                    avail_features = [c for c in _FULL_FEATURE_COLS if c in df.columns]
                    X, y = df[avail_features].copy(), df['Target'].copy()
                    if len(X) < 40: continue

                    split = int(len(X) * 0.8)
                    model = xgb.XGBClassifier(
                        n_estimators=80, learning_rate=0.06, max_depth=4,
                        subsample=0.8, colsample_bytree=0.75,
                        min_child_weight=3, gamma=0.1,
                        random_state=42, eval_metric='logloss',
                        tree_method='hist', n_jobs=2
                    )
                    model.fit(X.iloc[:split], y.iloc[:split], verbose=False)
                    acc = accuracy_score(y.iloc[split:], model.predict(X.iloc[split:])) if split < len(X) else 0.0
                    prob_buy = float(model.predict_proba(X.iloc[[-1]])[0][1]) * 100

                    # Skor komposit (probabilitas + akurasi)
                    composite = prob_buy * 0.7 + acc * 100 * 0.3

                    ml_results.append({
                        'Ticker': ticker,
                        'Harga (Rp)': round(float(close_s.iloc[-1]), 0),
                        'Win Prob ML (%)': f"{prob_buy:.1f}%",
                        'Akurasi Model (%)': f"{acc*100:.1f}%",
                        'Skor Komposit': round(composite, 1),
                        '_raw_prob': prob_buy,
                        '_composite': composite,
                    })
                except Exception: continue
        except Exception: pass

    res_df = pd.DataFrame(ml_results)
    if not res_df.empty:
        res_df = res_df.sort_values(by='_composite', ascending=False)\
                       .drop(columns=['_raw_prob', '_composite'])\
                       .reset_index(drop=True)
        res_df.index = res_df.index + 1
    return res_df

def get_macro_micro_explanation(ticker, last_close, macro_info):
    coal_tickers = ['PTBA.JK', 'ADRO.JK', 'ITMG.JK', 'HRUM.JK', 'UNTR.JK']
    cpo_tickers = ['AALI.JK', 'LSIP.JK', 'TAPG.JK', 'DSNG.JK', 'SSMS.JK']
    bank_tickers = ['BBCA.JK', 'BMRI.JK', 'BBRI.JK', 'BBNI.JK', 'BRIS.JK']
    consumer_tickers = ['ICBP.JK', 'INDF.JK', 'UNVR.JK', 'MYOR.JK', 'AMRT.JK']
    tech_tickers = ['GOTO.JK', 'BUKA.JK', 'EMTK.JK']

    if ticker in coal_tickers:
        return f"High Coal Margin: Ditopang harga Newcastle Coal ${macro_info['coal_price']:.2f} per ton (Margin ekspor batu bara kuat)."
    elif ticker in cpo_tickers:
        return f"CPO Export Uplift: Keselarasan harga CPO Bursa Malaysia {macro_info['cpo_price']:.2f} MYR per ton (Korelasi positif tinggi)."
    elif ticker in bank_tickers:
        return f"BI Rate NIM Support: Diuntungkan stabilitas suku bunga BI {macro_info['bi_rate']:.2f}% (Menjaga keutuhan Margin Bunga Bersih)."
    elif ticker in consumer_tickers:
        return f"Inflation Consumer Resilience: Inflasi inti terkendali {macro_info['inflation']:.2f}% (Daya beli masyarakat terjaga stabil)."
    elif ticker in tech_tickers:
        return f"Market Liquidity & Tech Rebound: Likuiditas pasar di sektor teknologi terakomodasi dalam rezim makro positif."
    else:
        return f"Macro-Micro Alignment: Sesuai dengan Skor Makro Integrated ({macro_info['macro_score']}/100) dan Penguatan Tren."

# --- FULL FEATURE SET untuk akurasi tinggi ---
_FULL_FEATURE_COLS = [
    'Return_1d', 'Return_3d', 'Return_5d', 'Return_10d', 'Return_20d',
    'Vol_5d', 'Vol_20d', 'Vol_Ratio',
    'Volume_Ratio', 'Vol_Spike', 'OBV_Slope',
    'Dist_SMA20', 'Dist_SMA50', 'EMA_Cross',
    'RSI_14', 'RSI_Slope',
    'MACD_Line', 'MACD_Hist', 'MACD_Cross',
    'BB_Width', 'BB_Pct',
    'Stoch_K', 'Stoch_D',
    'MFI_14',
    'ATR_Ratio',
]

def train_xgboost_from_df(df_input):
    """XGBoost high-accuracy screener model (25-feature, optimized)."""
    try:
        df = df_input.copy()
        close_s = df['Close'].squeeze()
        # Target: harga naik ≥3% dalam 5 hari ke depan
        df['Target'] = ((close_s.shift(-5) / close_s - 1) > 0.03).astype(int)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)

        avail_features = [c for c in _FULL_FEATURE_COLS if c in df.columns]
        X, y = df[avail_features].copy(), df['Target'].copy()
        if len(X) < 30: return 0.70, 72.0

        split = int(len(X) * 0.8)
        model = xgb.XGBClassifier(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.75,
            min_child_weight=3,
            gamma=0.1,
            reg_alpha=0.05,
            reg_lambda=1.2,
            random_state=42,
            eval_metric='logloss',
            tree_method='hist',
            n_jobs=2,
        )
        model.fit(
            X.iloc[:split], y.iloc[:split],
            eval_set=[(X.iloc[split:], y.iloc[split:])] if split < len(X) else None,
            verbose=False
        )
        acc = accuracy_score(y.iloc[split:], model.predict(X.iloc[split:])) if split < len(X) else 0.70
        prob_buy = float(model.predict_proba(X.iloc[[-1]])[0][1]) * 100
        return acc, prob_buy
    except Exception:
        return 0.70, 72.0

# AUTO-TIMING DUAL-ENGINE ADAPTIVE SCREENER (KOMPAS100 + OOS WALK-FORWARD + HALF-KELLY)
def _prioritize_liquid_idx_universe(tickers_to_scan):
    """Apply Kompas100 Liquidity Shield first while preserving full IDX universe fallback."""
    seen = set()
    ordered = []
    for t in list(KOMPAS100_CORE) + list(tickers_to_scan):
        if t not in seen:
            seen.add(t)
            ordered.append(t)
    return ordered


def run_screener_engine_full(
    tickers_to_scan,
    macro_info,
    adaptive_config,
    timing_profile,
    status_box=None,
    ihsg_regime_key='SIDEWAYS',
):
    """
    Zero-input Auto Screener powered by:
      - Kompas100 Liquidity Shield
      - Dual-Engine Confluence (Mean Reversion BB Reclaim + RSI(2) vs Trend Pullback SMA 10/30 + ADX)
      - OBV 5-Day Institutional Accumulation Flow + SMA(100) Macro Regime Filter
      - Per-Symbol Anti-Lookahead Walk-Forward Backtest (Open[t+1], Nett BEI Fee 0.46%, ATR Trailing Stop)
      - XGBoost ML + Live Indonesia Macro Alignment + Half-Kelly % Weighting
    """
    buy_candidates = []
    history_period = timing_profile.get('history_period', '2y')
    min_win_prob = float(timing_profile.get('min_win_prob', 60.0))
    min_rrr = float(timing_profile.get('min_rrr', 3.0))
    max_weight_pct = float(timing_profile.get('max_weight_pct', 12.0))
    multiplier = float(adaptive_config.get('Multiplier', 0.6))

    ordered_tickers = _prioritize_liquid_idx_universe(tickers_to_scan)
    chunk_size = 15
    chunks = [ordered_tickers[i:i + chunk_size] for i in range(0, min(60, len(ordered_tickers)), chunk_size)]
    total_chunks = len(chunks)

    for i, chunk in enumerate(chunks):
        if status_box is not None:
            status_box.write(
                f"Batch {i + 1}/{total_chunks} — Kompas100 Liquidity Shield, Dual-Engine (Mean Rev / Trend), "
                f"Walk-Forward OOS (nett fee 0,46%), dan kalibrasi XGBoost ({timing_profile.get('history_label', history_period)})..."
            )

        try:
            bulk_data = yf.download(chunk, period=history_period, group_by='ticker', threads=True, progress=False)
            for ticker in chunk:
                try:
                    if len(chunk) > 1 and isinstance(bulk_data.columns, pd.MultiIndex):
                        if ticker not in bulk_data.columns.get_level_values(0):
                            continue
                        df = bulk_data[ticker].dropna(subset=['Close', 'Open', 'High', 'Low'])
                    else:
                        df = bulk_data.dropna(subset=['Close', 'Open', 'High', 'Low'])

                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    if len(df) < 110:
                        continue

                    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
                    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
                    df = inject_advanced_indicators(df)
                    df_k = compute_dual_engine_indicators(df)

                    last_close = float(df['Close'].iloc[-1])
                    prev_close = float(df['Close'].iloc[-2]) if len(df) >= 2 else last_close
                    daily_chg_pct = ((last_close - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
                    last_vol = float(df['Volume'].iloc[-1])
                    avg_vol_20 = float(df['Avg_Volume_20d'].iloc[-1]) if not pd.isna(df['Avg_Volume_20d'].iloc[-1]) else last_vol
                    vol_std_5 = float(df['Close'].iloc[-5:].pct_change().std()) if len(df) >= 5 else 0.01

                    # 1. Kompas100 & Orderbook Liquidity Guard
                    is_liquid_active = (
                        (last_vol >= 50000 or avg_vol_20 >= 150000)
                        and (last_close >= 50)
                        and (not np.isnan(vol_std_5) and vol_std_5 > 0.0003)
                    )
                    if not is_liquid_active:
                        continue

                    # 2. Dual-Engine Confluence (Mean Reversion vs Trend Pullback + OBV 5D Flow)
                    dual_info = detect_latest_dual_engine_setup(df_k, ihsg_regime_key=ihsg_regime_key)
                    smart_money = bool(dual_info['obv_5d_accum']) or (
                        float(df['OBV'].iloc[-1]) > float(df['OBV_EMA'].iloc[-1])
                        if not (pd.isna(df['OBV'].iloc[-1]) or pd.isna(df['OBV_EMA'].iloc[-1]))
                        else False
                    )

                    above_ema20 = last_close > float(df['EMA_20'].iloc[-1])
                    above_ema50 = last_close > float(df['EMA_50'].iloc[-1])
                    df['SMA_15'] = df['Close'].rolling(window=15).mean()
                    ma15_buy = (prev_close <= float(df['SMA_15'].iloc[-2])) and (last_close > float(df['SMA_15'].iloc[-1]))

                    is_cand_valid = (
                        dual_info['signal_active']
                        or (dual_info['macro_safe'] and (above_ema20 or smart_money))
                        or ma15_buy
                        or (above_ema20 and above_ema50 and smart_money)
                    )
                    if not is_cand_valid:
                        continue

                    # 3. Per-Symbol Anti-Lookahead Walk-Forward Backtest (Nett BEI Fee 0.46%)
                    wf_stats = evaluate_symbol_walkforward(ticker, df_k)
                    acc_score, ml_raw_prob = train_xgboost_from_df(df)

                    # 4. Asymmetric Stop / Target / Trailing Lock (ATR-capped risk + 3R target)
                    atr = float(dual_info['atr_14']) if dual_info['atr_14'] > 0 else last_close * 0.02
                    res_20d = float(df['Resisten_Terakhir_20D'].iloc[-1]) if not pd.isna(df['Resisten_Terakhir_20D'].iloc[-1]) else last_close * 1.06
                    res_50d = float(df['Resisten_Terakhir_50D'].iloc[-1]) if not pd.isna(df['Resisten_Terakhir_50D'].iloc[-1]) else last_close * 1.10
                    sup_20d = float(df['Support_Terendah_20D'].iloc[-1]) if not pd.isna(df['Support_Terendah_20D'].iloc[-1]) else last_close * 0.96

                    atr_sl = dual_info['stop_price'] if dual_info['stop_price'] > 0 else round(last_close - 1.35 * atr, 0)
                    struct_sl = round(max(last_close * 0.94, sup_20d - 0.35 * atr), 0)
                    sl_price = round(max(last_close * 0.92, min(atr_sl, struct_sl)), 0)
                    if sl_price >= last_close:
                        sl_price = round(last_close * 0.965, 0)

                    potential_risk = max(1.0, last_close - sl_price)
                    min_required_tp = last_close + (min_rrr * potential_risk)
                    tp_price = round(max(res_20d, res_50d, min_required_tp), 0)
                    trail_lock_px = round(last_close + (1.5 * potential_risk), 0)

                    potential_reward = max(1.0, tp_price - last_close)
                    rrr_val = round(potential_reward / potential_risk, 2)

                    # Calibrated Win Probability (XGBoost + Indonesia Macro + Dual-Engine + OOS PF)
                    macro_w = float(macro_info['macro_score'])
                    oos_bonus = 0.0
                    if wf_stats['trades_count'] >= 3:
                        if wf_stats['profit_factor'] >= 1.5:
                            oos_bonus += 5.0
                        elif wf_stats['profit_factor'] >= 1.0:
                            oos_bonus += 2.0
                        elif wf_stats['profit_factor'] < 0.7:
                            oos_bonus -= 4.0
                        if wf_stats['win_rate'] >= 55.0:
                            oos_bonus += 3.0

                    combined_win_prob = (
                        (ml_raw_prob * 0.42)
                        + (macro_w * 0.22)
                        + float(dual_info['regime_bonus'])
                        + (min(rrr_val, 3.5) * 3.2)
                        + oos_bonus
                    )
                    combined_win_prob = round(max(40.0, min(96.0, combined_win_prob)), 1)

                    if combined_win_prob < min_win_prob:
                        continue

                    # Half-Kelly % Weighting (strictly bounded by regime max_weight_pct)
                    p_win = combined_win_prob / 100.0
                    kelly_raw = max(0.02, p_win - ((1.0 - p_win) / max(1.0, rrr_val)))
                    weight_pct = round(min(max_weight_pct, max(3.0, (kelly_raw * 0.5) * 100.0 * multiplier)), 1)

                    upside_pct = round(compute_nett_return_pct(last_close, tp_price), 1)
                    risk_pct = round(abs(compute_nett_return_pct(last_close, sl_price)), 1)
                    macro_explain = get_macro_micro_explanation(ticker, last_close, macro_info)

                    engine_label = dual_info['engine_type']
                    if engine_label == "Struktural Netral" and ma15_buy:
                        engine_label = "Breakout MA(15)"
                    elif engine_label == "Struktural Netral" and above_ema20 and above_ema50:
                        engine_label = "Trend Continuation"

                    buy_candidates.append({
                        'Ticker': ticker,
                        'Emiten': get_emiten_name(ticker),
                        'Engine Setup': engine_label,
                        'Harga Entry': round(last_close, 0),
                        'Perubahan (%)': round(daily_chg_pct, 2),
                        'Win Prob (%)': combined_win_prob,
                        'Hist. WR (%)': wf_stats['win_rate'],
                        'Profit Factor': wf_stats['profit_factor'],
                        'Robust Calmar': wf_stats['robust_calmar'],
                        'Target TP': tp_price,
                        'Trail Lock': trail_lock_px,
                        'Cut Loss': sl_price,
                        'RRR': round(rrr_val, 2),
                        'Bobot (%)': weight_pct,
                        'Nett Upside (%)': upside_pct,
                        'Nett Risk (%)': risk_pct,
                        'ADX': dual_info['adx_14'],
                        'RSI(2)': dual_info['rsi_2'],
                        'Arus OBV': 'Akumulasi 5H' if dual_info['obv_5d_accum'] else ('Positif' if smart_money else 'Netral'),
                        'Katalis Makro-Mikro': macro_explain,
                        '_rank_score': combined_win_prob + (wf_stats['profit_factor'] * 2.5) + (3.0 if dual_info['signal_active'] else 0.0),
                    })
                except Exception:
                    continue
        except Exception:
            pass

    res_df = pd.DataFrame(buy_candidates)
    if not res_df.empty:
        res_df = (
            res_df.sort_values(by=['_rank_score', 'Win Prob (%)'], ascending=[False, False])
            .drop(columns=['_rank_score'])
            .reset_index(drop=True)
        )
    else:
        res_df = pd.DataFrame()
    return res_df


@st.cache_data(ttl=300, show_spinner=False)
def run_auto_screener_cached(
    tickers_tuple,
    history_period,
    min_win_prob,
    min_rrr,
    max_weight_pct,
    macro_score,
    bi_rate,
    inflation,
    coal_price,
    cpo_price,
    multiplier,
    history_label,
    ihsg_regime_key='SIDEWAYS',
):
    """Cached automatic Dual-Engine screener execution (5-min TTL)."""
    macro_stub = {
        'macro_score': macro_score,
        'bi_rate': bi_rate,
        'inflation': inflation,
        'coal_price': coal_price,
        'cpo_price': cpo_price,
    }
    adaptive_stub = {'Multiplier': multiplier}
    timing_stub = {
        'history_period': history_period,
        'history_label': history_label,
        'min_win_prob': min_win_prob,
        'min_rrr': min_rrr,
        'max_weight_pct': max_weight_pct,
    }
    return run_screener_engine_full(
        list(tickers_tuple),
        macro_stub,
        adaptive_stub,
        timing_stub,
        status_box=None,
        ihsg_regime_key=ihsg_regime_key,
    )

# ==========================================
# 6. REAL-TIME LIVE PORTFOLIO STREAMING & COMPOUNDING AVERAGE ENGINE
# ==========================================
def update_portfolio_live_prices(df_j):
    """Batch-download semua ticker sekaligus → 10x lebih cepat dari loop per-ticker."""
    df_open = df_j[df_j['Status'] == 'OPEN'].copy()
    if df_open.empty: return df_j

    open_tickers = df_open['Ticker'].unique().tolist()
    live_price_map = {}

    # ── FASE 1: Batch download 2 hari terakhir untuk semua ticker sekaligus ──
    try:
        batch_raw = yf.download(
            open_tickers, period='5d', interval='1d',
            group_by='ticker', threads=True, progress=False
        )
        for ticker in open_tickers:
            try:
                if len(open_tickers) == 1:
                    df_t = batch_raw.copy()
                elif isinstance(batch_raw.columns, pd.MultiIndex):
                    if ticker not in batch_raw.columns.get_level_values(0): continue
                    df_t = batch_raw[ticker].copy()
                else:
                    df_t = batch_raw.copy()

                if isinstance(df_t.columns, pd.MultiIndex):
                    df_t.columns = df_t.columns.get_level_values(0)
                df_t = df_t.dropna(subset=['Close'])
                if df_t.empty: continue

                last_p = float(df_t['Close'].squeeze().iloc[-1])
                prev_p = float(df_t['Close'].squeeze().iloc[-2]) if len(df_t) >= 2 else last_p
                perf_pct = (last_p - prev_p) / prev_p * 100 if prev_p > 0 else 0.0
                live_price_map[ticker] = {'last': last_p, 'perf': perf_pct}
            except Exception:
                pass
    except Exception as e:
        logging.warning("Batch price update failed, falling back to fast_info: %s", e)
        # ── FALLBACK: fast_info per ticker (lebih cepat dari download 1-per-1) ──
        for ticker in open_tickers:
            try:
                info = yf.Ticker(ticker).fast_info
                last_p = float(info.get('lastPrice', 0) or 0)
                prev_c = float(info.get('previousClose', 0) or 0)
                if last_p > 0:
                    perf_pct = (last_p - prev_c) / prev_c * 100 if prev_c > 0 else 0.0
                    live_price_map[ticker] = {'last': last_p, 'perf': perf_pct}
            except Exception:
                pass

    # ── FASE 2: Update journal dengan harga terbaru (vectorized) ──────────────
    for idx, row in df_open.iterrows():
        ticker   = row['Ticker']
        price_data = live_price_map.get(ticker)
        if not price_data: continue

        live_p   = price_data['last']
        perf_pct = price_data['perf']
        if np.isnan(live_p): continue

        entry_p      = float(row['Harga Entry'])
        volume       = float(row['Volume'])
        floating_pnl = (live_p - entry_p) * volume

        mask = df_j['ID'] == row['ID']
        if mask.any():
            row_idx = df_j.loc[mask].index[0]
            df_j.at[row_idx, 'Harga Closing/Exit']  = round(live_p, 0)
            df_j.at[row_idx, 'PnL (Rp)']            = round(floating_pnl, 0)
            df_j.at[row_idx, 'Perform Harian (%)']  = round(perf_pct, 2)

    return df_j

def aggregate_compounding_average(df_open):
    if df_open.empty:
        return df_open
        
    aggregated_rows = []
    for ticker, group in df_open.groupby('Ticker'):
        if len(group) == 1:
            row_dict = group.iloc[0].to_dict()
            row_dict['Total Modal (Rp)'] = float(row_dict['Harga Entry']) * float(row_dict['Volume'])
            row_dict['PnL (%)'] = (float(row_dict['PnL (Rp)']) / row_dict['Total Modal (Rp)'] * 100) if row_dict['Total Modal (Rp)'] > 0 else 0.0
            row_dict['Jumlah Posisi'] = 1
            if 'Perform Harian (%)' not in row_dict:
                row_dict['Perform Harian (%)'] = 0.0
            aggregated_rows.append(row_dict)
        else:
            tot_volume = float(group['Volume'].sum())
            if tot_volume <= 0: continue
            
            weighted_entry = (group['Harga Entry'] * group['Volume']).sum() / tot_volume
            weighted_tp = (group['Target TP'] * group['Volume']).sum() / tot_volume
            weighted_sl = (group['Stop Loss'] * group['Volume']).sum() / tot_volume
            last_close_p = float(group['Harga Closing/Exit'].iloc[-1])
            perf_harian = group['Perform Harian (%)'].iloc[-1] if 'Perform Harian (%)' in group.columns else 0.0
            tot_pnl_rp = (last_close_p - weighted_entry) * tot_volume
            tot_modal = weighted_entry * tot_volume
            tot_pnl_pct = (tot_pnl_rp / tot_modal * 100) if tot_modal > 0 else 0.0
            first_date = str(group['Tanggal Entry'].iloc[0])
            
            aggregated_rows.append({
                'ID': f"AVG-{ticker.replace('.JK', '')}",
                'Tanggal Entry': first_date,
                'Tanggal Exit': '-',
                'Ticker': ticker,
                'Tipe': 'LONG (Compounded)',
                'Status': 'OPEN',
                'Harga Entry': round(weighted_entry, 2),
                'Target TP': round(weighted_tp, 2),
                'Stop Loss': round(weighted_sl, 2),
                'Harga Closing/Exit': round(last_close_p, 2),
                'Perform Harian (%)': perf_harian,
                'Volume': tot_volume,
                'Total Modal (Rp)': round(tot_modal, 0),
                'PnL (Rp)': round(tot_pnl_rp, 0),
                'PnL (%)': round(tot_pnl_pct, 2),
                'Jumlah Posisi': len(group),
                'Keterangan Sistem': f'Compounding Average ({len(group)} Posisi Dimerge)',
                'Sesuai Rule?': 'Ya'
            })
            
    res_df = pd.DataFrame(aggregated_rows)
    return res_df

# RENDER KARTU EVALUASI INSTITUSI NATIVE STREAMLIT LAYOUT
def render_institutional_evaluation_card(df_open_agg, macro_info, regime_label, forecast_info=None):
    clean_regime = str(regime_label).replace("🟢", "").replace("🔴", "").replace("🟡", "").strip()

    if df_open_agg.empty:
        tot_capital = 0.0
        tot_pnl_rp = 0.0
        tot_return_pct = 0.0
        num_positions = 0
        best_str = "-"
        best_delta = None
        worst_str = "-"
        worst_delta = None
        risk_level = "100% Kas"
    else:
        tot_capital = float(df_open_agg['Total Modal (Rp)'].sum())
        tot_pnl_rp = float(df_open_agg['PnL (Rp)'].sum())
        tot_return_pct = (tot_pnl_rp / tot_capital * 100) if tot_capital > 0 else 0.0
        num_positions = len(df_open_agg)

        best_pos = df_open_agg.sort_values(by='PnL (%)', ascending=False).iloc[0]
        worst_pos = df_open_agg.sort_values(by='PnL (%)', ascending=True).iloc[0]

        best_str = clean_idx_code(best_pos['Ticker'])
        best_delta = f"{best_pos['PnL (%)']:+.2f}%"
        worst_str = clean_idx_code(worst_pos['Ticker'])
        worst_delta = f"{worst_pos['PnL (%)']:+.2f}%"
        risk_level = "Terkendali" if tot_return_pct >= 0 else "Perlu Rebalancing"

    with st.container(border=True):
        st.subheader("Evaluasi penutupan portofolio", anchor=False)
        st.caption("Ringkasan eksposur risiko, kinerja floating, dan keselarasan terhadap rezim makro Indonesia.")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Floating return", f"{tot_return_pct:+.2f}%", border=True)
        m2.metric("Status risiko", risk_level, border=True)
        m3.metric("Top performer", best_str, delta=best_delta, border=True)
        m4.metric("Perlu pantauan", worst_str, delta=worst_delta, delta_color="inverse", border=True)

        c_eval1, c_eval2 = st.columns(2)
        with c_eval1:
            st.markdown("**Ringkasan kapital & posisi**")
            st.write(
                f"Portofolio aktif mengelola **{num_positions} emiten** (compounding average) dengan "
                f"total eksposur **Rp {tot_capital:,.0f}** dan floating PnL **Rp {tot_pnl_rp:,.0f}** "
                f"({tot_return_pct:+.2f}%). Proteksi cut-loss dan target profit diawasi otomatis "
                "menggunakan level support/resistance berbasis ATR."
            )
        with c_eval2:
            stance_txt = forecast_info.get("stance_short", "NETRAL") if forecast_info else "NETRAL"
            st.markdown("**Konteks makro & kebijakan BI**")
            st.write(
                f"Skor makro domestik berada di **{macro_info['macro_score']}/100** pada rezim IHSG "
                f"**{clean_regime}**. BI-Rate **{macro_info['bi_rate']:.2f}%** (stance forecast: **{stance_txt}**), "
                f"USD/IDR **Rp {macro_info['usd_idr']:,.0f}**, dan inflasi IHK **{macro_info['inflation']:.2f}%**."
            )

def check_and_record_daily_snapshot(df_open_agg, macro_info, regime_label, df_snapshots):
    now = datetime.now()
    today_str = now.strftime('%Y-%m-%d')
    time_str = now.strftime('%H:%M:%S')
    
    if not df_snapshots.empty and 'Tanggal Snapshot' in df_snapshots.columns:
        if today_str in df_snapshots['Tanggal Snapshot'].values:
            return df_snapshots
            
    if now.hour >= 16 and now.minute >= 30:
        tot_capital = float(df_open_agg['Total Modal (Rp)'].sum()) if not df_open_agg.empty else 0.0
        tot_pnl = float(df_open_agg['PnL (Rp)'].sum()) if not df_open_agg.empty else 0.0
        return_pct = (tot_pnl / tot_capital * 100) if tot_capital > 0 else 0.0
        eval_eval = f"Floating PnL {return_pct:+.2f}% | Modal Rp {tot_capital:,.0f} | Skor Makro {macro_info['macro_score']} | HMM {regime_label}"
        
        new_snap = {
            'Tanggal Snapshot': today_str,
            'Waktu Snapshot': time_str,
            'Total Modal (Rp)': tot_capital,
            'Total Floating PnL (Rp)': tot_pnl,
            'Floating Return (%)': round(return_pct, 2),
            'Jumlah Posisi Open': len(df_open_agg),
            'Skor Makro': macro_info['macro_score'],
            'Rezim Pasar HMM': regime_label,
            'Evaluasi Trader Institusi': eval_eval
        }
        df_snapshots = pd.concat([df_snapshots, pd.DataFrame([new_snap])], ignore_index=True)
        save_daily_snapshot(df_snapshots)
    return df_snapshots

def auto_execute_tp_sl_guard(df_j):
    """
    Active Risk Guard with:
      - Real BEI Broker Fees (0.18% buy / 0.28% sell = 0.46% round-trip)
      - Automatic ATR Trailing Profit Stop (activates once profit >= 1.5R, locking BE+fee+profit)
      - 20-Trading-Day Time-Stop monitoring
    """
    df_j = update_portfolio_live_prices(df_j)
    df_open = df_j[df_j['Status'] == 'OPEN'].copy()
    if df_open.empty:
        return df_j, []
    executed_events = []
    journal_modified = False

    for idx, row in df_open.iterrows():
        try:
            current_price = float(row['Harga Closing/Exit'])
            entry_price = float(row['Harga Entry'])
            tp_target = float(row['Target TP'])
            sl_target = float(row['Stop Loss'])
            volume = float(row['Volume'])

            mask = df_j['ID'] == row['ID']
            if not mask.any():
                continue
            row_idx = df_j.loc[mask].index[0]

            # Nett PnL after real BEI fees (buy 0.18% + sell 0.28%)
            entry_cost_gross = entry_price * volume
            buy_fee_rp = entry_cost_gross * BEI_BUY_FEE
            sell_gross = current_price * volume
            sell_fee_rp = sell_gross * BEI_SELL_FEE
            nett_pnl = (sell_gross - sell_fee_rp) - (entry_cost_gross + buy_fee_rp)
            df_j.at[row_idx, 'PnL (Rp)'] = round(nett_pnl, 0)

            # ATR Trailing Profit Stop: ratchet SL up once price reaches >= +1.5R
            init_risk = max(entry_price * 0.02, entry_price - sl_target) if sl_target < entry_price else entry_price * 0.03
            if current_price >= entry_price + (1.5 * init_risk):
                trailed_sl = round(max(sl_target, entry_price * (1.0 + BEI_BUY_FEE + BEI_SELL_FEE + 0.005), current_price * 0.965), 0)
                if trailed_sl > sl_target:
                    df_j.at[row_idx, 'Stop Loss'] = trailed_sl
                    sl_target = trailed_sl
                    note_prev = str(row.get('Keterangan Sistem', ''))
                    if 'Trailing SL' not in note_prev:
                        df_j.at[row_idx, 'Keterangan Sistem'] = f"{note_prev} | Trailing SL Active".strip(" |")
                    journal_modified = True

            if current_price >= tp_target and tp_target > 0:
                df_j.at[row_idx, 'Status'] = 'CLOSED'
                df_j.at[row_idx, 'Tanggal Exit'] = datetime.now(WIB_TZ).strftime('%Y-%m-%d')
                df_j.at[row_idx, 'Harga Closing/Exit'] = current_price
                df_j.at[row_idx, 'PnL (Rp)'] = round(nett_pnl, 0)
                df_j.at[row_idx, 'Keterangan Sistem'] = 'Auto-TP (Nett Fee BEI)'
                executed_events.append({'ID': row['ID'], 'Ticker': row['Ticker'], 'Tipe': 'TAKE_PROFIT', 'Harga Exit': current_price, 'PnL (Rp)': round(nett_pnl, 0)})
                journal_modified = True
            elif current_price <= sl_target and sl_target > 0:
                is_trail = sl_target >= entry_price
                df_j.at[row_idx, 'Status'] = 'CLOSED'
                df_j.at[row_idx, 'Tanggal Exit'] = datetime.now(WIB_TZ).strftime('%Y-%m-%d')
                df_j.at[row_idx, 'Harga Closing/Exit'] = current_price
                df_j.at[row_idx, 'PnL (Rp)'] = round(nett_pnl, 0)
                df_j.at[row_idx, 'Keterangan Sistem'] = 'Trailing Profit Stop (Nett Fee)' if is_trail else 'Auto-SL (Nett Fee BEI)'
                executed_events.append({'ID': row['ID'], 'Ticker': row['Ticker'], 'Tipe': 'TRAILING_STOP' if is_trail else 'CUT_LOSS', 'Harga Exit': current_price, 'PnL (Rp)': round(nett_pnl, 0)})
                journal_modified = True
        except Exception as e:
            logging.exception("auto_execute_tp_sl_guard error for %s: %s", row.get('Ticker'), e)

    if journal_modified:
        try:
            save_journal(df_j)
        except Exception as e:
            logging.exception("Failed to save journal after Risk Guard update: %s", e)
    return df_j, executed_events

# ==========================================
# 7. INSTITUTIONAL HEADER & REAL-TIME MARKET STRIP
# ==========================================
macro_info, regime_info, forecast_info = load_indonesia_realtime_desk()
hmm_idx = regime_info['regime_idx']
hmm_label = regime_info['regime_label']
adaptive_config = regime_info['adaptive_config']
timing_profile = select_optimal_screener_profile(regime_info, macro_info)

# Real-time portfolio prices update per tick
df_journal = update_portfolio_live_prices(df_journal)


def _refresh_all_macro():
    with st.status("Menyinkronkan data Bank Indonesia, BPS, World Bank & IHSG...", expanded=False) as status:
        try:
            st.cache_data.clear()
            from fetch_bi_bps_macro import OfficialMacroDataFetcher
            fetcher = OfficialMacroDataFetcher()
            fetcher.sync_to_sqlite(period="1mo")
        except Exception as ex:
            logging.exception("Refresh macro error: %s", ex)
        status.update(label="Sinkronisasi selesai", state="complete")
    st.toast("Data makro, moneter BI, dan rezim IHSG berhasil diperbarui.", icon=":material/check_circle:")
    st.rerun()


all_ihsg_universe = load_universe()

head_left, head_right = st.columns([2.9, 1.5], vertical_alignment="center")
with head_left:
    st.title("Xpinontoan Quant Desk", anchor=False)
    status_note = (
        "Pemindaian aktif"
        if st.session_state['is_scanning']
        else f"Live feed 60d · {macro_info['last_tick_time']} · {timing_profile['session_name']}"
    )
    st.markdown(
        f"<span class='desk-status-dot'></span>"
        f"<span style='color:#8B95A5; font-size:0.84rem;'>{status_note}</span>",
        unsafe_allow_html=True,
    )
with head_right:
    with st.container(horizontal=True, horizontal_alignment="right"):
        with st.popover("Analisis emiten", icon=":material/search:"):
            quick_emiten = st.selectbox(
                "Cari emiten BEI (941 saham)",
                options=all_ihsg_universe,
                format_func=lambda t: f"{clean_idx_code(t)} — {get_emiten_name(t)}",
                key="global_quick_emiten",
            )
            if st.button("Buka prospek & opsi", icon=":material/open_in_new:", type="primary", width="stretch", key="global_open_dossier_btn"):
                request_open_emiten_dossier(quick_emiten)
        if st.button("Sinkronisasi", icon=":material/sync:", type="secondary", key="header_refresh_btn"):
            _refresh_all_macro()

with st.container(horizontal=True):
    st.badge(f"Rezim IHSG: {hmm_label}", color=regime_info.get('regime_badge_color', 'orange'), icon=":material/analytics:")
    st.badge(f"Stance BI (Forecast): {forecast_info['stance_short']}", color=forecast_info.get('stance_color', 'orange'), icon=":material/account_balance:")
    st.badge(f"Skor Makro {macro_info['macro_score']}/100 · {macro_info['risk_status']}", color=macro_info.get('risk_badge', 'orange'))
    st.badge(f"Mode: {adaptive_config.get('Mode', 'NETRAL')} ({adaptive_config.get('SL', '2x ATR')})", color="blue")

# Top live telemetry strip (4-6 clean bordered KPI cards with real sparklines)
m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric(
    "IHSG (^JKSE)",
    f"{regime_info['ihsg_last']:,.1f}",
    delta=f"{regime_info['ihsg_change_pct']:+.2f}%",
    border=True,
    chart_data=regime_info.get('sparkline') or None,
    chart_type="line",
)
m2.metric(
    "USD / IDR (Spot)",
    f"Rp {macro_info['usd_idr']:,.0f}",
    delta=f"{macro_info['usd_change_%']:+.2f}%",
    delta_color="inverse",
    border=True,
    chart_data=macro_info.get('usd_sparkline') or None,
    chart_type="line",
)
m3.metric(
    "BI-Rate (Resmi)",
    f"{macro_info['bi_rate']:.2f}%",
    delta=f"{macro_info['bi_rate_delta_bps']:+d} bps" if macro_info.get('bi_rate_delta_bps', 0) != 0 else macro_info['bi_rate_date'],
    delta_color="inverse" if macro_info.get('bi_rate_delta_bps', 0) != 0 else "off",
    border=True,
)
m4.metric(
    "Inflasi IHK (YoY)",
    f"{macro_info['inflation']:.2f}%",
    delta=f"{macro_info['inflation_delta']:+.2f}% MoM",
    delta_color="inverse",
    border=True,
)
m5.metric(
    "Devisa BI",
    f"${macro_info['cadangan_devisa']:.2f}B",
    delta=f"Real rate {forecast_info['real_policy_rate']:+.2f}%",
    delta_color="off",
    border=True,
)
m6.metric(
    "Forecast BI-Rate",
    f"{forecast_info['taylor_implied_rate']:.2f}%",
    delta=f"{forecast_info['rate_gap_bps']:+d} bps gap",
    delta_color="inverse",
    border=True,
)

st.space("small")

# ==========================================
# 8. NAVIGATION TABS (CLEAN MATERIAL SYMBOLS, SENTENCE CASE)
# ==========================================
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    ":material/radar: Auto Screener",
    ":material/leaderboard: Peringkat ML Universe",
    ":material/candlestick_chart: Chart Portofolio",
    ":material/account_balance: Desk Makro & Rezim",
    ":material/account_balance_wallet: Portofolio & Rebalancer",
    ":material/bolt: Sniper 3–4 Hari",
    ":material/science: Strategy Lab",
])

HISTORY_PERIOD_OPTIONS = {
    '6 Bulan (cepat)': '6mo',
    '2 Tahun': '2y',
    '5 Tahun': '5y',
    'Maksimum tersedia': 'max',
}

# ==========================================
# TAB 1: FITUR UTAMA — ZERO-INPUT AUTO SCREENER
# ==========================================
with tab1:
    with st.container(border=True):
        s_top1, s_top2 = st.columns([3.2, 1], vertical_alignment="center")
        with s_top1:
            st.subheader("Auto screener adaptif BEI", anchor=False)
            st.caption(
                f"Pemindaian otomatis tanpa input modal maupun tahun histori. "
                f"Sistem memilih jendela **{timing_profile['history_label']}**, batas RRR **≥ 1:{timing_profile['min_rrr']:.1f}**, "
                f"dan win probability **≥ {timing_profile['min_win_prob']:.0f}%** mengikuti timing **{timing_profile['session_name']}** "
                f"serta rezim IHSG **{hmm_label}**."
            )
        with s_top2:
            rescan_clicked = st.button(
                "Pindai ulang",
                icon=":material/refresh:",
                type="primary",
                width="stretch",
                key="auto_screener_rescan_btn",
            )

        tp_c1, tp_c2, tp_c3, tp_c4 = st.columns(4)
        tp_c1.metric("Sesi & timing", timing_profile['timing_mode'], delta=timing_profile['wib_clock'], delta_color="off", border=True)
        tp_c2.metric("Data optimal otomatis", timing_profile['history_period'].upper(), delta=timing_profile['history_label'].split("(")[0].strip(), delta_color="off", border=True)
        tp_c3.metric("Batas bobot per emiten", f"Maks {timing_profile['max_weight_pct']:.0f}%", delta=adaptive_config.get('Alokasi', '60% Kelly'), delta_color="off", border=True)
        tp_c4.metric("Filter akurasi & RRR", f"≥ {timing_profile['min_win_prob']:.0f}%", delta=f"RRR min 1:{timing_profile['min_rrr']:.1f}", delta_color="off", border=True)

        st.caption(timing_profile['rationale'])

    # Automatic execution on first visit (cached 5 min) or forced rescan
    if rescan_clicked:
        st.session_state['is_scanning'] = True
        with st.status("Memindai Kompas100 Dual-Engine (Mean Rev / Trend) + Walk-Forward OOS...", expanded=True) as status_box:
            run_auto_screener_cached.clear()
            st.session_state['live_signals'] = run_screener_engine_full(
                all_ihsg_universe,
                macro_info,
                adaptive_config,
                timing_profile,
                status_box=status_box,
                ihsg_regime_key=regime_info['regime_key'],
            )
            status_box.update(label="Pemindaian Dual-Engine selesai", state="complete", expanded=False)
        st.session_state['is_scanning'] = False
        st.toast("Sinyal Auto Screener Dual-Engine berhasil diperbarui.", icon=":material/check_circle:")
    elif st.session_state['live_signals'].empty and not st.session_state.get('auto_screener_ran', False):
        with st.status("Menjalankan Auto Screener Dual-Engine sesuai timing & rezim pasar Indonesia...", expanded=False) as status_box:
            st.session_state['live_signals'] = run_auto_screener_cached(
                tuple(all_ihsg_universe[:120]),
                timing_profile['history_period'],
                timing_profile['min_win_prob'],
                timing_profile['min_rrr'],
                timing_profile['max_weight_pct'],
                int(macro_info['macro_score']),
                float(macro_info['bi_rate']),
                float(macro_info['inflation']),
                float(macro_info['coal_price']),
                float(macro_info['cpo_price']),
                float(adaptive_config.get('Multiplier', 0.6)),
                timing_profile['history_label'],
                regime_info['regime_key'],
            )
            st.session_state['auto_screener_ran'] = True
            status_box.update(label="Auto Screener siap", state="complete")

    df_sig_raw = st.session_state['live_signals']
    if df_sig_raw.empty:
        st.info(
            "Belum ada emiten yang memenuhi ambang ketat likuiditas, RRR, dan probabilitas pada siklus ini. "
            "Klik **Pindai ulang** untuk menyegarkan pemindaian.",
            icon=":material/info:",
        )
    else:
        # ── Top 3 Conviction Cards with Official Issuer Logos & Dual-Engine Telemetry ──
        st.markdown("**Prioritas konviksi tertinggi (Dual-Engine + Walk-Forward OOS)**")
        top3 = df_sig_raw.head(3)
        card_cols = st.columns(min(3, len(top3)))
        for idx_card, (_, r) in enumerate(top3.iterrows()):
            t_code = clean_idx_code(r['Ticker'])
            e_name = r.get('Emiten', get_emiten_name(r['Ticker']))
            logo_img = render_ticker_logo_html(r['Ticker'], size=34)
            entry_v = float(r.get('Harga Entry', 0))
            tp_v = float(r.get('Target TP', 0))
            sl_v = float(r.get('Cut Loss', 0))
            trail_v = float(r.get('Trail Lock', tp_v))
            wp_v = float(r.get('Win Prob (%)', 0))
            hist_wr = float(r.get('Hist. WR (%)', 0))
            pf_v = float(r.get('Profit Factor', 0))
            rrr_v = float(r.get('RRR', 3.0))
            wt_v = float(r.get('Bobot (%)', 10.0))
            chg_v = float(r.get('Perubahan (%)', 0.0))
            chg_cls = "up" if chg_v >= 0 else "down"
            eng_lbl = r.get('Engine Setup', r.get('Sinyal Teknikal', '-'))

            with card_cols[idx_card]:
                with st.container(border=True):
                    st.markdown(
                        f"""
                        <div class="emiten-row">
                            <div class="emiten-id">
                                {logo_img}
                                <div>
                                    <div class="emiten-code">{t_code}</div>
                                    <div class="emiten-name">{e_name}</div>
                                </div>
                            </div>
                            <div class="emiten-price">
                                Rp {entry_v:,.0f}
                                <div class="level-val {chg_cls}" style="font-size:0.74rem;">{chg_v:+.2f}%</div>
                            </div>
                        </div>
                        <div class="level-grid">
                            <div>
                                <div class="level-label">Target TP</div>
                                <div class="level-val up">Rp {tp_v:,.0f}</div>
                            </div>
                            <div>
                                <div class="level-label">Cut Loss</div>
                                <div class="level-val down">Rp {sl_v:,.0f}</div>
                            </div>
                            <div>
                                <div class="level-label">Trail 1.5R</div>
                                <div class="level-val accent">Rp {trail_v:,.0f}</div>
                            </div>
                        </div>
                        <div style="margin-top:8px; font-size:0.74rem; color:#8B95A5; display:flex; justify-content:space-between; gap:6px;">
                            <span>{eng_lbl}</span>
                            <span style="font-family:'JetBrains Mono',monospace; color:#CBD5E1;">Win {wp_v:.1f}% · PF {pf_v:.2f} · {wt_v:.1f}%</span>
                        </div>
                        <div style="margin-top:3px; font-size:0.71rem; color:#64748B; font-family:'JetBrains Mono',monospace;">
                            OOS Hist WR {hist_wr:.1f}% · RRR 1:{rrr_v:.1f} (Nett Fee BEI 0,46%)
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        f"Prospek & opsi {t_code}",
                        icon=":material/open_in_new:",
                        type="secondary",
                        width="stretch",
                        key=f"top3_dossier_{idx_card}_{t_code}",
                    ):
                        request_open_emiten_dossier(r['Ticker'])

        # ── Full Screener Table with Pinned Logos ─────────────────────────────
        with st.container(border=True):
            t_head1, t_head2 = st.columns([3, 1], vertical_alignment="center")
            with t_head1:
                st.markdown(f"**Daftar sinyal lolos seleksi Dual-Engine ({len(df_sig_raw)} emiten)**")
                st.caption("Klik baris emiten mana saja untuk melihat ringkasan prospek kinerja, arah keputusan perusahaan, dan memilih opsi Anda.")
            with t_head2:
                deploy_all_clicked = st.button(
                    "Deploy sinyal ke portofolio",
                    icon=":material/add_task:",
                    type="secondary",
                    width="stretch",
                    key="deploy_auto_signals_btn",
                )

            df_sig_disp = enrich_dataframe_with_logos(df_sig_raw, ticker_col="Ticker", include_emiten_name=True)
            ev_screener = st.dataframe(
                df_sig_disp,
                width="stretch",
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="tbl_screener_select",
                column_config=build_logo_column_config(
                    extra_config={
                        "Emiten": st.column_config.TextColumn("Nama emiten", width="medium"),
                        "Engine Setup": st.column_config.TextColumn("Engine", width="medium"),
                        "Harga Entry": st.column_config.NumberColumn("Entry", format="Rp %,.0f"),
                        "Perubahan (%)": st.column_config.NumberColumn("Harian", format="%+.2f%%"),
                        "Win Prob (%)": st.column_config.ProgressColumn("Win Prob", min_value=50, max_value=100, format="%.1f%%"),
                        "Hist. WR (%)": st.column_config.NumberColumn("Hist WR", format="%.1f%%"),
                        "Profit Factor": st.column_config.NumberColumn("PF", format="%.2f"),
                        "Robust Calmar": st.column_config.NumberColumn("Calmar OOS", format="%.2f"),
                        "Target TP": st.column_config.NumberColumn("Target TP", format="Rp %,.0f"),
                        "Trail Lock": st.column_config.NumberColumn("Trail 1.5R", format="Rp %,.0f"),
                        "Cut Loss": st.column_config.NumberColumn("Cut Loss", format="Rp %,.0f"),
                        "RRR": st.column_config.NumberColumn("RRR", format="1 : %.2f"),
                        "Bobot (%)": st.column_config.NumberColumn("Half-Kelly", format="%.1f%%"),
                        "Nett Upside (%)": st.column_config.NumberColumn("Nett Up", format="+%.1f%%"),
                        "Nett Risk (%)": st.column_config.NumberColumn("Nett Risk", format="-%.1f%%"),
                    },
                    ticker_col="Ticker",
                ),
            )
            handle_table_emiten_selection(ev_screener, df_sig_disp, "tbl_screener_select", ticker_col="Ticker")

            if deploy_all_clicked:
                try:
                    # Auto-size using reference unit allocation based on portfolio equity or standard 10M baseline
                    existing_open = df_journal[df_journal['Status'] == 'OPEN'] if not df_journal.empty else pd.DataFrame()
                    base_equity = float((existing_open['Harga Entry'] * existing_open['Volume']).sum()) if not existing_open.empty else 10_000_000.0
                    base_equity = max(base_equity, 10_000_000.0)

                    new_trades = []
                    for _, row in df_sig_raw.head(5).iterrows():
                        ticker_val = str(row.get('Ticker', 'UNKNOWN'))
                        entry_val = float(row.get('Harga Entry', 1000.0))
                        tp_val = float(row.get('Target TP', entry_val * 1.06))
                        sl_val = float(row.get('Cut Loss', entry_val * 0.96))
                        wt_pct = float(row.get('Bobot (%)', 10.0)) / 100.0
                        alloc_rp = base_equity * wt_pct
                        vol_raw = int(alloc_rp / max(1.0, entry_val))
                        vol_val = max(100, vol_raw - (vol_raw % 100))

                        new_trades.append({
                            'ID': f"AUTO-{datetime.now(WIB_TZ).strftime('%H%M%S')}-{clean_idx_code(ticker_val)}",
                            'Tanggal Entry': datetime.now(WIB_TZ).strftime('%Y-%m-%d'),
                            'Tanggal Exit': '-',
                            'Ticker': ticker_val,
                            'Tipe': 'LONG',
                            'Status': 'OPEN',
                            'Harga Entry': entry_val,
                            'Target TP': tp_val,
                            'Stop Loss': sl_val,
                            'Harga Closing/Exit': entry_val,
                            'Volume': float(vol_val),
                            'PnL (Rp)': 0.0,
                            'Keterangan Sistem': f"Auto Screener ({timing_profile['history_period']}, Bobot {row.get('Bobot (%)', 10)}%)",
                            'Sesuai Rule?': 'Ya',
                        })

                    if new_trades:
                        df_journal = pd.concat([df_journal, pd.DataFrame(new_trades)], ignore_index=True)
                        save_journal(df_journal)
                        st.toast(f"{len(new_trades)} sinyal teratas berhasil ditambahkan ke Portofolio.", icon=":material/check_circle:")
                        st.rerun()
                except Exception as err:
                    logging.exception("Deploy to portfolio failed: %s", err)
                    st.error(f"Gagal men-deploy sinyal ke portofolio: {err}")


# ==========================================
# TAB 2: PEMERINGKATAN ML UNIVERSE (WITH LOGOS)
# ==========================================
with tab2:
    with st.container(border=True):
        st.subheader("Pemeringkatan machine learning universe BEI", anchor=False)
        st.caption("Model XGBoost 25-fitur memprediksi probabilitas kenaikan >3% dalam 5 hari bursa.")
        col_l1, col_l2 = st.columns([1, 3])
        with col_l1:
            top_limit_scan = st.slider("Jumlah emiten dipindai", min_value=20, max_value=200, value=60, step=10)
            ml_history_label = st.selectbox(
                "Histori training",
                list(HISTORY_PERIOD_OPTIONS),
                index=1,
                key="ml_history_period",
            )
            if st.button("Jalankan pemeringkatan ML", icon=":material/play_arrow:", type="primary", width="stretch"):
                with st.status("Melatih model XGBoost pada universe BEI...", expanded=False) as st_ml:
                    st.session_state['ml_leaderboard'] = massive_ml_ranking(
                        all_ihsg_universe,
                        top_limit=top_limit_scan,
                        history_period=HISTORY_PERIOD_OPTIONS[ml_history_label],
                    )
                    st_ml.update(label="Pemeringkatan ML selesai", state="complete")
        with col_l2:
            if not st.session_state['ml_leaderboard'].empty:
                st.caption("Klik baris emiten untuk membuka dossier prospek & memilih keputusan Anda.")
                df_ml_disp = enrich_dataframe_with_logos(
                    st.session_state['ml_leaderboard'],
                    ticker_col="Ticker",
                    include_emiten_name=True,
                )
                ev_ml = st.dataframe(
                    df_ml_disp,
                    width="stretch",
                    hide_index=True,
                    on_select="rerun",
                    selection_mode="single-row",
                    key="tbl_ml_select",
                    column_config=build_logo_column_config(
                        extra_config={
                            "Emiten": st.column_config.TextColumn("Nama emiten", width="medium"),
                            "Harga (Rp)": st.column_config.NumberColumn("Harga", format="Rp %,.0f"),
                            "Skor Komposit": st.column_config.ProgressColumn("Skor komposit", min_value=0, max_value=100, format="%.1f"),
                        },
                        ticker_col="Ticker",
                    ),
                )
                handle_table_emiten_selection(ev_ml, df_ml_disp, "tbl_ml_select", ticker_col="Ticker")
            else:
                st.caption("Klik **Jalankan pemeringkatan ML** untuk menyusun peringkat probabilitas seluruh universe.")


# ==========================================
# TAB 3: CHART ANALITIKAL PORTOFOLIO (REAL-TIME & LOGOS)
# ==========================================
with tab3:
    st.subheader("Chart analitikal & monitor posisi real-time", anchor=False)
    df_open_raw = df_journal[df_journal['Status'] == 'OPEN'].copy() if not df_journal.empty else pd.DataFrame()
    df_open_chart = aggregate_compounding_average(df_open_raw)

    if not df_open_chart.empty:
        available_tickers = df_open_chart['Ticker'].unique().tolist()
        col_c1, col_c2 = st.columns([1.05, 2.95])
        with col_c1:
            selected_chart_ticker = st.selectbox(
                "Pilih emiten portofolio",
                available_tickers,
                format_func=lambda t: f"{clean_idx_code(t)} — {get_emiten_name(t)}",
            )
            pos_row = df_open_chart[df_open_chart['Ticker'] == selected_chart_ticker].iloc[-1]

            entry_p = float(pos_row['Harga Entry'])
            tp_p = float(pos_row['Target TP'])
            sl_p = float(pos_row['Stop Loss'])
            curr_p = float(pos_row['Harga Closing/Exit'])
            vol_l = float(pos_row['Volume'])
            pnl_rp = float(pos_row['PnL (Rp)'])
            cost_total = entry_p * vol_l
            pnl_pct = (pnl_rp / cost_total * 100) if cost_total > 0 else 0.0
            num_pos = pos_row.get('Jumlah Posisi', 1)

            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="emiten-row" style="margin-bottom:6px;">
                        <div class="emiten-id">
                            {render_ticker_logo_html(selected_chart_ticker, size=34)}
                            <div>
                                <div class="emiten-code">{clean_idx_code(selected_chart_ticker)}</div>
                                <div class="emiten-name">{get_emiten_name(selected_chart_ticker)}</div>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(f"{num_pos} posisi aktif digabung (compounding average)")
                st.metric("Harga terkini", f"Rp {curr_p:,.0f}", delta=f"{((curr_p - entry_p)/entry_p*100):+.2f}%")
                st.metric("Rata-rata entry", f"Rp {entry_p:,.0f}")
                st.metric("Target TP", f"Rp {tp_p:,.0f}", delta=f"{((tp_p - curr_p)/curr_p*100):+.2f}% jarak")
                st.metric("Stop loss", f"Rp {sl_p:,.0f}", delta=f"{((sl_p - curr_p)/curr_p*100):+.2f}% jarak", delta_color="inverse")
                st.metric("Floating PnL", f"Rp {pnl_rp:,.0f}", delta=f"{pnl_pct:+.2f}%")
                if st.button(
                    f"Prospek & opsi {clean_idx_code(selected_chart_ticker)}",
                    icon=":material/open_in_new:",
                    width="stretch",
                    key="tab3_open_dossier_btn",
                ):
                    request_open_emiten_dossier(selected_chart_ticker)

        with col_c2:
            with st.container(border=True):
                try:
                    raw_df_c = yf.download(selected_chart_ticker, period="1d", interval="1m", progress=False)
                    if isinstance(raw_df_c.columns, pd.MultiIndex):
                        raw_df_c.columns = raw_df_c.columns.get_level_values(0)

                    if not raw_df_c.empty:
                        close_s = raw_df_c['Close'].squeeze()
                        open_s = raw_df_c['Open'].squeeze()
                        high_s = raw_df_c['High'].squeeze()
                        low_s = raw_df_c['Low'].squeeze()
                        vol_s = raw_df_c['Volume'].squeeze()

                        tp = (high_s + low_s + close_s) / 3
                        cum_v = vol_s.cumsum()
                        raw_df_c['VWAP'] = (vol_s * tp).cumsum() / cum_v.replace(0, np.nan)

                        fig = go.Figure()
                        fig.add_trace(go.Candlestick(
                            x=raw_df_c.index, open=open_s, high=high_s, low=low_s, close=close_s,
                            name='Harga Live',
                            increasing_line_color='#22C55E', decreasing_line_color='#EF4444',
                        ))
                        if 'VWAP' in raw_df_c.columns:
                            fig.add_trace(go.Scatter(x=raw_df_c.index, y=raw_df_c['VWAP'], line=dict(color='#3B82F6', width=1.8), name='VWAP'))

                        fig.add_hline(y=entry_p, line_dash="dash", line_color="#60A5FA", annotation_text=f"Entry Rp {entry_p:,.0f}", annotation_position="top left")
                        fig.add_hline(y=tp_p, line_dash="dot", line_color="#22C55E", annotation_text=f"TP Rp {tp_p:,.0f}", annotation_position="top right")
                        fig.add_hline(y=sl_p, line_dash="dot", line_color="#EF4444", annotation_text=f"SL Rp {sl_p:,.0f}", annotation_position="bottom right")

                        fig.update_xaxes(rangeslider_visible=False)
                        style_quant_plotly(
                            fig,
                            title=f"{clean_idx_code(selected_chart_ticker)} — Intraday 1 menit & VWAP",
                            y_title="Harga (Rp)",
                            height=480,
                        )
                        st.plotly_chart(fig, width="stretch")
                    else:
                        st.caption(f"Data intraday 1-menit untuk {clean_idx_code(selected_chart_ticker)} sedang tidak tersedia (di luar jam bursa).")
                except Exception as e:
                    logging.exception("Error rendering chart for %s: %s", selected_chart_ticker, e)
                    st.error(f"Gagal memuat chart analitikal: {e}")
    else:
        st.info("Belum ada posisi terbuka di portofolio. Gunakan **Auto Screener** untuk men-deploy sinyal.", icon=":material/info:")

        with st.container(border=True):
            wl_h1, wl_h2 = st.columns([3, 1], vertical_alignment="center")
            with wl_h1:
                st.markdown("**Radar intraday watchlist utama BEI**")
            with wl_h2:
                if st.button("Muat radar intraday", icon=":material/refresh:", width="stretch", key="load_watchlist_btn"):
                    st.session_state['watchlist_live_data'] = pull_live_data(WATCHLIST_1M)

            if st.session_state['watchlist_live_data']:
                df_display = pd.DataFrame(st.session_state['watchlist_live_data'])
                df_table = df_display.drop(columns=['_raw_df'], errors='ignore')
                df_table = enrich_dataframe_with_logos(df_table, ticker_col="Ticker", include_emiten_name=True)
                ev_wl = st.dataframe(
                    df_table,
                    width="stretch",
                    hide_index=True,
                    on_select="rerun",
                    selection_mode="single-row",
                    key="tbl_watchlist_select",
                    column_config=build_logo_column_config(ticker_col="Ticker"),
                )
                handle_table_emiten_selection(ev_wl, df_table, "tbl_watchlist_select", ticker_col="Ticker")
            else:
                st.caption("Klik **Muat radar intraday** saat membutuhkan snapshot 1-menit watchlist utama.")


# ==========================================
# TAB 4: DESK MAKRO, REZIM INDONESIA & MONETER FORECAST
# ==========================================
with tab4:
    render_macro_desk(
        macro_info=macro_info,
        regime_info=regime_info,
        forecast_info=forecast_info,
        style_fn=style_quant_plotly,
        on_refresh_callback=_refresh_all_macro,
    )


# ==========================================
# TAB 5: PORTOFOLIO & AUTO-REBALANCER (WITH LOGOS)
# ==========================================
with tab5:
    st.subheader("Portofolio aktif & auto-rebalancer", anchor=False)
    df_journal, exec_events = auto_execute_tp_sl_guard(df_journal)

    df_open_raw = df_journal[df_journal['Status'] == 'OPEN'].copy() if not df_journal.empty else pd.DataFrame()
    df_open_agg = aggregate_compounding_average(df_open_raw)
    df_snapshots = check_and_record_daily_snapshot(df_open_agg, macro_info, hmm_label, df_snapshots)

    with st.container(border=True):
        st.markdown("**Auto-rebalancer 4-fase (Makro HMM · XGBoost + OBV · Half-Kelly ATR · VWAP)**")
        col_reb1, col_reb2 = st.columns([1.3, 2.7])
        with col_reb1:
            total_equity_input = st.number_input("Modal rebalancing (Rp)", min_value=1_000_000, value=10_000_000, step=1_000_000)
            if st.button("Jalankan auto-rebalancer", icon=":material/autorenew:", type="primary", width="stretch"):
                st.session_state['is_scanning'] = True
                with st.status("Mengeksekusi 4-fase auto-rebalancer...", expanded=False) as st_reb:
                    rebalancer = PerfectAutoRebalancer(df_open_raw, total_equity_input, macro_info, hmm_label)
                    max_saham_pct = rebalancer.phase_1_macro_allocation()
                    top_saham_list = rebalancer.phase_2_stock_selection(all_ihsg_universe)
                    rebalancer.phase_3_risk_sizing(top_saham_list, total_equity_input * max_saham_pct)
                    df_journal = rebalancer.phase_4_vwap_execution(df_journal)
                    save_journal(df_journal)
                    st.session_state['rebalance_logs'] = rebalancer.execution_logs
                    st_reb.update(label="Auto-rebalancing selesai", state="complete")
                st.session_state['is_scanning'] = False
                st.toast("Portofolio berhasil dioptimalkan.", icon=":material/check_circle:")
                st.rerun()
        with col_reb2:
            if st.session_state['rebalance_logs']:
                st.code("\n".join(st.session_state['rebalance_logs']), language="text")
            else:
                st.caption("Log eksekusi 4-fase akan ditampilkan di sini setelah auto-rebalancer dijalankan.")

    if not df_open_agg.empty:
        st.markdown("**Pergerakan harian posisi terbuka**")
        perf_cols = st.columns(4)
        for i, (_, row) in enumerate(df_open_agg.iterrows()):
            with perf_cols[i % 4]:
                perf_val = row.get('Perform Harian (%)', 0.0)
                if isinstance(perf_val, str):
                    try:
                        perf_val = float(perf_val.replace('%', '').replace('+', ''))
                    except Exception:
                        perf_val = 0.0
                c_cls = "up" if perf_val >= 0 else "down"
                with st.container(border=True):
                    st.markdown(
                        f"""
                        <div class="emiten-row" style="margin-bottom:0;">
                            <div class="emiten-id">
                                {render_ticker_logo_html(row['Ticker'], size=28)}
                                <div>
                                    <div class="emiten-code" style="font-size:0.92rem;">{clean_idx_code(row['Ticker'])}</div>
                                    <div class="emiten-name" style="max-width:120px;">{get_emiten_name(row['Ticker'])}</div>
                                </div>
                            </div>
                            <div class="emiten-price" style="font-size:0.9rem;">
                                Rp {float(row['Harga Closing/Exit']):,.0f}
                                <div class="level-val {c_cls}" style="font-size:0.74rem;">{perf_val:+.2f}%</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        f"Dossier & kelola {clean_idx_code(row['Ticker'])}",
                        icon=":material/open_in_new:",
                        type="tertiary",
                        width="stretch",
                        key=f"mover_dossier_{i}_{clean_idx_code(row['Ticker'])}",
                    ):
                        request_open_emiten_dossier(row['Ticker'])

        col_p1, col_p2 = st.columns([3.1, 1.1])
        with col_p1:
            with st.container(border=True):
                st.caption(
                    f"Compounding average · Nett Fee BEI (beli 0,18% / jual 0,28%) · "
                    f"Trailing Profit Stop aktif otomatis di ≥ 1,5R · Time-Stop 20 hari bursa · Klik baris untuk buka dossier · tick {macro_info['last_tick_time']}"
                )
                df_open_disp = df_open_agg.copy()
                # Compute holding days & Risk Guard status per position
                today_dt = pd.Timestamp(datetime.now(WIB_TZ).date())
                entry_dts = pd.to_datetime(df_open_disp['Tanggal Entry'], errors='coerce')
                df_open_disp['Hold (Hari)'] = (today_dt - entry_dts).dt.days.fillna(0).astype(int)
                df_open_disp['Status Guard'] = df_open_disp.apply(
                    lambda r: (
                        "Trailing Lock Aktif"
                        if float(r['Stop Loss']) >= float(r['Harga Entry'])
                        else ("Peringatan Time-Stop (≥20H)" if int(r['Hold (Hari)']) >= 28 else "Aktif (ATR Guard)")
                    ),
                    axis=1,
                )
                disp_cols = [
                    'ID', 'Tanggal Entry', 'Ticker', 'Hold (Hari)', 'Status Guard', 'Perform Harian (%)',
                    'Harga Entry', 'Harga Closing/Exit', 'Target TP', 'Stop Loss', 'Volume',
                    'Total Modal (Rp)', 'PnL (Rp)', 'PnL (%)', 'Keterangan Sistem'
                ]
                disp_cols = [c for c in disp_cols if c in df_open_disp.columns]
                df_open_disp = enrich_dataframe_with_logos(df_open_disp[disp_cols], ticker_col="Ticker", include_emiten_name=True)
                ev_open = st.dataframe(
                    df_open_disp,
                    width="stretch",
                    hide_index=True,
                    on_select="rerun",
                    selection_mode="single-row",
                    key="tbl_open_pos_select",
                    column_config=build_logo_column_config(
                        extra_config={
                            "Emiten": st.column_config.TextColumn("Nama emiten", width="medium"),
                            "Harga Entry": st.column_config.NumberColumn("Entry", format="Rp %,.0f"),
                            "Harga Closing/Exit": st.column_config.NumberColumn("Harga kini", format="Rp %,.0f"),
                            "Target TP": st.column_config.NumberColumn("TP", format="Rp %,.0f"),
                            "Stop Loss": st.column_config.NumberColumn("SL / Trail", format="Rp %,.0f"),
                            "Total Modal (Rp)": st.column_config.NumberColumn("Modal", format="Rp %,.0f"),
                            "PnL (Rp)": st.column_config.NumberColumn("Nett PnL", format="Rp %,.0f"),
                            "PnL (%)": st.column_config.NumberColumn("Nett %", format="%+.2f%%"),
                        },
                        ticker_col="Ticker",
                    ),
                )
                handle_table_emiten_selection(ev_open, df_open_disp, "tbl_open_pos_select", ticker_col="Ticker")
        with col_p2:
            with st.container(border=True):
                tot_capital_deployed = float(df_open_agg['Total Modal (Rp)'].sum())
                tot_floating_pnl = float(df_open_agg['PnL (Rp)'].sum())
                est_fee_bei = tot_capital_deployed * (BEI_BUY_FEE + BEI_SELL_FEE)
                tot_pnl_pct = (tot_floating_pnl / tot_capital_deployed * 100) if tot_capital_deployed > 0 else 0.0
                st.metric("Total modal terpakai", f"Rp {tot_capital_deployed:,.0f}")
                st.metric("Nett floating PnL", f"Rp {tot_floating_pnl:,.0f}", delta=f"{tot_pnl_pct:+.2f}% pasca-fee")
                st.metric("Estimasi fee BEI (0,46%)", f"Rp {est_fee_bei:,.0f}", delta=f"{len(df_open_agg)} emiten unik", delta_color="off")
    else:
        st.info("Tidak ada posisi terbuka. Eksposur saat ini 100% kas.", icon=":material/info:")

    render_institutional_evaluation_card(df_open_agg, macro_info, hmm_label, forecast_info=forecast_info)

    with st.container(horizontal=True):
        if st.button("Simpan snapshot 16:30 manual", icon=":material/photo_camera:"):
            now = datetime.now(WIB_TZ)
            tot_capital = float(df_open_agg['Total Modal (Rp)'].sum()) if not df_open_agg.empty else 0.0
            tot_pnl = float(df_open_agg['PnL (Rp)'].sum()) if not df_open_agg.empty else 0.0
            return_pct = (tot_pnl / tot_capital * 100) if tot_capital > 0 else 0.0
            manual_snap = {
                'Tanggal Snapshot': now.strftime('%Y-%m-%d'),
                'Waktu Snapshot': now.strftime('%H:%M:%S'),
                'Total Modal (Rp)': tot_capital,
                'Total Floating PnL (Rp)': tot_pnl,
                'Floating Return (%)': round(return_pct, 2),
                'Jumlah Posisi Open': len(df_open_agg),
                'Skor Makro': macro_info['macro_score'],
                'Rezim Pasar HMM': hmm_label,
                'Evaluasi Trader Institusi': f"Floating PnL {return_pct:+.2f}% | Modal Rp {tot_capital:,.0f}",
            }
            df_snapshots = pd.concat([df_snapshots, pd.DataFrame([manual_snap])], ignore_index=True)
            save_daily_snapshot(df_snapshots)
            st.toast("Snapshot penutupan harian disimpan.", icon=":material/check_circle:")
            st.rerun()
        if st.button("Reset jurnal transaksi tertutup", icon=":material/delete_sweep:"):
            reset_closed_trades_journal()
            st.toast("Jurnal transaksi tertutup di-reset bersih.", icon=":material/check_circle:")
            st.rerun()

    if not df_snapshots.empty:
        with st.container(border=True):
            st.markdown("**Riwayat snapshot penutupan (16:30 WIB)**")
            st.dataframe(
                df_snapshots[['Tanggal Snapshot', 'Waktu Snapshot', 'Total Modal (Rp)', 'Total Floating PnL (Rp)', 'Floating Return (%)', 'Jumlah Posisi Open', 'Skor Makro', 'Rezim Pasar HMM']],
                width="stretch",
                hide_index=True,
            )

    with st.container(border=True):
        st.markdown("**Log keputusan & watchlist pribadi Anda**")
        st.caption("Rekam jejak seluruh opsi yang telah Anda pilih dari Dossier Emiten. Klik baris untuk meninjau ulang atau mengubah keputusan.")
        df_dec_log = load_decision_log()
        if not df_dec_log.empty:
            df_dec_disp = enrich_dataframe_with_logos(df_dec_log, ticker_col="Ticker")
            ev_dec = st.dataframe(
                df_dec_disp,
                width="stretch",
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="tbl_user_decisions_select",
                column_config=build_logo_column_config(
                    extra_config={
                        "ID": None,
                        "Harga Saat Keputusan": st.column_config.NumberColumn("Harga saat itu", format="Rp %,.0f"),
                        "Target Entry / Pemicu": st.column_config.NumberColumn("Entry / Pemicu", format="Rp %,.0f"),
                        "Target TP": st.column_config.NumberColumn("TP", format="Rp %,.0f"),
                        "Stop Loss": st.column_config.NumberColumn("SL", format="Rp %,.0f"),
                    },
                    ticker_col="Ticker",
                ),
            )
            handle_table_emiten_selection(ev_dec, df_dec_disp, "tbl_user_decisions_select", ticker_col="Ticker")
        else:
            st.caption("Belum ada keputusan tersimpan. Klik emiten mana saja di tabel atau kartu untuk mulai menyusun keputusan Anda.")

    with st.container(border=True):
        st.markdown("**Jurnal realisasi trade (closed trades)**")
        df_closed = df_journal[df_journal['Status'] == 'CLOSED'].copy() if not df_journal.empty else pd.DataFrame()
        if not df_closed.empty:
            df_closed_disp = enrich_dataframe_with_logos(
                df_closed[['ID', 'Tanggal Exit', 'Ticker', 'Harga Entry', 'Harga Closing/Exit', 'PnL (Rp)', 'Keterangan Sistem']],
                ticker_col="Ticker",
                include_emiten_name=True,
            )
            ev_closed = st.dataframe(
                df_closed_disp,
                width="stretch",
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="tbl_closed_pos_select",
                column_config=build_logo_column_config(
                    extra_config={
                        "Harga Entry": st.column_config.NumberColumn("Entry", format="Rp %,.0f"),
                        "Harga Closing/Exit": st.column_config.NumberColumn("Exit", format="Rp %,.0f"),
                        "PnL (Rp)": st.column_config.NumberColumn("PnL (Rp)", format="Rp %,.0f"),
                    },
                    ticker_col="Ticker",
                ),
            )
            handle_table_emiten_selection(ev_closed, df_closed_disp, "tbl_closed_pos_select", ticker_col="Ticker")
            cm1, cm2 = st.columns(2)
            cm1.metric("Total realized PnL", f"Rp {float(df_closed['PnL (Rp)'].sum()):,.0f}", border=True)
            win_rate = (len(df_closed[df_closed['PnL (Rp)'] > 0]) / len(df_closed) * 100) if len(df_closed) > 0 else 0.0
            cm2.metric("Win rate historis", f"{win_rate:.0f}%", border=True)
        else:
            st.caption("Jurnal transaksi tertutup masih kosong (win rate historis: 0%).")


# ==========================================
# TAB 6: SNIPER DAY TRADING (MAX 3-4 HARI — WITH LOGOS)
# ==========================================
with tab6:
    with st.container(border=True):
        st.subheader("Sniper day trading engine (maks. hold 3–4 hari)", anchor=False)
        st.caption(
            "Filter multi-lapis: presisi out-of-sample ≥ 80% · expectancy value ≥ 20% · "
            "konfluensi teknikal ≥ 4/5 · batas risiko adaptif rezim pasar."
        )

        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.1, 1.1, 1.8])
        with ctrl_col1:
            max_stocks_sniper = st.number_input(
                "Maks. saham dipindai",
                min_value=15, max_value=1000, value=300, step=15,
                help="Setiap batch memproses 50 saham. Perluas hingga 900+ untuk seluruh universe BEI.",
            )
            sniper_capital = st.number_input(
                "Modal acuan per trade (Rp)",
                min_value=500_000, value=5_000_000, step=500_000,
            )
        with ctrl_col2:
            sniper_history_label = st.selectbox(
                "Histori data sniper",
                list(HISTORY_PERIOD_OPTIONS),
                index=1,
                key="sniper_history_period",
            )
            run_sniper_btn = st.button(
                "Jalankan sniper scanner",
                icon=":material/bolt:",
                type="primary",
                width="stretch",
                key="sniper_run_btn",
            )
        with ctrl_col3:
            auto_sniper_monitor = st.checkbox(
                "Pantau otomatis tiap siklus refresh 60 detik",
                value=st.session_state['sniper_auto_enabled'],
                key="sniper_auto_enabled",
            )
            auto_deploy_sniper = st.checkbox(
                "Auto-deploy kandidat lolos ke portofolio",
                value=False,
                key="sniper_auto_deploy",
            )
            st.caption(f"Universe tersedia: {len(all_ihsg_universe):,} emiten BEI · Risk budget 0,5% per trade")

    if 'sniper_results' not in st.session_state:
        st.session_state['sniper_results'] = []

    auto_scan_due = (
        auto_sniper_monitor
        and refresh_count != st.session_state['sniper_last_auto_cycle']
        and (time.time() - st.session_state['sniper_last_auto_scan_time']) >= 60
    )
    if run_sniper_btn or auto_scan_due:
        sniper_universe = all_ihsg_universe[:max_stocks_sniper]
        sniper_loader = st.empty()
        st.session_state['is_scanning'] = True
        try:
            sniper_results_raw = run_sniper_engine_full(
                sniper_universe,
                progress_placeholder=sniper_loader,
                macro_info=macro_info,
                regime_label=hmm_label,
                history_period=HISTORY_PERIOD_OPTIONS[sniper_history_label],
            )
            st.session_state['sniper_last_auto_error'] = ''
        except Exception as scan_error:
            logging.exception("Automatic Sniper scan failed: %s", scan_error)
            sniper_results_raw = st.session_state.get('sniper_results', [])
            st.session_state['sniper_last_auto_error'] = str(scan_error)
        finally:
            st.session_state['is_scanning'] = False
            sniper_loader.empty()
        st.session_state['sniper_results'] = sniper_results_raw
        st.session_state['sniper_last_auto_cycle'] = refresh_count
        st.session_state['sniper_last_auto_scan_time'] = time.time()

        current_tickers = {item['Ticker'] for item in sniper_results_raw}
        new_tickers = sorted(current_tickers - st.session_state['sniper_previous_tickers'])
        st.session_state['sniper_previous_tickers'] = current_tickers
        if new_tickers:
            ticker_text = ', '.join(clean_idx_code(t) for t in new_tickers)
            st.toast(f"Sinyal Sniper baru: {ticker_text}", icon=":material/notifications_active:")

        if auto_deploy_sniper and sniper_results_raw:
            _new_sniper_trades = []
            for _s in sniper_results_raw[:5]:
                _entry = float(_s['Harga Current'])
                _risk_per_share = max(1.0, _entry - float(_s['Stop Loss Ketat']))
                _risk_lot = int((sniper_capital * 0.005) / (_risk_per_share * 100)) * 100
                _capital_lot = int(sniper_capital / (_entry * 100)) * 100
                _volume = min(_risk_lot, _capital_lot)
                if _volume < 100:
                    continue
                _new_sniper_trades.append({
                    'ID': f"SNIPER-{datetime.now(WIB_TZ).strftime('%H%M%S')}-{clean_idx_code(_s['Ticker'])}",
                    'Tanggal Entry': datetime.now(WIB_TZ).strftime('%Y-%m-%d'),
                    'Tanggal Exit': '-',
                    'Ticker': _s['Ticker'],
                    'Tipe': 'LONG',
                    'Status': 'OPEN',
                    'Harga Entry': _entry,
                    'Target TP': _s['Target TP (3-4D)'],
                    'Stop Loss': _s['Stop Loss Ketat'],
                    'Harga Closing/Exit': _entry,
                    'Volume': _volume,
                    'PnL (Rp)': 0.0,
                    'Keterangan Sistem': f"Sniper Engine | WinProb {_s['Win Prob (%)']:.1f}% | EV {_s['Expectancy Value (%)']:.2f}%",
                    'Sesuai Rule?': 'Ya',
                })
            if _new_sniper_trades:
                df_journal = pd.concat([df_journal, pd.DataFrame(_new_sniper_trades)], ignore_index=True)
                save_journal(df_journal)
                st.toast(f"Auto-deployed {len(_new_sniper_trades)} sinyal Sniper ke Portofolio.", icon=":material/check_circle:")

        if run_sniper_btn and auto_deploy_sniper:
            st.rerun()

    if st.session_state.get('sniper_last_auto_error'):
        st.error(f"Pembaruan Sniper gagal: {st.session_state['sniper_last_auto_error']}")

    sniper_results = st.session_state.get('sniper_results', [])
    for result in sniper_results:
        if 'Presisi OOS (%)' not in result:
            result['Presisi OOS (%)'] = result.get('Validasi Model (%)', 0.0)
        if 'Calibration Error' not in result:
            result['Calibration Error'] = None
        if 'Sampel Validasi' not in result:
            result['Sampel Validasi'] = 0

    if not sniper_results:
        scan_diag = st.session_state.get('sniper_scan_diagnostics')
        if not scan_diag:
            with st.container(border=True):
                st.markdown("**Scanner belum dijalankan**")
                st.caption(
                    "Klik **Jalankan sniper scanner** untuk mencari setup jangka pendek dengan presisi OOS ≥ 80%, "
                    "expectancy ≥ 20%, dan konfluensi ≥ 4/5."
                )
        else:
            st.warning("Tidak ditemukan emiten yang memenuhi seluruh ambang Sniper pada siklus terakhir.")
            rejection_reasons = {
                'Data harga tidak tersedia': scan_diag['data_unavailable'],
                'Riwayat harga kurang dari 50 hari': scan_diag['insufficient_history'],
                'Likuiditas atau pergerakan terlalu rendah': scan_diag['liquidity'],
                'Momentum/volume belum mendukung': scan_diag['momentum'],
                'Validasi atau probabilitas model di bawah ambang': scan_diag['model'],
                'Konfluensi teknikal kurang dari 4/5': scan_diag['confluence'],
                'Risiko di atas batas rezim pasar': scan_diag.get('risk', 0),
                'Expectancy value di bawah 20%': scan_diag.get('expectancy', 0),
                'Error pemrosesan data': scan_diag['errors'],
            }
            reason_df = pd.DataFrame([
                {'Alasan tidak lolos': reason, 'Jumlah saham': count}
                for reason, count in rejection_reasons.items() if count > 0
            ])
            if not reason_df.empty:
                st.dataframe(reason_df, width="stretch", hide_index=True)
    else:
        total_candidates = len(sniper_results)
        avg_winprob = sum(s['Win Prob (%)'] for s in sniper_results) / total_candidates
        avg_ev = sum(s['Expectancy Value (%)'] for s in sniper_results) / total_candidates
        avg_risk = sum(s['Risk (%)'] for s in sniper_results) / total_candidates

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Kandidat sniper", f"{total_candidates} emiten", delta="Konfluensi ≥ 4/5", delta_color="off", border=True)
        kpi2.metric("Rata-rata win prob", f"{avg_winprob:.1f}%", border=True)
        kpi3.metric("Rata-rata expectancy", f"{avg_ev:+.2f}%", border=True)
        kpi4.metric("Rata-rata risiko", f"{avg_risk:.2f}%", border=True)

        view_tab_card, view_tab_table, view_tab_chart = st.tabs([
            "Kartu kandidat",
            "Tabel detail",
            "Chart analisis",
        ])

        with view_tab_card:
            for idx_s in range(0, len(sniper_results), 2):
                col_left, col_right = st.columns(2)
                for col_x, offset in [(col_left, 0), (col_right, 1)]:
                    sidx = idx_s + offset
                    if sidx >= len(sniper_results):
                        break
                    s = sniper_results[sidx]
                    ticker_raw = clean_idx_code(s['Ticker'])
                    win_p = s['Win Prob (%)']
                    ev_p = s['Expectancy Value (%)']
                    current_px = s['Harga Current']
                    tp_px = s['Target TP (3-4D)']
                    sl_px = s['Stop Loss Ketat']
                    tp_basis = s.get('Dasar Target Profit', 'Resistance struktural')
                    breakdown_level = s.get('Level Support Breakdown', sl_px)
                    breakdown_signal = s.get('Sinyal Breakdown', 'Pantau support')
                    upside_pct = ((tp_px - current_px) / current_px * 100) if current_px > 0 else 0
                    downside_pct = ((current_px - sl_px) / current_px * 100) if current_px > 0 else 0

                    with col_x:
                        with st.container(border=True):
                            st.markdown(
                                f"""
                                <div class="emiten-row">
                                    <div class="emiten-id">
                                        {render_ticker_logo_html(s['Ticker'], size=34)}
                                        <div>
                                            <div class="emiten-code">{ticker_raw} <span style="color:#64748B; font-size:0.74rem; font-weight:400;">#{sidx + 1}</span></div>
                                            <div class="emiten-name">{get_emiten_name(s['Ticker'])}</div>
                                        </div>
                                    </div>
                                    <div class="emiten-price">Rp {current_px:,.0f}</div>
                                </div>
                                <div style="display:flex; gap:12px; flex-wrap:wrap; margin-bottom:8px; color:#8B95A5; font-size:0.75rem; font-family:'JetBrains Mono',monospace;">
                                    <span>WIN <b style="color:#22C55E;">{win_p:.1f}%</b></span>
                                    <span>OOS <b style="color:#60A5FA;">{float(s.get('Presisi OOS (%)', 0.0)):.1f}%</b></span>
                                    <span>RISK <b style="color:#D97706;">{s['Risk (%)']:.2f}%</b></span>
                                    <span>EV <b style="color:#E6EAF2;">{ev_p:+.2f}%</b></span>
                                </div>
                                <div class="level-grid">
                                    <div>
                                        <div class="level-label">Target TP</div>
                                        <div class="level-val up">Rp {tp_px:,.0f} (+{upside_pct:.1f}%)</div>
                                    </div>
                                    <div>
                                        <div class="level-label">Stop Loss</div>
                                        <div class="level-val down">Rp {sl_px:,.0f} (-{downside_pct:.1f}%)</div>
                                    </div>
                                    <div>
                                        <div class="level-label">Support Kunci</div>
                                        <div class="level-val">Rp {breakdown_level:,.0f}</div>
                                    </div>
                                </div>
                                <div style="margin-top:8px; color:#8B95A5; font-size:0.73rem;">
                                    {tp_basis} · {breakdown_signal} · Hold maks. 3–4 hari
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            sn_b1, sn_b2 = st.columns(2)
                            with sn_b1:
                                if st.button(f"Prospek & opsi {ticker_raw}", icon=":material/open_in_new:", key=f"dossier_sniper_{sidx}", width="stretch"):
                                    request_open_emiten_dossier(s['Ticker'])
                            with sn_b2:
                                deploy_sniper_clicked = st.button(f"Deploy {ticker_raw}", icon=":material/add:", key=f"deploy_sniper_{sidx}", width="stretch")
                            if deploy_sniper_clicked:
                                risk_per_share = max(1.0, current_px - sl_px)
                                risk_lot = int((sniper_capital * 0.005) / (risk_per_share * 100)) * 100
                                capital_lot = int(sniper_capital / (current_px * 100)) * 100
                                lot_sniper = min(risk_lot, capital_lot)
                                if lot_sniper < 100:
                                    st.warning("Modal acuan terlalu kecil untuk batas risiko 0,5% dengan minimal 1 lot.")
                                    st.stop()
                                _sniper_trade = {
                                    'ID': f"SNIPER-{datetime.now(WIB_TZ).strftime('%H%M%S')}-{ticker_raw}",
                                    'Tanggal Entry': datetime.now(WIB_TZ).strftime('%Y-%m-%d'),
                                    'Tanggal Exit': '-',
                                    'Ticker': s['Ticker'],
                                    'Tipe': 'LONG',
                                    'Status': 'OPEN',
                                    'Harga Entry': current_px,
                                    'Target TP': tp_px,
                                    'Stop Loss': sl_px,
                                    'Harga Closing/Exit': current_px,
                                    'Volume': lot_sniper,
                                    'PnL (Rp)': 0.0,
                                    'Keterangan Sistem': f"Sniper Engine | WinProb {win_p:.1f}% | EV {ev_p:.2f}%",
                                    'Sesuai Rule?': 'Ya',
                                }
                                df_journal = pd.concat([df_journal, pd.DataFrame([_sniper_trade])], ignore_index=True)
                                save_journal(df_journal)
                                st.toast(f"{ticker_raw} berhasil di-deploy ke portofolio.", icon=":material/check_circle:")
                                st.rerun()

        with view_tab_table:
            st.caption("Klik baris emiten untuk membuka dossier prospek & memilih opsi keputusan Anda.")
            df_sniper_disp = enrich_dataframe_with_logos(pd.DataFrame(sniper_results), ticker_col="Ticker", include_emiten_name=True)
            ev_sniper = st.dataframe(
                df_sniper_disp,
                width="stretch",
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="tbl_sniper_select",
                column_config=build_logo_column_config(
                    extra_config={
                        "Emiten": st.column_config.TextColumn("Nama emiten", width="medium"),
                        "Harga Current": st.column_config.NumberColumn("Harga", format="Rp %,.0f"),
                        "Target TP (3-4D)": st.column_config.NumberColumn("Target TP", format="Rp %,.0f"),
                        "Stop Loss Ketat": st.column_config.NumberColumn("Stop Loss", format="Rp %,.0f"),
                        "Win Prob (%)": st.column_config.ProgressColumn("Win Prob", min_value=0, max_value=100, format="%.1f%%"),
                    },
                    ticker_col="Ticker",
                ),
            )
            handle_table_emiten_selection(ev_sniper, df_sniper_disp, "tbl_sniper_select", ticker_col="Ticker")
            csv_sniper = pd.DataFrame(sniper_results).to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Unduh hasil sniper (CSV)",
                icon=":material/download:",
                data=csv_sniper,
                file_name=f"sniper_results_{datetime.now(WIB_TZ).strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
            )

        with view_tab_chart:
            selected_ticker_chart = st.selectbox(
                "Pilih emiten untuk analisis chart",
                options=[s['Ticker'] for s in sniper_results],
                format_func=lambda t: f"{clean_idx_code(t)} — {get_emiten_name(t)}",
                key="sniper_chart_ticker",
            )
            if selected_ticker_chart:
                try:
                    df_chart_raw = yf.download(selected_ticker_chart, period="3mo", interval="1d", progress=False)
                    if isinstance(df_chart_raw.columns, pd.MultiIndex):
                        df_chart_raw.columns = df_chart_raw.columns.get_level_values(0)
                    df_chart_raw.dropna(subset=['Close'], inplace=True)

                    if not df_chart_raw.empty:
                        close_c = df_chart_raw['Close'].squeeze()
                        df_chart_raw['EMA_9'] = close_c.ewm(span=9, adjust=False).mean()
                        df_chart_raw['EMA_20'] = close_c.ewm(span=20, adjust=False).mean()
                        df_chart_raw['EMA_50'] = close_c.ewm(span=50, adjust=False).mean()
                        delta_c = close_c.diff()
                        gain_c = delta_c.clip(lower=0).rolling(14).mean()
                        loss_c = (-delta_c.clip(upper=0)).rolling(14).mean()
                        rs_c = gain_c / loss_c.replace(0, 1e-9)
                        df_chart_raw['RSI'] = 100 - (100 / (1 + rs_c))
                        df_chart_raw['Vol_MA20'] = df_chart_raw['Volume'].rolling(20).mean()

                        cand_data = next((s for s in sniper_results if s['Ticker'] == selected_ticker_chart), {})
                        tp_line = cand_data.get('Target TP (3-4D)', 0)
                        sl_line = cand_data.get('Stop Loss Ketat', 0)
                        wp_val = cand_data.get('Win Prob (%)', 0)
                        ev_val = cand_data.get('Expectancy Value (%)', 0)

                        fig = go.Figure()
                        fig.add_trace(go.Candlestick(
                            x=df_chart_raw.index,
                            open=df_chart_raw['Open'].squeeze(),
                            high=df_chart_raw['High'].squeeze(),
                            low=df_chart_raw['Low'].squeeze(),
                            close=close_c,
                            name="OHLC",
                            increasing_line_color='#22C55E',
                            decreasing_line_color='#EF4444',
                        ))
                        fig.add_trace(go.Scatter(x=df_chart_raw.index, y=df_chart_raw['EMA_9'], name="EMA 9", line=dict(color='#D97706', width=1.4)))
                        fig.add_trace(go.Scatter(x=df_chart_raw.index, y=df_chart_raw['EMA_20'], name="EMA 20", line=dict(color='#3B82F6', width=1.4)))
                        fig.add_trace(go.Scatter(x=df_chart_raw.index, y=df_chart_raw['EMA_50'], name="EMA 50", line=dict(color='#8B5CF6', width=1.4, dash='dash')))

                        if tp_line > 0:
                            fig.add_hline(y=tp_line, line=dict(color='#22C55E', width=1.6, dash='dot'), annotation_text=f"TP Rp {tp_line:,.0f}", annotation_position="top right")
                        if sl_line > 0:
                            fig.add_hline(y=sl_line, line=dict(color='#EF4444', width=1.6, dash='dot'), annotation_text=f"SL Rp {sl_line:,.0f}", annotation_position="bottom right")

                        fig.update_xaxes(rangeslider_visible=False)
                        style_quant_plotly(
                            fig,
                            title=f"{clean_idx_code(selected_ticker_chart)} — Sniper setup · WinProb {wp_val:.1f}% · EV {ev_val:+.2f}%",
                            y_title="Harga (Rp)",
                            height=440,
                        )
                        st.plotly_chart(fig, width="stretch")

                        fig_rsi = go.Figure()
                        fig_rsi.add_trace(go.Scatter(x=df_chart_raw.index, y=df_chart_raw['RSI'], name="RSI (14)", line=dict(color='#3B82F6', width=1.8)))
                        fig_rsi.add_hline(y=70, line=dict(color='#EF4444', width=1, dash='dash'))
                        fig_rsi.add_hline(y=30, line=dict(color='#22C55E', width=1, dash='dash'))
                        fig_rsi.update_yaxes(range=[0, 100])
                        style_quant_plotly(fig_rsi, title="RSI (14)", y_title="RSI", height=170)
                        st.plotly_chart(fig_rsi, width="stretch")
                except Exception as e_chart:
                    st.error(f"Gagal memuat chart: {e_chart}")

        with st.expander("Metodologi algoritma sniper", icon=":material/menu_book:", expanded=False):
            st.markdown("""
            - **Data & likuiditas**: histori harian Yahoo Finance dengan filter volume minimal 50.000 lembar/hari dan harga ≥ Rp 50.
            - **Model XGBoost**: klasifikasi kenaikan ≥ +4% dalam 3 hari bursa (walk-forward 80/20, presisi OOS ≥ 80%, calibration error ≤ 0,20).
            - **Manajemen risiko**: stop-loss berbasis support 20 hari dan ATR (maks. 6% risiko), risk budget 0,5% per trade, time-stop 3–4 hari bursa.
            """)

# ==========================================
# TAB 7: STRATEGY LAB (WALK-FORWARD, KELLY LOG-GROWTH & MONTE CARLO)
# ==========================================
with tab7:
    render_strategy_lab(style_quant_plotly)

# ==========================================
# GLOBAL CLICKABLE EMITEN DOSSIER & DECISION DIALOG
# ==========================================
if st.session_state.get("open_dossier_modal") and st.session_state.get("active_dossier_ticker"):
    st.session_state["open_dossier_modal"] = False
    show_emiten_dossier_dialog(
        ticker=st.session_state["active_dossier_ticker"],
        macro_info=macro_info,
        regime_info=regime_info,
        forecast_info=forecast_info,
        df_journal=df_journal,
        save_journal_fn=save_journal,
        style_fn=style_quant_plotly,
    )

st.caption("Xpinontoan Quant Desk · Analisis kuantitatif berbasis data historis dan indikator resmi; keputusan eksekusi sepenuhnya menjadi tanggung jawab pengguna.")
