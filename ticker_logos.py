"""
IDX Emiten Logo & Metadata Registry.

Provides verified official IDX issuer logos (via Stockbit asset CDN) with a clean
deterministic SVG monogram fallback so every ticker renders with a sharp badge in
Streamlit dataframes (st.column_config.ImageColumn) and native cards.
"""

from __future__ import annotations

import base64
import hashlib
from typing import Dict, Optional

import pandas as pd
import streamlit as st

STOCKBIT_LOGO_BASE = "https://assets.stockbit.com/logos/companies/{code}.png"

# Curated issuer directory for commonly screened IDX blue-chip & active stocks
EMITEN_NAMES: Dict[str, str] = {
    "BBCA": "Bank Central Asia Tbk",
    "BBRI": "Bank Rakyat Indonesia Tbk",
    "BMRI": "Bank Mandiri (Persero) Tbk",
    "BBNI": "Bank Negara Indonesia Tbk",
    "BRIS": "Bank Syariah Indonesia Tbk",
    "BBTN": "Bank Tabungan Negara Tbk",
    "BNGA": "Bank CIMB Niaga Tbk",
    "BDMN": "Bank Danamon Indonesia Tbk",
    "NISP": "Bank OCBC NISP Tbk",
    "ARTO": "Bank Jago Tbk",
    "TLKM": "Telkom Indonesia (Persero) Tbk",
    "ISAT": "Indosat Tbk",
    "EXCL": "XL Axiata Tbk",
    "TOWR": "Sarana Menara Nusantara Tbk",
    "TBIG": "Tower Bersama Infrastructure Tbk",
    "MTEL": "Dayamitra Telekomunikasi Tbk",
    "ASII": "Astra International Tbk",
    "UNTR": "United Tractors Tbk",
    "ADRO": "Alamtri Resources Indonesia Tbk",
    "ADMR": "Adaro Minerals Indonesia Tbk",
    "PTBA": "Bukit Asam Tbk",
    "ITMG": "Indo Tambangraya Megah Tbk",
    "INDY": "Indika Energy Tbk",
    "BUMI": "Bumi Resources Tbk",
    "HRUM": "Harum Energy Tbk",
    "BYAN": "Bayan Resources Tbk",
    "ABMM": "ABM Investama Tbk",
    "PGAS": "Perusahaan Gas Negara Tbk",
    "MEDC": "Medco Energi Internasional Tbk",
    "AKRA": "AKR Corporindo Tbk",
    "ELSA": "Elnusa Tbk",
    "BREN": "Barito Renewables Energy Tbk",
    "BRPT": "Barito Pacific Tbk",
    "TPIA": "Chandra Asri Pacific Tbk",
    "PGEO": "Pertamina Geothermal Energy Tbk",
    "AMMN": "Amman Mineral Internasional Tbk",
    "ANTM": "Aneka Tambang Tbk",
    "INCO": "Vale Indonesia Tbk",
    "MDKA": "Merdeka Copper Gold Tbk",
    "MBMA": "Merdeka Battery Materials Tbk",
    "NCKL": "Trimegah Bangun Persada Tbk",
    "TINS": "Timah Tbk",
    "CUAN": "Petrindo Jaya Kreasi Tbk",
    "AALI": "Astra Agro Lestari Tbk",
    "LSIP": "PP London Sumatra Indonesia Tbk",
    "TAPG": "Triputra Agro Persada Tbk",
    "DSNG": "Dharma Satya Nusantara Tbk",
    "STAA": "Sumber Tani Agung Resources Tbk",
    "ICBP": "Indofood CBP Sukses Makmur Tbk",
    "INDF": "Indofood Sukses Makmur Tbk",
    "MYOR": "Mayora Indah Tbk",
    "UNVR": "Unilever Indonesia Tbk",
    "KLBF": "Kalbe Farma Tbk",
    "SIDO": "Industri Jamu & Farmasi Sido Muncul Tbk",
    "AMRT": "Sumber Alfaria Trijaya Tbk",
    "MAPI": "Mitra Adiperkasa Tbk",
    "ACES": "Aspirasi Hidup Indonesia Tbk",
    "CPIN": "Charoen Pokphand Indonesia Tbk",
    "JPFA": "Japfa Comfeed Indonesia Tbk",
    "GGRM": "Gudang Garam Tbk",
    "HMSP": "HM Sampoerna Tbk",
    "SMRA": "Summarecon Agung Tbk",
    "CTRA": "Ciputra Development Tbk",
    "BSDE": "Bumi Serpong Damai Tbk",
    "PWON": "Pakuwon Jati Tbk",
    "PANI": "Pantai Indah Kapuk Dua Tbk",
    "SMGR": "Semen Indonesia (Persero) Tbk",
    "INTP": "Indocement Tunggal Prakarsa Tbk",
    "JSMR": "Jasa Marga (Persero) Tbk",
    "INKP": "Indah Kiat Pulp & Paper Tbk",
    "TKIM": "Pabrik Kertas Tjiwi Kimia Tbk",
    "GOTO": "GoTo Gojek Tokopedia Tbk",
    "BUKA": "Bukalapak.com Tbk",
    "EMTK": "Elang Mahkota Teknologi Tbk",
    "SCMA": "Surya Citra Media Tbk",
    "AKPI": "Argha Karya Prima Industry Tbk",
    "HEAL": "Medikaloka Hermina Tbk",
    "MIKA": "Mitra Keluarga Karyasehat Tbk",
    "SILO": "Siloam International Hospitals Tbk",
    "ESSA": "ESSA Industries Indonesia Tbk",
    "SRTG": "Saratoga Investama Sedaya Tbk",
    "AVIA": "Avia Avian Tbk",
    "AUTO": "Astra Otoparts Tbk",
    "MIDI": "Midi Utama Indonesia Tbk",
}

# Restrained institutional palette for SVG fallback badges
_FALLBACK_PALETTE = [
    ("#1E3A5F", "#93C5FD"),
    ("#1F3A3D", "#5EEAD4"),
    ("#2E2A4A", "#C4B5FD"),
    ("#3D2B1F", "#FCD34D"),
    ("#2B3440", "#CBD5E1"),
    ("#1E3A2F", "#86EFAC"),
]


def clean_idx_code(ticker: str) -> str:
    """Strip .JK suffix and normalize to uppercase 4-char IDX ticker code."""
    if not ticker:
        return ""
    return str(ticker).strip().upper().replace(".JK", "").split()[0]


def get_emiten_name(ticker: str) -> str:
    """Return human-readable company name if known, otherwise formatted IDX code."""
    code = clean_idx_code(ticker)
    return EMITEN_NAMES.get(code, f"Emiten {code} (BEI)")


def make_monogram_svg_uri(ticker: str) -> str:
    """Generate a crisp dark-surface SVG monogram data URI for fallback display."""
    code = clean_idx_code(ticker) or "IDX"
    digest = int(hashlib.md5(code.encode("utf-8")).hexdigest()[:8], 16)
    bg, fg = _FALLBACK_PALETTE[digest % len(_FALLBACK_PALETTE)]
    label = code[:4]
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 48 48">'
        f'<rect width="48" height="48" rx="10" fill="{bg}" stroke="#2A3446" stroke-width="1.5"/>'
        f'<text x="50%" y="54%" dominant-baseline="middle" text-anchor="middle" '
        f'font-family="IBM Plex Sans, Inter, sans-serif" font-size="13" font-weight="700" '
        f'letter-spacing="0.03em" fill="{fg}">{label}</text>'
        f"</svg>"
    )
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def get_ticker_logo_url(ticker: str) -> str:
    """Return the official IDX issuer logo URL from Stockbit CDN (or SVG fallback if invalid)."""
    code = clean_idx_code(ticker)
    if not code or len(code) < 2 or not code.isalnum():
        return make_monogram_svg_uri(code)
    return STOCKBIT_LOGO_BASE.format(code=code)


def render_ticker_logo_html(ticker: str, size: int = 26) -> str:
    """Render an inline HTML <img> with automatic SVG monogram onerror fallback."""
    code = clean_idx_code(ticker)
    url = get_ticker_logo_url(code)
    fallback = make_monogram_svg_uri(code)
    return (
        f'<img src="{url}" alt="{code}" width="{size}" height="{size}" '
        f'onerror="this.onerror=null;this.src=\'{fallback}\';" '
        f'style="width:{size}px;height:{size}px;border-radius:6px;object-fit:contain;'
        f'background:#FFFFFF;padding:2px;border:1px solid #2A3446;vertical-align:middle;flex-shrink:0;" />'
    )


def enrich_dataframe_with_logos(
    df: pd.DataFrame,
    ticker_col: str = "Ticker",
    include_emiten_name: bool = False,
) -> pd.DataFrame:
    """Insert a pinned 'Logo' image URL column immediately before the ticker column."""
    if df is None or df.empty or ticker_col not in df.columns:
        return df

    out = df.copy()
    logos = out[ticker_col].astype(str).apply(get_ticker_logo_url)

    if "Logo" in out.columns:
        out = out.drop(columns=["Logo"])

    insert_pos = list(out.columns).index(ticker_col)
    out.insert(insert_pos, "Logo", logos)

    if include_emiten_name and "Nama Emiten" not in out.columns and "Emiten" not in out.columns:
        names = out[ticker_col].astype(str).apply(get_emiten_name)
        out.insert(insert_pos + 2, "Emiten", names)

    return out


def build_logo_column_config(
    extra_config: Optional[Dict[str, object]] = None,
    ticker_col: str = "Ticker",
) -> Dict[str, object]:
    """Return Streamlit column_config dict with Logo ImageColumn + pinned Ticker."""
    cfg: Dict[str, object] = {
        "Logo": st.column_config.ImageColumn("Logo", width="small"),
        ticker_col: st.column_config.TextColumn("Kode", width="small", pinned=True),
    }
    if extra_config:
        cfg.update(extra_config)
    return cfg
