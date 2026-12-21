"""
Aplikasi Web Rekomendasi Sepeda Motor Baru Resmi Wilayah Banten
Metode AI: Fuzzy Logic (Dynamic Weighting) + Case-Based Reasoning (CBR)

Jalankan dengan:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
import streamlit as st

from src.cbr_engine import recommend_motors
from src.evaluate import run_evaluation
from src.preprocessing import (
    DEALER_CSV,
    MOTOR_CSV,
    SKENARIO_CSV,
    filter_dealers,
    filter_motors,
    format_rupiah,
    get_dataset_summary,
    load_dealers,
    load_motors,
    load_scenarios,
    save_retained_case,
    simulate_installment,
)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"

# ==============================================================================
# KONFIGURASI HALAMAN & GAYA MODERN (LIGHT THEME + LAYOUT BERBEDA PER LAYAR)
# ==============================================================================
st.set_page_config(
    page_title="MotoMatch • AI Rekomendasi Motor",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
    }
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    header[data-testid="stHeader"] {
        background: transparent !important;
    }
    section[data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.88);
        backdrop-filter: blur(8px);
        border-right: 2px solid #e2e8f0;
        box-shadow: 4px 0 18px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.90);
        backdrop-filter: blur(6px);
        border: 1px solid #cbd5e1 !important;
        border-radius: 16px !important;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.06);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(110deg, #1d4ed8 0%, #2563eb 65%, #0ea5e9 100%);
        border: none;
        border-radius: 10px;
        font-weight: 700;
        letter-spacing: 0.01em;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.35);
    }

    /* ---------------- HERO KONSISTEN + TOMBOL LOGO KLIK ---------------- */
    .st-key-hero_bar {
        position: relative;
        border-radius: 18px;
        padding: 1.05rem 1.5rem;
        margin-bottom: 1.05rem;
        overflow: hidden;
        color: #ffffff;
        background: linear-gradient(120deg, #0f172a 0%, #1e293b 65%, #1d4ed8 100%);
        border: 1px solid #334155;
        border-left: 6px solid #38bdf8;
        box-shadow: 0 10px 26px rgba(15, 23, 42, 0.16);
    }
    .st-key-hero_bar [data-testid="stButton"] button {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0.1rem 0.25rem 0.1rem 0 !important;
        color: #ffffff !important;
        text-align: left !important;
        justify-content: flex-start !important;
        min-height: auto !important;
        transition: opacity 0.15s ease, transform 0.15s ease !important;
    }
    .st-key-hero_bar [data-testid="stButton"] button p {
        color: #ffffff !important;
        font-size: 1.95rem !important;
        font-weight: 900 !important;
        font-style: italic !important;
        letter-spacing: 0.01em !important;
        line-height: 1.15 !important;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.35) !important;
        margin: 0 !important;
    }
    .st-key-hero_bar [data-testid="stButton"] button:hover {
        opacity: 0.88 !important;
        transform: translateX(2px) !important;
        background: transparent !important;
    }
    .st-key-hero_bar [data-testid="stButton"] button:focus {
        box-shadow: none !important;
        outline: none !important;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.22);
        color: #e0f2fe;
        border: 1px solid rgba(56, 189, 248, 0.45);
        border-radius: 4px;
        padding: 0.16rem 0.72rem;
        font-size: 0.69rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        margin-bottom: 0.15rem;
        transform: skewX(-10deg);
    }
    .hero-badge span {
        display: inline-block;
        transform: skewX(10deg);
    }
    .hero-chips-wrap {
        display: flex;
        justify-content: flex-end;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
        height: 100%;
        padding-top: 0.5rem;
    }
    .hero-chip {
        background: rgba(15, 23, 42, 0.62);
        color: #f8fafc;
        border: 1px solid rgba(255, 255, 255, 0.28);
        backdrop-filter: blur(4px);
        border-radius: 999px;
        padding: 0.3rem 0.82rem;
        font-size: 0.78rem;
        font-weight: 700;
    }

    /* ---------------- STEPPER SPORTY ---------------- */
    .stepper-wrap {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
        margin-bottom: 1.1rem;
    }
    .step-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 0.42rem 1.1rem;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 800;
        transform: skewX(-10deg);
    }
    .step-pill span {
        transform: skewX(10deg);
    }
    .step-active {
        background: linear-gradient(110deg, #1d4ed8 0%, #ef4444 100%);
        color: #ffffff;
        box-shadow: 0 4px 12px rgba(29, 78, 216, 0.28);
    }
    .step-done {
        background: #ffffff;
        color: #1d4ed8;
        border: 1.5px solid #2563eb;
    }
    .step-idle {
        background: rgba(255, 255, 255, 0.88);
        color: #64748b;
        border: 1px solid #cbd5e1;
    }

    /* ---------------- KARTU KPI LAYAR 1 ---------------- */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #2563eb;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.85rem;
    }
    .kpi-card-green {
        border-top-color: #059669;
    }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.7rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.1;
    }

    /* ---------------- KARTU KATEGORI BERGAMBAR (LAYAR 2) ---------------- */
    .cat-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        overflow: hidden;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
        margin-bottom: 0.5rem;
    }
    .cat-img-wrap {
        position: relative;
        width: 100%;
        aspect-ratio: 16 / 9;
        background: #f1f5f9;
        overflow: hidden;
    }
    .cat-img-wrap img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
    }
    .cat-badge-overlay {
        position: absolute;
        top: 12px;
        left: 12px;
        padding: 0.28rem 0.78rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        color: #ffffff;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.18);
    }
    .cat-count-overlay {
        position: absolute;
        bottom: 12px;
        right: 12px;
        padding: 0.24rem 0.7rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        background: rgba(15, 23, 42, 0.80);
        color: #ffffff;
        backdrop-filter: blur(4px);
    }
    .cat-body {
        padding: 1rem 1.15rem 0.9rem 1.15rem;
    }
    .cat-title {
        font-size: 1.2rem;
        font-weight: 800;
        color: #0f172a;
        margin: 0 0 0.3rem 0;
    }
    .cat-desc {
        font-size: 0.89rem;
        color: #475569;
        margin: 0;
        min-height: 2.55rem;
        line-height: 1.45;
    }

    /* ---------------- KARTU REKOMENDASI (LAYAR 3) ---------------- */
    .motor-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #cbd5e1;
        border-radius: 16px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
    }
    .motor-card-top {
        border: 1.5px solid #93c5fd;
        border-left: 6px solid #2563eb;
        background: linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);
        box-shadow: 0 6px 18px rgba(37, 99, 235, 0.10);
    }
    .motor-flex {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 14px;
        flex-wrap: wrap;
    }
    .motor-left {
        display: flex;
        align-items: center;
        gap: 14px;
        flex: 1;
        min-width: 240px;
    }
    .motor-thumb {
        width: 108px;
        height: 62px;
        border-radius: 10px;
        object-fit: cover;
        border: 1px solid #e2e8f0;
        flex-shrink: 0;
        background: #f1f5f9;
    }
    .motor-name {
        font-size: 1.22rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0.25rem;
    }
    .tag {
        display: inline-block;
        padding: 0.16rem 0.62rem;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 600;
        margin-right: 0.32rem;
        margin-top: 0.22rem;
        background: #f1f5f9;
        color: #334155;
        border: 1px solid #e2e8f0;
    }
    .tag-ok { background: #dcfce7; color: #166534; border-color: #86efac; }
    .tag-warn { background: #fef9c3; color: #854d0e; border-color: #fde047; }
    .tag-info { background: #dbeafe; color: #1e40af; border-color: #93c5fd; }

    .score-box {
        text-align: right;
        min-width: 120px;
    }
    .score-big {
        font-size: 1.75rem;
        font-weight: 800;
        color: #2563eb;
        line-height: 1.05;
    }
    .score-caption {
        font-size: 0.74rem;
        color: #64748b;
        margin-bottom: 0.32rem;
    }
    .score-track {
        width: 112px;
        height: 6px;
        background: #e2e8f0;
        border-radius: 999px;
        margin-left: auto;
        overflow: hidden;
    }
    .score-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #3b82f6 0%, #2563eb 100%);
    }
    .reason-box {
        background: #f1f5f9;
        border-left: 3px solid #2563eb;
        border-radius: 0 10px 10px 0;
        padding: 0.55rem 0.85rem;
        font-size: 0.88rem;
        color: #334155;
        margin: 0.35rem 0 0.55rem 0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Metadata visual tiap kategori (gambar unik untuk tiap kartu!)
CATEGORY_META = {
    "Harian": {
        "title": "Harian & Irit",
        "icon": "🛵",
        "badge": "Hemat & Praktis",
        "color": "#059669",
        "image": "cat_harian.jpg",
        "desc": "Matic & bebek nyaman untuk kerja/kuliah harian, hemat bensin, perawatan mudah.",
    },
    "Sport-Trail": {
        "title": "Sport & Trail",
        "icon": "🏁",
        "badge": "Bertenaga & Tangguh",
        "color": "#ea580c",
        "image": "cat_sport_trail.jpg",
        "desc": "Motor bertenaga, sporty, atau tangguh untuk jalanan menanjak dan berbatu.",
    },
    "Retro-Custom": {
        "title": "Retro / Siap Custom",
        "icon": "✨",
        "badge": "Gaya Klasik",
        "color": "#7c3aed",
        "image": "cat_retro_custom.jpg",
        "desc": "Desain klasik pabrikan bergaya retro, cafe racer/tracker ringan, & skuter Eropa.",
    },
    "Semua": {
        "title": "Tampilkan Semua",
        "icon": "🌟",
        "badge": "Semua Gaya",
        "color": "#2563eb",
        "image": "cat_semua.jpg",
        "desc": "Bandingkan seluruh kategori sekaligus dan temukan pilihan paling cocok.",
    },
}


# ==============================================================================
# HELPER GAMBAR, DATA LOADING & STATE
# ==============================================================================
@st.cache_data
def load_image_data_uri(filename: str) -> str:
    """Membaca file gambar di folder assets/ (atau root proyek sebagai fallback) menjadi base64."""
    for candidate in (ASSETS_DIR / filename, BASE_DIR / filename):
        if candidate.exists():
            mime = "image/png" if candidate.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(candidate.read_bytes()).decode("ascii")
            return f"data:{mime};base64,{b64}"
    return ""


# Asset gambar (opsional, tetap punya background CSS sporty keren walau file belum ter-upload)
_BG_SPORTY_URI = load_image_data_uri("bg_sporty.jpg")
_HERO_SPORTY_URI = load_image_data_uri("hero_sporty.jpg")

if _HERO_SPORTY_URI:
    st.markdown(
        f"""
        <style>
        .st-key-hero_bar {{
            background-image: linear-gradient(100deg, rgba(15,23,42,0.92) 0%, rgba(15,23,42,0.68) 60%, rgba(37,99,235,0.34) 100%), url("{_HERO_SPORTY_URI}") !important;
            background-size: cover !important;
            background-position: center right !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_screen_background(step: int) -> None:
    """Menerapkan background sporty yang BERBEDA pada tiap layar (tetap terlihat walau tanpa file gambar)."""
    # Pola garis balap diagonal & grid halus bawaan CSS (selalu jalan 100% tanpa dependensi file)
    if step == 1:
        tint_a = "rgba(37, 99, 235, 0.10)"
        tint_b = "rgba(14, 165, 233, 0.08)"
        stripe_a = "rgba(37, 99, 235, 0.07)"
        stripe_b = "rgba(239, 68, 68, 0.05)"
        base_grad = "linear-gradient(135deg, #f8fbff 0%, #eef5ff 50%, #f1f5f9 100%)"
    elif step == 2:
        tint_a = "rgba(234, 88, 12, 0.10)"
        tint_b = "rgba(124, 58, 237, 0.09)"
        stripe_a = "rgba(234, 88, 12, 0.07)"
        stripe_b = "rgba(15, 23, 42, 0.04)"
        base_grad = "linear-gradient(135deg, #fffaf5 0%, #f5f3ff 52%, #f8fafc 100%)"
    else:
        tint_a = "rgba(220, 38, 38, 0.09)"
        tint_b = "rgba(37, 99, 235, 0.11)"
        stripe_a = "rgba(15, 23, 42, 0.05)"
        stripe_b = "rgba(220, 38, 38, 0.06)"
        base_grad = "linear-gradient(135deg, #f1f5f9 0%, #eef2ff 50%, #fef2f2 100%)"

    layers = [
        f"radial-gradient(circle at 92% 10%, {tint_a} 0%, transparent 42%)",
        f"radial-gradient(circle at 8% 88%, {tint_b} 0%, transparent 44%)",
        f"repeating-linear-gradient(-45deg, {stripe_a} 0px, {stripe_a} 2px, transparent 2px, transparent 28px)",
        f"repeating-linear-gradient(-45deg, transparent 0px, transparent 140px, {stripe_b} 140px, {stripe_b} 152px)",
    ]
    if _BG_SPORTY_URI:
        layers.append(f"linear-gradient(rgba(255,255,255,0.22), rgba(255,255,255,0.22))")
        layers.append(f'url("{_BG_SPORTY_URI}")')
    else:
        layers.append(base_grad)

    bg_value = ", ".join(layers)
    bg_size = "auto, auto, auto, auto, auto, cover" if _BG_SPORTY_URI else "auto"
    st.markdown(
        f"""
        <style>
        html, body, .stApp {{
            background-image: {bg_value} !important;
            background-size: {bg_size} !important;
            background-position: center !important;
            background-attachment: fixed !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def get_cached_data():
    return load_motors(), load_dealers(), load_scenarios(), get_dataset_summary()


MOTORS, DEALERS, SCENARIOS, SUMMARY = get_cached_data()

DEFAULT_STATE = {
    "step": 1,
    "budget": 26_000_000,
    "kategori": "Semua",
    "jarak_km": 25,
    "prioritas": "Irit BBM",
    "brand": "Semua",
    "kota_banten": "Kota Serang",
    "top_n": 5,
    "dp_persen": 20,
    "tenor_bulan": 23,
    "bunga_tahunan": 14.0,
    "open_cicilan": "",
}
for k, v in DEFAULT_STATE.items():
    if k not in st.session_state:
        st.session_state[k] = v


def parse_rupiah_input(raw: str, fallback: int = 20_000_000) -> tuple[int, bool]:
    """Mengubah input teks harga seperti '20.000.000' atau '20000000' menjadi angka integer."""
    digits = re.sub(r"[^\d]", "", raw or "")
    if not digits:
        return fallback, False
    return int(digits), True


def render_stepper(current_step: int) -> None:
    labels = [
        (1, "1. Filter Budget"),
        (2, "2. Pilih Kategori Gaya"),
        (3, "3. Rekomendasi"),
    ]
    pills = []
    for num, label in labels:
        if num < current_step:
            cls = "step-pill step-done"
            prefix = "✓ "
        elif num == current_step:
            cls = "step-pill step-active"
            prefix = ""
        else:
            cls = "step-pill step-idle"
            prefix = ""
        pills.append(f'<span class="{cls}"><span>{prefix}{label}</span></span>')
    st.html(f'<div class="stepper-wrap">{"".join(pills)}</div>')


def render_hero(step: int) -> None:
    """Hero bar konsisten dengan logo MotoMatch yang bisa diklik untuk langsung kembali ke Layar 1 tanpa refresh."""
    with st.container(key="hero_bar"):
        left, right = st.columns([1.4, 1.6], vertical_alignment="center")
        with left:
            st.html('<div class="hero-badge"><span>UAS KECERDASAN ARTIFISIAL 2026 • FUZZY LOGIC + CBR</span></div>')
            if st.button(
                "🏍️ MotoMatch",
                key="motomatch_logo_home",
                help="Klik untuk kembali ke halaman utama",
            ):
                st.session_state.step = 1
                st.session_state.open_cicilan = ""
                st.rerun()
        with right:
            if step == 2:
                st.html(
                    f'<div class="hero-chips-wrap">'
                    f'<span class="hero-chip">💰 Budget: {format_rupiah(st.session_state.budget)}</span>'
                    f'</div>'
                )
            elif step == 3:
                kat_label = CATEGORY_META.get(st.session_state.kategori, CATEGORY_META["Semua"])["title"]
                st.html(
                    f'<div class="hero-chips-wrap">'
                    f'<span class="hero-chip">💰 {format_rupiah(st.session_state.budget)}</span>'
                    f'<span class="hero-chip">🎨 {kat_label}</span>'
                    f'<span class="hero-chip">📍 {st.session_state.kota_banten}</span>'
                    f'</div>'
                )


def render_category_card_html(cat_key: str, count_in: int, count_total: int) -> str:
    meta = CATEGORY_META[cat_key]
    uri = load_image_data_uri(meta["image"])
    if uri:
        media_html = f'<img src="{uri}" alt="{meta["title"]}"/>'
    else:
        media_html = (
            f'<div style="width:100%; height:100%; display:flex; align-items:center; '
            f'justify-content:center; font-size:3rem; '
            f'background: repeating-linear-gradient(-45deg, {meta["color"]}18, {meta["color"]}18 14px, {meta["color"]}08 14px, {meta["color"]}08 28px);">'
            f'{meta["icon"]}</div>'
        )
    return (
        f'<div class="cat-card" style="border-top: 4px solid {meta["color"]};">'
        f'<div class="cat-img-wrap">'
        f'{media_html}'
        f'<span class="cat-badge-overlay" style="background:{meta["color"]};">{meta["badge"]}</span>'
        f'<span class="cat-count-overlay">{count_in} masuk budget • {count_total} total</span>'
        f'</div>'
        f'<div class="cat-body">'
        f'<div class="cat-title">{meta["icon"]} {meta["title"]}</div>'
        f'<p class="cat-desc">{meta["desc"]}</p>'
        f'</div>'
        f'</div>'
    )


# ==============================================================================
# SIDEBAR NAVIGASI
# ==============================================================================
with st.sidebar:
    st.markdown("## 🧭 Menu Navigasi")
    page = st.radio(
        "Pilih halaman:",
        [
            "🔍 Cari Rekomendasi",
            "🏪 Direktori Dealer Banten",
            "📊 Evaluasi Model (Tugas 04)",
            "📂 Dataset & Responsible AI",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("### Ringkasan Data")
    st.metric("Motor Baru Resmi", f"{SUMMARY['total_motor']} unit")
    st.metric("Dealer Resmi Banten", f"{SUMMARY['total_dealer']} lokasi")
    st.metric("Skenario Uji AI", f"{SUMMARY['total_skenario']} kasus")
    st.divider()
    if page == "🔍 Cari Rekomendasi":
        st.caption(f"Langkah aktif: **{st.session_state.step} / 3**")
        if st.button("🔄 Mulai Ulang Pencarian", width="stretch"):
            for k in ("step", "budget", "kategori", "jarak_km", "prioritas", "brand", "open_cicilan"):
                st.session_state[k] = DEFAULT_STATE[k]
            st.rerun()


# ==============================================================================
# HALAMAN 1: ALUR 3 LANGKAH REKOMENDASI (TAMPILAN BERBEDA PER LAYAR)
# ==============================================================================
if page == "🔍 Cari Rekomendasi":
    apply_screen_background(st.session_state.step)
    render_hero(st.session_state.step)
    render_stepper(st.session_state.step)

    # ------------------------------------------------------------------
    # LAYAR 1: FILTER BUDGET AWAL
    # ------------------------------------------------------------------
    if st.session_state.step == 1:
        with st.container(border=True):
            col_budget, col_domisili = st.columns([1.2, 1])
            with col_budget:
                default_text = f"{int(st.session_state.budget):,}".replace(",", ".")
                raw_budget = st.text_input(
                    "Masukkan Budget",
                    value=default_text,
                    placeholder="Contoh: 20.000.000",
                    help="Boleh pakai titik pemisah ribuan (20.000.000) atau angka langsung (20000000).",
                )
                budget_input, is_valid_budget = parse_rupiah_input(raw_budget, int(st.session_state.budget))
                if is_valid_budget:
                    st.session_state.budget = budget_input
                else:
                    st.error("Masukkan angka harga yang valid, contoh: `20.000.000`.")

            with col_domisili:
                kota_list = sorted({d["kota"] for d in DEALERS})
                st.session_state.kota_banten = st.selectbox(
                    "Domisili kamu di Banten (untuk dealer terdekat)",
                    kota_list,
                    index=kota_list.index(st.session_state.kota_banten)
                    if st.session_state.kota_banten in kota_list
                    else 0,
                )

        in_budget = filter_motors(MOTORS, budget_max=budget_input, hard_budget_filter=True)
        brands_avail = sorted({m["brand"] for m in in_budget})

        st.write("")
        k1, k2 = st.columns(2)
        with k1:
            st.html(
                f'<div class="kpi-card">'
                f'<div class="kpi-label">Motor Masuk Budget</div>'
                f'<div class="kpi-value">{len(in_budget)} unit</div>'
                f'</div>'
            )
        with k2:
            st.html(
                f'<div class="kpi-card kpi-card-green">'
                f'<div class="kpi-label">Brand Tersedia</div>'
                f'<div class="kpi-value">{len(brands_avail)} / 5</div>'
                f'</div>'
            )

        if in_budget:
            with st.container(border=True):
                st.markdown("#### Pratinjau Motor Masuk Budget")
                df_prev = pd.DataFrame(
                    [
                        {
                            "Nama Motor": m["nama_motor"],
                            "Brand": m["brand"],
                            "Kategori": m["kategori"],
                            "Tipe": m["tipe"],
                            "Harga OTR": format_rupiah(m["harga_otr"]),
                            "BBM (km/L)": m["konsumsi_bbm"],
                            "CC": int(m["cc"]),
                        }
                        for m in sorted(in_budget, key=lambda x: x["harga_otr"])
                    ]
                )
                st.dataframe(df_prev, width="stretch", hide_index=True, height=300)
        else:
            st.warning("Belum ada motor di bawah budget ini. Masukkan minimal Rp 18.282.000.")

        st.write("")
        btn_col, _ = st.columns([1.2, 2])
        with btn_col:
            if st.button(
                "➡️ Lanjut Pilih Kategori Gaya",
                type="primary",
                width="stretch",
                disabled=len(in_budget) == 0 or not is_valid_budget,
            ):
                st.session_state.step = 2
                st.rerun()

    # ------------------------------------------------------------------
    # LAYAR 2: PILIH KATEGORI GAYA (KARTU VISUAL GAMBAR BERBEDA TIAP KATEGORI)
    # ------------------------------------------------------------------
    elif st.session_state.step == 2:
        budget_now = st.session_state.budget
        cat_keys = ["Harian", "Sport-Trail", "Retro-Custom", "Semua"]

        for row_start in (0, 2):
            cols = st.columns(2, gap="large")
            for offset, cat_key in enumerate(cat_keys[row_start : row_start + 2]):
                meta = CATEGORY_META[cat_key]
                count_in = len(
                    filter_motors(MOTORS, kategori=cat_key, budget_max=budget_now, hard_budget_filter=True)
                )
                count_total = len(filter_motors(MOTORS, kategori=cat_key))
                with cols[offset]:
                    st.html(render_category_card_html(cat_key, count_in, count_total))
                    if st.button(
                        f"Pilih {meta['title']} →",
                        key=f"cat_{cat_key}",
                        type="primary",
                        width="stretch",
                    ):
                        st.session_state.kategori = cat_key
                        st.session_state.open_cicilan = ""
                        st.session_state.step = 3
                        st.rerun()
            st.write("")

        if st.button("← Kembali Ubah Budget"):
            st.session_state.step = 1
            st.rerun()

    # ------------------------------------------------------------------
    # LAYAR 3: REKOMENDASI (KARTU MODERN + THUMBNAIL SESUAI KATEGORI)
    # ------------------------------------------------------------------
    else:
        _, top_nav_r = st.columns([3, 1])
        with top_nav_r:
            c_back1, c_back2 = st.columns(2)
            if c_back1.button("← Kategori", width="stretch"):
                st.session_state.step = 2
                st.rerun()
            if c_back2.button("← Budget", width="stretch"):
                st.session_state.step = 1
                st.rerun()

        # Panel Kontrol Filter
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                raw_b3 = st.text_input(
                    "Budget Maksimal (Rp)",
                    value=f"{int(st.session_state.budget):,}".replace(",", "."),
                    placeholder="Contoh: 20.000.000",
                    key="budget_step3_text",
                )
                parsed_b3, ok_b3 = parse_rupiah_input(raw_b3, int(st.session_state.budget))
                if ok_b3 and parsed_b3 >= 1_000_000:
                    st.session_state.budget = parsed_b3
                elif not ok_b3:
                    st.caption("⚠️ Gunakan angka, mis. `20.000.000`.")
            with c2:
                st.session_state.jarak_km = st.slider(
                    "Jarak Kerja PP (km/hari)",
                    min_value=5,
                    max_value=70,
                    value=int(st.session_state.jarak_km),
                )
            with c3:
                prio_opts = ["Irit BBM", "Nyaman Jarak Jauh", "Performa", "Seimbang"]
                st.session_state.prioritas = st.selectbox(
                    "Prioritas Utama",
                    prio_opts,
                    index=prio_opts.index(st.session_state.prioritas),
                )
            with c4:
                brand_opts = ["Semua"] + sorted({m["brand"] for m in MOTORS})
                st.session_state.brand = st.selectbox(
                    "Filter Brand",
                    brand_opts,
                    index=brand_opts.index(st.session_state.brand),
                )

            c5, c6 = st.columns(2)
            with c5:
                kota_opts = ["Semua"] + sorted({d["kota"] for d in DEALERS})
                st.session_state.kota_banten = st.selectbox(
                    "Kota/Kab. Dealer Banten",
                    kota_opts,
                    index=kota_opts.index(st.session_state.kota_banten)
                    if st.session_state.kota_banten in kota_opts
                    else 0,
                )
            with c6:
                st.session_state.top_n = st.selectbox(
                    "Jumlah Rekomendasi",
                    [3, 5, 8],
                    index=[3, 5, 8].index(st.session_state.top_n),
                )

        # Jalankan Mesin AI (Fuzzy Logic + CBR)
        ai_res = recommend_motors(
            motors=MOTORS,
            budget_max=float(st.session_state.budget),
            jarak_km_hari=float(st.session_state.jarak_km),
            prioritas=st.session_state.prioritas,
            kategori=st.session_state.kategori,
            brand=st.session_state.brand,
            top_n=int(st.session_state.top_n),
            use_fuzzy=True,
            strict_budget=False,
        )
        recs = ai_res["recommendations"]

        if not recs:
            st.warning(
                "Tidak ada motor yang cocok dengan filter ini. Coba naikkan budget atau pilih kategori **Semua**."
            )
        else:
            st.markdown(
                f"Menampilkan **Top-{len(recs)}** dari **{ai_res['total_kandidat']}** kandidat motor "
                f"(Jarak: **{st.session_state.jarak_km} km/hari** · Prioritas: **{st.session_state.prioritas}**):"
            )

            for rank, m in enumerate(recs, start=1):
                top_cls = "motor-card motor-card-top" if rank == 1 else "motor-card"
                budget_tag_cls = "tag-ok" if m["masuk_budget"] else "tag-warn"
                medal = "🥇" if rank == 1 else ("🥈" if rank == 2 else ("🥉" if rank == 3 else f"#{rank}"))
                bar_pct = max(0, min(100, m["skor_persen"]))

                card_html = (
                    f'<div class="{top_cls}">'
                    f'<div class="motor-flex">'
                    f'<div class="motor-left">'
                    f'<div>'
                    f'<div class="motor-name">{medal} {m["nama_motor"]}</div>'
                    f'<span class="tag tag-info">{m["brand"]}</span>'
                    f'<span class="tag">{m["kategori"]} • {m["tipe"]}</span>'
                    f'<span class="tag {budget_tag_cls}">{m["status_budget"]}</span>'
                    f'<span class="tag">{m["label_bbm"]}</span>'
                    f'<span class="tag">{m["label_nyaman"]}</span>'
                    f'</div>'
                    f'</div>'
                    f'<div class="score-box">'
                    f'<div class="score-big">{m["skor_persen"]:.1f}%</div>'
                    f'<div class="score-caption">Skor Kecocokan</div>'
                    f'<div class="score-track">'
                    f'<div class="score-fill" style="width:{bar_pct:.1f}%;"></div>'
                    f'</div>'
                    f'</div>'
                    f'</div>'
                    f'</div>'
                )
                st.html(card_html)

                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Harga OTR", format_rupiah(m["harga_otr"]))
                with mc2:
                    st.caption("Detail Cicilan")
                    is_open = st.session_state.open_cicilan == m["nama_motor"]
                    btn_label = "✖️ Tutup Detail" if is_open else "💳 Detail Cicilan"
                    if st.button(btn_label, key=f"cicilan_btn_{rank}_{m['nama_motor']}", width="stretch"):
                        st.session_state.open_cicilan = "" if is_open else m["nama_motor"]
                        st.rerun()
                mc3.metric("Mesin / Tangki", f"{int(m['cc'])} cc", f"Tangki {m['kapasitas_tangki']:.1f} L")
                mc4.metric("Konsumsi BBM", f"{m['konsumsi_bbm']:.1f} km/L", f"Bobot {int(m['bobot_kg'])} kg")

                # Panel Detail Cicilan langsung muncul saat tombol diklik
                if st.session_state.open_cicilan == m["nama_motor"]:
                    with st.container(border=True):
                        st.markdown(f"#### 💳 Detail Cicilan — {m['nama_motor']}")
                        default_dp_rp = int(round((m["harga_otr"] * 0.20) / 100_000) * 100_000)
                        dc_top1, _ = st.columns([1, 1.5])
                        raw_dp = dc_top1.text_input(
                            "Masukkan DP (Rp)",
                            value=f"{default_dp_rp:,}".replace(",", "."),
                            placeholder="Contoh: 5.000.000",
                            key=f"dp_detail_{rank}_{m['nama_motor']}",
                        )
                        dp_rp, ok_dp = parse_rupiah_input(raw_dp, default_dp_rp)

                        if not ok_dp:
                            st.error("Masukkan angka DP yang valid, contoh: `5.000.000`.")
                        elif dp_rp >= m["harga_otr"]:
                            st.warning("DP melebihi atau sama dengan harga OTR motor. Kurangi nominal DP.")
                        else:
                            dp_pct_equiv = (dp_rp / m["harga_otr"]) * 100.0
                            dm1, dm2 = st.columns(2)
                            dm1.metric("Harga OTR", format_rupiah(m["harga_otr"]))
                            dm2.metric("DP yang Dibayar", format_rupiah(dp_rp))

                            st.markdown("**Pilihan Angsuran per Tenor:**")
                            tenor_rows = []
                            for t in (11, 17, 23, 29, 35):
                                sim_t = simulate_installment(
                                    m["harga_otr"],
                                    dp_persen=dp_pct_equiv,
                                    tenor_bulan=t,
                                    bunga_flat_tahunan=float(st.session_state.bunga_tahunan),
                                )
                                tenor_rows.append(
                                    {
                                        "Tenor": f"{t} bulan",
                                        "DP Dibayar": format_rupiah(sim_t["dp_rp"]),
                                        "Cicilan / Bulan": format_rupiah(sim_t["angsuran_bulan"]),
                                    }
                                )
                            st.dataframe(pd.DataFrame(tenor_rows), width="stretch", hide_index=True)
                            st.caption(
                                "*Simulasi angsuran bersifat estimasi. Nilai cicilan & DP riil dapat berbeda "
                                "tergantung leasing, promo dealer, dan domisili.*"
                            )

                st.html(f'<div class="reason-box"><b>Alasannya:</b> {m["alasan"]}</div>')

                # Detail Dealer + Tombol Retain
                with st.expander(f"📍 Dealer Resmi {m['brand']} Terdekat"):
                    dc1, dc2 = st.columns([1.4, 1])
                    with dc1:
                        kota_filter = st.session_state.kota_banten
                        matched_dealers = filter_dealers(DEALERS, brand=m["brand"], kota=kota_filter)
                        if not matched_dealers and kota_filter != "Semua":
                            st.info(
                                f"Belum ada cabang **{m['brand']}** langsung di **{kota_filter}**. "
                                f"Menampilkan cabang resmi **{m['brand']}** terdekat di wilayah Banten lainnya:"
                            )
                            matched_dealers = filter_dealers(DEALERS, brand=m["brand"], kota="Semua")

                        for dl in matched_dealers[:5]:
                            st.markdown(
                                f"- **{dl['nama_dealer']}** ({dl['kota']}) — _{dl['kategori_dealer']}_\n"
                                f"  <br>{dl['alamat']} · [Buka di Google Maps]({dl['link_maps']})",
                                unsafe_allow_html=True,
                            )

                        query_kota = "Banten" if kota_filter == "Semua" else f"{kota_filter} Banten"
                        gmaps_url = f"https://www.google.com/maps/search/?api=1&query={quote_plus('Dealer Resmi ' + m['brand'] + ' ' + query_kota)}"
                        st.link_button(f"🔎 Cari Semua Dealer {m['brand']} di {query_kota}", gmaps_url)

                    with dc2:
                        st.markdown("**Ringkasan Sumber Data**")
                        st.write(f"- Brand: **{m['brand']}**")
                        st.write(f"- Kategori: **{m['kategori']} • {m['tipe']}**")
                        st.caption(f"Sumber harga: {m['sumber_referensi']}")

                        st.write("")
                        if st.button(f"💾 Simpan Pilihan Ini (CBR Retain)", key=f"retain_{rank}_{m['nama_motor']}", width="stretch"):
                            save_retained_case(
                                {
                                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                    "budget": int(st.session_state.budget),
                                    "jarak_km_hari": st.session_state.jarak_km,
                                    "prioritas": st.session_state.prioritas,
                                    "kategori_pref": st.session_state.kategori,
                                    "brand_pref": st.session_state.brand,
                                    "kota_dealer": st.session_state.kota_banten,
                                    "motor_dipilih": m["nama_motor"],
                                    "skor_kemiripan": m["skor_persen"],
                                }
                            )
                            st.success("Disimpan ke `data/riwayat_kasus_retain.csv`!")
                st.write("")


# ==============================================================================
# HALAMAN 2: DIREKTORI DEALER RESMI BANTEN (84 LOKASI)
# ==============================================================================
elif page == "🏪 Direktori Dealer Banten":
    apply_screen_background(1)
    st.title("🏪 Direktori Dealer Resmi Motor se-Banten")
    st.caption(
        f"Mencakup **{SUMMARY['total_dealer']} lokasi** dari seluruh 8 kota/kabupaten di Banten "
        "(Honda, Yamaha, Suzuki, Kawasaki, dan Motoplex Vespa/Piaggio)."
    )

    fc1, fc2, fc3 = st.columns([1, 1, 1.5])
    brand_d = fc1.selectbox("Filter Brand", ["Semua"] + sorted({d["brand"] for d in DEALERS}))
    kota_d = fc2.selectbox("Filter Kota/Kabupaten", ["Semua"] + sorted({d["kota"] for d in DEALERS}))
    search_d = fc3.text_input("Cari nama dealer / jalan", placeholder="Contoh: BSD, Ciputat, Cilegon...")

    filtered_d = filter_dealers(DEALERS, brand=brand_d, kota=kota_d)
    if search_d.strip():
        q = search_d.strip().lower()
        filtered_d = [
            d
            for d in filtered_d
            if q in d["nama_dealer"].lower() or q in d["alamat"].lower() or q in d["kota"].lower()
        ]

    st.metric("Dealer Ditemukan", f"{len(filtered_d)} lokasi")

    df_dealer = pd.DataFrame(filtered_d)
    if not df_dealer.empty:
        st.dataframe(
            df_dealer,
            width="stretch",
            hide_index=True,
            column_config={
                "nama_dealer": "Nama Dealer",
                "brand": "Brand",
                "kota": "Kota/Kabupaten",
                "alamat": "Alamat Lengkap",
                "kategori_dealer": "Tipe Layanan",
                "link_maps": st.column_config.LinkColumn("Peta", display_text="Buka Maps 📍"),
            },
        )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Distribusi Dealer per Brand")
            st.bar_chart(pd.Series(SUMMARY["dealer_by_brand"]), color="#2563eb")
        with c2:
            st.markdown("#### Distribusi Dealer per Kota/Kabupaten")
            st.bar_chart(pd.Series(SUMMARY["dealer_by_kota"]), color="#0ea5e9")
    else:
        st.info("Tidak ada dealer yang cocok dengan filter pencarian.")


# ==============================================================================
# HALAMAN 3: EVALUASI MODEL (TUGAS 04: BASELINE VS IMPROVED)
# ==============================================================================
elif page == "📊 Evaluasi Model (Tugas 04)":
    apply_screen_background(1)
    st.title("📊 Evaluasi Model AI — Baseline vs Improved")
    st.caption(
        f"Pengujian otomatis pada **{len(SCENARIOS)} skenario pengguna wilayah Banten** (`data/skenario_uji.csv`)."
    )

    eval_res = run_evaluation(save_files=False)
    base = eval_res["baseline"]
    imp = eval_res["improved"]
    delta = eval_res["delta"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Top-1 Accuracy", f"{imp['top1_accuracy']:.1f}%", f"{delta['top1_accuracy']:+.1f}% vs Baseline")
    m2.metric("Hit Rate@3", f"{imp['hit_rate_at_3']:.1f}%", f"{delta['hit_rate_at_3']:+.1f}% vs Baseline")
    m3.metric("Hit Rate@5", f"{imp['hit_rate_at_5']:.1f}%", f"{delta['hit_rate_at_5']:+.1f}% vs Baseline")
    m4.metric("MRR", f"{imp['mrr']:.4f}", f"{delta['mrr']:+.4f} vs Baseline")

    st.markdown("### Grafik Perbandingan Metrik")
    comp_df = pd.DataFrame(
        {
            "Baseline (CBR Statis)": [
                base["top1_accuracy"],
                base["hit_rate_at_3"],
                base["hit_rate_at_5"],
                base["kesesuaian_budget_top3"],
                round(base["mrr"] * 100, 1),
            ],
            "Improved (Fuzzy + CBR)": [
                imp["top1_accuracy"],
                imp["hit_rate_at_3"],
                imp["hit_rate_at_5"],
                imp["kesesuaian_budget_top3"],
                round(imp["mrr"] * 100, 1),
            ],
        },
        index=[
            "Top-1 Accuracy (%)",
            "Hit Rate@3 (%)",
            "Hit Rate@5 (%)",
            "Budget Match@3 (%)",
            "MRR (x100)",
        ],
    )
    st.bar_chart(comp_df, color=["#94a3b8", "#2563eb"])

    st.markdown("### Tabel Ringkasan")
    st.dataframe(comp_df.reset_index().rename(columns={"index": "Metrik"}), width="stretch", hide_index=True)

    st.info(
        "**Analisis Kesalahan (Error Analysis) untuk Presentasi:**\n"
        "- Model **Improved (Fuzzy + CBR)** meningkatkan **Top-1 Accuracy (+8,0%)**, **Hit Rate@3 (100%)**, dan **MRR (+0,0666)** karena bobot otomatis menyesuaikan jarak kerja & prioritas pengguna.\n"
        "- Nilai *Budget Match@3* sedikit turun karena beberapa brand spesifik (Kawasaki/Vespa/Suzuki) hanya memiliki 1–2 unit di bawah budget pada skenario tertentu, sehingga slot ke-3 diisi unit terdekat dengan toleransi lembut Fuzzy (+12%)."
    )

    st.markdown("### Detail Hasil 25 Skenario Uji")
    st.dataframe(pd.DataFrame(eval_res["rows"]), width="stretch", hide_index=True)


# ==============================================================================
# HALAMAN 4: DATASET & RESPONSIBLE AI (TUGAS 02 & 05)
# ==============================================================================
else:
    apply_screen_background(1)
    st.title("📂 Dataset, Sumber Data & Responsible AI")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Data Motor (61)", "Data Dealer (84)", "Skenario Uji (25)", "Responsible AI (Tugas 05)"]
    )
    with tab1:
        df_m = pd.DataFrame(MOTORS)
        st.dataframe(df_m, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Download data_motor.csv",
            MOTOR_CSV.read_bytes(),
            file_name="data_motor.csv",
            mime="text/csv",
        )
    with tab2:
        df_d = pd.DataFrame(DEALERS)
        st.dataframe(df_d, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Download data_dealer.csv",
            DEALER_CSV.read_bytes(),
            file_name="data_dealer.csv",
            mime="text/csv",
        )
    with tab3:
        df_s = pd.DataFrame(SCENARIOS)
        st.dataframe(df_s, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Download skenario_uji.csv",
            SKENARIO_CSV.read_bytes(),
            file_name="skenario_uji.csv",
            mime="text/csv",
        )
    with tab4:
        st.markdown(
            """
            ### Analisis Responsible AI & Batasan Sistem (Tugas 05)
            1. **Legalitas & Etika Data:** Seluruh data berasal dari informasi publik resmi pabrikan/dealer (AHM, Yamaha Motor Indonesia, Suzuki, Kawasaki, Piaggio/Vespa) serta portal otomotif per **Desember 2026**. Tidak ada data pribadi sensitif yang dikumpulkan.
            2. **Potensi Bias & Mitigasi:**
               - Jumlah varian Honda & Yamaha lebih banyak di pasar Indonesia dibandingkan Suzuki, Kawasaki, dan Vespa. Mitigasi: pengguna diberi opsi **Filter Brand** bebas, dan bobot AI tidak pernah memihak brand tertentu.
               - Konsumsi BBM & harga OTR dapat berubah tergantung wilayah pajak/main dealer (MSK Serang vs Wahana Tangerang) dan gaya berkendara.
            3. **Privasi & Keamanan:** Perhitungan dilakukan lokal di sesi aplikasi; fitur *CBR Retain* hanya menyimpan preferensi anonim (budget, jarak, motor pilihan) tanpa nama/nomor HP.
            4. **Keterbatasan Sistem:**
               - Fokus khusus **motor baru resmi wilayah Banten** (tidak mencakup motor bekas marketplace karena stok/kondisi berubah cepat).
               - Simulasi cicilan memakai rumus **bunga flat estimasi**; nilai riil mengikuti leasing resmi.
               - Beberapa dealer 3S Suzuki perlu dikonfirmasi stok unit roda duanya.
               - Cabang resmi Motoplex Vespa untuk area Cilegon, Pandeglang, dan Lebak merujuk ke cabang Serang.
            5. **Human-in-the-Loop:** AI berperan sebagai **asisten pendukung keputusan** (*decision support*), bukan pengambil keputusan akhir. Keputusan pembelian tetap sepenuhnya di tangan pengguna.
            """
        )
