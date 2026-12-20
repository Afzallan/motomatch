"""
Aplikasi Web Rekomendasi Sepeda Motor Baru Resmi Wilayah Banten
Metode AI: Fuzzy Logic (Dynamic Weighting) + Case-Based Reasoning (CBR)

Jalankan dengan:
    streamlit run app.py
"""

from __future__ import annotations

import re
from datetime import datetime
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

# ==============================================================================
# KONFIGURASI HALAMAN & GAYA (TEMA MODERN SEIRAMA SLIDE UAS)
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
        background-color: #ffffff;
        color: #0f172a;
    }
    .hero-box {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 60%, #eff6ff 100%);
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .hero-badge {
        display: inline-block;
        background: #dbeafe;
        color: #1d4ed8;
        border: 1px solid #93c5fd;
        border-radius: 999px;
        padding: 0.2rem 0.85rem;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        color: #0f172a;
        font-size: 1.9rem;
        font-weight: 800;
        margin: 0.1rem 0 0.4rem 0;
    }
    .hero-sub {
        color: #475569;
        font-size: 0.96rem;
        margin: 0;
    }
    .step-pill {
        display: inline-block;
        padding: 0.35rem 0.95rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        margin-right: 0.4rem;
    }
    .step-active {
        background: #2563eb;
        color: #ffffff;
    }
    .step-done {
        background: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #93c5fd;
    }
    .step-idle {
        background: #f1f5f9;
        color: #64748b;
        border: 1px solid #cbd5e1;
    }
    .motor-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .motor-card-top {
        border: 2px solid #2563eb;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.10);
    }
    .tag {
        display: inline-block;
        padding: 0.16rem 0.6rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-top: 0.25rem;
        background: #f1f5f9;
        color: #334155;
        border: 1px solid #cbd5e1;
    }
    .tag-ok { background: #dcfce7; color: #166534; border-color: #86efac; }
    .tag-warn { background: #fef9c3; color: #854d0e; border-color: #fde047; }
    .tag-info { background: #dbeafe; color: #1e40af; border-color: #93c5fd; }
    .score-big {
        font-size: 1.75rem;
        font-weight: 800;
        color: #2563eb;
        line-height: 1.1;
    }
    .motor-name {
        font-size: 1.25rem;
        font-weight: 800;
        color: #0f172a;
    }
    .score-caption {
        font-size: 0.75rem;
        color: #64748b;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==============================================================================
# DATA LOADING & STATE
# ==============================================================================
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
    "strict_budget": False,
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
    val = int(digits)
    return val, True


def render_stepper(current_step: int) -> None:
    labels = [
        (1, "1. Filter Budget"),
        (2, "2. Pilih Kategori Gaya"),
        (3, "3. Rekomendasi"),
    ]
    html = []
    for num, label in labels:
        if num < current_step:
            cls = "step-pill step-done"
        elif num == current_step:
            cls = "step-pill step-active"
        else:
            cls = "step-pill step-idle"
        html.append(f'<span class="{cls}">{label}</span>')
    st.markdown("".join(html), unsafe_allow_html=True)
    st.write("")


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-badge">UAS KECERDASAN ARTIFISIAL 2026 • FUZZY LOGIC + CBR</div>
            <div class="hero-title">🏍️ MotoMatch</div>
        </div>
        """,
        unsafe_allow_html=True,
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
            for k in ("step", "budget", "kategori", "jarak_km", "prioritas", "brand"):
                st.session_state[k] = DEFAULT_STATE[k]
            st.rerun()


# ==============================================================================
# HALAMAN 1: ALUR 3 LANGKAH REKOMENDASI
# ==============================================================================
if page == "🔍 Cari Rekomendasi":
    render_hero()
    render_stepper(st.session_state.step)

    # ------------------------------------------------------------------
    # LANGKAH 1: FILTER BUDGET AWAL
    # ------------------------------------------------------------------
    if st.session_state.step == 1:
        # Baris input sejajar: Budget + Domisili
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
        near_budget = [
            m for m in MOTORS if budget_input < m["harga_otr"] <= budget_input * 1.12
        ]

        c1, c2, c3 = st.columns(3)
        c1.metric("Motor Masuk Budget", f"{len(in_budget)} unit")
        c2.metric("Alternatif Dekat (+12%)", f"{len(near_budget)} unit")
        brands_avail = sorted({m["brand"] for m in in_budget})
        c3.metric("Brand Tersedia", f"{len(brands_avail)} / 5")

        if in_budget:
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
    # LANGKAH 2: PILIH KATEGORI GAYA MOTOR
    # ------------------------------------------------------------------
    elif st.session_state.step == 2:
        budget_now = st.session_state.budget
        categories = [
            (
                "Harian",
                "🛵 Harian & Irit",
                "Matic & bebek nyaman untuk kerja/kuliah harian, hemat bensin, perawatan mudah.",
            ),
            (
                "Sport-Trail",
                "🏁 Sport & Trail",
                "Motor bertenaga, sporty, atau tangguh untuk jalanan berbukit/berbatu.",
            ),
            (
                "Retro-Custom",
                "✨ Retro / Siap Custom",
                "Desain klasik pabrikan bergaya retro, cafe racer/tracker ringan, & skuter Eropa.",
            ),
            (
                "Semua",
                "🌟 Tampilkan Semua",
                "Bandingkan seluruh kategori sekaligus dan biarkan AI mengurutkan yang terbaik.",
            ),
        ]

        cols = st.columns(2)
        for idx, (cat_key, title, desc) in enumerate(categories):
            count_in = len(
                filter_motors(MOTORS, kategori=cat_key, budget_max=budget_now, hard_budget_filter=True)
            )
            count_total = len(filter_motors(MOTORS, kategori=cat_key))
            with cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"### {title}")
                    st.write(desc)
                    st.caption(f"Masuk budget: **{count_in}** unit · Total di database: **{count_total}** unit")
                    if st.button(f"Pilih {title}", key=f"cat_{cat_key}", type="primary", width="stretch"):
                        st.session_state.kategori = cat_key
                        st.session_state.step = 3
                        st.rerun()

        st.write("")
        if st.button("← Kembali Ubah Budget"):
            st.session_state.step = 1
            st.rerun()

    # ------------------------------------------------------------------
    # LANGKAH 3: REKOMENDASI AI + DETAIL + CICILAN + DEALER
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

        # Panel Kontrol Preferensi Pengguna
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

            c5, c6, c7, c8 = st.columns(4)
            with c5:
                kat_opts = ["Semua", "Harian", "Sport-Trail", "Retro-Custom"]
                st.session_state.kategori = st.selectbox(
                    "Kategori Gaya",
                    kat_opts,
                    index=kat_opts.index(st.session_state.kategori),
                )
            with c6:
                kota_opts = ["Semua"] + sorted({d["kota"] for d in DEALERS})
                st.session_state.kota_banten = st.selectbox(
                    "Kota/Kab. Dealer Banten",
                    kota_opts,
                    index=kota_opts.index(st.session_state.kota_banten)
                    if st.session_state.kota_banten in kota_opts
                    else 0,
                )
            with c7:
                st.session_state.top_n = st.selectbox(
                    "Jumlah Rekomendasi",
                    [3, 5, 8],
                    index=[3, 5, 8].index(st.session_state.top_n),
                )
            with c8:
                st.write("")
                st.session_state.strict_budget = st.checkbox(
                    "Ketat sesuai budget (tanpa +12%)",
                    value=st.session_state.strict_budget,
                )

        # Panel Simulasi Cicilan
        with st.expander("💳 Atur Simulasi Angsuran (Kredit)", expanded=False):
            sc1, sc2, sc3 = st.columns(3)
            st.session_state.dp_persen = sc1.slider("DP (%)", 10, 50, int(st.session_state.dp_persen), 5)
            tenor_opts = [11, 17, 23, 29, 35]
            st.session_state.tenor_bulan = sc2.selectbox(
                "Tenor (bulan)", tenor_opts, index=tenor_opts.index(st.session_state.tenor_bulan)
            )
            st.session_state.bunga_tahunan = sc3.number_input(
                "Bunga Flat/thn (%)", 6.0, 28.0, float(st.session_state.bunga_tahunan), 0.5
            )
            st.caption(
                "*Angsuran merupakan estimasi simulasi (bunga flat). "
                "Nominal riil mengikuti kebijakan leasing & promo DP masing-masing.*"
            )

        # Jalankan Mesin AI (Improved: Fuzzy Logic + CBR)
        ai_res = recommend_motors(
            motors=MOTORS,
            budget_max=float(st.session_state.budget),
            jarak_km_hari=float(st.session_state.jarak_km),
            prioritas=st.session_state.prioritas,
            kategori=st.session_state.kategori,
            brand=st.session_state.brand,
            top_n=int(st.session_state.top_n),
            use_fuzzy=True,
            strict_budget=bool(st.session_state.strict_budget),
        )
        recs = ai_res["recommendations"]

        # Panel Transparansi Cara Kerja AI (Bagus saat Demo Live!)
        with st.expander("🧠 Lihat Cara Kerja AI (Derajat Fuzzy, Aturan Aktif & Bobot Dinamis)", expanded=False):
            fi = ai_res["fuzzy_info"]
            fc1, fc2 = st.columns(2)
            with fc1:
                st.markdown("**Derajat Keanggotaan Jarak (`km/hari`)**")
                st.json(fi["mu_jarak"])
                st.markdown("**Derajat Keanggotaan Budget**")
                st.json(fi["mu_budget"])
            with fc2:
                st.markdown("**Bobot Dinamis Hasil Fuzzy Logic (total = 1.0)**")
                w_df = pd.DataFrame(
                    [{"Kriteria": k, "Bobot": v, "Persen (%)": round(v * 100, 1)} for k, v in ai_res["weights"].items()]
                )
                st.dataframe(w_df, width="stretch", hide_index=True)
                st.bar_chart(w_df.set_index("Kriteria")["Persen (%)"], color="#2563eb")
            st.markdown("**Aturan IF-THEN Fuzzy yang Aktif:**")
            for rule in fi["active_rules"]:
                st.markdown(f"- `{rule}`")

        # Daftar Hasil Rekomendasi
        if not recs:
            st.warning(
                "Tidak ada motor yang cocok dengan filter ini. Coba naikkan budget, ganti kategori ke **Semua**, "
                "atau matikan opsi *Ketat sesuai budget*."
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

                st.markdown(
                    f"""
                    <div class="{top_cls}">
                        <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:12px;">
                            <div>
                                <div class="motor-name">
                                    {medal} {m['nama_motor']}
                                </div>
                                <span class="tag tag-info">{m['brand']}</span>
                                <span class="tag">{m['kategori']} • {m['tipe']}</span>
                                <span class="tag {budget_tag_cls}">{m['status_budget']}</span>
                                <span class="tag">{m['label_bbm']}</span>
                                <span class="tag">{m['label_nyaman']}</span>
                            </div>
                            <div style="text-align:right; min-width:110px;">
                                <div class="score-big">{m['skor_persen']:.1f}%</div>
                                <div class="score-caption">Skor Kecocokan</div>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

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
                        dc_top1, dc_top2 = st.columns(2)
                        dp_pilihan = dc_top1.slider(
                            "Pilih DP (%)",
                            min_value=10,
                            max_value=50,
                            value=int(st.session_state.dp_persen),
                            step=5,
                            key=f"dp_detail_{rank}_{m['nama_motor']}",
                        )
                        bunga_pilihan = dc_top2.number_input(
                            "Estimasi Bunga Flat/thn (%)",
                            min_value=6.0,
                            max_value=28.0,
                            value=float(st.session_state.bunga_tahunan),
                            step=0.5,
                            key=f"bunga_detail_{rank}_{m['nama_motor']}",
                        )

                        dp_rp = m["harga_otr"] * (dp_pilihan / 100.0)
                        pokok = m["harga_otr"] - dp_rp
                        dm1, dm2, dm3 = st.columns(3)
                        dm1.metric("Harga OTR", format_rupiah(m["harga_otr"]))
                        dm2.metric(f"DP yang Perlu Disiapkan ({dp_pilihan}%)", format_rupiah(dp_rp))
                        dm3.metric("Pokok Hutang", format_rupiah(pokok))

                        st.markdown("**Pilihan Angsuran per Tenor:**")
                        tenor_rows = []
                        for t in (11, 17, 23, 29, 35):
                            sim_t = simulate_installment(
                                m["harga_otr"],
                                dp_persen=dp_pilihan,
                                tenor_bulan=t,
                                bunga_flat_tahunan=bunga_pilihan,
                            )
                            tenor_rows.append(
                                {
                                    "Tenor": f"{t} bulan",
                                    "DP Dibayar": format_rupiah(sim_t["dp_rp"]),
                                    "Cicilan / Bulan": format_rupiah(sim_t["angsuran_bulan"]),
                                    "Total Bunga": format_rupiah(sim_t["total_bunga"]),
                                    "Total Bayar": format_rupiah(sim_t["total_bayar"]),
                                }
                            )
                        st.dataframe(pd.DataFrame(tenor_rows), width="stretch", hide_index=True)
                        st.caption(
                            "*Simulasi menggunakan bunga flat estimasi. Nilai cicilan & DP riil dapat berbeda "
                            "tergantung leasing, promo dealer, dan domisili.*"
                        )

                st.markdown(f"**Alasan AI:** {m['alasan']}")

                # Detail Dealer + Tombol Retain
                with st.expander(f"📍 Dealer Resmi {m['brand']} Terdekat ({m['nama_motor']})"):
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
                            st.success(f"Disimpan ke `data/riwayat_kasus_retain.csv`!")
                st.write("")


# ==============================================================================
# HALAMAN 2: DIREKTORI DEALER RESMI BANTEN (84 LOKASI)
# ==============================================================================
elif page == "🏪 Direktori Dealer Banten":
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
