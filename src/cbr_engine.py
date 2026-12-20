"""
Modul Metode AI #2: Case-Based Reasoning (CBR) dengan Weighted Similarity
Siklus CBR:
- Retrieve: Mencari motor dengan skor kemiripan tertinggi terhadap profil pengguna.
- Reuse: Menyusun rekomendasi Top-N beserta alasan, estimasi bensin, dan status budget.
- Revise: Penyesuaian halus untuk motor yang sedikit melebihi budget (soft constraint Fuzzy).
- Retain: Menyimpan pilihan kasus baru ke riwayat CSV (dipanggil dari app.py).
"""

from __future__ import annotations

from typing import Any

from src.fuzzy_engine import (
    BASELINE_WEIGHTS,
    compute_dynamic_weights,
    evaluate_budget_fit,
    label_motor_fuzzy,
)
from src.preprocessing import (
    compute_feature_ranges,
    estimate_monthly_fuel,
    filter_motors,
    normalize_minmax,
)


def _target_profile(
    jarak_km_hari: float,
    prioritas: str,
    ranges: dict[str, tuple[float, float]],
) -> dict[str, float]:
    """Menentukan nilai target ideal (skala 0–1) untuk setiap kriteria berdasarkan input user."""
    prio = prioritas.strip().lower()
    jarak_norm = max(0.0, min(1.0, jarak_km_hari / 50.0))

    if "irit" in prio:
        target_bbm = 1.0 if jarak_km_hari < 25 else 0.90
        target_nyaman = max(0.30, min(0.90, 0.22 + 0.55 * jarak_norm))
        target_cc = 0.12 if jarak_km_hari < 25 else 0.24
        target_tangki = 0.20 if jarak_km_hari < 25 else 0.38
    elif "nyaman" in prio:
        target_bbm = 0.65
        target_nyaman = 1.0
        target_cc = 0.45 if jarak_km_hari < 45 else 0.80
        target_tangki = 0.82 if jarak_km_hari < 45 else 1.0
    elif "performa" in prio:
        target_bbm = 0.42
        target_nyaman = 0.72
        target_cc = 0.85 if jarak_km_hari >= 20 else 0.68
        target_tangki = 0.72
    else:  # Seimbang
        target_bbm = 0.62
        target_nyaman = max(0.30, min(0.90, 0.35 + 0.55 * jarak_norm))
        target_cc = 0.28 + 0.30 * jarak_norm
        target_tangki = 0.32 + 0.35 * jarak_norm

    return {
        "irit_bbm": target_bbm,
        "kenyamanan": target_nyaman,
        "performa_cc": target_cc,
        "tangki": target_tangki,
    }


def _sim_score(motor_norm: float, target_norm: float) -> float:
    """Weighted Manhattan similarity: 1 - |m - t| pada rentang [0, 1]."""
    return max(0.0, min(1.0, 1.0 - abs(motor_norm - target_norm)))


def _build_reason(
    motor: dict[str, Any],
    labels: dict[str, str],
    status_budget: str,
    sim_details: dict[str, float],
    jarak_km_hari: float,
) -> str:
    """Membuat penjelasan singkat berbasis kontribusi fitur (Explainable AI)."""
    strengths: list[str] = []
    if sim_details["harga"] >= 0.85:
        strengths.append(status_budget.lower())
    if sim_details["irit_bbm"] >= 0.80 and motor["konsumsi_bbm"] >= 50:
        strengths.append(f"sangat irit ({motor['konsumsi_bbm']:.1f} km/L)")
    elif motor["konsumsi_bbm"] >= 45:
        strengths.append(f"hemat BBM ({motor['konsumsi_bbm']:.1f} km/L)")
    if motor["kenyamanan_jarak"] >= 4 and jarak_km_hari >= 25:
        strengths.append("nyaman untuk komuter jarak menengah–jauh")
    if motor["kapasitas_tangki"] >= 7.0:
        strengths.append(f"tangki lega ({motor['kapasitas_tangki']:.1f} L)")
    if motor["cc"] >= 150 and sim_details["performa_cc"] >= 0.72:
        strengths.append(f"tenaga responsif ({int(motor['cc'])} cc)")

    if not strengths:
        strengths.append(f"{labels['label_bbm'].lower()} & {labels['label_nyaman'].lower()}")

    return "; ".join(strengths[:3]).capitalize() + "."


def recommend_motors(
    motors: list[dict[str, Any]],
    budget_max: float,
    jarak_km_hari: float = 20.0,
    prioritas: str = "Seimbang",
    kategori: str = "Semua",
    brand: str = "Semua",
    top_n: int = 5,
    use_fuzzy: bool = True,
    strict_budget: bool = False,
) -> dict[str, Any]:
    """
    Menjalankan mesin rekomendasi motor.
    - use_fuzzy=True  -> Model IMPROVED (Fuzzy Logic Dynamic Weighting + CBR)
    - use_fuzzy=False -> Model BASELINE (CBR Bobot Statis Tanpa Fuzzy)
    """
    ranges = compute_feature_ranges(motors)
    candidates = filter_motors(
        motors,
        kategori=kategori,
        brand=brand,
        budget_max=budget_max,
        hard_budget_filter=strict_budget,
    )

    if use_fuzzy:
        fuzzy_info = compute_dynamic_weights(jarak_km_hari, budget_max, prioritas)
        weights = fuzzy_info["weights"]
    else:
        fuzzy_info = {
            "weights": dict(BASELINE_WEIGHTS),
            "mu_jarak": {},
            "mu_budget": {},
            "active_rules": ["Mode Baseline: menggunakan bobot statis sama rata (tanpa Fuzzy)."],
        }
        weights = BASELINE_WEIGHTS

    target = _target_profile(jarak_km_hari, prioritas, ranges)
    scored: list[dict[str, Any]] = []

    for m in candidates:
        harga_fit, status_budget = evaluate_budget_fit(m["harga_otr"], budget_max)

        # Untuk mode baseline keras, motor lewat budget > 15% tetap diberi skor rendah
        norm_bbm = normalize_minmax(m["konsumsi_bbm"], *ranges["konsumsi_bbm"])
        norm_cc = normalize_minmax(m["cc"], *ranges["cc"])
        norm_tangki = normalize_minmax(m["kapasitas_tangki"], *ranges["kapasitas_tangki"])
        norm_nyaman = normalize_minmax(m["kenyamanan_jarak"], *ranges["kenyamanan_jarak"])

        if use_fuzzy:
            sim_details = {
                "harga": harga_fit,
                "irit_bbm": _sim_score(norm_bbm, target["irit_bbm"]),
                "kenyamanan": _sim_score(norm_nyaman, target["kenyamanan"]),
                "performa_cc": _sim_score(norm_cc, target["performa_cc"]),
                "tangki": _sim_score(norm_tangki, target["tangki"]),
            }
        else:
            # Baseline sederhana: hanya membandingkan normalisasi umum tanpa profil target adaptif
            sim_details = {
                "harga": 1.0 if m["harga_otr"] <= budget_max else 0.0,
                "irit_bbm": norm_bbm,
                "kenyamanan": norm_nyaman,
                "performa_cc": norm_cc,
                "tangki": norm_tangki,
            }

        # Hitung Weighted Similarity CBR
        weighted_score = sum(weights[k] * sim_details[k] for k in weights)

        # Penalti lembut tambahan untuk motor yang melewati budget
        if m["harga_otr"] > budget_max:
            over_ratio = (m["harga_otr"] - budget_max) / max(1.0, budget_max)
            if use_fuzzy:
                penalty = min(0.55, 0.08 + over_ratio * 2.8)
            else:
                penalty = min(0.30, over_ratio * 1.2)
            weighted_score = max(0.0, weighted_score - penalty)

        score_pct = round(weighted_score * 100.0, 2)
        labels = label_motor_fuzzy(m)
        fuel = estimate_monthly_fuel(jarak_km_hari, m["konsumsi_bbm"])
        reason = _build_reason(m, labels, status_budget, sim_details, jarak_km_hari)

        scored.append(
            {
                **m,
                "skor_similarity": round(weighted_score, 4),
                "skor_persen": score_pct,
                "status_budget": status_budget,
                "masuk_budget": m["harga_otr"] <= budget_max,
                "label_bbm": labels["label_bbm"],
                "label_cc": labels["label_cc"],
                "label_nyaman": labels["label_nyaman"],
                "biaya_bensin_bulan": fuel["biaya_bulan"],
                "liter_bensin_bulan": fuel["liter_bulan"],
                "total_km_bulan": fuel["total_km_bulan"],
                "alasan": reason,
                "sim_details": {k: round(v, 3) for k, v in sim_details.items()},
            }
        )

    scored.sort(key=lambda x: (-x["skor_persen"], not x["masuk_budget"], x["harga_otr"]))

    return {
        "mode": "Improved (Fuzzy Logic + CBR)" if use_fuzzy else "Baseline (CBR Bobot Statis)",
        "weights": weights,
        "fuzzy_info": fuzzy_info,
        "total_kandidat": len(candidates),
        "recommendations": scored[:top_n],
        "all_scored": scored,
    }
