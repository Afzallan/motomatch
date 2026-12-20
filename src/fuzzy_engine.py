"""
Modul Metode AI #1: Fuzzy Logic (Mamdani-style Membership & Dynamic Weighting)
Mengubah input angka pengguna (budget, jarak tempuh) menjadi derajat keanggotaan fuzzy
dan menghasilkan bobot dinamis untuk mesin Case-Based Reasoning (CBR).
"""

from __future__ import annotations

from typing import Any

# Bobot statis untuk model Baseline (semua kriteria dianggap sama penting)
BASELINE_WEIGHTS: dict[str, float] = {
    "harga": 0.25,
    "irit_bbm": 0.25,
    "kenyamanan": 0.20,
    "performa_cc": 0.15,
    "tangki": 0.15,
}


def trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    """Fungsi keanggotaan trapesium (a <= b <= c <= d)."""
    if x <= a or x >= d:
        if x == a and a == b:
            return 1.0
        if x == d and c == d:
            return 1.0
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a)
    return (d - x) / (d - c)


def trimf(x: float, a: float, b: float, c: float) -> float:
    """Fungsi keanggotaan segitiga (a <= b <= c)."""
    if x <= a or x >= c:
        if x == b and (a == b or b == c):
            return 1.0
        return 0.0
    if x == b:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a)
    return (c - x) / (c - x if c == x else c - b)


def fuzzify_jarak(jarak_km_hari: float) -> dict[str, float]:
    """Derajat keanggotaan fuzzy untuk jarak tempuh kerja weekdays (km/hari)."""
    x = max(0.0, min(80.0, float(jarak_km_hari)))
    return {
        "dekat": round(trapmf(x, 0, 0, 12, 22), 3),
        "sedang": round(trimf(x, 15, 28, 42), 3),
        "jauh": round(trapmf(x, 32, 45, 80, 80), 3),
    }


def fuzzify_budget(budget_rp: float) -> dict[str, float]:
    """Derajat keanggotaan fuzzy untuk budget pengguna (dalam juta Rupiah)."""
    juta = max(10.0, min(100.0, float(budget_rp) / 1_000_000.0))
    return {
        "terjangkau": round(trapmf(juta, 10, 10, 22, 29), 3),
        "menengah": round(trimf(juta, 24, 34, 46), 3),
        "tinggi": round(trapmf(juta, 40, 52, 100, 100), 3),
    }


def label_motor_fuzzy(motor: dict[str, Any]) -> dict[str, str]:
    """Memberi label fuzzy yang mudah dipahami manusia pada setiap motor."""
    bbm = motor["konsumsi_bbm"]
    mu_irit = {
        "Sangat Irit": trapmf(bbm, 50, 56, 70, 70),
        "Cukup Irit": trimf(bbm, 38, 47, 56),
        "Standar/Boros": trapmf(bbm, 0, 0, 32, 42),
    }
    label_bbm = max(mu_irit, key=mu_irit.get)

    cc = motor["cc"]
    mu_cc = {
        "Ringan (110-125cc)": trapmf(cc, 0, 0, 120, 138),
        "Menengah (144-177cc)": trimf(cc, 128, 155, 190),
        "Besar (200cc+)": trapmf(cc, 180, 220, 400, 400),
    }
    label_cc = max(mu_cc, key=mu_cc.get)

    nyaman = motor["kenyamanan_jarak"]
    if nyaman >= 4.5:
        label_nyaman = "Sangat Nyaman (Touring)"
    elif nyaman >= 3.5:
        label_nyaman = "Nyaman (Jarak Menengah–Jauh)"
    elif nyaman >= 2.5:
        label_nyaman = "Cukup Nyaman (Harian)"
    else:
        label_nyaman = "Lincah (Dalam Kota)"

    return {
        "label_bbm": label_bbm,
        "label_cc": label_cc,
        "label_nyaman": label_nyaman,
    }


def evaluate_budget_fit(harga_otr: float, budget_max: float) -> tuple[float, str]:
    """
    Skor kesesuaian harga terhadap budget menggunakan fungsi fuzzy lembut (soft constraint).
    - Jika harga <= budget: makin mendekati budget tetap sangat baik (tidak membuang opsi murah,
      tapi memberi bonus kecil pada kesesuaian kelas budget agar rekomendasi akurat).
    - Jika harga sedikit melebihi budget (<= 15%): tidak langsung dibuang seperti if-else kaku,
      melainkan diturunkan derajat keanggotaannya secara halus.
    """
    if budget_max <= 0:
        return 0.5, "Tidak ditentukan"

    rasio = harga_otr / budget_max

    if rasio <= 1.0:
        # Motor di bawah/pas budget: sangat layak (0.80 s.d. 1.00)
        # Makin mendekati budget (0.88–1.00), kelas fitur/kapasitas biasanya makin sesuai ekspektasi.
        score = 0.78 + 0.22 * rasio
        if rasio >= 0.88:
            status = "Pas di Budget"
        elif rasio >= 0.70:
            status = "Masuk Budget (Hemat)"
        else:
            status = "Jauh di Bawah Budget"
        return round(min(1.0, score), 4), status

    # Lewat budget secara halus (toleransi sampai +12% sebagai cadangan Fuzzy)
    if rasio <= 1.05:
        score = 0.55 - (rasio - 1.0) * 6.0  # 0.55 -> 0.25
        status = "Sedikit di Atas Budget (≤5%)"
    elif rasio <= 1.12:
        score = 0.25 - (rasio - 1.05) * 3.0  # 0.25 -> 0.04
        status = "Di Atas Budget (5–12%)"
    else:
        score = 0.0
        status = "Melebihi Budget (>12%)"
    return round(max(0.0, score), 4), status


def compute_dynamic_weights(
    jarak_km_hari: float,
    budget_rp: float,
    prioritas: str = "Seimbang",
) -> dict[str, Any]:
    """
    Menghitung bobot dinamis kriteria menggunakan aturan Fuzzy IF-THEN (Mamdani-like).
    Mengembalikan bobot ternormalisasi (total = 1.0) + derajat fuzzy + daftar aturan aktif.
    """
    mu_jarak = fuzzify_jarak(jarak_km_hari)
    mu_budget = fuzzify_budget(budget_rp)

    # Bobot awal seimbang
    raw = {
        "harga": 0.24,
        "irit_bbm": 0.22,
        "kenyamanan": 0.18,
        "performa_cc": 0.18,
        "tangki": 0.18,
    }
    active_rules: list[str] = []

    # --- ATURAN FUZZY BERDASARKAN JARAK TEMPUH ---
    if mu_jarak["jauh"] > 0:
        w = mu_jarak["jauh"]
        raw["kenyamanan"] += 0.22 * w
        raw["tangki"] += 0.16 * w
        raw["irit_bbm"] += 0.10 * w
        active_rules.append(
            f"IF jarak = JAUH ({w:.2f}) THEN naikkan bobot Kenyamanan, Tangki, & Irit BBM"
        )

    if mu_jarak["sedang"] > 0:
        w = mu_jarak["sedang"]
        raw["irit_bbm"] += 0.08 * w
        raw["kenyamanan"] += 0.08 * w
        active_rules.append(
            f"IF jarak = SEDANG ({w:.2f}) THEN seimbangkan Irit BBM & Kenyamanan"
        )

    if mu_jarak["dekat"] > 0:
        w = mu_jarak["dekat"]
        raw["harga"] += 0.10 * w
        raw["irit_bbm"] += 0.05 * w
        active_rules.append(
            f"IF jarak = DEKAT ({w:.2f}) THEN utamakan efisiensi Harga & kepraktisan harian"
        )

    # --- ATURAN FUZZY BERDASARKAN BUDGET ---
    if mu_budget["terjangkau"] > 0:
        w = mu_budget["terjangkau"]
        raw["harga"] += 0.22 * w
        raw["irit_bbm"] += 0.14 * w
        raw["performa_cc"] -= 0.06 * w
        active_rules.append(
            f"IF budget = TERJANGKAU ({w:.2f}) THEN prioritaskan Harga & Irit BBM"
        )

    if mu_budget["menengah"] > 0:
        w = mu_budget["menengah"]
        raw["kenyamanan"] += 0.06 * w
        raw["harga"] += 0.08 * w
        active_rules.append(
            f"IF budget = MENENGAH ({w:.2f}) THEN jaga keseimbangan Harga & Kenyamanan"
        )

    if mu_budget["tinggi"] > 0:
        w = mu_budget["tinggi"]
        raw["performa_cc"] += 0.18 * w
        raw["kenyamanan"] += 0.14 * w
        raw["tangki"] += 0.10 * w
        active_rules.append(
            f"IF budget = TINGGI ({w:.2f}) THEN naikkan bobot Performa (CC), Kenyamanan, & Tangki"
        )

    # --- ATURAN PRIORITAS PENGGUNA ---
    prio = prioritas.strip().lower()
    if "irit" in prio:
        raw["irit_bbm"] += 0.30
        raw["harga"] += 0.12
        active_rules.append("IF prioritas = IRIT BBM THEN bobot Irit BBM naik signifikan")
    elif "nyaman" in prio:
        raw["kenyamanan"] += 0.30
        raw["tangki"] += 0.14
        active_rules.append("IF prioritas = NYAMAN JARAK JAUH THEN bobot Kenyamanan & Tangki naik")
    elif "performa" in prio:
        raw["performa_cc"] += 0.36
        raw["tangki"] += 0.10
        raw["irit_bbm"] -= 0.06
        active_rules.append("IF prioritas = PERFORMA THEN bobot Performa (CC) naik signifikan")
    else:
        raw["harga"] += 0.06
        raw["irit_bbm"] += 0.04
        raw["kenyamanan"] += 0.04
        active_rules.append("IF prioritas = SEIMBANG THEN distribusi bobot tetap proporsional")

    # Cegah bobot negatif lalu normalisasi agar jumlah = 1.0
    for k in raw:
        raw[k] = max(0.05, raw[k])
    total = sum(raw.values())
    weights = {k: round(v / total, 4) for k, v in raw.items()}

    # Koreksi pembulatan agar total tepat 1.0
    diff = round(1.0 - sum(weights.values()), 4)
    if diff != 0:
        max_key = max(weights, key=weights.get)
        weights[max_key] = round(weights[max_key] + diff, 4)

    return {
        "weights": weights,
        "mu_jarak": mu_jarak,
        "mu_budget": mu_budget,
        "active_rules": active_rules,
    }
