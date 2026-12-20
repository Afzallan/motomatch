"""
Modul Preprocessing Data & Simulasi Finansial
Sistem Rekomendasi Sepeda Motor Baru Resmi Wilayah Banten
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

MOTOR_CSV = DATA_DIR / "data_motor.csv"
DEALER_CSV = DATA_DIR / "data_dealer.csv"
SKENARIO_CSV = DATA_DIR / "skenario_uji.csv"
SAVED_CASES_CSV = DATA_DIR / "riwayat_kasus_retain.csv"

NUMERIC_COLS = (
    "harga_otr",
    "cc",
    "konsumsi_bbm",
    "kapasitas_tangki",
    "bobot_kg",
    "kenyamanan_jarak",
)

# Harga acuan Pertalite (Rp/liter) untuk estimasi biaya BBM bulanan
HARGA_BBM_DEFAULT = 10000
HARI_KERJA_BULAN = 22


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_motors(path: Path = MOTOR_CSV) -> list[dict[str, Any]]:
    """Membaca data motor baru resmi, membersihkan duplikat/data kosong, dan konversi tipe."""
    rows = _read_csv_rows(path)
    seen: set[str] = set()
    cleaned: list[dict[str, Any]] = []

    for r in rows:
        nama = r.get("nama_motor", "").strip()
        if not nama or nama in seen:
            continue
        seen.add(nama)

        try:
            item: dict[str, Any] = {
                "nama_motor": nama,
                "brand": r["brand"].strip(),
                "kategori": r["kategori"].strip(),
                "tipe": r["tipe"].strip(),
                "harga_otr": float(r["harga_otr"]),
                "cc": float(r["cc"]),
                "konsumsi_bbm": float(r["konsumsi_bbm"]),
                "kapasitas_tangki": float(r["kapasitas_tangki"]),
                "bobot_kg": float(r["bobot_kg"]),
                "kenyamanan_jarak": float(r["kenyamanan_jarak"]),
                "sumber_referensi": r.get("sumber_referensi", "").strip(),
            }
        except (KeyError, ValueError):
            continue

        if item["harga_otr"] <= 0 or item["konsumsi_bbm"] <= 0:
            continue
        cleaned.append(item)

    return cleaned


def load_dealers(path: Path = DEALER_CSV) -> list[dict[str, str]]:
    """Membaca data dealer resmi wilayah Banten."""
    rows = _read_csv_rows(path)
    cleaned: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for r in rows:
        nama = r.get("nama_dealer", "").strip()
        brand = r.get("brand", "").strip()
        if not nama or (nama, brand) in seen:
            continue
        seen.add((nama, brand))
        cleaned.append(
            {
                "nama_dealer": nama,
                "brand": brand,
                "kota": r.get("kota", "").strip(),
                "alamat": r.get("alamat", "").strip(),
                "kategori_dealer": r.get("kategori_dealer", "").strip(),
                "link_maps": r.get("link_maps", "").strip(),
            }
        )
    return cleaned


def load_scenarios(path: Path = SKENARIO_CSV) -> list[dict[str, Any]]:
    """Membaca skenario uji untuk evaluasi Baseline vs Improved."""
    rows = _read_csv_rows(path)
    scenarios: list[dict[str, Any]] = []
    for r in rows:
        scenarios.append(
            {
                "id_skenario": r["id_skenario"].strip(),
                "deskripsi_kasus": r["deskripsi_kasus"].strip(),
                "budget": float(r["budget"]),
                "jarak_km_hari": float(r["jarak_km_hari"]),
                "prioritas": r["prioritas"].strip(),
                "kategori_pref": r["kategori_pref"].strip(),
                "brand_pref": r["brand_pref"].strip(),
                "motor_ideal": r["motor_ideal"].strip(),
            }
        )
    return scenarios


def filter_motors(
    motors: list[dict[str, Any]],
    kategori: str = "Semua",
    brand: str = "Semua",
    budget_max: float | None = None,
    hard_budget_filter: bool = False,
) -> list[dict[str, Any]]:
    """Filter motor berdasarkan kategori, brand, dan opsional batas budget keras."""
    result = motors
    if kategori and kategori != "Semua":
        result = [m for m in result if m["kategori"].lower() == kategori.lower()]
    if brand and brand != "Semua":
        result = [m for m in result if m["brand"].lower() == brand.lower()]
    if hard_budget_filter and budget_max is not None:
        result = [m for m in result if m["harga_otr"] <= budget_max]
    return result


def filter_dealers(
    dealers: list[dict[str, str]],
    brand: str = "Semua",
    kota: str = "Semua",
) -> list[dict[str, str]]:
    """Filter daftar dealer resmi Banten berdasarkan brand & kota/kabupaten."""
    result = dealers
    if brand and brand != "Semua":
        result = [d for d in result if d["brand"].lower() == brand.lower()]
    if kota and kota != "Semua":
        result = [d for d in result if d["kota"].lower() == kota.lower()]
    return result


def compute_feature_ranges(motors: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    """Hitung nilai minimum dan maksimum tiap kolom numerik untuk normalisasi Min-Max."""
    ranges: dict[str, tuple[float, float]] = {}
    for col in NUMERIC_COLS:
        vals = [m[col] for m in motors]
        ranges[col] = (min(vals), max(vals)) if vals else (0.0, 1.0)
    return ranges


def normalize_minmax(value: float, vmin: float, vmax: float) -> float:
    """Normalisasi Min-Max ke rentang [0, 1]."""
    if vmax <= vmin:
        return 0.5
    norm = (value - vmin) / (vmax - vmin)
    return max(0.0, min(1.0, norm))


def estimate_monthly_fuel(
    jarak_km_hari: float,
    konsumsi_bbm: float,
    hari_kerja: int = HARI_KERJA_BULAN,
    harga_per_liter: float = HARGA_BBM_DEFAULT,
) -> dict[str, float]:
    """Estimasi konsumsi & biaya bensin per bulan (weekday)."""
    total_km = max(0.0, jarak_km_hari) * max(1, hari_kerja)
    liter = total_km / konsumsi_bbm if konsumsi_bbm > 0 else 0.0
    biaya = liter * harga_per_liter
    return {
        "total_km_bulan": round(total_km, 1),
        "liter_bulan": round(liter, 2),
        "biaya_bulan": round(biaya, 0),
    }


def simulate_installment(
    harga_otr: float,
    dp_persen: float = 20.0,
    tenor_bulan: int = 23,
    bunga_flat_tahunan: float = 14.0,
) -> dict[str, float]:
    """Kalkulator simulasi kredit/angsuran motor baru (bunga flat estimasi)."""
    dp_rp = harga_otr * (dp_persen / 100.0)
    pokok_hutang = max(0.0, harga_otr - dp_rp)
    total_bunga = pokok_hutang * (bunga_flat_tahunan / 100.0) * (tenor_bulan / 12.0)
    total_pinjaman = pokok_hutang + total_bunga
    angsuran = total_pinjaman / tenor_bulan if tenor_bulan > 0 else 0.0
    total_bayar = dp_rp + total_pinjaman
    return {
        "harga_otr": round(harga_otr, 0),
        "dp_rp": round(dp_rp, 0),
        "pokok_hutang": round(pokok_hutang, 0),
        "total_bunga": round(total_bunga, 0),
        "angsuran_bulan": round(angsuran, 0),
        "total_bayar": round(total_bayar, 0),
    }


def save_retained_case(case_data: dict[str, Any], path: Path = SAVED_CASES_CSV) -> None:
    """Tahap RETAIN dalam siklus CBR: menyimpan pilihan pengguna ke riwayat kasus CSV."""
    fieldnames = [
        "timestamp",
        "budget",
        "jarak_km_hari",
        "prioritas",
        "kategori_pref",
        "brand_pref",
        "kota_dealer",
        "motor_dipilih",
        "skor_kemiripan",
    ]
    file_exists = path.exists() and path.stat().st_size > 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: case_data.get(k, "") for k in fieldnames})


def format_rupiah(value: float) -> str:
    """Format angka ke string Rupiah Indonesia (contoh: Rp 19.380.000)."""
    return f"Rp {int(round(value)):,}".replace(",", ".")


def get_dataset_summary() -> dict[str, Any]:
    """Ringkasan kualitas dataset untuk ditampilkan di halaman Tentang Data & Tugas 02."""
    motors = load_motors()
    dealers = load_dealers()
    scenarios = load_scenarios()

    brand_counts: dict[str, int] = {}
    kategori_counts: dict[str, int] = {}
    for m in motors:
        brand_counts[m["brand"]] = brand_counts.get(m["brand"], 0) + 1
        kategori_counts[m["kategori"]] = kategori_counts.get(m["kategori"], 0) + 1

    dealer_by_brand: dict[str, int] = {}
    dealer_by_kota: dict[str, int] = {}
    for d in dealers:
        dealer_by_brand[d["brand"]] = dealer_by_brand.get(d["brand"], 0) + 1
        dealer_by_kota[d["kota"]] = dealer_by_kota.get(d["kota"], 0) + 1

    return {
        "total_motor": len(motors),
        "total_dealer": len(dealers),
        "total_skenario": len(scenarios),
        "brand_counts": brand_counts,
        "kategori_counts": kategori_counts,
        "dealer_by_brand": dealer_by_brand,
        "dealer_by_kota": dealer_by_kota,
        "min_harga": min(m["harga_otr"] for m in motors) if motors else 0,
        "max_harga": max(m["harga_otr"] for m in motors) if motors else 0,
    }
