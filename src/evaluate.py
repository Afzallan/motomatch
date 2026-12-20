"""
Modul Evaluasi Model (Tugas 04: Baseline vs Improved)
Membandingkan:
- Baseline: CBR Bobot Statis (tanpa Fuzzy Logic)
- Improved: Fuzzy Logic Dynamic Weighting + CBR

Menghasilkan:
- outputs/evaluasi_hasil.csv
- outputs/evaluasi_ringkasan.json
- outputs/evaluasi_perbandingan.svg (bisa langsung dibuka di browser / slide)
- outputs/evaluasi_perbandingan.png (opsional jika matplotlib terpasang)
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.cbr_engine import recommend_motors
from src.preprocessing import load_motors, load_scenarios

OUT_DIR = BASE_DIR / "outputs"


def _evaluate_mode(
    motors: list[dict[str, Any]],
    scenarios: list[dict[str, Any]],
    use_fuzzy: bool,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    details: list[dict[str, Any]] = []
    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    mrr_sum = 0.0
    budget_ok_slots = 0
    total_slots = 0
    t0 = time.perf_counter()

    for sc in scenarios:
        res = recommend_motors(
            motors=motors,
            budget_max=sc["budget"],
            jarak_km_hari=sc["jarak_km_hari"],
            prioritas=sc["prioritas"],
            kategori=sc["kategori_pref"],
            brand=sc["brand_pref"],
            top_n=5,
            use_fuzzy=use_fuzzy,
            strict_budget=False,
        )
        recs = res["recommendations"]
        rec_names = [r["nama_motor"] for r in recs]
        ideal = sc["motor_ideal"]

        rank = rec_names.index(ideal) + 1 if ideal in rec_names else None
        hit1 = 1 if rank == 1 else 0
        hit3 = 1 if (rank is not None and rank <= 3) else 0
        hit5 = 1 if (rank is not None and rank <= 5) else 0
        rr = (1.0 / rank) if rank is not None else 0.0

        top3 = recs[:3]
        ok_budget = sum(1 for r in top3 if r["masuk_budget"])
        budget_ok_slots += ok_budget
        total_slots += len(top3)

        top1_hits += hit1
        top3_hits += hit3
        top5_hits += hit5
        mrr_sum += rr

        details.append(
            {
                "id_skenario": sc["id_skenario"],
                "motor_ideal": ideal,
                "prediksi_top1": rec_names[0] if rec_names else "-",
                "top3": " | ".join(rec_names[:3]),
                "rank_ideal": rank if rank is not None else ">5",
                "hit_top1": hit1,
                "hit_top3": hit3,
                "hit_top5": hit5,
                "budget_ok_top3": f"{ok_budget}/{len(top3)}",
                "skor_top1": recs[0]["skor_persen"] if recs else 0.0,
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n = max(1, len(scenarios))
    summary = {
        "top1_accuracy": round((top1_hits / n) * 100.0, 2),
        "hit_rate_at_3": round((top3_hits / n) * 100.0, 2),
        "hit_rate_at_5": round((top5_hits / n) * 100.0, 2),
        "mrr": round(mrr_sum / n, 4),
        "kesesuaian_budget_top3": round((budget_ok_slots / max(1, total_slots)) * 100.0, 2),
        "waktu_total_ms": round(elapsed_ms, 2),
        "total_skenario": len(scenarios),
    }
    return details, summary


def _write_svg_chart(
    baseline: dict[str, float],
    improved: dict[str, float],
    out_path: Path,
) -> None:
    """Membuat grafik batang perbandingan SVG tajam tanpa dependency eksternal."""
    metrics = [
        ("Top-1 Accuracy (%)", baseline["top1_accuracy"], improved["top1_accuracy"]),
        ("Hit Rate@3 (%)", baseline["hit_rate_at_3"], improved["hit_rate_at_3"]),
        ("Hit Rate@5 (%)", baseline["hit_rate_at_5"], improved["hit_rate_at_5"]),
        ("Budget Match@3 (%)", baseline["kesesuaian_budget_top3"], improved["kesesuaian_budget_top3"]),
        ("MRR (x100)", round(baseline["mrr"] * 100, 1), round(improved["mrr"] * 100, 1)),
    ]

    width, height = 860, 420
    margin_l, margin_r, margin_t, margin_b = 70, 40, 82, 76
    chart_w = width - margin_l - margin_r
    chart_h = height - margin_t - margin_b

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="14"/>',
        '<text x="70" y="38" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="20" font-weight="700">Evaluasi Model: Baseline vs Improved (Fuzzy Logic + CBR)</text>',
        '<text x="70" y="60" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="13">25 Skenario Uji Pengguna Wilayah Banten • Dataset 61 Motor Baru Resmi</text>',
        # Legend
        '<rect x="595" y="26" width="14" height="14" fill="#64748b" rx="3"/>',
        '<text x="615" y="38" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="12">Baseline (Statis)</text>',
        '<rect x="720" y="26" width="14" height="14" fill="#84cc16" rx="3"/>',
        '<text x="740" y="38" fill="#f8fafc" font-family="Segoe UI, Arial, sans-serif" font-size="12">Improved (Fuzzy+CBR)</text>',
    ]

    # Grid lines 0..100
    for pct in range(0, 101, 20):
        y = margin_t + chart_h - (pct / 100.0) * chart_h
        lines.append(
            f'<line x1="{margin_l}" y1="{y:.1f}" x2="{width - margin_r}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{margin_l - 12}" y="{y + 4:.1f}" text-anchor="end" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="11">{pct}</text>'
        )

    group_w = chart_w / len(metrics)
    bar_w = min(44.0, group_w * 0.30)

    for idx, (label, b_val, i_val) in enumerate(metrics):
        cx = margin_l + idx * group_w + group_w / 2.0
        b_h = (max(0.0, min(100.0, b_val)) / 100.0) * chart_h
        i_h = (max(0.0, min(100.0, i_val)) / 100.0) * chart_h
        bx = cx - bar_w - 4
        ix = cx + 4
        by = margin_t + chart_h - b_h
        iy = margin_t + chart_h - i_h

        lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{b_h:.1f}" fill="#64748b" rx="5"/>')
        lines.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 6:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="600">{b_val:.1f}</text>')

        lines.append(f'<rect x="{ix:.1f}" y="{iy:.1f}" width="{bar_w:.1f}" height="{i_h:.1f}" fill="#84cc16" rx="5"/>')
        lines.append(f'<text x="{ix + bar_w/2:.1f}" y="{iy - 6:.1f}" text-anchor="middle" fill="#d9f99d" font-family="Segoe UI, Arial, sans-serif" font-size="11" font-weight="700">{i_val:.1f}</text>')

        lines.append(
            f'<text x="{cx:.1f}" y="{margin_t + chart_h + 24}" text-anchor="middle" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="12">{label}</text>'
        )

    lines.append(
        f'<text x="{margin_l}" y="{height - 18}" fill="#64748b" font-family="Segoe UI, Arial, sans-serif" font-size="11">Catatan: MRR dikali 100 agar sebanding pada skala 0–100.</text>'
    )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _try_write_png_chart(
    baseline: dict[str, float],
    improved: dict[str, float],
    out_path: Path,
) -> bool:
    """Membuat PNG menggunakan matplotlib jika library tersedia."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return False

    labels = ["Top-1 Acc\n(%)", "Hit Rate@3\n(%)", "Hit Rate@5\n(%)", "Budget Match@3\n(%)", "MRR\n(x100)"]
    base_vals = [
        baseline["top1_accuracy"],
        baseline["hit_rate_at_3"],
        baseline["hit_rate_at_5"],
        baseline["kesesuaian_budget_top3"],
        round(baseline["mrr"] * 100, 1),
    ]
    imp_vals = [
        improved["top1_accuracy"],
        improved["hit_rate_at_3"],
        improved["hit_rate_at_5"],
        improved["kesesuaian_budget_top3"],
        round(improved["mrr"] * 100, 1),
    ]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    b1 = ax.bar(x - w / 2, base_vals, w, label="Baseline (CBR Statis)", color="#64748b")
    b2 = ax.bar(x + w / 2, imp_vals, w, label="Improved (Fuzzy + CBR)", color="#84cc16")
    ax.bar_label(b1, fmt="%.1f", color="#cbd5e1", fontsize=9, padding=3)
    ax.bar_label(b2, fmt="%.1f", color="#d9f99d", fontsize=9, padding=3)

    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#e2e8f0")
    ax.tick_params(axis="y", colors="#94a3b8")
    ax.set_title("Evaluasi Model: Baseline vs Improved (25 Skenario Banten)", color="#f8fafc", fontsize=13, pad=14)
    ax.grid(axis="y", color="#1e293b", linestyle="--", alpha=0.8)
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    for spine in ax.spines.values():
        spine.set_color("#334155")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return True


def run_evaluation(save_files: bool = True) -> dict[str, Any]:
    motors = load_motors()
    scenarios = load_scenarios()

    base_details, base_summary = _evaluate_mode(motors, scenarios, use_fuzzy=False)
    imp_details, imp_summary = _evaluate_mode(motors, scenarios, use_fuzzy=True)

    combined_rows: list[dict[str, Any]] = []
    for b, i in zip(base_details, imp_details):
        combined_rows.append(
            {
                "id_skenario": b["id_skenario"],
                "motor_ideal": b["motor_ideal"],
                "baseline_top1": b["prediksi_top1"],
                "baseline_rank": b["rank_ideal"],
                "baseline_hit3": b["hit_top3"],
                "improved_top1": i["prediksi_top1"],
                "improved_rank": i["rank_ideal"],
                "improved_hit3": i["hit_top3"],
                "improved_skor_top1": i["skor_top1"],
                "improved_budget_ok_top3": i["budget_ok_top3"],
            }
        )

    result = {
        "baseline": base_summary,
        "improved": imp_summary,
        "delta": {
            "top1_accuracy": round(imp_summary["top1_accuracy"] - base_summary["top1_accuracy"], 2),
            "hit_rate_at_3": round(imp_summary["hit_rate_at_3"] - base_summary["hit_rate_at_3"], 2),
            "hit_rate_at_5": round(imp_summary["hit_rate_at_5"] - base_summary["hit_rate_at_5"], 2),
            "mrr": round(imp_summary["mrr"] - base_summary["mrr"], 4),
            "kesesuaian_budget_top3": round(
                imp_summary["kesesuaian_budget_top3"] - base_summary["kesesuaian_budget_top3"], 2
            ),
        },
        "rows": combined_rows,
    }

    if save_files:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        csv_path = OUT_DIR / "evaluasi_hasil.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(combined_rows[0].keys()))
            writer.writeheader()
            writer.writerows(combined_rows)

        json_path = OUT_DIR / "evaluasi_ringkasan.json"
        json_path.write_text(
            json.dumps({k: result[k] for k in ("baseline", "improved", "delta")}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        _write_svg_chart(base_summary, imp_summary, OUT_DIR / "evaluasi_perbandingan.svg")
        _try_write_png_chart(base_summary, imp_summary, OUT_DIR / "evaluasi_perbandingan.png")

    return result


if __name__ == "__main__":
    res = run_evaluation(save_files=True)
    print("=== RINGKASAN EVALUASI (25 SKENARIO BANTEN) ===")
    print("Baseline (CBR Statis):", json.dumps(res["baseline"], ensure_ascii=False))
    print("Improved (Fuzzy+CBR) :", json.dumps(res["improved"], ensure_ascii=False))
    print("Peningkatan (Delta)  :", json.dumps(res["delta"], ensure_ascii=False))
    print("\nDetail per skenario:")
    for r in res["rows"]:
        print(
            f"{r['id_skenario']} | ideal={r['motor_ideal']:<28} "
            f"| base={str(r['baseline_rank']):>2} | imp={str(r['improved_rank']):>2} "
            f"| top1={r['improved_top1']}"
        )
