"""Điểm khởi chạy toàn bộ pipeline đầu-cuối (Cleaning -> EDA -> ML -> 300 DPI Figures)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

if __name__ == "__main__" and not __package__:
    _root = str(Path(__file__).resolve().parent.parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)
    __package__ = "src"

from .cleaner import run_cleaning_pipeline
from .config import PROCESSED_DATA_DIR, PROJECT_ROOT, collect_source_checksums, compute_file_sha256
from .eda_stats import compute_holm_multiple_testing, run_eda_analysis
from .models import (
    compute_paired_bootstrap_ci,
    evaluate_suspect_10x_downstream_sensitivity,
    run_modeling_pipeline,
    run_target_imputation_ab,
)
from .visualizer import generate_all_figures, plot_13_executive_dashboard


def run_postprocess_pipeline() -> Dict[str, Any]:
    """R01–R02: Chạy hậu xử lý thống kê nhẹ (Holm-Bonferroni & Paired Cluster Bootstrap) không train lại ML."""
    t0 = time.perf_counter()
    print("=== POSTPROCESS (R01-R02): HOLM-BONFERRONI & PAIRED CLUSTER BOOTSTRAP CI ===")
    holm_df = compute_holm_multiple_testing(save_outputs=True)
    print("\n--- KIEM DINH DA KIEM DINH HOLM-BONFERRONI (H1-H6, alpha=0.05) ---")
    print(holm_df[["test_id", "m", "alpha", "p_raw", "p_adj", "reject"]].to_string(index=False))

    bootstrap_df = compute_paired_bootstrap_ci(val_df=None, n_boot=2000, seed=42, save_outputs=True)
    print("\n--- PAIRED CLUSTER BOOTSTRAP 95% CI (1.782 CUM, n_boot=2.000) ---")
    print(bootstrap_df.to_string(index=False))

    manifest_path = PROCESSED_DATA_DIR / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["generated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        manifest["source_code_checksums"] = collect_source_checksums()
        dash_p = PROJECT_ROOT / "Dashboard_app.py"
        if dash_p.exists():
            manifest["dashboard_release"] = {
                "version": "Session 30 (Master Release V5 Final Freeze)",
                "file": "Dashboard_app.py",
                "size_bytes": int(dash_p.stat().st_size),
                "sha256": compute_file_sha256(dash_p),
            }
        doc_sums = dict(manifest.get("deliverable_document_checksums", {}))
        sync_paths = set(doc_sums.keys()) | {
            "data/processed/holm_multiple_testing.csv",
            "data/processed/paired_bootstrap_ci.csv",
            "2521001064_Nhom23_TieuLuan.qmd",
            "2521001064_Nhom23_TieuLuan.pdf",
            "2521001064_Nhom23_PhuLuc_FullCode.qmd",
            "2521001064_Nhom23_PhuLuc_FullCode.pdf",
            "README.md",
            "nhật ký làm việc.md",
            "reports/evidence/final_acceptance.md",
            "reports/evidence/dashboard_qa.md",
            "reports/evidence/page_review.csv",
            "reports/evidence/session_30/lint_report.txt",
        }
        for rel in sorted(sync_paths):
            fp = PROJECT_ROOT / rel
            if fp.exists():
                doc_sums[rel] = {
                    "size_bytes": int(fp.stat().st_size),
                    "sha256": compute_file_sha256(fp),
                }
        manifest["deliverable_document_checksums"] = doc_sums
        tmp_manifest = manifest_path.with_suffix(".json.tmp")
        tmp_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"\nHOAN TAT POSTPROCESS TRONG {elapsed:.2f}s (0% RETRAIN ML).")
    return {"holm_df": holm_df, "bootstrap_df": bootstrap_df, "elapsed_sec": elapsed}


def main(argv: list[str] | None = None) -> None:
    """Thực thi trọn vẹn 4 giai đoạn chính hoặc chế độ hậu xử lý (--postprocess)."""
    parser = argparse.ArgumentParser(description="Điều phối pipeline PRJ-07")
    parser.add_argument(
        "--postprocess",
        action="store_true",
        help="Chỉ chạy hậu xử lý R01 (Holm-Bonferroni) & R02 (Paired Bootstrap CI), giữ nguyên dữ liệu sạch & ML.",
    )
    args = parser.parse_args(argv)
    if args.postprocess:
        run_postprocess_pipeline()
        return

    t0 = time.perf_counter()
    print("=== GIAI DOAN 1: KIEM TOAN & LAM SACH 7 BANG DU LIEU ===")
    clean_res = run_cleaning_pipeline(save_parquet=True, verbose=True)
    print(clean_res["audit_tables"].to_string(index=False))
    print("\n--- TOI UU RAM, RSS CO LAP & PEAK RSS (W02) ---")
    print(clean_res["ram_summary"].to_string(index=False))
    print("Process resource profile:", clean_res["process_profile"])
    if "high_peak_audit" in clean_res:
        hp = clean_res["high_peak_audit"]
        print("\n--- KIEM TOAN DINH DOANH SO > 25.000 (W03) ---")
        print(hp["quality_flag"].value_counts().to_dict())
    print("\n--- THUC NGHIEM MASK-AND-RECOVER ---")
    print(clean_res["imputation_benchmark"].to_string(index=False))
    print("\n--- BENCHMARK NGOAI LAI SYNTHETIC (W04) ---")
    print(clean_res["outlier_benchmark"].to_string(index=False))
    if "outlier_sensitivity_real" in clean_res:
        print("\n--- PHAN TICH DO NHAY DU LIEU THAT 8x-25x (W04) ---")
        print(clean_res["outlier_sensitivity_real"].to_string(index=False))

    print("\n=== GIAI DOAN 2: PHAN TICH THONG KE & HOI QUY EDA (BQ-01, BQ-02, BQ-03) ===")
    eda_res = run_eda_analysis(master=clean_res["master"], save_outputs=True)
    print("BQ-01:", eda_res["summary"]["bq01"])
    print("BQ-02:", eda_res["summary"]["bq02"])
    print("\n--- PIVOT TYPE x TOP 10 FAMILY & NUMERIC CORR (W06) ---")
    print(eda_res["bq02"]["pivot_type_family_df"].to_string(index=False))
    print(eda_res["bq02"]["numeric_corr_df"].to_string(index=False))
    print("\n--- KICH BAN DO NHAY KHUYEN MAI S1 / S2 / S3 (G04) ---")
    print(eda_res["bq02"]["promo_sensitivity_df"].to_string(index=False))
    print("BQ-03:", eda_res["summary"]["bq03"])

    del clean_res

    print("\n=== GIAI DOAN 3: HUAN LUYEN & DANH GIA MO HINH ML (BQ-04) ===")
    ml_res = run_modeling_pipeline(save_outputs=True, verbose=True)
    print(ml_res["comparison"].to_string(index=False))
    print("\n--- PHAN RA SAI SO HOLDOUT ---")
    print(ml_res["error_breakdown"].head(12).to_string(index=False))
    print("\n--- TOP 5 CUA HANG CO |BIAS| CAO NHAT (G08 / F21) ---")
    ext_st = ml_res["error_breakdown_extended"]
    print(
        ext_st[ext_st["group_type"] == "store_nbr"]
        .assign(_abs=lambda d: d["Bias"].abs())
        .sort_values("_abs", ascending=False)
        .head(5)
        .drop(columns=["_abs"])
        .to_string(index=False)
    )
    print("\n--- DOI CHUNG RF_50 & DUAN SMEARING (F18 / F20) ---")
    print(ml_res["sensitivity_checks"].to_string(index=False))
    print("\n--- KIEM CHUNG KHA DUNG ORIGIN_DATE (G09b) ---")
    chk_cols = ["feature_group", "n_features", "causal_cutoff_source_date", "invariance_verified"]
    print(ml_res["origin_checks"][chk_cols].to_string(index=False))
    print("\n--- ABLATION STUDY X01 (3-FOLD CV LIGHTGBM) ---")
    print(ml_res["ablation_study"].to_string(index=False))
    print("\n--- DOI CHUNG A/B NHAN NOI SUY (F03 / E04) ---")
    ab_res = run_target_imputation_ab(save_outputs=True, verbose=True)
    print(ab_res.to_string(index=False))
    print("\n--- DO NHAY DOWNSTREAM IS_SUSPECT_10X LEN FE_BETA & CV (T03) ---")
    sens_t03 = evaluate_suspect_10x_downstream_sensitivity(save_outputs=True, verbose=True)
    print(sens_t03.to_string(index=False))
    print("ML Summary:", ml_res["summary"])

    print("\n=== GIAI DOAN 4: XUAT 13 BIEU DO 300 DPI (GOM EXECUTIVE DASHBOARD) ===")
    figs = generate_all_figures()
    if not any(p.name == "executive_dashboard.png" for p in figs):
        figs.append(plot_13_executive_dashboard())
    for p in figs:
        print(f"  + {p.name} ({p.stat().st_size // 1024} KB)")

    print(f"\nHOAN TAT TOAN BO PIPELINE TRONG {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
