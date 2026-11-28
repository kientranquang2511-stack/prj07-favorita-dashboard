# ĐỒ ÁN CAPSTONE PRJ-07: DỰ BÁO DOANH SỐ BÁN LẺ ĐA KÊNH CORPORACIÓN FAVORITA

- **Đơn vị đào tạo:** Bộ Tài chính — Trường Đại học Tài chính – Marketing — Khoa Khoa học Dữ liệu
- **Học phần:** Lập trình Python cho Khoa học Dữ liệu (`2631101190501`)
- **Giảng viên hướng dẫn:** ThS. Trần Mạnh Tường
- **Nhóm thực hiện:** Nhóm 23 — Lớp `25DDS01`
  - Trần Quang Kiên (MSSV: `2521001064`)
  - Nguyễn Kiêm Khánh (MSSV: `2521001063`)

---

## 1. Cấu trúc Thư mục Dự án

```text
./
├── data/
│   ├── raw/                        # 7 tệp CSV thô gốc của đề tài PRJ-07 (~120,6 MB)
│   └── processed/                  # 12 bảng .parquet sạch, high_peak_audit.csv, outlier_benchmark vs sensitivity_real, holiday_transferred_sensitivity, eda_pivot/corr, ML & error_bias_risk_summary
├── src/
│   ├── __init__.py
│   ├── config.py                   # Cấu hình đường dẫn tương đối (pathlib), MISSING_TOKENS, SHA-256 manifest
│   ├── validators.py               # Kiểm tra khóa lưới id, safe_merge, attach_holiday_flags (include_unknown_transferred) & schema (C01)
│   ├── data_loader.py              # Nạp 7 CSV (source_row_id), benchmark full vs chunk 100k & RSS cô lập (T01/W02)
│   ├── cleaner.py                  # Làm sạch 7 bảng thuần nhân quả: đỉnh >25k (kept_unverified_coldstart, kept_as_valid_peak, suspect_high_series), Synth/Real, 318 holidays
│   ├── eda_stats.py                # Kiểm định thống kê, HAC, FE S1–S3, Pivot/Corr, MW Unknown & Holm–Bonferroni H1–H6 (holm_multiple_testing.csv)
│   ├── features.py                 # Tạo 50 đặc trưng không rò rỉ (trễ >= 16 ngày tại origin_date, origin_checks.csv)
│   ├── models.py                   # LightGBM cat, RF _AdaptiveMaxSamplesPipeline, Paired Bootstrap CI (khóa wmae_weight > 0), CV, Holdout, Ablation & A/B
│   ├── visualizer.py               # Xuất bộ 13 biểu đồ 300 DPI chuẩn Storytelling with Data (gồm Executive Dashboard 2×2)
│   └── run_all.py                  # Script chạy trọn vẹn toàn bộ pipeline & chế độ hậu xử lý (--postprocess)
├── tests/
│   ├── test_pipeline.py            # Bộ 42 kiểm thử tự động pytest (Holm S01, Bootstrap S02, A/B S03, PDF/Manifest S09–S10, WS01, T01–T05, W02–W07, F01–F21)
│   └── test_dashboard.py           # Bộ 32 kiểm thử tự động pytest (Hòa vốn 3 kịch bản S04/popover, WS02 parity, 9 ca ROP, F01–F12, AppTest)
├── notebooks/
│   ├── 01_data_understanding_cleaning.ipynb  # Thực thi sạch kiểm toán & làm sạch (exit=0)
│   └── 02_eda_modeling_forecasting.ipynb     # Thực thi sạch EDA & mô hình (fig12 & Executive Dash, exit=0)
├── reports/
│   ├── evidence/                   # Bằng chứng: page_review.csv (150 DPI 45/45 PASS), final_acceptance.md, dashboard_qa.md, pytest_log.txt, session_30/
│   └── figures/                    # 13 biểu đồ PNG 300 DPI (fig01–fig12 + executive_dashboard.png) phục vụ báo cáo tiểu luận
├── Dashboard_app.py                # Ứng dụng Dashboard Streamlit độc lập (plotly_white, st.popover, ROP + Hòa vốn, Mục lục 8 hàm đầu tệp)
├── streamlit_app.py                # Lớp bọc tối ưu Cloud cho Streamlit Community Cloud (giữ nguyên Dashboard_app.py)
├── deploy_github.py                # Script đóng gói (.csv.gz < 95 MB, kèm src/) & đẩy bundle lên GitHub deploy repo
├── 2521001064_Nhom23_TieuLuan.qmd  # Mã nguồn báo cáo học thuật Quarto chuẩn §4.2 (Bìa UFM, Chương 1–5, Holm H1–H6, Bootstrap CI, Kohavi KPI, APA 7th)
├── 2521001064_Nhom23_TieuLuan.pdf  # Bản xuất PDF chính hoàn chỉnh chuẩn UFM (45 trang, 0 tràn lề, 0 lỗi font/crossref)
├── 2521001064_Nhom23_PhuLuc_FullCode.qmd # Mã nguồn tự động sinh Phụ lục Toàn văn 15/15 tệp Python (18.912 dòng)
├── 2521001064_Nhom23_PhuLuc_FullCode.pdf # Bản PDF Phụ lục Toàn văn 15/15 tệp không cắt đoạn (192 trang, font Consolas)
├── nhật ký làm việc.md             # Nhật ký làm việc xuyên suốt 30 phiên (chuẩn P–D–M–V & bảng hệ số đóng góp)
├── 2521001064_Nhom23_PRJ07.zip     # Gói nén nộp bài cuối cùng sạch cache (`ZIP_DEFLATED`, `< 100 MB`)
├── requirements.txt                # Danh sách thư viện cốt lõi
├── requirements-cloud.txt          # Danh sách thư viện gọn phục vụ deploy Streamlit Community Cloud
├── requirements-resolved.txt       # Danh sách khóa phiên bản môi trường thực tế (`pip freeze`)
└── README.md                       # Tài liệu hướng dẫn kiến trúc & vận hành
```

### Danh mục Artifact chính trong `data/processed/` & `reports/evidence/`

- **`data/processed/`:** `audit_summary.csv`, `audit_columns.csv`, `dropped_records.csv`, `ram_csv_read_benchmark.csv` (`full 721,23 MiB` vs `chunk_100k 142,45 MiB`, `-80,25%`), `ram_optimization.csv` (`benchmark_group` & RSS cô lập), `imputation_benchmark.csv`, `high_peak_audit.csv` (`4.713` dòng: `9` `kept_as_valid_peak`, `2` `kept_unverified_coldstart`, `261` impute), `outlier_benchmark.csv`, `outlier_sensitivity_real.csv`, `cleaning_stats.json`, `holiday_transferred_sensitivity.csv`, `holm_multiple_testing.csv` (`H1–H6`, `m=6, alpha=0,05`), `eda_pivot_type_family.csv`, `eda_numeric_corr.csv`, `promo_sensitivity.csv`, `eda_crosstabs.json`, `eda_summary.json`, `origin_checks.csv`, `cv_fold_metrics.csv`, `model_comparison.csv` (`LightGBM CV 0,43019 / Holdout 0,44751 / WMAE 75,776`), `paired_bootstrap_ci.csv` (`LightGBM vs Naive ΔRMSLE = -0,13702`, 95% CI `[-0,18181; -0,09831]`), `ml_sensitivity_checks.csv`, `feature_importance.csv`, `ablation_study.csv`, `ablation_fold_metrics.csv`, `target_imputation_ab.csv`, `error_breakdown.csv`, `error_breakdown_extended.csv`, `error_bias_risk_summary.csv` (`40` dòng gồm `store_family`), `predictions_test.csv` (`28.512` dòng, `12.564.463,86`), `modeling_summary.json`, `run_manifest.json`, cùng 12 tệp `.parquet`.
- **`reports/evidence/`:** `final_acceptance.md`, `dashboard_qa.md`, `page_review.csv` (`45/45` trang 150 DPI `PASS`), `run_all_log.txt`, `pytest_log.txt`, `session_30/`, `session_29/`, `session_28/`, `session_27/`, `session_24/`, `session_23/`, `session_22/`, `session_21/`.

---

## 2. Hướng dẫn Cài đặt & Thực thi (Windows)

### Bước 1: Cài đặt thư viện

```powershell
python -m pip install -r requirements.txt
```

### Bước 2: Chạy Pipeline / Hậu xử lý & Kiểm thử Tự động

Chạy trọn vẹn pipeline (Audit → Cleaning → EDA → ML → Figures) hoặc chạy nhanh hậu xử lý `R01–R02` (`--postprocess`, không huấn luyện lại 6 mô hình ML):

```powershell
python -B -m src.run_all
python -B -m src.run_all --postprocess
```

Chạy trọn bộ `74` kiểm thử tự động (`42` pipeline + `32` dashboard) gồm `S01–S10` (`Holm H1–H6`, `Paired Bootstrap CI`, `A/B`, `Hòa vốn 3 kịch bản`, `PDF/Manifest parity`), `WS01–WS02`, `T01–T05`, `W02–W07`, `F01–F21`, `origin_date` 8 cửa sổ, `E04`, `E05` & `Dashboard AppTest`:

```powershell
python -B -m pytest -p no:cacheprovider -v tests
```

Kiểm tra chất lượng mã nguồn (Cả Core lẫn `tests/` đạt `0` cảnh báo):

```powershell
ruff check --select E,W,F --line-length 120 src tests Dashboard_app.py streamlit_app.py deploy_github.py
pycodestyle --max-line-length=120 src tests Dashboard_app.py streamlit_app.py deploy_github.py
```

Hoặc chạy từng module riêng lẻ:

```powershell
python -m src.cleaner
python -m src.eda_stats
python -m src.models
python -m src.visualizer
```

### Bước 3: Truy cập Online hoặc Khởi chạy Dashboard Tương tác Độc lập

- **Truy cập trực tuyến (Streamlit Community Cloud):** https://kientranquang2511-stack-prj07-favorita-das-streamlit-app-lkklxz.streamlit.app/
- **Repository triển khai GitHub:** https://github.com/kientranquang2511-stack/prj07-favorita-dashboard

Hoặc khởi chạy cục bộ bằng một trong hai lệnh sau ngay tại thư mục gốc dự án:

```powershell
streamlit run Dashboard_app.py
```

Hoặc:

```powershell
python Dashboard_app.py
```

### Bước 4: Biên dịch Báo cáo Học thuật & Phụ lục Toàn văn PDF (Quarto + XeLaTeX)

```powershell
quarto render 2521001064_Nhom23_TieuLuan.qmd --to pdf
quarto render 2521001064_Nhom23_PhuLuc_FullCode.qmd --to pdf
```

---

## 3. Bản đồ Tra cứu Hàm Trọng yếu (`Dashboard_app.py` — Live Code Tracing & Đóng gói Nộp cuối)

- **Gói nộp cuối chuẩn:** `2521001064_Nhom23_PRJ07.zip` (nén `ZIP_DEFLATED`, `compresslevel=9`, `< 100 MB`, `0` tệp `.pyc`, `0` `__pycache__/`, `0` `*_files/`, kèm đủ `13` biểu đồ `300 DPI` gồm `executive_dashboard.png` và `74` kiểm thử `pytest`).
- **Định vị nhanh 8 cụm hàm cốt lõi trong `Dashboard_app.py` (đã ghim cả ở docstring đầu tệp):**

| STT | Tên Hàm trong `Dashboard_app.py` | Dòng | Vai trò Kỹ thuật Trọng tâm (Vấn đáp Trực tiếp) |
| :-: | :--- | :---: | :--- |
| 1 | `safe_dashboard_merge()` | `L613` | Kiểm định khóa PK/FK, chặn duplicate key quan hệ nhiều-một |
| 2 | `count_remaining_format_errors()` | `L661` | Tách lỗi định dạng vs kiểu/miền vs giá trị khuyết còn lại |
| 3 | `align_raw_and_clean_by_source_id()` | `L1186` | Căn chỉnh lineage `1-1` giữa bảng thô và bảng sạch qua `source_row_id` |
| 4 | `build_before_after_samples()` | `L1494` | Truy xuất mẫu Trước/Sau kèm lọc loại lỗi & phân trang |
| 5 | `build_pk_fk_audit_table()` | `L2577` | Kiểm toán 3 nhóm khóa (`PK` / `Candidate` / `FK`) trên 7 bảng |
| 6 | `compute_bq03_oil_stats()` & `format_bq03_oil_conclusion()` | `L3925` / `L3990` | Lọc `Inf` ở `pct_change()` & chuẩn hóa 4 nhánh kết luận BQ-03 |
| 7 | `compute_rop_metrics()` | `L4033` | Tính `ROP` với ràng buộc `P >= L`, biên `L=16` & tách nguồn $\sigma$ |
| 8 | `_render_bq01_section()` .. `_render_bq04_and_rop_section()` | `L4453`..`L4904` | 4 phân hệ phân tích trực quan `BQ-01`–`BQ-04`, `ROP` & Hòa vốn |
