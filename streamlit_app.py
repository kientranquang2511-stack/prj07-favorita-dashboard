"""Cloud entrypoint cho Streamlit Community Cloud (giữ nguyên Dashboard_app.py).

Chức năng:
1. Giải nén tự động data/raw/23_2521001064_PRJ07_TranQuangKien6.csv.gz nếu tệp CSV gốc chưa có trên đĩa.
2. Tối ưu RAM cho Chế độ 3 bằng cách đọc thống kê bảng thô từ audit_summary.csv khi đã có Parquet sạch,
   tránh nạp toàn bộ 3.000.888 dòng chuỗi Python vào RAM nếu người dùng chưa mở Chế độ Audit/Cleaning bảng train.
"""

from __future__ import annotations

import gc
import gzip
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
TRAIN_CSV = APP_DIR / "data" / "raw" / "23_2521001064_PRJ07_TranQuangKien6.csv"
TRAIN_GZ = APP_DIR / "data" / "raw" / "23_2521001064_PRJ07_TranQuangKien6.csv.gz"


def ensure_train_csv_extracted() -> None:
    """Giải nén nguyên tử train CSV từ .csv.gz khi chạy trên môi trường GitHub/Cloud."""
    if TRAIN_CSV.exists() or not TRAIN_GZ.exists():
        return
    tmp_path = TRAIN_CSV.with_suffix(".csv.tmp")
    with gzip.open(TRAIN_GZ, "rb") as f_in, open(tmp_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out, length=4 * 1024 * 1024)
    os.replace(tmp_path, TRAIN_CSV)


# Giải nén trước khi import/khởi chạy Dashboard_app.main() để không gọi lệnh st.* trước st.set_page_config
ensure_train_csv_extracted()

import Dashboard_app as dashboard  # noqa: E402


@st.cache_data(show_spinner=False, max_entries=8)
def _load_small_raw_cached(key: str) -> pd.DataFrame:
    return pd.read_csv(dashboard.find_csv_path(key), dtype=str, keep_default_na=False)


@st.cache_data(show_spinner=False, max_entries=1, ttl=90)
def _load_large_raw_cached(key: str) -> pd.DataFrame:
    return pd.read_csv(dashboard.find_csv_path(key), dtype=str, keep_default_na=False)


def _optimized_load_raw_table_cached(key: str) -> pd.DataFrame:
    """Giới hạn cache ngắn cho bảng train 3M dòng để giữ mức RAM an toàn trên Streamlit Cloud."""
    if key == "train":
        df = _load_large_raw_cached(key)
        gc.collect()
        return df
    return _load_small_raw_cached(key)


@st.cache_data(show_spinner="Đang nạp bảng dữ liệu tối ưu RAM...")
def _optimized_load_clean_table_cached(key: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Đọc bảng sạch Parquet và tra cứu thông số thô từ audit_summary.csv để tránh load thừa train CSV."""
    pq_file = dashboard.processed_path(f"{key}_clean.parquet")
    audit_file = dashboard.processed_path("audit_summary.csv")
    if pq_file.exists() and audit_file.exists():
        df_clean = pd.read_parquet(pq_file)
        clean_mb = round(float(df_clean.memory_usage(deep=True).sum()) / (1024 ** 2), 3)
        audit_df = pd.read_csv(audit_file)
        row = audit_df.loc[audit_df["table_key"] == key]
        if len(row) > 0:
            raw_rows = int(row.iloc[0]["rows"])
            raw_mb = round(float(row.iloc[0]["ram_raw_mb"]), 3)
            return df_clean, {
                "raw_rows": raw_rows,
                "clean_rows": len(df_clean),
                "ram_raw_mb": raw_mb,
                "ram_clean_mb": clean_mb,
                "ram_saved_pct": round(100.0 * (raw_mb - clean_mb) / max(raw_mb, 1e-9), 2),
                "source": "Parquet Cache",
            }
    return dashboard._orig_load_clean_table_cached(key)


if not hasattr(dashboard, "_orig_load_clean_table_cached"):
    dashboard._orig_load_clean_table_cached = dashboard.load_clean_table_cached
dashboard.load_raw_table_cached = _optimized_load_raw_table_cached
dashboard.load_clean_table_cached = _optimized_load_clean_table_cached


if __name__ == "__main__":
    dashboard.main()
