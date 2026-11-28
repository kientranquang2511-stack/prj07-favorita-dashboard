"""Nạp dữ liệu thô, kiểm toán chất lượng đa tầng (Audit) và tối ưu bộ nhớ (Downcasting)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]

from .config import (
    COMMA_DECIMAL_REGEX,
    DASH_DATE_REGEX,
    MISSING_TOKENS,
    RAW_DISPLAY_NAMES,
    RAW_FILENAMES,
    SLASH_DATE_REGEX,
    UNIT_NOISE_REGEX,
    resolve_raw_file,
)
from .validators import MEASUREMENT_SENTINEL_COLS

# Các cụm ký tự bị cắt cụt đã phát hiện khi khảo sát thực chứng
TRUNCATED_VALUES = {
    "NATION",
    "REGION",
    "ADDITION",
    "SCHOOL AND OFFICE SUPPLI",
    "PLAYERS AND ELECTRONI",
}

NUMERIC_COLS = {"id", "store_nbr", "sales", "onpromotion", "dcoilwtico", "transactions", "cluster"}
DATE_COLS = {"date"}
TEXT_COLS = {"type", "locale", "locale_name", "description", "city", "state", "family", "transferred"}

# Ngưỡng tham chiếu tự nhiên hợp lý để đếm ngoại lai nhân 10x–1000x khi kiểm toán thô
RAW_OUTLIER_BOUNDS: Dict[str, float] = {
    "dcoilwtico": 200.0,       # Giá dầu WTI thực tế 2013–2017 trong khoảng 26–111 USD
    "transactions": 10_000.0,  # Lượt khách/ngày tối đa thực tế ~8.359
    "sales": 25_000.0,         # Doanh số theo (cửa hàng, ngành hàng)/ngày ngoại trừ lỗi 100x-1000x
    "onpromotion": 500.0,      # Số SKU khuyến mãi hợp lệ
    "cluster": 20.0,           # Cụm cửa hàng chuẩn 1..17
}


def load_raw_table(key: str) -> pd.DataFrame:
    """Đọc tệp CSV thô dưới dạng chuỗi và gắn cột định danh bất biến source_row_id."""
    path = resolve_raw_file(key)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["source_row_id"] = np.arange(len(df), dtype=np.int32)
    return df


def load_default_table(key: str) -> pd.DataFrame:
    """Đọc tệp CSV bằng cơ chế mặc định của Pandas nhằm so sánh NaN mặc định vs khuyết thực tế."""
    path = resolve_raw_file(key)
    return pd.read_csv(path, low_memory=False)


def strip_unit_and_parse_numeric(series: pd.Series) -> pd.Series:
    """Bóc tách đơn vị tiền tệ/khối lượng và dấu phẩy thập phân để ép sang số thực."""
    s = series.astype(str).str.strip()
    s = s.where(~s.isin(MISSING_TOKENS), np.nan)
    s = s.str.replace(UNIT_NOISE_REGEX, "", regex=True)
    s = s.str.replace(",", ".", regex=False).str.strip()
    s = s.where(~s.isin(MISSING_TOKENS), np.nan)
    return pd.to_numeric(s, errors="coerce")


def audit_column(
    series: pd.Series,
    col_name: str,
    default_series: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Kiểm toán chi tiết 6 nhóm dị tật cho một cột dữ liệu thô."""
    n = len(series)
    s_raw = series.astype(str)
    s_strip = s_raw.str.strip()

    default_na = int(default_series.isna().sum()) if default_series is not None else 0
    is_missing = s_strip.isin(MISSING_TOKENS)
    actual_missing = int(is_missing.sum())

    # Thống kê phân rã từng token khuyết ẩn
    non_empty_vc = s_strip[is_missing].value_counts()
    token_breakdown: Dict[str, int] = {str(k): int(v) for k, v in non_empty_vc.items()}

    extra_ws = int((s_raw != s_strip).sum())
    unit_noise = int(s_strip.str.contains(r"(?:VND|USD|đ|kg|%)", case=False, regex=True, na=False).sum())
    comma_decimal = int(s_strip.str.match(COMMA_DECIMAL_REGEX, na=False).sum())

    slash_dates = 0
    dash_dates = 0
    if col_name in DATE_COLS:
        slash_dates = int(s_strip.str.match(SLASH_DATE_REGEX, na=False).sum())
        dash_dates = int(s_strip.str.match(DASH_DATE_REGEX, na=False).sum())

    truncations = 0
    case_variants = 0
    if col_name in TEXT_COLS:
        valid_text = s_strip[~is_missing]
        upper_vals = valid_text.str.upper()
        truncations = int(upper_vals.isin(TRUNCATED_VALUES).sum())
        # Số nhãn phân mảnh dư thừa do khác hoa/thường hoặc khoảng trắng
        raw_unique = int(s_raw[~is_missing].nunique())
        norm_unique = int(upper_vals.nunique())
        case_variants = max(0, raw_unique - norm_unique)

    sentinel_m1 = 0
    sentinel_9999 = 0
    negative_other = 0
    extreme_outliers = 0
    if col_name in MEASUREMENT_SENTINEL_COLS:
        if col_name == "transferred":
            sentinel_m1 = int((s_strip == "-1").sum())
            sentinel_9999 = int((s_strip == "9999").sum())
        else:
            nums = strip_unit_and_parse_numeric(s_strip)
            sentinel_m1 = int((nums == -1).sum())
            sentinel_9999 = int((nums == 9999).sum())
            negative_other = int(((nums < 0) & (nums != -1)).sum())
            bound = RAW_OUTLIER_BOUNDS.get(col_name)
            if bound is not None:
                extreme_outliers = int(((nums > bound) & (nums != 9999)).sum())

    return {
        "column": col_name,
        "rows": n,
        "default_na": default_na,
        "default_na_pct": round(100.0 * default_na / max(n, 1), 2),
        "actual_missing": actual_missing,
        "actual_missing_pct": round(100.0 * actual_missing / max(n, 1), 2),
        "hidden_missing_gap": max(0, actual_missing - default_na),
        "missing_tokens": token_breakdown,
        "extra_whitespace": extra_ws,
        "slash_dates": slash_dates,
        "dash_dates": dash_dates,
        "unit_noise": unit_noise,
        "comma_decimal": comma_decimal,
        "truncations": truncations,
        "case_fragmentation": case_variants,
        "sentinel_minus1": sentinel_m1,
        "sentinel_9999": sentinel_9999,
        "negative_anomaly": negative_other,
        "extreme_outliers": extreme_outliers,
    }


def _compute_collision_count(key: str, df_raw: pd.DataFrame) -> Tuple[int, int]:
    """Đo lường số dòng trùng hoàn toàn (exact) và va chạm khóa tự nhiên (pseudo-duplicates)."""
    raw_data_cols = [c for c in df_raw.columns if c != "source_row_id"]
    exact_dups = int(df_raw[raw_data_cols].duplicated().sum())
    if key in ("train", "test"):
        d_str = df_raw["date"].str.strip()
        d_clean = pd.to_datetime(
            d_str.where(~d_str.isin(MISSING_TOKENS), np.nan).str.replace("/", "-", regex=False),
            errors="coerce",
        )
        s_clean = pd.to_numeric(df_raw["store_nbr"].str.strip(), errors="coerce")
        f_strip = df_raw["family"].str.strip()
        collisions = int(
            pd.DataFrame({"d": d_clean, "s": s_clean, "f": f_strip})
            .duplicated(subset=["d", "s", "f"])
            .sum()
        )
        return exact_dups, collisions
    if key == "transactions":
        d_str = df_raw["date"].str.strip()
        d_clean = pd.to_datetime(
            d_str.where(~d_str.isin(MISSING_TOKENS), np.nan).str.replace("/", "-", regex=False),
            errors="coerce",
        )
        s_clean = pd.to_numeric(df_raw["store_nbr"].str.strip(), errors="coerce")
        collisions = int(pd.DataFrame({"d": d_clean, "s": s_clean}).duplicated().sum())
        return exact_dups, collisions
    if key == "oil":
        d_str = df_raw["date"].str.strip()
        d_clean = pd.to_datetime(
            d_str.where(~d_str.isin(MISSING_TOKENS), np.nan).str.replace("/", "-", regex=False),
            errors="coerce",
        )
        collisions = int(d_clean.duplicated().sum())
        return exact_dups, collisions
    return exact_dups, 0


def audit_table(key: str) -> Dict[str, Any]:
    """Kiểm toán toàn diện 1 bảng dữ liệu (mức bảng + chi tiết từng cột)."""
    df_raw = load_raw_table(key)
    df_def = load_default_table(key)
    data_cols = [c for c in df_raw.columns if c != "source_row_id"]
    col_audits: List[Dict[str, Any]] = [
        audit_column(df_raw[c], c, df_def[c] if c in df_def.columns else None)
        for c in data_cols
    ]
    exact_dups, key_collisions = _compute_collision_count(key, df_raw)
    ram_raw_mb = round(float(df_raw[data_cols].memory_usage(deep=True).sum()) / (1024 ** 2), 3)

    return {
        "key": key,
        "display_name": RAW_DISPLAY_NAMES[key],
        "filename": RAW_FILENAMES[key],
        "rows": int(df_raw.shape[0]),
        "cols": int(len(data_cols)),
        "ram_raw_mb": ram_raw_mb,
        "exact_duplicates": exact_dups,
        "key_collisions": key_collisions,
        "columns": col_audits,
    }


def audit_all_tables() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chạy kiểm toán trên cả 7 tệp CSV, trả về (bảng tóm tắt 7 tệp, bảng chi tiết theo từng cột)."""
    table_rows: List[Dict[str, Any]] = []
    col_rows: List[Dict[str, Any]] = []

    for key in RAW_FILENAMES:
        res = audit_table(key)
        cols = res["columns"]
        table_rows.append({
            "table_key": key,
            "file_name": res["filename"],
            "rows": res["rows"],
            "cols": res["cols"],
            "ram_raw_df_mb": res["ram_raw_mb"],
            "ram_raw_mb": res["ram_raw_mb"],
            "total_default_na": sum(c["default_na"] for c in cols),
            "total_actual_missing": sum(c["actual_missing"] for c in cols),
            "hidden_missing_gap": sum(c["hidden_missing_gap"] for c in cols),
            "slash_dates": sum(c["slash_dates"] for c in cols),
            "unit_noise": sum(c["unit_noise"] for c in cols),
            "comma_decimal": sum(c["comma_decimal"] for c in cols),
            "extra_whitespace": sum(c["extra_whitespace"] for c in cols),
            "truncations": sum(c["truncations"] for c in cols),
            "sentinels_m1_9999": sum(c["sentinel_minus1"] + c["sentinel_9999"] for c in cols),
            "negative_anomaly": sum(c["negative_anomaly"] for c in cols),
            "extreme_outliers": sum(c["extreme_outliers"] for c in cols),
            "exact_duplicates": res["exact_duplicates"],
            "key_collisions": res["key_collisions"],
        })
        for c in cols:
            col_rows.append({"table_key": key, **c})

    return pd.DataFrame(table_rows), pd.DataFrame(col_rows)


def optimize_dtypes(
    df: pd.DataFrame,
    cat_threshold: float = 0.2,
    exclude_cat: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Tối ưu kiểu dữ liệu (Downcasting số nguyên/thực và chuyển category) để giảm RAM."""
    exclude = set(exclude_cat or [])
    mem_before = float(df.memory_usage(deep=True).sum()) / (1024 ** 2)
    out = df.copy()

    for col in out.columns:
        s = out[col]
        if col == "source_row_id":
            out[col] = s.astype(np.int32)
            continue
        if pd.api.types.is_integer_dtype(s) and not pd.api.types.is_bool_dtype(s):
            c_min, c_max = int(s.min()), int(s.max())
            if c_min >= 0:
                if c_max <= 255:
                    out[col] = s.astype(np.uint8)
                elif c_max <= 65_535:
                    out[col] = s.astype(np.uint16)
                elif c_max <= 4_294_967_295:
                    out[col] = s.astype(np.uint32)
            else:
                if -128 <= c_min and c_max <= 127:
                    out[col] = s.astype(np.int8)
                elif -32_768 <= c_min and c_max <= 32_767:
                    out[col] = s.astype(np.int16)
                elif -2_147_483_648 <= c_min and c_max <= 2_147_483_647:
                    out[col] = s.astype(np.int32)
        elif pd.api.types.is_float_dtype(s):
            out[col] = s.astype(np.float32)
        elif pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            if col not in exclude and len(out) > 0:
                nunique_ratio = s.nunique(dropna=True) / len(out)
                if nunique_ratio <= cat_threshold:
                    out[col] = s.astype("category")

    mem_after = float(out.memory_usage(deep=True).sum()) / (1024 ** 2)
    reduction_pct = round(100.0 * (mem_before - mem_after) / max(mem_before, 1e-9), 2)
    return out, {
        "ram_before_mb": round(mem_before, 3),
        "ram_clean_df_mb": round(mem_after, 3),
        "ram_after_mb": round(mem_after, 3),
        "ram_saved_mb": round(mem_before - mem_after, 3),
        "df_ram_saved_pct": reduction_pct,
        "reduction_pct": reduction_pct,
    }


def get_process_rss_mb() -> float:
    """Đo RAM RSS thực tế hiện tại (MB) của tiến trình Python hiện hành qua psutil."""
    if psutil is not None:
        proc = psutil.Process(os.getpid())
        return round(float(proc.memory_info().rss) / (1024 ** 2), 3)
    _, peak = tracemalloc.get_traced_memory() if tracemalloc.is_tracing() else (0, 0)
    return round(float(peak) / (1024 ** 2), 3)


def measure_with_peak_rss(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Tuple[Any, Dict[str, Any]]:
    """Thực thi hàm kèm đo lường Peak RSS RAM (MB) qua psutil và thời gian xử lý thực tế."""
    rss_start = get_process_rss_mb()
    t0 = time.perf_counter()
    res = func(*args, **kwargs)
    elapsed = round(time.perf_counter() - t0, 3)

    peak_wset_mb = rss_start
    if psutil is not None:
        mi = psutil.Process(os.getpid()).memory_info()
        # peak_wset khả dụng trên Windows; dự phòng rss nếu nền tảng khác
        peak_bytes = getattr(mi, "peak_wset", mi.rss)
        peak_wset_mb = round(float(max(peak_bytes, mi.rss)) / (1024 ** 2), 3)

    rss_end = get_process_rss_mb()
    return res, {
        "rss_start_mb": rss_start,
        "rss_end_mb": rss_end,
        "rss_before_mib": rss_start,
        "rss_after_mib": rss_end,
        "rss_delta_mib": round(rss_end - rss_start, 3),
        "peak_rss_mb": peak_wset_mb,
        "tracemalloc_peak_mb": 0.0,
        "elapsed_sec": elapsed,
    }


def benchmark_chunked_train_load(chunksize: int = 100_000) -> Dict[str, Any]:
    """T01: Đọc phân đoạn `chunksize=100_000` trên train cùng kiểm chứng khớp id & sales."""
    path = resolve_raw_file("train")
    rss_before = get_process_rss_mb()
    t0 = time.perf_counter()
    total_rows = 0
    n_chunks = 0
    max_chunk_df_mb = 0.0
    max_rss_mb = rss_before
    id_sum = 0
    id_min: Optional[int] = None
    id_max: Optional[int] = None
    sales_numeric_sum = 0.0
    cols_list: List[str] = []

    for chunk in pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=chunksize):
        n_chunks += 1
        if not cols_list:
            cols_list = list(chunk.columns)
        total_rows += len(chunk)
        id_num = pd.to_numeric(chunk["id"].astype(str).str.strip(), errors="coerce")
        id_sum += int(id_num.fillna(0).sum())
        c_min = int(id_num.min()) if id_num.notna().any() else 0
        c_max = int(id_num.max()) if id_num.notna().any() else 0
        id_min = c_min if id_min is None else min(id_min, c_min)
        id_max = c_max if id_max is None else max(id_max, c_max)
        s_num = pd.to_numeric(
            chunk["sales"].astype(str).str.strip().str.replace(",", ".", regex=False),
            errors="coerce",
        )
        sales_numeric_sum += float(s_num.fillna(0.0).sum())

        chunk_mb = float(chunk.memory_usage(deep=True).sum()) / (1024 ** 2)
        if chunk_mb > max_chunk_df_mb:
            max_chunk_df_mb = chunk_mb
        cur_rss = get_process_rss_mb()
        if cur_rss > max_rss_mb:
            max_rss_mb = cur_rss

    elapsed = round(time.perf_counter() - t0, 3)

    rss_after = get_process_rss_mb()
    peak_wset_mb = max(max_rss_mb, rss_after)
    if psutil is not None:
        mi = psutil.Process(os.getpid()).memory_info()
        peak_wset_mb = round(float(max(getattr(mi, "peak_wset", mi.rss), mi.rss)) / (1024 ** 2), 3)

    return {
        "task_name": "chunked_csv_read",
        "chunksize": int(chunksize),
        "n_chunks": n_chunks,
        "columns": cols_list,
        "row_count": total_rows,
        "total_rows": total_rows,
        "id_min": int(id_min or 0),
        "id_max": int(id_max or 0),
        "id_sum": int(id_sum),
        "sales_numeric_sum": round(float(sales_numeric_sum), 4),
        "max_chunk_df_mb": round(max_chunk_df_mb, 3),
        "max_chunk_rss_mb": round(max_rss_mb, 3),
        "rss_before_mib": rss_before,
        "rss_after_mib": rss_after,
        "rss_delta_mib": round(rss_after - rss_before, 3),
        "process_peak_rss_mib": peak_wset_mb,
        "tracemalloc_peak_mb": 0.0,
        "elapsed_sec": elapsed,
    }


def benchmark_full_csv_train_load() -> Dict[str, Any]:
    """T01: Đọc toàn bộ train.csv trong một DataFrame kèm kiểm chứng cùng tác vụ với chunked_csv_read."""
    path = resolve_raw_file("train")
    rss_before = get_process_rss_mb()
    t0 = time.perf_counter()

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    cols_list = list(df.columns)
    row_count = int(len(df))
    id_num = pd.to_numeric(df["id"].astype(str).str.strip(), errors="coerce")
    id_min = int(id_num.min()) if id_num.notna().any() else 0
    id_max = int(id_num.max()) if id_num.notna().any() else 0
    id_sum = int(id_num.fillna(0).sum())
    s_num = pd.to_numeric(
        df["sales"].astype(str).str.strip().str.replace(",", ".", regex=False),
        errors="coerce",
    )
    sales_numeric_sum = float(s_num.fillna(0.0).sum())
    df_ram_mb = float(df.memory_usage(deep=True).sum()) / (1024 ** 2)

    elapsed = round(time.perf_counter() - t0, 3)

    rss_after = get_process_rss_mb()
    peak_wset_mb = rss_after
    if psutil is not None:
        mi = psutil.Process(os.getpid()).memory_info()
        peak_wset_mb = round(float(max(getattr(mi, "peak_wset", mi.rss), mi.rss)) / (1024 ** 2), 3)

    return {
        "task_name": "full_csv_read",
        "chunksize": row_count,
        "n_chunks": 1,
        "columns": cols_list,
        "row_count": row_count,
        "total_rows": row_count,
        "id_min": id_min,
        "id_max": id_max,
        "id_sum": id_sum,
        "sales_numeric_sum": round(float(sales_numeric_sum), 4),
        "max_chunk_df_mb": round(df_ram_mb, 3),
        "rss_before_mib": rss_before,
        "rss_after_mib": rss_after,
        "rss_delta_mib": round(rss_after - rss_before, 3),
        "process_peak_rss_mib": peak_wset_mb,
        "tracemalloc_peak_mb": 0.0,
        "elapsed_sec": elapsed,
    }


def measure_isolated_subprocess_rss(stage_name: str, py_code: str) -> Dict[str, Any]:
    """W02 + T01: Đo RSS cô lập trong tiến trình con khởi động sạch để không bị peak_wset tích lũy làm nhiễu."""
    runner = (
        "import json, os, time\n"
        "try:\n"
        "    import psutil\n"
        "except ImportError:\n"
        "    psutil = None\n"
        "def _rss():\n"
        "    if psutil is not None:\n"
        "        return round(float(psutil.Process(os.getpid()).memory_info().rss) / (1024 ** 2), 3)\n"
        "    return 0.0\n"
        "task_meta = {}\n"
        "rss_before = _rss()\n"
        "t0 = time.perf_counter()\n"
        f"{py_code}\n"
        "elapsed = round(time.perf_counter() - t0, 3)\n"
        "rss_after = _rss()\n"
        "peak_wset = rss_after\n"
        "if psutil is not None:\n"
        "    mi = psutil.Process(os.getpid()).memory_info()\n"
        "    peak_wset = round(float(max(getattr(mi, 'peak_wset', mi.rss), mi.rss)) / (1024 ** 2), 3)\n"
        "payload = {\n"
        "    'stage': " + repr(stage_name) + ",\n"
        "    'rss_before_mib': rss_before,\n"
        "    'rss_after_mib': rss_after,\n"
        "    'rss_delta_mib': round(rss_after - rss_before, 3),\n"
        "    'isolated_peak_rss_mib': peak_wset,\n"
        "    'process_peak_rss_mib': peak_wset,\n"
        "    'tracemalloc_peak_mib': 0.0,\n"
        "    'elapsed_sec': elapsed,\n"
        "}\n"
        "if isinstance(task_meta, dict):\n"
        "    payload['task_meta'] = task_meta\n"
        "print('__RSS_JSON__' + json.dumps(payload))\n"
    )
    from .config import PROJECT_ROOT

    proc = subprocess.run(
        [sys.executable, "-B", "-c", runner],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__RSS_JSON__"):
            return json.loads(line[len("__RSS_JSON__"):])
    raise RuntimeError(f"Không trích xuất được JSON đo RSS cho stage {stage_name}: {proc.stdout[-300:]}")


def benchmark_isolated_stage_rss(stage: str, chunksize: int = 100_000) -> Dict[str, Any]:
    """W02 + T01: Đo subprocess cô lập cho 'train_cleaning', 'full_csv_read', hoặc 'chunked_load'/'chunked_csv_read'."""
    if stage == "train_cleaning":
        code = (
            "from src.data_loader import load_raw_table, optimize_dtypes\n"
            "from src.cleaner import clean_train_or_test\n"
            "raw_df = load_raw_table('train')\n"
            "clean_df, _ = clean_train_or_test(raw_df, is_train=True, imputation_method='rolling_median_14')\n"
            "ex = ['sales_raw', 'sales_clean', 'sales', 'source_row_id']\n"
            "opt_df, _ = optimize_dtypes(clean_df, exclude_cat=ex)\n"
        )
    elif stage == "full_csv_read":
        code = (
            "from src.data_loader import benchmark_full_csv_train_load\n"
            "res = benchmark_full_csv_train_load()\n"
            "task_meta = res\n"
        )
    elif stage in ("chunked_load", "chunked_csv_read"):
        code = (
            "from src.data_loader import benchmark_chunked_train_load\n"
            f"res = benchmark_chunked_train_load(chunksize={int(chunksize)})\n"
            "task_meta = res\n"
        )
    else:
        raise ValueError(f"Stage cô lập không hỗ trợ: {stage}")
    return measure_isolated_subprocess_rss(stage, code)
