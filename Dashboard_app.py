"""Dashboard Tương tác Độc lập PRJ-07: Corporación Favorita | Phân tích và Dự báo Bán lẻ.

Hỗ trợ chạy trực tiếp bằng cả hai lệnh:
    streamlit run Dashboard_app.py
    python Dashboard_app.py

Bản đồ Tra cứu Hàm Cốt lõi (Live Code Tracing — Vấn đáp Trực tiếp):
    1. safe_dashboard_merge()              (L613) : Kiểm định khóa PK/FK, chặn duplicate key nhiều-một
    2. count_remaining_format_errors()     (L661) : Tách lỗi định dạng vs kiểu/miền vs missing còn lại
    3. align_raw_and_clean_by_source_id()  (L1186): Căn chỉnh lineage 1-1 giữa bảng thô và sạch theo source_row_id
    4. build_before_after_samples()        (L1494): Truy xuất mẫu Trước/Sau kèm lọc lỗi và phân trang
    5. build_pk_fk_audit_table()           (L2577): Kiểm toán 3 nhóm khóa (PK / Candidate / FK) trên 7 bảng
    6. compute_bq03_oil_stats()            (L3925) & format_bq03_oil_conclusion() (L3990): Lọc Inf & 4 nhánh BQ-03
    7. compute_rop_metrics()               (L4033): Tính ROP với ràng buộc P >= L, biên L=16 & tách nguồn sigma
    8. _render_bq01_section().._render_bq04_and_rop_section() (L4453, L4597, L4741, L4904): 4 phân hệ Chế độ 3
"""

from __future__ import annotations

import datetime as dt
import html
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from scipy import stats
import streamlit as st

# ==============================================================================
# 1. CẤU HÌNH ĐỘC LẬP, BẢNG MÀU & ĐỊNH DẠNG SỐ CHUẨN VIỆT NAM (D01, D02)
# ==============================================================================
pio.templates.default = "plotly_white"
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
RAW_FILENAMES: Dict[str, str] = {
    "holidays": "23_2521001064_PRJ07_TranQuangKien1.csv",
    "oil": "23_2521001064_PRJ07_TranQuangKien2.csv",
    "submission": "23_2521001064_PRJ07_TranQuangKien3.csv",
    "stores": "23_2521001064_PRJ07_TranQuangKien4.csv",
    "test": "23_2521001064_PRJ07_TranQuangKien5.csv",
    "train": "23_2521001064_PRJ07_TranQuangKien6.csv",
    "transactions": "23_2521001064_PRJ07_TranQuangKien7.csv",
}
TABLE_LABELS: Dict[str, str] = {
    "holidays": "File 1: holidays (350 dòng)",
    "oil": "File 2: oil (1.218 dòng)",
    "submission": "File 3: submission (28.512 dòng)",
    "stores": "File 4: stores (54 dòng)",
    "test": "File 5: test (28.512 dòng)",
    "train": "File 6: train (3.000.888 dòng)",
    "transactions": "File 7: transactions (83.488 dòng)",
}

PALETTE: Dict[str, str] = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#D9534F",
    "amber": "#D97706",
    "slate": "#64748B",
    "light": "#F8FAFC",
    "border": "#E2E8F0",
}

MISSING_TOKENS = frozenset({
    "", "null", "NULL", "None", "N/A", "?", "-", "chưa rõ", "unknown", "nan", "NaN", "NAN"
})
TRUNCATED_VALUES = {
    "NATION", "REGION", "ADDITION", "SCHOOL AND OFFICE SUPPLI", "PLAYERS AND ELECTRONI"
}
UNIT_RE = re.compile(r"(?:\s*(?:VND|USD|đ|kg|%))+", re.IGNORECASE)
SLASH_DATE_RE = re.compile(r"^\d{4}/\d{2}/\d{2}$")
DASH_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
COMMA_DEC_RE = re.compile(r"^-?\d+,\d+(?:\s*(?:VND|USD|đ|kg|%))?$", re.IGNORECASE)

# Schema cột theo vai trò kiểm toán (D05: KHÔNG kiểm tra Sentinel -1/9999 trên id và store_nbr)
MEASUREMENT_SENTINEL_COLS = frozenset({
    "sales", "onpromotion", "dcoilwtico", "transactions", "cluster", "transferred"
})
TEXT_SCHEMA_COLS = frozenset({
    "type", "locale", "locale_name", "description", "city", "state", "family", "transferred"
})
HOLIDAY_TYPE_MAP = {
    "HOLIDAY": "Holiday", "TRANSFER": "Transfer", "ADDITIONAL": "Additional",
    "ADDITION": "Additional", "BRIDGE": "Bridge", "WORK DAY": "Work Day",
    "WORKDAY": "Work Day", "EVENT": "Event",
}
HOLIDAY_LOCALE_MAP = {
    "NATIONAL": "National", "NATION": "National",
    "REGIONAL": "Regional", "REGION": "Regional", "LOCAL": "Local",
}

CANONICAL_FAMILIES = [
    "AUTOMOTIVE", "BABY CARE", "BEAUTY", "BEVERAGES", "BOOKS", "BREAD/BAKERY",
    "CELEBRATION", "CLEANING", "DAIRY", "DELI", "EGGS", "FROZEN FOODS",
    "GROCERY I", "GROCERY II", "HARDWARE", "HOME AND KITCHEN I",
    "HOME AND KITCHEN II", "HOME APPLIANCES", "HOME CARE", "LADIESWEAR",
    "LAWN AND GARDEN", "LINGERIE", "LIQUOR,WINE,BEER", "MAGAZINES", "MEATS",
    "PERSONAL CARE", "PET SUPPLIES", "PLAYERS AND ELECTRONICS", "POULTRY",
    "PREPARED FOODS", "PRODUCE", "SCHOOL AND OFFICE SUPPLIES", "SEAFOOD",
]
LEX_STORE_ORDER = sorted(range(1, 55), key=lambda x: str(x))

CITY_TO_STATE = {
    "Quito": "Pichincha", "Cayambe": "Pichincha", "Latacunga": "Cotopaxi",
    "Riobamba": "Chimborazo", "Ibarra": "Imbabura",
    "Santo Domingo": "Santo Domingo de los Tsachilas", "Guaranda": "Bolivar",
    "Puyo": "Pastaza", "Ambato": "Tungurahua", "Guayaquil": "Guayas",
    "Salinas": "Santa Elena", "Daule": "Guayas", "Playas": "Guayas",
    "Libertad": "Santa Elena", "Babahoyo": "Los Rios", "Quevedo": "Los Rios",
    "Cuenca": "Azuay", "Loja": "Loja", "Machala": "El Oro",
    "Esmeraldas": "Esmeraldas", "Manta": "Manabi", "El Carmen": "Manabi",
}
STATE_TO_PRIMARY_CITY = {
    "Pichincha": "Quito", "Cotopaxi": "Latacunga", "Chimborazo": "Riobamba",
    "Imbabura": "Ibarra", "Santo Domingo de los Tsachilas": "Santo Domingo",
    "Bolivar": "Guaranda", "Pastaza": "Puyo", "Tungurahua": "Ambato",
    "Guayas": "Guayaquil", "Santa Elena": "Salinas", "Los Rios": "Babahoyo",
    "Azuay": "Cuenca", "Loja": "Loja", "El Oro": "Machala",
    "Esmeraldas": "Esmeraldas", "Manabi": "Manta",
}
CANONICAL_LOCALE_NAMES = {
    **{k.lower(): k for k in CITY_TO_STATE},
    **{v.lower(): v for v in STATE_TO_PRIMARY_CITY},
    "ecuador": "Ecuador",
}
CLUSTER_TO_TYPE = {
    1: "D", 2: "D", 3: "C", 4: "D", 5: "A", 6: "B", 7: "C", 8: "D",
    9: "B", 10: "E", 11: "A", 12: "C", 13: "D", 14: "A", 15: "C", 16: "B", 17: "A",
}

TABLE_ID_BOUNDS: Dict[str, Tuple[int, int]] = {
    "train": (0, 3_000_887),
    "test": (3_000_888, 3_029_399),
    "submission": (3_000_888, 3_029_399),
}
TABLE_DATE_BOUNDS: Dict[str, Tuple[pd.Timestamp, pd.Timestamp]] = {
    "train": (pd.Timestamp("2013-01-01"), pd.Timestamp("2017-08-15")),
    "test": (pd.Timestamp("2017-08-16"), pd.Timestamp("2017-08-31")),
    "oil": (pd.Timestamp("2013-01-01"), pd.Timestamp("2017-08-31")),
    "transactions": (pd.Timestamp("2013-01-01"), pd.Timestamp("2017-08-15")),
    "holidays": (pd.Timestamp("2012-01-01"), pd.Timestamp("2017-12-31")),
}
VALID_HOLIDAY_LOCALES = frozenset({"National", "Regional", "Local"})
VALID_HOLIDAY_TYPES = frozenset({"Holiday", "Additional", "Event", "Transfer", "Bridge", "Work Day"})
VALID_STORE_TYPES = frozenset({"A", "B", "C", "D", "E"})
VALID_STORE_CITIES = frozenset(CITY_TO_STATE.keys())
VALID_STORE_STATES = frozenset(STATE_TO_PRIMARY_CITY.keys())
CITY_LOWER_MAP = {k.lower(): k for k in CITY_TO_STATE}
STATE_LOWER_MAP = {v.lower(): v for v in STATE_TO_PRIMARY_CITY}
CANONICAL_FAMILY_SET = frozenset(CANONICAL_FAMILIES)
UNIT_PRESENT_RE = re.compile(r"(?:VND|USD|đ|kg|%)", re.IGNORECASE)
MEASUREMENT_SUSPECT_BOUNDS: Dict[str, float] = {
    "dcoilwtico": 200.0,
    "transactions": 10_000.0,
    "sales": 25_000.0,
    "sales_clean": 25_000.0,
    "onpromotion": 500.0,
    "cluster": 20.0,
}


def _standalone_expected_text(s_strip: pd.Series, col: str, table_key: str = "") -> Optional[pd.Series]:
    s_up = s_strip.str.upper()
    s_lo = s_strip.str.lower()
    if col == "city":
        return s_lo.map(CITY_LOWER_MAP).fillna(s_strip.str.title())
    if col == "state":
        return s_lo.map(STATE_LOWER_MAP).fillna(s_strip.str.title())
    if col == "type":
        is_hol = (table_key == "holidays") or (table_key != "stores" and s_up.isin(HOLIDAY_TYPE_MAP.keys()).any())
        if is_hol:
            return s_up.map(HOLIDAY_TYPE_MAP).fillna(s_strip.str.title())
        return s_up.replace({"UNKNOWN": "Unknown"})
    if col == "locale":
        return s_up.map(HOLIDAY_LOCALE_MAP).fillna(s_strip.str.title())
    if col == "locale_name":
        return s_lo.map(CANONICAL_LOCALE_NAMES).fillna(s_strip.str.title())
    if col == "family":
        return s_up.replace({
            "SCHOOL AND OFFICE SUPPLI": "SCHOOL AND OFFICE SUPPLIES",
            "PLAYERS AND ELECTRONI": "PLAYERS AND ELECTRONICS",
        })
    return None


def _standalone_extract_format_subflags(series: pd.Series, table_key: str, col: str) -> Dict[str, pd.Series]:
    """C09: Fallback kiểm định định dạng độc lập khi Dashboard chạy tách khỏi src/."""
    idx = series.index
    false_s = pd.Series(False, index=idx, dtype=bool)
    is_na_orig = series.isna()
    if (
        pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_datetime64_any_dtype(series)
    ):
        return {
            "missing": is_na_orig, "whitespace": false_s, "unit_noise": false_s,
            "comma_decimal": false_s, "slash_dates": false_s, "truncation": false_s,
            "case_mismatch": false_s, "format_error": false_s,
        }
    s_raw = series.where(~is_na_orig, "").astype(str)
    s_strip = s_raw.str.strip()
    missing = is_na_orig | s_strip.isin(MISSING_TOKENS)
    ws_err = (~is_na_orig) & (s_raw != s_strip)
    unit_err = (~missing) & s_strip.str.contains(UNIT_PRESENT_RE, regex=True, na=False)
    comma_err = (~missing) & s_strip.str.match(COMMA_DEC_RE, na=False)
    slash_err = (~missing) & s_strip.str.match(SLASH_DATE_RE, na=False) if col == "date" else false_s
    trunc_err = false_s
    case_err = false_s
    if col in TEXT_SCHEMA_COLS:
        trunc_err = (~missing) & s_strip.str.upper().isin(TRUNCATED_VALUES)
        if col == "transferred":
            s_nu = s_strip.str.replace(UNIT_RE, "", regex=True).str.strip()
            is_tf = s_nu.str.lower().isin({"true", "false"})
            case_err = (~missing) & (~trunc_err) & is_tf & (s_nu != s_nu.str.capitalize())
        else:
            exp = _standalone_expected_text(s_strip, col, table_key=table_key)
            if exp is not None:
                case_err = (~missing) & (~trunc_err) & exp.notna() & (s_strip != exp)
    fmt_err = ws_err | unit_err | comma_err | slash_err | trunc_err | case_err
    return {
        "missing": missing, "whitespace": ws_err, "unit_noise": unit_err,
        "comma_decimal": comma_err, "slash_dates": slash_err, "truncation": trunc_err,
        "case_mismatch": case_err, "format_error": fmt_err,
    }


def _standalone_parse_num(series: pd.Series, missing_mask: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(np.float64)
    s_str = series.where(~missing_mask, np.nan).astype(str).str.strip()
    s_str = s_str.str.replace(UNIT_RE, "", regex=True).str.replace(",", ".", regex=False).str.strip()
    s_str = s_str.where(~missing_mask, np.nan)
    return pd.to_numeric(s_str, errors="coerce").astype(np.float64)


def _standalone_validate_column_schema(series: pd.Series, table_key: str, col: str) -> Dict[str, pd.Series]:
    """C09 + C01: Fallback kiểm định miền theo từng bảng tương đương 100% src.validators."""
    idx = series.index
    sub = _standalone_extract_format_subflags(series, table_key, col)
    missing = sub["missing"]
    format_error = sub["format_error"]
    domain_error = pd.Series(False, index=idx, dtype=bool)
    suspect_value = pd.Series(False, index=idx, dtype=bool)
    non_miss = ~missing
    is_typed_num = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)

    if col == "id":
        id_lo, id_hi = TABLE_ID_BOUNDS.get(table_key, (0, 3_029_399))
        arr = _standalone_parse_num(series, missing).to_numpy(dtype=np.float64, na_value=np.nan)
        in_rng = np.isfinite(arr) & (np.floor(arr) == arr) & (arr >= id_lo) & (arr <= id_hi)
        domain_error = pd.Series(non_miss.to_numpy() & (~in_rng), index=idx, dtype=bool)
    elif col == "store_nbr":
        arr = _standalone_parse_num(series, missing).to_numpy(dtype=np.float64, na_value=np.nan)
        in_rng = np.isfinite(arr) & (np.floor(arr) == arr) & (arr >= 1) & (arr <= 54)
        domain_error = pd.Series(non_miss.to_numpy() & (~in_rng), index=idx, dtype=bool)
    elif col == "cluster":
        arr = _standalone_parse_num(series, missing).to_numpy(dtype=np.float64, na_value=np.nan)
        fin = np.isfinite(arr)
        is_sent = fin & ((arr == -1.0) | (arr == 9999.0))
        in_rng = fin & (np.floor(arr) == arr) & (arr >= 1) & (arr <= 17)
        domain_error = pd.Series(non_miss.to_numpy() & (~in_rng) & ((~is_sent) | is_typed_num), index=idx, dtype=bool)
        suspect_value = pd.Series(non_miss.to_numpy() & fin & (is_sent | (arr > 20.0)), index=idx, dtype=bool)
    elif col == "family":
        s_cand = series.where(~missing, "").astype(str).str.strip().str.upper().replace({
            "SCHOOL AND OFFICE SUPPLI": "SCHOOL AND OFFICE SUPPLIES",
            "PLAYERS AND ELECTRONI": "PLAYERS AND ELECTRONICS",
        })
        domain_error = non_miss & (~s_cand.isin(CANONICAL_FAMILY_SET))
    elif col == "type":
        if table_key == "stores":
            s_cand = series.where(~missing, "").astype(str).str.strip().str.upper()
            domain_error = non_miss & (~s_cand.isin(VALID_STORE_TYPES))
        elif table_key == "holidays":
            s_cand = series.where(~missing, "").astype(str).str.strip().str.upper().replace(HOLIDAY_TYPE_MAP)
            domain_error = non_miss & (~s_cand.isin(VALID_HOLIDAY_TYPES))
    elif col == "locale" and table_key == "holidays":
        s_cand = series.where(~missing, "").astype(str).str.strip().str.upper().replace(HOLIDAY_LOCALE_MAP)
        domain_error = non_miss & (~s_cand.isin(VALID_HOLIDAY_LOCALES))
    elif col == "city" and table_key == "stores":
        s_cand = series.where(~missing, "").astype(str).str.strip().str.lower().map(CITY_LOWER_MAP)
        domain_error = non_miss & (~s_cand.isin(VALID_STORE_CITIES))
    elif col == "state" and table_key == "stores":
        s_cand = series.where(~missing, "").astype(str).str.strip().str.lower().map(STATE_LOWER_MAP)
        domain_error = non_miss & (~s_cand.isin(VALID_STORE_STATES))
    elif col == "date":
        dt_lo, dt_hi = TABLE_DATE_BOUNDS.get(table_key, (pd.Timestamp("2012-01-01"), pd.Timestamp("2018-12-31")))
        if pd.api.types.is_datetime64_any_dtype(series):
            dt_s = pd.to_datetime(series, errors="coerce")
        else:
            s_dt = (
                series.where(~missing, np.nan)
                .astype(str)
                .str.strip()
                .str.replace("/", "-", regex=False)
                .where(~missing, np.nan)
            )
            dt_s = pd.to_datetime(s_dt, format="%Y-%m-%d", errors="coerce")
            need_iso = non_miss & dt_s.isna() & s_dt.astype(str).str.contains(":", regex=False, na=False)
            if need_iso.any():
                dt_s = dt_s.where(~need_iso, pd.to_datetime(s_dt.where(need_iso), errors="coerce"))
        domain_error = non_miss & (~(dt_s.notna() & (dt_s >= dt_lo) & (dt_s <= dt_hi)))
    elif col in {"sales", "sales_clean", "onpromotion", "dcoilwtico", "transactions"}:
        arr = _standalone_parse_num(series, missing).to_numpy(dtype=np.float64, na_value=np.nan)
        fin = np.isfinite(arr)
        is_sent = fin & ((arr == -1.0) | (arr == 9999.0))
        bad_neg = fin & (arr < 0.0) & (~is_sent | is_typed_num)
        domain_error = pd.Series(non_miss.to_numpy() & ((~fin) | bad_neg), index=idx, dtype=bool)
        suspect_value = pd.Series(
            non_miss.to_numpy() & fin & (is_sent | (arr > MEASUREMENT_SUSPECT_BOUNDS[col])),
            index=idx,
            dtype=bool,
        )
    elif col == "transferred":
        s_nu = (
            series.astype(object)
            .where(~missing, "")
            .astype(str)
            .str.strip()
            .str.replace(UNIT_RE, "", regex=True)
            .str.strip()
        )
        is_sent = non_miss & s_nu.isin({"-1", "9999"})
        domain_error = non_miss & (~s_nu.str.lower().isin({"true", "false"})) & (~is_sent)
        suspect_value = is_sent
    elif col == "transferred_status" and table_key == "holidays":
        s_cand = series.where(~missing, "").astype(str).str.strip()
        domain_error = non_miss & (~s_cand.isin({"True", "False", "Unknown"}))

    return {
        "missing": missing,
        "format_error": format_error,
        "domain_error": domain_error,
        "suspect_value": suspect_value,
        "any_error": missing | format_error | domain_error | suspect_value,
    }


try:
    from src.validators import extract_format_subflags, validate_column_schema
except ImportError:
    extract_format_subflags = _standalone_extract_format_subflags
    validate_column_schema = _standalone_validate_column_schema

try:
    from src.cleaner import (
        clean_holidays as _src_clean_holidays,
        clean_oil as _src_clean_oil,
        clean_stores as _src_clean_stores,
        clean_submission as _src_clean_submission,
        clean_test as _src_clean_test,
        clean_train as _src_clean_train,
        clean_transactions as _src_clean_transactions,
    )
except ImportError:
    _src_clean_holidays = None
    _src_clean_oil = None
    _src_clean_stores = None
    _src_clean_transactions = None
    _src_clean_train = None
    _src_clean_test = None
    _src_clean_submission = None

# Ngưỡng phát hiện ngoại lai kiểm toán thô & lý giải nghiệp vụ (D05)
RAW_OUTLIER_RATIONALES: Dict[str, Tuple[float, str]] = {
    "dcoilwtico": (
        200.0,
        "Giá dầu WTI thực tế giai đoạn 2013–2017 dao động ~26–111 USD/thùng; giá trị > 200 USD là lỗi nhân 10x–1000x.",
    ),
    "transactions": (
        10_000.0,
        "Lượt hóa đơn tại một siêu thị/ngày tối đa ~8.359; vượt > 10.000 phản ánh lỗi gõ dư số 0 (trừ sentinel 9999).",
    ),
    "sales": (
        25_000.0,
        (
            "Kiểm toán thô đánh dấu > 25.000 đơn vị; pipeline làm sạch dùng quy tắc nhân quả "
            "(> 25x & > 1.000 kèm bảo toàn đỉnh có ngữ cảnh & chuỗi tăng cao liên tục) thay cho cắt cứng."
        ),
    ),
    "onpromotion": (
        500.0,
        "Số SKU chạy khuyến mãi theo ngành/cửa hàng/ngày hợp lệ hiếm khi vượt 500 mã.",
    ),
    "cluster": (
        20.0,
        "Mã cụm cửa hàng chuẩn của Corporación Favorita nằm trong miền 1..17.",
    ),
}

# Bảng tra cứu chuẩn Rule ID theo đúng schema từng bảng (D04)
RULE_DESCRIPTIONS: Dict[str, str] = {
    "R01_ID_GRID_RECOVERY": "Khôi phục đơn ánh 1-1 từ khóa lưới Đề-các id (chỉ áp dụng train/test)",
    "R02_MONOTONIC_DATE_RECOVERY": "Khôi phục ngày đơn điệu trước–sau theo thứ tự bản ghi (transactions/holidays)",
    "R02B_BDATE_CALENDAR": "Khôi phục lịch ngày làm việc liên tục pd.bdate_range (chỉ áp dụng oil)",
    "R03_TEXT_NORMALIZATION": "Chuẩn hóa khoảng trắng đầu/cuối, chữ Hoa/Thường, chuỗi cắt cụt & ngày '/'",
    "R03B_STORE_ATTR_INFERENCE": "Suy luận chéo thuộc tính cửa hàng (city↔state / cluster↔type)",
    "R04_UNIT_DECIMAL_PARSE": "Gỡ hậu tố đơn vị (VND/USD/đ/kg/%) và đổi dấu phẩy thập phân ',' → '.'",
    "R05_OUTLIER_SCALE_FIX": "Hiệu chỉnh giá trị vượt ngưỡng nhân 10^k theo trung vị quá khứ / đảo dấu âm",
    "R06_TIME_SERIES_IMPUTE": "Điền khuyết chuỗi thời gian nhân quả / thay thế Sentinel (-1 / 9999)",
}

FIXED_HOLIDAY_MONTH_DAY: Dict[str, Tuple[int, int]] = {
    "primer dia del ano": (1, 1),
    "dia del trabajo": (5, 1),
    "primer grito de independencia": (8, 10),
    "independencia de guayaquil": (10, 9),
    "dia de difuntos": (11, 2),
    "independencia de cuenca": (11, 3),
    "navidad": (12, 25),
}
_STANDALONE_FIXED_NATIONAL_RE = re.compile(
    r"^(primer dia del ano|dia del trabajo|primer grito de independencia|"
    r"independencia de guayaquil|dia de difuntos|independencia de cuenca|navidad)"
    r"(?:\s*([+-]\d+))?$"
)
_STANDALONE_TERREMOTO_RE = re.compile(r"^terremoto\s+manabi\s*\+\s*(\d+)$")
_STANDALONE_CITIES_SORTED: List[str] = sorted(CITY_TO_STATE.keys(), key=len, reverse=True)
_STANDALONE_STATES_SORTED: List[str] = sorted(STATE_TO_PRIMARY_CITY.keys(), key=len, reverse=True)


def _standalone_match_national_or_terremoto(
    d_desc: str,
    last_dt: Optional[pd.Timestamp],
    next_dt: Optional[pd.Timestamp],
) -> Optional[Tuple[pd.Timestamp, str]]:
    """F11: Đồng bộ khôi phục Terremoto Manabi+k (k in 1..30) & 7 ngày lễ quốc gia cố định (+/-k)."""
    m_ter = _STANDALONE_TERREMOTO_RE.fullmatch(d_desc.strip())
    if m_ter:
        k_val = int(m_ter.group(1))
        if 1 <= k_val <= 30:
            cand = pd.Timestamp("2016-04-16") + pd.Timedelta(days=k_val)
            lo_ok = (last_dt is None) or (last_dt <= cand)
            hi_ok = (next_dt is None) or (cand <= next_dt)
            if lo_ok and hi_ok:
                return cand, "event_offset_recovery"
    m_nat = _STANDALONE_FIXED_NATIONAL_RE.fullmatch(d_desc.strip())
    if m_nat and last_dt is not None and next_dt is not None:
        base_key = m_nat.group(1)
        off_days = int(m_nat.group(2)) if m_nat.group(2) else 0
        m, d_day = FIXED_HOLIDAY_MONTH_DAY[base_key]
        for yr in range(last_dt.year - 1, next_dt.year + 2):
            try:
                cand = pd.Timestamp(year=yr, month=m, day=d_day) + pd.Timedelta(days=off_days)
            except ValueError:
                continue
            if last_dt <= cand <= next_dt:
                return cand, "fixed_national_calendar"
    return None


def _standalone_infer_locale_name(desc: Any, locale: Any) -> Optional[str]:
    """F12: Đồng bộ suy luận locale_name từ thành phố/tỉnh trong description khi thiếu."""
    if pd.isna(desc):
        return None
    d_low = str(desc).strip().lower()
    loc_str = "" if pd.isna(locale) else str(locale).strip()
    if loc_str == "National":
        return "Ecuador"
    if loc_str == "Regional":
        for st_name in _STANDALONE_STATES_SORTED:
            if re.search(rf"\b{re.escape(st_name.lower())}\b", d_low):
                return st_name
        for ct_name in _STANDALONE_CITIES_SORTED:
            if re.search(rf"\b{re.escape(ct_name.lower())}\b", d_low):
                return CITY_TO_STATE.get(ct_name, ct_name)
        return None
    if loc_str == "Local":
        for ct_name in _STANDALONE_CITIES_SORTED:
            if re.search(rf"\b{re.escape(ct_name.lower())}\b", d_low):
                return ct_name
        for st_name in _STANDALONE_STATES_SORTED:
            if re.search(rf"\b{re.escape(st_name.lower())}\b", d_low):
                return STATE_TO_PRIMARY_CITY.get(st_name, st_name)
        return None
    return None


MODE_OPTIONS = [
    "Chất lượng dữ liệu",
    "Xử lý dữ liệu",
    "Phân tích và dự báo",
]
BQ_OPTIONS = [
    "BQ-01: Ngày nhận lương",
    "BQ-02: Khuyến mãi và doanh số",
    "BQ-03: Giá dầu và sự kiện",
    "BQ-04: Dự báo nhu cầu",
]
ERROR_TRACE_FILTERS = [
    "Tất cả",
    "Sửa định dạng đơn vị/dấu phẩy",
    "Chuẩn hóa chuỗi/cắt cụt",
    "Suy luận khóa lưới ID",
    "Khôi phục ngày đơn điệu / Lịch BDate",
    "Hiệu chỉnh ngoại lai vượt ngưỡng",
    "Điền khuyết chuỗi thời gian",
    "R01_ID_GRID_RECOVERY",
    "R02_MONOTONIC_DATE_RECOVERY",
    "R02B_BDATE_CALENDAR",
    "R03_TEXT_NORMALIZATION",
    "R03B_STORE_ATTR_INFERENCE",
    "R04_UNIT_DECIMAL_PARSE",
    "R05_OUTLIER_SCALE_FIX",
    "R06_TIME_SERIES_IMPUTE",
]


def fmt_int(value: Any) -> str:
    """Định dạng số nguyên dùng dấu chấm (.) phân cách hàng nghìn."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{int(round(float(value))):,}".replace(",", ".")


def fmt_num(value: Any, decimals: int = 2) -> str:
    """Định dạng số thực dùng dấu chấm (.) hàng nghìn và dấu phẩy (,) thập phân."""
    if value is None or pd.isna(value) or not np.isfinite(float(value)):
        return "N/A"
    s = f"{float(value):,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_pct(value: Any, decimals: int = 2, signed: bool = False) -> str:
    """Định dạng phần trăm theo chuẩn Việt Nam."""
    if value is None or pd.isna(value) or not np.isfinite(float(value)):
        return "N/A"
    fmt = f"{{:{'+' if signed else ''},.{decimals}f}}"
    s = fmt.format(float(value)).replace(",", "_").replace(".", ",").replace("_", ".")
    return f"{s}%"


def find_csv_path(key: str) -> Path:
    """Tìm kiếm tệp CSV thô tự động trong workspace bằng pathlib.Path."""
    fname = RAW_FILENAMES[key]
    for candidate in (APP_DIR / "data" / "raw" / fname, APP_DIR / fname):
        if candidate.exists():
            return candidate
    hits = list(APP_DIR.rglob(fname))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"Không tìm thấy tệp {fname} trong {APP_DIR}")


def processed_path(filename: str) -> Path:
    """Trả về đường dẫn tệp đã xử lý trong data/processed."""
    return APP_DIR / "data" / "processed" / filename


# ==============================================================================
# 2. HÀM KIỂM ĐỊNH THUẦN TÚY (KIỂM THỬ TRỰC TIẾP TRONG tests/test_dashboard.py)
# ==============================================================================
def format_whitespace_visible(value: Any) -> str:
    """D04: Thay khoảng trắng đầu/cuối bằng ký hiệu '␣', giữ nguyên khoảng trắng giữa từ."""
    s = "" if value is None else str(value)
    if len(s) == 0:
        return ""
    if s.strip() == "":
        return "␣" * len(s)
    lead_n = len(s) - len(s.lstrip())
    trail_n = len(s) - len(s.rstrip())
    end_pos = len(s) - trail_n if trail_n > 0 else len(s)
    core = s[lead_n:end_pos]
    return ("␣" * lead_n) + core + ("␣" * trail_n)


def classify_whitespace_series(series: pd.Series) -> Dict[str, Any]:
    """D04: Phân rã 3 nhóm khoảng trắng không giao nhau + chuỗi chỉ gồm ký tự trắng."""
    s_raw = series.astype(str)
    s_strip = s_raw.str.strip()
    ws_mask = s_raw != s_strip
    total_ws = int(ws_mask.sum())

    non_empty = s_raw.str.len() > 0
    lead_space = non_empty & s_raw.str[0].str.isspace().fillna(False)
    trail_space = non_empty & s_raw.str[-1].str.isspace().fillna(False)

    leading_only = int((ws_mask & lead_space & (~trail_space)).sum())
    trailing_only = int((ws_mask & (~lead_space) & trail_space).sum())
    both = int((ws_mask & lead_space & trail_space).sum())
    all_whitespace = int((non_empty & (s_strip == "")).sum())
    internal_preserved = int((~ws_mask & s_strip.str.contains(r"\s", regex=True, na=False)).sum())

    return {
        "total_whitespace_cells": total_ws,
        "leading_only": leading_only,
        "trailing_only": trailing_only,
        "both": both,
        "all_whitespace_only": all_whitespace,
        "internal_whitespace_preserved": internal_preserved,
        "invariant_ok": (leading_only + trailing_only + both == total_ws),
    }


def strip_unit_to_num(series: pd.Series) -> pd.Series:
    """Loại bỏ đơn vị tiền tệ/khối lượng và dấu phẩy thập phân để ép số."""
    s = series.astype(str).str.strip()
    s = s.where(~s.isin(MISSING_TOKENS), np.nan)
    s = s.str.replace(UNIT_RE, "", regex=True).str.replace(",", ".", regex=False).str.strip()
    s = s.where(~s.isin(MISSING_TOKENS), np.nan)
    return pd.to_numeric(s, errors="coerce")


def safe_dashboard_merge(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: str | Sequence[str],
    how: str = "left",
    validate: str = "many_to_one",
    name: str = "merge",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """D09: Hợp nhất an toàn với validate khóa PK/FK, chặn PK trùng và đếm matched/left_only."""
    if left is None or left.empty:
        raise ValueError(f"[{name}] Bảng trái rỗng.")
    if right is None or right.empty:
        raise ValueError(f"[{name}] Bảng phải rỗng.")

    key_cols = [on] if isinstance(on, str) else list(on)
    if validate in ("many_to_one", "one_to_one"):
        null_pk = int(right[key_cols].isna().any(axis=1).sum())
        dup_pk = int(right.duplicated(subset=key_cols).sum())
        if null_pk > 0 or dup_pk > 0:
            raise ValueError(
                f"[{name}] Vi phạm khóa chính bảng chiều {key_cols}: PK null={null_pk}, PK trùng={dup_pk}."
            )

    rows_before = int(len(left))
    ind_col = "_dash_merge_ind"
    merged = pd.merge(left, right, on=key_cols, how=how, validate=validate, indicator=ind_col)
    rows_after = int(len(merged))
    matched_cnt = int((merged[ind_col] == "both").sum())
    left_only_cnt = int((merged[ind_col] == "left_only").sum())
    merged = merged.drop(columns=[ind_col])

    if how == "left" and validate in ("many_to_one", "one_to_one") and rows_after != rows_before:
        raise AssertionError(f"[{name}] Làm sai lệch số dòng: {rows_before} -> {rows_after}")

    stats_rec = {
        "merge_name": name,
        "keys": ", ".join(key_cols),
        "validate": validate,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "matched_count": matched_cnt,
        "left_only_count": left_only_cnt,
        "match_rate_pct": round(100.0 * matched_cnt / max(rows_after, 1), 2),
        "left_only_pct": round(100.0 * left_only_cnt / max(rows_after, 1), 2),
    }
    return merged, stats_rec


def count_remaining_format_errors(df_clean: pd.DataFrame, key: str) -> Dict[str, Any]:
    """D02 + P0 01: Tách bạch lỗi định dạng, kiểu/miền giá trị và giá trị khuyết qua validate_column_schema."""
    unit_rem = 0
    comma_rem = 0
    ws_rem = 0
    slash_rem = 0
    trunc_rem = 0
    case_rem = 0
    token_rem = 0
    neg_rem = 0
    sentinel_rem = 0
    domain_cells = 0
    suspect_cells = 0
    doc_fallback_cells = 0
    remaining_missing_cols: Dict[str, int] = {}
    format_error_cols: Dict[str, int] = {}
    domain_error_cols: Dict[str, int] = {}
    raw_audit_na_count = 0
    checked_cells = 0

    type_series = df_clean["type"].astype(str) if "type" in df_clean.columns else None
    cluster_series = pd.to_numeric(df_clean["cluster"], errors="coerce") if "cluster" in df_clean.columns else None
    if key == "stores" and type_series is not None and cluster_series is not None:
        fallback_store_rows = (type_series == "Unknown") & (cluster_series == -1)
    else:
        fallback_store_rows = pd.Series(False, index=df_clean.index)

    for col in df_clean.columns:
        if col == "source_row_id":
            continue
        s = df_clean[col]

        # Tách riêng cột kiểm toán thô (vd sales_raw) khỏi cột sạch nghiệp vụ khi đếm lỗi/missing còn lại
        if col.endswith("_raw"):
            raw_audit_na_count += int(s.isna().sum())
            continue

        checked_cells += int(len(s))
        sub = extract_format_subflags(s, table_key=key, col=col)
        sch = validate_column_schema(s, table_key=key, col=col)

        na_cnt = int(s.isna().sum())
        if na_cnt > 0:
            remaining_missing_cols[col] = na_cnt

        tok_mask = sub["missing"] & (~s.isna())
        tok_n = int(tok_mask.sum())
        ws_rem += int(sub["whitespace"].sum())
        unit_rem += int(sub["unit_noise"].sum())
        comma_rem += int(sub["comma_decimal"].sum())
        slash_rem += int(sub["slash_dates"].sum())
        trunc_rem += int(sub["truncation"].sum())
        case_rem += int(sub["case_mismatch"].sum())
        token_rem += tok_n

        fmt_col_cnt = int((sch["format_error"] | tok_mask).sum())
        if fmt_col_cnt > 0:
            format_error_cols[col] = fmt_col_cnt

        dom_mask = sch["domain_error"]
        dom_n = int(dom_mask.sum())
        if dom_n > 0:
            domain_error_cols[col] = dom_n
        domain_cells += dom_n

        if key == "stores" and col in {"type", "cluster"} and fallback_store_rows.any():
            doc_fallback_cells += int((dom_mask & fallback_store_rows).sum())
        elif key == "holidays" and col == "locale":
            fallback_hol_loc = s.astype(str) == "Unknown"
            if fallback_hol_loc.any():
                doc_fallback_cells += int((dom_mask & fallback_hol_loc).sum())

        suspect_cells += int(sch["suspect_value"].sum())

        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            nums = pd.to_numeric(s, errors="coerce")
            if col in {"id", "store_nbr"}:
                neg_rem += int((~np.isfinite(nums.to_numpy(dtype=np.float64, na_value=0.0)) | (nums < 0)).sum())
            elif col == "cluster":
                if type_series is not None:
                    invalid_neg = (nums < -1) | ((nums == -1) & (type_series != "Unknown"))
                else:
                    invalid_neg = nums < -1
                neg_rem += int(invalid_neg.sum())
                sentinel_rem += int((nums == 9999).sum())
            elif col in {"sales", "sales_clean", "onpromotion", "dcoilwtico", "transactions"}:
                sentinel_rem += int(nums.isin([-1.0, 9999.0]).sum())
                neg_rem += int(((nums < 0) & (nums != -1.0)).sum())

    total_fmt = int(sum(format_error_cols.values()))
    remaining_missing = int(sum(remaining_missing_cols.values()))
    dom_excl_fb = max(0, int(domain_cells) - int(doc_fallback_cells))
    return {
        "unit_noise": unit_rem,
        "comma_decimal": comma_rem,
        "extra_whitespace": ws_rem,
        "slash_dates": slash_rem,
        "truncation": trunc_rem,
        "case_mismatch": case_rem,
        "missing_tokens": token_rem,
        "negative_values": neg_rem,
        "sentinel_values": sentinel_rem,
        "remaining_format_errors": total_fmt,
        "total_remaining_errors": total_fmt,
        "remaining_domain_errors": int(domain_cells),
        "remaining_domain_errors_excl_fallback": dom_excl_fb,
        "documented_fallback_cells": int(doc_fallback_cells),
        "remaining_suspect_values": int(suspect_cells),
        "remaining_missing_count": remaining_missing,
        "remaining_missing": remaining_missing,
        "remaining_missing_cols": remaining_missing_cols,
        "format_error_cols": format_error_cols,
        "domain_error_cols": domain_error_cols,
        "total_schema_violations": total_fmt + int(domain_cells),
        "checked_cells": max(1, int(checked_cells)),
        "raw_audit_na_count": raw_audit_na_count,
    }


def build_post_cleaning_verification_table(
    selected_key: str,
    df_clean: pd.DataFrame,
    rem_err: Dict[str, Any],
) -> pd.DataFrame:
    """Bảng kiểm chứng 4 nhóm độc lập sau làm sạch (định dạng, kiểu/miền, missing còn lại, toàn vẹn khóa)."""
    total_cells = max(1, int(rem_err.get("checked_cells", len(df_clean) * max(1, df_clean.shape[1]))))
    n_rows = max(1, int(len(df_clean)))

    key_cols_map = {
        "train": ["id"],
        "test": ["id"],
        "submission": ["id"],
        "stores": ["store_nbr"],
        "oil": ["date"],
        "transactions": ["date", "store_nbr"],
        "holidays": ["date", "description", "locale", "locale_name", "type"],
    }
    k_cols = [c for c in key_cols_map.get(selected_key, []) if c in df_clean.columns]
    dup_key_rows = int(df_clean.duplicated(subset=k_cols).sum()) if (k_cols and selected_key != "holidays") else 0
    hol_key_cols = ["date", "description", "locale", "locale_name", "type"]
    if selected_key == "holidays" and all(c in df_clean.columns for c in hol_key_cols):
        dup_key_rows = int(df_clean.duplicated(subset=["date", "description", "locale", "locale_name", "type"]).sum())

    fmt_n = int(rem_err["remaining_format_errors"])
    dom_n = int(rem_err["remaining_domain_errors"])
    doc_fb = int(rem_err.get("documented_fallback_cells", 0))
    miss_n = int(rem_err["remaining_missing_count"])

    if doc_fb > 0 and selected_key == "holidays":
        dom_note = (
            f"Gồm {doc_fb} ô ngoại lệ quy ước (locale='Unknown') cho các sự kiện "
            "thiếu cả locale lẫn locale_name trong CSV thô; ngoài ra 0 lỗi."
        )
    elif doc_fb > 0:
        dom_note = (
            f"Gồm {doc_fb} ô ngoại lệ quy ước (type='Unknown', cluster=-1) ở 3 cửa hàng 19, 51, 53 "
            "thiếu hoàn toàn thuộc tính trong CSV thô; ngoài ra 0 lỗi."
        )
    else:
        dom_note = "0 vi phạm kiểu dữ liệu, khoảng giá trị & miền nhãn chuẩn từng bảng."

    rows_ver = [
        {
            "Nhóm kiểm chứng": "1. Lỗi định dạng còn lại",
            "Tử số vi phạm": fmt_n,
            "Mẫu số kiểm định": total_cells,
            "Tỷ lệ (%)": round(100.0 * fmt_n / total_cells, 4),
            "Trạng thái": "Đạt (0 lỗi)" if fmt_n == 0 else "Cần rà soát",
            "Ghi chú nghiệp vụ": (
                "Khoảng trắng, đơn vị, dấu phẩy ',', ngày '/', chuỗi cắt cụt, "
                "chữ HOA/thường & token khuyết ẩn."
            ),
        },
        {
            "Nhóm kiểm chứng": "2. Lỗi kiểu & miền giá trị",
            "Tử số vi phạm": dom_n,
            "Mẫu số kiểm định": total_cells,
            "Tỷ lệ (%)": round(100.0 * dom_n / total_cells, 4),
            "Trạng thái": (
                "Ghi nhận ngoại lệ quy ước"
                if (doc_fb > 0 and dom_n == doc_fb)
                else ("Đạt (0 lỗi)" if dom_n == 0 else "Vi phạm schema")
            ),
            "Ghi chú nghiệp vụ": dom_note,
        },
        {
            "Nhóm kiểm chứng": "3. Giá trị thiếu còn lại (NaN/NaT)",
            "Tử số vi phạm": miss_n,
            "Mẫu số kiểm định": total_cells,
            "Tỷ lệ (%)": round(100.0 * miss_n / total_cells, 4),
            "Trạng thái": (
                "Bảo toàn nhân quả"
                if (selected_key == "oil" and miss_n == 1)
                else ("Đạt (0 ô)" if miss_n == 0 else "Còn ô thiếu")
            ),
            "Ghi chú nghiệp vụ": (
                ", ".join(f"{k}: {fmt_int(v)}" for k, v in rem_err["remaining_missing_cols"].items())
                or "Không còn ô NaN/NaT ở các cột sạch."
            ),
        },
        {
            "Nhóm kiểm chứng": "4. Toàn vẹn khóa PK / Candidate Key",
            "Tử số vi phạm": dup_key_rows,
            "Mẫu số kiểm định": n_rows,
            "Tỷ lệ (%)": round(100.0 * dup_key_rows / n_rows, 4),
            "Trạng thái": "Đạt (Duy nhất 100%)" if dup_key_rows == 0 else "Trùng khóa",
            "Ghi chú nghiệp vụ": f"Kiểm tra trùng lặp trên ({', '.join(k_cols) or 'source_row_id'}).",
        },
    ]

    # C01: Phân tách rõ giá trị thập phân do điền khuyết (is_imputed == True) vs quan sát gốc
    if "is_imputed" in df_clean.columns and "sales" in df_clean.columns:
        imp_mask = df_clean["is_imputed"].astype(bool).to_numpy()
        s_vals = pd.to_numeric(df_clean["sales"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        is_frac = np.abs(s_vals - np.round(s_vals)) > 1e-6
        obs_frac_cnt = int((~imp_mask & is_frac).sum())
        imp_frac_cnt = int((imp_mask & is_frac).sum())
        imp_total_cnt = int(imp_mask.sum())
        rows_ver.append({
            "Nhóm kiểm chứng": "5. Phân tách thập phân (Quan sát gốc vs is_imputed)",
            "Tử số vi phạm": imp_frac_cnt,
            "Mẫu số kiểm định": n_rows,
            "Tỷ lệ (%)": round(100.0 * imp_frac_cnt / n_rows, 4),
            "Trạng thái": "Đã tách bạch theo cờ",
            "Ghi chú nghiệp vụ": (
                f"Quan sát gốc có phần lẻ cân ký/sửa tỷ lệ (~is_imputed): {fmt_int(obs_frac_cnt)} dòng; "
                f"thập phân sinh bởi rolling_median_14 (is_imputed == True): "
                f"{fmt_int(imp_frac_cnt)} / {fmt_int(imp_total_cnt)} dòng điền khuyết "
                "(bị loại khỏi is_reliable_target)."
            ),
        })
    elif "is_promo_imputed" in df_clean.columns or "is_tx_imputed" in df_clean.columns:
        flag_c = "is_promo_imputed" if "is_promo_imputed" in df_clean.columns else "is_tx_imputed"
        imp_cnt = int(df_clean[flag_c].astype(bool).sum())
        rows_ver.append({
            "Nhóm kiểm chứng": f"5. Phân tách Quan sát gốc vs {flag_c}",
            "Tử số vi phạm": imp_cnt,
            "Mẫu số kiểm định": n_rows,
            "Tỷ lệ (%)": round(100.0 * imp_cnt / n_rows, 4),
            "Trạng thái": "Đã gắn cờ đầy đủ",
            "Ghi chú nghiệp vụ": (
                f"Quan sát gốc (~{flag_c}): {fmt_int(n_rows - imp_cnt)} dòng; "
                f"giá trị điền khuyết nhân quả: {fmt_int(imp_cnt)} dòng (đã ép kiểu nguyên sạch)."
            ),
        })

    return pd.DataFrame(rows_ver)


def _parse_mixed_dates_series(series: pd.Series) -> pd.Series:
    """Chuẩn hóa chuỗi ngày lẫn '/' và '-', trả về NaT cho token khuyết ẩn."""
    s = series.astype(str).str.strip()
    s = s.where(~s.isin(MISSING_TOKENS), np.nan)
    s = s.str.replace("/", "-", regex=False)
    return pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")


def _expected_clean_text_series(
    s_strip: pd.Series,
    col: str,
    table_key: str = "",
) -> Optional[pd.Series]:
    """Chuỗi kỳ vọng sau chuẩn hóa HOA/thường & sửa cắt cụt theo schema từng trường."""
    s_up = s_strip.str.upper()
    s_lo = s_strip.str.lower()
    if col == "city":
        return s_lo.map({k.lower(): k for k in CITY_TO_STATE}).fillna(s_strip.str.title())
    if col == "state":
        return s_lo.map({v.lower(): v for v in STATE_TO_PRIMARY_CITY}).fillna(s_strip.str.title())
    if col == "type":
        is_hol = (table_key == "holidays") or (
            table_key != "stores" and s_up.isin(HOLIDAY_TYPE_MAP.keys()).any()
        )
        if is_hol:
            return s_up.map(HOLIDAY_TYPE_MAP).fillna(s_strip.str.title())
        return s_up
    if col == "locale":
        return s_up.map(HOLIDAY_LOCALE_MAP).fillna(s_strip.str.title())
    if col == "locale_name":
        return s_lo.map(CANONICAL_LOCALE_NAMES).fillna(s_strip.str.title())
    if col == "family":
        return s_up.replace({
            "SCHOOL AND OFFICE SUPPLI": "SCHOOL AND OFFICE SUPPLIES",
            "PLAYERS AND ELECTRONI": "PLAYERS AND ELECTRONICS",
        })
    return None


def audit_raw_series_flags(
    series: pd.Series,
    col: str,
    table_key: str = "",
    sample_numeric: bool = False,
) -> Dict[str, Any]:
    """D05 + D08 + P0 01: Kiểm toán vector hóa 1 cột thô dùng chung schema validator (bắt cả lỗi kiểu/miền)."""
    s_raw = series.astype(str)
    s_strip = s_raw.str.strip()
    n = len(s_raw)

    sub = extract_format_subflags(series, table_key=table_key, col=col)
    sch = validate_column_schema(series, table_key=table_key, col=col)

    is_miss = sch["missing"]
    ws_mask = sub["whitespace"]
    unit_mask = sub["unit_noise"]
    comma_mask = sub["comma_decimal"]
    slash_mask = sub["slash_dates"]
    dash_mask = (
        (~is_miss) & s_strip.str.match(DASH_DATE_RE, na=False)
        if col == "date"
        else pd.Series(False, index=s_raw.index)
    )
    trunc_mask = sub["truncation"]
    case_norm_mask = sub["case_mismatch"]

    case_frag = 0
    if col in TEXT_SCHEMA_COLS:
        valid_txt = s_strip[~is_miss]
        case_frag = max(0, int(s_raw[~is_miss].nunique()) - int(valid_txt.str.upper().nunique()))

    m_m1 = pd.Series(False, index=s_raw.index)
    m_9999 = pd.Series(False, index=s_raw.index)
    sent_mask = pd.Series(False, index=s_raw.index)
    neg_mask = pd.Series(False, index=s_raw.index)
    outlier_mask = pd.Series(False, index=s_raw.index)
    numeric_sample = pd.Series(dtype=np.float64)

    # D05: Sentinel (-1 / 9999), âm vô lý & vượt ngưỡng CHỈ kiểm tra trên cột đo lường (KHÔNG áp cho id / store_nbr)
    if col in MEASUREMENT_SENTINEL_COLS:
        if col == "transferred":
            m_m1 = s_strip == "-1"
            m_9999 = s_strip == "9999"
            sent_mask = m_m1 | m_9999
        else:
            nums = strip_unit_to_num(s_strip)
            m_m1 = nums == -1
            m_9999 = nums == 9999
            sent_mask = m_m1 | m_9999
            neg_mask = (nums < 0) & (~m_m1)
            if col in RAW_OUTLIER_RATIONALES:
                bound = RAW_OUTLIER_RATIONALES[col][0]
                outlier_mask = (nums > bound) & (~m_9999)
            if sample_numeric:
                numeric_sample = nums.dropna()
                if len(numeric_sample) > 50_000:
                    numeric_sample = numeric_sample.sample(50_000, random_state=42)
    elif sample_numeric and col in {"store_nbr"}:
        numeric_sample = strip_unit_to_num(s_strip).dropna()
        if len(numeric_sample) > 50_000:
            numeric_sample = numeric_sample.sample(50_000, random_state=42)

    domain_mask = sch["domain_error"]
    non_overlap_domain = domain_mask & (~neg_mask)

    flag_count = (
        is_miss.to_numpy(dtype=np.int8)
        + ws_mask.to_numpy(dtype=np.int8)
        + unit_mask.to_numpy(dtype=np.int8)
        + comma_mask.to_numpy(dtype=np.int8)
        + slash_mask.to_numpy(dtype=np.int8)
        + trunc_mask.to_numpy(dtype=np.int8)
        + case_norm_mask.to_numpy(dtype=np.int8)
        + sent_mask.to_numpy(dtype=np.int8)
        + neg_mask.to_numpy(dtype=np.int8)
        + outlier_mask.to_numpy(dtype=np.int8)
        + non_overlap_domain.to_numpy(dtype=np.int8)
    )

    ws_breakdown = classify_whitespace_series(s_raw)
    unit_or_comma = int((unit_mask | comma_mask).sum())
    trunc_or_case = int((trunc_mask | case_norm_mask).sum())
    sent_neg_out = int((sent_mask | neg_mask | outlier_mask).sum())

    return {
        "rows": n,
        "actual_miss": int(is_miss.sum()),
        "extra_ws": ws_breakdown["total_whitespace_cells"],
        "ws_breakdown": ws_breakdown,
        "unit_noise": int(unit_mask.sum()),
        "comma_dec": int(comma_mask.sum()),
        "slash_dates": int(slash_mask.sum()),
        "dash_dates": int(dash_mask.sum()),
        "truncations": int(trunc_mask.sum()),
        "case_norm_errors": int(case_norm_mask.sum()),
        "case_frag": case_frag,
        "sent_m1": int(m_m1.sum()),
        "sent_9999": int(m_9999.sum()),
        "neg_anom": int(neg_mask.sum()),
        "outliers_100x": int(outlier_mask.sum()),
        "domain_errors": int(domain_mask.sum()),
        "unit_or_comma_cells": unit_or_comma,
        "trunc_or_case_cells": trunc_or_case,
        "sent_neg_out_cells": sent_neg_out,
        "unique_dirty_cells": int((flag_count >= 1).sum()),
        "multi_error_cells": int((flag_count >= 2).sum()),
        "total_flag_mentions": int(flag_count.sum()),
        "is_miss_mask": is_miss,
        "ws_mask": ws_mask,
        "numeric_sample": numeric_sample,
    }


def attach_source_row_id(df_raw: pd.DataFrame) -> pd.DataFrame:
    """D01: Gắn cột định danh nguồn bất biến source_row_id = 0..N-1 trước mọi thao tác sort/dedup."""
    out = df_raw.copy()
    if "source_row_id" not in out.columns:
        out["source_row_id"] = np.arange(len(out), dtype=np.int64)
    return out


def _recover_tx_dates_with_source_id(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Khôi phục ngày đơn điệu trên transactions kèm source_row_id bất biến rồi sort & dedup."""
    r_src = attach_source_row_id(df_raw)
    work = pd.DataFrame({
        "source_row_id": r_src["source_row_id"].to_numpy(dtype=np.int64),
        "date": _parse_mixed_dates_series(r_src["date"]),
        "store_nbr": pd.to_numeric(strip_unit_to_num(r_src["store_nbr"]), errors="coerce"),
        "transactions": strip_unit_to_num(r_src["transactions"]).to_numpy(dtype=np.float64),
    })
    work.loc[work["transactions"].isin([-1.0, 9999.0]), "transactions"] = np.nan
    work["transactions"] = work["transactions"].abs()

    n = len(work)
    dates_arr = work["date"].to_numpy()
    stores_arr = work["store_nbr"].to_numpy()
    next_valid = np.full(n, -1, dtype=np.int32)
    nxt = -1
    for i in range(n - 1, -1, -1):
        if pd.notna(dates_arr[i]):
            nxt = i
        next_valid[i] = nxt

    last_dt: Optional[pd.Timestamp] = None
    last_st = -1
    d_col_i = work.columns.get_loc("date")
    for i in range(n):
        d_i = dates_arr[i]
        if pd.notna(d_i):
            last_dt = pd.Timestamp(d_i)
            last_st = int(stores_arr[i]) if pd.notna(stores_arr[i]) else -1
            continue
        nv_i = next_valid[i]
        next_dt = pd.Timestamp(dates_arr[nv_i]) if nv_i >= 0 else None
        st_i = int(stores_arr[i]) if pd.notna(stores_arr[i]) else -1
        if last_dt is not None and next_dt is not None:
            if last_dt == next_dt:
                work.iat[i, d_col_i] = last_dt
                last_st = st_i
            elif (next_dt - last_dt).days == 1:
                if st_i <= last_st:
                    work.iat[i, d_col_i] = next_dt
                    last_dt = next_dt
                else:
                    work.iat[i, d_col_i] = last_dt
                last_st = st_i

    valid = work.dropna(subset=["date", "store_nbr"]).copy()
    valid["store_nbr"] = valid["store_nbr"].astype(np.int16)
    valid = valid.sort_values(["date", "store_nbr", "transactions"], na_position="last", kind="mergesort")
    valid = valid.drop_duplicates(subset=["date", "store_nbr"], keep="first").reset_index(drop=True)
    return valid


def _recover_holidays_dates_with_source_id(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Khôi phục ngày lễ đơn điệu kèm source_row_id bất biến trước khi dropna & sort."""
    r_src = attach_source_row_id(df_raw)
    work = pd.DataFrame({
        "source_row_id": r_src["source_row_id"].to_numpy(dtype=np.int64),
        "date": _parse_mixed_dates_series(r_src["date"]),
        "description": r_src["description"].astype(str).str.strip().where(
            lambda x: ~x.isin(MISSING_TOKENS), "Unknown Event"
        ),
    })
    n = len(work)
    dates_arr = work["date"].to_numpy()
    descs = work["description"].str.lower().tolist()
    date_prov: List[str] = ["observed" if pd.notna(d) else "" for d in work["date"]]
    next_valid = np.full(n, -1, dtype=np.int32)
    nxt = -1
    for i in range(n - 1, -1, -1):
        if pd.notna(dates_arr[i]):
            nxt = i
        next_valid[i] = nxt

    last_dt: Optional[pd.Timestamp] = None
    d_col_i = work.columns.get_loc("date")
    for i in range(n):
        d_i = dates_arr[i]
        if pd.notna(d_i):
            last_dt = pd.Timestamp(d_i)
            continue
        nv_i = next_valid[i]
        next_dt = pd.Timestamp(dates_arr[nv_i]) if nv_i >= 0 else None
        if last_dt is not None and next_dt is not None and last_dt == next_dt:
            work.iat[i, d_col_i] = last_dt
            date_prov[i] = "sandwich_exact"
            continue
        rec_match = _standalone_match_national_or_terremoto(descs[i], last_dt, next_dt)
        if rec_match is not None:
            cand_dt, prov_tag = rec_match
            work.iat[i, d_col_i] = cand_dt
            date_prov[i] = prov_tag

    work["date_provenance"] = date_prov
    return work


def _validate_strict_source_ids(series: pd.Series, side: str, key: str) -> np.ndarray:
    """C02: Bắt buộc source_row_id không NaN/Inf, là số nguyên chính xác (cấm 1.5) và duy nhất."""
    if pd.api.types.is_bool_dtype(series):
        raise ValueError(f"[{key}] {side}.source_row_id không phải số nguyên.")
    nums = pd.to_numeric(series, errors="coerce")
    if nums.isna().any():
        raise ValueError(f"[{key}] {side}.source_row_id chứa NaN hoặc giá trị không hợp lệ.")
    arr = nums.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"[{key}] {side}.source_row_id chứa giá trị Inf/-Inf.")
    if not np.all(np.floor(arr) == arr):
        raise ValueError(f"[{key}] {side}.source_row_id không phải số nguyên (phát hiện số thực lẻ).")
    int_arr = arr.astype(np.int64)
    if len(np.unique(int_arr)) != len(int_arr):
        raise ValueError(f"[{key}] {side}.source_row_id bị trùng lặp.")
    return int_arr


def align_raw_and_clean_by_source_id(
    key: str,
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    dropped_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """D01 + P0 03 + C02: Kiểm tra toàn vẹn source_row_id, bảo toàn clean ∪ dropped == raw và merge 1-1."""
    r_src = attach_source_row_id(raw_df)
    c_src = clean_df.copy()

    # 1. Ưu tiên tuyệt đối cột source_row_id với kiểm tra nghiêm ngặt C02 + validate='one_to_one'
    if "source_row_id" in c_src.columns:
        r_ids = _validate_strict_source_ids(r_src["source_row_id"], "raw", key)
        c_ids = _validate_strict_source_ids(c_src["source_row_id"], "clean", key)

        r_set = set(r_ids.tolist())
        c_set = set(c_ids.tolist())
        extra_ids = c_set - r_set
        if extra_ids:
            raise ValueError(
                f"[{key}] Bảng clean chứa {len(extra_ids)} source_row_id lạ nằm ngoài raw: {sorted(extra_ids)[:5]}"
            )

        effective_dropped = dropped_df
        if effective_dropped is None:
            disk_dropped = _read_optional_csv("dropped_records.csv")
            audit_sum = _read_optional_csv("audit_summary.csv")
            if disk_dropped is not None and audit_sum is not None:
                tbl_row = audit_sum.loc[audit_sum["table_key"] == key, "rows"]
                if len(tbl_row) > 0 and int(tbl_row.iloc[0]) == len(r_src):
                    effective_dropped = disk_dropped

        if effective_dropped is not None:
            d_sub = (
                effective_dropped.loc[effective_dropped["table"] == key]
                if "table" in effective_dropped.columns
                else effective_dropped
            )
            d_ids = (
                _validate_strict_source_ids(d_sub["source_row_id"], "dropped", key)
                if len(d_sub) > 0
                else np.empty(0, dtype=np.int64)
            )
            d_set = set(d_ids.tolist())
            overlap = c_set & d_set
            if overlap:
                raise ValueError(
                    f"[{key}] Vi phạm bảo toàn: clean_ids ∩ dropped_ids != ∅ ({sorted(overlap)[:5]})."
                )
            union_set = c_set | d_set
            if union_set != r_set:
                raise ValueError(
                    f"[{key}] Vi phạm bảo toàn: clean_ids ∪ dropped_ids != raw_ids "
                    f"(thiếu={len(r_set - union_set)}, thừa={len(union_set - r_set)})."
                )

        r_al = r_src.copy()
        c_al = c_src.copy()
        r_al["source_row_id"] = r_ids
        c_al["source_row_id"] = c_ids
        r_cols = [c for c in r_al.columns if c != "source_row_id"]
        c_cols = [c for c in c_al.columns if c != "source_row_id"]
        joined = pd.merge(
            c_al.rename(columns={c: f"__c__{c}" for c in c_cols}),
            r_al.rename(columns={c: f"__r__{c}" for c in r_cols}),
            on="source_row_id",
            how="inner",
            validate="one_to_one",
        )
        r_out = joined[[f"__r__{c}" for c in r_cols] + ["source_row_id"]].rename(
            columns={f"__r__{c}": c for c in r_cols}
        ).reset_index(drop=True)
        c_out = joined[[f"__c__{c}" for c in c_cols] + ["source_row_id"]].rename(
            columns={f"__c__{c}": c for c in c_cols}
        ).reset_index(drop=True)
        return r_out, c_out

    # 2. Bảng lưới / submission có khóa id
    if ("id" in r_src.columns) and ("id" in c_src.columns):
        r_id_num = pd.to_numeric(r_src["id"].astype(str).str.strip(), errors="coerce")
        c_id_num = pd.to_numeric(c_src["id"], errors="coerce")
        if (
            len(r_src) == len(c_src)
            and r_id_num.notna().all()
            and c_id_num.notna().all()
            and np.array_equal(r_id_num.to_numpy(dtype=np.int64), c_id_num.to_numpy(dtype=np.int64))
        ):
            c_al = c_src.reset_index(drop=True)
            c_al["source_row_id"] = r_src["source_row_id"].to_numpy(dtype=np.int64)
            return r_src.reset_index(drop=True), c_al
        r_tmp = (
            r_src.assign(_id_join=r_id_num)
            .dropna(subset=["_id_join"])
            .drop_duplicates("_id_join")
            .set_index("_id_join")
        )
        c_valid = c_src.loc[c_id_num.isin(r_tmp.index)].copy().reset_index(drop=True)
        r_al = r_tmp.loc[pd.to_numeric(c_valid["id"], errors="coerce")].reset_index(drop=True)
        c_valid["source_row_id"] = r_al["source_row_id"].to_numpy(dtype=np.int64)
        return r_al.drop(columns=["_id_join"], errors="ignore"), c_valid

    # 3. Bảng stores: khóa chính store_nbr
    if key == "stores" and "store_nbr" in r_src.columns and "store_nbr" in c_src.columns:
        r_st = pd.to_numeric(strip_unit_to_num(r_src["store_nbr"]), errors="coerce")
        r_tmp = (
            r_src.assign(_st_join=r_st)
            .dropna(subset=["_st_join"])
            .drop_duplicates("_st_join")
            .set_index("_st_join")
        )
        c_st = pd.to_numeric(c_src["store_nbr"], errors="coerce")
        c_valid = c_src.loc[c_st.isin(r_tmp.index)].copy().reset_index(drop=True)
        r_al = r_tmp.loc[pd.to_numeric(c_valid["store_nbr"], errors="coerce")].reset_index(drop=True)
        c_valid["source_row_id"] = r_al["source_row_id"].to_numpy(dtype=np.int64)
        return r_al.drop(columns=["_st_join"], errors="ignore"), c_valid

    # 4. Bảng transactions (nếu test truyền bản thiếu source_row_id): tái dựng map (date, store_nbr) -> source_row_id
    if key == "transactions":
        tx_map = _recover_tx_dates_with_source_id(r_src)[["date", "store_nbr", "source_row_id"]]
        c_tmp = c_src.copy()
        c_tmp["date"] = pd.to_datetime(c_tmp["date"])
        c_tmp["store_nbr"] = pd.to_numeric(c_tmp["store_nbr"], errors="coerce").astype(np.int16)
        c_joined = c_tmp.merge(tx_map, on=["date", "store_nbr"], how="inner", validate="one_to_one")
        r_idx = r_src.set_index("source_row_id", drop=False)
        r_al = r_idx.loc[c_joined["source_row_id"]].reset_index(drop=True)
        return r_al, c_joined.reset_index(drop=True)

    # 5. Bảng holidays: bắt buộc có source_row_id (từ chối heuristic date+description dễ lệch ngữ nghĩa khi xáo trộn)
    if key == "holidays":
        raise ValueError(
            "[holidays] Thiếu cột source_row_id trong bảng sạch — "
            "từ chối fallback heuristic theo (date, description)."
        )

    # 6. Bảng oil: kiểm chứng khớp lịch bdate hoặc khóa date
    r_dates = _parse_mixed_dates_series(r_src["date"])
    c_dates = pd.to_datetime(c_src["date"])
    if r_dates.notna().all() and r_dates.is_unique:
        r_tmp = r_src.assign(_d_join=r_dates).set_index("_d_join")
        c_valid = c_src.loc[c_dates.isin(r_tmp.index)].copy().reset_index(drop=True)
        r_al = r_tmp.loc[pd.to_datetime(c_valid["date"])].reset_index(drop=True)
        c_valid["source_row_id"] = r_al["source_row_id"].to_numpy(dtype=np.int64)
        return r_al.drop(columns=["_d_join"], errors="ignore"), c_valid

    if len(r_src) == len(c_src) and (r_dates[r_dates.notna()].to_numpy() == c_dates[r_dates.notna()].to_numpy()).all():
        c_al = c_src.reset_index(drop=True)
        c_al["source_row_id"] = r_src["source_row_id"].to_numpy(dtype=np.int64)
        return r_src.reset_index(drop=True), c_al

    raise ValueError(f"[{key}] Không thể căn chỉnh khóa source_row_id giữa bảng thô và bảng sạch.")


def _classify_sample_change(
    raw_val: str,
    clean_val: Any,
    col: str,
    table_key: str = "train",
    is_row_imputed: bool = False,
) -> Tuple[str, str, str, str]:
    """D04: Gắn (Loại lỗi, rule_id chính xác theo bảng, Mô tả quy tắc, Trạng thái)."""
    s_strip = raw_val.strip()
    if s_strip in MISSING_TOKENS:
        if table_key in {"train", "test"} and col in {"date", "family", "store_nbr"}:
            return (
                "Suy luận khóa lưới ID",
                "R01_ID_GRID_RECOVERY",
                RULE_DESCRIPTIONS["R01_ID_GRID_RECOVERY"],
                "Khôi phục cấu trúc từ khóa chính id",
            )
        if table_key in {"transactions", "holidays"} and col == "date":
            return (
                "Khôi phục ngày đơn điệu / Lịch BDate",
                "R02_MONOTONIC_DATE_RECOVERY",
                RULE_DESCRIPTIONS["R02_MONOTONIC_DATE_RECOVERY"],
                "Khôi phục ngày đơn điệu từ thứ tự bản ghi",
            )
        if table_key == "oil" and col == "date":
            return (
                "Khôi phục ngày đơn điệu / Lịch BDate",
                "R02B_BDATE_CALENDAR",
                RULE_DESCRIPTIONS["R02B_BDATE_CALENDAR"],
                "Khôi phục lịch ngày làm việc Mon–Fri",
            )
        if table_key == "stores" and col in {"city", "state", "type", "cluster"}:
            return (
                "Chuẩn hóa chuỗi/cắt cụt",
                "R03B_STORE_ATTR_INFERENCE",
                RULE_DESCRIPTIONS["R03B_STORE_ATTR_INFERENCE"],
                "Giá trị suy luận / quy ước an toàn",
            )
        if col in {"type", "locale", "locale_name", "description"} and table_key == "holidays":
            return (
                "Chuẩn hóa chuỗi/cắt cụt",
                "R03_TEXT_NORMALIZATION",
                "Suy luận từ mô tả sự kiện / địa danh chuẩn Ecuador",
                "Giá trị suy luận từ ngữ cảnh",
            )
        return (
            "Điền khuyết chuỗi thời gian",
            "R06_TIME_SERIES_IMPUTE",
            RULE_DESCRIPTIONS["R06_TIME_SERIES_IMPUTE"],
            "Giá trị ước lượng (không phải quan sát thực)",
        )

    if col in MEASUREMENT_SENTINEL_COLS:
        if col == "transferred":
            if s_strip in {"-1", "9999"}:
                return (
                    "Điền khuyết chuỗi thời gian",
                    "R06_TIME_SERIES_IMPUTE",
                    "Chuyển Sentinel (-1 / 9999) về trạng thái khuyết hoặc đối chiếu Transfer",
                    "Trạng thái khuyết kiểm chứng / đối chiếu",
                )
            if UNIT_RE.search(s_strip):
                return (
                    "Sửa định dạng đơn vị/dấu phẩy",
                    "R04_UNIT_DECIMAL_PARSE",
                    RULE_DESCRIPTIONS["R04_UNIT_DECIMAL_PARSE"],
                    "Chuẩn hóa từ quan sát thực",
                )
            return (
                "Chuẩn hóa chuỗi/cắt cụt",
                "R03_TEXT_NORMALIZATION",
                RULE_DESCRIPTIONS["R03_TEXT_NORMALIZATION"],
                "Chuẩn hóa từ quan sát thực",
            )

        parsed = strip_unit_to_num(pd.Series([raw_val])).iloc[0]
        if pd.notna(parsed) and (parsed == -1 or parsed == 9999):
            return (
                "Điền khuyết chuỗi thời gian",
                "R06_TIME_SERIES_IMPUTE",
                "Thay mã Sentinel (-1 / 9999) thành NaN rồi điền khuyết nhân quả",
                "Giá trị ước lượng (không phải quan sát thực)",
            )
        if pd.notna(parsed) and parsed < 0:
            return (
                "Hiệu chỉnh ngoại lai vượt ngưỡng",
                "R05_OUTLIER_SCALE_FIX",
                "Đảo dấu âm vô lý (abs) thành sản lượng dương hợp lệ",
                "Hiệu chỉnh dấu từ quan sát thô",
            )
        bound = RAW_OUTLIER_RATIONALES.get(col, (1e9, ""))[0]
        if (
            pd.notna(parsed)
            and ((parsed > bound) or (col == "cluster" and parsed > 17))
            and pd.notna(clean_val)
            and abs(float(clean_val)) < parsed
        ):
            return (
                "Hiệu chỉnh ngoại lai vượt ngưỡng",
                "R05_OUTLIER_SCALE_FIX",
                RULE_DESCRIPTIONS["R05_OUTLIER_SCALE_FIX"],
                "Hiệu chỉnh tỷ lệ từ quan sát thô",
            )
        if UNIT_RE.search(s_strip) or "," in s_strip:
            return (
                "Sửa định dạng đơn vị/dấu phẩy",
                "R04_UNIT_DECIMAL_PARSE",
                RULE_DESCRIPTIONS["R04_UNIT_DECIMAL_PARSE"],
                "Chuẩn hóa từ quan sát thực",
            )
        if is_row_imputed:
            return (
                "Điền khuyết chuỗi thời gian",
                "R06_TIME_SERIES_IMPUTE",
                RULE_DESCRIPTIONS["R06_TIME_SERIES_IMPUTE"],
                "Giá trị ước lượng (không phải quan sát thực)",
            )
        return (
            "Chuẩn hóa chuỗi/cắt cụt",
            "R03_TEXT_NORMALIZATION",
            RULE_DESCRIPTIONS["R03_TEXT_NORMALIZATION"],
            "Chuẩn hóa từ quan sát thực",
        )

    if col in {"id", "store_nbr"} and (UNIT_RE.search(s_strip) or "," in s_strip):
        return (
            "Sửa định dạng đơn vị/dấu phẩy",
            "R04_UNIT_DECIMAL_PARSE",
            RULE_DESCRIPTIONS["R04_UNIT_DECIMAL_PARSE"],
            "Chuẩn hóa từ quan sát thực",
        )

    if col == "date" and "/" in s_strip:
        return (
            "Chuẩn hóa chuỗi/cắt cụt",
            "R03_TEXT_NORMALIZATION",
            "Chuẩn hóa định dạng YYYY/MM/DD → ISO YYYY-MM-DD",
            "Chuẩn hóa từ quan sát thực",
        )

    if is_row_imputed:
        return (
            "Điền khuyết chuỗi thời gian",
            "R06_TIME_SERIES_IMPUTE",
            RULE_DESCRIPTIONS["R06_TIME_SERIES_IMPUTE"],
            "Giá trị ước lượng (không phải quan sát thực)",
        )

    return (
        "Chuẩn hóa chuỗi/cắt cụt",
        "R03_TEXT_NORMALIZATION",
        RULE_DESCRIPTIONS["R03_TEXT_NORMALIZATION"],
        "Chuẩn hóa từ quan sát thực",
    )


def build_before_after_samples(
    key: str,
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    error_filter: str = "Tất cả",
    col_filter: str = "Tất cả",
    search_query: str = "",
    max_rows: int = 120,
) -> pd.DataFrame:
    """D01 + D03 + D04: Truy xuất Trước/Sau theo source_row_id, lọc TRƯỚC phân trang, bắt HOA/thường & id."""
    cols_out = [
        "Bảng", "source_row_id", "ID / Chỉ mục nguồn", "Cột",
        "Giá trị gốc (repr)", "Hiển thị (␣)", "Giá trị sau",
        "rule_id", "Loại lỗi", "Quy tắc áp dụng", "Trạng thái",
    ]
    if raw_df is None or raw_df.empty or clean_df is None or clean_df.empty:
        return pd.DataFrame(columns=cols_out)

    r_view, c_view = align_raw_and_clean_by_source_id(key, raw_df, clean_df)
    if r_view.empty or c_view.empty:
        return pd.DataFrame(columns=cols_out)

    # D01: Bao gồm cả cột 'id' để truy xuất được ' 3000898'
    common_cols = [c for c in c_view.columns if c in r_view.columns and c != "source_row_id"]
    if col_filter != "Tất cả" and col_filter in common_cols:
        target_cols = [col_filter]
    else:
        target_cols = common_cols

    has_id = "id" in c_view.columns
    src_ids = c_view["source_row_id"].to_numpy(dtype=np.int64)

    # D03: Lọc theo điều kiện tìm kiếm TRƯỚC khi lấy mẫu / phân trang
    q_txt = (search_query or "").strip()
    if q_txt:
        row_hit = np.zeros(len(c_view), dtype=bool)
        q_clean_num = (
            q_txt.lower()
            .replace("id", "")
            .replace("source_row_id", "")
            .replace("row", "")
            .replace("=", "")
            .strip()
        )
        if q_clean_num.isdigit():
            q_num = int(q_clean_num)
            row_hit |= (src_ids == q_num)
            if has_id:
                c_id_arr = pd.to_numeric(c_view["id"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
                row_hit |= (c_id_arr == q_num)
        q_low = q_txt.lower()
        for col in target_cols:
            row_hit |= r_view[col].astype(str).str.lower().str.contains(q_low, regex=False, na=False).to_numpy()
            row_hit |= c_view[col].astype(str).str.lower().str.contains(q_low, regex=False, na=False).to_numpy()

        r_view = r_view.loc[row_hit].reset_index(drop=True)
        c_view = c_view.loc[row_hit].reset_index(drop=True)
        if r_view.empty:
            return pd.DataFrame(columns=cols_out)
        src_ids = c_view["source_row_id"].to_numpy(dtype=np.int64)

    if has_id:
        c_id_num = pd.to_numeric(c_view["id"], errors="coerce")
        id_labels = [
            f"ID {int(iv)}" if pd.notna(iv) else f"Row {int(sv)}"
            for iv, sv in zip(c_id_num, src_ids)
        ]
    else:
        id_labels = [f"Row {int(sv)}" for sv in src_ids]

    records: List[Dict[str, Any]] = []
    cap_per_col = max(15, max_rows // max(len(target_cols), 1) + 10)
    imp_sales = (
        c_view["is_imputed"].to_numpy(dtype=bool)
        if "is_imputed" in c_view.columns
        else np.zeros(len(c_view), dtype=bool)
    )
    imp_promo = (
        c_view["is_promo_imputed"].to_numpy(dtype=bool)
        if "is_promo_imputed" in c_view.columns
        else np.zeros(len(c_view), dtype=bool)
    )
    imp_tx = (
        c_view["is_tx_imputed"].to_numpy(dtype=bool)
        if "is_tx_imputed" in c_view.columns
        else np.zeros(len(c_view), dtype=bool)
    )

    for col in target_cols:
        s_r = r_view[col].astype(str)
        s_c = c_view[col]
        s_strip = s_r.str.strip()

        ws_chg = (s_r != s_strip).to_numpy(dtype=bool)
        miss_chg = s_strip.isin(MISSING_TOKENS).to_numpy(dtype=bool)

        if col in MEASUREMENT_SENTINEL_COLS and col != "transferred":
            nums_r = strip_unit_to_num(s_strip)
            c_num = pd.to_numeric(s_c, errors="coerce")
            unit_or_fmt = ((~pd.Series(miss_chg, index=s_r.index)) & (
                s_strip.str.contains(UNIT_RE, regex=True, na=False) | s_strip.str.contains(",", regex=False)
            )).to_numpy(dtype=bool)
            sent_m1_9999 = nums_r.isin([-1.0, 9999.0]).fillna(False).to_numpy(dtype=bool)
            neg_non_sent = ((nums_r < 0) & (~nums_r.isin([-1.0]))).fillna(False).to_numpy(dtype=bool)
            bound = RAW_OUTLIER_RATIONALES.get(col, (1e9, ""))[0]
            out_scale = (
                ((nums_r > bound) | (col == "cluster" and (nums_r > 17)))
                & (~nums_r.isin([9999.0]))
            ).fillna(False).to_numpy(dtype=bool)
            val_chg = (
                nums_r.notna() & c_num.notna() & (np.abs(nums_r - c_num) > 1e-4)
            ).fillna(False).to_numpy(dtype=bool)
            if col == "sales":
                col_imp = imp_sales
            elif col == "onpromotion":
                col_imp = imp_promo
            elif col == "transactions":
                col_imp = imp_tx
            else:
                col_imp = np.zeros(len(c_view), dtype=bool)
            diff_mask = ws_chg | miss_chg | unit_or_fmt | sent_m1_9999 | neg_non_sent | out_scale | val_chg | col_imp
        elif col in {"id", "store_nbr"}:
            unit_or_fmt = ((~pd.Series(miss_chg, index=s_r.index)) & (
                s_strip.str.contains(UNIT_RE, regex=True, na=False) | s_strip.str.contains(",", regex=False)
            )).to_numpy(dtype=bool)
            diff_mask = ws_chg | miss_chg | unit_or_fmt
        elif col == "date":
            slash_chg = (
                (~pd.Series(miss_chg, index=s_r.index)) & s_strip.str.contains("/", regex=False)
            ).to_numpy(dtype=bool)
            clean_d_str = pd.to_datetime(s_c, errors="coerce").dt.strftime("%Y-%m-%d").fillna("NaT")
            diff_mask = ws_chg | miss_chg | slash_chg | (s_strip != clean_d_str).to_numpy(dtype=bool)
        else:
            # D03: So sánh trực tiếp raw_str != clean_str (KHÔNG chuyển .upper()) để bắt chuẩn hóa HOA/thường
            clean_str = s_c.astype(str)
            diff_mask = ws_chg | miss_chg | (s_r != clean_str).to_numpy(dtype=bool)

        # D03: Tiền lọc vector hóa theo error_filter (hoặc rule_id) TRƯỚC khi lấy mẫu phân trang
        if error_filter == "Hiệu chỉnh ngoại lai vượt ngưỡng" or error_filter == "R05_OUTLIER_SCALE_FIX":
            if col not in (MEASUREMENT_SENTINEL_COLS - {"transferred"}):
                continue
            cand_mask = diff_mask & (neg_non_sent | out_scale)
        elif error_filter == "Sửa định dạng đơn vị/dấu phẩy" or error_filter == "R04_UNIT_DECIMAL_PARSE":
            if col in MEASUREMENT_SENTINEL_COLS and col != "transferred":
                cand_mask = diff_mask & unit_or_fmt & (~miss_chg) & (~sent_m1_9999) & (~neg_non_sent) & (~out_scale)
            elif col in {"id", "store_nbr"}:
                cand_mask = diff_mask & unit_or_fmt & (~miss_chg)
            elif col == "transferred":
                cand_mask = diff_mask & s_strip.str.contains(UNIT_RE, regex=True, na=False).to_numpy(dtype=bool)
            else:
                continue
        elif error_filter == "Suy luận khóa lưới ID" or error_filter == "R01_ID_GRID_RECOVERY":
            if not (key in {"train", "test"} and col in {"date", "family", "store_nbr"}):
                continue
            cand_mask = diff_mask & miss_chg
        elif error_filter == "Khôi phục ngày đơn điệu / Lịch BDate" or error_filter in {
            "R02_MONOTONIC_DATE_RECOVERY",
            "R02B_BDATE_CALENDAR",
        }:
            if not ((key in {"transactions", "holidays"} and col == "date") or (key == "oil" and col == "date")):
                continue
            cand_mask = diff_mask & miss_chg
        elif error_filter == "Điền khuyết chuỗi thời gian" or error_filter == "R06_TIME_SERIES_IMPUTE":
            if col in (MEASUREMENT_SENTINEL_COLS - {"transferred"}):
                cand_mask = diff_mask & (miss_chg | sent_m1_9999 | col_imp)
            elif col == "transferred":
                cand_mask = diff_mask & s_strip.isin(["-1", "9999"]).to_numpy(dtype=bool)
            else:
                continue
        elif error_filter == "Chuẩn hóa chuỗi/cắt cụt" or error_filter in {
            "R03_TEXT_NORMALIZATION",
            "R03B_STORE_ATTR_INFERENCE",
        }:
            cand_mask = diff_mask & (
                ws_chg | (col == "date") | (col in TEXT_SCHEMA_COLS) | (col in {"id", "store_nbr"})
            )
        else:
            cand_mask = diff_mask

        hit_positions = np.flatnonzero(cand_mask)
        if len(hit_positions) == 0:
            continue

        priority_positions: List[int] = []
        if has_id and 5976 in set(pd.to_numeric(c_view["id"], errors="coerce").dropna().astype(int).head(10000)):
            m_5976 = np.flatnonzero((pd.to_numeric(c_view["id"], errors="coerce") == 5976).to_numpy() & cand_mask)
            if len(m_5976) > 0:
                priority_positions.append(int(m_5976[0]))

        # Lấy đa dạng đầu + cuối (không bỏ sót các lỗi nằm cuối bảng)
        if error_filter == "Tất cả" and len(hit_positions) > cap_per_col * 3:
            head_p = hit_positions[:cap_per_col].tolist()
            tail_p = hit_positions[-cap_per_col:].tolist()
            step = max(1, len(hit_positions) // cap_per_col)
            mid_p = hit_positions[::step][:cap_per_col].tolist()
            extra_p: List[int] = []
            if col in (MEASUREMENT_SENTINEL_COLS - {"transferred"}):
                extra_p.extend(np.flatnonzero(cand_mask & out_scale)[:8].tolist())
                extra_p.extend(np.flatnonzero(cand_mask & unit_or_fmt)[:8].tolist())
                extra_p.extend(np.flatnonzero(cand_mask & neg_non_sent)[:6].tolist())
            candidate_list = priority_positions + extra_p + head_p + mid_p + tail_p
        else:
            candidate_list = priority_positions + hit_positions[: max_rows * 2].tolist()

        seen_pos = set()
        col_added = 0
        col_limit = max_rows if (error_filter != "Tất cả" or col_filter != "Tất cả" or q_txt) else cap_per_col
        for p in candidate_list:
            if p in seen_pos:
                continue
            seen_pos.add(p)
            raw_v = str(s_r.iloc[p])
            clean_v = s_c.iloc[p]
            row_imp = bool(
                (col == "sales" and imp_sales[p])
                or (col == "onpromotion" and imp_promo[p])
                or (col == "transactions" and imp_tx[p])
            )
            err_kind, rule_id, rule_txt, status_txt = _classify_sample_change(
                raw_v, clean_v, col, table_key=key, is_row_imputed=row_imp
            )
            if error_filter != "Tất cả" and error_filter not in {err_kind, rule_id}:
                continue

            if pd.isna(clean_v):
                clean_disp = "NaN/NaT (chưa xác minh / không nhìn tương lai)"
            elif isinstance(clean_v, (pd.Timestamp, dt.date, np.datetime64)):
                clean_disp = str(pd.Timestamp(clean_v).date())
            elif isinstance(clean_v, (float, np.floating)):
                clean_disp = f"{float(clean_v):.4g}" if abs(float(clean_v)) < 100 else f"{float(clean_v):.2f}"
            else:
                clean_disp = str(clean_v)

            records.append({
                "Bảng": key.capitalize(),
                "source_row_id": int(src_ids[p]),
                "ID / Chỉ mục nguồn": id_labels[p],
                "Cột": col,
                "Giá trị gốc (repr)": repr(raw_v),
                "Hiển thị (␣)": format_whitespace_visible(raw_v),
                "Giá trị sau": clean_disp,
                "rule_id": rule_id,
                "Loại lỗi": err_kind,
                "Quy tắc áp dụng": rule_txt,
                "Trạng thái": status_txt,
            })
            col_added += 1
            if len(records) >= max_rows or col_added >= col_limit:
                break
        if len(records) >= max_rows:
            break

    return pd.DataFrame(records, columns=cols_out)


# ==============================================================================
# 3. HÀM NẠP & XỬ LÝ DỮ LIỆU ĐỘC LẬP (@st.cache_data)
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_raw_table_cached(key: str) -> pd.DataFrame:
    """Đọc tệp CSV thô dưới dạng chuỗi để bảo toàn 100% token khuyết ẩn."""
    return pd.read_csv(find_csv_path(key), dtype=str, keep_default_na=False)


def _count_csv_default_na(key: str) -> Optional[int]:
    """F02: Đếm trực tiếp số ô NaN theo trình đọc pd.read_csv chuẩn theo chunk để tiết kiệm RAM."""
    path = find_csv_path(key)
    if not path.exists():
        return None
    total_na = 0
    for chunk in pd.read_csv(path, chunksize=250_000, low_memory=False):
        total_na += int(chunk.isna().sum().sum())
    return total_na


@st.cache_data(show_spinner="Đang kiểm toán phép hợp OR toàn bộ 7 bảng CSV thô...")
def compute_corpus_union_audit() -> pd.DataFrame:
    """D05 + D08 + F02: Tổng hợp kiểm toán 7 bảng theo đúng schema (tính default_na thực khi thiếu CSV)."""
    audit_sum = _read_optional_csv("audit_summary.csv")
    def_na_map = (
        dict(zip(audit_sum["table_key"], audit_sum["total_default_na"]))
        if audit_sum is not None
        else {}
    )
    coll_map = (
        dict(zip(audit_sum["table_key"], audit_sum["key_collisions"]))
        if audit_sum is not None
        else {}
    )
    dup_map = (
        dict(zip(audit_sum["table_key"], audit_sum["exact_duplicates"]))
        if audit_sum is not None
        else {}
    )

    rows: List[Dict[str, Any]] = []
    for key in RAW_FILENAMES:
        df_raw = load_raw_table_cached(key)
        u_dirty = 0
        multi_err = 0
        flags_tot = 0
        miss_tot = 0
        ws_tot = 0
        slash_tot = 0
        unit_comma_tot = 0
        trunc_case_tot = 0
        sent_neg_out_tot = 0
        domain_tot = 0
        for c in df_raw.columns:
            res = audit_raw_series_flags(df_raw[c], c, table_key=key, sample_numeric=False)
            u_dirty += res["unique_dirty_cells"]
            multi_err += res["multi_error_cells"]
            flags_tot += res["total_flag_mentions"]
            miss_tot += res["actual_miss"]
            ws_tot += res["extra_ws"]
            slash_tot += res["slash_dates"]
            unit_comma_tot += res["unit_or_comma_cells"]
            trunc_case_tot += res["trunc_or_case_cells"]
            sent_neg_out_tot += res["sent_neg_out_cells"]
            domain_tot += res.get("domain_errors", 0)

        n_rows = int(len(df_raw))
        n_cols = int(df_raw.shape[1])
        tot_cells = max(n_rows * n_cols, 1)
        if key in def_na_map and pd.notna(def_na_map[key]):
            def_na_val: Any = int(def_na_map[key])
        else:
            counted = _count_csv_default_na(key)
            def_na_val = counted if counted is not None else "N/A"
        gap_val: Any = max(0, miss_tot - def_na_val) if isinstance(def_na_val, int) else "N/A"
        rows.append({
            "table_key": key,
            "rows": n_rows,
            "cols": n_cols,
            "total_cells": tot_cells,
            "default_na": def_na_val,
            "actual_missing": miss_tot,
            "hidden_gap": gap_val,
            "extra_whitespace": ws_tot,
            "slash_dates": slash_tot,
            "unit_comma_cells": unit_comma_tot,
            "trunc_case_cells": trunc_case_tot,
            "sent_neg_out_cells": sent_neg_out_tot,
            "domain_errors": domain_tot,
            "unique_dirty_cells": u_dirty,
            "multi_error_cells": multi_err,
            "total_flag_mentions": flags_tot,
            "exact_duplicates": int(dup_map.get(key, 0)),
            "key_collisions": int(coll_map.get(key, 0)),
        })
        del df_raw

    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Đang kiểm toán trường dữ liệu...")
def profile_raw_column(key: str, col: str, top_n: int = 12) -> Dict[str, Any]:
    """Kiểm toán chi tiết 1 cột thô kèm phân rã 3 loại khoảng trắng, lệch HOA/thường và phép hợp OR."""
    path = find_csv_path(key)
    df_raw = load_raw_table_cached(key)
    df_def_col = pd.read_csv(path, usecols=[col], low_memory=False)[col]

    s_raw = df_raw[col].astype(str)
    s_strip = s_raw.str.strip()
    n = len(s_raw)
    default_na = int(df_def_col.isna().sum())

    res = audit_raw_series_flags(s_raw, col, table_key=key, sample_numeric=True)
    is_miss = res["is_miss_mask"]
    ws_mask = res["ws_mask"]
    ws_breakdown = res["ws_breakdown"]

    collisions = 0
    if key in ("train", "test"):
        d_c = _parse_mixed_dates_series(df_raw["date"])
        s_c = pd.to_numeric(df_raw["store_nbr"].str.strip(), errors="coerce")
        f_c = df_raw["family"].str.strip()
        collisions = int(pd.DataFrame({"d": d_c, "s": s_c, "f": f_c}).duplicated().sum())
    elif key == "transactions":
        d_c = _parse_mixed_dates_series(df_raw["date"])
        s_c = pd.to_numeric(df_raw["store_nbr"].str.strip(), errors="coerce")
        collisions = int(pd.DataFrame({"d": d_c, "s": s_c}).duplicated().sum())
    elif key == "oil":
        d_c = _parse_mixed_dates_series(df_raw["date"])
        collisions = int(d_c.duplicated().sum())

    vc = s_raw.value_counts(dropna=False).head(top_n).reset_index()
    vc.columns = ["Giá trị thô", "Tần số"]
    vc["Hiển thị (␣)"] = vc["Giá trị thô"].map(format_whitespace_visible)
    vc["Chuỗi gốc (repr)"] = vc["Giá trị thô"].map(repr)
    vc["Tỷ lệ (%)"] = (100.0 * vc["Tần số"] / max(n, 1)).round(2)
    vc = vc[["Hiển thị (␣)", "Chuỗi gốc (repr)", "Giá trị thô", "Tần số", "Tỷ lệ (%)"]]

    # Bảng mẫu khoảng trắng đầu/cuối nếu tồn tại (D04)
    ws_vc = pd.DataFrame(columns=["Hiển thị (␣)", "Chuỗi gốc (repr)", "Nhóm khoảng trắng", "Tần số"])
    if res["extra_ws"] > 0:
        ws_vals = s_raw[ws_mask].value_counts().head(12).reset_index()
        ws_vals.columns = ["raw", "Tần số"]

        def _grp(v: str) -> str:
            if len(v) > 0 and v.strip() == "":
                return "Chỉ khoảng trắng"
            ld = len(v) > 0 and v[0].isspace()
            tr = len(v) > 0 and v[-1].isspace()
            if ld and tr:
                return "Cả hai đầu"
            return "Khoảng trắng đầu" if ld else "Khoảng trắng cuối"

        ws_vc = pd.DataFrame({
            "Hiển thị (␣)": ws_vals["raw"].map(format_whitespace_visible),
            "Chuỗi gốc (repr)": ws_vals["raw"].map(repr),
            "Nhóm khoảng trắng": ws_vals["raw"].map(_grp),
            "Tần số": ws_vals["Tần số"],
        })

    tok_vc = s_strip[is_miss].replace({"": "<chuỗi rỗng ''>"}).value_counts().reset_index()
    tok_vc.columns = ["Token giá trị thiếu", "Số lượng"]
    tok_vc["Tỷ lệ (%)"] = (100.0 * tok_vc["Số lượng"] / max(n, 1)).round(2)

    out_bound, out_rat = RAW_OUTLIER_RATIONALES.get(
        col, (None, "Không áp dụng ngưỡng ngoại lai/Sentinel cho trường định danh/chuỗi.")
    )
    return {
        "rows": n,
        "default_na": default_na,
        "default_na_pct": round(100.0 * default_na / max(n, 1), 2),
        "actual_miss": res["actual_miss"],
        "actual_miss_pct": round(100.0 * res["actual_miss"] / max(n, 1), 2),
        "hidden_gap": max(0, res["actual_miss"] - default_na),
        "extra_ws": res["extra_ws"],
        "ws_breakdown": ws_breakdown,
        "ws_sample_table": ws_vc,
        "slash_dates": res["slash_dates"],
        "dash_dates": res["dash_dates"],
        "unit_noise": res["unit_noise"],
        "comma_dec": res["comma_dec"],
        "truncations": res["truncations"],
        "case_norm_errors": res["case_norm_errors"],
        "case_frag": res["case_frag"],
        "sent_m1": res["sent_m1"],
        "sent_9999": res["sent_9999"],
        "neg_anom": res["neg_anom"],
        "outliers_100x": res["outliers_100x"],
        "domain_errors": res.get("domain_errors", 0),
        "outlier_bound": out_bound,
        "outlier_rationale": out_rat,
        "unique_dirty_cells": res["unique_dirty_cells"],
        "multi_error_cells": res["multi_error_cells"],
        "total_flag_mentions": res["total_flag_mentions"],
        "collisions": collisions,
        "freq_table": vc,
        "token_table": tok_vc,
        "numeric_sample": res["numeric_sample"],
        "nunique_raw": int(s_raw.nunique()),
    }


def _standalone_infer_holiday_type(desc: Any) -> Optional[str]:
    """F03: Suy luận loại sự kiện lễ từ mô tả Ecuador đồng bộ 100% với src.cleaner."""
    if pd.isna(desc):
        return None
    d = str(desc).strip().lower()
    if "recupero" in d:
        return "Work Day"
    if any(kw in d for kw in ("mundial", "black friday", "cyber monday", "terremoto", "madre")):
        return "Event"
    if "puente" in d:
        return "Bridge"
    if "traslado" in d:
        return "Transfer"
    if any(kw in d for kw in ("navidad-", "navidad+")):
        return "Additional"
    return None


def _standalone_infer_holiday_locale(desc: Any) -> Optional[str]:
    """F03: Suy luận phạm vi địa lý (Local/Regional/National) từ mô tả khi thiếu locale."""
    if pd.isna(desc):
        return None
    d = str(desc).strip().lower()
    if "cantonizacion" in d:
        return "Local"
    if "provincializacion" in d:
        return "Regional"
    if any(kw in d for kw in ("navidad", "viernes santo", "carnaval", "difuntos", "trabajo")):
        return "National"
    return None


def _standalone_clean_holidays(r_src: pd.DataFrame) -> pd.DataFrame:
    """F03: Fallback làm sạch bảng holidays đồng bộ 100% với src.cleaner.clean_holidays."""
    rec = _recover_holidays_dates_with_source_id(r_src)
    r_full = r_src.copy()
    desc_full = r_full["description"].astype(str).str.strip().where(
        lambda x: ~x.isin(MISSING_TOKENS), "Unknown Event"
    )
    t_full = (
        r_full["type"].astype(str).str.strip()
        .where(lambda x: ~x.isin(MISSING_TOKENS), np.nan)
        .str.upper()
        .map(HOLIDAY_TYPE_MAP)
    )
    obs_desc_map = (
        pd.DataFrame({"d": desc_full.str.lower(), "t": t_full})
        .dropna(subset=["t"])
        .groupby("d")["t"]
        .agg(lambda x: x.mode().iloc[0])
        .to_dict()
    )
    for idx in t_full.index[t_full.isna()]:
        dv = desc_full.at[idx]
        inf_t = _standalone_infer_holiday_type(dv) or obs_desc_map.get(str(dv).lower())
        if inf_t is not None:
            t_full.at[idx] = inf_t
    t_full = t_full.fillna("Holiday")

    loc_full = (
        r_full["locale"].astype(str).str.strip()
        .where(lambda x: ~x.isin(MISSING_TOKENS), np.nan)
        .str.upper()
        .map(HOLIDAY_LOCALE_MAP)
    )
    ln_raw = r_full["locale_name"].astype(str).str.strip().where(lambda x: ~x.isin(MISSING_TOKENS), np.nan)
    ln_full = ln_raw.str.lower().map(CANONICAL_LOCALE_NAMES).fillna(ln_raw.str.title())
    loc_full = loc_full.where(~(loc_full.isna() & (ln_full == "Ecuador")), "National")
    loc_full = loc_full.where(~(loc_full.isna() & ln_full.isin(CITY_TO_STATE.keys())), "Local")
    loc_full = loc_full.where(~(loc_full.isna() & ln_full.isin(STATE_TO_PRIMARY_CITY.keys())), "Regional")
    for idx in loc_full.index[loc_full.isna()]:
        inf_l = _standalone_infer_holiday_locale(desc_full.at[idx])
        if inf_l is not None:
            loc_full.at[idx] = inf_l
    for idx in ln_full.index[ln_full.isna()]:
        inf_ln = _standalone_infer_locale_name(desc_full.at[idx], loc_full.at[idx])
        if inf_ln is not None:
            ln_full.at[idx] = inf_ln

    tr_s = r_full["transferred"].astype(str).str.strip().where(lambda x: ~x.isin(MISSING_TOKENS), np.nan)
    tr_s = tr_s.str.replace(UNIT_RE, "", regex=True).str.strip()
    tr_s = tr_s.where(~tr_s.isin({"-1", "9999", ""}), np.nan)
    tr_full = pd.Series(tr_s.str.lower().map({"true": True, "false": False}), index=r_full.index, dtype="boolean")

    # Đối chiếu Transfer trên toàn bảng có ngày hợp lệ trước khi loại NaT & sort
    work_df = pd.DataFrame({
        "source_row_id": r_full["source_row_id"].to_numpy(dtype=np.int64),
        "date": rec["date"].to_numpy(),
        "description": desc_full.to_numpy(),
        "type": t_full.to_numpy(),
        "locale": loc_full.to_numpy(),
        "locale_name": ln_full.to_numpy(),
        "transferred": tr_full,
        "date_provenance": rec["date_provenance"].to_numpy(),
    })
    tr_rows = work_df[(work_df["type"] == "Transfer") & work_df["date"].notna()]
    if not tr_rows.empty:
        tr_pairs = []
        for _, tr_r in tr_rows.iterrows():
            core = re.sub(r"^traslado\s+", "", str(tr_r["description"]).strip().lower()).strip()
            tr_pairs.append((
                pd.Timestamp(tr_r["date"]),
                str(tr_r["locale_name"]) if pd.notna(tr_r["locale_name"]) else "",
                core,
            ))
        miss_tr_idx = work_df.index[
            work_df["transferred"].isna() & (work_df["type"] != "Transfer") & work_df["date"].notna()
        ]
        for idx in miss_tr_idx:
            r_dt = pd.Timestamp(work_df.at[idx, "date"])
            r_ln = str(work_df.at[idx, "locale_name"]) if pd.notna(work_df.at[idx, "locale_name"]) else ""
            r_core = str(work_df.at[idx, "description"]).strip().lower()
            if any(
                (0 < (t_dt - r_dt).days <= 14)
                and (t_ln == r_ln or not r_ln or not t_ln)
                and (t_core == r_core or (r_core != "unknown event" and r_core in t_core))
                for t_dt, t_ln, t_core in tr_pairs
            ):
                work_df.at[idx, "transferred"] = True

    df_valid = work_df.dropna(subset=["date"]).sort_values("date", kind="mergesort").reset_index(drop=True)
    miss_loc_mask = df_valid["locale"].isna()
    df_valid.loc[miss_loc_mask & (df_valid["locale_name"] == "Ecuador"), "locale"] = "National"
    df_valid.loc[miss_loc_mask & (df_valid["locale_name"] != "Ecuador"), "locale"] = "Unknown"
    nat_ln_miss = df_valid["locale_name"].isna() & (df_valid["locale"] == "National")
    df_valid.loc[nat_ln_miss, "locale_name"] = "Ecuador"
    df_valid["locale_name"] = df_valid["locale_name"].fillna("Unknown")
    df_valid["transferred_status"] = np.where(
        df_valid["transferred"].isna(),
        "Unknown",
        np.where(df_valid["transferred"].fillna(False).to_numpy(dtype=bool), "True", "False"),
    )
    return df_valid[
        [
            "source_row_id", "date", "description", "type", "locale",
            "locale_name", "transferred", "transferred_status", "date_provenance",
        ]
    ]


def _standalone_align_prior_promo(prior_promo_tail: Optional[Any]) -> Optional[np.ndarray]:
    """Chuẩn hóa trạng thái onpromotion cuối train sang vector 1.782 cho nhánh fallback."""
    if prior_promo_tail is None:
        return None
    if isinstance(prior_promo_tail, np.ndarray):
        arr = np.asarray(prior_promo_tail, dtype=np.float64).ravel()
        return arr if len(arr) == 1782 else None
    if isinstance(prior_promo_tail, pd.DataFrame) and len(prior_promo_tail) > 0:
        last_d = pd.to_datetime(prior_promo_tail["date"]).max()
        tail_sub = prior_promo_tail[pd.to_datetime(prior_promo_tail["date"]) == last_d]
        store_pos_map = {s: idx for idx, s in enumerate(LEX_STORE_ORDER)}
        fam_pos_map = {f: idx for idx, f in enumerate(CANONICAL_FAMILIES)}
        arr = np.full(1782, np.nan, dtype=np.float64)
        for _, r in tail_sub.iterrows():
            sp = store_pos_map.get(int(r["store_nbr"]))
            fp = fam_pos_map.get(str(r["family"]))
            if sp is not None and fp is not None:
                arr[sp * 33 + fp] = float(r["onpromotion"])
        return arr
    return None


def _standalone_fix_multiplier_against_ref(
    values: np.ndarray,
    ref: np.ndarray,
    min_abs: float = 1000.0,
    ratio_thresh: float = 25.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Hiệu chỉnh lỗi nhân nhầm 10^k trên nhánh fallback đồng nhất hoàn toàn với src.cleaner."""
    out = values.copy()
    valid_ref = np.where(np.isnan(ref) | (ref < 1.0), 1.0, ref)
    ratios = np.where(np.isnan(out), 0.0, out / valid_ref)
    divisors = np.array([1.0, 10.0, 100.0, 1000.0], dtype=np.float64)
    scale_mask = np.zeros(len(out), dtype=bool)
    for idx_m in np.flatnonzero((~np.isnan(out)) & (out > min_abs) & (ratios > ratio_thresh)):
        v_m = float(out[idx_m])
        r_ref = float(ref[idx_m]) if not np.isnan(ref[idx_m]) else 0.0
        if r_ref <= 0.0:
            if v_m >= max(min_abs * 100.0, 100_000.0):
                best_k = 1000.0 if v_m >= 200_000.0 else 100.0
                out[idx_m] = v_m / best_k
                scale_mask[idx_m] = True
            continue
        cands = v_m / divisors
        best_pos = int(np.argmin(np.abs(np.log1p(np.clip(cands, 0.0, None)) - np.log1p(r_ref))))
        if divisors[best_pos] != 1.0:
            out[idx_m] = cands[best_pos]
            scale_mask[idx_m] = True
    return out, scale_mask


def _standalone_classify_high_peaks_causal(
    S_fixed_mat: np.ndarray,
    promo_clean_mat: np.ndarray,
    active_dates: pd.DatetimeIndex,
    threshold: float = 25_000.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """WS01 + WS02: Phân loại đỉnh > 25.000 thuần nhân quả (không nhìn tương lai) đồng nhất src.cleaner."""
    n_days, n_series = S_fixed_mat.shape
    S_work = S_fixed_mat.copy()
    kept_2d = np.zeros((n_days, n_series), dtype=bool)
    cold_2d = np.zeros((n_days, n_series), dtype=bool)
    suspect_2d = np.zeros((n_days, n_series), dtype=bool)
    imp_2d = np.zeros((n_days, n_series), dtype=bool)
    if n_days == 0 or n_series == 0:
        return S_work, kept_2d.ravel(), cold_2d.ravel(), suspect_2d.ravel(), imp_2d.ravel()

    eq_start = pd.Timestamp("2016-04-16")
    eq_end = eq_start + pd.Timedelta(days=29)
    is_dec = np.asarray(active_dates.month == 12, dtype=bool)
    is_eq = np.asarray((active_dates >= eq_start) & (active_dates <= eq_end), dtype=bool)
    cand_cols = np.flatnonzero(np.max(np.where(np.isnan(S_work), -np.inf, S_work), axis=0) > threshold)

    for col_j in cand_cols:
        col_vals = S_work[:, col_j]
        for day_t in np.flatnonzero((~np.isnan(col_vals)) & (col_vals > threshold)):
            val = float(S_work[day_t, col_j])
            past_fin = S_work[:day_t, col_j]
            past_fin = past_fin[~np.isnan(past_fin)]
            past_pos = past_fin[past_fin > 0.0]
            n_past_pos = int(len(past_pos))
            past_max = float(np.max(past_fin)) if len(past_fin) > 0 else 0.0
            past_q99 = float(np.quantile(past_fin, 0.99)) if len(past_fin) >= 14 else past_max
            past_med14 = float(np.median(past_fin[-14:])) if len(past_fin) > 0 else 0.0
            past_pos_med7 = float(np.median(past_pos[-7:])) if n_past_pos > 0 else 0.0
            past_pos_max = float(np.max(past_pos)) if n_past_pos > 0 else 0.0
            has_ctx = bool(promo_clean_mat[day_t, col_j] > 0 or is_dec[day_t] or is_eq[day_t])
            within_full = (
                len(past_fin) >= 7 and past_max >= 5_000.0 and past_q99 > 0.0
                and val <= 2.0 * past_max and val <= 2.5 * past_q99
                and (past_med14 <= 0.0 or val <= 4.5 * past_med14)
            )
            within_short = (
                n_past_pos >= 5 and past_pos_med7 >= 10_000.0 and past_pos_max > 0.0
                and val <= 2.5 * past_pos_med7 and val <= 2.0 * past_pos_max
            )
            in_series = (
                n_past_pos >= 5 and past_pos_med7 >= 10_000.0 and past_pos_max > 0.0
                and val <= 2.5 * past_pos_med7 and val <= 2.5 * past_pos_max
            )
            if n_past_pos < 5:
                cold_2d[day_t, col_j] = True
            elif has_ctx and (within_full or within_short):
                kept_2d[day_t, col_j] = True
            elif in_series:
                suspect_2d[day_t, col_j] = True
            else:
                imp_2d[day_t, col_j] = True
                S_work[day_t, col_j] = np.nan
    return S_work, kept_2d.ravel(), cold_2d.ravel(), suspect_2d.ravel(), imp_2d.ravel()


def clean_table_with_source_id(
    key: str,
    df_raw: pd.DataFrame,
    prior_promo_tail: Optional[Any] = None,
) -> pd.DataFrame:
    """D01 + T02 + WS02: Làm sạch bảng thô (ưu tiên gọi trực tiếp src.cleaner) & giữ source_row_id."""
    r_src = attach_source_row_id(df_raw)
    src_arr = r_src["source_row_id"].to_numpy(dtype=np.int64)

    if key in ("train", "test"):
        is_train = key == "train"
        if is_train and _src_clean_train is not None and len(r_src) % 1782 == 0:
            out_tr, _ = _src_clean_train(r_src)
            out_tr["source_row_id"] = out_tr["source_row_id"].astype(np.int64)
            return out_tr
        if (not is_train) and _src_clean_test is not None and len(r_src) % 1782 == 0:
            out_te, _ = _src_clean_test(r_src, prior_promo_tail=prior_promo_tail)
            out_te["source_row_id"] = out_te["source_row_id"].astype(np.int64)
            return out_te
        id_num = pd.to_numeric(r_src["id"].astype(str).str.strip(), errors="coerce")
        order = np.argsort(id_num.fillna(-1).to_numpy(dtype=np.int64), kind="mergesort")
        id_sorted = id_num.to_numpy(dtype=np.int64)[order]
        src_sorted = src_arr[order]
        raw_sorted = r_src.iloc[order].reset_index(drop=True)

        offset = 0 if is_train else 3_000_888
        rel = id_sorted - offset
        day_idx = rel // 1782
        rem = rel % 1782
        store_pos = rem // 33
        fam_pos = rem % 33
        d_parsed = _parse_mixed_dates_series(raw_sorted["date"])
        d_map = (
            pd.DataFrame({"day_idx": day_idx, "date": d_parsed})
            .dropna()
            .drop_duplicates("day_idx")
            .set_index("day_idx")["date"]
        )
        n_days = max(1, len(id_sorted) // 1782)
        out = pd.DataFrame({
            "id": id_sorted,
            "date": pd.Series(day_idx).map(d_map).to_numpy(),
            "store_nbr": np.array(LEX_STORE_ORDER, dtype=np.int16)[store_pos],
            "family": pd.Categorical(np.array(CANONICAL_FAMILIES)[fam_pos], categories=CANONICAL_FAMILIES),
            "source_row_id": src_sorted,
        })
        active_d = pd.DatetimeIndex(out["date"].iloc[::1782].to_numpy())
        if n_days > 0 and active_d.is_monotonic_increasing and active_d.is_unique:
            full_cal = pd.date_range(active_d[0], active_d[-1], freq="D")
            n_cal = len(full_cal)
            cal_pos = full_cal.get_indexer(active_d)
        else:
            n_cal = n_days
            cal_pos = np.arange(n_days)

        p = strip_unit_to_num(raw_sorted["onpromotion"]).to_numpy(dtype=np.float64, copy=True)
        p[(p == -1) | (p == 9999)] = np.nan
        p = np.abs(p)
        P_cal = np.full((n_cal, 1782), np.nan, dtype=np.float64)
        P_cal[cal_pos] = p.reshape(n_days, 1782)
        prior_arr = _standalone_align_prior_promo(prior_promo_tail) if not is_train else None
        if prior_arr is not None:
            P_ext_safe = np.vstack([
                np.where(prior_arr <= 350.0, prior_arr, np.nan).reshape(1, 1782),
                np.where(P_cal <= 350.0, P_cal, np.nan),
            ])
            p_ref_ext = pd.DataFrame(P_ext_safe).shift(1).rolling(21, min_periods=1).median().ffill().fillna(0.0)
            p_ref_active = p_ref_ext.to_numpy()[1:][cal_pos].ravel()
            p_fixed, _ = _standalone_fix_multiplier_against_ref(p, p_ref_active, min_abs=1000.0, ratio_thresh=25.0)
            p_fixed[p_fixed > 800.0] = np.nan
            p_miss = np.isnan(p_fixed).ravel()
            P_fixed_cal = np.full((n_cal, 1782), np.nan, dtype=np.float64)
            P_fixed_cal[cal_pos] = p_fixed.reshape(n_days, 1782)
            P_clean = (
                pd.DataFrame(np.vstack([prior_arr.reshape(1, 1782), P_fixed_cal]))
                .ffill(axis=0).fillna(0.0).iloc[1:].to_numpy()[cal_pos]
            )
        else:
            P_safe = np.where(P_cal <= 350.0, P_cal, np.nan)
            p_ref_cal = pd.DataFrame(P_safe).shift(1).rolling(21, min_periods=1).median().ffill().fillna(0.0)
            p_ref_active = p_ref_cal.to_numpy()[cal_pos].ravel()
            p_fixed, _ = _standalone_fix_multiplier_against_ref(p, p_ref_active, min_abs=1000.0, ratio_thresh=25.0)
            p_fixed[p_fixed > 800.0] = np.nan
            p_miss = np.isnan(p_fixed).ravel()
            P_fixed_cal = np.full((n_cal, 1782), np.nan, dtype=np.float64)
            P_fixed_cal[cal_pos] = p_fixed.reshape(n_days, 1782)
            P_clean = pd.DataFrame(P_fixed_cal).ffill(axis=0).fillna(0.0).to_numpy()[cal_pos]
        promo_arr = np.clip(np.rint(P_clean.ravel()), 0, 800).astype(np.int16)
        out["onpromotion"] = promo_arr
        out["is_promo_imputed"] = p_miss
        if is_train:
            s_raw = strip_unit_to_num(raw_sorted["sales"]).to_numpy(dtype=np.float64, copy=True)
            is_sent = (s_raw == -1.0) | (s_raw == 9999.0)
            s_raw[is_sent] = np.nan
            is_raw_na = np.isnan(s_raw)
            is_neg = (~is_raw_na) & (s_raw < 0.0)
            s = np.abs(s_raw)
            S_mat = s.reshape(n_days, 1782)
            S_cal = np.full((n_cal, 1782), np.nan, dtype=np.float64)
            S_cal[cal_pos] = S_mat

            s_med_cal = (
                pd.DataFrame(np.where(S_cal <= 25_000.0, S_cal, np.nan))
                .shift(1).rolling(14, min_periods=1).median().ffill().to_numpy()
            )
            s_pos_cal = (
                pd.DataFrame(np.where((S_cal > 0.0) & (S_cal <= 25_000.0), S_cal, np.nan))
                .shift(1).rolling(14, min_periods=1).median().ffill().to_numpy()
            )
            s_ref_cal = np.where(np.isnan(s_med_cal) | (s_med_cal <= 0.0), s_pos_cal, s_med_cal)
            s_ref = s_ref_cal[cal_pos].ravel()
            s, scale_mask = _standalone_fix_multiplier_against_ref(s, s_ref, min_abs=1000.0, ratio_thresh=25.0)

            S_work, kept_m, cold_m, susp_m, imp_m = _standalone_classify_high_peaks_causal(
                s.reshape(n_days, 1782), promo_arr.reshape(n_days, 1782), active_d, threshold=25_000.0
            )
            s_work_flat = S_work.ravel()
            s_miss = np.isnan(s_work_flat)
            S_rep_cal = np.full((n_cal, 1782), np.nan, dtype=np.float64)
            S_rep_cal[cal_pos] = S_work
            S_filled = (
                pd.DataFrame(S_rep_cal)
                .shift(1).rolling(14, min_periods=1).median().ffill().fillna(0.0).to_numpy()[cal_pos].ravel()
            )
            s_clean = np.clip(np.where(s_miss, S_filled, s_work_flat), 0.0, None).astype(np.float32)
            out["sales_raw"] = s_raw.astype(np.float32)
            out["sales_clean"] = s_clean
            out["sales"] = s_clean
            out["is_imputed"] = s_miss.astype(bool)
            q_f = np.full(len(s_clean), "observed", dtype=object)
            q_f[is_neg] = "negative_fixed"
            q_f[scale_mask] = "scale_fixed"
            q_f[kept_m] = "kept_as_valid_peak"
            q_f[cold_m] = "kept_unverified_coldstart"
            q_f[susp_m] = "suspect_high_series"
            q_f[imp_m] = "extreme_unverified_imputed"
            q_f[is_sent] = "sentinel"
            q_f[is_raw_na] = "missing"
            out["quality_flag"] = pd.Categorical(
                q_f,
                categories=[
                    "observed", "kept_as_valid_peak", "kept_unverified_coldstart", "suspect_high_series",
                    "missing", "sentinel", "negative_fixed", "scale_fixed", "extreme_unverified_imputed",
                ],
            )
            out["is_reliable_target"] = np.isin(
                q_f, ["observed", "kept_as_valid_peak", "kept_unverified_coldstart"]
            ).astype(bool)
        return out

    if key == "oil":
        if _src_clean_oil is not None:
            out_oil, _ = _src_clean_oil(r_src)
            out_oil["source_row_id"] = out_oil["source_row_id"].astype(np.int64)
            return out_oil
        bdate = pd.bdate_range("2013-01-01", "2017-08-31")
        parsed_dates = _parse_mixed_dates_series(r_src["date"])
        valid_mask = parsed_dates.notna().to_numpy()
        valid_dates = pd.DatetimeIndex(parsed_dates[valid_mask])
        if (not valid_dates.is_unique) or (not valid_dates.is_monotonic_increasing):
            raise ValueError("Thứ tự ngày hợp lệ trong bảng oil bị đảo ngược hoặc trùng lặp")
        if len(r_src) != len(bdate):
            raise ValueError(f"Số dòng bảng oil ({len(r_src)}) không khớp bdate_range ({len(bdate)}).")
        if not (valid_dates.to_numpy() == bdate[valid_mask].to_numpy()).all():
            raise ValueError("Ngày hợp lệ trong bảng oil không khớp vị trí tương ứng trên bdate_range")
        dates_col = bdate
        v = strip_unit_to_num(r_src["dcoilwtico"]).to_numpy(dtype=np.float64, copy=True)
        v[(v == -1) | (v == 9999)] = np.nan
        v = np.abs(v)
        for i in range(len(v)):
            if not np.isnan(v[i]) and v[i] > 200:
                cands = np.array([v[i] / 10, v[i] / 100, v[i] / 1000])
                ok = cands[(cands >= 15) & (cands <= 150)]
                v[i] = ok[0] if len(ok) > 0 else np.nan
        return pd.DataFrame({
            "date": dates_col,
            "dcoilwtico": pd.Series(v).ffill().astype(np.float32),
            "source_row_id": src_arr,
        })

    if key == "stores":
        if _src_clean_stores is not None:
            out_st, _ = _src_clean_stores(r_src)
            out_st["source_row_id"] = out_st["source_row_id"].astype(np.int64)
            return out_st
        df_clean = pd.DataFrame({
            "store_nbr": strip_unit_to_num(r_src["store_nbr"]).astype(np.int16),
            "source_row_id": src_arr,
        })
        c = r_src["city"].astype(str).str.strip().where(lambda x: ~x.isin(MISSING_TOKENS), np.nan)
        s = r_src["state"].astype(str).str.strip().where(lambda x: ~x.isin(MISSING_TOKENS), np.nan)
        df_clean["city"] = c.str.lower().map({k.lower(): k for k in CITY_TO_STATE}).fillna(c.str.title())
        df_clean["state"] = s.str.lower().map({v.lower(): v for v in STATE_TO_PRIMARY_CITY}).fillna(s.str.title())
        df_clean["type"] = (
            r_src["type"].astype(str).str.strip()
            .where(lambda x: ~x.isin(MISSING_TOKENS), np.nan)
            .str.upper()
        )
        cl = strip_unit_to_num(r_src["cluster"])
        cl = cl.where((cl != -1) & (cl != 9999), np.nan)
        df_clean["cluster"] = cl.where(cl <= 17, np.round(cl / 10.0))
        for i in df_clean.index:
            if pd.isna(df_clean.at[i, "state"]) and pd.notna(df_clean.at[i, "city"]):
                df_clean.at[i, "state"] = CITY_TO_STATE.get(df_clean.at[i, "city"])
            if pd.isna(df_clean.at[i, "city"]) and pd.notna(df_clean.at[i, "state"]):
                df_clean.at[i, "city"] = STATE_TO_PRIMARY_CITY.get(df_clean.at[i, "state"])
        both_miss = df_clean["city"].isna() & df_clean["state"].isna()
        for i in df_clean.index[both_miss]:
            peers = df_clean[(df_clean["cluster"] == df_clean.at[i, "cluster"]) & df_clean["city"].notna()]
            if len(peers) > 0:
                mc = peers["city"].mode().iloc[0]
                df_clean.at[i, "city"] = mc
                df_clean.at[i, "state"] = CITY_TO_STATE.get(mc, peers["state"].mode().iloc[0])
        df_clean["city"] = df_clean["city"].fillna("Unknown")
        df_clean["state"] = df_clean["state"].fillna("Unknown")
        obs_c2t = (
            df_clean.dropna(subset=["cluster", "type"])
            .groupby("cluster")["type"]
            .agg(lambda x: x.mode().iloc[0])
            .to_dict()
        )
        for i in df_clean.index[df_clean["type"].isna()]:
            cl_v = df_clean.at[i, "cluster"]
            if pd.notna(cl_v) and int(cl_v) in obs_c2t:
                df_clean.at[i, "type"] = obs_c2t[int(cl_v)]
            elif pd.notna(cl_v) and int(cl_v) in CLUSTER_TO_TYPE:
                df_clean.at[i, "type"] = CLUSTER_TO_TYPE[int(cl_v)]
            else:
                df_clean.at[i, "type"] = "Unknown"
        obs_t2c = (
            df_clean.dropna(subset=["cluster", "type"])
            .loc[lambda d: d["type"] != "Unknown"]
            .groupby("type")["cluster"]
            .agg(lambda x: x.mode().iloc[0])
            .to_dict()
        )
        for i in df_clean.index[df_clean["cluster"].isna()]:
            tp_v, st_v = df_clean.at[i, "type"], df_clean.at[i, "state"]
            if tp_v == "Unknown":
                df_clean.at[i, "cluster"] = -1
            else:
                same_ts = df_clean[
                    (df_clean["type"] == tp_v)
                    & (df_clean["state"] == st_v)
                    & df_clean["cluster"].notna()
                ]
                df_clean.at[i, "cluster"] = (
                    same_ts["cluster"].mode().iloc[0]
                    if len(same_ts) > 0
                    else obs_t2c.get(tp_v, -1)
                )
        df_clean["cluster"] = df_clean["cluster"].round().astype(np.int8)
        return (
            df_clean[["store_nbr", "city", "state", "type", "cluster", "source_row_id"]]
            .sort_values("store_nbr", kind="mergesort")
            .reset_index(drop=True)
        )

    if key == "holidays":
        if _src_clean_holidays is not None:
            out_hol, _ = _src_clean_holidays(r_src)
            out_hol["source_row_id"] = out_hol["source_row_id"].astype(np.int64)
            return out_hol
        return _standalone_clean_holidays(r_src)

    if key == "transactions":
        if _src_clean_transactions is not None:
            out_tx, _ = _src_clean_transactions(r_src)
            out_tx["source_row_id"] = out_tx["source_row_id"].astype(np.int64)
            return out_tx
        rec = _recover_tx_dates_with_source_id(r_src)
        rec = rec.sort_values(["store_nbr", "date"], kind="mergesort").reset_index(drop=True)
        v = rec["transactions"].to_numpy(dtype=np.float64, copy=True)
        v[v > 9000] = np.nan
        is_tx_imp = np.isnan(v)
        rec["transactions"] = v
        rec["transactions"] = rec.groupby("store_nbr")["transactions"].ffill().fillna(1200).round().astype(np.int32)
        rec["is_tx_imputed"] = is_tx_imp
        return (
            rec[["date", "store_nbr", "transactions", "is_tx_imputed", "source_row_id"]]
            .sort_values(["date", "store_nbr"], kind="mergesort")
            .reset_index(drop=True)
        )

    # submission
    if _src_clean_submission is not None:
        out_sub, _ = _src_clean_submission(r_src)
        out_sub["source_row_id"] = out_sub["source_row_id"].astype(np.int64)
        return out_sub
    id_num = pd.to_numeric(r_src["id"].astype(str).str.strip(), errors="coerce").astype(np.int32)
    s_v = strip_unit_to_num(r_src["sales"]).where(lambda x: (x != -1) & (x != 9999), 0.0).fillna(0.0).clip(lower=0.0)
    return pd.DataFrame({
        "id": id_num,
        "sales": s_v.astype(np.float32),
        "source_row_id": src_arr,
    })


@st.cache_data(show_spinner="Đang nạp / làm sạch bảng dữ liệu tối ưu RAM...")
def load_clean_table_cached(key: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Đọc bảng sạch từ Parquet ưu tiên metadata ram_optimization.csv để tránh nạp CSV thô lớn."""
    pq_file = processed_path(f"{key}_clean.parquet")
    if pq_file.exists():
        df_clean = pd.read_parquet(pq_file)
        clean_mb = round(float(df_clean.memory_usage(deep=True).sum()) / (1024 ** 2), 3)
        ram_df = _read_optional_csv("ram_optimization.csv")
        aud_df = _read_optional_csv("audit_summary.csv")
        if ram_df is not None and (ram_df["table_key"] == key).any():
            r_row = ram_df.loc[ram_df["table_key"] == key].iloc[0]
            raw_col = "ram_raw_df_mb" if "ram_raw_df_mb" in r_row.index else "ram_raw_mb"
            raw_mb = round(float(r_row[raw_col]), 3)
            raw_rows = (
                int(aud_df.loc[aud_df["table_key"] == key, "rows"].iloc[0])
                if (aud_df is not None and (aud_df["table_key"] == key).any())
                else len(df_clean)
            )
            return df_clean, {
                "raw_rows": raw_rows,
                "clean_rows": len(df_clean),
                "ram_raw_mb": raw_mb,
                "ram_clean_mb": clean_mb,
                "ram_saved_pct": round(100.0 * (raw_mb - clean_mb) / max(raw_mb, 1e-9), 2),
                "source": "Parquet Cache",
            }
        df_raw = load_raw_table_cached(key)
        raw_mb = round(float(df_raw.memory_usage(deep=True).sum()) / (1024 ** 2), 3)
        return df_clean, {
            "raw_rows": len(df_raw),
            "clean_rows": len(df_clean),
            "ram_raw_mb": raw_mb,
            "ram_clean_mb": clean_mb,
            "ram_saved_pct": round(100.0 * (raw_mb - clean_mb) / max(raw_mb, 1e-9), 2),
            "source": "Parquet Cache",
        }

    df_raw = load_raw_table_cached(key)
    raw_mb = round(float(df_raw.memory_usage(deep=True).sum()) / (1024 ** 2), 3)
    prior_tail = None
    if key == "test":
        try:
            train_c, _ = load_clean_table_cached("train")
            if len(train_c) >= 1782 and {"date", "store_nbr", "family", "onpromotion"}.issubset(train_c.columns):
                last_dt = pd.to_datetime(train_c["date"]).max()
                prior_tail = train_c.loc[
                    pd.to_datetime(train_c["date"]) == last_dt,
                    ["date", "store_nbr", "family", "onpromotion"],
                ].copy()
        except FileNotFoundError:
            prior_tail = None
    df_clean = clean_table_with_source_id(key, df_raw, prior_promo_tail=prior_tail)
    clean_mb = round(float(df_clean.memory_usage(deep=True).sum()) / (1024 ** 2), 3)
    return df_clean, {
        "raw_rows": len(df_raw),
        "clean_rows": len(df_clean),
        "ram_raw_mb": raw_mb,
        "ram_clean_mb": clean_mb,
        "ram_saved_pct": round(100.0 * (raw_mb - clean_mb) / max(raw_mb, 1e-9), 2),
        "source": "Xử lý trực tiếp từ CSV",
    }


def _read_optional_csv(name: str) -> Optional[pd.DataFrame]:
    p = processed_path(name)
    return pd.read_csv(p) if p.exists() else None


def _read_optional_json(name: str) -> Optional[Dict[str, Any]]:
    p = processed_path(name)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Đang kiểm toán toàn vẹn khóa PK/Candidate/FK 7 bảng...")
def build_pk_fk_audit_table() -> pd.DataFrame:
    """D06 + D07: Tách 3 nhóm PK / Candidate Key / FK (2 chiều Test<->Sub, zero hardcoded fallbacks)."""
    audit_sum = _read_optional_csv("audit_summary.csv")
    audit_cols = _read_optional_csv("audit_columns.csv")
    corpus_df = compute_corpus_union_audit()

    stores_c, _ = load_clean_table_cached("stores")
    oil_c, _ = load_clean_table_cached("oil")
    hol_c, _ = load_clean_table_cached("holidays")
    tx_c, _ = load_clean_table_cached("transactions")
    test_c, _ = load_clean_table_cached("test")
    sub_c, _ = load_clean_table_cached("submission")
    train_c, _ = load_clean_table_cached("train")

    def _clean_dim(df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(columns=["source_row_id"], errors="ignore")

    stores_c = _clean_dim(stores_c)
    oil_c = _clean_dim(oil_c)
    tx_c = _clean_dim(tx_c)
    test_c = _clean_dim(test_c)
    sub_c = _clean_dim(sub_c)
    train_c = _clean_dim(train_c)

    # Tính trực tiếp 100% từ dữ liệu bằng safe_dashboard_merge (không gán cứng 91,81 hay 100,0)
    _, m_train_stores = safe_dashboard_merge(
        train_c[["store_nbr"]],
        stores_c[["store_nbr"]],
        on="store_nbr",
        validate="many_to_one",
        name="pkfk_train_stores",
    )
    _, m_test_stores = safe_dashboard_merge(
        test_c[["store_nbr"]], stores_c[["store_nbr"]], on="store_nbr", validate="many_to_one", name="pkfk_test_stores"
    )
    _, m_tx_stores = safe_dashboard_merge(
        tx_c[["store_nbr"]], stores_c[["store_nbr"]], on="store_nbr", validate="many_to_one", name="pkfk_tx_stores"
    )
    _, m_train_oil = safe_dashboard_merge(
        train_c[["date"]], oil_c[["date"]], on="date", validate="many_to_one", name="pkfk_train_oil"
    )
    _, m_train_tx = safe_dashboard_merge(
        train_c[["date", "store_nbr"]],
        tx_c[["date", "store_nbr"]],
        on=["date", "store_nbr"],
        validate="many_to_one",
        name="pkfk_train_tx",
    )
    _, m_test_to_sub = safe_dashboard_merge(
        test_c[["id"]], sub_c[["id"]], on="id", validate="one_to_one", name="pkfk_test_to_sub"
    )
    _, m_sub_to_test = safe_dashboard_merge(
        sub_c[["id"]], test_c[["id"]], on="id", validate="one_to_one", name="pkfk_sub_to_test"
    )

    def _raw_coll(key: str) -> str:
        r_live = corpus_df.loc[corpus_df["table_key"] == key, "key_collisions"]
        if len(r_live) > 0:
            return fmt_int(int(r_live.iloc[0]))
        if audit_sum is not None:
            r = audit_sum.loc[audit_sum["table_key"] == key, "key_collisions"]
            if len(r) > 0:
                return fmt_int(int(r.iloc[0]))
        return "N/A"

    def _raw_miss_col(key: str, col: str) -> str:
        if audit_cols is not None:
            r = audit_cols.loc[(audit_cols["table_key"] == key) & (audit_cols["column"] == col), "actual_missing"]
            if len(r) > 0:
                return fmt_int(int(r.iloc[0]))
        raw_df = load_raw_table_cached(key)
        return fmt_int(int(raw_df[col].astype(str).str.strip().isin(MISSING_TOKENS).sum()))

    train_dates_set = set(pd.to_datetime(train_c["date"]))
    oil_dates_set = set(pd.to_datetime(oil_c["date"]))
    missing_train_dates_in_oil = len(train_dates_set - oil_dates_set)
    hol_raw_rows = int(corpus_df.loc[corpus_df["table_key"] == "holidays", "rows"].iloc[0])

    rows = [
        # Nhóm 1: Khóa chính (PK)
        {
            "Nhóm khóa": "1. Khóa chính (PK)",
            "Bảng / Liên kết": "train",
            "Khóa / Quan hệ": "PK: id",
            "Missing / Null (Thô → Sạch)": f"{_raw_miss_col('train', 'id')} → {fmt_int(train_c['id'].isna().sum())}",
            "Trùng khóa (Thô → Sạch)": f"0 → {fmt_int(train_c.duplicated('id').sum())}",
            "Unmatched FK (left_only)": "N/A (Bảng Fact gốc)",
            "Kiểm định safe_merge": "Duy nhất & liên tục 0..3.000.887",
            "Kết quả khớp": f"100,0% ({fmt_int(len(train_c))} dòng)",
        },
        {
            "Nhóm khóa": "1. Khóa chính (PK)",
            "Bảng / Liên kết": "test",
            "Khóa / Quan hệ": "PK: id",
            "Missing / Null (Thô → Sạch)": f"{_raw_miss_col('test', 'id')} → {fmt_int(test_c['id'].isna().sum())}",
            "Trùng khóa (Thô → Sạch)": f"0 → {fmt_int(test_c.duplicated('id').sum())}",
            "Unmatched FK (left_only)": "N/A (Bảng Fact gốc)",
            "Kiểm định safe_merge": "Duy nhất & liên tục 3.000.888..3.029.399",
            "Kết quả khớp": f"100,0% ({fmt_int(len(test_c))} dòng)",
        },
        {
            "Nhóm khóa": "1. Khóa chính (PK)",
            "Bảng / Liên kết": "submission",
            "Khóa / Quan hệ": "PK: id",
            "Missing / Null (Thô → Sạch)": f"{_raw_miss_col('submission', 'id')} → {fmt_int(sub_c['id'].isna().sum())}",
            "Trùng khóa (Thô → Sạch)": f"0 → {fmt_int(sub_c.duplicated('id').sum())}",
            "Unmatched FK (left_only)": "N/A (Bảng đích nộp)",
            "Kiểm định safe_merge": "PK duy nhất 100%",
            "Kết quả khớp": f"100,0% ({fmt_int(len(sub_c))} dòng)",
        },
        {
            "Nhóm khóa": "1. Khóa chính (PK)",
            "Bảng / Liên kết": "stores",
            "Khóa / Quan hệ": "PK: store_nbr",
            "Missing / Null (Thô → Sạch)": (
                f"{_raw_miss_col('stores', 'store_nbr')} → {fmt_int(stores_c['store_nbr'].isna().sum())}"
            ),
            "Trùng khóa (Thô → Sạch)": f"{_raw_coll('stores')} → {fmt_int(stores_c.duplicated('store_nbr').sum())}",
            "Unmatched FK (left_only)": "N/A (Bảng chiều gốc)",
            "Kiểm định safe_merge": "PK duy nhất 100%",
            "Kết quả khớp": f"100,0% ({fmt_int(len(stores_c))} CH)",
        },
        {
            "Nhóm khóa": "1. Khóa chính (PK)",
            "Bảng / Liên kết": "oil",
            "Khóa / Quan hệ": "PK: date (Mon–Fri)",
            "Missing / Null (Thô → Sạch)": f"{_raw_miss_col('oil', 'date')} → {fmt_int(oil_c['date'].isna().sum())}",
            "Trùng khóa (Thô → Sạch)": f"{_raw_coll('oil')} → {fmt_int(oil_c.duplicated('date').sum())}",
            "Unmatched FK (left_only)": "N/A (Lịch bdate_range)",
            "Kiểm định safe_merge": "Khôi phục lịch bdate_range 1-1",
            "Kết quả khớp": f"100,0% ({fmt_int(len(oil_c))} ngày)",
        },
        # Nhóm 2: Khóa nghiệp vụ (Candidate Key)
        {
            "Nhóm khóa": "2. Khóa nghiệp vụ (Candidate Key)",
            "Bảng / Liên kết": "train (Candidate)",
            "Khóa / Quan hệ": "CK: (date, store_nbr, family)",
            "Missing / Null (Thô → Sạch)": (
                f"{_raw_miss_col('train', 'date')} date / {_raw_miss_col('train', 'family')} fam → 0"
            ),
            "Trùng khóa (Thô → Sạch)": (
                f"{_raw_coll('train')} giả → {fmt_int(train_c.duplicated(['date', 'store_nbr', 'family']).sum())}"
            ),
            "Unmatched FK (left_only)": "N/A (Khóa tự nhiên)",
            "Kiểm định safe_merge": "Đơn ánh id ↔ (date, store_nbr, family)",
            "Kết quả khớp": f"100,0% ({fmt_int(len(train_c))} tổ hợp)",
        },
        {
            "Nhóm khóa": "2. Khóa nghiệp vụ (Candidate Key)",
            "Bảng / Liên kết": "test (Candidate)",
            "Khóa / Quan hệ": "CK: (date, store_nbr, family)",
            "Missing / Null (Thô → Sạch)": (
                f"{_raw_miss_col('test', 'date')} date / {_raw_miss_col('test', 'family')} fam → 0"
            ),
            "Trùng khóa (Thô → Sạch)": (
                f"{_raw_coll('test')} giả → {fmt_int(test_c.duplicated(['date', 'store_nbr', 'family']).sum())}"
            ),
            "Unmatched FK (left_only)": "N/A (Khóa tự nhiên)",
            "Kiểm định safe_merge": "Đơn ánh id ↔ (date, store_nbr, family)",
            "Kết quả khớp": f"100,0% ({fmt_int(len(test_c))} tổ hợp)",
        },
        {
            "Nhóm khóa": "2. Khóa nghiệp vụ (Candidate Key)",
            "Bảng / Liên kết": "transactions (Candidate)",
            "Khóa / Quan hệ": "CK: (date, store_nbr)",
            "Missing / Null (Thô → Sạch)": (
                f"{_raw_miss_col('transactions', 'date')} → "
                f"{fmt_int(tx_c[['date', 'store_nbr']].isna().any(axis=1).sum())}"
            ),
            "Trùng khóa (Thô → Sạch)": (
                f"{_raw_coll('transactions')} va chạm → "
                f"{fmt_int(tx_c.duplicated(['date', 'store_nbr']).sum())}"
            ),
            "Unmatched FK (left_only)": "N/A (Khóa tự nhiên)",
            "Kiểm định safe_merge": "Khôi phục ngày đơn điệu & dedup sạch",
            "Kết quả khớp": f"100,0% ({fmt_int(len(tx_c))} cặp)",
        },
        # Nhóm 3: Khóa ngoại (FK)
        {
            "Nhóm khóa": "3. Khóa ngoại (FK)",
            "Bảng / Liên kết": "train.store_nbr → stores.store_nbr",
            "Khóa / Quan hệ": "FK: store_nbr (N : 1)",
            "Missing / Null (Thô → Sạch)": (
                f"{_raw_miss_col('train', 'store_nbr')} → {fmt_int(train_c['store_nbr'].isna().sum())}"
            ),
            "Trùng khóa (Thô → Sạch)": f"Cha stores trùng PK: {fmt_int(stores_c.duplicated('store_nbr').sum())}",
            "Unmatched FK (left_only)": f"{fmt_int(m_train_stores['left_only_count'])}",
            "Kiểm định safe_merge": (
                f"many_to_one ({fmt_int(m_train_stores['rows_before'])} → "
                f"{fmt_int(m_train_stores['rows_after'])})"
            ),
            "Kết quả khớp": f"{fmt_pct(m_train_stores['match_rate_pct'])} matched",
        },
        {
            "Nhóm khóa": "3. Khóa ngoại (FK)",
            "Bảng / Liên kết": "test.store_nbr → stores.store_nbr",
            "Khóa / Quan hệ": "FK: store_nbr (N : 1)",
            "Missing / Null (Thô → Sạch)": (
                f"{_raw_miss_col('test', 'store_nbr')} → {fmt_int(test_c['store_nbr'].isna().sum())}"
            ),
            "Trùng khóa (Thô → Sạch)": f"Cha stores trùng PK: {fmt_int(stores_c.duplicated('store_nbr').sum())}",
            "Unmatched FK (left_only)": f"{fmt_int(m_test_stores['left_only_count'])}",
            "Kiểm định safe_merge": (
                f"many_to_one ({fmt_int(m_test_stores['rows_before'])} → "
                f"{fmt_int(m_test_stores['rows_after'])})"
            ),
            "Kết quả khớp": f"{fmt_pct(m_test_stores['match_rate_pct'])} matched",
        },
        {
            "Nhóm khóa": "3. Khóa ngoại (FK)",
            "Bảng / Liên kết": "transactions.store_nbr → stores.store_nbr",
            "Khóa / Quan hệ": "FK: store_nbr (N : 1)",
            "Missing / Null (Thô → Sạch)": (
                f"{_raw_miss_col('transactions', 'store_nbr')} → {fmt_int(tx_c['store_nbr'].isna().sum())}"
            ),
            "Trùng khóa (Thô → Sạch)": f"Cha stores trùng PK: {fmt_int(stores_c.duplicated('store_nbr').sum())}",
            "Unmatched FK (left_only)": f"{fmt_int(m_tx_stores['left_only_count'])}",
            "Kiểm định safe_merge": (
                f"many_to_one ({fmt_int(m_tx_stores['rows_before'])} → "
                f"{fmt_int(m_tx_stores['rows_after'])})"
            ),
            "Kết quả khớp": f"{fmt_pct(m_tx_stores['match_rate_pct'])} matched",
        },
        {
            "Nhóm khóa": "3. Khóa ngoại (FK)",
            "Bảng / Liên kết": "train.date → oil.date",
            "Khóa / Quan hệ": "FK: date (N : 1 trên bdate_range)",
            "Missing / Null (Thô → Sạch)": (
                f"train null date: {fmt_int(train_c['date'].isna().sum())} | "
                f"oil còn {fmt_int(oil_c['dcoilwtico'].isna().sum())} NaN đầu chuỗi"
            ),
            "Trùng khóa (Thô → Sạch)": f"Cha oil trùng date: {fmt_int(oil_c.duplicated('date').sum())}",
            "Unmatched FK (left_only)": (
                f"{fmt_int(m_train_oil['left_only_count'])} dòng "
                f"({fmt_int(missing_train_dates_in_oil)} ngày Thứ 7–CN)"
            ),
            "Kiểm định safe_merge": (
                f"many_to_one ({fmt_int(m_train_oil['rows_before'])} → "
                f"{fmt_int(m_train_oil['rows_after'])})"
            ),
            "Kết quả khớp": f"{fmt_pct(m_train_oil['match_rate_pct'])} trực tiếp bdate (100,0% sau ffill lịch ngày)",
        },
        {
            "Nhóm khóa": "3. Khóa ngoại (FK)",
            "Bảng / Liên kết": "train.(date, store_nbr) → transactions",
            "Khóa / Quan hệ": "FK: (date, store_nbr) (N : 1)",
            "Missing / Null (Thô → Sạch)": (
                f"{fmt_int(train_c[['date', 'store_nbr']].isna().any(axis=1).sum())} dòng con null"
            ),
            "Trùng khóa (Thô → Sạch)": f"Cha tx trùng PK: {fmt_int(tx_c.duplicated(['date', 'store_nbr']).sum())}",
            "Unmatched FK (left_only)": (
                f"{fmt_int(m_train_tx['left_only_count'])} dòng ({fmt_pct(m_train_tx['left_only_pct'])})"
            ),
            "Kiểm định safe_merge": (
                f"many_to_one ({fmt_int(m_train_tx['rows_before'])} → "
                f"{fmt_int(m_train_tx['rows_after'])})"
            ),
            "Kết quả khớp": (
                f"{fmt_pct(m_train_tx['match_rate_pct'])} matched / "
                f"{fmt_pct(m_train_tx['left_only_pct'])} left_only"
            ),
        },
        {
            "Nhóm khóa": "3. Khóa ngoại (FK)",
            "Bảng / Liên kết": "test.id → submission.id (Chiều 1)",
            "Khóa / Quan hệ": "FK/PK: id (1 : 1)",
            "Missing / Null (Thô → Sạch)": f"{fmt_int(test_c['id'].isna().sum())} null",
            "Trùng khóa (Thô → Sạch)": f"Cha sub trùng: {fmt_int(sub_c.duplicated('id').sum())}",
            "Unmatched FK (left_only)": f"{fmt_int(m_test_to_sub['left_only_count'])}",
            "Kiểm định safe_merge": (
                f"one_to_one ({fmt_int(m_test_to_sub['rows_before'])} → "
                f"{fmt_int(m_test_to_sub['rows_after'])})"
            ),
            "Kết quả khớp": f"{fmt_pct(m_test_to_sub['match_rate_pct'])} matched",
        },
        {
            "Nhóm khóa": "3. Khóa ngoại (FK)",
            "Bảng / Liên kết": "submission.id → test.id (Chiều 2)",
            "Khóa / Quan hệ": "FK/PK: id (1 : 1)",
            "Missing / Null (Thô → Sạch)": f"{fmt_int(sub_c['id'].isna().sum())} null",
            "Trùng khóa (Thô → Sạch)": f"Cha test trùng: {fmt_int(test_c.duplicated('id').sum())}",
            "Unmatched FK (left_only)": f"{fmt_int(m_sub_to_test['left_only_count'])}",
            "Kiểm định safe_merge": (
                f"one_to_one ({fmt_int(m_sub_to_test['rows_before'])} → "
                f"{fmt_int(m_sub_to_test['rows_after'])})"
            ),
            "Kết quả khớp": f"{fmt_pct(m_sub_to_test['match_rate_pct'])} matched (khớp 2 chiều)",
        },
        {
            "Nhóm khóa": "3. Khóa ngoại (FK)",
            "Bảng / Liên kết": "train/test ↔ holidays (Đa tầng)",
            "Khóa / Quan hệ": "National(date) / Regional(date, state) / Local(date, city)",
            "Missing / Null (Thô → Sạch)": (
                f"{_raw_miss_col('holidays', 'date')} NaT thô → {fmt_int(hol_c['date'].isna().sum())} "
                f"(loại {fmt_int(hol_raw_rows - len(hol_c))} NaT không khôi phục được)"
            ),
            "Trùng khóa (Thô → Sạch)": "Đa cấp theo locale",
            "Unmatched FK (left_only)": "0 (Cờ nhị phân 0/1 theo phạm vi)",
            "Kiểm định safe_merge": f"attach_holiday_flags ({fmt_int(len(hol_c))} bản ghi hiệu lực)",
            "Kết quả khớp": f"{fmt_int(len(hol_c))} sự kiện hợp lệ",
        },
    ]
    return pd.DataFrame(rows)


def build_erd_plotly_figure() -> go.Figure:
    """D07: Vẽ sơ đồ ERD nêu rõ Grain và liên kết PK/FK 7 bảng dữ liệu PRJ-07."""
    nodes = {
        "stores": (1.0, 2.0, "STORES (Chiều)<br>PK: store_nbr (54)<br>Grain: 1 CH", PALETTE["navy"]),
        "train": (
            3.2, 2.75,
            "TRAIN (Fact)<br>PK: id | CK: (date,store,family)<br>Grain: 1 CH×ngành×ngày (3.000.888)",
            PALETTE["teal"],
        ),
        "test": (
            3.2, 1.25,
            "TEST (Fact)<br>PK: id | CK: (date,store,family)<br>Grain: 1 CH×ngành×ngày (28.512)",
            PALETTE["teal"],
        ),
        "submission": (
            5.6, 1.25,
            "SUBMISSION (Mẫu nộp)<br>PK/FK: id (1–1 với test)<br>Grain: 1 ID dự báo (28.512)",
            PALETTE["slate"],
        ),
        "transactions": (
            5.6, 2.75,
            "TRANSACTIONS<br>CK: (date, store_nbr)<br>Grain: 1 lượt CH×ngày (83.488)",
            PALETTE["navy"],
        ),
        "oil": (
            1.0, 3.25,
            "OIL (WTI Mon–Fri)<br>PK: date (1.218 bdate)<br>Grain: 1 ngày làm việc Mỹ",
            PALETTE["navy"],
        ),
        "holidays": (
            1.0, 0.75,
            "HOLIDAYS (Sự kiện)<br>date, locale, locale_name<br>Grain: 1 ngày×phạm vi (318)",
            PALETTE["navy"],
        ),
    }
    edges = [
        ("stores", "train", "1 : N (store_nbr)"),
        ("stores", "test", "1 : N (store_nbr)"),
        ("stores", "transactions", "1 : N (store_nbr)"),
        ("oil", "train", "1 : N (date Mon–Fri)"),
        ("oil", "test", "1 : N (date Mon–Fri)"),
        ("holidays", "train", "N : N (locale scope)"),
        ("holidays", "test", "N : N (locale scope)"),
        ("test", "submission", "1 : 1 hai chiều (id)"),
        ("transactions", "train", "1 : N (date, store)"),
    ]

    fig = go.Figure()
    for src, dst, lbl in edges:
        x0, y0, _, _ = nodes[src]
        x1, y1, _, _ = nodes[dst]
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1],
            mode="lines",
            line=dict(color="#94A3B8", width=1.8),
            hoverinfo="text", text=lbl, showlegend=False,
        ))
        fig.add_annotation(
            x=(x0 + x1) / 2.0, y=(y0 + y1) / 2.0,
            text=lbl, showarrow=False,
            font=dict(size=10, color="#334155"),
            bgcolor="rgba(255,255,255,0.88)",
        )

    for _, (x, y, label, color) in nodes.items():
        fig.add_trace(go.Scatter(
            x=[x], y=[y],
            mode="markers+text",
            marker=dict(size=52, color=color, symbol="square", line=dict(color="#FFFFFF", width=2)),
            text=[label],
            textposition="middle center",
            textfont=dict(color="white", size=9.5),
            hoverinfo="text", showlegend=False,
        ))

    fig.update_layout(
        title="Sơ đồ Thực thể – Liên kết (ERD) & Grain của 7 Bảng Dữ liệu PRJ-07",
        xaxis=dict(visible=False, range=[0.1, 6.5]),
        yaxis=dict(visible=False, range=[0.15, 3.85]),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        height=430,
        margin=dict(l=10, r=10, t=45, b=10),
    )
    return fig


def build_column_audit_export(key: str, col: str, prof: Dict[str, Any]) -> bytes:
    """D05: Xuất báo cáo kiểm toán cột dưới dạng CSV UTF-8-SIG."""
    ws = prof["ws_breakdown"]
    summary_rows = [
        ("Bảng", key),
        ("Cột", col),
        ("Tổng số dòng", prof["rows"]),
        ("Giá trị thiếu mặc định Pandas (NaN)", prof["default_na"]),
        ("Giá trị thiếu thực tế (token ẩn)", prof["actual_miss"]),
        ("Khoảng mù bỏ sót", prof["hidden_gap"]),
        ("Tổng ô dư khoảng trắng đầu/cuối", ws["total_whitespace_cells"]),
        ("Chỉ khoảng trắng đầu (leading_only)", ws["leading_only"]),
        ("Chỉ khoảng trắng cuối (trailing_only)", ws["trailing_only"]),
        ("Khoảng trắng cả hai đầu (both)", ws["both"]),
        ("Chuỗi chỉ gồm ký tự trắng", ws["all_whitespace_only"]),
        ("Chuỗi giữ nguyên khoảng trắng giữa từ", ws["internal_whitespace_preserved"]),
        ("Nhiễu đơn vị (đ, VND, USD, kg, %)", prof["unit_noise"]),
        ("Dấu phẩy thập phân", prof["comma_dec"]),
        ("Ngày định dạng '/'", prof["slash_dates"]),
        ("Chuỗi bị cắt cụt", prof["truncations"]),
        ("Lỗi lệch chuẩn HOA/thường", prof.get("case_norm_errors", 0)),
        ("Sentinel (-1 / 9999 theo schema)", prof["sent_m1"] + prof["sent_9999"]),
        ("Giá trị âm bất thường", prof["neg_anom"]),
        ("Giá trị vượt ngưỡng", prof["outliers_100x"]),
        ("Số ô có ít nhất 1 lỗi (Phép hợp OR)", prof["unique_dirty_cells"]),
        ("Số ô đa lỗi (>= 2 lỗi đồng thời)", prof.get("multi_error_cells", 0)),
        ("Tổng lượt cờ lỗi (có chồng lấp)", prof["total_flag_mentions"]),
    ]
    out_df = pd.DataFrame(summary_rows, columns=["Chỉ số kiểm toán", "Giá trị"])
    return out_df.to_csv(index=False).encode("utf-8-sig")


@st.cache_data(show_spinner="Đang tổng hợp dữ liệu phân tích và dự báo...")
def load_analytics_bundle() -> Dict[str, Any]:
    """Tải bộ dữ liệu phục vụ Chế độ 3 dùng safe_dashboard_merge(..., validate='many_to_one')."""
    train_df, _ = load_clean_table_cached("train")
    stores_df, _ = load_clean_table_cached("stores")
    oil_df, _ = load_clean_table_cached("oil")
    hol_df, _ = load_clean_table_cached("holidays")
    test_df, _ = load_clean_table_cached("test")

    train_clean_base = train_df.drop(columns=["source_row_id"], errors="ignore")
    stores_clean_base = stores_df.drop(columns=["source_row_id"], errors="ignore")
    oil_clean_base = oil_df.drop(columns=["source_row_id"], errors="ignore")
    hol_clean_base = hol_df.drop(columns=["source_row_id"], errors="ignore")
    test_clean_base = test_df.drop(columns=["source_row_id"], errors="ignore")

    train_merged, _ = safe_dashboard_merge(
        train_clean_base,
        stores_clean_base,
        on="store_nbr",
        how="left",
        validate="many_to_one",
        name="analytics_train_stores",
    )
    train_merged["date"] = pd.to_datetime(train_merged["date"])
    stores_df = stores_clean_base
    oil_df = oil_clean_base
    hol_df = hol_clean_base
    test_df = test_clean_base
    train_df = train_clean_base

    comp_df = _read_optional_csv("model_comparison.csv")
    fi_df = _read_optional_csv("feature_importance.csv")
    val_p = processed_path("validation_predictions.parquet")
    pred_p = processed_path("predictions_test_full.parquet")
    val_df = pd.read_parquet(val_p) if val_p.exists() else None
    pred_df = pd.read_parquet(pred_p) if pred_p.exists() else None

    is_standalone = False
    if pred_df is None or comp_df is None or fi_df is None:
        is_standalone = True
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.inspection import permutation_importance
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        recent = train_df[train_df["date"] >= "2017-05-01"].copy().sort_values(["store_nbr", "family", "date"])
        recent["y_log"] = np.log1p(recent["sales"].to_numpy(dtype=np.float32))
        grp = recent.groupby(["store_nbr", "family"], observed=True)["y_log"]
        s16 = grp.shift(16)
        recent["_s16"] = s16
        recent["lag16"] = s16.fillna(0.0)
        recent["lag21"] = grp.shift(21).fillna(0.0)
        recent["lag28"] = grp.shift(28).fillna(0.0)
        recent["roll14"] = (
            recent.groupby(["store_nbr", "family"], observed=True)["_s16"]
            .transform(lambda s: s.rolling(14, min_periods=1).mean())
            .fillna(0.0)
        )
        recent["dow"] = recent["date"].dt.dayofweek.astype(np.int8)
        fam_cat = recent["family"].astype("category")
        fam_categories = fam_cat.cat.categories
        recent["fam_code"] = fam_cat.cat.codes.astype(np.int8)
        feat_cols = ["lag16", "lag21", "lag28", "roll14", "onpromotion", "dow", "store_nbr", "fam_code"]

        cutoff = pd.Timestamp("2017-07-31")
        tr_sub = recent[(recent["date"] >= "2017-06-01") & (recent["date"] < cutoff)]
        va_sub = recent[recent["date"] >= cutoff].copy()
        mdl = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=31, random_state=42)
        mdl.fit(tr_sub[feat_cols], tr_sub["y_log"])
        va_pred = np.clip(np.expm1(mdl.predict(va_sub[feat_cols])), 0.0, None)
        base_pred = np.clip(np.expm1(va_sub["lag21"].to_numpy()), 0.0, None)

        def _m(yt: np.ndarray, yp: np.ndarray) -> Tuple[float, float, float, float]:
            rmsle = float(np.sqrt(mean_squared_error(np.log1p(yt), np.log1p(yp))))
            return (
                round(rmsle, 5),
                round(float(np.sqrt(mean_squared_error(yt, yp))), 3),
                round(float(mean_absolute_error(yt, yp)), 3),
                round(float(r2_score(yt, yp)), 5),
            )

        m_hgb = _m(va_sub["sales"].to_numpy(), va_pred)
        m_bas = _m(va_sub["sales"].to_numpy(), base_pred)
        comp_df = pd.DataFrame([
            {
                "model": "HistGradientBoosting (Standalone)",
                "CV_RMSLE_mean": "N/A (Standalone)",
                "Holdout_RMSLE": m_hgb[0],
                "Holdout_RMSE": m_hgb[1],
                "Holdout_MAE": m_hgb[2],
                "Holdout_R2": m_hgb[3],
            },
            {
                "model": "Seasonal Naive (Lag-21)",
                "CV_RMSLE_mean": "N/A (Standalone)",
                "Holdout_RMSLE": m_bas[0],
                "Holdout_RMSE": m_bas[1],
                "Holdout_MAE": m_bas[2],
                "Holdout_R2": m_bas[3],
            },
        ])

        va_sample = va_sub.sample(n=min(4000, len(va_sub)), random_state=42)
        perm = permutation_importance(
            mdl, va_sample[feat_cols], va_sample["y_log"], n_repeats=3, random_state=42
        )
        imp = np.clip(perm.importances_mean, 0.0, None)
        imp_pct = 100.0 * imp / max(float(imp.sum()), 1e-9)
        fi_df = pd.DataFrame({"feature": feat_cols, "perm_share_pos_pct": np.round(imp_pct, 2)})
        fi_df = fi_df.sort_values("perm_share_pos_pct", ascending=False)

        val_df = va_sub[["id", "date", "store_nbr", "family", "sales"]].copy()
        val_df["pred_best"] = va_pred
        val_df["pred_baseline"] = base_pred
        val_df["best_model_name"] = "HistGradientBoosting (Standalone)"

        tail_cols = ["id", "date", "store_nbr", "family", "onpromotion", "y_log"]
        hist_tail = recent[recent["date"] >= "2017-07-01"][tail_cols].copy()
        test_tmp = test_df[["id", "date", "store_nbr", "family", "onpromotion"]].copy()
        test_tmp["date"] = pd.to_datetime(test_tmp["date"])
        test_tmp["y_log"] = np.nan
        comb = pd.concat([hist_tail, test_tmp], ignore_index=True).sort_values(["store_nbr", "family", "date"])
        cgrp = comb.groupby(["store_nbr", "family"], observed=True)["y_log"]
        cs16 = cgrp.shift(16)
        comb["_s16"] = cs16
        comb["lag16"] = cs16.fillna(0.0)
        comb["lag21"] = cgrp.shift(21).fillna(0.0)
        comb["lag28"] = cgrp.shift(28).fillna(0.0)
        comb["roll14"] = (
            comb.groupby(["store_nbr", "family"], observed=True)["_s16"]
            .transform(lambda s: s.rolling(14, min_periods=1).mean())
            .fillna(0.0)
        )
        comb["dow"] = comb["date"].dt.dayofweek.astype(np.int8)
        comb["fam_code"] = pd.Categorical(comb["family"], categories=fam_categories).codes.astype(np.int8)
        test_feats = comb[comb["date"] >= pd.Timestamp("2017-08-16")].sort_values("id")
        pred_df = test_df.sort_values("id").copy()
        pred_df["sales"] = np.clip(np.expm1(mdl.predict(test_feats[feat_cols])), 0.0, None).round(2)

    return {
        "train": train_merged,
        "stores": stores_df,
        "oil": oil_df,
        "holidays": hol_df,
        "is_standalone": is_standalone,
        "model_comparison": comp_df,
        "feature_importance": fi_df,
        "val_predictions": val_df,
        "test_predictions": pred_df,
        "eda_summary": _read_optional_json("eda_summary.json"),
        "eda_holiday_impact": _read_optional_csv("eda_holiday_impact.csv"),
        "promo_sensitivity": _read_optional_csv("promo_sensitivity.csv"),
        "ablation_study": _read_optional_csv("ablation_study.csv"),
        "ablation_fold_metrics": _read_optional_csv("ablation_fold_metrics.csv"),
        "error_breakdown": _read_optional_csv("error_breakdown.csv"),
        "error_breakdown_extended": _read_optional_csv("error_breakdown_extended.csv"),
        "origin_checks": _read_optional_csv("origin_checks.csv"),
    }


def compute_quartiles_table(raw_num: pd.Series, clean_num: pd.Series) -> pd.DataFrame:
    """Tính bảng thống kê mô tả & tứ phân vị Trước vs Sau làm sạch."""
    def _stats(s: pd.Series) -> Dict[str, Any]:
        s_v = pd.to_numeric(s, errors="coerce").dropna()
        if len(s_v) == 0:
            stat_cols = [
                "Số mẫu hợp lệ", "Min", "Q1 (25%)", "Median (50%)",
                "Mean", "Q3 (75%)", "Max", "IQR",
            ]
            return {k: np.nan for k in stat_cols}
        q1, med, q3 = float(s_v.quantile(0.25)), float(s_v.median()), float(s_v.quantile(0.75))
        return {
            "Số mẫu hợp lệ": int(len(s_v)),
            "Min": round(float(s_v.min()), 2),
            "Q1 (25%)": round(q1, 2),
            "Median (50%)": round(med, 2),
            "Mean": round(float(s_v.mean()), 2),
            "Q3 (75%)": round(q3, 2),
            "Max": round(float(s_v.max()), 2),
            "IQR": round(q3 - q1, 2),
        }

    r_s = _stats(raw_num)
    c_s = _stats(clean_num)
    return pd.DataFrame({
        "Chỉ số thống kê": list(r_s.keys()),
        "Trước làm sạch (Raw)": list(r_s.values()),
        "Sau làm sạch (Clean)": list(c_s.values()),
    })


# ==============================================================================
# 4. THÀNH PHẦN GIAO DIỆN 2 TẦNG (CSS SÁNG, NAVY/TEAL/CORAL)
# ==============================================================================
def inject_custom_css() -> None:
    """Thiết lập giao diện sáng tối ưu độ phân giải 1366x768, không cuộn ngang."""
    st.markdown(
        """
        <style>
        .stApp { background-color: #FFFFFF; color: #0F172A; }
        .block-container { padding-top: 1.0rem; padding-bottom: 1.5rem; max-width: 1320px; }
        .main-header {
            background: linear-gradient(90deg, #1B365D 0%, #008080 100%);
            padding: 0.9rem 1.35rem;
            border-radius: 8px;
            color: #FFFFFF;
            margin-bottom: 0.75rem;
        }
        .main-header h2 { margin: 0; font-size: 1.38rem; font-weight: 700; color: #FFFFFF; }
        .main-header p { margin: 0.2rem 0 0 0; font-size: 0.88rem; opacity: 0.94; color: #E2E8F0; }
        .scope-badge {
            display: inline-block;
            background-color: #F1F5F9;
            border: 1px solid #CBD5E1;
            color: #1B365D;
            font-size: 0.80rem;
            font-weight: 600;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #1B365D;
            border-radius: 7px;
            padding: 0.62rem 0.82rem;
            margin-bottom: 0.55rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .kpi-card.alert { border-left-color: #D9534F; }
        .kpi-card.good { border-left-color: #008080; }
        .kpi-title {
            font-size: 0.75rem; color: #475569; font-weight: 600;
            text-transform: uppercase; letter-spacing: 0.02em;
        }
        .kpi-val { font-size: 1.24rem; font-weight: 700; color: #0F172A; margin-top: 0.12rem; }
        .kpi-sub { font-size: 0.78rem; color: #64748B; margin-top: 0.08rem; }
        .biz-conclusion {
            background-color: #F8FAFC;
            border-left: 4px solid #008080;
            padding: 0.55rem 0.85rem;
            border-radius: 4px;
            font-size: 0.88rem;
            color: #1E293B;
            margin-top: 0.25rem;
            margin-bottom: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def scope_badge(scope_text: str) -> None:
    """Hiển thị thẻ phạm vi dữ liệu đang trình bày."""
    st.markdown(f'<div class="scope-badge">{html.escape(scope_text)}</div>', unsafe_allow_html=True)


def kpi_box(title: str, value: str, subtitle: str = "", tone: str = "navy") -> None:
    """Hiển thị thẻ KPI với đơn vị rõ ràng và màu chuẩn Navy/Teal/Coral."""
    cls = "kpi-card" if tone == "navy" else f"kpi-card {tone}"
    st.markdown(
        f'<div class="{cls}"><div class="kpi-title">{html.escape(title)}</div>'
        f'<div class="kpi-val">{html.escape(value)}</div>'
        f'<div class="kpi-sub">{html.escape(subtitle)}</div></div>',
        unsafe_allow_html=True,
    )


def biz_conclusion(text: str) -> None:
    """Hiển thị 1 câu kết luận nghiệp vụ ngay dưới biểu đồ chính (Tầng 1)."""
    st.markdown(
        f'<div class="biz-conclusion"><strong>Kết luận nghiệp vụ:</strong> {html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


# ==============================================================================
# 5. CHẾ ĐỘ 1: CHẤT LƯỢNG DỮ LIỆU (D03, D04, D05)
# ==============================================================================
def render_mode_1_audit() -> None:
    """Chế độ 1: Tổng quan 7 bảng (Grouped Bar + Union OR) & Kiểm toán trường theo schema (D03, D04, D05, D08)."""
    audit_sum = _read_optional_csv("audit_summary.csv")
    audit_cols = _read_optional_csv("audit_columns.csv")
    corpus_df = compute_corpus_union_audit()

    # TẦNG 1: TỔNG QUAN 7 BẢNG TRƯỚC KHI DRILL-DOWN (D03, D08)
    scope_badge("Phạm vi: Toàn hệ thống (7 tệp CSV thô — kiểm toán đúng schema)")
    st.subheader("Tổng quan Chất lượng Dữ liệu 7 Bảng CSV")

    if len(corpus_df) > 0:
        tot_rows = int(corpus_df["rows"].sum())
        tot_cols = int(corpus_df["cols"].sum())
        tot_cells = int(corpus_df["total_cells"].sum())
        tot_def_na = int(corpus_df["default_na"].sum())
        tot_act_miss = int(corpus_df["actual_missing"].sum())
        tot_gap = int(corpus_df["hidden_gap"].sum())
        tot_unique_dirty = int(corpus_df["unique_dirty_cells"].sum())
        tot_multi = int(corpus_df["multi_error_cells"].sum())
        tot_flags = int(corpus_df["total_flag_mentions"].sum())

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            kpi_box(
                "Quy mô dữ liệu thô",
                f"{fmt_int(tot_rows)} dòng",
                f"{fmt_int(tot_cols)} cột cộng dồn | {fmt_int(tot_cells)} ô",
            )
        with k2:
            kpi_box(
                "Tổng số ô lỗi duy nhất (Union OR)",
                f"{fmt_int(tot_unique_dirty)} ô",
                f"Chiếm {fmt_pct(100.0 * tot_unique_dirty / max(tot_cells, 1))} tổng số ô toàn kho",
                tone="alert",
            )
        with k3:
            kpi_box(
                "Số ô đa lỗi (>= 2 lỗi đồng thời)",
                f"{fmt_int(tot_multi)} ô",
                f"Tổng lượt gắn cờ cộng dồn: {fmt_int(tot_flags)} (có chồng lấp)",
                tone="alert",
            )
        with k4:
            kpi_box(
                "Giá trị thiếu thực & khoảng mù",
                f"{fmt_int(tot_act_miss)} ô",
                f"Pandas NaN mặc định: {fmt_int(tot_def_na)} (bỏ sót {fmt_int(tot_gap)} ô)",
                tone="alert",
            )

        # D08: Biểu đồ Cột nhóm (Grouped Bar) so sánh độc lập từng nhóm lỗi, KHÔNG cộng chồng >100%
        grp_df = corpus_df.copy()
        denom = grp_df["total_cells"].clip(lower=1)
        grp_df["Giá trị thiếu thực"] = (100.0 * grp_df["actual_missing"] / denom).round(2)
        grp_df["Ngày dùng dấu /"] = (100.0 * grp_df["slash_dates"] / denom).round(2)
        grp_df["Đơn vị & dấu phẩy"] = (100.0 * grp_df["unit_comma_cells"] / denom).round(2)
        grp_df["Khoảng trắng đầu/cuối"] = (100.0 * grp_df["extra_whitespace"] / denom).round(2)
        grp_df["Cắt cụt & lệch HOA/thường"] = (100.0 * grp_df["trunc_case_cells"] / denom).round(2)
        grp_df["Sentinel, âm & vượt ngưỡng"] = (100.0 * grp_df["sent_neg_out_cells"] / denom).round(2)

        grp_cols = [
            "Giá trị thiếu thực",
            "Ngày dùng dấu /",
            "Đơn vị & dấu phẩy",
            "Khoảng trắng đầu/cuối",
            "Cắt cụt & lệch HOA/thường",
            "Sentinel, âm & vượt ngưỡng",
        ]
        melt_df = grp_df.melt(
            id_vars=["table_key"],
            value_vars=grp_cols,
            var_name="Nhóm lỗi độc lập",
            value_name="Tỷ lệ (% tổng ô bảng)",
        )
        fig_ov = px.bar(
            melt_df,
            x="table_key",
            y="Tỷ lệ (% tổng ô bảng)",
            color="Nhóm lỗi độc lập",
            barmode="group",
            title="So sánh Tỷ lệ Lỗi theo Từng Nhóm Độc lập trên 7 Bảng CSV (Grouped Bar — không cộng dồn chồng lấp)",
            color_discrete_sequence=[
                PALETTE["coral"], PALETTE["amber"], PALETTE["navy"],
                PALETTE["teal"], "#6366F1", "#475569",
            ],
        )
        fig_ov.update_layout(
            height=320, margin=dict(t=42, b=10), xaxis_title="Bảng CSV thô",
            yaxis_title="Tỷ lệ (% trên tổng ô bảng)",
        )
        st.plotly_chart(fig_ov, width="stretch")
        biz_conclusion(
            f"Kho dữ liệu thô có {fmt_int(tot_unique_dirty)} ô lỗi duy nhất (Union OR), trong đó "
            f"{fmt_int(tot_multi)} ô mắc đồng thời từ 2 lỗi trở lên (khiến tổng lượt gắn cờ đạt "
            f"{fmt_int(tot_flags)}); biến id=9999 được miễn trừ Sentinel theo đúng schema."
        )

    st.divider()

    # BỘ LỌC / CHỌN TRƯỜNG DỮ LIỆU + TẦNG 1 CHI TIẾT TRƯỜNG ĐANG CHỌN
    col_left, col_right = st.columns([1.0, 2.25], gap="large")
    with col_left:
        st.subheader("Bộ lọc / Chọn trường dữ liệu")
        selected_key = st.selectbox(
            "Chọn bảng dữ liệu (File 1 → File 7):",
            options=list(RAW_FILENAMES.keys()),
            format_func=lambda k: TABLE_LABELS[k],
            key="m1_table",
        )
        df_raw = load_raw_table_cached(selected_key)
        selected_col = st.selectbox(
            "Chọn trường dữ liệu cần kiểm tra:",
            options=list(df_raw.columns),
            key="m1_col",
        )
        top_n = st.slider("Số dòng hiển thị bảng tần số:", min_value=5, max_value=30, value=12, key="m1_topn")

        prof = profile_raw_column(selected_key, selected_col, top_n=top_n)
        ws_b = prof["ws_breakdown"]

        st.markdown("---")
        kpi_box(
            "Số ô lỗi duy nhất (Phép hợp OR)",
            f"{fmt_int(prof['unique_dirty_cells'])} ô",
            (
                f"Ô đa lỗi (>=2): {fmt_int(prof['multi_error_cells'])} | "
                f"Tổng lượt cờ: {fmt_int(prof['total_flag_mentions'])}"
            ),
            tone="alert" if prof["unique_dirty_cells"] > 0 else "good",
        )
        kpi_box(
            "Giá trị thiếu thực vs NaN mặc định",
            f"{fmt_pct(prof['actual_miss_pct'])} ({fmt_int(prof['actual_miss'])} ô)",
            f"NaN mặc định: {fmt_int(prof['default_na'])} → Bỏ sót {fmt_int(prof['hidden_gap'])} ô",
            tone="alert" if prof["actual_miss"] > 0 else "good",
        )
        kpi_box(
            "Khoảng trắng đầu/cuối; Chuỗi & HOA/thường",
            f"{fmt_int(ws_b['total_whitespace_cells'])} ô trắng | {fmt_int(prof['truncations'])} cắt cụt",
            (
                f"Đầu: {fmt_int(ws_b['leading_only'])} | Cuối: {fmt_int(ws_b['trailing_only'])} | "
                f"Cả 2: {fmt_int(ws_b['both'])} | Lệch HOA/thường: {fmt_int(prof['case_norm_errors'])}"
            ),
            tone="alert" if (
                ws_b["total_whitespace_cells"] + prof["truncations"] + prof["case_norm_errors"]
            ) > 0 else "good",
        )
        sent_cnt = prof["sent_m1"] + prof["sent_9999"]
        schema_note = (
            "Không áp Sentinel trên khóa id/store_nbr"
            if selected_col in {"id", "store_nbr"}
            else f"Sentinel (-1/9999): {fmt_int(sent_cnt)} | ĐV: {fmt_int(prof['unit_noise'])}"
        )
        kpi_box(
            "Giá trị âm và giá trị vượt ngưỡng",
            f"{fmt_int(prof['neg_anom'])} âm | {fmt_int(prof['outliers_100x'])} vượt ngưỡng",
            schema_note,
            tone="alert" if (prof["neg_anom"] + prof["outliers_100x"] + sent_cnt) > 0 else "good",
        )

        st.download_button(
            label="⬇️ Tải báo cáo chất lượng cột (.CSV)",
            data=build_column_audit_export(selected_key, selected_col, prof),
            file_name=f"audit_{selected_key}_{selected_col}.csv",
            mime="text/csv",
            width="stretch",
        )

    with col_right:
        scope_badge(f"Phạm vi: Bảng {selected_key} → trường {selected_col} ({fmt_int(prof['rows'])} dòng)")
        st.subheader(f"Chi tiết chất lượng / Giá trị thiếu: `{selected_key}.{selected_col}`")

        # Biểu đồ chính của trường đang chọn (Tầng 1)
        if selected_col == "date":
            fig_d = go.Figure(data=[
                go.Bar(
                    name="Chuẩn YYYY-MM-DD",
                    x=["Định dạng Ngày"],
                    y=[prof["dash_dates"]],
                    marker_color=PALETTE["navy"],
                ),
                go.Bar(
                    name="Sai chuẩn YYYY/MM/DD",
                    x=["Định dạng Ngày"],
                    y=[prof["slash_dates"]],
                    marker_color=PALETTE["amber"],
                ),
                go.Bar(
                    name="Giá trị thiếu thực",
                    x=["Định dạng Ngày"],
                    y=[prof["actual_miss"]],
                    marker_color=PALETTE["coral"],
                ),
            ])
            fig_d.update_layout(
                barmode="group",
                title=f"Phân bổ định dạng và giá trị thiếu trên `{selected_col}` (Grouped Bar)",
                height=310,
            )
            st.plotly_chart(fig_d, width="stretch")
            biz_conclusion(
                f"Trường `{selected_col}` trộn lẫn {fmt_int(prof['slash_dates'])} ngày dấu '/' với "
                f"{fmt_int(prof['dash_dates'])} ngày chuẩn và thiếu {fmt_int(prof['actual_miss'])} ô; "
                "cần khôi phục trước khi kiểm tra trùng lặp."
            )
        elif len(prof["numeric_sample"]) > 0 and selected_col not in {"id", "store_nbr"}:
            fig_num = make_subplots(
                rows=1, cols=2,
                subplot_titles=("Phân phối log10(|giá trị|+1) trước lọc", "Hộp ngoại lai (thang gốc)"),
            )
            s_v = prof["numeric_sample"]
            fig_num.add_trace(
                go.Histogram(x=np.log10(np.abs(s_v) + 1), nbinsx=40, marker_color=PALETTE["teal"], name="log10|x|"),
                row=1, col=1,
            )
            fig_num.add_trace(
                go.Box(y=s_v, marker_color=PALETTE["coral"], name="Giá trị thô"),
                row=1, col=2,
            )
            fig_num.update_layout(
                height=310, showlegend=False,
                title_text=f"Giá trị âm, Sentinel và vượt ngưỡng trên `{selected_col}`",
            )
            st.plotly_chart(fig_num, width="stretch")
            biz_conclusion(
                f"Ghi nhận {fmt_int(prof['neg_anom'])} giá trị âm, {fmt_int(sent_cnt)} mã Sentinel "
                f"và {fmt_int(prof['outliers_100x'])} điểm vượt ngưỡng; {prof['outlier_rationale']}"
            )
        else:
            ft = prof["freq_table"].sort_values("Tần số", ascending=True)
            fig_bar = px.bar(
                ft, x="Tần số", y="Hiển thị (␣)", orientation="h",
                text="Tỷ lệ (%)", color_discrete_sequence=[PALETTE["teal"]],
                title=f"Top {top_n} giá trị thô (hiển thị khoảng trắng bằng ký hiệu ␣)",
            )
            fig_bar.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_bar.update_layout(height=320)
            st.plotly_chart(fig_bar, width="stretch")
            biz_conclusion(
                f"Trường `{selected_col}` có {fmt_int(ws_b['total_whitespace_cells'])} ô thừa khoảng trắng, "
                f"{fmt_int(prof['case_norm_errors'])} ô lệch chuẩn HOA/thường và "
                f"{fmt_int(ws_b['internal_whitespace_preserved'])} chuỗi có khoảng trắng giữa từ hợp lệ được bảo toàn."
            )

        # TẦNG 2: CHI TIẾT CHUYÊN SÂU TRONG TABS (D03, D04, D05, D08)
        t1, t2, t3 = st.tabs([
            "Phân rã khoảng trắng (␣) & Giá trị thiếu",
            "Bảng tần số giá trị thô (repr)",
            "Tổng hợp Union OR 7 bảng & Quy tắc schema",
        ])
        with t1:
            ws_sum = ws_b["leading_only"] + ws_b["trailing_only"] + ws_b["both"]
            ws_tbl = pd.DataFrame([
                {
                    "Nhóm phân rã": "Chỉ khoảng trắng đầu (leading_only)",
                    "Số ô": ws_b["leading_only"],
                    "Ghi chú": "Thừa ký tự trắng bên trái",
                },
                {
                    "Nhóm phân rã": "Chỉ khoảng trắng cuối (trailing_only)",
                    "Số ô": ws_b["trailing_only"],
                    "Ghi chú": "Thừa ký tự trắng bên phải",
                },
                {
                    "Nhóm phân rã": "Cả hai đầu (both)",
                    "Số ô": ws_b["both"],
                    "Ghi chú": "Bao gồm cả chuỗi chỉ gồm ký tự trắng",
                },
                {
                    "Nhóm phân rã": "Tổng kiểm chứng (leading + trailing + both)",
                    "Số ô": ws_sum,
                    "Ghi chú": f"Khớp total_whitespace_cells = {ws_b['total_whitespace_cells']}",
                },
                {
                    "Nhóm phân rã": "Chuỗi chỉ gồm ký tự trắng (all_whitespace_only)",
                    "Số ô": ws_b["all_whitespace_only"],
                    "Ghi chú": "Chuyển về NaN khi làm sạch",
                },
                {
                    "Nhóm phân rã": "Khoảng trắng hợp lệ ở giữa từ được bảo toàn",
                    "Số ô": ws_b["internal_whitespace_preserved"],
                    "Ghi chú": "Ví dụ: 'GROCERY I', 'HOME CARE'",
                },
            ])
            c_l, c_r = st.columns(2)
            with c_l:
                st.markdown("**Kiểm chứng phân rã 3 nhóm khoảng trắng không giao nhau:**")
                st.dataframe(ws_tbl, width="stretch", hide_index=True)
            with c_r:
                st.markdown("**Chi tiết các token giá trị thiếu được nhận diện:**")
                if len(prof["token_table"]) > 0:
                    st.dataframe(prof["token_table"], width="stretch", hide_index=True)
                else:
                    st.info("Trường đang chọn không chứa token giá trị thiếu.")

            if len(prof["ws_sample_table"]) > 0:
                st.markdown("**Mẫu giá trị thực tế có khoảng trắng đầu/cuối (ký hiệu `␣` + `repr()`):**")
                st.dataframe(prof["ws_sample_table"], width="stretch", hide_index=True)

        with t2:
            st.dataframe(
                prof["freq_table"][["Hiển thị (␣)", "Chuỗi gốc (repr)", "Tần số", "Tỷ lệ (%)"]],
                width="stretch",
                hide_index=True,
                height=310,
            )

        with t3:
            st.markdown(f"**Ngưỡng đang áp dụng cho `{selected_col}`:** {prof['outlier_rationale']}")
            st.markdown("**Bảng kiểm toán Union OR & Đa lỗi theo đúng schema (`compute_corpus_union_audit`):**")
            st.dataframe(corpus_df, width="stretch", hide_index=True)
            if audit_sum is not None:
                st.markdown("**Tham chiếu log kiểm toán Pipeline (`audit_summary.csv`):**")
                st.dataframe(audit_sum, width="stretch", hide_index=True)
            if audit_cols is not None:
                st.markdown("**Tham chiếu chi tiết theo từng cột (`audit_columns.csv`):**")
                st.dataframe(audit_cols, width="stretch", hide_index=True, height=240)


# ==============================================================================
# 6. CHẾ ĐỘ 2: XỬ LÝ DỮ LIỆU (D01, D02, D03, D04, D06, D07, D09)
# ==============================================================================
def render_mode_2_cleaning() -> None:
    """Chế độ 2: Kiểm chứng sau xử lý tách bạch 2 chỉ số + Truy xuất source_row_id + ERD 3 nhóm khóa."""
    col_left, col_right = st.columns([1.0, 2.25], gap="large")
    clean_stats = _read_optional_json("cleaning_stats.json")

    with col_left:
        st.subheader("Bộ lọc / Chọn trường dữ liệu")
        selected_key = st.selectbox(
            "Chọn bảng cần kiểm chứng xử lý:",
            options=list(RAW_FILENAMES.keys()),
            format_func=lambda k: TABLE_LABELS[k],
            key="m2_table",
        )
        df_raw = load_raw_table_cached(selected_key)
        df_clean, meta = load_clean_table_cached(selected_key)
        common_cols = [c for c in df_clean.columns if c in df_raw.columns and c != "source_row_id"]
        selected_col = st.selectbox("Chọn biến đối chiếu Trước và Sau:", options=common_cols, key="m2_col")

        rem_err = count_remaining_format_errors(df_clean, selected_key)

        # D09: Đếm ĐỘC LẬP từng cờ điền khuyết thay vì chuỗi if/elif chỉ đếm một loại
        imp_details: List[str] = []
        imp_total = 0
        if "is_imputed" in df_clean.columns:
            c_sal = int(df_clean["is_imputed"].sum())
            imp_total += c_sal
            imp_details.append(f"sales (is_imputed): {fmt_int(c_sal)}")
        if "is_promo_imputed" in df_clean.columns:
            c_prm = int(df_clean["is_promo_imputed"].sum())
            imp_total += c_prm
            imp_details.append(f"onpromotion (is_promo_imputed): {fmt_int(c_prm)}")
        if "is_tx_imputed" in df_clean.columns:
            c_tx = int(df_clean["is_tx_imputed"].sum())
            imp_total += c_tx
            imp_details.append(f"transactions (is_tx_imputed): {fmt_int(c_tx)}")
        if selected_key == "oil":
            oil_ffill = (
                int(clean_stats["stats"]["oil"].get("ffill_imputed", 0))
                if clean_stats and "oil" in clean_stats.get("stats", {})
                else max(
                    0,
                    int(strip_unit_to_num(df_raw["dcoilwtico"]).isna().sum()) - rem_err["remaining_missing_count"],
                )
            )
            imp_total += oil_ffill
            imp_details.append(f"dcoilwtico (ffill ngày nghỉ Mỹ): {fmt_int(oil_ffill)}")

        rec_rate = 100.0 * meta["clean_rows"] / max(meta["raw_rows"], 1)
        miss_cols_desc = (
            ", ".join(f"{k}: {fmt_int(v)}" for k, v in rem_err["remaining_missing_cols"].items())
            or "0 ô khuyết ở cột sạch"
        )

        st.markdown("---")
        kpi_box(
            "Tỷ lệ giữ lại bản ghi",
            fmt_pct(rec_rate, 1),
            f"{fmt_int(meta['clean_rows'])} / {fmt_int(meta['raw_rows'])} dòng ({meta['source']})",
            tone="good",
        )
        # D02 + P0 01: Tách bạch hoàn toàn Lỗi định dạng, Lỗi kiểu/miền giá trị và Giá trị khuyết còn lại
        dom_sub = (
            (
                f" | Kiểu/miền: {fmt_int(rem_err['remaining_domain_errors'])} "
                f"(gồm {rem_err['documented_fallback_cells']} ngoại lệ quy ước)"
            )
            if rem_err.get("documented_fallback_cells", 0) > 0
            else f" | Kiểu/miền ngoài quy ước: {fmt_int(rem_err['remaining_domain_errors'])}"
        )
        kpi_box(
            "Lỗi định dạng/kỹ thuật còn lại",
            f"{fmt_int(rem_err['remaining_format_errors'])} lỗi",
            (
                f"ĐV: {rem_err['unit_noise']} | ',': {rem_err['comma_decimal']} | "
                f"Trắng: {rem_err['extra_whitespace']} | Token: {rem_err['missing_tokens']}{dom_sub}"
            ),
            tone="good" if rem_err["remaining_format_errors"] == 0 else "alert",
        )
        kpi_box(
            "Giá trị khuyết chưa xác minh còn lại",
            f"{fmt_int(rem_err['remaining_missing_count'])} ô NaN/NaT",
            f"Phân bổ cột sạch: {miss_cols_desc}",
            tone="alert" if rem_err["remaining_missing_count"] > 0 else "good",
        )
        kpi_box(
            "Tổng giá trị điền khuyết (tách theo cờ)",
            f"{fmt_int(imp_total)} ô",
            " | ".join(imp_details) if imp_details else "Bảng tĩnh không nội suy chuỗi thời gian",
            tone="navy",
        )
        kpi_box(
            "Mức giảm dung lượng RAM (MiB)",
            f"-{fmt_pct(meta['ram_saved_pct'], 1)}",
            f"{fmt_num(meta['ram_raw_mb'], 2)} MiB → {fmt_num(meta['ram_clean_mb'], 2)} MiB",
            tone="good",
        )

    with col_right:
        scope_badge(f"Phạm vi: Bảng {selected_key} → biến {selected_col} (Trước vs Sau xử lý)")
        st.subheader(f"Kiểm chứng Xử lý Dữ liệu: `{selected_key}.{selected_col}`")

        # Tầng 1: Biểu đồ đối chiếu chính
        if pd.api.types.is_numeric_dtype(df_clean[selected_col]) and selected_col not in {"id", "store_nbr", "date"}:
            raw_num = strip_unit_to_num(df_raw[selected_col]).dropna()
            clean_num = pd.to_numeric(df_clean[selected_col], errors="coerce").dropna()
            raw_plot = raw_num.sample(40_000, random_state=42) if len(raw_num) > 40_000 else raw_num
            clean_plot = clean_num.sample(40_000, random_state=42) if len(clean_num) > 40_000 else clean_num

            fig_cmp = make_subplots(
                rows=1, cols=2,
                subplot_titles=("Phân phối log10(|x|+1) Trước và Sau", "Hộp phân phối Sau khi sạch"),
            )
            fig_cmp.add_trace(
                go.Histogram(
                    x=np.log10(np.abs(raw_plot) + 1), name="Trước xử lý",
                    marker_color=PALETTE["coral"], opacity=0.58,
                ),
                row=1, col=1,
            )
            fig_cmp.add_trace(
                go.Histogram(
                    x=np.log10(clean_plot.clip(lower=0) + 1), name="Sau xử lý",
                    marker_color=PALETTE["teal"], opacity=0.72,
                ),
                row=1, col=1,
            )
            fig_cmp.add_trace(go.Box(y=clean_plot, name="Sau xử lý", marker_color=PALETTE["navy"]), row=1, col=2)
            fig_cmp.update_layout(
                barmode="overlay", height=320,
                title_text=f"Hiệu quả chuẩn hóa và khử nhiễu biến `{selected_col}`",
            )
            st.plotly_chart(fig_cmp, width="stretch")
            biz_conclusion(
                f"Sau chuẩn hóa, biến `{selected_col}` đạt 0 lỗi định dạng/kỹ thuật; còn "
                f"{fmt_int(rem_err['remaining_missing_cols'].get(selected_col, 0))} ô NaN chưa xác minh "
                "(không nhìn tương lai) và các đỉnh khuyến mãi hợp lệ được giữ nguyên."
            )
        else:
            r_u = int(df_raw[selected_col].astype(str).nunique())
            c_u = int(df_clean[selected_col].astype(str).nunique())
            r_m = int(df_raw[selected_col].astype(str).str.strip().isin(MISSING_TOKENS).sum())
            c_m = int(df_clean[selected_col].isna().sum())
            cmp_bar = pd.DataFrame({
                "Chỉ số": ["Số nhãn phân mảnh / khác biệt", "Số giá trị thiếu (NaN / Token ẩn)"],
                "Trước xử lý": [r_u, r_m],
                "Sau xử lý": [c_u, c_m],
            }).melt(id_vars="Chỉ số", var_name="Giai đoạn", value_name="Số lượng")
            fig_cat = px.bar(
                cmp_bar, x="Chỉ số", y="Số lượng", color="Giai đoạn", barmode="group",
                color_discrete_map={"Trước xử lý": PALETTE["coral"], "Sau xử lý": PALETTE["teal"]},
                title=f"Chuẩn hóa nhãn và khôi phục khuyết thiếu trên `{selected_col}`",
            )
            fig_cat.update_layout(height=320)
            st.plotly_chart(fig_cat, width="stretch")
            biz_conclusion(
                f"Số lượng nhãn của `{selected_col}` chuẩn hóa từ {fmt_int(r_u)} về {fmt_int(c_u)} nhãn chuẩn, "
                f"giữ {fmt_int(rem_err['remaining_missing_cols'].get(selected_col, 0))} ô khuyết chưa xác minh."
            )

        st.markdown(
            f"**Bảng kiểm chứng chuẩn hóa & tách cờ sau xử lý trên toàn bảng `{selected_key}` "
            "(`validate_column_schema`):**"
        )
        verify_4_df = build_post_cleaning_verification_table(selected_key, df_clean, rem_err)
        st.dataframe(verify_4_df, width="stretch", hide_index=True)

        # TẦNG 2: TABS CHUYÊN SÂU (D01, D03, D04, D06, D07, D09)
        tab_trace, tab_bench, tab_erd = st.tabs([
            "🔍 Truy xuất bản ghi Trước / Sau",
            "📊 Benchmark Điền khuyết, Ngoại lai & Quy tắc",
            "🔗 Quan hệ 7 Bảng (ERD & Khóa PK/FK)",
        ])

        with tab_trace:
            f1, f2, f3, f4 = st.columns([1.2, 0.9, 1.1, 0.7])
            with f1:
                err_kind = st.selectbox("Lọc loại lỗi / Rule ID:", options=ERROR_TRACE_FILTERS, key="m2_trace_err")
            with f2:
                trace_col = st.selectbox("Lọc theo cột:", options=["Tất cả"] + common_cols, key="m2_trace_col")
            with f3:
                trace_search = st.text_input("Tìm ID, source_row_id hoặc từ khóa:", value="", key="m2_trace_search")
            with f4:
                page_size = st.selectbox("Dòng / trang:", options=[10, 20, 30], index=0, key="m2_trace_size")

            samples_df = build_before_after_samples(
                selected_key,
                df_raw,
                df_clean,
                error_filter=err_kind,
                col_filter=trace_col,
                search_query=trace_search,
                max_rows=120,
            )
            if len(samples_df) == 0:
                st.info("Không tìm thấy bản ghi khớp bộ lọc/tìm kiếm ở bảng đang chọn.")
            else:
                n_pages = max(1, (len(samples_df) + page_size - 1) // page_size)
                pg = st.number_input(
                    "Trang hiển thị:", min_value=1, max_value=n_pages, value=1, step=1, key="m2_trace_pg"
                )
                start_i = (pg - 1) * page_size
                end_i = start_i + page_size
                st.dataframe(samples_df.iloc[start_i:end_i], width="stretch", hide_index=True)
                with st.popover("ⓘ Chi tiết phương pháp & giả định"):
                    st.caption(
                        f"Hiển thị {start_i + 1}–{min(start_i + page_size, len(samples_df))} / "
                        f"{len(samples_df)} mẫu truy xuất (căn chỉnh bằng source_row_id, lọc TRƯỚC phân trang). "
                        "Các ô R06 gắn rõ 'Giá trị ước lượng'."
                    )

            dropped_all = _read_optional_csv("dropped_records.csv")
            if dropped_all is not None:
                dropped_tbl = dropped_all.loc[dropped_all["table"] == selected_key].reset_index(drop=True)
                st.markdown(
                    f"**Bản ghi bị loại / hợp nhất (`dropped_records.csv` — {fmt_int(len(dropped_tbl))} dòng "
                    f"trên `{selected_key}`; bảo toàn "
                    f"`{fmt_int(meta['clean_rows'])} + {fmt_int(len(dropped_tbl))} = {fmt_int(meta['raw_rows'])}`):**"
                )
                if len(dropped_tbl) > 0:
                    st.dataframe(dropped_tbl, width="stretch", hide_index=True, height=220)
                else:
                    st.caption(f"Bảng `{selected_key}` bảo toàn 100% dòng gốc (`0` dòng bị loại).")

        with tab_bench:
            if (
                pd.api.types.is_numeric_dtype(df_clean[selected_col])
                and selected_col not in {"id", "store_nbr", "date"}
            ):
                n_clean_col = fmt_int(df_clean[selected_col].notna().sum())
                st.markdown(
                    f"**Bảng tứ phân vị Trước và Sau làm sạch (100% dữ liệu sạch, N = {n_clean_col}):**"
                )
                st.dataframe(
                    compute_quartiles_table(strip_unit_to_num(df_raw[selected_col]), df_clean[selected_col]),
                    width="stretch", hide_index=True,
                )

            imp_bench = _read_optional_csv("imputation_benchmark.csv")
            out_bench = _read_optional_csv("outlier_benchmark.csv")
            out_sens = _read_optional_csv("outlier_sensitivity_real.csv")
            peak_audit = _read_optional_csv("high_peak_audit.csv")
            hol_sens = _read_optional_csv("holiday_transferred_sensitivity.csv")
            ram_csv_bench = _read_optional_csv("ram_csv_read_benchmark.csv")
            ram_df = _read_optional_csv("ram_optimization.csv")
            if imp_bench is not None:
                st.markdown("**Thực nghiệm Mask-and-Recover (khóa mốc cutoff `< 2017-06-13` trước CV Fold 1):**")
                st.dataframe(imp_bench, width="stretch", hide_index=True)
            if out_bench is not None:
                st.markdown(
                    "**Benchmark Synthetic có ground truth (`> 25x & > 1.000`, "
                    "đối chứng đỉnh khuyến mãi $5\\times\\text{--}16\\times$):**"
                )
                st.dataframe(out_bench, width="stretch", hide_index=True)
                if (
                    clean_stats
                    and "threshold_tradeoff_rationale" in clean_stats.get("multiplier_synthetic_validation", {})
                ):
                    with st.popover("ⓘ Chi tiết phương pháp & giả định"):
                        st.info(clean_stats["multiplier_synthetic_validation"]["threshold_tradeoff_rationale"])
            if out_sens is not None:
                st.markdown("**Phân tích độ nhạy trên dữ liệu thật (`is_suspect_10x` 8x–25x, kèm `FE_beta` & `CV`):**")
                st.dataframe(out_sens, width="stretch", hide_index=True)
            if peak_audit is not None:
                st.markdown(
                    "**Kiểm toán đỉnh doanh số `> 25.000` (W03/T02 — Top 30 bản ghi giữ đỉnh/chuỗi cao vs nội suy):**"
                )
                st.dataframe(peak_audit.head(30), width="stretch", hide_index=True)
            if hol_sens is not None:
                st.markdown(
                    "**Độ nhạy trạng thái `holidays.transferred == Unknown` "
                    "(W05/T04 — Kèm `n` & Mann-Whitney `p_value`):**"
                )
                st.dataframe(hol_sens, width="stretch", hide_index=True)
                with st.popover("ⓘ Chi tiết phương pháp & giả định"):
                    st.caption(
                        "Chiều hướng tác động dương nhất quán ở cả hai chính sách (`National`, `Event`), "
                        "nhưng biên độ thay đổi đáng kể ở các nhóm cỡ mẫu nhỏ (`Local`, `Work Day`)."
                    )
            if ram_csv_bench is not None:
                st.markdown(
                    "**Benchmark RAM công bằng cùng tác vụ đọc CSV `train` "
                    "(T01: `full_csv_read` vs `chunksize=100.000`):**"
                )
                st.dataframe(ram_csv_bench, width="stretch", hide_index=True)
            if ram_df is not None:
                st.markdown("**Hiệu quả tối ưu RAM DataFrame, Parquet & RSS cô lập từng công đoạn (`psutil`):**")
                st.dataframe(ram_df, width="stretch", hide_index=True)

        with tab_erd:
            st.plotly_chart(build_erd_plotly_figure(), width="stretch")
            st.markdown(
                "**Kiểm chứng 3 Nhóm Khóa: Khóa chính (PK), Khóa nghiệp vụ (Candidate Key) "
                "& Khóa ngoại (FK 2 chiều):**"
            )
            pk_fk_df = build_pk_fk_audit_table()
            st.dataframe(pk_fk_df, width="stretch", hide_index=True)

            # D07: Tách bạch 2 nguyên nhân khuyết trên oil & ghi nhận trung lập left_only của transactions
            oil_raw_df = load_raw_table_cached("oil")
            oil_miss_date = int(oil_raw_df["date"].astype(str).str.strip().isin(MISSING_TOKENS).sum())
            oil_clean_df, _ = load_clean_table_cached("oil")
            oil_lead_na = int(oil_clean_df["dcoilwtico"].isna().sum())
            oil_ffill_n = (
                int(clean_stats["stats"]["oil"].get("ffill_imputed", 0))
                if clean_stats and "oil" in clean_stats.get("stats", {})
                else max(0, int(strip_unit_to_num(oil_raw_df["dcoilwtico"]).isna().sum()) - oil_lead_na)
            )
            with st.popover("ⓘ Chi tiết phương pháp & giả định"):
                st.caption(
                    f"Phân rã nguyên nhân khuyết bảng oil: (1) {fmt_int(oil_miss_date)} ngày làm việc bị mất chuỗi "
                    f"'date' trong CSV thô (khôi phục theo lịch Mon–Fri bdate_range); (2) {fmt_int(oil_ffill_n)} ngày "
                    "nghỉ lễ thị trường Mỹ / nhiễu số bị khuyết giá dcoilwtico được forward-fill nhân quả "
                    f"(giữ nguyên {fmt_int(oil_lead_na)} ngày đầu 2013-01-01 NaN), trong khi Thứ 7–Chủ nhật vốn "
                    "không nằm trong bdate_range. Với transactions, các cặp (date, store_nbr) left_only phản ánh "
                    "việc chưa có bản ghi thu ngân tương ứng và không suy đoán nguyên nhân đóng/mở cửa khi thiếu "
                    "nhật ký ERP."
                )


# ==============================================================================
# 7. CHẾ ĐỘ 3: PHÂN TÍCH VÀ DỰ BÁO (D10, D11, D12, D13)
# ==============================================================================
def compute_bq03_oil_stats(
    filtered: pd.DataFrame,
    oil_df: pd.DataFrame,
) -> Dict[str, Any]:
    """F04: Tính tương quan Spearman mức gốc và pct_change cho BQ-03, lọc bỏ NaN/Inf/-Inf.

    Args:
        filtered: DataFrame doanh số lịch sử đã áp bộ lọc cửa hàng/ngành hàng/ngày.
        oil_df: DataFrame chuỗi giá dầu WTI gồm cột ``date`` và ``dcoilwtico``.

    Returns:
        Dict gồm ``daily``, ``merged_oil``, ``diff_m``, ``n_obs``, ``rho_level``,
        ``rho_diff`` và ``p_diff`` đã đồng bộ sau khi lọc hữu hạn.
    """
    daily = (
        filtered.groupby("date", observed=True)["sales"]
        .sum()
        .reset_index()
        .sort_values("date")
    )
    oil_sub = oil_df.copy()
    oil_sub["date"] = pd.to_datetime(oil_sub["date"])
    merged_oil = daily.merge(oil_sub, on="date", how="inner").dropna(subset=["dcoilwtico"])
    merged_oil["oil_pct"] = merged_oil["dcoilwtico"].pct_change()
    merged_oil["sales_pct"] = merged_oil["sales"].pct_change()

    oil_pct_arr = merged_oil["oil_pct"].to_numpy(dtype=np.float64)
    sales_pct_arr = merged_oil["sales_pct"].to_numpy(dtype=np.float64)
    valid_mask = np.isfinite(oil_pct_arr) & np.isfinite(sales_pct_arr)
    diff_m = merged_oil.loc[valid_mask].copy()
    n_obs = int(valid_mask.sum())

    oil_lvl_arr = merged_oil["dcoilwtico"].to_numpy(dtype=np.float64)
    sales_lvl_arr = merged_oil["sales"].to_numpy(dtype=np.float64)
    lvl_mask = np.isfinite(oil_lvl_arr) & np.isfinite(sales_lvl_arr)
    if (
        int(lvl_mask.sum()) >= 6
        and len(np.unique(oil_lvl_arr[lvl_mask])) >= 2
        and len(np.unique(sales_lvl_arr[lvl_mask])) >= 2
    ):
        rho_lvl = float(stats.spearmanr(oil_lvl_arr[lvl_mask], sales_lvl_arr[lvl_mask])[0])
    else:
        rho_lvl = float("nan")

    if (
        n_obs >= 6
        and len(np.unique(oil_pct_arr[valid_mask])) >= 2
        and len(np.unique(sales_pct_arr[valid_mask])) >= 2
    ):
        sp_res = stats.spearmanr(oil_pct_arr[valid_mask], sales_pct_arr[valid_mask])
        rho_diff, p_diff = float(sp_res[0]), float(sp_res[1])
    else:
        rho_diff, p_diff = float("nan"), float("nan")

    return {
        "daily": daily,
        "merged_oil": merged_oil,
        "diff_m": diff_m,
        "n_obs": n_obs,
        "rho_level": rho_lvl,
        "rho_diff": rho_diff,
        "p_diff": p_diff,
    }


def format_bq03_oil_conclusion(
    n_obs: int,
    rho_level: float,
    rho_diff: float,
    p_diff: float,
) -> str:
    """F04: Sinh kết luận động 4 nhánh cho BQ-03 Giá dầu WTI theo n, ρ và p-value sau lọc.

    Args:
        n_obs: Số ngày quan sát pct_change hữu hạn hợp lệ sau lọc.
        rho_level: Hệ số tương quan Spearman ở mức gốc.
        rho_diff: Hệ số tương quan Spearman trên tỷ lệ thay đổi pct_change.
        p_diff: Giá trị p-value của kiểm định Spearman trên pct_change.

    Returns:
        Chuỗi kết luận tiếng Việt phù hợp với đúng 1 trong 4 nhánh kiểm định.
    """
    n = int(n_obs)
    if n < 6:
        return (
            f"Không đủ số ngày quan sát hợp lệ (n = {n} < 6) sau bộ lọc "
            "để kiểm định tương quan tỷ lệ thay đổi giá dầu."
        )
    if not (np.isfinite(rho_level) and np.isfinite(rho_diff) and np.isfinite(p_diff)):
        return (
            f"Chuỗi dữ liệu sau bộ lọc (n = {n} ngày) có phương sai bằng 0 (hằng số) "
            "nên không xác định được hệ số tương quan Spearman."
        )
    if p_diff < 0.05:
        return (
            f"Trong lát cắt đã lọc (n = {n} ngày), độ lớn tương quan Spearman chuyển từ "
            f"ρ = {rho_level:.4f} (mức gốc) sang ρ = {rho_diff:.4f} "
            f"(tỷ lệ thay đổi hàng ngày pct_change, p = {p_diff:.4f} < 0,05); "
            "cho thấy có sự đồng biến động ngắn hạn nhưng chưa đủ cơ sở kết luận quan hệ nhân quả."
        )
    return (
        f"Trong lát cắt đã lọc (n = {n} ngày), tương quan Spearman chuyển từ "
        f"ρ = {rho_level:.4f} (mức gốc) sang ρ = {rho_diff:.4f} "
        f"(tỷ lệ thay đổi hàng ngày pct_change, p = {p_diff:.4f} ≥ 0,05), "
        "chưa đủ bằng chứng thống kê về mối tương quan khác 0 ở tần suất biến động ngày."
    )


def compute_rop_metrics(
    grp_fc: Optional[pd.DataFrame],
    val_df: Optional[pd.DataFrame],
    rop_store: int,
    rop_fam: str,
    lead_days: int,
    z_safety: float,
    cover_days: int,
    cur_stock: float,
    in_transit: float,
    is_standalone: bool,
) -> Dict[str, Any]:
    """E05 + C03 + C06: Kiểm định chặt chuỗi ngày liên tiếp (L, P) và nguồn σ tách bạch ROP/Đặt hàng.

    Args:
        grp_fc: Chuỗi dự báo Test của cặp ``(rop_store, rop_fam)``.
        val_df: Bảng dự báo Holdout ngoài mẫu kèm cờ ``is_reliable_target`` (hoặc ``None``).
        rop_store: Mã cửa hàng đang mô phỏng.
        rop_fam: Tên ngành hàng đang mô phỏng.
        lead_days: Số ngày giao hàng L (>= 1).
        z_safety: Hệ số z tồn kho an toàn (>= 0).
        cover_days: Kỳ bao phủ đặt hàng P (ngày, >= 1).
        cur_stock: Tồn kho hiện tại nhập tay.
        in_transit: Hàng đang về nhập tay.
        is_standalone: Cờ đang chạy chế độ Standalone hay artifact Pipeline chính thức.

    Returns:
        Dict gồm cờ hợp lệ (``rop_valid``, ``order_valid``, ``sigma_valid``), giá trị hoặc ``np.nan``
        và lý do ``status_reason``.
    """
    inv_pos = float(cur_stock + in_transit)
    lead_n = max(1, int(lead_days))
    cover_n = max(1, int(cover_days))

    if grp_fc is None or len(grp_fc) == 0:
        reason = "Không có dữ liệu dự báo cho cặp Cửa hàng – Ngành hàng đang chọn."
        return {
            "empty": True,
            "sigma_valid": False,
            "rop_valid": False,
            "order_valid": False,
            "sigma_val": float("nan"),
            "sigma": float("nan"),
            "sigma_is_na": True,
            "sigma_display": "N/A",
            "sigma_source": "N/A (Không có dữ liệu dự báo)",
            "n_resid": 0,
            "n_valid_days": 0,
            "horizon_warning": True,
            "cover_warning": True,
            "lead_demand": float("nan"),
            "total_demand_L": float("nan"),
            "safety_stock": float("nan"),
            "rop_val": float("nan"),
            "rop": float("nan"),
            "inv_pos": inv_pos,
            "p_eff": 0,
            "period_demand": float("nan"),
            "order_qty": float("nan"),
            "status_reason": reason,
        }

    fc = grp_fc.copy()
    fc["_dt"] = pd.to_datetime(fc["date"], errors="coerce")
    fc["_sales"] = pd.to_numeric(fc["sales"], errors="coerce")
    fc = fc.sort_values("_dt", kind="mergesort", na_position="last").reset_index(drop=True)

    fc_dates = fc["_dt"]
    fc_sales = fc["_sales"].to_numpy(dtype=np.float64)
    has_nat = bool(fc_dates.isna().any())
    has_dup = bool(fc_dates.dropna().duplicated().any())
    has_bad_sales = bool((~np.isfinite(fc_sales)).any() or (fc_sales < 0.0).any())

    consec_days = 0
    if not has_nat:
        seen_days: set[pd.Timestamp] = set()
        d0 = fc_dates.iloc[0].normalize()
        for k in range(len(fc_dates)):
            dk = fc_dates.iloc[k].normalize()
            sk = float(fc_sales[k])
            if (dk != d0 + pd.Timedelta(days=k)) or (dk in seen_days) or (not np.isfinite(sk)) or (sk < 0.0):
                break
            seen_days.add(dk)
            consec_days += 1

    l_reasons: List[str] = []
    if has_nat:
        l_reasons.append("Chuỗi dự báo chứa giá trị ngày không hợp lệ (NaT)")
    if has_dup:
        l_reasons.append("Chuỗi dự báo chứa ngày trùng lặp")
    if has_bad_sales:
        l_reasons.append("Chuỗi dự báo chứa giá trị NaN/Inf hoặc số âm (< 0)")
    if (not l_reasons) and (consec_days < lead_n):
        l_reasons.append(
            f"Không đủ L = {lead_n} ngày lịch liên tiếp hợp lệ (chỉ có {consec_days} ngày)"
        )
    demand_l_valid = (len(l_reasons) == 0) and (consec_days >= lead_n)

    # Tách bạch tuyệt đối nguồn σ: Official KHÔNG fallback sang Standalone
    sigma_val = float("nan")
    sigma_valid = False
    n_resid = 0
    if not is_standalone:
        req_cols = {"store_nbr", "family", "sales", "pred_best", "is_reliable_target"}
        if val_df is None or len(val_df) == 0:
            sigma_source = "N/A (Thiếu dữ liệu Holdout ngoài mẫu)"
        elif not req_cols.issubset(val_df.columns):
            sigma_source = "N/A (Thiếu cột is_reliable_target hoặc cột dự báo trong Holdout)"
        else:
            v_pair = val_df[(val_df["store_nbr"] == rop_store) & (val_df["family"] == rop_fam)]
            rel_flags = np.array(
                [
                    (isinstance(v, (bool, np.bool_)) and bool(v))
                    or (isinstance(v, (int, np.integer)) and int(v) == 1)
                    for v in v_pair["is_reliable_target"].tolist()
                ],
                dtype=bool,
            )
            v_rel = v_pair.loc[rel_flags]
            s_arr = pd.to_numeric(v_rel["sales"], errors="coerce").to_numpy(dtype=np.float64)
            p_arr = pd.to_numeric(v_rel["pred_best"], errors="coerce").to_numpy(dtype=np.float64)
            fin_mask = np.isfinite(s_arr) & np.isfinite(p_arr)
            resid = s_arr[fin_mask] - p_arr[fin_mask]
            resid = resid[np.isfinite(resid)]
            n_resid = int(len(resid))
            if n_resid >= 2:
                cand_sig = float(np.std(resid, ddof=1))
                if np.isfinite(cand_sig):
                    sigma_valid = True
                    sigma_val = cand_sig
                    sigma_source = f"Độ lệch chuẩn phần dư Holdout ngoài mẫu (n_resid={n_resid})"
                else:
                    sigma_source = "N/A (Phần dư Holdout không hữu hạn)"
            else:
                sigma_source = f"N/A (Thiếu mẫu phần dư Holdout tin cậy: n={n_resid} < 2)"
    else:
        fin_fc = fc_sales[np.isfinite(fc_sales) & (fc_sales >= 0.0)]
        if len(fin_fc) >= 2:
            cand_sig = float(np.std(fin_fc, ddof=1))
            if np.isfinite(cand_sig):
                sigma_valid = True
                sigma_val = cand_sig
                sigma_source = (
                    "Độ lệch chuẩn chuỗi dự báo minh họa "
                    "(Standalone — chưa hiệu chỉnh phần dư)"
                )
            else:
                sigma_source = "N/A (Độ lệch chuẩn chuỗi dự báo minh họa không hữu hạn)"
        else:
            sigma_source = f"N/A (Thiếu mẫu chuỗi dự báo minh họa Standalone: n={len(fin_fc)} < 2)"

    if demand_l_valid and sigma_valid:
        rop_valid = True
        lead_demand = float(np.sum(fc_sales[:lead_n]))
        safety_stock = float(z_safety * sigma_val * np.sqrt(lead_n))
        rop_val = float(lead_demand + safety_stock)
        if cover_n < lead_n:
            order_valid = False
            cover_warning = True
            p_eff = 0
            period_demand = float("nan")
            order_qty = float("nan")
            status_reason = (
                "Kỳ bao phủ giả định P phải lớn hơn hoặc bằng thời gian giao hàng L "
                "(P < L không hợp lệ cho chính sách đặt hàng)."
            )
        elif consec_days < cover_n:
            order_valid = False
            cover_warning = True
            p_eff = int(consec_days)
            period_demand = float("nan")
            order_qty = float("nan")
            status_reason = "Không đủ P ngày lịch liên tiếp hợp lệ để tính lượng đặt hàng."
        else:
            order_valid = True
            cover_warning = False
            p_eff = cover_n
            period_demand = float(np.sum(fc_sales[:p_eff]))
            order_qty = (
                max(0.0, float(period_demand + safety_stock - inv_pos))
                if inv_pos <= rop_val
                else 0.0
            )
            status_reason = "Hợp lệ đầy đủ (ROP & Lượng đặt hàng kỳ P)"
    else:
        rop_valid = False
        order_valid = False
        cover_warning = True
        lead_demand = float("nan")
        safety_stock = float("nan")
        rop_val = float("nan")
        p_eff = 0
        period_demand = float("nan")
        order_qty = float("nan")
        reasons = list(l_reasons)
        if not sigma_valid:
            reasons.append(sigma_source)
        status_reason = " | ".join(reasons)

    return {
        "empty": False,
        "sigma_valid": sigma_valid,
        "rop_valid": rop_valid,
        "order_valid": order_valid,
        "sigma_val": sigma_val,
        "sigma": sigma_val,
        "sigma_is_na": not sigma_valid,
        "sigma_display": fmt_num(sigma_val, 2) if sigma_valid else "N/A",
        "sigma_source": sigma_source,
        "n_resid": n_resid,
        "n_valid_days": consec_days,
        "horizon_warning": not demand_l_valid,
        "cover_warning": cover_warning,
        "lead_demand": lead_demand,
        "total_demand_L": lead_demand,
        "safety_stock": safety_stock,
        "rop_val": rop_val,
        "rop": rop_val,
        "inv_pos": inv_pos,
        "p_eff": p_eff,
        "period_demand": period_demand,
        "order_qty": order_qty,
        "status_reason": status_reason,
    }


def _extract_model_fit_seconds(comp_df: Optional[pd.DataFrame]) -> Tuple[float, float, bool]:
    """R03: Trích xuất thời gian chạy Holdout (giây) của cả LightGBM và Baseline từ model_comparison.csv."""
    nan_val = float("nan")
    if comp_df is None or comp_df.empty or "model" not in comp_df.columns:
        return nan_val, nan_val, False
    if "Holdout_fit_sec" not in comp_df.columns:
        return nan_val, nan_val, False

    m_col = comp_df["model"].astype(str)
    lgb_rows = comp_df.loc[m_col == "LightGBM", "Holdout_fit_sec"]
    base_rows = comp_df.loc[m_col.str.startswith("Seasonal Naive"), "Holdout_fit_sec"]
    if len(lgb_rows) == 0 or len(base_rows) == 0:
        return nan_val, nan_val, False

    lgb_raw = pd.to_numeric(lgb_rows.iloc[0], errors="coerce")
    base_raw = pd.to_numeric(base_rows.iloc[0], errors="coerce")
    if pd.isna(lgb_raw) or pd.isna(base_raw):
        return nan_val, nan_val, False
    lgb_sec = float(lgb_raw)
    base_sec = float(base_raw)
    if (not np.isfinite(lgb_sec)) or (not np.isfinite(base_sec)) or lgb_sec < 0.0 or base_sec < 0.0:
        return nan_val, nan_val, False
    return lgb_sec, base_sec, True


def compute_rop_breakeven_metrics(
    c_s: float,
    c_h: float,
    cpu_rate_usd_per_hr: float,
    lgb_fit_sec: Optional[float] = 21.835,
    baseline_fit_sec: Optional[float] = 0.0,
    forecast_total_units: Optional[float] = None,
    n_runs: int = 1,
    fixed_cost_usd: float = 0.0,
    has_runtime_artifact: bool = True,
    q: float = 0.5,
    vcpu_count: int = 1,
    pricing_unit: str = "USD/vCPU-giờ",
    is_filtered_slice: bool = False,
    fixed_cost_is_slice_specific: bool = False,
) -> Dict[str, Any]:
    """R03: Mô phỏng điều kiện hòa vốn theo công thức tổng quát Q = C / [q*c_s + (1 - q)*c_h].

    Trong đó C = F + C_compute với C_compute = N_runs * (max(0, t_LGB - t_Base) / 3600) * unit_price_hr.
    Nếu thiếu thời gian chạy, tham số không hợp lệ, mẫu số <= 0 hoặc lệch phạm vi lát cắt, trả N/A (NaN).
    """
    nan_val = float("nan")

    def _safe_float(val: Any) -> float:
        if isinstance(val, bool):
            return nan_val
        try:
            return float(val) if val is not None else nan_val
        except (TypeError, ValueError):
            return nan_val

    cs_val = _safe_float(c_s)
    ch_val = _safe_float(c_h)
    cpu_val = _safe_float(cpu_rate_usd_per_hr)
    lgb_s = _safe_float(lgb_fit_sec)
    base_s = _safe_float(baseline_fit_sec)
    fixed_val = _safe_float(fixed_cost_usd)
    n_runs_f = _safe_float(n_runs)
    q_val = _safe_float(q)
    vcpu_f = _safe_float(vcpu_count)
    fc_tot = _safe_float(forecast_total_units)

    timing_valid = bool(
        has_runtime_artifact
        and np.isfinite(lgb_s)
        and np.isfinite(base_s)
        and lgb_s >= 0.0
        and base_s >= 0.0
    )

    invalid_out: Dict[str, Any] = {
        "is_valid": False,
        "timing_valid": timing_valid,
        "invalid_reason": "",
        "cost_mode_label": "",
        "scope_pct_valid": False,
        "scope_mismatch": False,
        "n_runs": 0,
        "vcpu_count": 0,
        "pricing_unit": str(pricing_unit),
        "effective_unit_price_usd_per_hr": nan_val,
        "fixed_cost_usd": nan_val,
        "q": nan_val,
        "lgb_fit_sec": nan_val,
        "base_fit_sec": nan_val,
        "delta_fit_sec": nan_val,
        "delta_compute_per_run_usd": nan_val,
        "delta_compute_usd": nan_val,
        "total_cost_usd": nan_val,
        "breakeven_units": nan_val,
        "breakeven_stockout_units": nan_val,
        "breakeven_waste_units": nan_val,
        "breakeven_overstock_units": nan_val,
        "breakeven_blended_units": nan_val,
        "breakeven_pct_forecast": nan_val,
        "cs_ch_ratio": nan_val,
    }

    if not timing_valid:
        invalid_out["invalid_reason"] = (
            "Thiếu hoặc không hợp lệ số liệu thời gian chạy Holdout (LightGBM / Baseline)."
        )
        return invalid_out
    if (not np.isfinite(n_runs_f)) or n_runs_f < 1.0 or (n_runs_f != float(int(n_runs_f))):
        invalid_out["invalid_reason"] = "Số lần chạy N_runs phải là số nguyên >= 1."
        return invalid_out
    if (not np.isfinite(vcpu_f)) or vcpu_f < 1.0 or (vcpu_f != float(int(vcpu_f))):
        invalid_out["invalid_reason"] = "Số vCPU phải là số nguyên >= 1."
        return invalid_out
    if (not np.isfinite(fixed_val)) or fixed_val < 0.0:
        invalid_out["invalid_reason"] = "Chi phí cố định F phải hữu hạn và >= 0."
        return invalid_out
    if (not np.isfinite(cpu_val)) or cpu_val < 0.0:
        invalid_out["invalid_reason"] = "Đơn giá tính toán phải hữu hạn và >= 0."
        return invalid_out
    if (not np.isfinite(q_val)) or q_val < 0.0 or q_val > 1.0:
        invalid_out["invalid_reason"] = "Tỷ trọng q phải nằm trong đoạn [0, 1]."
        return invalid_out
    if (not np.isfinite(cs_val)) or (not np.isfinite(ch_val)) or cs_val < 0.0 or ch_val < 0.0:
        invalid_out["invalid_reason"] = "Đơn giá biên thiếu hàng c_s và tồn dư c_h phải hữu hạn và >= 0."
        return invalid_out

    unit_saving_denom = q_val * cs_val + (1.0 - q_val) * ch_val
    if (not np.isfinite(unit_saving_denom)) or unit_saving_denom <= 0.0:
        invalid_out["invalid_reason"] = (
            "Mẫu số kịch bản q·c_s + (1 − q)·c_h <= 0; cần đơn giá biên dương tương ứng."
        )
        return invalid_out

    n_runs_int = int(n_runs_f)
    vcpu_int = int(vcpu_f)
    is_per_vcpu = "vcpu" in str(pricing_unit).lower()
    effective_rate = cpu_val * float(vcpu_int) if is_per_vcpu else cpu_val

    delta_fit_sec = max(0.0, lgb_s - base_s)
    per_run_usd = (delta_fit_sec / 3600.0) * effective_rate
    delta_compute_usd = float(n_runs_int) * per_run_usd
    total_cost_usd = fixed_val + delta_compute_usd

    be_units = total_cost_usd / unit_saving_denom
    be_stockout = total_cost_usd / cs_val if cs_val > 0.0 else nan_val
    be_overstock = total_cost_usd / ch_val if ch_val > 0.0 else nan_val
    if 0.0 < q_val < 1.0:
        be_blended = be_units
    elif cs_val > 0.0 and ch_val > 0.0:
        be_blended = total_cost_usd / (0.5 * (cs_val + ch_val))
    else:
        be_blended = nan_val
    cs_ch_ratio = (cs_val / ch_val) if ch_val > 0.0 else nan_val

    scope_mismatch = bool(fixed_val > 0.0 and is_filtered_slice and not fixed_cost_is_slice_specific)
    scope_pct_valid = bool((not scope_mismatch) and np.isfinite(fc_tot) and fc_tot > 0.0)
    be_pct_fc = (100.0 * be_units / fc_tot) if scope_pct_valid else nan_val

    mode_label = (
        "Chế độ chỉ tính bù chi phí tính toán (Compute-only, F = 0)"
        if fixed_val == 0.0
        else "Chế độ tính gộp chi phí triển khai & tính toán (F + C_compute)"
    )

    return {
        "is_valid": True,
        "timing_valid": True,
        "invalid_reason": "",
        "cost_mode_label": mode_label,
        "scope_pct_valid": scope_pct_valid,
        "scope_mismatch": scope_mismatch,
        "n_runs": n_runs_int,
        "vcpu_count": vcpu_int,
        "pricing_unit": str(pricing_unit),
        "effective_unit_price_usd_per_hr": effective_rate,
        "fixed_cost_usd": fixed_val,
        "q": q_val,
        "lgb_fit_sec": lgb_s,
        "base_fit_sec": base_s,
        "delta_fit_sec": delta_fit_sec,
        "delta_compute_per_run_usd": per_run_usd,
        "delta_compute_usd": delta_compute_usd,
        "total_cost_usd": total_cost_usd,
        "breakeven_units": be_units,
        "breakeven_stockout_units": be_stockout,
        "breakeven_waste_units": be_overstock,
        "breakeven_overstock_units": be_overstock,
        "breakeven_blended_units": be_blended,
        "breakeven_pct_forecast": be_pct_fc,
        "cs_ch_ratio": cs_ch_ratio,
    }


def _render_bq01_section(
    filtered: pd.DataFrame,
    col_left: Any = None,
    scope_lbl: str = "Phạm vi: Theo bộ lọc",
    eda_sum: Optional[Dict[str, Any]] = None,
) -> None:
    """F09: Hiển thị phân tích BQ-01 (Ngày nhận lương, Thứ trong tuần & Mùa vụ).

    Args:
        filtered: DataFrame doanh số lịch sử đã lọc.
        col_left: Tham chiếu cột bộ lọc trái của bố cục 2 cột Mode 3.
        scope_lbl: Nhãn phạm vi bộ lọc hiển thị trên badge.
        eda_sum: Metadata tổng hợp từ ``eda_summary.json`` (tự nạp nếu ``None``).
    """
    _ = col_left
    if eda_sum is None:
        eda_sum = (load_analytics_bundle().get("eda_summary") or {})
    scope_badge(scope_lbl)
    st.subheader("BQ-01: Ngày nhận lương — Chuỗi thời gian, Thứ trong tuần & Mùa vụ")

    daily = (
        filtered.groupby("date", observed=True)["sales"]
        .sum()
        .reset_index()
        .sort_values("date")
    )
    daily["is_payday"] = (daily["date"].dt.day == 15) | daily["date"].dt.is_month_end
    daily["dayofweek"] = daily["date"].dt.dayofweek
    pay_sub = daily.loc[daily["is_payday"], "sales"]
    non_sub = daily.loc[~daily["is_payday"], "sales"]
    if len(pay_sub) > 0 and len(non_sub) > 0:
        denom = max(float(non_sub.mean()), 1e-9)
        uplift = 100.0 * (float(pay_sub.mean()) - float(non_sub.mean())) / denom
        _, p_val = stats.mannwhitneyu(pay_sub, non_sub)
        uplift_str = fmt_pct(uplift, 2, signed=True)
        pval_str = f"Mann-Whitney p = {fmt_num(p_val, 4)}"
    else:
        uplift_str = "N/A"
        pval_str = "Thiếu ngày so sánh trong lát cắt"

    bq1_meta = eda_sum.get("bq01") if isinstance(eda_sum, dict) else None
    hac_pct = bq1_meta.get("payday_ols_hac_pct_effect") if bq1_meta else None
    hac_p = bq1_meta.get("payday_ols_hac_p_value") if bq1_meta else None
    dec_up = bq1_meta.get("december_uplift_pct") if bq1_meta else None
    stl_tr = bq1_meta.get("stl_trend_strength") if bq1_meta else None

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_box(
            "Doanh số TB ngày (Lọc)",
            f"{fmt_num(daily['sales'].mean(), 0)} đơn vị",
            f"Trên {fmt_int(len(daily))} ngày bán hàng",
        )
    with k2:
        kpi_box("Chênh lệch Payday (Lọc)", uplift_str, pval_str, tone="navy")
    with k3:
        if hac_pct is not None and hac_p is not None:
            kpi_box(
                "Hồi quy HAC Payday (Toàn cục)",
                fmt_pct(hac_pct, 2, signed=True),
                f"p = {fmt_num(hac_p, 5)} (> 0,05 — chưa có ý nghĩa 5%)",
                tone="alert",
            )
        else:
            kpi_box(
                "Hồi quy HAC Payday (Toàn cục)",
                "N/A (Thiếu artifact)",
                "Chưa nạp eda_summary.json",
                tone="alert",
            )
    with k4:
        if dec_up is not None:
            stl_txt = f"STL Trend = {fmt_num(stl_tr, 4)}" if stl_tr is not None else "STL Trend = N/A"
            kpi_box("Mùa vụ Tháng 12 (Toàn cục)", fmt_pct(dec_up, 2, signed=True), stl_txt, tone="good")
        else:
            kpi_box(
                "Mùa vụ Tháng 12 (Toàn cục)",
                "N/A (Thiếu artifact)",
                "Chưa nạp eda_summary.json",
                tone="alert",
            )

    fig_ts = px.line(
        daily,
        x="date",
        y="sales",
        title="Diễn biến Doanh số Ngày theo Bộ lọc (chú thích Động đất 16/04/2016)",
        color_discrete_sequence=[PALETTE["navy"]],
    )
    fig_ts.add_vline(x="2016-04-16", line_dash="dash", line_color=PALETTE["coral"])
    if len(daily) > 0:
        fig_ts.add_annotation(
            x="2016-04-16",
            y=float(daily["sales"].max()) * 0.9,
            text="Động đất Manabí",
            showarrow=True,
            arrowhead=2,
            font=dict(color=PALETTE["coral"]),
        )
    fig_ts.update_layout(height=320, yaxis_title="Sản lượng (đơn vị)", xaxis_title="Ngày")
    st.plotly_chart(fig_ts, width="stretch")
    if hac_pct is not None and hac_p is not None:
        biz_conclusion(
            f"Hồi quy Newey-West HAC toàn chuỗi ghi nhận hiệu ứng ngày nhận lương "
            f"{fmt_pct(hac_pct, 2, signed=True)} (p = {fmt_num(hac_p, 5)}) chưa đạt ý nghĩa "
            "thống kê 5%; sức mua tăng mạnh vào Thứ 7–Chủ nhật và tháng 12."
        )
    else:
        biz_conclusion(
            f"Trên lát cắt hiện tại, chênh lệch ngày nhận lương đạt {uplift_str} ({pval_str}); "
            "cần nạp eda_summary.json để xem ước lượng Newey-West HAC toàn cục."
        )

    t_dow, t_mon = st.tabs(["Phân rã theo Thứ trong tuần", "Phân rã theo Tháng & Thông số HAC"])
    dow_names = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]
    dow_tbl = daily.groupby("dayofweek")["sales"].agg(["count", "mean", "median"]).reset_index()
    dow_tbl["Thứ"] = dow_tbl["dayofweek"].map(lambda x: dow_names[int(x)])
    with t_dow:
        c_a, c_b = st.columns([1.0, 1.3])
        with c_a:
            st.dataframe(dow_tbl[["Thứ", "count", "mean", "median"]].round(1), width="stretch", hide_index=True)
        with c_b:
            fig_dow = px.bar(
                dow_tbl,
                x="Thứ",
                y="mean",
                color_discrete_sequence=[PALETTE["teal"]],
                title="Doanh số trung bình theo Thứ (đơn vị/ngày)",
            )
            fig_dow.update_layout(height=270, yaxis_title="TB ngày (đơn vị)")
            st.plotly_chart(fig_dow, width="stretch")
    with t_mon:
        mon_df = _read_optional_csv("eda_month.csv")
        if mon_df is not None:
            st.dataframe(mon_df, width="stretch", hide_index=True)
        else:
            st.info("Chưa nạp `eda_month.csv` từ `data/processed/`.")
        with st.popover("ⓘ Chi tiết phương pháp & giả định"):
            st.caption(
                "Mô hình hồi quy Newey-West HAC (maxlags=7) kiểm soát biến giả Thứ trong tuần, Tháng, "
                "xu thế thời gian tuyến tính, Ngày lễ hiệu lực và cửa sổ hậu Động đất 16/04/2016."
            )


def _render_bq02_section(
    filtered: pd.DataFrame,
    col_left: Any = None,
    scope_lbl: str = "Phạm vi: Theo bộ lọc",
    eda_sum: Optional[Dict[str, Any]] = None,
    bundle: Optional[Dict[str, Any]] = None,
) -> None:
    """F09: Hiển thị phân tích BQ-02 (Khuyến mãi và doanh số theo ngành hàng & S1–S3).

    Args:
        filtered: DataFrame doanh số lịch sử đã lọc.
        col_left: Tham chiếu cột bộ lọc trái của bố cục 2 cột Mode 3.
        scope_lbl: Nhãn phạm vi bộ lọc hiển thị trên badge.
        eda_sum: Metadata tổng hợp từ ``eda_summary.json``.
        bundle: Gói artifact phân tích (tự nạp nếu ``None``).
    """
    _ = col_left
    if bundle is None and eda_sum is None:
        bundle = load_analytics_bundle()
    if eda_sum is None and isinstance(bundle, dict):
        eda_sum = bundle.get("eda_summary") or {}
    scope_badge(scope_lbl)
    st.subheader("BQ-02: Khuyến mãi và doanh số")

    fam_agg = []
    for fam, grp in filtered.groupby("family", observed=True):
        x = grp["onpromotion"].to_numpy(dtype=np.float64)
        y = grp["sales"].to_numpy(dtype=np.float64)
        sp = stats.spearmanr(x, y)[0] if np.std(x) > 0 and np.std(y) > 0 else 0.0
        lx, ly = np.log1p(x), np.log1p(y)
        elas = float(np.cov(lx, ly, ddof=0)[0, 1] / np.var(lx)) if np.var(lx) > 1e-12 else 0.0
        fam_agg.append({
            "Ngành hàng": str(fam),
            "TB Doanh số (đơn vị)": round(float(y.mean()), 2),
            "TB SKU Promo": round(float(x.mean()), 2),
            "Spearman ρ": round(float(0.0 if np.isnan(sp) else sp), 4),
            "Hệ số co giãn log(1+x)": round(elas, 4),
        })
    fam_df = pd.DataFrame(fam_agg).sort_values("Hệ số co giãn log(1+x)", ascending=False)

    bq2_meta = eda_sum.get("bq02") if isinstance(eda_sum, dict) else None
    pooled_b = bq2_meta.get("pooled_promo_beta_log_log") if bq2_meta else None
    fe_b = bq2_meta.get("fe_promo_beta_log_log") if bq2_meta else None
    fe_lo = bq2_meta.get("fe_promo_ci95_low") if bq2_meta else None
    fe_hi = bq2_meta.get("fe_promo_ci95_high") if bq2_meta else None

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        top_f = fam_df.iloc[0] if len(fam_df) > 0 else None
        top_sub = (
            f"Co giãn = {fmt_num(top_f['Hệ số co giãn log(1+x)'], 3)} | "
            f"ρ = {fmt_num(top_f['Spearman ρ'], 3)}"
            if top_f is not None
            else ""
        )
        kpi_box(
            "Ngành độ nhạy cao nhất (Lọc)",
            str(top_f["Ngành hàng"]) if top_f is not None else "N/A",
            top_sub,
            tone="good",
        )
    with k2:
        promo_share = 100.0 * float((filtered["onpromotion"] > 0).mean()) if len(filtered) > 0 else float("nan")
        kpi_box(
            "Tỷ lệ bản ghi có KM (Lọc)",
            fmt_pct(promo_share, 2),
            f"Trên {fmt_int(len(filtered))} dòng đã lọc",
        )
    with k3:
        if pooled_b is not None:
            kpi_box(
                "Pooled OLS (Toàn cục S2)",
                f"β = {fmt_num(pooled_b, 4)}",
                "Chưa kiểm soát cố định cửa hàng–ngành hàng",
                tone="alert",
            )
        else:
            kpi_box(
                "Pooled OLS (Toàn cục S2)",
                "N/A (Thiếu artifact)",
                "Chưa nạp eda_summary.json",
                tone="alert",
            )
    with k4:
        if fe_b is not None and fe_lo is not None and fe_hi is not None:
            kpi_box(
                "Fixed Effects (Toàn cục S2)",
                f"β = {fmt_num(fe_b, 4)}",
                f"CI 95%: [{fmt_num(fe_lo, 4)}; {fmt_num(fe_hi, 4)}] (within store×family)",
                tone="good",
            )
        else:
            kpi_box(
                "Fixed Effects (Toàn cục S2)",
                "N/A (Thiếu artifact)",
                "Chưa nạp eda_summary.json",
                tone="alert",
            )

    fig_el = px.bar(
        fam_df.head(15).sort_values("Hệ số co giãn log(1+x)"),
        x="Hệ số co giãn log(1+x)",
        y="Ngành hàng",
        orientation="h",
        color="Spearman ρ",
        color_continuous_scale="Teal",
        title="Top 15 Ngành hàng theo Liên kết log(1 + onpromotion) ↔ log(1 + sales)",
    )
    fig_el.update_layout(height=360)
    st.plotly_chart(fig_el, width="stretch")
    if pooled_b is not None and fe_b is not None:
        biz_conclusion(
            f"Mức giảm hệ số từ {fmt_num(pooled_b, 4)} (Pooled OLS) xuống {fmt_num(fe_b, 4)} "
            "(Fixed Effects) phản ánh mối liên hệ có điều kiện sau khi kiểm soát hiệu ứng cố định "
            "cửa hàng–ngành hàng và lịch; chưa khẳng định đã khử toàn bộ thiên lệch hay kết luận hiệu quả tài chính."
        )
    else:
        biz_conclusion(
            "Chưa có artifact `eda_summary.json` để đối chiếu Pooled OLS / Fixed Effects toàn cục "
            "(hiển thị N/A); xem phân tích độ nhạy mô tả trên từng ngành hàng ở lát cắt hiện tại."
        )

    t_s, t_fam = st.tabs([
        "Kiểm tra độ nhạy 3 kịch bản S1–S3 (Pooled vs Fixed Effects)",
        "Bảng thống kê 33 ngành hàng",
    ])
    with t_s:
        promo_s = bundle.get("promo_sensitivity") if isinstance(bundle, dict) else None
        if promo_s is not None and len(promo_s) > 0:
            st.dataframe(promo_s, width="stretch", hide_index=True)
            n_map = {str(r["scenario"]): int(r["n"]) for _, r in promo_s.drop_duplicates("scenario").iterrows()}
            with st.popover("ⓘ Chi tiết phương pháp & giả định"):
                st.caption(
                    f"S1: Toàn mẫu ({fmt_int(n_map.get('S1'))}) | "
                    f"S2: Nhãn doanh số thực ({fmt_int(n_map.get('S2'))}) | "
                    f"S3: Nhãn thực & Khuyến mãi gốc không nội suy ({fmt_int(n_map.get('S3'))}). "
                    "Sai số chuẩn gom cụm theo store_nbr; thiếu COGS gốc nên chỉ đo phản ứng sản lượng."
                )
        else:
            st.info("Chưa nạp `promo_sensitivity.csv` (N/A trong chế độ Standalone).")
    with t_fam:
        st.dataframe(fam_df, width="stretch", height=270, hide_index=True)


def _render_bq03_section(
    filtered: pd.DataFrame,
    oil_df: pd.DataFrame,
    col_left: Any = None,
    scope_lbl: str = "Phạm vi: Theo bộ lọc",
    eda_sum: Optional[Dict[str, Any]] = None,
    bundle: Optional[Dict[str, Any]] = None,
) -> None:
    """F04 + F09: Hiển thị phân tích BQ-03 (Giá dầu WTI, ngày lễ & Động đất Manabí).

    Args:
        filtered: DataFrame doanh số lịch sử đã lọc.
        oil_df: DataFrame chuỗi giá dầu WTI làm sạch.
        col_left: Tham chiếu cột bộ lọc trái của bố cục 2 cột Mode 3.
        scope_lbl: Nhãn phạm vi bộ lọc hiển thị trên badge.
        eda_sum: Metadata tổng hợp từ ``eda_summary.json``.
        bundle: Gói artifact phân tích (tự nạp nếu ``None``).
    """
    _ = col_left
    if bundle is None and eda_sum is None:
        bundle = load_analytics_bundle()
    if eda_sum is None and isinstance(bundle, dict):
        eda_sum = bundle.get("eda_summary") or {}
    scope_badge(scope_lbl)
    st.subheader("BQ-03: Giá dầu và sự kiện")

    oil_stats = compute_bq03_oil_stats(filtered, oil_df)
    daily = oil_stats["daily"]
    merged_oil = oil_stats["merged_oil"]
    diff_m = oil_stats["diff_m"]
    n_obs = oil_stats["n_obs"]
    rho_lvl = oil_stats["rho_level"]
    rho_diff = oil_stats["rho_diff"]
    p_diff = oil_stats["p_diff"]

    bq3_meta = eda_sum.get("bq03") if isinstance(eda_sum, dict) else None
    oil_lvl_g = bq3_meta.get("oil_level_spearman") if bq3_meta else None
    oil_diff_p_g = bq3_meta.get("oil_diff_spearman_p") if bq3_meta else None
    eq_pk_up = bq3_meta.get("eq_peak_uplift_pct") if bq3_meta else None
    eq_w1_up = bq3_meta.get("eq_post_w1_uplift_pct") if bq3_meta else None
    adf_lvl_p = bq3_meta.get("adf_oil_level_p") if bq3_meta else None
    adf_diff_p = bq3_meta.get("adf_oil_diff_p") if bq3_meta else None

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        g_lvl_txt = (
            f"Toàn cục: {fmt_num(oil_lvl_g, 4)} (tương quan giả mạo)"
            if oil_lvl_g is not None
            else "Toàn cục: N/A (Thiếu artifact)"
        )
        kpi_box("Tương quan Dầu mức gốc (Lọc)", f"ρ = {fmt_num(rho_lvl, 4)}", g_lvl_txt, tone="alert")
    with k2:
        g_dp_txt = (
            f"n = {fmt_int(n_obs)} | p = {fmt_num(p_diff, 4)} (Toàn cục p = {fmt_num(oil_diff_p_g, 4)})"
            if oil_diff_p_g is not None
            else f"n = {fmt_int(n_obs)} | p = {fmt_num(p_diff, 4)} (Toàn cục: N/A)"
        )
        kpi_box("Tương quan tỷ lệ thay đổi pct_change", f"ρ = {fmt_num(rho_diff, 4)}", g_dp_txt, tone="good")
    with k3:
        if eq_pk_up is not None and eq_w1_up is not None:
            kpi_box(
                "Đỉnh Động đất 18/04/2016",
                fmt_pct(eq_pk_up, 2, signed=True),
                f"Tuần đầu 16–22/04: {fmt_pct(eq_w1_up, 2, signed=True)}",
                tone="alert",
            )
        else:
            kpi_box(
                "Đỉnh Động đất 18/04/2016",
                "N/A (Thiếu artifact)",
                "Chưa nạp eda_summary.json",
                tone="alert",
            )
    with k4:
        if adf_lvl_p is not None and adf_diff_p is not None:
            kpi_box(
                "Kiểm định tính dừng ADF (Dầu)",
                f"Gốc p = {fmt_num(adf_lvl_p, 4)}",
                f"Tỷ lệ thay đổi (pct_change): p = {fmt_num(adf_diff_p, 4)}",
                tone="good",
            )
        else:
            kpi_box(
                "Kiểm định tính dừng ADF (Dầu)",
                "N/A (Thiếu artifact)",
                "Chưa nạp eda_summary.json",
                tone="alert",
            )

    fig_o = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Mức gốc giá dầu vs doanh số (ρ = {fmt_num(rho_lvl, 4)})",
            f"Tỷ lệ thay đổi pct_change (n = {fmt_int(n_obs)}, ρ = {fmt_num(rho_diff, 4)}, p = {fmt_num(p_diff, 4)})",
        ),
    )
    fig_o.add_trace(
        go.Scatter(
            x=merged_oil["dcoilwtico"],
            y=merged_oil["sales"],
            mode="markers",
            marker=dict(color=PALETTE["coral"], opacity=0.45, size=5),
            name="Mức gốc",
        ),
        row=1,
        col=1,
    )
    fig_o.add_trace(
        go.Scatter(
            x=diff_m["oil_pct"] * 100,
            y=diff_m["sales_pct"] * 100,
            mode="markers",
            marker=dict(color=PALETTE["teal"], opacity=0.45, size=5),
            name="Tỷ lệ thay đổi (%)",
        ),
        row=1,
        col=2,
    )
    fig_o.update_layout(
        height=320,
        showlegend=False,
        title_text="Đối chiếu Mức gốc vs Tỷ lệ thay đổi hàng ngày (pct_change) Giá dầu WTI",
    )
    fig_o.update_xaxes(title_text="Giá dầu WTI (USD/thùng)", row=1, col=1)
    fig_o.update_xaxes(title_text="Tỷ lệ thay đổi giá dầu hàng ngày pct_change (%)", row=1, col=2)
    st.plotly_chart(fig_o, width="stretch")
    biz_conclusion(format_bq03_oil_conclusion(n_obs, rho_lvl, rho_diff, p_diff))

    t_hol, t_eq = st.tabs([
        "Tách bạch Ngày lễ, Sự kiện (Event) & Làm bù (Work Day)",
        "Event Study Động đất Manabí (16/04/2016)",
    ])
    with t_hol:
        hol_imp = bundle.get("eda_holiday_impact") if isinstance(bundle, dict) else None
        if hol_imp is not None and len(hol_imp) > 0:
            st.dataframe(hol_imp, width="stretch", hide_index=True)
            with st.popover("ⓘ Chi tiết phương pháp & giả định"):
                st.caption(
                    "Tác động của từng nhóm ngày lễ (National/Regional/Local Holiday), sự kiện (Event) "
                    "và ngày làm bù (Work Day) được tách riêng hoàn toàn khỏi biến gộp."
                )
        else:
            st.info("Chưa nạp `eda_holiday_impact.csv` (N/A trong chế độ Standalone).")
    with t_eq:
        eq_sub = daily[(daily["date"] >= "2016-03-17") & (daily["date"] <= "2016-05-16")]
        if len(eq_sub) > 5:
            fig_eq = px.line(
                eq_sub,
                x="date",
                y="sales",
                markers=True,
                title="Biến động doanh số ±30 ngày quanh Động đất Manabí (16/04/2016)",
                color_discrete_sequence=[PALETTE["navy"]],
            )
            fig_eq.add_vline(x="2016-04-16", line_dash="solid", line_color=PALETTE["coral"])
            fig_eq.update_layout(height=270, yaxis_title="Sản lượng (đơn vị)")
            st.plotly_chart(fig_eq, width="stretch")
        eq_fam = _read_optional_csv("eda_earthquake_family.csv")
        if eq_fam is not None:
            st.dataframe(eq_fam.head(10), width="stretch", hide_index=True)


def _render_bq04_and_rop_section(
    bundle: Dict[str, Any],
    stores_df: pd.DataFrame,
    sel_types: Sequence[Any],
    sel_stores: Sequence[Any],
    sel_families: Sequence[Any],
    col_left: Any = None,
    sel_fc_dates: Optional[Tuple[dt.date, dt.date]] = None,
) -> None:
    """F09: Hiển thị BQ-04 (Dự báo nhu cầu, Tầng 2 kiểm chứng & mô phỏng ROP).

    Args:
        bundle: Gói artifact phân tích và dự báo từ Pipeline hoặc Standalone.
        stores_df: Bảng metadata cửa hàng ``stores``.
        sel_types: Danh sách loại hình cửa hàng đang chọn.
        sel_stores: Danh sách mã cửa hàng đang chọn (rỗng = tất cả).
        sel_families: Danh sách ngành hàng đang chọn (rỗng = tất cả).
        col_left: Tham chiếu cột bộ lọc trái của bố cục 2 cột Mode 3.
        sel_fc_dates: Cặp ngày ``(start, end)`` dự báo Test (tự lấy từ session nếu ``None``).
    """
    _ = col_left
    if sel_fc_dates is None:
        sel_fc_dates = st.session_state.get("m3_fc_dates", (dt.date(2017, 8, 16), dt.date(2017, 8, 31)))

    comp_df = bundle["model_comparison"]
    fi_df = bundle["feature_importance"]
    val_df = bundle["val_predictions"]
    pred_df = bundle["test_predictions"]
    is_standalone = bool(bundle.get("is_standalone", False))

    n_fc_days = max(1, (sel_fc_dates[1] - sel_fc_dates[0]).days + 1)

    # Lọc riêng phần Test theo sel_fc_dates (D13 - tách hoàn toàn khỏi lịch sử)
    if pred_df is not None and len(pred_df) > 0:
        pred_tmp = pred_df.copy()
        pred_tmp["date"] = pd.to_datetime(pred_tmp["date"])
        p_sub, _ = safe_dashboard_merge(
            pred_tmp,
            stores_df[["store_nbr", "type"]],
            on="store_nbr",
            how="left",
            validate="many_to_one",
            name="pred_stores",
        )
        p_sub = p_sub[
            (p_sub["date"] >= pd.Timestamp(sel_fc_dates[0]))
            & (p_sub["date"] <= pd.Timestamp(sel_fc_dates[1]))
            & (p_sub["type"].isin(sel_types))
        ]
        if sel_stores:
            p_sub = p_sub[p_sub["store_nbr"].isin(sel_stores)]
        if sel_families:
            p_sub = p_sub[p_sub["family"].isin(sel_families)]
    else:
        pred_tmp = pd.DataFrame(columns=["id", "date", "store_nbr", "family", "sales"])
        p_sub = pred_tmp.copy()

    v_sub = pd.DataFrame()
    rel_cov = float("nan")
    if val_df is not None and len(val_df) > 0:
        v_sub, _ = safe_dashboard_merge(
            val_df,
            stores_df[["store_nbr", "type"]],
            on="store_nbr",
            how="left",
            validate="many_to_one",
            name="val_stores",
        )
        v_sub = v_sub[v_sub["type"].isin(sel_types)]
        if sel_stores:
            v_sub = v_sub[v_sub["store_nbr"].isin(sel_stores)]
        if sel_families:
            v_sub = v_sub[v_sub["family"].isin(sel_families)]
        if len(v_sub) > 0 and "is_reliable_target" in v_sub.columns:
            rel_cov = 100.0 * float(v_sub["is_reliable_target"].mean())

    mode_badge_txt = (
        "Chế độ Minh họa Độc lập (CSV) | Standalone (Demo HGB — CV: N/A)"
        if is_standalone
        else "Chính thức (LightGBM từ Pipeline)"
    )
    fc_range_str = f"{sel_fc_dates[0].strftime('%d/%m/%Y')} → {sel_fc_dates[1].strftime('%d/%m/%Y')}"
    scope_badge(f"Phạm vi: Dự báo Test {fc_range_str} ({n_fc_days} ngày) | {mode_badge_txt}")
    st.subheader(f"BQ-04: Dự báo nhu cầu {n_fc_days} ngày ({fc_range_str})")

    if is_standalone:
        st.info(
            "Chế độ Minh họa Độc lập (CSV) — Standalone (Demo HGB — CV: N/A): "
            "Đang chạy dự phòng HistGradientBoosting trực tiếp từ CSV thô do thiếu artifact Pipeline."
        )

    best = comp_df.iloc[0] if comp_df is not None and len(comp_df) > 0 else {}
    cv_raw = best.get("CV_RMSLE_mean", "N/A")
    try:
        cv_str = fmt_num(float(cv_raw), 5) if pd.notna(cv_raw) else "N/A"
    except (TypeError, ValueError):
        cv_str = str(cv_raw)

    hold_rmsle = best.get("Holdout_RMSLE", np.nan)
    hold_wmae = best.get("Holdout_WMAE", np.nan)
    cov_pct = best.get("Holdout_coverage_pct", np.nan)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        if is_standalone:
            kpi_box(
                "Chế độ Mô hình",
                "Chế độ Minh họa Độc lập (CSV) — Standalone (Demo HGB — CV: N/A)",
                f"Holdout RMSLE = {fmt_num(hold_rmsle, 5)}",
                tone="navy",
            )
        else:
            kpi_box(
                "Chế độ Mô hình",
                "Chính thức (LightGBM từ Pipeline)",
                f"CV RMSLE = {cv_str} | Holdout RMSLE = {fmt_num(hold_rmsle, 5)}",
                tone="good",
            )
    with k2:
        kpi_box(
            "Sai số đơn vị Holdout (WMAE)",
            fmt_num(hold_wmae, 2) if pd.notna(hold_wmae) else "N/A",
            f"Độ phủ nhãn thực: {fmt_pct(cov_pct, 2)}",
            tone="navy",
        )
    with k3:
        if len(p_sub) == 0:
            kpi_box("Tổng dự báo Test (Lọc)", "N/A", "0 bản ghi khớp bộ lọc", tone="alert")
        else:
            kpi_box(
                "Tổng dự báo Test (Lọc)",
                f"{fmt_num(p_sub['sales'].sum(), 0)} đơn vị",
                f"{fmt_int(len(p_sub))} dòng | {n_fc_days} ngày",
                tone="good",
            )
    with k4:
        csv_bytes = (
            p_sub[["id", "date", "store_nbr", "family", "sales"]]
            .to_csv(index=False)
            .encode("utf-8-sig")
        )
        st.download_button(
            label="⬇️ Tải xuống Dự báo Test (.CSV)",
            data=csv_bytes,
            file_name="predictions_test_filtered.csv",
            mime="text/csv",
            width="stretch",
            disabled=(len(p_sub) == 0),
        )

    if len(p_sub) == 0 or (val_df is not None and len(v_sub) == 0):
        st.warning(
            "Bộ lọc hiện tại trả về lát cắt rỗng (`0` dòng) — vui lòng chọn lại Loại cửa hàng, "
            "Cửa hàng hoặc Ngành hàng (giá trị mặc định `N/A`)."
        )
    elif val_df is not None and "is_reliable_target" in v_sub.columns and rel_cov == 0.0:
        st.warning(
            "Lát cắt Holdout được chọn có độ phủ nhãn thực `coverage = 0,0%` (`n_reliable = 0`); "
            "mọi chỉ số đánh giá chính trên nhãn thực tương ứng là `N/A`."
        )

    c_l, c_r = st.columns(2)
    with c_l:
        if fi_df is not None and len(fi_df) > 0:
            fi_title_mdl = (
                str(fi_df["model_name"].iloc[0])
                if "model_name" in fi_df.columns
                else str(best.get("model", "ML Model"))
            )
            if "perm_share_pos_pct" in fi_df.columns:
                fi_x_col = "perm_share_pos_pct"
            elif "perm_importance_pct" in fi_df.columns:
                fi_x_col = "perm_importance_pct"
            else:
                fi_x_col = "importance_gain_pct"
            fi_x_label = (
                "Tỷ trọng permutation importance dương (%)"
                if fi_x_col in ("perm_share_pos_pct", "perm_importance_pct")
                else "Đóng góp Gain (%)"
            )
            fig_fi = px.bar(
                fi_df.head(12).sort_values(fi_x_col),
                x=fi_x_col,
                y="feature",
                orientation="h",
                labels={fi_x_col: fi_x_label, "feature": "Đặc trưng"},
                title=f"Top 12 Đặc trưng Out-of-sample ({fi_title_mdl})",
                color_discrete_sequence=[PALETTE["teal"]],
            )
            fig_fi.update_layout(height=340)
            st.plotly_chart(fig_fi, width="stretch")
    with c_r:
        if len(p_sub) == 0 and len(v_sub) == 0:
            st.info("Chưa có dữ liệu chuỗi để vẽ đường dự báo (N/A).")
        else:
            fig_fc = go.Figure()
            if val_df is not None and len(v_sub) > 0:
                v_d = v_sub.groupby("date", observed=True)[["sales", "pred_best"]].sum().reset_index()
                fig_fc.add_trace(
                    go.Scatter(
                        x=v_d["date"],
                        y=v_d["sales"],
                        name="Doanh số làm sạch (Holdout)",
                        line=dict(color=PALETTE["navy"], width=2),
                    )
                )
                fig_fc.add_trace(
                    go.Scatter(
                        x=v_d["date"],
                        y=v_d["pred_best"],
                        name="Dự báo Holdout",
                        line=dict(color=PALETTE["teal"], dash="dash"),
                    )
                )
            if len(p_sub) > 0:
                p_daily = p_sub.groupby("date", observed=True)["sales"].sum().reset_index()
                fig_fc.add_trace(
                    go.Scatter(
                        x=p_daily["date"],
                        y=p_daily["sales"],
                        name="Dự báo Test",
                        line=dict(color=PALETTE["coral"], width=2.4),
                        mode="lines+markers",
                    )
                )
            fig_fc.update_layout(
                title="Đường Dự báo Chuỗi Thời gian (Holdout → Test)",
                height=340,
                yaxis_title="Sản lượng (đơn vị)",
            )
            st.plotly_chart(fig_fc, width="stretch")

    biz_conclusion(
        "Các biến trễ trung bình trượt dịch 16 ngày (7/14/30 ngày) và thông tin khuyến mãi chiếm tỷ trọng "
        "permutation importance dương chủ đạo ngoài mẫu, giúp dự báo Test bám sát chu kỳ cuối tuần."
    )

    # TẦNG 2: BẰNG CHỨNG MÔ HÌNH ĐẦY ĐỦ (D12)
    with st.expander(
        "Bảng đối sánh 6 mô hình, Ablation Study 15 dòng, Bias & Kiểm tra Origin",
        expanded=False,
    ):
        t_m, t_ab, t_eb, t_org = st.tabs([
            "Xếp hạng 6 mô hình",
            "Ablation Study (15 dòng theo Fold)",
            "Phân rã Sai số & Bias",
            "Kiểm tra Origin (8 nhóm đặc trưng)",
        ])
        with t_m:
            if comp_df is not None:
                st.dataframe(comp_df, width="stretch", hide_index=True)
        with t_ab:
            ab_sum = bundle.get("ablation_study")
            ab_folds = bundle.get("ablation_fold_metrics")
            if ab_sum is not None:
                st.markdown("**Tổng hợp trung bình 3-Fold CV (5 cấu hình):**")
                st.dataframe(ab_sum, width="stretch", hide_index=True)
            if ab_folds is not None:
                st.markdown("**Chi tiết từng Fold (`ablation_fold_metrics.csv`, 15 dòng):**")
                st.dataframe(ab_folds, width="stretch", hide_index=True)
            if ab_sum is None and ab_folds is None:
                st.info("Chế độ Standalone chưa nạp dữ liệu Ablation Study.")
        with t_eb:
            err_ext_df = bundle.get("error_breakdown_extended")
            if err_ext_df is not None and len(err_ext_df) > 0:
                grp_pick = st.selectbox(
                    "Xem phân rã theo nhóm:",
                    options=["store_nbr", "family", "store_type", "horizon_day"],
                    key="m3_eb_grp",
                )
                sub_eb = err_ext_df[err_ext_df["group_type"] == grp_pick].copy()
                st.dataframe(sub_eb, width="stretch", hide_index=True, height=280)
            else:
                st.info("Chế độ Standalone chưa nạp `error_breakdown_extended.csv`.")
        with t_org:
            org_df = bundle.get("origin_checks")
            if org_df is not None:
                st.dataframe(org_df, width="stretch", hide_index=True)
            else:
                st.info("Chế độ Standalone chưa nạp `origin_checks.csv`.")

    with st.expander("Mô phỏng Điểm đặt hàng lại (ROP) theo Cửa hàng – Ngành hàng (Minh họa)", expanded=True):
        st.latex(r"ROP = \hat{D}_{L} + z \cdot \sigma \cdot \sqrt{L}")
        with st.popover("ⓘ Chi tiết phương pháp & giả định"):
            st.caption(
                "Đây là mô phỏng hỗ trợ quyết định minh họa theo Cửa hàng – Ngành hàng (không phải mức SKU "
                "đơn lẻ). Chú giải tham số: L là thời gian giao hàng (ngày); P là kỳ bao phủ giả định "
                "(ngày, yêu cầu P >= L); vị thế kho = tồn kho hiện có + hàng đang về (giả định đơn hàng "
                "tồn đọng bằng 0 do dữ liệu gốc không có biến tồn kho/chi phí). Điểm đặt hàng lại (ROP) "
                "chỉ là ngưỡng kích hoạt đặt hàng, tách biệt với Lượng đặt hàng minh họa cho kỳ bao phủ P."
            )
        rc1, rc2, rc3, rc4 = st.columns(4)
        default_st = sel_stores[0] if sel_stores else 1
        default_fam = sel_families[0] if sel_families else "GROCERY I"
        with rc1:
            rop_store = st.selectbox(
                "Chọn Cửa hàng:",
                options=list(range(1, 55)),
                index=list(range(1, 55)).index(default_st),
                key="rop_store",
            )
            rop_fam = st.selectbox(
                "Chọn Ngành hàng:",
                options=CANONICAL_FAMILIES,
                index=CANONICAL_FAMILIES.index(default_fam),
                key="rop_fam",
            )
        with rc2:
            cur_stock = st.number_input(
                "Tồn kho hiện tại (đơn vị — nhập tay):",
                min_value=0.0,
                value=250.0,
                step=10.0,
                key="rop_stock",
            )
            in_transit = st.number_input(
                "Hàng đang về (đơn vị — nhập tay):",
                min_value=0.0,
                value=50.0,
                step=10.0,
                key="rop_transit",
            )
        with rc3:
            lead_days = st.slider(
                "Lead Time giao hàng L (ngày — nhập tay):",
                min_value=1,
                max_value=16,
                value=4,
                key="rop_lead",
            )
            z_safety = st.slider(
                "Hệ số an toàn z (nhập tay):",
                min_value=0.0,
                max_value=3.0,
                value=1.65,
                step=0.15,
                key="rop_z",
            )
            lead_i = min(16, max(1, int(lead_days)))
            if ("rop_period" not in st.session_state) or (int(st.session_state["rop_period"]) < lead_i):
                st.session_state["rop_period"] = lead_i
            elif int(st.session_state["rop_period"]) > 16:
                st.session_state["rop_period"] = 16
            if lead_i == 16:
                st.session_state["rop_period"] = 16
                cover_days = 16
                st.info("Kỳ bao phủ giả định (P): 16 ngày (cố định bằng L = 16)")
            else:
                cover_days = int(
                    st.slider(
                        "Kỳ bao phủ giả định P (ngày — nhập tay):",
                        min_value=lead_i,
                        max_value=16,
                        key="rop_period",
                    )
                )
        with rc4:
            grp_fc = pred_tmp[
                (pred_tmp["store_nbr"] == rop_store) & (pred_tmp["family"] == rop_fam)
            ].sort_values("date").copy()
            rop_res = compute_rop_metrics(
                grp_fc,
                val_df,
                rop_store,
                rop_fam,
                lead_days,
                z_safety,
                cover_days,
                cur_stock,
                in_transit,
                is_standalone,
            )
            if not rop_res["rop_valid"]:
                kpi_box(
                    "Điểm đặt hàng lại (ROP)",
                    "N/A",
                    rop_res["status_reason"],
                    tone="alert",
                )
                kpi_box(
                    f"Lượng đặt hàng minh họa (P={cover_days}d)",
                    "N/A",
                    "Không khả dụng khi ROP chưa hợp lệ",
                    tone="alert",
                )
            else:
                sigma_val = rop_res["sigma_val"]
                sigma_source = rop_res["sigma_source"]
                lead_demand = rop_res["lead_demand"]
                safety_stock = rop_res["safety_stock"]
                rop_val = rop_res["rop_val"]
                inv_pos = rop_res["inv_pos"]
                p_eff = rop_res["p_eff"]
                order_qty = rop_res["order_qty"]
                kpi_box(
                    "Điểm đặt hàng lại (ROP)",
                    f"{fmt_num(rop_val, 1)} đơn vị",
                    (
                        f"Nhu cầu {lead_days}d: {fmt_num(lead_demand, 1)} | "
                        f"SS: {fmt_num(safety_stock, 1)} | σ={rop_res['sigma_display']}"
                    ),
                    tone="alert" if inv_pos <= rop_val else "good",
                )
                if rop_res["order_valid"]:
                    kpi_box(
                        f"Lượng đặt hàng minh họa (P={p_eff}d)",
                        (
                            f"{fmt_num(order_qty, 1)} đơn vị"
                            if inv_pos <= rop_val
                            else "0,0 (Chưa chạm ROP)"
                        ),
                        f"Vị thế kho ({fmt_num(inv_pos, 1)}) = Tồn + Đang về vs ROP ({fmt_num(rop_val, 1)})",
                        tone="alert" if inv_pos <= rop_val else "good",
                    )
                else:
                    kpi_box(
                        f"Lượng đặt hàng minh họa (P={cover_days}d)",
                        "N/A",
                        rop_res["status_reason"],
                        tone="alert",
                    )

        if not rop_res["rop_valid"]:
            st.caption(f"Nguồn σ: {rop_res['sigma_source']}.")
            st.warning(f"Không thể tính ROP / Lượng đặt hàng: {rop_res['status_reason']}")
            fc_num = pd.to_numeric(grp_fc["sales"], errors="coerce") if len(grp_fc) > 0 else pd.Series(dtype=float)
            valid_bars = grp_fc.loc[fc_num.notna() & np.isfinite(fc_num) & (fc_num >= 0)] if len(grp_fc) > 0 else grp_fc
            if len(valid_bars) > 0:
                fig_rop = go.Figure()
                fig_rop.add_trace(
                    go.Bar(
                        x=valid_bars["date"],
                        y=pd.to_numeric(valid_bars["sales"], errors="coerce"),
                        name="Dự báo bán/ngày",
                        marker_color=PALETTE["teal"],
                        opacity=0.65,
                    )
                )
                fig_rop.update_layout(
                    title=f"Chuỗi dự báo — Cửa hàng {rop_store} | {rop_fam} (ROP = N/A)",
                    height=300,
                    yaxis_title="Đơn vị sản phẩm",
                )
                st.plotly_chart(fig_rop, width="stretch")
            else:
                st.info("Không có dữ liệu dự báo hợp lệ để vẽ biểu đồ (ROP = N/A).")
        else:
            sigma_txt = f"{fmt_num(sigma_val, 2)} đơn vị/ngày"
            st.caption(f"Nguồn σ: {sigma_source} = {sigma_txt}.")
            if rop_res["cover_warning"]:
                st.warning(rop_res["status_reason"])
            if sigma_val == 0.0:
                st.warning("σ = 0 (Chuỗi phẳng — chưa phản ánh bất định nhu cầu thực tế).")
            grp_fc["cum_demand"] = grp_fc["sales"].cumsum()
            grp_fc["proj_inventory"] = inv_pos - grp_fc["cum_demand"]
            fig_rop = go.Figure()
            fig_rop.add_trace(
                go.Bar(
                    x=grp_fc["date"],
                    y=grp_fc["sales"],
                    name="Dự báo bán/ngày",
                    marker_color=PALETTE["teal"],
                    opacity=0.65,
                )
            )
            fig_rop.add_trace(
                go.Scatter(
                    x=grp_fc["date"],
                    y=grp_fc["proj_inventory"],
                    name="Tồn kho dự kiến",
                    line=dict(color=PALETTE["navy"], width=2.4),
                )
            )
            fig_rop.add_hline(
                y=rop_val,
                line_dash="dash",
                line_color=PALETTE["coral"],
                annotation_text=f"ROP = {fmt_num(rop_val, 1)}",
            )
            fig_rop.add_hline(
                y=safety_stock,
                line_dash="dot",
                line_color=PALETTE["amber"],
                annotation_text=f"Safety Stock = {fmt_num(safety_stock, 1)}",
            )
            fig_rop.update_layout(
                title=f"Mô phỏng Tồn kho & ROP — Cửa hàng {rop_store} | {rop_fam}",
                height=300,
                yaxis_title="Đơn vị sản phẩm",
            )
            st.plotly_chart(fig_rop, width="stretch")

        st.markdown("---")
        st.markdown("#### Mô phỏng điều kiện hòa vốn (Giả định minh họa — Thiếu COGS gốc)")
        ec1, ec2, ec3 = st.columns(3)
        with ec1:
            be_cs = float(
                st.slider(
                    "Biên lợi nhuận mất đi khi thiếu hàng c_s (USD/đơn vị):",
                    min_value=0.00,
                    max_value=5.00,
                    value=0.50,
                    step=0.05,
                    key="rop_cs",
                )
            )
        with ec2:
            be_ch = float(
                st.slider(
                    "Chi phí lưu kho / hư hỏng hàng dư c_h (USD/đơn vị):",
                    min_value=0.00,
                    max_value=2.00,
                    value=0.15,
                    step=0.05,
                    key="rop_ch",
                )
            )
        with ec3:
            be_q = float(
                st.slider(
                    "Tỷ trọng giảm thiếu hàng q (1,0=Stockout | 0,5=50/50 | 0,0=Overstock):",
                    min_value=0.00,
                    max_value=1.00,
                    value=0.50,
                    step=0.10,
                    key="rop_q",
                )
            )
        ec4, ec5, ec6 = st.columns(3)
        with ec4:
            be_pricing_unit = st.selectbox(
                "Đơn vị đơn giá tính toán:",
                options=["USD/vCPU-giờ", "USD/máy-giờ"],
                index=0,
                key="rop_pricing_unit",
            )
            be_cpu = float(
                st.slider(
                    f"Đơn giá ({be_pricing_unit}):",
                    min_value=0.00,
                    max_value=0.50,
                    value=0.05,
                    step=0.01,
                    key="rop_cpu_rate",
                )
            )
        with ec5:
            be_vcpu = int(
                st.number_input(
                    "Số vCPU (áp dụng cho USD/vCPU-giờ):",
                    min_value=1,
                    max_value=64,
                    value=1,
                    step=1,
                    key="rop_vcpu_count",
                )
            )
            be_n_runs = int(
                st.number_input(
                    "Số lần huấn luyện lại (N_runs):",
                    min_value=1,
                    max_value=365,
                    value=1,
                    step=1,
                    key="rop_n_runs",
                )
            )
        with ec6:
            be_fixed = float(
                st.number_input(
                    "Chi phí cố định triển khai F (USD):",
                    min_value=0.0,
                    max_value=50000.0,
                    value=0.0,
                    step=50.0,
                    key="rop_fixed_cost",
                )
            )
            all_types_n = len(stores_df["type"].dropna().unique())
            is_filtered_slice = (
                (len(sel_types) < all_types_n)
                or bool(sel_stores)
                or bool(sel_families)
                or (n_fc_days < 16)
            )
            be_fixed_slice_ok = False
            if be_fixed > 0.0 and is_filtered_slice:
                be_fixed_slice_ok = bool(
                    st.checkbox(
                        "Chi phí F này áp dụng riêng cho lát cắt đang lọc",
                        value=False,
                        key="rop_fixed_slice_ok",
                    )
                )

        lgb_sec, base_sec, has_real_fit_sec = _extract_model_fit_seconds(comp_df)
        fc_units_scope = float(p_sub["sales"].sum()) if len(p_sub) > 0 else float("nan")
        be_res = compute_rop_breakeven_metrics(
            c_s=be_cs,
            c_h=be_ch,
            cpu_rate_usd_per_hr=be_cpu,
            lgb_fit_sec=lgb_sec,
            baseline_fit_sec=base_sec,
            forecast_total_units=fc_units_scope if np.isfinite(fc_units_scope) else None,
            n_runs=be_n_runs,
            fixed_cost_usd=be_fixed,
            has_runtime_artifact=has_real_fit_sec,
            q=be_q,
            vcpu_count=be_vcpu,
            pricing_unit=be_pricing_unit,
            is_filtered_slice=is_filtered_slice,
            fixed_cost_is_slice_specific=be_fixed_slice_ok,
        )

        if be_res["is_valid"]:
            st.info(be_res["cost_mode_label"])

        def _fmt_be_units(val: float) -> str:
            return f"{fmt_num(val, 4)} đơn vị" if np.isfinite(val) else "N/A"

        bk1, bk2, bk3 = st.columns(3)
        if not be_res["is_valid"]:
            reason_txt = str(be_res.get("invalid_reason") or "Tham số hoặc thời gian chạy không khả dụng.")
            with bk1:
                kpi_box(
                    "Tổng chi phí mô phỏng (F + C_compute)",
                    "N/A",
                    reason_txt,
                    tone="alert",
                )
            with bk2:
                kpi_box(
                    "Ngưỡng hòa vốn Q & Kịch bản biên",
                    "N/A",
                    "Không có điểm hòa vốn hợp lệ khi thiếu timing hoặc mẫu số <= 0",
                    tone="alert",
                )
            with bk3:
                kpi_box(
                    "Tỷ trọng dự báo & Tỷ lệ c_s / c_h",
                    "N/A",
                    reason_txt,
                    tone="alert",
                )
        else:
            with bk1:
                kpi_box(
                    "Tổng chi phí mô phỏng (F + C_compute)",
                    f"${fmt_num(be_res['total_cost_usd'], 6)} USD",
                    (
                        f"F = ${fmt_num(be_res['fixed_cost_usd'], 2)} + {be_res['n_runs']}×"
                        f"${fmt_num(be_res['delta_compute_per_run_usd'], 6)} "
                        f"(Δt = {fmt_num(be_res['delta_fit_sec'], 2)}s | "
                        f"${fmt_num(be_res['effective_unit_price_usd_per_hr'], 3)}/giờ)"
                    ),
                    tone="navy",
                )
            with bk2:
                kpi_box(
                    f"Ngưỡng hòa vốn Q (q = {fmt_num(be_res['q'], 2)})",
                    _fmt_be_units(be_res["breakeven_units"]),
                    (
                        f"q=1 (Stockout): {_fmt_be_units(be_res['breakeven_stockout_units'])} | "
                        f"q=0 (Overstock): {_fmt_be_units(be_res['breakeven_overstock_units'])}"
                    ),
                    tone="good",
                )
            with bk3:
                if be_res["scope_mismatch"]:
                    pct_txt = "N/A (Lệch phạm vi lát cắt)"
                elif np.isfinite(be_res["breakeven_pct_forecast"]):
                    pct_txt = f"{fmt_num(be_res['breakeven_pct_forecast'], 6)}% dự báo"
                else:
                    pct_txt = "N/A (Dự báo <= 0)"
                ratio_txt = (
                    f"{fmt_num(be_res['cs_ch_ratio'], 2)}×"
                    if np.isfinite(be_res["cs_ch_ratio"])
                    else "N/A"
                )
                kpi_box(
                    "Tỷ trọng dự báo & Tỷ lệ c_s / c_h",
                    pct_txt,
                    (
                        f"Tỷ lệ c_s / c_h: {ratio_txt} | "
                        f"Kịch bản 50/50: {_fmt_be_units(be_res['breakeven_blended_units'])}"
                    ),
                    tone="navy",
                )
        with st.popover("ⓘ Chi tiết phương pháp & giả định"):
            st.caption(
                "Kịch bản mô phỏng dựa trên tham số chi phí nhập tay, không phải ROI đo lường thực tế từ "
                "sổ sách kế toán. Phương trình: C = F + C_compute với "
                "C_compute = N_runs × (max(0, t_LGB − t_Base) / 3600) × đơn giá quy đổi theo giờ; "
                "Q = C / [q·c_s + (1 − q)·c_h]. Khi F > 0 và đang lọc lát cắt con mà chưa đánh dấu "
                "F riêng cho lát cắt, tỷ lệ % trả về N/A để tránh chia nhầm chi phí toàn hệ thống."
            )
        if be_res["is_valid"]:
            biz_conclusion(
                f"{be_res['cost_mode_label']} — Với {be_res['n_runs']} lần chạy "
                f"(Δt = {fmt_num(be_res['delta_fit_sec'], 2)}s/lần) và F = ${fmt_num(be_res['fixed_cost_usd'], 2)}, "
                f"tổng chi phí C = ${fmt_num(be_res['total_cost_usd'], 6)} USD; "
                f"Q(q={fmt_num(be_res['q'], 2)}) = {_fmt_be_units(be_res['breakeven_units'])}, "
                f"Q_stockout = {_fmt_be_units(be_res['breakeven_stockout_units'])}, "
                f"Q_overstock = {_fmt_be_units(be_res['breakeven_overstock_units'])}."
            )
        else:
            biz_conclusion(f"Không tính điểm hòa vốn: {be_res['invalid_reason']}")


def render_mode_3_analytics() -> None:
    """Chế độ 3: BQ-01..BQ-04 với 2 bộ lọc ngày độc lập, bằng chứng thống kê và Tầng 2 chi tiết."""
    bundle = load_analytics_bundle()
    train_df = bundle["train"]
    stores_df = bundle["stores"]
    oil_df = bundle["oil"]
    eda_sum = bundle.get("eda_summary") or {}

    col_left, col_right = st.columns([1.0, 2.25], gap="large")

    with col_left:
        st.subheader("Bộ lọc / Chọn trường dữ liệu")
        bq_choice = st.radio(
            "Chọn nội dung phân tích:",
            options=BQ_OPTIONS,
            key="m3_bq",
        )
        st.markdown("---")
        sel_types = st.multiselect(
            "Loại hình siêu thị (Type):",
            options=sorted(stores_df["type"].dropna().unique()),
            default=sorted(stores_df["type"].dropna().unique()),
            key="m3_type",
        )
        avail_stores = sorted(stores_df.loc[stores_df["type"].isin(sel_types), "store_nbr"].unique())
        sel_stores = st.multiselect(
            "Cửa hàng (để trống = tất cả theo Type):",
            options=avail_stores,
            default=[],
            key="m3_store",
        )
        sel_families = st.multiselect(
            "Ngành hàng (để trống = tất cả):",
            options=CANONICAL_FAMILIES,
            default=[],
            key="m3_fam",
        )

        # D13: Hai bộ lọc ngày ĐỘC LẬP cho Lịch sử (BQ-01..03) và Dự báo Test (BQ-04)
        hist_min = dt.date(2013, 1, 1)
        hist_max = dt.date(2017, 8, 15)
        sel_hist_dates = st.slider(
            "Khoảng ngày lịch sử (BQ-01 → BQ-03):",
            min_value=hist_min,
            max_value=hist_max,
            value=(hist_min, hist_max),
            key="m3_hist_dates",
        )
        fc_min = dt.date(2017, 8, 16)
        fc_max = dt.date(2017, 8, 31)
        sel_fc_dates = st.slider(
            "Khoảng ngày dự báo Test (BQ-04):",
            min_value=fc_min,
            max_value=fc_max,
            value=(fc_min, fc_max),
            key="m3_fc_dates",
        )

    # Bộ lọc lịch sử CHỈ tính khi không phải BQ-04 (tránh lọc 3 triệu dòng thừa) (D13)
    is_full_hist = (
        len(sel_types) == len(stores_df["type"].dropna().unique())
        and not sel_stores
        and not sel_families
        and sel_hist_dates == (hist_min, hist_max)
    )
    if is_full_hist:
        scope_lbl = "Phạm vi: Toàn hệ thống (Lịch sử 2013–2017)"
    else:
        n_st_lbl = len(sel_stores) if sel_stores else "All"
        scope_lbl = (
            f"Phạm vi: Theo bộ lọc ({len(sel_types)} Type | {n_st_lbl} CH | "
            f"{sel_hist_dates[0]} → {sel_hist_dates[1]})"
        )

    if bq_choice.startswith("BQ-04"):
        filtered = train_df.iloc[0:0]
    else:
        mask_hist = (
            (train_df["date"] >= pd.Timestamp(sel_hist_dates[0]))
            & (train_df["date"] <= pd.Timestamp(sel_hist_dates[1]))
            & train_df["type"].isin(sel_types)
        )
        if sel_stores:
            mask_hist &= train_df["store_nbr"].isin(sel_stores)
        if sel_families:
            mask_hist &= train_df["family"].isin(sel_families)
        filtered = train_df.loc[mask_hist]

    with col_right:
        if len(filtered) == 0 and not bq_choice.startswith("BQ-04"):
            scope_badge(scope_lbl)
            st.warning(
                "Không có bản ghi phù hợp với bộ lọc hiện tại (0 dòng). "
                "Vui lòng chọn lại Loại cửa hàng hoặc khoảng ngày."
            )
            return

        if bq_choice.startswith("BQ-01"):
            _render_bq01_section(filtered, col_left, scope_lbl=scope_lbl, eda_sum=eda_sum)
        elif bq_choice.startswith("BQ-02"):
            _render_bq02_section(
                filtered, col_left, scope_lbl=scope_lbl, eda_sum=eda_sum, bundle=bundle
            )
        elif bq_choice.startswith("BQ-03"):
            _render_bq03_section(
                filtered, oil_df, col_left, scope_lbl=scope_lbl, eda_sum=eda_sum, bundle=bundle
            )
        else:
            _render_bq04_and_rop_section(
                bundle,
                stores_df,
                sel_types,
                sel_stores,
                sel_families,
                col_left,
                sel_fc_dates=sel_fc_dates,
            )


# ==============================================================================
# 8. ĐIỂM VÀO CHÍNH (D01)
# ==============================================================================
def main() -> None:
    """Điểm vào chính khởi dựng Dashboard tương tác Streamlit."""
    st.set_page_config(
        page_title="Corporación Favorita | Phân tích và Dự báo Bán lẻ",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()

    st.markdown(
        """
        <div class="main-header">
            <h2>Corporación Favorita | Phân tích và Dự báo Bán lẻ</h2>
            <p>
                Đồ án PRJ-07 — Nhóm 23 (Trần Quang Kiên & Nguyễn Kiêm Khánh) |
                GVHD: ThS. Trần Mạnh Tường — Khoa Khoa học Dữ liệu, UFM
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Chọn báo cáo:",
        options=MODE_OPTIONS,
        horizontal=True,
        key="nav_mode",
    )
    st.divider()

    if mode == MODE_OPTIONS[0]:
        render_mode_1_audit()
    elif mode == MODE_OPTIONS[1]:
        render_mode_2_cleaning()
    else:
        render_mode_3_analytics()


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if st.runtime.exists() or get_script_run_ctx() is not None:
        main()
    else:
        from streamlit.web import cli as stcli
        sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), "--server.headless=false"]
        sys.exit(stcli.main())
