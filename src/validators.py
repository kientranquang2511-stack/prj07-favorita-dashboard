"""Kiểm tra tính toàn vẹn dữ liệu đầu vào rỗng, khóa lưới, safe_merge và cờ ngày lễ."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import (
    CANONICAL_FAMILIES,
    CANONICAL_LOCALE_NAMES,
    CITY_TO_STATE,
    COMMA_DECIMAL_REGEX,
    GRID_STRIDE,
    HOLIDAY_LOCALE_MAP,
    HOLIDAY_TYPE_MAP,
    MISSING_TOKENS,
    SLASH_DATE_REGEX,
    STATE_TO_PRIMARY_CITY,
    TEST_ID_OFFSET,
    UNIT_NOISE_REGEX,
)

logger = logging.getLogger(__name__)

ACTUAL_HOLIDAY_TYPES = frozenset({"Holiday", "Transfer", "Additional", "Bridge"})
EVENT_TYPES = frozenset({"Event"})
WORK_DAY_TYPES = frozenset({"Work Day"})

TRUNCATED_VALUES = frozenset({
    "NATION",
    "REGION",
    "ADDITION",
    "SCHOOL AND OFFICE SUPPLI",
    "PLAYERS AND ELECTRONI",
})
VALID_STORE_TYPES = frozenset({"A", "B", "C", "D", "E"})
VALID_HOLIDAY_TYPES = frozenset({"Holiday", "Additional", "Event", "Transfer", "Bridge", "Work Day"})
TEXT_SCHEMA_COLS = frozenset({"type", "locale", "locale_name", "description", "city", "state", "family", "transferred"})
MEASUREMENT_SENTINEL_COLS = frozenset({
    "sales",
    "sales_clean",
    "onpromotion",
    "dcoilwtico",
    "transactions",
    "cluster",
    "transferred",
})
MEASUREMENT_SUSPECT_BOUNDS: Dict[str, float] = {
    "dcoilwtico": 200.0,
    "transactions": 10_000.0,
    "sales": 25_000.0,
    "sales_clean": 25_000.0,
    "onpromotion": 500.0,
    "cluster": 20.0,
}
ID_MIN_BOUND = 0
ID_MAX_BOUND = 3_029_399
TABLE_ID_BOUNDS: Dict[str, Tuple[int, int]] = {
    "train": (0, 3_000_887),
    "test": (3_000_888, 3_029_399),
    "submission": (3_000_888, 3_029_399),
}
VALID_DATE_MIN = pd.Timestamp("2012-01-01")
VALID_DATE_MAX = pd.Timestamp("2018-12-31")
TABLE_DATE_BOUNDS: Dict[str, Tuple[pd.Timestamp, pd.Timestamp]] = {
    "train": (pd.Timestamp("2013-01-01"), pd.Timestamp("2017-08-15")),
    "test": (pd.Timestamp("2017-08-16"), pd.Timestamp("2017-08-31")),
    "oil": (pd.Timestamp("2013-01-01"), pd.Timestamp("2017-08-31")),
    "transactions": (pd.Timestamp("2013-01-01"), pd.Timestamp("2017-08-15")),
    "holidays": (pd.Timestamp("2012-01-01"), pd.Timestamp("2017-12-31")),
}
VALID_HOLIDAY_LOCALES = frozenset({"National", "Regional", "Local"})
VALID_STORE_CITIES = frozenset(CITY_TO_STATE.keys())
VALID_STORE_STATES = frozenset(STATE_TO_PRIMARY_CITY.keys())
CITY_LOWER_MAP: Dict[str, str] = {k.lower(): k for k in CITY_TO_STATE}
STATE_LOWER_MAP: Dict[str, str] = {v.lower(): v for v in STATE_TO_PRIMARY_CITY}
CANONICAL_FAMILY_SET = frozenset(CANONICAL_FAMILIES)
UNIT_PRESENT_REGEX = re.compile(r"(?:VND|USD|đ|kg|%)", re.IGNORECASE)


def validate_non_empty(
    df_raw: Optional[pd.DataFrame],
    name: str = "DataFrame",
) -> None:
    """A07: Từ chối mọi DataFrame rỗng (None hoặc 0 dòng) bằng ValueError rõ ràng."""
    if df_raw is None or df_raw.empty:
        raise ValueError(f"[{name}] Dữ liệu đầu vào rỗng (0 dòng).")


def validate_grid_key_integrity(
    df_raw: pd.DataFrame,
    is_train: bool = True,
) -> pd.DataFrame:
    """Xác minh cột id là số nguyên liên tục, duy nhất, chia hết 1.782 và sắp xếp theo id."""
    validate_non_empty(df_raw, name="train" if is_train else "test")
    if "id" not in df_raw.columns:
        raise ValueError("Thiếu cột khóa chính 'id' trong dữ liệu.")

    id_num = pd.to_numeric(df_raw["id"].astype(str).str.strip(), errors="coerce")
    if id_num.isna().any():
        bad_n = int(id_num.isna().sum())
        raise ValueError(f"Phát hiện {bad_n} giá trị 'id' không hợp lệ hoặc bị khuyết.")

    id_arr = id_num.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(id_arr)) or not np.all(np.floor(id_arr) == id_arr):
        raise ValueError("Cột 'id' chứa giá trị không phải số nguyên.")

    id_int = id_arr.astype(np.int64)
    if len(np.unique(id_int)) != len(id_int):
        dup_cnt = int(len(id_int) - len(np.unique(id_int)))
        raise ValueError(f"Phát hiện {dup_cnt} giá trị 'id' bị trùng lặp.")

    out = df_raw.copy()
    out["_id_int"] = id_int
    out = out.sort_values("_id_int", kind="mergesort").reset_index(drop=True)

    sorted_ids = out["_id_int"].to_numpy(dtype=np.int64)
    offset = 0 if is_train else TEST_ID_OFFSET
    expected_ids = np.arange(offset, offset + len(out), dtype=np.int64)
    if not np.array_equal(sorted_ids, expected_ids):
        raise ValueError(
            f"Miền 'id' không liên tục từ {offset} đến {offset + len(out) - 1} "
            f"(thực tế: min={int(sorted_ids[0])}, max={int(sorted_ids[-1])})."
        )

    if len(out) % GRID_STRIDE != 0:
        raise ValueError(
            f"Tổng số dòng ({len(out):,}) không chia hết cho kích thước lưới ({GRID_STRIDE})."
        )

    out = out.drop(columns=["_id_int"])
    return out


def validate_day_idx_date_bijection(
    day_idx: np.ndarray,
    raw_dates: pd.Series,
) -> pd.Series:
    """Kiểm tra ánh xạ day_idx -> date là đơn ánh 1-1 và tăng đơn điệu."""
    if len(day_idx) == 0:
        raise ValueError("Mảng day_idx rỗng (0 dòng).")
    df_map = pd.DataFrame({"day_idx": day_idx, "date": raw_dates})
    valid_map = df_map.dropna(subset=["date"])
    if valid_map.empty:
        raise ValueError("Không còn ngày hợp lệ nào để khôi phục ánh xạ day_idx -> date.")

    per_day_nunique = valid_map.groupby("day_idx")["date"].nunique()
    conflict_days = per_day_nunique[per_day_nunique > 1]
    if not conflict_days.empty:
        raise ValueError(
            f"Vi phạm tính đơn trị day_idx -> date tại {len(conflict_days)} ngày: {conflict_days.index.tolist()[:5]}"
        )

    day_to_date = (
        valid_map.drop_duplicates(subset=["day_idx"])
        .sort_values("day_idx")
        .set_index("day_idx")["date"]
    )

    if not day_to_date.is_unique:
        raise ValueError("Vi phạm tính đơn ánh 1-1: nhiều day_idx cùng ánh xạ về một ngày.")
    if not day_to_date.is_monotonic_increasing:
        raise ValueError("Chuỗi ngày ánh xạ từ day_idx không tăng đơn điệu theo thời gian.")

    n_expected_days = int(np.max(day_idx)) + 1
    if len(day_to_date) != n_expected_days:
        missing_idx = sorted(set(range(n_expected_days)) - set(day_to_date.index.tolist()))
        raise ValueError(
            f"Thiếu hoàn toàn ngày quan sát tại các day_idx: {missing_idx[:10]}"
        )

    recovered = pd.Series(day_idx).map(day_to_date)
    if recovered.isna().any():
        raise ValueError("Còn tồn tại bản ghi không khôi phục được ngày sau ánh xạ 1-1.")
    return recovered


def safe_merge(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: str | Sequence[str],
    how: str = "left",
    validate: str = "many_to_one",
    name: str = "merge",
    stats_log: Optional[List[Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Hợp nhất an toàn kèm kiểm tra `validate`, chống bảng trái rỗng và log tỷ lệ khớp khóa."""
    validate_non_empty(left, name=f"{name}.left")
    if right is None:
        raise ValueError(f"[{name}.right] Bảng chiều truyền vào là None.")

    rows_before = int(len(left))
    ind_col = "_safe_merge_ind"
    merged = pd.merge(
        left,
        right,
        on=on,
        how=how,
        validate=validate,
        indicator=ind_col,
    )
    rows_after = int(len(merged))
    match_rate_pct = round(100.0 * float((merged[ind_col] == "both").mean()), 2) if rows_after > 0 else 0.0
    merged = merged.drop(columns=[ind_col])

    if how == "left" and validate in ("many_to_one", "one_to_one") and rows_after != rows_before:
        raise AssertionError(
            f"[{name}] Hợp nhất '{how}' ({validate}) làm sai lệch số dòng: {rows_before:,} -> {rows_after:,}"
        )

    rec = {
        "merge_name": name,
        "on": list(on) if not isinstance(on, str) else [on],
        "how": how,
        "validate": validate,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "match_rate_pct": match_rate_pct,
    }
    logger.info(
        "[safe_merge:%s] rows: %s -> %s | match_rate=%.2f%%",
        name,
        rows_before,
        rows_after,
        match_rate_pct,
    )
    if stats_log is not None:
        stats_log.append(rec)
    return merged


def _build_scoped_sets(
    hol_sub: pd.DataFrame,
) -> Tuple[set, set, set]:
    """Tách bộ khóa (National date, Regional (date, state), Local (date, city))."""
    if hol_sub.empty:
        return set(), set(), set()
    dates = pd.to_datetime(hol_sub["date"])
    nat = set(dates[hol_sub["locale"] == "National"])
    reg_mask = hol_sub["locale"] == "Regional"
    reg = set(zip(dates[reg_mask], hol_sub.loc[reg_mask, "locale_name"].astype(str)))
    loc_mask = hol_sub["locale"] == "Local"
    loc = set(zip(dates[loc_mask], hol_sub.loc[loc_mask, "locale_name"].astype(str)))
    return nat, reg, loc


def _flag_from_scope(
    df: pd.DataFrame,
    nat_dates: set,
    reg_pairs: set,
    loc_pairs: set,
    date_col: str,
    state_col: str,
    city_col: str,
    prefix: str,
    include_sub_scopes: bool = False,
) -> pd.DataFrame:
    """Gắn cờ nhị phân theo phạm vi địa lý bằng ghép bảng duy nhất."""
    dt_series = pd.to_datetime(df[date_col])
    is_nat = dt_series.isin(nat_dates).to_numpy(dtype=np.int8)

    uniq_ds = df[[date_col, state_col]].drop_duplicates().copy()
    uniq_ds["_d_ts"] = pd.to_datetime(uniq_ds[date_col])
    uniq_ds["_reg_hit"] = [
        np.int8((d, str(s)) in reg_pairs) for d, s in zip(uniq_ds["_d_ts"], uniq_ds[state_col])
    ]
    is_reg = (
        df[[date_col, state_col]]
        .merge(uniq_ds[[date_col, state_col, "_reg_hit"]], on=[date_col, state_col], how="left")["_reg_hit"]
        .to_numpy(dtype=np.int8)
    )

    uniq_dc = df[[date_col, city_col]].drop_duplicates().copy()
    uniq_dc["_d_ts"] = pd.to_datetime(uniq_dc[date_col])
    uniq_dc["_loc_hit"] = [
        np.int8((d, str(c)) in loc_pairs) for d, c in zip(uniq_dc["_d_ts"], uniq_dc[city_col])
    ]
    is_loc = (
        df[[date_col, city_col]]
        .merge(uniq_dc[[date_col, city_col, "_loc_hit"]], on=[date_col, city_col], how="left")["_loc_hit"]
        .to_numpy(dtype=np.int8)
    )

    out = df.copy()
    if include_sub_scopes:
        out["is_national_holiday"] = is_nat
        out["is_regional_holiday"] = is_reg
        out["is_local_holiday"] = is_loc
    out[prefix] = ((is_nat == 1) | (is_reg == 1) | (is_loc == 1)).astype(np.int8)
    return out


def attach_holiday_flags(
    df: pd.DataFrame,
    holidays_df: pd.DataFrame,
    date_col: str = "date",
    state_col: str = "state",
    city_col: str = "city",
    include_unknown_transferred: bool = True,
) -> pd.DataFrame:
    """Hàm hợp nhất duy nhất tạo cờ Holiday/Event/Work Day.

    W05 Policy: Khi include_unknown_transferred=True (mặc định), các bản ghi có
    `transferred == <NA>` ('Unknown') được coi là còn hiệu lực (`transferred_effective =
    transferred.fillna(False)`). Khi False, chỉ giữ các ngày xác nhận `transferred == False`.
    """
    validate_non_empty(df, name="attach_holiday_flags.df")
    if holidays_df is None:
        raise ValueError("[attach_holiday_flags] Bảng holidays không được là None.")

    if holidays_df.empty:
        out = df.copy()
        for col in (
            "is_national_holiday",
            "is_regional_holiday",
            "is_local_holiday",
            "is_actual_holiday",
            "is_scheduled_holiday",
            "is_event",
            "is_work_day",
        ):
            out[col] = np.int8(0)
        return out

    # Chính sách mặc định W05: transferred_effective = transferred.fillna(False) khi include_unknown_transferred=True
    if include_unknown_transferred:
        transferred_effective = holidays_df["transferred"].fillna(False).to_numpy(dtype=bool)
    else:
        transferred_effective = holidays_df["transferred"].fillna(True).to_numpy(dtype=bool)
    hol_eff = holidays_df[~transferred_effective].copy()

    actual_hol = hol_eff[hol_eff["type"].isin(ACTUAL_HOLIDAY_TYPES)]
    ev_hol = hol_eff[hol_eff["type"].isin(EVENT_TYPES)]
    wk_hol = hol_eff[hol_eff["type"].isin(WORK_DAY_TYPES)]

    out = _flag_from_scope(
        df,
        *_build_scoped_sets(actual_hol),
        date_col=date_col,
        state_col=state_col,
        city_col=city_col,
        prefix="is_actual_holiday",
        include_sub_scopes=True,
    )
    out["is_scheduled_holiday"] = out["is_actual_holiday"].astype(np.int8)
    out = _flag_from_scope(
        out,
        *_build_scoped_sets(ev_hol),
        date_col=date_col,
        state_col=state_col,
        city_col=city_col,
        prefix="is_event",
        include_sub_scopes=False,
    )
    out = _flag_from_scope(
        out,
        *_build_scoped_sets(wk_hol),
        date_col=date_col,
        state_col=state_col,
        city_col=city_col,
        prefix="is_work_day",
        include_sub_scopes=False,
    )
    return out


def expected_clean_text_series(
    s_strip: pd.Series,
    col: str,
    table_key: str = "",
) -> Optional[pd.Series]:
    """Chuỗi chuẩn hóa kỳ vọng theo schema từng bảng để nhận diện lệch chuẩn HOA/thường."""
    s_up = s_strip.str.upper()
    s_lo = s_strip.str.lower()
    if col == "city":
        return s_lo.map(CITY_LOWER_MAP).fillna(s_strip.str.title())
    if col == "state":
        return s_lo.map(STATE_LOWER_MAP).fillna(s_strip.str.title())
    if col == "type":
        is_hol = (table_key == "holidays") or (
            table_key != "stores" and s_up.isin(HOLIDAY_TYPE_MAP.keys()).any()
        )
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


def extract_format_subflags(
    series: pd.Series,
    table_key: str,
    col: str,
) -> Dict[str, pd.Series]:
    """Tách các mask định dạng chi tiết dùng chung cho kiểm toán Dashboard và validate_column_schema."""
    idx = series.index
    false_s = pd.Series(False, index=idx, dtype=bool)
    is_na_orig = series.isna()

    if (
        pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_datetime64_any_dtype(series)
    ):
        return {
            "missing": is_na_orig,
            "whitespace": false_s,
            "unit_noise": false_s,
            "comma_decimal": false_s,
            "slash_dates": false_s,
            "truncation": false_s,
            "case_mismatch": false_s,
            "format_error": false_s,
        }

    s_raw = series.where(~is_na_orig, "").astype(str)
    s_strip = s_raw.str.strip()
    missing = is_na_orig | s_strip.isin(MISSING_TOKENS)

    ws_err = (~is_na_orig) & (s_raw != s_strip)
    unit_err = (~missing) & s_strip.str.contains(UNIT_PRESENT_REGEX, regex=True, na=False)
    comma_err = (~missing) & s_strip.str.match(COMMA_DECIMAL_REGEX, na=False)
    slash_err = (~missing) & s_strip.str.match(SLASH_DATE_REGEX, na=False) if col == "date" else false_s

    trunc_err = false_s
    case_err = false_s
    if col in TEXT_SCHEMA_COLS:
        trunc_err = (~missing) & s_strip.str.upper().isin(TRUNCATED_VALUES)
        if col == "transferred":
            s_nounit = s_strip.str.replace(UNIT_NOISE_REGEX, "", regex=True).str.strip()
            is_tf = s_nounit.str.lower().isin({"true", "false"})
            case_err = (~missing) & (~trunc_err) & is_tf & (s_nounit != s_nounit.str.capitalize())
        else:
            exp_clean = expected_clean_text_series(s_strip, col, table_key=table_key)
            if exp_clean is not None:
                case_err = (~missing) & (~trunc_err) & exp_clean.notna() & (s_strip != exp_clean)

    format_error = ws_err | unit_err | comma_err | slash_err | trunc_err | case_err
    return {
        "missing": missing,
        "whitespace": ws_err,
        "unit_noise": unit_err,
        "comma_decimal": comma_err,
        "slash_dates": slash_err,
        "truncation": trunc_err,
        "case_mismatch": case_err,
        "format_error": format_error,
    }


def _parse_numeric_for_schema(series: pd.Series, missing_mask: pd.Series) -> pd.Series:
    """Ép kiểu số an toàn sau khi gỡ khoảng trắng/đơn vị/dấu phẩy (giữ nguyên inf/-inf để chặn ở domain_error)."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(np.float64)
    s_str = series.where(~missing_mask, np.nan).astype(str).str.strip()
    s_str = s_str.str.replace(UNIT_NOISE_REGEX, "", regex=True).str.replace(",", ".", regex=False).str.strip()
    s_str = s_str.where(~missing_mask, np.nan)
    return pd.to_numeric(s_str, errors="coerce").astype(np.float64)


def validate_column_schema(
    series: pd.Series,
    table_key: str,
    col: str,
) -> Dict[str, pd.Series]:
    """P0 01: Kiểm định chuẩn hóa 4 nhóm độc lập (missing, format_error, domain_error, suspect_value) + any_error."""
    idx = series.index
    false_s = pd.Series(False, index=idx, dtype=bool)
    subflags = extract_format_subflags(series, table_key, col)
    missing = subflags["missing"]
    format_error = subflags["format_error"]

    domain_error = pd.Series(False, index=idx, dtype=bool)
    suspect_value = pd.Series(False, index=idx, dtype=bool)
    non_miss = ~missing
    is_typed_num = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)

    if col == "id":
        id_lo, id_hi = TABLE_ID_BOUNDS.get(table_key, (ID_MIN_BOUND, ID_MAX_BOUND))
        nums = _parse_numeric_for_schema(series, missing)
        arr = nums.to_numpy(dtype=np.float64, na_value=np.nan)
        fin = np.isfinite(arr)
        is_int = fin & (np.floor(arr) == arr)
        in_rng = is_int & (arr >= id_lo) & (arr <= id_hi)
        domain_error = pd.Series(non_miss.to_numpy() & (~in_rng), index=idx, dtype=bool)
        # Tuyệt đối không gắn cờ Sentinel 9999 lên cột khóa id
        suspect_value = false_s
    elif col == "store_nbr":
        nums = _parse_numeric_for_schema(series, missing)
        arr = nums.to_numpy(dtype=np.float64, na_value=np.nan)
        fin = np.isfinite(arr)
        in_rng = fin & (np.floor(arr) == arr) & (arr >= 1) & (arr <= 54)
        domain_error = pd.Series(non_miss.to_numpy() & (~in_rng), index=idx, dtype=bool)
        suspect_value = false_s
    elif col == "cluster":
        nums = _parse_numeric_for_schema(series, missing)
        arr = nums.to_numpy(dtype=np.float64, na_value=np.nan)
        fin = np.isfinite(arr)
        is_sent = fin & ((arr == -1.0) | (arr == 9999.0))
        in_rng = fin & (np.floor(arr) == arr) & (arr >= 1) & (arr <= 17)
        domain_error = pd.Series(non_miss.to_numpy() & (~in_rng) & ((~is_sent) | is_typed_num), index=idx, dtype=bool)
        bound = MEASUREMENT_SUSPECT_BOUNDS["cluster"]
        suspect_value = pd.Series(non_miss.to_numpy() & fin & (is_sent | (arr > bound)), index=idx, dtype=bool)
    elif col == "family":
        s_strip = series.where(~missing, "").astype(str).str.strip().str.upper()
        s_cand = s_strip.replace({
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
        dt_lo, dt_hi = TABLE_DATE_BOUNDS.get(table_key, (VALID_DATE_MIN, VALID_DATE_MAX))
        if pd.api.types.is_datetime64_any_dtype(series):
            dt_s = pd.to_datetime(series, errors="coerce")
        else:
            s_dt = series.where(~missing, np.nan).astype(str).str.strip().str.replace("/", "-", regex=False)
            s_dt = s_dt.where(~missing, np.nan)
            dt_s = pd.to_datetime(s_dt, format="%Y-%m-%d", errors="coerce")
            need_iso = non_miss & dt_s.isna() & s_dt.astype(str).str.contains(":", regex=False, na=False)
            if need_iso.any():
                dt_s = dt_s.where(~need_iso, pd.to_datetime(s_dt.where(need_iso), errors="coerce"))
        valid_dt = dt_s.notna() & (dt_s >= dt_lo) & (dt_s <= dt_hi)
        domain_error = non_miss & (~valid_dt)
    elif col in {"sales", "sales_clean", "onpromotion", "dcoilwtico", "transactions"}:
        nums = _parse_numeric_for_schema(series, missing)
        arr = nums.to_numpy(dtype=np.float64, na_value=np.nan)
        fin = np.isfinite(arr)
        is_sent = fin & ((arr == -1.0) | (arr == 9999.0))
        bad_neg = fin & (arr < 0.0) & (~is_sent | is_typed_num)
        domain_error = pd.Series(non_miss.to_numpy() & ((~fin) | bad_neg), index=idx, dtype=bool)
        bound = MEASUREMENT_SUSPECT_BOUNDS[col]
        suspect_value = pd.Series(non_miss.to_numpy() & fin & (is_sent | (arr > bound)), index=idx, dtype=bool)
    elif col == "transferred":
        s_nounit = (
            series.astype(object)
            .where(~missing, "")
            .astype(str)
            .str.strip()
            .str.replace(UNIT_NOISE_REGEX, "", regex=True)
            .str.strip()
        )
        is_sent = non_miss & s_nounit.isin({"-1", "9999"})
        valid_tf = s_nounit.str.lower().isin({"true", "false"})
        domain_error = non_miss & (~valid_tf) & (~is_sent)
        suspect_value = is_sent
    elif col == "transferred_status" and table_key == "holidays":
        s_cand = series.where(~missing, "").astype(str).str.strip()
        domain_error = non_miss & (~s_cand.isin({"True", "False", "Unknown"}))

    any_error = missing | format_error | domain_error | suspect_value
    return {
        "missing": missing,
        "format_error": format_error,
        "domain_error": domain_error,
        "suspect_value": suspect_value,
        "any_error": any_error,
    }
