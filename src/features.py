"""Kỹ thuật tạo lập đặc trưng chuỗi thời gian hoàn toàn không rò rỉ dữ liệu (Zero Leakage)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    CANONICAL_FAMILIES,
    EARTHQUAKE_DATE,
    GRID_STRIDE,
    LEX_STORE_ORDER,
    PROCESSED_DATA_DIR,
)
from .validators import attach_holiday_flags, safe_merge, validate_non_empty

STORE_TYPE_CATEGORIES: List[str] = ["A", "B", "C", "D", "E", "Unknown"]

# Danh sách 50 đặc trưng đầu vào cho cây quyết định / GBDT (tuyệt đối không chứa quality_flag hay is_imputed)
FEATURE_COLUMNS: List[str] = [
    # Đặc trưng trễ mục tiêu (tối thiểu >= 16 ngày để khớp horizon 16 ngày)
    "sales_lag_16",
    "sales_lag_21",
    "sales_lag_28",
    "sales_lag_35",
    "sales_lag_364",
    # Thống kê trượt nhân quả dịch trễ 16 ngày
    "rolling_mean_7_lag16",
    "rolling_mean_14_lag16",
    "rolling_mean_30_lag16",
    "rolling_std_7_lag16",
    "rolling_std_14_lag16",
    "rolling_max_14_lag16",
    "same_dow_mean_3w",
    "recent_momentum",
    # Target Encoding mở rộng nhân quả (chỉ dùng dữ liệu <= t - 16)
    "te_store_family",
    "te_family",
    "te_store",
    # Lượt giao dịch trễ >= 16 ngày (E12)
    "tx_lag_16",
    "tx_roll_mean_7_lag16",
    # Khuyến mãi (được lên lịch trước cho cả 16 ngày test)
    "onpromotion",
    "log1p_onpromotion",
    "promo_roll_mean_7",
    "promo_roll_mean_30",
    "store_promo_sum",
    # E12: Toàn bộ đặc trưng giá dầu WTI dịch trễ 16 ngày (chống rò rỉ tương lai)
    "dcoilwtico_lag16",
    "oil_roll_mean_7_lag16",
    "oil_roll_mean_30_lag16",
    "oil_pct_change_7_lag16",
    "oil_pct_change_30_lag16",
    # Lịch, mùa vụ, Payday, Lễ định kỳ/Event/WorkDay (A06) & Cú sốc vĩ mô
    "dayofweek",
    "day",
    "month",
    "year",
    "dayofyear",
    "weekofyear",
    "is_weekend",
    "is_payday",
    "days_to_month_end",
    "is_national_holiday",
    "is_regional_holiday",
    "is_local_holiday",
    "is_scheduled_holiday",
    "is_event",
    "is_work_day",
    "is_post_earthquake",
    # Thông tin cửa hàng & ngành hàng
    "store_nbr",
    "cluster",
    "family_code",
    "type_code",
    "city_code",
    "state_code",
]

# Các cột phân loại danh nghĩa dùng OneHotEncoder cho Ridge Regression (A11: đưa cluster vào OneHot)
LINEAR_NOMINAL_COLUMNS: List[str] = [
    "store_nbr",
    "family",
    "type",
    "city",
    "state",
    "cluster",
    "dayofweek",
    "month",
]

# Các cột số liên tục chuẩn hóa StandardScaler cho Ridge Regression (loại bỏ toàn bộ mã phân loại/cluster)
LINEAR_NUMERIC_COLUMNS: List[str] = [
    c
    for c in FEATURE_COLUMNS
    if c not in {"store_nbr", "family_code", "type_code", "city_code", "state_code", "cluster", "dayofweek", "month"}
]

META_QUALITY_FORBIDDEN_IN_FEATURES = frozenset({
    "sales",
    "sales_raw",
    "sales_clean",
    "target_log1p",
    "quality_flag",
    "is_imputed",
    "is_reliable_target",
    "is_suspect_10x",
    "is_tx_missing_join",
    "source_row_id",
})
assert META_QUALITY_FORBIDDEN_IN_FEATURES.isdisjoint(FEATURE_COLUMNS), "Cấm đưa biến nhãn/chất lượng vào X!"

# G09b: Phân nhóm đầy đủ 50 đặc trưng thành 8 nhóm để kiểm chứng khả dụng tại origin_date
FEATURE_GROUPS_SPEC: List[Tuple[str, str, str, List[str]]] = [
    (
        "sales_lags",
        "train_clean.parquet",
        "Lag >= 16 days on continuous calendar (source <= origin_date)",
        ["sales_lag_16", "sales_lag_21", "sales_lag_28", "sales_lag_35", "sales_lag_364"],
    ),
    (
        "rolling_stats",
        "train_clean.parquet",
        "Lag >= 16 days causal rolling statistics (source <= origin_date)",
        [
            "rolling_mean_7_lag16",
            "rolling_mean_14_lag16",
            "rolling_mean_30_lag16",
            "rolling_std_7_lag16",
            "rolling_std_14_lag16",
            "rolling_max_14_lag16",
            "same_dow_mean_3w",
            "recent_momentum",
        ],
    ),
    (
        "target_encoding",
        "train_clean.parquet",
        "Lag >= 16 days causal expanding mean (source <= origin_date)",
        ["te_store_family", "te_family", "te_store"],
    ),
    (
        "transactions_lags",
        "transactions_clean.parquet",
        "Lag >= 16 days causal series (masked after origin_date)",
        ["tx_lag_16", "tx_roll_mean_7_lag16"],
    ),
    (
        "promotion_plan",
        "train_clean.parquet + test_clean.parquet",
        "Known future plan across forecast horizon (prior carryover <= origin_date)",
        ["onpromotion", "log1p_onpromotion", "promo_roll_mean_7", "promo_roll_mean_30", "store_promo_sum"],
    ),
    (
        "oil_macro",
        "oil_clean.parquet",
        "Lag >= 16 days causal WTI series (masked after origin_date)",
        [
            "dcoilwtico_lag16",
            "oil_roll_mean_7_lag16",
            "oil_roll_mean_30_lag16",
            "oil_pct_change_7_lag16",
            "oil_pct_change_30_lag16",
        ],
    ),
    (
        "calendar_holidays",
        "holidays_clean.parquet + calendar",
        (
            "Known future plan for scheduled calendar/holidays; "
            "unexpected Event/WorkDay/Earthquake shocks masked after origin_date"
        ),
        [
            "dayofweek",
            "day",
            "month",
            "year",
            "dayofyear",
            "weekofyear",
            "is_weekend",
            "is_payday",
            "days_to_month_end",
            "is_national_holiday",
            "is_regional_holiday",
            "is_local_holiday",
            "is_scheduled_holiday",
            "is_event",
            "is_work_day",
            "is_post_earthquake",
        ],
    ),
    (
        "store_metadata",
        "stores_clean.parquet + grid_key",
        "Static store/family metadata snapshot (<= origin_date)",
        ["store_nbr", "cluster", "family_code", "type_code", "city_code", "state_code"],
    ),
]
assert (
    [c for _, _, _, cols in FEATURE_GROUPS_SPEC for c in cols] == FEATURE_COLUMNS
), "8 nhóm không khớp 50 FEATURE_COLUMNS!"


def _prepare_combined_grid(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    oil_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    holidays_df: pd.DataFrame,
    forecast_origin: Optional[str | pd.Timestamp] = None,
    origin_date: Optional[str | pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, pd.Timestamp]:
    """Xếp nối tiếp train và test trên lưới liên tục; C06 khóa toàn bộ biến ngoại sinh/sốc sau origin_date."""
    validate_non_empty(train_df, name="features.train_df")
    validate_non_empty(test_df, name="features.test_df")
    validate_non_empty(stores_df, name="features.stores_df")

    train_max_dt = pd.to_datetime(train_df["date"]).max()
    resolved_origin = origin_date if origin_date is not None else forecast_origin
    origin_ts = pd.Timestamp(resolved_origin) if resolved_origin is not None else train_max_dt

    sales_col = "sales_clean" if "sales_clean" in train_df.columns else "sales"
    t_train = train_df[["id", "date", "store_nbr", "family", "onpromotion"]].copy()
    t_train["sales"] = train_df[sales_col].to_numpy(dtype=np.float32)
    t_train["is_reliable_target"] = (
        train_df["is_reliable_target"].to_numpy(dtype=bool)
        if "is_reliable_target" in train_df.columns
        else np.ones(len(train_df), dtype=bool)
    )
    t_train["is_train"] = np.int8(1)

    t_test = test_df[["id", "date", "store_nbr", "family", "onpromotion"]].copy()
    t_test["sales"] = np.nan
    t_test["is_reliable_target"] = False
    t_test["is_train"] = np.int8(0)

    combined = pd.concat([t_train, t_test], ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.sort_values("id", kind="mergesort").reset_index(drop=True)

    # E02: Hợp nhất an toàn validate="many_to_one" (bỏ source_row_id khỏi bảng chiều trước khi nối)
    stores_dim = stores_df.drop(columns=["source_row_id"], errors="ignore")
    combined = safe_merge(combined, stores_dim, on="store_nbr", how="left", validate="many_to_one", name="feat_stores")

    # A05 + C06 + E12: Khóa giá dầu > origin_date, đặt trên trục pd.date_range để .ffill() & .shift(16) khớp ngày lịch
    oil_sorted = oil_df.drop(columns=["source_row_id"], errors="ignore").copy()
    oil_sorted["date"] = pd.to_datetime(oil_sorted["date"])
    oil_sorted = oil_sorted[oil_sorted["date"] <= origin_ts].sort_values("date").drop_duplicates("date")

    full_cal = pd.date_range(combined["date"].min(), combined["date"].max(), freq="D")
    cal_dates_df = pd.DataFrame({"date": full_cal})
    date_oil = safe_merge(cal_dates_df, oil_sorted, on="date", how="left", validate="one_to_one", name="feat_oil_cal")
    date_oil["dcoilwtico"] = date_oil["dcoilwtico"].ffill()

    oil_r7 = date_oil["dcoilwtico"].rolling(7, min_periods=1).mean()
    oil_r30 = date_oil["dcoilwtico"].rolling(30, min_periods=1).mean()
    oil_p7 = date_oil["dcoilwtico"].pct_change(7).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    oil_p30 = date_oil["dcoilwtico"].pct_change(30).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Dịch trễ 16 ngày lịch trên dãy ngày liên tục -> bất biến tuyệt đối với biến động dầu > origin_date
    date_oil["dcoilwtico_lag16"] = date_oil["dcoilwtico"].shift(16).astype(np.float32)
    date_oil["oil_roll_mean_7_lag16"] = oil_r7.shift(16).astype(np.float32)
    date_oil["oil_roll_mean_30_lag16"] = oil_r30.shift(16).astype(np.float32)
    date_oil["oil_pct_change_7_lag16"] = oil_p7.shift(16).fillna(0.0).astype(np.float32)
    date_oil["oil_pct_change_30_lag16"] = oil_p30.shift(16).fillna(0.0).astype(np.float32)

    combined = safe_merge(
        combined,
        date_oil[
            [
                "date",
                "dcoilwtico_lag16",
                "oil_roll_mean_7_lag16",
                "oil_roll_mean_30_lag16",
                "oil_pct_change_7_lag16",
                "oil_pct_change_30_lag16",
            ]
        ],
        on="date",
        how="left",
        validate="many_to_one",
        name="feat_oil",
    )

    tx_clean = transactions_df.drop(columns=["source_row_id"], errors="ignore").copy()
    tx_clean["date"] = pd.to_datetime(tx_clean["date"])
    tx_clean = tx_clean[tx_clean["date"] <= origin_ts].copy()
    combined = safe_merge(
        combined, tx_clean, on=["date", "store_nbr"], how="left", validate="many_to_one", name="feat_tx"
    )

    # C06 + A06 + G09b: Giữ lễ định kỳ, che sự kiện bất ngờ (Event, Work Day, thiên tai) sau origin_date
    hol_filtered = (
        holidays_df.drop(columns=["source_row_id"], errors="ignore").copy()
        if holidays_df is not None
        else pd.DataFrame()
    )
    if not hol_filtered.empty:
        hol_dates = pd.to_datetime(hol_filtered["date"])
        desc_str = (
            hol_filtered["description"].astype(str)
            if "description" in hol_filtered.columns
            else pd.Series("", index=hol_filtered.index)
        )
        type_str = (
            hol_filtered["type"].astype(str)
            if "type" in hol_filtered.columns
            else pd.Series("", index=hol_filtered.index)
        )
        shock_desc = desc_str.str.contains(r"terremoto|earthquake|sismo|desastre", case=False, regex=True, na=False)
        unscheduled_type = type_str.isin(["Event", "Work Day"])
        hol_filtered = hol_filtered.loc[~((shock_desc | unscheduled_type) & (hol_dates > origin_ts))].copy()

    # E07: Gắn cờ ngày lễ / Event / Work Day bằng cùng một hàm chuẩn với EDA
    combined = attach_holiday_flags(combined, hol_filtered, date_col="date", state_col="state", city_col="city")
    return combined, origin_ts


def _nanmean_group_cols(arr_2d: np.ndarray, col_mask: np.ndarray) -> np.ndarray:
    """Tính trung bình theo hàng bỏ qua NaN không phát sinh RuntimeWarning khi cả lát cắt rỗng."""
    sub = arr_2d[:, col_mask]
    valid = ~np.isnan(sub)
    cnt = valid.sum(axis=1)
    s = np.where(valid, sub, 0.0).sum(axis=1)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan).astype(np.float32)


def build_feature_matrix_from_tables(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    oil_df: pd.DataFrame,
    tx_df: pd.DataFrame,
    hol_df: pd.DataFrame,
    train_start_date: str = "2014-01-01",
    save_parquet: bool = False,
    forecast_origin: Optional[str | pd.Timestamp] = None,
    origin_date: Optional[str | pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Tạo tập đặc trưng sạch không rò rỉ trên trục lịch liên tục; khóa toàn bộ dữ liệu > origin_date."""
    df, origin_ts = _prepare_combined_grid(
        train_df,
        test_df,
        stores_df,
        oil_df,
        tx_df,
        hol_df,
        forecast_origin=forecast_origin,
        origin_date=origin_date,
    )
    n_active_days = len(df) // GRID_STRIDE
    if len(df) != n_active_days * GRID_STRIDE or n_active_days == 0:
        raise ValueError("Lưới ghép nối train+test không đồng bộ kích thước.")

    # A05: Xác minh mỗi lát cắt 1.782 dòng ứng đúng 1 ngày duy nhất và tái lập trục lịch liên tục pd.date_range
    active_dates = pd.DatetimeIndex(df["date"].iloc[::GRID_STRIDE].to_numpy())
    date_block = df["date"].to_numpy().reshape(n_active_days, GRID_STRIDE)
    if not (date_block == active_dates.to_numpy()[:, None]).all():
        raise ValueError("Ngày trong từng lát cắt 1.782 dòng không đồng nhất.")
    if not (active_dates.is_monotonic_increasing and active_dates.is_unique):
        raise ValueError("Chuỗi ngày hoạt động trên lưới không tăng dần đơn ánh.")

    full_cal = pd.date_range(active_dates[0], active_dates[-1], freq="D")
    n_cal = len(full_cal)
    cal_pos = full_cal.get_indexer(active_dates)

    # C06: Mọi biến trễ/trượt và Target Encoding chỉ đọc giá trị sales <= origin_ts (cấm rò rỉ sau origin_date)
    y_log = np.log1p(df["sales"].to_numpy(dtype=np.float32))
    y_log_causal = np.where((df["date"] <= origin_ts).to_numpy(), y_log, np.nan).astype(np.float32)
    Y_cal = np.full((n_cal, GRID_STRIDE), np.nan, dtype=np.float32)
    Y_cal[cal_pos] = y_log_causal.reshape(n_active_days, GRID_STRIDE)
    Y_mat = pd.DataFrame(Y_cal)

    lag16 = Y_mat.shift(16)
    lag21 = Y_mat.shift(21)
    lag28 = Y_mat.shift(28)
    lag35 = Y_mat.shift(35)
    lag364 = Y_mat.shift(364)

    roll_m7 = lag16.rolling(7, min_periods=1).mean()
    roll_m14 = lag16.rolling(14, min_periods=1).mean()
    roll_m30 = lag16.rolling(30, min_periods=1).mean()
    roll_s7 = lag16.rolling(7, min_periods=2).std().fillna(0.0)
    roll_s14 = lag16.rolling(14, min_periods=2).std().fillna(0.0)
    roll_max14 = lag16.rolling(14, min_periods=1).max()

    dow_stack = np.stack(
        [
            lag21.to_numpy(dtype=np.float32),
            lag28.to_numpy(dtype=np.float32),
            lag35.to_numpy(dtype=np.float32),
        ],
        axis=0,
    )
    dow_valid = ~np.isnan(dow_stack)
    dow_cnt = dow_valid.sum(axis=0)
    dow_sum = np.where(dow_valid, dow_stack, 0.0).sum(axis=0)
    same_dow_3w = np.where(dow_cnt > 0, dow_sum / np.maximum(dow_cnt, 1), np.nan).astype(np.float32)

    momentum = roll_m7 - roll_m30
    te_sf = lag16.expanding(min_periods=1).mean()

    fam_idx = np.arange(GRID_STRIDE) % len(CANONICAL_FAMILIES)
    store_idx = np.arange(GRID_STRIDE) // len(CANONICAL_FAMILIES)

    lag16_np = lag16.to_numpy(dtype=np.float32)
    fam_daily = np.column_stack([
        _nanmean_group_cols(lag16_np, fam_idx == f) for f in range(len(CANONICAL_FAMILIES))
    ])
    fam_exp = pd.DataFrame(fam_daily).expanding(min_periods=1).mean().to_numpy(dtype=np.float32)
    te_family_mat = fam_exp[:, fam_idx]

    store_daily = np.column_stack([
        _nanmean_group_cols(lag16_np, store_idx == s) for s in range(len(LEX_STORE_ORDER))
    ])
    store_exp = pd.DataFrame(store_daily).expanding(min_periods=1).mean().to_numpy(dtype=np.float32)
    te_store_mat = store_exp[:, store_idx]

    P_cal = np.full((n_cal, GRID_STRIDE), np.nan, dtype=np.float32)
    P_cal[cal_pos] = df["onpromotion"].to_numpy(dtype=np.float32).reshape(n_active_days, GRID_STRIDE)
    P_mat = pd.DataFrame(P_cal)
    promo_r7 = P_mat.rolling(7, min_periods=1).mean()
    promo_r30 = P_mat.rolling(30, min_periods=1).mean()

    # E12 + A05: Transactions đặt trên lịch liên tục rồi dịch trễ tối thiểu 16 ngày
    T_cal = np.full((n_cal, GRID_STRIDE), np.nan, dtype=np.float32)
    T_cal[cal_pos] = df["transactions"].to_numpy(dtype=np.float32).reshape(n_active_days, GRID_STRIDE)
    T_mat = pd.DataFrame(T_cal)
    tx_shift16 = T_mat.shift(16)
    tx_lag16 = tx_shift16.fillna(0.0)
    tx_r7_lag16 = tx_shift16.rolling(7, min_periods=1).mean().fillna(0.0)

    mat_cols = {
        "sales_lag_16": lag16,
        "sales_lag_21": lag21,
        "sales_lag_28": lag28,
        "sales_lag_35": lag35,
        "sales_lag_364": lag364,
        "rolling_mean_7_lag16": roll_m7,
        "rolling_mean_14_lag16": roll_m14,
        "rolling_mean_30_lag16": roll_m30,
        "rolling_std_7_lag16": roll_s7,
        "rolling_std_14_lag16": roll_s14,
        "rolling_max_14_lag16": roll_max14,
        "same_dow_mean_3w": same_dow_3w,
        "recent_momentum": momentum,
        "te_store_family": te_sf,
        "te_family": te_family_mat,
        "te_store": te_store_mat,
        "tx_lag_16": tx_lag16,
        "tx_roll_mean_7_lag16": tx_r7_lag16,
        "promo_roll_mean_7": promo_r7,
        "promo_roll_mean_30": promo_r30,
    }
    for col_name, mat in mat_cols.items():
        mat_np = mat.to_numpy(dtype=np.float32) if isinstance(mat, pd.DataFrame) else np.asarray(mat, dtype=np.float32)
        df[col_name] = mat_np[cal_pos].ravel()

    df["log1p_onpromotion"] = np.log1p(df["onpromotion"].to_numpy(dtype=np.float32)).astype(np.float32)
    df["store_promo_sum"] = (
        df.groupby(["date", "store_nbr"], observed=True)["onpromotion"]
        .transform("sum")
        .astype(np.float32)
    )

    dt = df["date"]
    df["dayofweek"] = dt.dt.dayofweek.astype(np.int8)
    df["day"] = dt.dt.day.astype(np.int8)
    df["month"] = dt.dt.month.astype(np.int8)
    df["year"] = dt.dt.year.astype(np.int16)
    df["dayofyear"] = dt.dt.dayofyear.astype(np.int16)
    df["weekofyear"] = dt.dt.isocalendar().week.astype(np.int8)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(np.int8)
    df["is_payday"] = ((df["day"] == 15) | dt.dt.is_month_end).astype(np.int8)
    df["days_to_month_end"] = (dt.dt.days_in_month - df["day"]).astype(np.int8)

    # A06: Chỉ kích hoạt biến hồi phục sau động đất nếu tại forecast_origin sự kiện động đất đã xảy ra
    eq_dt = pd.Timestamp(EARTHQUAKE_DATE)
    if origin_ts < eq_dt:
        df["is_post_earthquake"] = np.int8(0)
    else:
        df["is_post_earthquake"] = ((dt >= eq_dt) & (dt <= eq_dt + pd.Timedelta(days=30))).astype(np.int8)

    df["family_code"] = pd.Categorical(df["family"], categories=CANONICAL_FAMILIES).codes.astype(np.int8)
    df["type_code"] = pd.Categorical(df["type"], categories=STORE_TYPE_CATEGORIES).codes.astype(np.int8)
    df["city_code"] = df["city"].astype("category").cat.codes.astype(np.int16)
    df["state_code"] = df["state"].astype("category").cat.codes.astype(np.int16)
    df["target_log1p"] = y_log.astype(np.float32)

    train_feat = df[(df["is_train"] == 1) & (df["date"] >= pd.Timestamp(train_start_date))].copy()
    test_feat = df[df["is_train"] == 0].copy()

    for col in FEATURE_COLUMNS:
        if train_feat[col].isna().any():
            train_feat[col] = train_feat[col].fillna(0.0)
        if test_feat[col].isna().any():
            test_feat[col] = test_feat[col].fillna(0.0)

    keep_cols = [
        "id",
        "date",
        "store_nbr",
        "family",
        "type",
        "city",
        "state",
        "sales",
        "target_log1p",
        "is_reliable_target",
        "is_actual_holiday",
    ] + [c for c in FEATURE_COLUMNS if c not in ("store_nbr",)]

    train_out = train_feat[keep_cols].reset_index(drop=True)
    test_out = test_feat[keep_cols].reset_index(drop=True)

    if save_parquet:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        train_out.to_parquet(PROCESSED_DATA_DIR / "features_train.parquet", index=False)
        test_out.to_parquet(PROCESSED_DATA_DIR / "features_test.parquet", index=False)

    return train_out, test_out


def build_feature_matrix(
    train_start_date: str = "2014-01-01",
    save_parquet: bool = False,
    forecast_origin: Optional[str | pd.Timestamp] = None,
    origin_date: Optional[str | pd.Timestamp] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc các bảng .parquet đã làm sạch và tạo tập đặc trưng không rò rỉ."""
    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train_clean.parquet")
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test_clean.parquet")
    stores_df = pd.read_parquet(PROCESSED_DATA_DIR / "stores_clean.parquet")
    oil_df = pd.read_parquet(PROCESSED_DATA_DIR / "oil_clean.parquet")
    tx_df = pd.read_parquet(PROCESSED_DATA_DIR / "transactions_clean.parquet")
    hol_df = pd.read_parquet(PROCESSED_DATA_DIR / "holidays_clean.parquet")

    return build_feature_matrix_from_tables(
        train_df,
        test_df,
        stores_df,
        oil_df,
        tx_df,
        hol_df,
        train_start_date=train_start_date,
        save_parquet=save_parquet,
        forecast_origin=forecast_origin,
        origin_date=origin_date,
    )


def generate_origin_checks_table(
    train_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
    stores_df: Optional[pd.DataFrame] = None,
    oil_df: Optional[pd.DataFrame] = None,
    tx_df: Optional[pd.DataFrame] = None,
    hol_df: Optional[pd.DataFrame] = None,
    holdout_origin: str | pd.Timestamp = "2017-07-30",
    save_outputs: bool = True,
) -> pd.DataFrame:
    """Kiểm chứng bất biến tại mốc origin_date (2017-07-30) cho 8 nhóm đặc trưng & xuất CSV."""
    if train_df is None:
        train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train_clean.parquet")
    if test_df is None:
        test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test_clean.parquet")
    if stores_df is None:
        stores_df = pd.read_parquet(PROCESSED_DATA_DIR / "stores_clean.parquet")
    if oil_df is None:
        oil_df = pd.read_parquet(PROCESSED_DATA_DIR / "oil_clean.parquet")
    if tx_df is None:
        tx_df = pd.read_parquet(PROCESSED_DATA_DIR / "transactions_clean.parquet")
    if hol_df is None:
        hol_df = pd.read_parquet(PROCESSED_DATA_DIR / "holidays_clean.parquet")

    origin_ts = pd.Timestamp(holdout_origin)
    win_start = origin_ts - pd.Timedelta(days=390)

    tr_sub = train_df[pd.to_datetime(train_df["date"]) >= win_start].copy()
    tr_perturbed = tr_sub.copy()
    fut_tr = pd.to_datetime(tr_perturbed["date"]) > origin_ts
    sales_col = "sales_clean" if "sales_clean" in tr_perturbed.columns else "sales"
    tr_perturbed.loc[fut_tr, sales_col] = 99999.0
    if "sales" in tr_perturbed.columns:
        tr_perturbed.loc[fut_tr, "sales"] = 99999.0

    oil_perturbed = oil_df.copy()
    oil_perturbed.loc[pd.to_datetime(oil_perturbed["date"]) > origin_ts, "dcoilwtico"] = 250.0

    tx_perturbed = tx_df.copy()
    tx_perturbed.loc[pd.to_datetime(tx_perturbed["date"]) > origin_ts, "transactions"] = 8500

    hol_perturbed = pd.concat([
        hol_df.copy(),
        pd.DataFrame([
            {
                "date": origin_ts + pd.Timedelta(days=3),
                "type": "Event",
                "locale": "National",
                "locale_name": "Ecuador",
                "description": "Synthetic Unexpected Future Shock",
                "transferred": False,
            },
            {
                "date": origin_ts + pd.Timedelta(days=5),
                "type": "Work Day",
                "locale": "National",
                "locale_name": "Ecuador",
                "description": "Synthetic Unexpected Work Day",
                "transferred": False,
            },
        ]),
    ], ignore_index=True)

    feat_a, _ = build_feature_matrix_from_tables(
        tr_sub, test_df, stores_df, oil_df, tx_df, hol_df,
        train_start_date=origin_ts + pd.Timedelta(days=1),
        origin_date=origin_ts,
        save_parquet=False,
    )
    feat_b, _ = build_feature_matrix_from_tables(
        tr_perturbed, test_df, stores_df, oil_perturbed, tx_perturbed, hol_perturbed,
        train_start_date=origin_ts + pd.Timedelta(days=1),
        origin_date=origin_ts,
        save_parquet=False,
    )

    tr_dates_le = pd.to_datetime(train_df.loc[pd.to_datetime(train_df["date"]) <= origin_ts, "date"])
    tx_dates_le = pd.to_datetime(tx_df.loc[pd.to_datetime(tx_df["date"]) <= origin_ts, "date"])
    oil_dates_le = pd.to_datetime(oil_df.loc[pd.to_datetime(oil_df["date"]) <= origin_ts, "date"])

    max_train_str = str(tr_dates_le.max().date()) if len(tr_dates_le) else str(origin_ts.date())
    max_tx_str = str(tx_dates_le.max().date()) if len(tx_dates_le) else str(origin_ts.date())
    max_oil_str = str(oil_dates_le.max().date()) if len(oil_dates_le) else str(origin_ts.date())

    max_date_map = {
        "sales_lags": max_train_str,
        "rolling_stats": max_train_str,
        "target_encoding": max_train_str,
        "promotion_plan": f"{max_train_str} (Known horizon plan)",
        "transactions_lags": max_tx_str,
        "oil_macro": max_oil_str,
        "calendar_holidays": f"{max_train_str} (Shocks masked; fixed plan known)",
        "store_metadata": f"{max_train_str} (Static metadata)",
    }
    causal_iso_map = {
        "sales_lags": max_train_str,
        "rolling_stats": max_train_str,
        "target_encoding": max_train_str,
        "promotion_plan": max_train_str,
        "transactions_lags": max_tx_str,
        "oil_macro": max_oil_str,
        "calendar_holidays": max_train_str,
        "store_metadata": max_train_str,
    }

    rows: List[Dict[str, object]] = []
    for grp_name, src_tbl, rule, cols in FEATURE_GROUPS_SPEC:
        arr_a = feat_a[cols].to_numpy()
        arr_b = feat_b[cols].to_numpy()
        inv_ok = bool(np.array_equal(arr_a, arr_b, equal_nan=True))
        rows.append({
            "feature_group": grp_name,
            "n_features": int(len(cols)),
            "feature_columns": ", ".join(cols),
            "source_table": src_tbl,
            "availability_rule": rule,
            "holdout_origin_date": str(origin_ts.date()),
            "causal_cutoff_source_date": causal_iso_map[grp_name],
            "max_source_date_at_holdout_origin": max_date_map[grp_name],
            "invariance_verified": inv_ok,
        })

    checks_df = pd.DataFrame(rows)
    if save_outputs:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        checks_df.to_csv(PROCESSED_DATA_DIR / "origin_checks.csv", index=False, encoding="utf-8-sig")
    return checks_df
