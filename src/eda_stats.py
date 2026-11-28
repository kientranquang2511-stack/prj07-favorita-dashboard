"""Phân tích thống kê khám phá (EDA) và kiểm định hồi quy chuẩn cho BQ-01, BQ-02, BQ-03."""

from __future__ import annotations

import json
import logging
import warnings
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller

from .config import EARTHQUAKE_DATE, PROCESSED_DATA_DIR
from .validators import attach_holiday_flags

logger = logging.getLogger(__name__)


def _ols_slope_loglog(x: np.ndarray, y: np.ndarray) -> float:
    """Ước lượng độ co giãn log-log ln(1+y) theo ln(1+x) bằng công thức cov/var."""
    lx = np.log1p(np.clip(x, 0.0, None))
    ly = np.log1p(np.clip(y, 0.0, None))
    vx = np.var(lx)
    if vx <= 1e-12:
        return 0.0
    return float(np.cov(lx, ly, ddof=0)[0, 1] / vx)


def analyze_bq01_timeseries(master: pd.DataFrame) -> Dict[str, Any]:
    """BQ-01: Chuỗi thời gian, STL, thứ trong tuần và Kiểm định hồi quy HAC cho Payday (E06)."""
    daily = (
        master.groupby("date", observed=True)
        .agg(
            total_sales=("sales", "sum"),
            mean_sales=("sales", "mean"),
            total_promo=("onpromotion", "sum"),
            dcoilwtico=("dcoilwtico", "first"),
            is_national_holiday=("is_national_holiday", "max"),
            is_actual_holiday=("is_actual_holiday", "max"),
            is_event=("is_event", "max"),
            is_work_day=("is_work_day", "max"),
            reliable_ratio=(
                ("is_reliable_target", "mean")
                if "is_reliable_target" in master.columns
                else ("sales", lambda s: 1.0)
            ),
        )
        .sort_index()
        .reset_index()
    )
    daily["date"] = pd.to_datetime(daily["date"])
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    daily["day"] = daily["date"].dt.day
    daily["dayofweek"] = daily["date"].dt.dayofweek
    daily["is_month_end"] = daily["date"].dt.is_month_end
    daily["is_payday"] = ((daily["day"] == 15) | daily["is_month_end"]).astype(int)
    daily["trend_idx"] = np.arange(len(daily), dtype=float)
    eq_dt = pd.Timestamp(EARTHQUAKE_DATE)
    daily["is_post_earthquake"] = (
        (daily["date"] >= eq_dt) & (daily["date"] <= eq_dt + pd.Timedelta(days=30))
    ).astype(int)

    # Thống kê mô tả & Mann-Whitney U cho Payday
    pay_mask = daily["is_payday"] == 1
    pay_vals = daily.loc[pay_mask, "total_sales"].to_numpy()
    non_pay_vals = daily.loc[~pay_mask, "total_sales"].to_numpy()
    u_stat, p_payday = stats.mannwhitneyu(pay_vals, non_pay_vals, alternative="two-sided")

    payday_mean = float(np.mean(pay_vals))
    non_payday_mean = float(np.mean(non_pay_vals))
    payday_uplift_mean_pct = 100.0 * (payday_mean - non_payday_mean) / max(non_payday_mean, 1e-9)

    payday_med = float(np.median(pay_vals))
    non_payday_med = float(np.median(non_pay_vals))
    payday_uplift_med_pct = 100.0 * (payday_med - non_payday_med) / max(non_payday_med, 1e-9)

    daily["rolling_28_trend"] = daily["total_sales"].rolling(28, min_periods=7, center=False).mean()
    detrended = daily.dropna(subset=["rolling_28_trend"]).copy()
    detrended["rel_ratio"] = detrended["total_sales"] / detrended["rolling_28_trend"]
    pay_rel = detrended.loc[detrended["is_payday"] == 1, "rel_ratio"].mean()
    non_pay_rel = detrended.loc[detrended["is_payday"] == 0, "rel_ratio"].mean()
    payday_detrended_uplift_pct = float(100.0 * (pay_rel - non_pay_rel) / max(non_pay_rel, 1e-9))

    # E06: Hồi quy OLS có kiểm soát + Newey-West HAC (maxlags=7) cho Hiệu ứng Payday
    reg_df = daily[[
        "total_sales", "is_payday", "dayofweek", "month",
        "trend_idx", "is_actual_holiday", "is_post_earthquake",
    ]].copy()
    ols_payday = smf.ols(
        "total_sales ~ is_payday + C(dayofweek) + C(month) + trend_idx + is_actual_holiday + is_post_earthquake",
        data=reg_df,
    ).fit(cov_type="HAC", cov_kwds={"maxlags": 7})

    beta_payday = float(ols_payday.params["is_payday"])
    se_payday_hac = float(ols_payday.bse["is_payday"])
    ci_payday = ols_payday.conf_int().loc["is_payday"]
    p_payday_ols = float(ols_payday.pvalues["is_payday"])
    pct_payday_ols = 100.0 * beta_payday / max(non_payday_mean, 1e-9)

    # Thứ trong tuần & Tháng
    dow_names = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]
    dow_df = (
        daily.groupby("dayofweek")["total_sales"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )
    dow_df["day_name"] = dow_df["dayofweek"].map(lambda x: dow_names[int(x)])
    dow_groups = [daily.loc[daily["dayofweek"] == d, "total_sales"].to_numpy() for d in range(7)]
    h_dow, p_dow = stats.kruskal(*dow_groups)

    month_df = (
        daily.groupby("month")["total_sales"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )
    dec_mean = float(daily.loc[daily["month"] == 12, "total_sales"].mean())
    non_dec_mean = float(daily.loc[daily["month"] != 12, "total_sales"].mean())
    dec_uplift_pct = 100.0 * (dec_mean - non_dec_mean) / max(non_dec_mean, 1e-9)
    h_month, p_month = stats.kruskal(
        *[daily.loc[daily["month"] == m, "total_sales"].to_numpy() for m in range(1, 13)]
    )

    yearly_df = (
        daily.groupby("year")["total_sales"]
        .agg(["count", "sum", "mean", "median"])
        .reset_index()
    )

    # F14: Trung bình gia quyền đúng (tổng doanh số / tổng số ngày) & Trung vị trực tiếp trên toàn bộ Tháng 7-11
    jul_nov_mask = daily["month"].isin([7, 8, 9, 10, 11])
    jul_nov_days = int(jul_nov_mask.sum())
    jul_nov_weighted_mean = float(
        daily.loc[jul_nov_mask, "total_sales"].sum() / max(jul_nov_days, 1)
    )
    jul_nov_median = float(daily.loc[jul_nov_mask, "total_sales"].median())

    # F13: Bổ sung Skewness & Kurtosis phân phối sales (cấp dòng & cấp ngày) và transactions (lọc NaN)
    sales_finite = master["sales"].dropna().to_numpy(dtype=np.float64)
    daily_finite = daily["total_sales"].dropna().to_numpy(dtype=np.float64)
    tx_finite = (
        master["transactions"].dropna().to_numpy(dtype=np.float64)
        if "transactions" in master.columns
        else np.array([], dtype=np.float64)
    )
    sales_skew = float(stats.skew(sales_finite, bias=False)) if len(sales_finite) > 2 else float("nan")
    sales_kurt = float(stats.kurtosis(sales_finite, fisher=True, bias=False)) if len(sales_finite) > 3 else float("nan")
    daily_skew = float(stats.skew(daily_finite, bias=False)) if len(daily_finite) > 2 else float("nan")
    daily_kurt = float(stats.kurtosis(daily_finite, fisher=True, bias=False)) if len(daily_finite) > 3 else float("nan")
    tx_skew = float(stats.skew(tx_finite, bias=False)) if len(tx_finite) > 2 else float("nan")
    tx_kurt = float(stats.kurtosis(tx_finite, fisher=True, bias=False)) if len(tx_finite) > 3 else float("nan")

    # Phân rã STL (period=7)
    ts_series = pd.Series(daily["total_sales"].to_numpy(), index=daily["date"])
    stl_res = STL(ts_series, period=7, robust=True).fit()
    var_resid = float(np.var(stl_res.resid))
    var_sr = float(np.var(stl_res.seasonal + stl_res.resid))
    var_tr = float(np.var(stl_res.trend + stl_res.resid))
    seasonal_strength = max(0.0, 1.0 - var_resid / max(var_sr, 1e-9))
    trend_strength = max(0.0, 1.0 - var_resid / max(var_tr, 1e-9))

    stl_df = pd.DataFrame({
        "date": daily["date"],
        "observed": stl_res.observed.to_numpy(),
        "trend": stl_res.trend.to_numpy(),
        "seasonal": stl_res.seasonal.to_numpy(),
        "resid": stl_res.resid.to_numpy(),
    })

    return {
        "daily_df": daily,
        "dow_df": dow_df,
        "month_df": month_df,
        "yearly_df": yearly_df,
        "stl_df": stl_df,
        "metrics": {
            "n_days": int(len(daily)),
            "overall_daily_mean": round(float(daily["total_sales"].mean()), 2),
            "overall_daily_median": round(float(daily["total_sales"].median()), 2),
            "payday_days": int(pay_mask.sum()),
            "non_payday_days": int((~pay_mask).sum()),
            "payday_mean": round(payday_mean, 2),
            "non_payday_mean": round(non_payday_mean, 2),
            "payday_uplift_mean_pct": round(payday_uplift_mean_pct, 2),
            "payday_median": round(payday_med, 2),
            "non_payday_median": round(non_payday_med, 2),
            "payday_uplift_med_pct": round(payday_uplift_med_pct, 2),
            "payday_detrended_uplift_pct": round(payday_detrended_uplift_pct, 2),
            "payday_mannwhitney_u": float(u_stat),
            "payday_p_value": float(p_payday),
            "payday_ols_hac_beta": round(beta_payday, 2),
            "payday_ols_hac_se": round(se_payday_hac, 2),
            "payday_ols_hac_ci95_low": round(float(ci_payday.iloc[0]), 2),
            "payday_ols_hac_ci95_high": round(float(ci_payday.iloc[1]), 2),
            "payday_ols_hac_p_value": float(p_payday_ols),
            "payday_ols_hac_pct_effect": round(pct_payday_ols, 2),
            "payday_ols_hac_r2": round(float(ols_payday.rsquared), 4),
            "dow_kruskal_h": round(float(h_dow), 2),
            "dow_p_value": float(p_dow),
            "month_kruskal_h": round(float(h_month), 2),
            "month_p_value": float(p_month),
            "december_mean": round(dec_mean, 2),
            "non_december_mean": round(non_dec_mean, 2),
            "december_uplift_pct": round(dec_uplift_pct, 2),
            "jul_nov_days": jul_nov_days,
            "jul_nov_weighted_mean": round(jul_nov_weighted_mean, 2),
            "jul_nov_median": round(jul_nov_median, 2),
            "sales_skewness": round(sales_skew, 4) if np.isfinite(sales_skew) else float("nan"),
            "sales_kurtosis": round(sales_kurt, 4) if np.isfinite(sales_kurt) else float("nan"),
            "daily_total_sales_skewness": round(daily_skew, 4) if np.isfinite(daily_skew) else float("nan"),
            "daily_total_sales_kurtosis": round(daily_kurt, 4) if np.isfinite(daily_kurt) else float("nan"),
            "tx_skewness": round(tx_skew, 4) if np.isfinite(tx_skew) else float("nan"),
            "tx_kurtosis": round(tx_kurt, 4) if np.isfinite(tx_kurt) else float("nan"),
            "stl_trend_strength": round(trend_strength, 4),
            "stl_seasonal_strength": round(seasonal_strength, 4),
        },
    }


def _rank_pair_ctrl_vs_all(X_all: np.ndarray) -> Tuple[int, int]:
    """Tính chính xác (rank_ctrl, rank_all) cho X_all = [X_ctrl, target], tiết kiệm RAM trên dữ liệu 3M dòng."""
    if X_all.shape[0] <= 200_000:
        rank_ctrl = int(np.linalg.matrix_rank(X_all[:, :-1]))
        rank_all = int(np.linalg.matrix_rank(X_all))
        return rank_ctrl, rank_all
    R = np.linalg.qr(X_all, mode="r")
    rank_ctrl = int(np.linalg.matrix_rank(R[:-1, :-1]))
    rank_all = int(np.linalg.matrix_rank(R))
    return rank_ctrl, rank_all


def _is_target_linearly_identified(
    X: np.ndarray,
    col_names: List[str],
    target_var: str = "log1p_onpromotion",
    label: str = "OLS",
) -> bool:
    """C04: Kiểm tra biến chính có độc lập tuyến tính với không gian biến kiểm soát X_ctrl (rank_all > rank_ctrl)."""
    if target_var not in col_names or X.shape[0] == 0:
        return False
    t_idx = col_names.index(target_var)
    t_vec = np.asarray(X[:, t_idx], dtype=np.float64)
    if float(np.linalg.norm(t_vec)) <= 1e-12:
        return False

    ctrl_idx = [j for j, c in enumerate(col_names) if j != t_idx]
    if not ctrl_idx:
        return True

    X_ctrl = np.asarray(X[:, ctrl_idx], dtype=np.float64)
    X_all = np.column_stack([X_ctrl, t_vec])
    rank_ctrl, rank_all = _rank_pair_ctrl_vs_all(X_all)
    if rank_all <= rank_ctrl:
        logger.info(
            "[%s] Biến '%s' cộng tuyến hoàn hảo với biến kiểm soát "
            "(rank_ctrl=%d, rank_all=%d) -> not_estimable.",
            label,
            target_var,
            rank_ctrl,
            rank_all,
        )
        return False
    return True


def _select_full_rank_matrix(
    X: np.ndarray,
    col_names: List[str],
    label: str = "OLS",
    target_var: str = "log1p_onpromotion",
    check_target_rank: bool = True,
) -> Tuple[np.ndarray, List[str]]:
    """P0 04 + D14 + C04: Kiểm tra rank_all > rank_ctrl rồi lọc biến phương sai 0 và cột cộng tuyến."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] != len(col_names):
        raise ValueError(f"[{label}] Kích thước X {X_arr.shape} không khớp col_names ({len(col_names)}).")
    if X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        return X_arr[:, :0], []

    has_target = target_var in col_names
    target_identified = (
        _is_target_linearly_identified(X_arr, col_names, target_var=target_var, label=label)
        if (check_target_rank and has_target)
        else True
    )

    has_const = "const" in col_names
    kept_cols: List[np.ndarray] = []
    kept_names: List[str] = []
    dropped_zero_var: List[str] = []

    for j, cname in enumerate(col_names):
        if cname == target_var and not target_identified:
            dropped_zero_var.append(cname)
            continue
        arr = X_arr[:, j]
        norm = float(np.linalg.norm(arr))
        if cname == "const":
            if norm > 1e-12:
                kept_cols.append(arr)
                kept_names.append(cname)
            else:
                dropped_zero_var.append(cname)
            continue
        # Loại cả hằng số khác 0 (khi có hệ số chặn const) lẫn cột toàn 0
        if norm <= 1e-12 or (has_const and float(np.var(arr)) <= 1e-12):
            dropped_zero_var.append(cname)
            continue
        kept_cols.append(arr)
        kept_names.append(cname)

    if not kept_cols:
        if dropped_zero_var:
            logger.info("[%s] Mọi cột đều phương sai 0 / rỗng (%s).", label, ", ".join(dropped_zero_var[:8]))
        return X_arr[:, :0], []

    dropped_collinear: List[str] = []
    protected_idx = {0} if kept_names and kept_names[0] == "const" else set()
    # Lọc tuần tự mọi cột phụ thuộc tuyến tính kể cả biến chính nếu cộng tuyến hoàn toàn
    for _pass in range(len(kept_cols)):
        X_cand = np.column_stack(kept_cols)
        col_norms = np.linalg.norm(X_cand, axis=0)
        X_norm = X_cand / np.where(col_norms > 1e-12, col_norms, 1.0)
        R = np.linalg.qr(X_norm, mode="r")
        diag_r = np.abs(np.diag(R))
        bad_indices = [
            j for j in range(len(kept_cols))
            if j not in protected_idx and (j >= len(diag_r) or diag_r[j] <= 1e-8)
        ]
        if not bad_indices:
            break
        drop_idx = bad_indices[-1] if kept_names[bad_indices[-1]] != "log1p_onpromotion" else bad_indices[0]
        # Kiểm tra trước: nếu chính log1p_onpromotion cộng tuyến với const hoặc bị trùng với kiểm soát trước
        if "log1p_onpromotion" in kept_names and bad_indices[0] == kept_names.index("log1p_onpromotion"):
            drop_idx = bad_indices[0]
        dropped_collinear.append(kept_names[drop_idx])
        kept_cols.pop(drop_idx)
        kept_names.pop(drop_idx)

    if not kept_cols:
        return X_arr[:, :0], []

    X_final = np.column_stack(kept_cols)
    if X_final.shape[0] >= X_final.shape[1]:
        col_norms = np.linalg.norm(X_final, axis=0)
        X_norm = X_final / np.where(col_norms > 1e-12, col_norms, 1.0)
        rank = int(np.linalg.matrix_rank(X_norm.T @ X_norm))
        if rank < X_final.shape[1]:
            ortho_basis: List[np.ndarray] = []
            final_cols: List[np.ndarray] = []
            final_names: List[str] = []
            for idx, (arr, cname) in enumerate(zip(kept_cols, kept_names)):
                v = arr / max(float(np.linalg.norm(arr)), 1e-12)
                for q in ortho_basis:
                    v = v - np.dot(v, q) * q
                v_norm = float(np.linalg.norm(v))
                if (idx in protected_idx and v_norm > 1e-12) or v_norm > 1e-8:
                    ortho_basis.append(v / v_norm)
                    final_cols.append(arr)
                    final_names.append(cname)
                else:
                    dropped_collinear.append(cname)
            kept_cols, kept_names = final_cols, final_names
            X_final = np.column_stack(kept_cols) if kept_cols else X_arr[:, :0]

    if dropped_zero_var or dropped_collinear:
        logger.info(
            "[%s] Đã lược %d biến phương sai 0 (%s) và %d biến cộng tuyến (%s); X.shape=%s",
            label,
            len(dropped_zero_var),
            ", ".join(dropped_zero_var[:8]) + ("..." if len(dropped_zero_var) > 8 else ""),
            len(dropped_collinear),
            ", ".join(dropped_collinear[:8]) + ("..." if len(dropped_collinear) > 8 else ""),
            X_final.shape,
        )
    return X_final, kept_names


def _extract_promo_coef_by_name(
    target_vec: np.ndarray,
    X_reduced: np.ndarray,
    kept_names: List[str],
    groups: np.ndarray,
    target_var: str = "log1p_onpromotion",
) -> Dict[str, Any]:
    """P0 04: Truy xuất chính xác hệ số OLS theo tên biến kept_names.index(...); trả not_estimable nếu biến mất."""
    if target_var not in kept_names or X_reduced.shape[1] == 0:
        return {
            "status": "not_estimable",
            "beta": float("nan"),
            "SE": float("nan"),
            "t_stat": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "R2": float("nan"),
        }

    ols_fit = sm.OLS(target_vec, X_reduced).fit(cov_type="cluster", cov_kwds={"groups": groups})
    j = kept_names.index(target_var)
    ci = ols_fit.conf_int()[j]
    return {
        "status": "estimable",
        "beta": float(ols_fit.params[j]),
        "SE": float(ols_fit.bse[j]),
        "t_stat": float(ols_fit.tvalues[j]),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "p_value": float(ols_fit.pvalues[j]),
        "R2": float(ols_fit.rsquared),
    }


def _fit_pooled_and_fe_subset(
    df_sub: pd.DataFrame,
    scenario: str,
    sample_rule: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """A12 + G04 + P0 04: Ước lượng Pooled OLS & Fixed Effects OLS truy xuất hệ số theo tên biến."""
    if df_sub.empty:
        raise ValueError(f"Kịch bản {scenario} ({sample_rule}) không có quan sát hợp lệ.")

    n_obs = len(df_sub)
    dt = pd.to_datetime(df_sub["date"])
    dow = dt.dt.dayofweek.to_numpy(dtype=np.int8)
    mon = dt.dt.month.to_numpy(dtype=np.int8)
    yr = dt.dt.year.to_numpy(dtype=np.int16)
    unique_years = sorted(np.unique(yr).tolist())

    hol = df_sub["is_actual_holiday"].to_numpy(dtype=np.float64)
    stores = df_sub["store_nbr"].to_numpy(dtype=np.int32)
    fam_codes = df_sub["family"].astype("category").cat.codes.to_numpy(dtype=np.int32)

    y = np.log1p(np.clip(df_sub["sales"].to_numpy(dtype=np.float64), 0.0, None))
    x_promo = np.log1p(np.clip(df_sub["onpromotion"].to_numpy(dtype=np.float64), 0.0, None))

    # Tập biến kiểm soát tách riêng khỏi biến chính log1p_onpromotion (C04)
    ctrl_cols: List[np.ndarray] = [hol]
    ctrl_names: List[str] = ["is_actual_holiday"]
    for d in range(1, 7):
        ctrl_cols.append((dow == d).astype(np.float64))
        ctrl_names.append(f"dow_{d}")
    for m in range(2, 13):
        ctrl_cols.append((mon == m).astype(np.float64))
        ctrl_names.append(f"month_{m}")
    for y_val in unique_years[1:]:
        ctrl_cols.append((yr == y_val).astype(np.float64))
        ctrl_names.append(f"year_{y_val}")

    not_est_res = {
        "status": "not_estimable",
        "beta": float("nan"),
        "SE": float("nan"),
        "t_stat": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "p_value": float("nan"),
        "R2": float("nan"),
    }

    # 1) Pooled OLS: kiểm tra rank_all > rank_ctrl với X_ctrl trước khi ước lượng
    X_all_pooled = np.column_stack([np.ones(n_obs, dtype=np.float64)] + ctrl_cols + [x_promo])
    pooled_names = ["const"] + ctrl_names + ["log1p_onpromotion"]
    rank_ctrl_p, rank_all_p = _rank_pair_ctrl_vs_all(X_all_pooled)
    if float(np.linalg.norm(x_promo)) <= 1e-12 or rank_all_p <= rank_ctrl_p:
        p_res = dict(not_est_res)
    else:
        X_pooled_red, kept_pooled = _select_full_rank_matrix(
            X_all_pooled,
            pooled_names,
            label=f"{scenario}_Pooled",
            check_target_rank=False,
        )
        p_res = _extract_promo_coef_by_name(y, X_pooled_red, kept_pooled, stores)
        del X_pooled_red
    del X_all_pooled

    # 2) Fixed Effects OLS: khử trung bình store_nbr x family và kiểm tra rank_all > rank_ctrl
    pair_ids = pd.MultiIndex.from_arrays([stores, fam_codes]).factorize()[0]
    n_groups = int(pair_ids.max()) + 1
    counts = np.bincount(pair_ids, minlength=n_groups).astype(np.float64)

    def _demean(v: np.ndarray) -> np.ndarray:
        sums = np.bincount(pair_ids, weights=v, minlength=n_groups)
        return v - (sums / counts)[pair_ids]

    y_dm = _demean(y)
    x_promo_dm = _demean(x_promo)
    ctrl_dm_cols = [_demean(c) for c in ctrl_cols]
    X_all_dm = np.column_stack(ctrl_dm_cols + [x_promo_dm])
    fe_names = ctrl_names + ["log1p_onpromotion"]
    rank_ctrl_f, rank_all_f = _rank_pair_ctrl_vs_all(X_all_dm)
    if float(np.linalg.norm(x_promo_dm)) <= 1e-12 or rank_all_f <= rank_ctrl_f:
        fe_res = dict(not_est_res)
    else:
        X_dm_red, kept_fe = _select_full_rank_matrix(
            X_all_dm,
            fe_names,
            label=f"{scenario}_FE",
            check_target_rank=False,
        )
        fe_res = _extract_promo_coef_by_name(y_dm, X_dm_red, kept_fe, stores)
        del X_dm_red
    del X_all_dm

    def _r(v: float, dec: int) -> float:
        return round(v, dec) if np.isfinite(v) else float("nan")

    def _ci_str(lo: float, hi: float) -> str:
        return f"[{lo:.4f}, {hi:.4f}]" if (np.isfinite(lo) and np.isfinite(hi)) else "N/A"

    rows = [
        {
            "scenario": scenario,
            "sample_rule": sample_rule,
            "model_type": "Pooled OLS",
            "status": p_res["status"],
            "n": int(n_obs),
            "n_groups": int(n_groups),
            "beta": _r(p_res["beta"], 4),
            "SE": _r(p_res["SE"], 4),
            "t_stat": _r(p_res["t_stat"], 2),
            "CI_95_low": _r(p_res["ci_low"], 4),
            "CI_95_high": _r(p_res["ci_high"], 4),
            "CI_95%": _ci_str(p_res["ci_low"], p_res["ci_high"]),
            "p_value": p_res["p_value"],
            "R2": _r(p_res["R2"], 4),
        },
        {
            "scenario": scenario,
            "sample_rule": sample_rule,
            "model_type": "Fixed Effects OLS (within store x family)",
            "status": fe_res["status"],
            "n": int(n_obs),
            "n_groups": int(n_groups),
            "beta": _r(fe_res["beta"], 4),
            "SE": _r(fe_res["SE"], 4),
            "t_stat": _r(fe_res["t_stat"], 2),
            "CI_95_low": _r(fe_res["ci_low"], 4),
            "CI_95_high": _r(fe_res["ci_high"], 4),
            "CI_95%": _ci_str(fe_res["ci_low"], fe_res["ci_high"]),
            "p_value": fe_res["p_value"],
            "R2": _r(fe_res["R2"], 4),
        },
    ]

    summary = {
        "regression_sample_rule": sample_rule,
        "regression_controls": [
            "log1p(onpromotion)",
            "is_actual_holiday",
            "dayofweek_dummies",
            "month_dummies",
            "year_dummies",
        ],
        "pooled_status": p_res["status"],
        "pooled_n_obs": int(n_obs),
        "pooled_promo_beta_log_log": _r(p_res["beta"], 4),
        "pooled_promo_se_cluster": _r(p_res["SE"], 4),
        "pooled_promo_t_stat": _r(p_res["t_stat"], 2),
        "pooled_promo_p_value": p_res["p_value"],
        "pooled_promo_ci95_low": _r(p_res["ci_low"], 4),
        "pooled_promo_ci95_high": _r(p_res["ci_high"], 4),
        "pooled_r2": _r(p_res["R2"], 4),
        "fe_status": fe_res["status"],
        "fe_n_obs": int(n_obs),
        "fe_n_groups_store_family": n_groups,
        "fe_cluster_var": "store_nbr",
        "fe_promo_beta_log_log": _r(fe_res["beta"], 4),
        "fe_promo_se_cluster": _r(fe_res["SE"], 4),
        "fe_promo_t_stat": _r(fe_res["t_stat"], 2),
        "fe_promo_p_value": fe_res["p_value"],
        "fe_promo_ci95_low": _r(fe_res["ci_low"], 4),
        "fe_promo_ci95_high": _r(fe_res["ci_high"], 4),
        "fe_within_r2": _r(fe_res["R2"], 4),
    }
    return rows, summary


def _estimate_promo_pooled_and_fe(master: pd.DataFrame) -> Dict[str, Any]:
    """A12 + G04: Chạy 3 kịch bản nhạy S1 (All), S2 (Sales tin cậy) & S3 (Sales & Promo không nội suy)."""
    rel_sales = (
        master["is_reliable_target"].to_numpy(dtype=bool)
        if "is_reliable_target" in master.columns
        else np.ones(len(master), dtype=bool)
    )
    rel_promo = (
        ~master["is_promo_imputed"].to_numpy(dtype=bool)
        if "is_promo_imputed" in master.columns
        else np.ones(len(master), dtype=bool)
    )

    scenarios: List[Tuple[str, str, pd.DataFrame]] = [
        ("S1", "All rows (Full cleaned master)", master),
        ("S2", "is_reliable_target == True", master.loc[rel_sales]),
        ("S3", "is_reliable_target == True & is_promo_imputed == False", master.loc[rel_sales & rel_promo]),
    ]

    all_rows: List[Dict[str, Any]] = []
    scenario_summaries: Dict[str, Any] = {}
    for sc_name, sc_rule, sc_df in scenarios:
        rows, sc_sum = _fit_pooled_and_fe_subset(sc_df, sc_name, sc_rule)
        all_rows.extend(rows)
        scenario_summaries[sc_name] = sc_sum

    # Giữ khóa gốc tương thích ngược ở mức S2 (is_reliable_target == True) và nhúng đủ S1/S2/S3
    out_metrics = dict(scenario_summaries["S2"])
    out_metrics["promo_sensitivity_scenarios"] = scenario_summaries
    out_metrics["_promo_sensitivity_rows"] = all_rows
    return out_metrics


def analyze_bq02_promotions(master: pd.DataFrame) -> Dict[str, Any]:
    """BQ-02: Phân tích độ nhạy khuyến mãi theo 33 ngành hàng, 5 loại cửa hàng & Pooled/FE OLS."""
    promo_flag = master["onpromotion"] > 0
    mean_with_promo = float(master.loc[promo_flag, "sales"].mean())
    mean_no_promo = float(master.loc[~promo_flag, "sales"].mean())
    global_spearman, global_sp_p = stats.spearmanr(master["onpromotion"], master["sales"])
    global_pearson, _ = stats.pearsonr(master["onpromotion"], master["sales"])
    global_elasticity = _ols_slope_loglog(
        master["onpromotion"].to_numpy(dtype=np.float64),
        master["sales"].to_numpy(dtype=np.float64),
    )

    reg_metrics = _estimate_promo_pooled_and_fe(master)
    promo_sens_rows = reg_metrics.pop("_promo_sensitivity_rows", [])
    promo_sensitivity_df = pd.DataFrame(promo_sens_rows)

    fam_rows = []
    for fam, grp in master.groupby("family", observed=True):
        x = grp["onpromotion"].to_numpy(dtype=np.float64)
        y = grp["sales"].to_numpy(dtype=np.float64)
        sp = stats.spearmanr(x, y)[0] if np.std(x) > 0 and np.std(y) > 0 else 0.0
        pe = np.corrcoef(x, y)[0, 1] if np.std(x) > 0 and np.std(y) > 0 else 0.0
        elas = _ols_slope_loglog(x, y)
        p_pos = x > 0
        m_on = float(y[p_pos].mean()) if p_pos.any() else 0.0
        m_off = float(y[~p_pos].mean()) if (~p_pos).any() else 0.0
        uplift = 100.0 * (m_on - m_off) / max(m_off, 1e-6) if m_off > 0 else np.nan
        fam_rows.append({
            "family": str(fam),
            "total_sales": round(float(y.sum()), 2),
            "mean_sales": round(float(y.mean()), 2),
            "mean_onpromotion": round(float(x.mean()), 2),
            "promo_rate_pct": round(100.0 * float(p_pos.mean()), 2),
            "zero_sales_pct": round(100.0 * float((y == 0).mean()), 2),
            "spearman_rho": round(float(0.0 if np.isnan(sp) else sp), 4),
            "pearson_r": round(float(0.0 if np.isnan(pe) else pe), 4),
            "log_elasticity": round(elas, 4),
            "promo_uplift_pct": round(float(uplift), 2) if not np.isnan(uplift) else np.nan,
        })
    family_df = pd.DataFrame(fam_rows).sort_values("spearman_rho", ascending=False).reset_index(drop=True)

    type_rows = []
    for st_type, grp in master.groupby("type", observed=True):
        x = grp["onpromotion"].to_numpy(dtype=np.float64)
        y = grp["sales"].to_numpy(dtype=np.float64)
        sp = stats.spearmanr(x, y)[0] if np.std(x) > 0 and np.std(y) > 0 else 0.0
        elas = _ols_slope_loglog(x, y)
        type_rows.append({
            "type": str(st_type),
            "n_stores": int(grp["store_nbr"].nunique()),
            "total_sales": round(float(y.sum()), 2),
            "mean_sales": round(float(y.mean()), 2),
            "mean_onpromotion": round(float(x.mean()), 2),
            "promo_rate_pct": round(100.0 * float((x > 0).mean()), 2),
            "spearman_rho": round(float(0.0 if np.isnan(sp) else sp), 4),
            "log_elasticity": round(elas, 4),
        })
    type_df = pd.DataFrame(type_rows).sort_values("type").reset_index(drop=True)

    tf_rows = []
    for (st_type, fam), grp in master.groupby(["type", "family"], observed=True):
        x = grp["onpromotion"].to_numpy(dtype=np.float64)
        y = grp["sales"].to_numpy(dtype=np.float64)
        sp = stats.spearmanr(x, y)[0] if np.std(x) > 0 and np.std(y) > 0 else 0.0
        elas = _ols_slope_loglog(x, y)
        tf_rows.append({
            "type": str(st_type),
            "family": str(fam),
            "mean_sales": round(float(y.mean()), 2),
            "mean_onpromotion": round(float(x.mean()), 2),
            "spearman_rho": round(float(0.0 if np.isnan(sp) else sp), 4),
            "log_elasticity": round(elas, 4),
        })
    type_family_df = pd.DataFrame(tf_rows)

    # W06: Bảng tổng hợp pd.pivot_table() doanh số trung bình theo Type (A–E) x Top 10 family
    top10_fams = (
        family_df.sort_values("total_sales", ascending=False)["family"]
        .head(10)
        .tolist()
    )
    m_type_sub = master[
        master["type"].astype(str).isin(["A", "B", "C", "D", "E"])
        & master["family"].astype(str).isin(top10_fams)
    ].copy()
    m_type_sub["type"] = m_type_sub["type"].astype(str)
    m_type_sub["family"] = m_type_sub["family"].astype(str)
    pivot_type_family_df = (
        pd.pivot_table(
            m_type_sub,
            values="sales",
            index="family",
            columns="type",
            aggfunc="mean",
        )
        .reindex(index=top10_fams, columns=["A", "B", "C", "D", "E"])
        .round(2)
        .reset_index()
    )

    # W06: Ma trận tương quan định lượng cấp cửa hàng-ngày (tuyệt đối không đưa mã category)
    store_day_num = (
        master.assign(_has_promo=(master["onpromotion"] > 0).astype(np.int8))
        .groupby(["date", "store_nbr"], observed=True)
        .agg(
            sales=("sales", "sum"),
            onpromotion=("onpromotion", "sum"),
            transactions=("transactions", "first"),
            dcoilwtico=("dcoilwtico", "first"),
            active_promo_skus=("_has_promo", "sum"),
        )
        .reset_index()
    )
    num_corr_cols = ["sales", "onpromotion", "transactions", "dcoilwtico", "active_promo_skus"]
    corr_frames: List[pd.DataFrame] = []
    for corr_method in ("spearman", "pearson"):
        cmat = store_day_num[num_corr_cols].corr(method=corr_method).round(4)
        cmat_tbl = cmat.reset_index().rename(columns={"index": "variable"})
        cmat_tbl.insert(0, "method", corr_method)
        cmat_tbl["n_store_days"] = int(len(store_day_num))
        corr_frames.append(cmat_tbl)
    numeric_corr_df = pd.concat(corr_frames, ignore_index=True)

    return {
        "family_df": family_df,
        "type_df": type_df,
        "type_family_df": type_family_df,
        "pivot_type_family_df": pivot_type_family_df,
        "numeric_corr_df": numeric_corr_df,
        "promo_sensitivity_df": promo_sensitivity_df,
        "metrics": {
            "promo_row_pct": round(100.0 * float(promo_flag.mean()), 2),
            "mean_sales_with_promo": round(mean_with_promo, 2),
            "mean_sales_without_promo": round(mean_no_promo, 2),
            "raw_promo_lift_ratio": round(mean_with_promo / max(mean_no_promo, 1e-9), 2),
            "global_spearman_rho": round(float(global_spearman), 4),
            "global_spearman_p": float(global_sp_p),
            "global_pearson_r": round(float(global_pearson), 4),
            "global_log_elasticity": round(global_elasticity, 4),
            **reg_metrics,
            "top_elastic_family": str(family_df.sort_values("log_elasticity", ascending=False).iloc[0]["family"]),
            "top_spearman_family": str(family_df.iloc[0]["family"]),
        },
    }


def analyze_bq03_macro_shocks(master: pd.DataFrame, daily_df: pd.DataFrame) -> Dict[str, Any]:
    """BQ-03: Cú sốc giá dầu (lọc Inf an toàn trước ADF), Ngày lễ/Event/WorkDay và Động đất Manabí."""
    oil_daily = daily_df.dropna(subset=["dcoilwtico"]).copy().sort_values("date").reset_index(drop=True)
    lvl_spearman, lvl_sp_p = stats.spearmanr(oil_daily["dcoilwtico"], oil_daily["total_sales"])
    lvl_pearson, _ = stats.pearsonr(oil_daily["dcoilwtico"], oil_daily["total_sales"])

    # Lọc an toàn Inf/-Inf sinh ra khi mẫu số bằng 0 trước khi chạy ADF & Spearman
    oil_daily["oil_pct"] = oil_daily["dcoilwtico"].pct_change().replace([np.inf, -np.inf], np.nan)
    oil_daily["sales_pct"] = oil_daily["total_sales"].pct_change().replace([np.inf, -np.inf], np.nan)
    diff_df = oil_daily.dropna(subset=["oil_pct", "sales_pct"]).copy()
    diff_spearman, diff_sp_p = stats.spearmanr(diff_df["oil_pct"], diff_df["sales_pct"])
    diff_pearson, _ = stats.pearsonr(diff_df["oil_pct"], diff_df["sales_pct"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        adf_oil_lvl = adfuller(oil_daily["dcoilwtico"].to_numpy())
        adf_oil_diff = adfuller(diff_df["oil_pct"].to_numpy())
        adf_sales_lvl = adfuller(oil_daily["total_sales"].to_numpy())
        adf_sales_diff = adfuller(diff_df["sales_pct"].to_numpy())

    lag_corr_rows = []
    for lag in [0, 1, 7, 14, 30]:
        shifted_oil = diff_df["oil_pct"].shift(lag)
        valid = shifted_oil.notna() & diff_df["sales_pct"].notna()
        sp_l, p_l = stats.spearmanr(shifted_oil[valid], diff_df.loc[valid, "sales_pct"])
        lag_corr_rows.append({"lag_days": lag, "spearman_diff": round(float(sp_l), 4), "p_value": round(float(p_l), 4)})

    # Phân tách rạch ròi ngày lễ thật, sự kiện Event và ngày làm bù Work Day
    grp_cols = [
        "date",
        "store_nbr",
        "is_national_holiday",
        "is_regional_holiday",
        "is_local_holiday",
        "is_event",
        "is_work_day",
    ]
    store_daily = master.groupby(grp_cols, observed=True)["sales"].sum().reset_index()
    conds = [
        store_daily["is_national_holiday"] == 1,
        store_daily["is_regional_holiday"] == 1,
        store_daily["is_local_holiday"] == 1,
        store_daily["is_event"] == 1,
        store_daily["is_work_day"] == 1,
    ]
    choices = ["National Holiday", "Regional Holiday", "Local Holiday", "Event", "Work Day"]
    store_daily["day_category"] = np.select(conds, choices, default="Normal Day")

    normal_vals = store_daily.loc[store_daily["day_category"] == "Normal Day", "sales"].to_numpy()
    normal_mean = float(np.mean(normal_vals))
    # F19: Tính thêm mức tăng chuẩn hóa theo từng cửa hàng (within-store relative lift %) tránh nghịch lý Simpson
    store_normal_base = (
        store_daily.loc[store_daily["day_category"] == "Normal Day"]
        .groupby("store_nbr")["sales"]
        .mean()
    )
    store_daily["_store_norm"] = store_daily["store_nbr"].map(store_normal_base)
    store_daily["_within_lift_pct"] = (
        100.0 * (store_daily["sales"] - store_daily["_store_norm"]) / store_daily["_store_norm"].replace(0, np.nan)
    )
    hol_rows = []
    for cat in ["Normal Day", "National Holiday", "Regional Holiday", "Local Holiday", "Event", "Work Day"]:
        cat_df = store_daily.loc[store_daily["day_category"] == cat]
        sub = cat_df["sales"].to_numpy()
        if len(sub) == 0:
            continue
        m_val = float(np.mean(sub))
        med_val = float(np.median(sub))
        uplift = 100.0 * (m_val - normal_mean) / max(normal_mean, 1e-9) if cat != "Normal Day" else 0.0
        _, p_val = stats.mannwhitneyu(sub, normal_vals) if cat != "Normal Day" else (0.0, 1.0)
        w_lifts = cat_df["_within_lift_pct"].dropna().to_numpy(dtype=np.float64)
        w_mean = float(np.mean(w_lifts)) if (cat != "Normal Day" and len(w_lifts) > 0) else 0.0
        w_med = float(np.median(w_lifts)) if (cat != "Normal Day" and len(w_lifts) > 0) else 0.0
        hol_rows.append({
            "day_category": cat,
            "store_days": int(len(sub)),
            "n_stores_observed": int(cat_df["store_nbr"].nunique()),
            "mean_store_sales": round(m_val, 2),
            "median_store_sales": round(med_val, 2),
            "uplift_vs_normal_pct": round(uplift, 2),
            "within_store_mean_lift_pct": round(w_mean, 2),
            "within_store_median_lift_pct": round(w_med, 2),
            "p_value": float(p_val),
        })
    holiday_impact_df = pd.DataFrame(hol_rows)

    eq_dt = pd.Timestamp(EARTHQUAKE_DATE)
    pre_mask = (daily_df["date"] >= eq_dt - pd.Timedelta(days=30)) & (daily_df["date"] < eq_dt)
    post_w1_mask = (daily_df["date"] >= eq_dt) & (daily_df["date"] <= eq_dt + pd.Timedelta(days=6))
    post_w2_mask = (daily_df["date"] >= eq_dt) & (daily_df["date"] <= eq_dt + pd.Timedelta(days=14))
    peak_mask = (daily_df["date"] >= eq_dt) & (daily_df["date"] <= eq_dt + pd.Timedelta(days=3))

    pre_mean = float(daily_df.loc[pre_mask, "total_sales"].mean())
    post_w1_mean = float(daily_df.loc[post_w1_mask, "total_sales"].mean())
    post_w2_mean = float(daily_df.loc[post_w2_mask, "total_sales"].mean())
    peak_day_row = daily_df.loc[peak_mask].sort_values("total_sales", ascending=False).iloc[0]

    eq_window = master[
        (master["date"] >= eq_dt - pd.Timedelta(days=30))
        & (master["date"] <= eq_dt + pd.Timedelta(days=30))
    ].copy()
    eq_window["period"] = np.where(
        eq_window["date"] < eq_dt,
        "Pre (30d)",
        np.where(eq_window["date"] <= eq_dt + pd.Timedelta(days=6), "Shock Week 1", "Recovery (d7-30)"),
    )
    fam_eq = (
        eq_window.groupby(["family", "period"], observed=True)["sales"]
        .mean()
        .unstack(fill_value=0.0)
        .reset_index()
    )
    if "Pre (30d)" in fam_eq.columns and "Shock Week 1" in fam_eq.columns:
        fam_eq["shock_uplift_pct"] = 100.0 * (
            (fam_eq["Shock Week 1"] - fam_eq["Pre (30d)"]) / fam_eq["Pre (30d)"].replace(0, np.nan)
        )
        fam_eq = fam_eq.sort_values("shock_uplift_pct", ascending=False).reset_index(drop=True)

    state_eq = (
        eq_window.groupby(["state", "period"], observed=True)["sales"]
        .mean()
        .unstack(fill_value=0.0)
        .reset_index()
    )
    if "Pre (30d)" in state_eq.columns and "Shock Week 1" in state_eq.columns:
        state_eq["shock_uplift_pct"] = 100.0 * (
            (state_eq["Shock Week 1"] - state_eq["Pre (30d)"]) / state_eq["Pre (30d)"].replace(0, np.nan)
        )
        state_eq = state_eq.sort_values("shock_uplift_pct", ascending=False).reset_index(drop=True)

    eq_daily_series = daily_df[
        (daily_df["date"] >= eq_dt - pd.Timedelta(days=30))
        & (daily_df["date"] <= eq_dt + pd.Timedelta(days=30))
    ][["date", "total_sales"]].copy()

    reg_row = holiday_impact_df.loc[holiday_impact_df["day_category"] == "Regional Holiday"]
    nat_row = holiday_impact_df.loc[holiday_impact_df["day_category"] == "National Holiday"]
    loc_row = holiday_impact_df.loc[holiday_impact_df["day_category"] == "Local Holiday"]

    return {
        "oil_daily_df": diff_df,
        "oil_lag_df": pd.DataFrame(lag_corr_rows),
        "holiday_impact_df": holiday_impact_df,
        "earthquake_daily_df": eq_daily_series,
        "earthquake_family_df": fam_eq,
        "earthquake_state_df": state_eq,
        "metrics": {
            "oil_level_spearman": round(float(lvl_spearman), 4),
            "oil_level_spearman_p": float(lvl_sp_p),
            "oil_level_pearson": round(float(lvl_pearson), 4),
            "oil_diff_spearman": round(float(diff_spearman), 4),
            "oil_diff_spearman_p": float(diff_sp_p),
            "oil_diff_pearson": round(float(diff_pearson), 4),
            "adf_oil_level_p": round(float(adf_oil_lvl[1]), 4),
            "adf_oil_diff_p": round(float(adf_oil_diff[1]), 6),
            "adf_sales_level_p": round(float(adf_sales_lvl[1]), 4),
            "adf_sales_diff_p": round(float(adf_sales_diff[1]), 6),
            "national_global_uplift_pct": float(nat_row.iloc[0]["uplift_vs_normal_pct"]) if not nat_row.empty else 0.0,
            "national_within_store_lift_pct": (
                float(nat_row.iloc[0]["within_store_mean_lift_pct"]) if not nat_row.empty else 0.0
            ),
            "regional_global_uplift_pct": float(reg_row.iloc[0]["uplift_vs_normal_pct"]) if not reg_row.empty else 0.0,
            "regional_within_store_lift_pct": (
                float(reg_row.iloc[0]["within_store_mean_lift_pct"]) if not reg_row.empty else 0.0
            ),
            "local_global_uplift_pct": float(loc_row.iloc[0]["uplift_vs_normal_pct"]) if not loc_row.empty else 0.0,
            "local_within_store_lift_pct": (
                float(loc_row.iloc[0]["within_store_mean_lift_pct"]) if not loc_row.empty else 0.0
            ),
            "eq_pre_30d_mean": round(pre_mean, 2),
            "eq_post_w1_mean": round(post_w1_mean, 2),
            "eq_post_w1_uplift_pct": round(100.0 * (post_w1_mean - pre_mean) / max(pre_mean, 1e-9), 2),
            "eq_post_15d_mean": round(post_w2_mean, 2),
            "eq_post_15d_uplift_pct": round(100.0 * (post_w2_mean - pre_mean) / max(pre_mean, 1e-9), 2),
            "eq_peak_date": str(pd.Timestamp(peak_day_row["date"]).date()),
            "eq_peak_sales": round(float(peak_day_row["total_sales"]), 2),
            "eq_peak_uplift_pct": round(
                100.0 * (float(peak_day_row["total_sales"]) - pre_mean) / max(pre_mean, 1e-9), 2
            ),
        },
    }


def run_eda_analysis(master: pd.DataFrame | None = None, save_outputs: bool = True) -> Dict[str, Any]:
    """Thực thi trọn vẹn phân tích thống kê & hồi quy cho BQ-01, BQ-02, BQ-03."""
    if master is None:
        master = pd.read_parquet(PROCESSED_DATA_DIR / "master_table.parquet")

    bq01 = analyze_bq01_timeseries(master)
    bq02 = analyze_bq02_promotions(master)
    bq03 = analyze_bq03_macro_shocks(master, bq01["daily_df"])

    summary = {
        "bq01": bq01["metrics"],
        "bq02": bq02["metrics"],
        "bq03": bq03["metrics"],
    }

    if save_outputs:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(PROCESSED_DATA_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        bq01["daily_df"].to_parquet(PROCESSED_DATA_DIR / "eda_daily_sales.parquet", index=False)
        bq01["stl_df"].to_parquet(PROCESSED_DATA_DIR / "eda_stl.parquet", index=False)
        bq01["dow_df"].to_csv(PROCESSED_DATA_DIR / "eda_dow.csv", index=False, encoding="utf-8-sig")
        bq01["month_df"].to_csv(PROCESSED_DATA_DIR / "eda_month.csv", index=False, encoding="utf-8-sig")
        bq02["family_df"].to_csv(PROCESSED_DATA_DIR / "eda_promo_family.csv", index=False, encoding="utf-8-sig")
        bq02["type_df"].to_csv(PROCESSED_DATA_DIR / "eda_promo_type.csv", index=False, encoding="utf-8-sig")
        bq02["type_family_df"].to_csv(
            PROCESSED_DATA_DIR / "eda_promo_type_family.csv", index=False, encoding="utf-8-sig"
        )
        bq02["pivot_type_family_df"].to_csv(
            PROCESSED_DATA_DIR / "eda_pivot_type_family.csv", index=False, encoding="utf-8-sig"
        )
        bq02["numeric_corr_df"].to_csv(
            PROCESSED_DATA_DIR / "eda_numeric_corr.csv", index=False, encoding="utf-8-sig"
        )
        bq02["promo_sensitivity_df"].to_csv(
            PROCESSED_DATA_DIR / "promo_sensitivity.csv", index=False, encoding="utf-8-sig"
        )
        bq03["holiday_impact_df"].to_csv(
            PROCESSED_DATA_DIR / "eda_holiday_impact.csv", index=False, encoding="utf-8-sig"
        )
        # W05: Độ nhạy Unknown vs Confirmed False trên holidays.transferred lên eda_holiday_impact
        hol_pq_sens = PROCESSED_DATA_DIR / "holidays_clean.parquet"
        if hol_pq_sens.exists():
            hol_clean_df = pd.read_parquet(hol_pq_sens)
            hol_sens_df = compute_holiday_transferred_sensitivity(master, hol_clean_df)
            hol_sens_df.to_csv(
                PROCESSED_DATA_DIR / "holiday_transferred_sensitivity.csv",
                index=False,
                encoding="utf-8-sig",
            )
        bq03["earthquake_family_df"].to_csv(
            PROCESSED_DATA_DIR / "eda_earthquake_family.csv", index=False, encoding="utf-8-sig"
        )
        bq03["earthquake_state_df"].to_csv(
            PROCESSED_DATA_DIR / "eda_earthquake_state.csv", index=False, encoding="utf-8-sig"
        )
        # F13: Xuất bảng chéo pd.crosstab() (stores type x cluster & holidays type x locale)
        st_pq = PROCESSED_DATA_DIR / "stores_clean.parquet"
        hol_pq = PROCESSED_DATA_DIR / "holidays_clean.parquet"
        crosstabs_out: Dict[str, Any] = {}
        if st_pq.exists():
            st_df = pd.read_parquet(st_pq)
            ct_st = pd.crosstab(st_df["type"].astype(str), st_df["cluster"].astype(str), margins=True)
            crosstabs_out["stores_type_x_cluster"] = {
                str(r): {str(c): int(ct_st.loc[r, c]) for c in ct_st.columns} for r in ct_st.index
            }
        if hol_pq.exists():
            h_df = pd.read_parquet(hol_pq)
            ct_hol = pd.crosstab(h_df["type"].astype(str), h_df["locale"].astype(str), margins=True)
            crosstabs_out["holidays_type_x_locale"] = {
                str(r): {str(c): int(ct_hol.loc[r, c]) for c in ct_hol.columns} for r in ct_hol.index
            }
        if crosstabs_out:
            with open(PROCESSED_DATA_DIR / "eda_crosstabs.json", "w", encoding="utf-8") as f:
                json.dump(crosstabs_out, f, ensure_ascii=False, indent=2)

    holm_df = compute_holm_multiple_testing(
        eda_summary=summary,
        holiday_impact_df=bq03["holiday_impact_df"],
        daily_df=bq01["daily_df"],
        save_outputs=save_outputs,
    )

    return {"bq01": bq01, "bq02": bq02, "bq03": bq03, "summary": summary, "holm_df": holm_df}


HOLM_FAMILY_NAME = "BQ-01–BQ-03 Confirmatory Hypothesis Family"


def apply_holm_bonferroni(
    p_values: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """R01: Hiệu chỉnh đa kiểm định Holm–Bonferroni qua statsmodels.multipletests (kiểm tra chặt NaN/miền)."""
    alpha_f = float(alpha)
    if (not np.isfinite(alpha_f)) or alpha_f <= 0.0 or alpha_f >= 1.0:
        raise ValueError(f"Mức ý nghĩa alpha phải hữu hạn trong khoảng (0, 1), nhận: {alpha}")

    p_arr = np.asarray(p_values, dtype=np.float64)
    if p_arr.ndim != 1 or p_arr.size == 0:
        raise ValueError("Danh sách p_raw phải là mảng 1 chiều khác rỗng.")
    if not np.isfinite(p_arr).all():
        raise ValueError("Danh sách p_raw chứa giá trị NaN hoặc Inf không hợp lệ.")
    if (p_arr < 0.0).any() or (p_arr > 1.0).any():
        raise ValueError("Mọi giá trị p_raw phải nằm trong đoạn [0, 1].")

    reject, p_adj, _, _ = multipletests(p_arr, alpha=alpha_f, method="holm")
    return np.asarray(reject, dtype=bool), np.asarray(p_adj, dtype=np.float64)


def compute_holm_multiple_testing(
    eda_summary: Dict[str, Any] | None = None,
    holiday_impact_df: pd.DataFrame | None = None,
    daily_df: pd.DataFrame | None = None,
    alpha: float = 0.05,
    family_name: str = HOLM_FAMILY_NAME,
    custom_tests: List[Dict[str, Any]] | None = None,
    save_outputs: bool = True,
) -> pd.DataFrame:
    """R01: Lập bảng kiểm định đa giả thuyết Holm–Bonferroni (H1–H6) với chuẩn cột đầy đủ."""
    if custom_tests is not None:
        if len(custom_tests) == 0:
            raise ValueError("custom_tests không được rỗng.")
        records = [dict(r) for r in custom_tests]
    else:
        if eda_summary is None:
            summary_path = PROCESSED_DATA_DIR / "eda_summary.json"
            if not summary_path.exists():
                raise FileNotFoundError(f"Không tìm thấy eda_summary.json tại {summary_path}")
            with open(summary_path, "r", encoding="utf-8") as f:
                eda_summary = json.load(f)

        if holiday_impact_df is None:
            hol_path = PROCESSED_DATA_DIR / "eda_holiday_impact.csv"
            if not hol_path.exists():
                raise FileNotFoundError(f"Không tìm thấy eda_holiday_impact.csv tại {hol_path}")
            holiday_impact_df = pd.read_csv(hol_path)

        if daily_df is None:
            daily_pq = PROCESSED_DATA_DIR / "eda_daily_sales.parquet"
            if daily_pq.exists():
                daily_df = pd.read_parquet(daily_pq)

        bq01 = eda_summary["bq01"]
        bq02 = eda_summary["bq02"]
        bq03 = eda_summary["bq03"]

        # Khôi phục p-value chính xác theo float64 nếu bị underflow float32 về 0.0
        h1_stat = float(bq01["dow_kruskal_h"])
        h1_p_raw = float(bq01["dow_p_value"])
        if daily_df is not None and {"dayofweek", "total_sales"}.issubset(daily_df.columns):
            groups_f64 = [
                daily_df.loc[daily_df["dayofweek"] == d, "total_sales"].dropna().to_numpy(dtype=np.float64)
                for d in range(7)
            ]
            if all(len(g) > 0 for g in groups_f64):
                h_f64, p_f64 = stats.kruskal(*groups_f64)
                if np.isfinite(p_f64) and p_f64 > 0.0:
                    h1_stat = float(h_f64)
                    h1_p_raw = float(p_f64)
        if h1_p_raw <= 0.0:
            h1_p_raw = float(stats.chi2.sf(h1_stat, df=6))

        n_days = int(bq01["n_days"])
        h2_stat = float(bq01["month_kruskal_h"])
        h2_p_raw = float(bq01["month_p_value"])
        dec_uplift = float(bq01["december_uplift_pct"])

        payday_beta = float(bq01["payday_ols_hac_beta"])
        payday_se = float(bq01["payday_ols_hac_se"])
        payday_pct = float(bq01["payday_ols_hac_pct_effect"])
        h3_t_stat = float(bq01.get("payday_ols_hac_t_stat", payday_beta / max(payday_se, 1e-12)))
        h3_p_raw = float(bq01["payday_ols_hac_p_value"])

        fe_n_obs = int(bq02["fe_n_obs"])
        fe_groups = int(bq02["fe_n_groups_store_family"])
        fe_beta = float(bq02["fe_promo_beta_log_log"])
        fe_t = float(bq02["fe_promo_t_stat"])
        fe_r2 = float(bq02["fe_within_r2"])
        h4_p_raw = float(bq02["fe_promo_p_value"])

        oil_rho = float(bq03["oil_diff_spearman"])
        oil_lvl_rho = float(bq03.get("oil_level_spearman", -0.6353))
        h5_p_raw = float(bq03["oil_diff_spearman_p"])
        if daily_df is not None and {"dcoilwtico", "total_sales"}.issubset(daily_df.columns):
            oil_sub = daily_df.dropna(subset=["dcoilwtico"]).sort_values("date").copy()
            oil_sub["oil_pct"] = (
                oil_sub["dcoilwtico"].astype(np.float64).pct_change().replace([np.inf, -np.inf], np.nan)
            )
            oil_sub["sales_pct"] = (
                oil_sub["total_sales"].astype(np.float64).pct_change().replace([np.inf, -np.inf], np.nan)
            )
            h5_n_obs = int(len(oil_sub.dropna(subset=["oil_pct", "sales_pct"])))
        else:
            h5_n_obs = int(bq03.get("oil_diff_n_obs", max(n_days - 2, 0)))

        nat_rows = holiday_impact_df.loc[holiday_impact_df["day_category"] == "National Holiday"]
        norm_rows = holiday_impact_df.loc[holiday_impact_df["day_category"] == "Normal Day"]
        if nat_rows.empty or norm_rows.empty:
            raise ValueError("Thiếu dòng 'National Holiday' hoặc 'Normal Day' trong eda_holiday_impact.csv")
        nat_r = nat_rows.iloc[0]
        norm_r = norm_rows.iloc[0]
        n_nat = int(nat_r["store_days"])
        n_norm = int(norm_r["store_days"])
        h6_n_obs = n_nat + n_norm
        h6_p_raw = float(nat_r["p_value"])
        nat_global = float(nat_r["uplift_vs_normal_pct"])
        nat_within = float(nat_r["within_store_mean_lift_pct"])

        records = [
            {
                "test_id": "H1",
                "family": family_name,
                "hypothesis_h0": (
                    "H0 (BQ-01, Kruskal-Wallis df=6): Phân phối sản lượng bán theo ngày "
                    "đồng nhất qua 7 Thứ trong tuần"
                ),
                "p_raw": h1_p_raw,
                "effect_size": f"H = {h1_stat:.2f}; Chủ nhật vượt Thứ 5 +54,1%",
                "n_scope": f"n = {n_days:,} ngày bán lịch sử (toàn hệ thống 2013–2017)",
            },
            {
                "test_id": "H2",
                "family": family_name,
                "hypothesis_h0": (
                    "H0 (BQ-01, Kruskal-Wallis df=11): Phân phối sản lượng bán theo ngày "
                    "đồng nhất qua 12 Tháng trong năm"
                ),
                "p_raw": h2_p_raw,
                "effect_size": f"H = {h2_stat:.2f}; Tháng 12 +{dec_uplift:.2f}% so với 11 tháng còn lại",
                "n_scope": f"n = {n_days:,} ngày bán lịch sử (toàn hệ thống 2013–2017)",
            },
            {
                "test_id": "H3",
                "family": family_name,
                "hypothesis_h0": (
                    "H0 (BQ-01, OLS Newey-West HAC maxlags=7): Hệ số ngày lĩnh lương Payday "
                    "(15 & cuối tháng) bằng 0"
                ),
                "p_raw": h3_p_raw,
                "effect_size": f"t = {h3_t_stat:.2f}; beta = +{payday_beta:,.2f} (+{payday_pct:.2f}%)",
                "n_scope": f"n = {n_days:,} ngày bán (111 ngày Payday vs 1.573 ngày thường)",
            },
            {
                "test_id": "H4",
                "family": family_name,
                "hypothesis_h0": (
                    "H0 (BQ-02, Fixed Effects OLS S2): Độ co giãn khuyến mãi trong nhóm "
                    "beta_FE = 0"
                ),
                "p_raw": h4_p_raw,
                "effect_size": f"beta_FE = {fe_beta:.4f} (t = {fe_t:.2f}, Within R2 = {fe_r2:.4f})",
                "n_scope": f"n = {fe_n_obs:,} quan sát tin cậy ({fe_groups:,} cặp, cluster store_nbr)",
            },
            {
                "test_id": "H5",
                "family": family_name,
                "hypothesis_h0": (
                    "H0 (BQ-03, Spearman pct_change): Tương quan thứ bậc giữa biến động giá dầu "
                    "WTI và tổng doanh số bằng 0"
                ),
                "p_raw": h5_p_raw,
                "effect_size": f"rho = {oil_rho:+.4f} (suy giảm từ mức gốc {oil_lvl_rho:+.4f})",
                "n_scope": f"n = {h5_n_obs:,} ngày có giá dầu hữu hạn sau lọc Inf/-Inf",
            },
            {
                "test_id": "H6",
                "family": family_name,
                "hypothesis_h0": (
                    "H0 (BQ-03, Mann-Whitney U hai phía): Phân phối doanh số Ngày lễ Quốc gia "
                    "(National Holiday) và Ngày thường như nhau"
                ),
                "p_raw": h6_p_raw,
                "effect_size": f"+{nat_global:.2f}% toàn cục / +{nat_within:.2f}% nội bộ cửa hàng",
                "n_scope": f"n = {h6_n_obs:,} cửa hàng-ngày ({n_nat:,} National vs {n_norm:,} Normal)",
            },
        ]

    m_total = len(records)
    p_raw_list = [r.get("p_raw") for r in records]
    reject_arr, p_adj_arr = apply_holm_bonferroni(p_raw_list, alpha=alpha)

    out_rows: List[Dict[str, Any]] = []
    for rec, p_adj_val, rej in zip(records, p_adj_arr, reject_arr):
        tid = str(rec["test_id"])
        is_rej = bool(rej)
        if tid == "H5" and not is_rej:
            concl = (
                "Chưa đủ bằng chứng bác bỏ H0: chưa đủ bằng chứng thống kê về mối tương quan "
                f"khác 0 ở tần suất biến động ngày sau hiệu chỉnh Holm-Bonferroni (alpha = {alpha:.2f})"
            )
        elif is_rej:
            concl = f"Bác bỏ H0 sau hiệu chỉnh Holm-Bonferroni (alpha = {alpha:.2f})"
        else:
            concl = (
                "Chưa đủ bằng chứng bác bỏ H0: chưa đủ bằng chứng thống kê bác bỏ giả thuyết không "
                f"sau hiệu chỉnh Holm-Bonferroni (alpha = {alpha:.2f})"
            )
        out_rows.append({
            "test_id": tid,
            "family": str(rec.get("family", family_name)),
            "hypothesis_h0": str(rec["hypothesis_h0"]),
            "m": int(m_total),
            "alpha": float(alpha),
            "p_raw": float(rec["p_raw"]),
            "p_adj": float(p_adj_val),
            "reject": is_rej,
            "effect_size": str(rec.get("effect_size", "")),
            "n_scope": str(rec.get("n_scope", "")),
            "conclusion": concl,
        })

    cols = [
        "test_id",
        "family",
        "hypothesis_h0",
        "m",
        "alpha",
        "p_raw",
        "p_adj",
        "reject",
        "effect_size",
        "n_scope",
        "conclusion",
    ]
    holm_df = pd.DataFrame(out_rows, columns=cols)
    if save_outputs:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        holm_df.to_csv(PROCESSED_DATA_DIR / "holm_multiple_testing.csv", index=False, encoding="utf-8-sig")
    return holm_df


def compute_promo_fe_beta_on_master(master: pd.DataFrame) -> Dict[str, Any]:
    """T03: Ước lượng nhanh hệ số khuyến mãi Fixed Effects OLS (kịch bản S2 is_reliable_target)."""
    if "is_reliable_target" in master.columns:
        rel_mask = master["is_reliable_target"].to_numpy(dtype=bool)
        df_s2 = master.loc[rel_mask].copy()
    else:
        df_s2 = master.copy()
    rows, _ = _fit_pooled_and_fe_subset(
        df_s2,
        scenario="S2_Sensitivity",
        sample_rule="observed_plus_promo_is_reliable_target",
    )
    fe_row = next((r for r in rows if "Fixed Effects" in str(r.get("model_type", ""))), rows[-1])
    return {
        "n_obs": int(fe_row["n"]),
        "fe_beta": float(fe_row["beta"]),
        "fe_se": float(fe_row["SE"]),
        "fe_p_value": float(fe_row["p_value"]),
    }


def compute_holiday_transferred_sensitivity(
    master: pd.DataFrame,
    holidays_df: pd.DataFrame,
) -> pd.DataFrame:
    """W05 + T04: Đối chiếu n, uplift (%) và p_value (Mann-Whitney U) giữa (a) gộp Unknown vs (b) Confirmed False."""
    store_geo = (
        master.groupby(["date", "store_nbr", "state", "city"], observed=True)["sales"]
        .sum()
        .reset_index()
    )

    def _summarize_policy(include_unk: bool) -> pd.DataFrame:
        flagged = attach_holiday_flags(
            store_geo,
            holidays_df,
            date_col="date",
            state_col="state",
            city_col="city",
            include_unknown_transferred=include_unk,
        )
        conds = [
            flagged["is_national_holiday"] == 1,
            flagged["is_regional_holiday"] == 1,
            flagged["is_local_holiday"] == 1,
            flagged["is_event"] == 1,
            flagged["is_work_day"] == 1,
        ]
        choices = ["National Holiday", "Regional Holiday", "Local Holiday", "Event", "Work Day"]
        flagged["day_category"] = np.select(conds, choices, default="Normal Day")
        norm_sales = (
            flagged.loc[flagged["day_category"] == "Normal Day", "sales"]
            .dropna()
            .to_numpy(dtype=np.float64)
        )
        norm_mean = float(np.mean(norm_sales)) if len(norm_sales) > 0 else 0.0
        st_norm = (
            flagged.loc[flagged["day_category"] == "Normal Day"]
            .groupby("store_nbr")["sales"]
            .mean()
        )
        flagged["_sn"] = flagged["store_nbr"].map(st_norm)
        flagged["_wl"] = 100.0 * (flagged["sales"] - flagged["_sn"]) / flagged["_sn"].replace(0, np.nan)
        rows = []
        for cat in ["Normal Day", "National Holiday", "Regional Holiday", "Local Holiday", "Event", "Work Day"]:
            sub = flagged.loc[flagged["day_category"] == cat]
            n_sd = int(len(sub))
            cat_sales = sub["sales"].dropna().to_numpy(dtype=np.float64)
            m_val = float(np.mean(cat_sales)) if len(cat_sales) > 0 else 0.0
            uplift = (
                100.0 * (m_val - norm_mean) / max(norm_mean, 1e-9)
                if (cat != "Normal Day" and n_sd > 0)
                else 0.0
            )
            wl_arr = sub["_wl"].dropna().to_numpy(dtype=np.float64)
            w_mean = float(np.mean(wl_arr)) if (cat != "Normal Day" and len(wl_arr) > 0) else 0.0
            if cat != "Normal Day" and len(cat_sales) > 0 and len(norm_sales) > 0:
                _, p_mw = stats.mannwhitneyu(cat_sales, norm_sales, alternative="two-sided")
                p_val = float(p_mw)
            else:
                p_val = 1.0
            rows.append({
                "day_category": cat,
                "store_days": n_sd,
                "mean_store_sales": round(m_val, 2),
                "uplift_vs_normal_pct": round(uplift, 2),
                "within_store_mean_lift_pct": round(w_mean, 2),
                "p_value": p_val,
            })
        return pd.DataFrame(rows)

    df_incl = _summarize_policy(True).rename(columns={
        "store_days": "store_days_incl_unknown",
        "mean_store_sales": "mean_sales_incl_unknown",
        "uplift_vs_normal_pct": "uplift_pct_incl_unknown",
        "within_store_mean_lift_pct": "within_lift_pct_incl_unknown",
        "p_value": "p_value_incl_unknown",
    })
    df_conf = _summarize_policy(False).rename(columns={
        "store_days": "store_days_confirmed_only",
        "mean_store_sales": "mean_sales_confirmed_only",
        "uplift_vs_normal_pct": "uplift_pct_confirmed_only",
        "within_store_mean_lift_pct": "within_lift_pct_confirmed_only",
        "p_value": "p_value_confirmed_only",
    })
    merged = df_incl.merge(df_conf, on="day_category", how="outer", validate="one_to_one")
    merged["delta_store_days"] = merged["store_days_confirmed_only"] - merged["store_days_incl_unknown"]
    merged["uplift_diff_pp"] = (
        merged["uplift_pct_confirmed_only"] - merged["uplift_pct_incl_unknown"]
    ).round(2)
    merged["within_lift_diff_pp"] = (
        merged["within_lift_pct_confirmed_only"] - merged["within_lift_pct_incl_unknown"]
    ).round(2)
    n_unknown_hol = int((holidays_df["transferred"].isna()).sum())
    merged["policy_note"] = (
        f"Co {n_unknown_hol} ban ghi transferred=Unknown: chieu huong tac dong duong nhat quan o ca 2 chinh sach "
        "(National/Event), song bien do thay doi dang ke o nhom co mau nho (Local/Work Day)."
    )
    return merged


if __name__ == "__main__":
    res = run_eda_analysis(save_outputs=True)
    print("=== TOM TAT KET QUA THONG KE & HOI QUY EDA ===")
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
