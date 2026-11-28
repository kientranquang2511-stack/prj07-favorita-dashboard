"""Huấn luyện, đánh giá chéo 16 ngày không rò rỉ, WMAE & dự báo đa mô hình (BQ-04)."""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
import lightgbm as lgb

from .config import (
    IMPUTATION_SELECTION_CUTOFF,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TEST_END,
    TEST_START,
    collect_raw_checksums,
    collect_runtime_versions,
    collect_source_checksums,
)
from .features import (
    FEATURE_COLUMNS,
    LINEAR_NOMINAL_COLUMNS,
    LINEAR_NUMERIC_COLUMNS,
    build_feature_matrix_from_tables,
    generate_origin_checks_table,
)

HOLIDAY_WEIGHT = 1.25
LGB_CATEGORICAL_COLUMNS: List[str] = [
    "store_nbr",
    "cluster",
    "family_code",
    "type_code",
    "city_code",
    "state_code",
]
LGB_CATEGORICAL_SET = frozenset(LGB_CATEGORICAL_COLUMNS)


def _lgb_cat_indices(feature_cols: List[str]) -> List[int]:
    """Trả về chỉ mục các biến danh nghĩa thực tế truyền cho LightGBM `categorical_feature`."""
    return [i for i, col in enumerate(feature_cols) if col in LGB_CATEGORICAL_SET]


ABLATION_GROUPS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "Full Model": ("Mô hình đầy đủ toàn bộ 50 đặc trưng", ()),
    "Without Promo": (
        "Bỏ nhóm Khuyến mãi (5 đặc trưng)",
        ("onpromotion", "log1p_onpromotion", "promo_roll_mean_7", "promo_roll_mean_30", "store_promo_sum"),
    ),
    "Without Holiday/Event": (
        "Bỏ nhóm Ngày lễ/Sự kiện (7 đặc trưng)",
        (
            "is_national_holiday",
            "is_regional_holiday",
            "is_local_holiday",
            "is_scheduled_holiday",
            "is_event",
            "is_work_day",
            "is_post_earthquake",
        ),
    ),
    "Without Oil (WTI)": (
        "Bỏ nhóm Giá dầu WTI (5 đặc trưng)",
        (
            "dcoilwtico_lag16",
            "oil_roll_mean_7_lag16",
            "oil_roll_mean_30_lag16",
            "oil_pct_change_7_lag16",
            "oil_pct_change_30_lag16",
        ),
    ),
    "Without Transactions": (
        "Bỏ nhóm Giao dịch thu ngân (2 đặc trưng)",
        ("tx_lag_16", "tx_roll_mean_7_lag16"),
    ),
}


def compute_metrics(
    y_true_sales: np.ndarray,
    y_pred_sales: np.ndarray,
    is_actual_holiday: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Tính RMSLE, WMAE, RMSE, MAE, MAPE_positive (n_positive, positive_share_pct) và R^2.

    M03 + A08: Kiểm tra nghiêm ngặt np.isfinite, kích thước vector, trả NaN khi rỗng hoặc đầu vào không hữu hạn.
    """
    nan_out: Dict[str, Any] = {
        "RMSLE": float("nan"),
        "WMAE": float("nan"),
        "RMSE": float("nan"),
        "MAE": float("nan"),
        "MAPE_positive": float("nan"),
        "n_positive": 0,
        "positive_share_pct": float("nan"),
        "R2": float("nan"),
    }
    yt_arr = np.asarray(y_true_sales, dtype=np.float64)
    yp_arr = np.asarray(y_pred_sales, dtype=np.float64)
    if (
        yt_arr.size == 0
        or yp_arr.size == 0
        or yt_arr.size != yp_arr.size
        or (not np.isfinite(yt_arr).all())
        or (not np.isfinite(yp_arr).all())
    ):
        return nan_out

    yt = np.clip(yt_arr, 0.0, None)
    yp = np.clip(yp_arr, 0.0, None)

    rmsle = float(np.sqrt(mean_squared_error(np.log1p(yt), np.log1p(yp))))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.var(yt) > 0.0 else float("nan")

    pos_mask = yt > 0.0
    n_pos = int(pos_mask.sum())
    pos_share = round(100.0 * float(n_pos) / float(yt.size), 2)
    if n_pos > 0:
        mape_pos = float(np.mean(np.abs(yt[pos_mask] - yp[pos_mask]) / yt[pos_mask]) * 100.0)
    else:
        mape_pos = float("nan")

    if is_actual_holiday is not None:
        h_arr = np.asarray(is_actual_holiday, dtype=np.float64)
        if h_arr.size != yt.size or not np.isfinite(h_arr).all():
            wmae = float("nan")
        else:
            w = np.where(h_arr == 1.0, HOLIDAY_WEIGHT, 1.0)
            w_sum = float(np.sum(w))
            wmae = float(np.sum(w * np.abs(yt - yp)) / w_sum) if w_sum > 0.0 else float("nan")
    else:
        wmae = mae

    return {
        "RMSLE": rmsle,
        "WMAE": wmae,
        "RMSE": rmse,
        "MAE": mae,
        "MAPE_positive": mape_pos,
        "n_positive": n_pos,
        "positive_share_pct": pos_share,
        "R2": r2,
    }


def _make_ridge_pipeline() -> Pipeline:
    """E13: Pipeline tuyến tính dùng OneHotEncoder danh nghĩa + StandardScaler cho biến số."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                LINEAR_NOMINAL_COLUMNS,
            ),
            (
                "num",
                StandardScaler(),
                LINEAR_NUMERIC_COLUMNS,
            ),
        ],
        sparse_threshold=0.8,
    )
    return Pipeline([
        ("prep", preprocessor),
        ("ridge", Ridge(alpha=50.0, solver="lsqr", random_state=RANDOM_STATE)),
    ])


def compute_effective_rf_max_samples(n_samples: int, cap: int = 80_000) -> int:
    """T05: Tính động max_samples = min(cap, len(X_fit)) tại thời điểm huấn luyện."""
    return max(1, min(int(cap), int(n_samples)))


class _AdaptiveMaxSamplesPipeline(Pipeline):
    """T05: Pipeline tự gán động rf.max_samples = min(cap, len(X)) ngay tại fit()."""

    def __init__(self, steps: List[Tuple[str, Any]], max_samples_cap: int = 80_000) -> None:
        self.max_samples_cap = int(max_samples_cap)
        super().__init__(steps=steps)

    def fit(self, X: Any, y: Any = None, **params: Any) -> "_AdaptiveMaxSamplesPipeline":
        n_fit = len(X)
        if "rf" in self.named_steps and n_fit > 0:
            self.named_steps["rf"].max_samples = compute_effective_rf_max_samples(
                n_fit, cap=self.max_samples_cap
            )
        return super().fit(X, y, **params)


def _make_rf_pipeline(n_estimators: int = 25, max_samples: Optional[int] = None) -> Pipeline:
    """W07 + T05: Pipeline SimpleImputer + RandomForestRegressor (không gán cứng max_samples trước fit)."""
    return _AdaptiveMaxSamplesPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "rf",
            RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=11,
                min_samples_leaf=80,
                max_samples=max_samples,
                max_features=0.6,
                n_jobs=1,
                random_state=RANDOM_STATE,
            ),
        ),
    ], max_samples_cap=80_000)


def _make_models(lgb_n_estimators: int = 800) -> Dict[str, Any]:
    """Khởi tạo danh mục 6 mô hình đối sánh."""
    return {
        "Seasonal Naive (Same-DOW)": None,
        "Ridge Regression": _make_ridge_pipeline(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=10,
            min_samples_leaf=120,
            max_features=0.5,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": _make_rf_pipeline(n_estimators=25),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=160,
            learning_rate=0.07,
            max_leaf_nodes=63,
            min_samples_leaf=40,
            random_state=RANDOM_STATE,
        ),
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=lgb_n_estimators,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_samples=40,
            reg_alpha=0.5,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        ),
    }


def load_clean_tables_tuple(
    processed_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Nạp 6 bảng đã làm sạch từ Parquet để dựng đặc trưng theo đúng từng origin_date."""
    base_dir = PROCESSED_DATA_DIR if processed_dir is None else Path(processed_dir)
    return (
        pd.read_parquet(base_dir / "train_clean.parquet"),
        pd.read_parquet(base_dir / "test_clean.parquet"),
        pd.read_parquet(base_dir / "stores_clean.parquet"),
        pd.read_parquet(base_dir / "oil_clean.parquet"),
        pd.read_parquet(base_dir / "transactions_clean.parquet"),
        pd.read_parquet(base_dir / "holidays_clean.parquet"),
    )


def create_origin_feature_cache(
    train_start_date: str = "2016-01-01",
    tables: Optional[
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
    ] = None,
) -> Callable[[str | pd.Timestamp], Tuple[pd.DataFrame, pd.DataFrame]]:
    """F05 & F12: Tạo getter get_feature_grid_for_origin(origin_date) có dict cache theo mốc origin."""
    loaded_tables = tables if tables is not None else load_clean_tables_tuple()
    train_c, test_c, stores_c, oil_c, tx_c, hol_c = loaded_tables
    origin_cache: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}

    def get_feature_grid_for_origin(
        origin_date: str | pd.Timestamp,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Xây dựng và lưu cache (train_feat, test_feat) đúng tại mốc origin_date."""
        origin_ts = pd.Timestamp(origin_date)
        origin_key = str(origin_ts.date())
        if origin_key not in origin_cache:
            tr_o, te_o = build_feature_matrix_from_tables(
                train_c,
                test_c,
                stores_c,
                oil_c,
                tx_c,
                hol_c,
                train_start_date=train_start_date,
                save_parquet=False,
                origin_date=origin_ts,
            )
            tr_o = tr_o.sort_values(["date", "id"]).reset_index(drop=True)
            te_o = te_o.sort_values(["date", "id"]).reset_index(drop=True)
            origin_cache[origin_key] = (tr_o, te_o)
        return origin_cache[origin_key]

    get_feature_grid_for_origin.cache = origin_cache  # type: ignore[attr-defined]
    return get_feature_grid_for_origin


def _fit_and_predict_lgb_fold_cols(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feature_cols: List[str],
    tr_inner_df: Optional[pd.DataFrame] = None,
    va_inner_df: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, float, int]:
    """Chạy LightGBM 1 fold CV: tìm best_iter ở origin inner_val rồi refit full outer_train."""
    t0 = time.perf_counter()
    if tr_inner_df is not None and va_inner_df is not None:
        in_tr_x = tr_inner_df[feature_cols].to_numpy(dtype=np.float32)
        in_tr_y = tr_inner_df["target_log1p"].to_numpy(dtype=np.float32)
        in_va_x = va_inner_df[feature_cols].to_numpy(dtype=np.float32)
        in_va_y = va_inner_df["target_log1p"].to_numpy(dtype=np.float32)
    else:
        tr_dates = np.sort(tr_df["date"].unique())
        inner_cutoff = pd.Timestamp(tr_dates[-16])
        in_tr_mask = (tr_df["date"] < inner_cutoff).to_numpy()
        in_va_mask = (tr_df["date"] >= inner_cutoff).to_numpy()
        in_tr_x = tr_df.loc[in_tr_mask, feature_cols].to_numpy(dtype=np.float32)
        in_tr_y = tr_df.loc[in_tr_mask, "target_log1p"].to_numpy(dtype=np.float32)
        in_va_x = tr_df.loc[in_va_mask, feature_cols].to_numpy(dtype=np.float32)
        in_va_y = tr_df.loc[in_va_mask, "target_log1p"].to_numpy(dtype=np.float32)

    finder = _make_models(lgb_n_estimators=800)["LightGBM"]
    cat_idx = _lgb_cat_indices(feature_cols)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*eval_set.*")
        warnings.filterwarnings("ignore", message=".*negative value in categorical features.*")
        finder.fit(
            in_tr_x,
            in_tr_y,
            eval_set=[(in_va_x, in_va_y)],
            categorical_feature=cat_idx if cat_idx else "auto",
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
    best_iter = max(1, int(getattr(finder, "best_iteration_", 0) or 800))

    mdl_full = _make_models(lgb_n_estimators=best_iter)["LightGBM"]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*negative value in categorical features.*")
        mdl_full.fit(
            tr_df[feature_cols].to_numpy(dtype=np.float32),
            tr_df["target_log1p"].to_numpy(dtype=np.float32),
            categorical_feature=cat_idx if cat_idx else "auto",
        )
    y_pred_log = mdl_full.predict(va_df[feature_cols].to_numpy(dtype=np.float32))
    return np.clip(np.expm1(y_pred_log), 0.0, None), round(time.perf_counter() - t0, 3), best_iter


def _fit_and_predict_cv_fold(
    model_name: str,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    tr_inner_df: Optional[pd.DataFrame] = None,
    va_inner_df: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, float, Optional[int]]:
    """Huấn luyện từng fold CV; LightGBM tách 16 ngày cuối của outer_train làm inner_val."""
    t0 = time.perf_counter()
    if model_name == "Seasonal Naive (Same-DOW)":
        y_pred_log = va_df["same_dow_mean_3w"].to_numpy(dtype=np.float64)
        return np.clip(np.expm1(y_pred_log), 0.0, None), round(time.perf_counter() - t0, 3), None

    if model_name == "Ridge Regression":
        pipe = _make_models()[model_name]
        lin_cols = LINEAR_NOMINAL_COLUMNS + LINEAR_NUMERIC_COLUMNS
        pipe.fit(tr_df[lin_cols], tr_df["target_log1p"].to_numpy(dtype=np.float32))
        y_pred_log = pipe.predict(va_df[lin_cols])
        return np.clip(np.expm1(y_pred_log), 0.0, None), round(time.perf_counter() - t0, 3), None

    if model_name == "LightGBM":
        return _fit_and_predict_lgb_fold_cols(
            tr_df, va_df, FEATURE_COLUMNS, tr_inner_df=tr_inner_df, va_inner_df=va_inner_df
        )

    mdl = _make_models()[model_name]
    if model_name == "Random Forest":
        mdl.set_params(rf__max_samples=compute_effective_rf_max_samples(len(tr_df), cap=80_000))
    mdl.fit(
        tr_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32),
        tr_df["target_log1p"].to_numpy(dtype=np.float32),
    )
    y_pred_log = mdl.predict(va_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    return np.clip(np.expm1(y_pred_log), 0.0, None), round(time.perf_counter() - t0, 3), None


def _fit_and_predict_fixed(
    model_name: str,
    tr_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    lgb_n_estimators: int,
) -> Tuple[Any, np.ndarray, float]:
    """Huấn luyện mô hình với siêu tham số đã khóa (không dùng eval_set trên Holdout)."""
    t0 = time.perf_counter()
    if model_name == "Seasonal Naive (Same-DOW)":
        y_pred_log = eval_df["same_dow_mean_3w"].to_numpy(dtype=np.float64)
        return None, np.clip(np.expm1(y_pred_log), 0.0, None), round(time.perf_counter() - t0, 3)

    if model_name == "Ridge Regression":
        pipe = _make_models()[model_name]
        pipe.fit(
            tr_df[LINEAR_NOMINAL_COLUMNS + LINEAR_NUMERIC_COLUMNS],
            tr_df["target_log1p"].to_numpy(dtype=np.float32),
        )
        y_pred_log = pipe.predict(eval_df[LINEAR_NOMINAL_COLUMNS + LINEAR_NUMERIC_COLUMNS])
        return pipe, np.clip(np.expm1(y_pred_log), 0.0, None), round(time.perf_counter() - t0, 3)

    mdl = _make_models(lgb_n_estimators=lgb_n_estimators)[model_name]
    if model_name == "LightGBM":
        cat_idx = _lgb_cat_indices(FEATURE_COLUMNS)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*negative value in categorical features.*")
            mdl.fit(
                tr_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32),
                tr_df["target_log1p"].to_numpy(dtype=np.float32),
                categorical_feature=cat_idx if cat_idx else "auto",
            )
    else:
        if model_name == "Random Forest":
            mdl.set_params(rf__max_samples=compute_effective_rf_max_samples(len(tr_df), cap=80_000))
        mdl.fit(
            tr_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32),
            tr_df["target_log1p"].to_numpy(dtype=np.float32),
        )
    y_pred_log = mdl.predict(eval_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    return mdl, np.clip(np.expm1(y_pred_log), 0.0, None), round(time.perf_counter() - t0, 3)


def _extract_feature_importance(
    model_name: str,
    eval_model: Any,
    final_model: Any,
    holdout_df: pd.DataFrame,
    n_repeats: int = 3,
) -> pd.DataFrame:
    """M02 + A09: Permutation Feature Importance ngoài mẫu từ eval_model trên Holdout reliable targets

    lưu rõ perm_delta_rmsle, perm_delta_std, perm_share_pos_pct, mô hình, tập đánh giá & n_repeats,
    đồng thời gắn kèm Gain nội tại từ final_model; xuất N/A (Baseline) nếu Baseline thắng.
    """
    if model_name == "Seasonal Naive (Same-DOW)" or eval_model is None:
        return pd.DataFrame([{
            "model_name": model_name,
            "feature": "N/A (Baseline)",
            "eval_split": "N/A (Baseline)",
            "eval_n_rows": 0,
            "n_repeats": 0,
            "importance_type": "N/A (Baseline)",
            "perm_delta_rmsle": 0.0,
            "perm_delta_std": 0.0,
            "perm_share_pos_pct": 0.0,
            "importance_gain": 0.0,
            "importance_gain_pct": 0.0,
            "importance_split": 0,
        }])

    rel_holdout = (
        holdout_df.loc[holdout_df["is_reliable_target"]].copy()
        if "is_reliable_target" in holdout_df.columns
        else holdout_df.copy()
    )
    if rel_holdout.empty:
        return pd.DataFrame([{
            "model_name": model_name,
            "feature": "N/A (No Reliable Holdout)",
            "eval_split": "Holdout reliable targets",
            "eval_n_rows": 0,
            "n_repeats": 0,
            "importance_type": "N/A",
            "perm_delta_rmsle": 0.0,
            "perm_delta_std": 0.0,
            "perm_share_pos_pct": 0.0,
            "importance_gain": 0.0,
            "importance_gain_pct": 0.0,
            "importance_split": 0,
        }])

    if model_name == "Ridge Regression":
        cols = LINEAR_NOMINAL_COLUMNS + LINEAR_NUMERIC_COLUMNS
        X_s = rel_holdout[cols]
    else:
        cols = FEATURE_COLUMNS
        X_s = rel_holdout[cols].to_numpy(dtype=np.float32)

    perm = permutation_importance(
        eval_model,
        X_s,
        rel_holdout["target_log1p"].to_numpy(dtype=np.float32),
        scoring="neg_root_mean_squared_error",
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
    )
    perm_mean = np.asarray(perm.importances_mean, dtype=np.float64)
    perm_std = np.asarray(perm.importances_std, dtype=np.float64)
    perm_pos = np.clip(perm_mean, 0.0, None)
    perm_pct = 100.0 * perm_pos / max(float(perm_pos.sum()), 1e-12)

    if model_name == "LightGBM" and final_model is not None:
        gain = np.asarray(final_model.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
        splits = np.asarray(final_model.booster_.feature_importance(importance_type="split"), dtype=int)
    elif final_model is not None and isinstance(final_model, Pipeline):
        est = final_model[-1]
        if hasattr(est, "feature_importances_"):
            gain = np.asarray(est.feature_importances_, dtype=np.float64)
        else:
            gain = np.zeros(len(cols), dtype=np.float64)
        splits = np.zeros(len(cols), dtype=int)
    elif final_model is not None and hasattr(final_model, "feature_importances_"):
        gain = np.asarray(final_model.feature_importances_, dtype=np.float64)
        splits = np.zeros(len(cols), dtype=int)
    else:
        gain = np.zeros(len(cols), dtype=np.float64)
        splits = np.zeros(len(cols), dtype=int)

    gain_pct = 100.0 * gain / max(float(gain.sum()), 1e-12)
    fi_df = pd.DataFrame({
        "model_name": model_name,
        "feature": cols,
        "eval_split": "Holdout reliable targets",
        "eval_n_rows": int(len(rel_holdout)),
        "n_repeats": int(n_repeats),
        "importance_type": "Out-of-sample Permutation (neg_RMSE on target_log1p)",
        "perm_delta_rmsle": np.round(perm_mean, 6),
        "perm_delta_std": np.round(perm_std, 6),
        "perm_share_pos_pct": np.round(perm_pct, 2),
        "importance_gain": np.round(gain, 2),
        "importance_gain_pct": np.round(gain_pct, 2),
        "importance_split": splits,
    })
    return fi_df.sort_values("perm_delta_rmsle", ascending=False).reset_index(drop=True)


def _compute_error_breakdown(
    holdout_df: pd.DataFrame,
    y_pred: np.ndarray,
    best_model_name: str,
) -> pd.DataFrame:
    """Phân rã sai số Holdout strictly trên is_reliable_target (trả NaN nếu n_reliable==0)."""
    eval_cols = ["date", "store_nbr", "type", "sales", "is_actual_holiday", "is_reliable_target"]
    eval_df = holdout_df[eval_cols].copy()
    eval_df["pred"] = y_pred
    min_d = eval_df["date"].min()
    eval_df["horizon_day"] = (eval_df["date"] - min_d).dt.days + 1

    rows: List[Dict[str, Any]] = []
    for section, col in [("by_store_type", "type"), ("by_horizon_day", "horizon_day")]:
        for grp_val, grp in eval_df.groupby(col, observed=True):
            n_total = len(grp)
            rel_mask = grp["is_reliable_target"].to_numpy(dtype=bool)
            n_rel = int(rel_mask.sum())
            cov_pct = round(100.0 * n_rel / max(n_total, 1), 2)
            sub = grp.loc[rel_mask]
            m = compute_metrics(
                sub["sales"].to_numpy(dtype=np.float64),
                sub["pred"].to_numpy(dtype=np.float64),
                sub["is_actual_holiday"].to_numpy(),
            )
            rows.append({
                "model": best_model_name,
                "section": section,
                "group": str(grp_val),
                "n_total": int(n_total),
                "n_reliable": n_rel,
                "coverage_pct": cov_pct,
                "RMSLE": round(m["RMSLE"], 5),
                "WMAE": round(m["WMAE"], 3),
                "RMSE": round(m["RMSE"], 3),
                "MAE": round(m["MAE"], 3),
                "n_positive": int(m["n_positive"]),
                "positive_share_pct": m["positive_share_pct"],
                "MAPE_positive": round(m["MAPE_positive"], 2),
            })
    return pd.DataFrame(rows)


def _compute_error_breakdown_extended(
    holdout_df: pd.DataFrame,
    y_pred: np.ndarray,
    y_pred_baseline: np.ndarray,
    best_model_name: str,
) -> pd.DataFrame:
    """Phân rã sai số Holdout theo store_type, horizon_day, store_nbr & family kèm Bias."""
    eval_cols = [
        "date",
        "store_nbr",
        "family",
        "type",
        "sales",
        "is_actual_holiday",
        "is_reliable_target",
    ]
    eval_df = holdout_df[eval_cols].copy()
    eval_df["pred"] = np.asarray(y_pred, dtype=np.float64)
    eval_df["pred_base"] = np.asarray(y_pred_baseline, dtype=np.float64)
    min_d = eval_df["date"].min()
    eval_df["horizon_day"] = (eval_df["date"] - min_d).dt.days + 1

    rows: List[Dict[str, Any]] = []
    specs = [
        ("store_type", "type"),
        ("horizon_day", "horizon_day"),
        ("store_nbr", "store_nbr"),
        ("family", "family"),
    ]
    for grp_type, col in specs:
        for grp_val, grp in eval_df.groupby(col, observed=True):
            n_total = int(len(grp))
            rel_mask = grp["is_reliable_target"].to_numpy(dtype=bool)
            n_rel = int(rel_mask.sum())
            cov_pct = round(100.0 * n_rel / max(n_total, 1), 2)
            if n_rel == 0:
                rows.append({
                    "model": best_model_name,
                    "group_type": grp_type,
                    "group_value": str(grp_val),
                    "n_total": n_total,
                    "n_reliable": 0,
                    "coverage_pct": 0.0,
                    "RMSLE": float("nan"),
                    "WMAE": float("nan"),
                    "MAE": float("nan"),
                    "Bias": float("nan"),
                    "Baseline_RMSLE": float("nan"),
                })
                continue
            sub = grp.loc[rel_mask]
            yt = sub["sales"].to_numpy(dtype=np.float64)
            yp = sub["pred"].to_numpy(dtype=np.float64)
            yb = sub["pred_base"].to_numpy(dtype=np.float64)
            hol = sub["is_actual_holiday"].to_numpy()
            m = compute_metrics(yt, yp, hol)
            m_b = compute_metrics(yt, yb, hol)
            bias_val = float(np.mean(yp - yt))
            rows.append({
                "model": best_model_name,
                "group_type": grp_type,
                "group_value": str(grp_val),
                "n_total": n_total,
                "n_reliable": n_rel,
                "coverage_pct": cov_pct,
                "RMSLE": round(m["RMSLE"], 5) if np.isfinite(m["RMSLE"]) else float("nan"),
                "WMAE": round(m["WMAE"], 3) if np.isfinite(m["WMAE"]) else float("nan"),
                "MAE": round(m["MAE"], 3) if np.isfinite(m["MAE"]) else float("nan"),
                "Bias": round(bias_val, 3) if np.isfinite(bias_val) else float("nan"),
                "Baseline_RMSLE": round(m_b["RMSLE"], 5) if np.isfinite(m_b["RMSLE"]) else float("nan"),
            })
    return pd.DataFrame(rows)


def run_ablation_study(
    cv_pool: Optional[pd.DataFrame] = None,
    full_fold_rows: Optional[List[Dict[str, Any]]] = None,
    save_outputs: bool = True,
    verbose: bool = True,
    feature_grid_getter: Optional[Callable[[str | pd.Timestamp], Tuple[pd.DataFrame, pd.DataFrame]]] = None,
    train_start_date: str = "2016-01-01",
    tables: Optional[
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
    ] = None,
) -> pd.DataFrame:
    """Thí nghiệm Ablation LightGBM theo đúng origin_date từng fold, xuất 15 dòng fold metrics."""
    getter = feature_grid_getter
    if getter is None and cv_pool is None:
        getter = create_origin_feature_cache(train_start_date=train_start_date, tables=tables)

    if cv_pool is not None:
        cv_dates = np.sort(pd.to_datetime(cv_pool["date"]).unique())
    else:
        loaded = tables if tables is not None else load_clean_tables_tuple()
        tr_dt = pd.to_datetime(loaded[0]["date"])
        u_dates = np.sort(tr_dt[tr_dt >= pd.Timestamp(train_start_date)].unique())
        cv_dates = u_dates[:-16]

    tscv = TimeSeriesSplit(n_splits=3, test_size=16)

    ablation_rows: List[Dict[str, Any]] = []
    fold_detail_rows: List[Dict[str, Any]] = []
    full_fold_rmsle: Dict[int, float] = {}
    full_fold_wmae: Dict[int, float] = {}
    full_rmsle_ref: Optional[float] = None
    full_wmae_ref: Optional[float] = None

    for variant_name, (desc, drop_cols) in ABLATION_GROUPS.items():
        if variant_name == "Full Model" and full_fold_rows is not None and len(full_fold_rows) == 3:
            fold_res = []
            sec_tot = float(sum(r["fit_sec"] for r in full_fold_rows))
            for r in full_fold_rows:
                f_idx = int(r["fold"])
                full_fold_rmsle[f_idx] = float(r["RMSLE"])
                full_fold_wmae[f_idx] = float(r["WMAE"])
                fold_res.append(r)
                fold_detail_rows.append({
                    "config_name": variant_name,
                    "fold": f_idx,
                    "val_start": str(r["val_start"]),
                    "val_end": str(r["val_end"]),
                    "n_reliable": int(r["n_reliable"]),
                    "coverage_pct": round(float(r["coverage_pct"]), 2),
                    "best_iter": int(r["best_iteration"]) if pd.notna(r.get("best_iteration")) else 0,
                    "RMSLE": round(float(r["RMSLE"]), 5),
                    "WMAE": round(float(r["WMAE"]), 3),
                    "MAE": round(float(r["MAE"]), 3),
                    "delta_RMSLE": 0.0,
                    "delta_WMAE": 0.0,
                    "fit_sec": round(float(r["fit_sec"]), 3),
                })
        else:
            cols_used = [c for c in FEATURE_COLUMNS if c not in drop_cols]
            if verbose:
                print(f"  -> Ablation [{variant_name}] ({len(cols_used)} dac trung)...")
            fold_res = []
            sec_tot = 0.0
            for fold_idx, (tr_d_idx, va_d_idx) in enumerate(tscv.split(cv_dates), start=1):
                tr_end_d = pd.Timestamp(cv_dates[tr_d_idx[-1]])
                va_start_d = pd.Timestamp(cv_dates[va_d_idx[0]])
                va_end_d = pd.Timestamp(cv_dates[va_d_idx[-1]])
                if getter is not None:
                    inner_cut_d = pd.Timestamp(cv_dates[tr_d_idx[-16]])
                    inner_orig_d = (
                        pd.Timestamp(cv_dates[tr_d_idx[-17]])
                        if len(tr_d_idx) >= 17
                        else pd.Timestamp(cv_dates[tr_d_idx[0]])
                    )
                    grid_in, _ = getter(inner_orig_d)
                    tr_in_df = grid_in[grid_in["date"] < inner_cut_d]
                    va_in_df = grid_in[(grid_in["date"] >= inner_cut_d) & (grid_in["date"] <= tr_end_d)]
                    grid_out, _ = getter(tr_end_d)
                    tr_sub = grid_out[grid_out["date"] <= tr_end_d]
                    va_sub = grid_out[(grid_out["date"] >= va_start_d) & (grid_out["date"] <= va_end_d)]
                else:
                    assert cv_pool is not None
                    tr_sub = cv_pool[cv_pool["date"] <= tr_end_d]
                    va_sub = cv_pool[(cv_pool["date"] >= va_start_d) & (cv_pool["date"] <= va_end_d)]
                    tr_in_df, va_in_df = None, None

                preds_va, sec_f, best_it = _fit_and_predict_lgb_fold_cols(
                    tr_sub, va_sub, cols_used, tr_inner_df=tr_in_df, va_inner_df=va_in_df
                )
                sec_tot += sec_f
                rel_mask = va_sub["is_reliable_target"].to_numpy(dtype=bool)
                n_rel = int(rel_mask.sum())
                cov_pct = round(100.0 * float(rel_mask.mean()), 2) if len(va_sub) > 0 else 0.0
                m_rel = compute_metrics(
                    va_sub.loc[rel_mask, "sales"].to_numpy(),
                    preds_va[rel_mask],
                    va_sub.loc[rel_mask, "is_actual_holiday"].to_numpy(),
                )
                if variant_name == "Full Model":
                    full_fold_rmsle[fold_idx] = float(m_rel["RMSLE"])
                    full_fold_wmae[fold_idx] = float(m_rel["WMAE"])
                d_r = float(m_rel["RMSLE"]) - full_fold_rmsle.get(fold_idx, float(m_rel["RMSLE"]))
                d_w = float(m_rel["WMAE"]) - full_fold_wmae.get(fold_idx, float(m_rel["WMAE"]))
                fold_res.append(m_rel)
                fold_detail_rows.append({
                    "config_name": variant_name,
                    "fold": fold_idx,
                    "val_start": str(va_start_d.date()),
                    "val_end": str(va_end_d.date()),
                    "n_reliable": n_rel,
                    "coverage_pct": cov_pct,
                    "best_iter": int(best_it),
                    "RMSLE": round(float(m_rel["RMSLE"]), 5),
                    "WMAE": round(float(m_rel["WMAE"]), 3),
                    "MAE": round(float(m_rel["MAE"]), 3),
                    "delta_RMSLE": round(d_r, 5),
                    "delta_WMAE": round(d_w, 3),
                    "fit_sec": round(float(sec_f), 3),
                })

        cv_rmsle = float(np.mean([r["RMSLE"] for r in fold_res]))
        cv_rmsle_std = float(np.std([r["RMSLE"] for r in fold_res]))
        cv_wmae = float(np.mean([r["WMAE"] for r in fold_res]))
        cv_mape = float(np.mean([r["MAPE_positive"] for r in fold_res]))

        if variant_name == "Full Model":
            full_rmsle_ref = cv_rmsle
            full_wmae_ref = cv_wmae

        ablation_rows.append({
            "variant": variant_name,
            "description": desc,
            "n_features": int(len(FEATURE_COLUMNS) - len(drop_cols)),
            "dropped_features": ", ".join(drop_cols) if drop_cols else "None",
            "CV_RMSLE": round(cv_rmsle, 5),
            "CV_RMSLE_std": round(cv_rmsle_std, 5),
            "delta_RMSLE": round(cv_rmsle - (full_rmsle_ref or cv_rmsle), 5),
            "CV_WMAE": round(cv_wmae, 3),
            "delta_WMAE": round(cv_wmae - (full_wmae_ref or cv_wmae), 3),
            "CV_MAPE_positive": round(cv_mape, 2),
            "fit_sec_total": round(sec_tot, 2),
        })

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_fold_df = pd.DataFrame(fold_detail_rows)
    if save_outputs:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        ablation_df.to_csv(PROCESSED_DATA_DIR / "ablation_study.csv", index=False, encoding="utf-8-sig")
        ablation_fold_df.to_csv(PROCESSED_DATA_DIR / "ablation_fold_metrics.csv", index=False, encoding="utf-8-sig")
    return ablation_df


def run_modeling_pipeline(
    train_start_date: str = "2016-01-01",
    save_outputs: bool = True,
    verbose: bool = True,
    tables: Optional[
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
    ] = None,
) -> Dict[str, Any]:
    """Thực thi rolling-origin CV 16 ngày, Holdout, Ablation & Manifest với get_feature_grid_for_origin."""
    t_start = time.perf_counter()
    if verbose:
        print("[1/5] Dang khoi tao cache dac trung theo tung origin_date khong ro ri...")
    loaded_tables = tables if tables is not None else load_clean_tables_tuple()
    train_raw_clean = loaded_tables[0]
    tr_dates_all = pd.to_datetime(train_raw_clean["date"])
    unique_dates = np.sort(tr_dates_all[tr_dates_all >= pd.Timestamp(train_start_date)].unique())
    holdout_days = 16
    holdout_cutoff = pd.Timestamp(unique_dates[-holdout_days])
    holdout_origin = pd.Timestamp(unique_dates[-holdout_days - 1])
    final_origin = pd.Timestamp(unique_dates[-1])
    cv_dates = unique_dates[:-holdout_days]

    get_feature_grid_for_origin = create_origin_feature_cache(
        train_start_date=train_start_date, tables=loaded_tables
    )

    cv_rows: List[Dict[str, Any]] = []
    lgb_best_iters: List[int] = []
    cv_fold_windows: List[Dict[str, Any]] = []
    model_names = list(_make_models().keys())

    if verbose:
        print("[2/5] Dang chay Rolling-Origin 3-Fold CV (moi fold dung origin_date rieng)...")

    # F01: Khởi tạo tường minh TimeSeriesSplit & kiểm chứng thứ tự ngày không chồng lấn
    if not np.all(np.diff(cv_dates) > np.timedelta64(0, "ns")):
        raise ValueError("Chuỗi ngày CV không tăng nghiêm ngặt.")
    tscv = TimeSeriesSplit(n_splits=3, test_size=16)
    lgb_oof_log_resids: List[np.ndarray] = []

    for model_name in model_names:
        if verbose:
            print(f"  -> CV Mo hinh: {model_name}")
        prev_va_end: Optional[pd.Timestamp] = None
        for fold_idx, (tr_d_idx, va_d_idx) in enumerate(tscv.split(cv_dates), start=1):
            tr_start_d = pd.Timestamp(cv_dates[tr_d_idx[0]])
            tr_end_d = pd.Timestamp(cv_dates[tr_d_idx[-1]])
            va_start_d = pd.Timestamp(cv_dates[va_d_idx[0]])
            va_end_d = pd.Timestamp(cv_dates[va_d_idx[-1]])
            if tr_end_d >= va_start_d or (prev_va_end is not None and va_start_d <= prev_va_end):
                raise AssertionError(
                    f"[Fold {fold_idx}] Rò rỉ hoặc chồng lấn fold CV: tr_end={tr_end_d}, va_start={va_start_d}"
                )
            prev_va_end = va_end_d
            inner_cutoff = pd.Timestamp(cv_dates[tr_d_idx[-16]])
            inner_train_end = (
                pd.Timestamp(cv_dates[tr_d_idx[-17]])
                if len(tr_d_idx) >= 17
                else tr_start_d
            )
            inner_start_str = str(inner_cutoff.date()) if model_name == "LightGBM" else ""
            if model_name == model_names[0]:
                cv_fold_windows.append({
                    "fold": fold_idx,
                    "train_start": str(tr_start_d.date()),
                    "train_end": str(tr_end_d.date()),
                    "val_start": str(va_start_d.date()),
                    "val_end": str(va_end_d.date()),
                })

            grid_outer, _ = get_feature_grid_for_origin(tr_end_d)
            tr_sub = grid_outer[grid_outer["date"] <= tr_end_d]
            va_sub = grid_outer[(grid_outer["date"] >= va_start_d) & (grid_outer["date"] <= va_end_d)]

            tr_inner_df = None
            va_inner_df = None
            if model_name == "LightGBM":
                grid_inner, _ = get_feature_grid_for_origin(inner_train_end)
                tr_inner_df = grid_inner[grid_inner["date"] < inner_cutoff]
                va_inner_df = grid_inner[
                    (grid_inner["date"] >= inner_cutoff) & (grid_inner["date"] <= tr_end_d)
                ]

            preds_va, sec, best_iter = _fit_and_predict_cv_fold(
                model_name, tr_sub, va_sub, tr_inner_df=tr_inner_df, va_inner_df=va_inner_df
            )
            if best_iter is not None:
                lgb_best_iters.append(best_iter)

            rel_mask = va_sub["is_reliable_target"].to_numpy(dtype=bool)
            if model_name == "LightGBM" and rel_mask.any():
                y_true_rel_log = np.log1p(np.clip(va_sub.loc[rel_mask, "sales"].to_numpy(dtype=np.float64), 0.0, None))
                y_pred_rel_log = np.log1p(np.clip(preds_va[rel_mask], 0.0, None))
                lgb_oof_log_resids.append(y_true_rel_log - y_pred_rel_log)
            cov_pct = 100.0 * float(rel_mask.mean())
            m_rel = compute_metrics(
                va_sub.loc[rel_mask, "sales"].to_numpy(),
                preds_va[rel_mask],
                va_sub.loc[rel_mask, "is_actual_holiday"].to_numpy(),
            )
            m_all = compute_metrics(
                va_sub["sales"].to_numpy(),
                preds_va,
                va_sub["is_actual_holiday"].to_numpy(),
            )
            cv_rows.append({
                "model": model_name,
                "fold": fold_idx,
                "train_start": str(tr_start_d.date()),
                "train_end": str(tr_end_d.date()),
                "inner_val_start": inner_start_str,
                "val_start": str(va_start_d.date()),
                "val_end": str(va_end_d.date()),
                "best_iteration": best_iter if best_iter is not None else np.nan,
                "n_reliable": int(rel_mask.sum()),
                "coverage_pct": round(cov_pct, 2),
                "RMSLE": m_rel["RMSLE"],
                "WMAE": m_rel["WMAE"],
                "RMSE": m_rel["RMSE"],
                "MAE": m_rel["MAE"],
                "n_positive": int(m_rel["n_positive"]),
                "positive_share_pct": m_rel["positive_share_pct"],
                "MAPE_positive": m_rel["MAPE_positive"],
                "R2": m_rel["R2"],
                "All_RMSLE": m_all["RMSLE"],
                "All_WMAE": m_all["WMAE"],
                "fit_sec": sec,
            })

    median_best_iter = int(np.median(lgb_best_iters)) if lgb_best_iters else 350
    cv_df = pd.DataFrame(cv_rows)

    cv_agg = []
    for model_name in model_names:
        sub = [r for r in cv_rows if r["model"] == model_name]
        cv_agg.append({
            "model": model_name,
            "CV_RMSLE_mean": float(np.mean([r["RMSLE"] for r in sub])),
            "CV_RMSLE_std": float(np.std([r["RMSLE"] for r in sub])),
            "CV_WMAE_mean": float(np.mean([r["WMAE"] for r in sub])),
        })
    cv_rank_df = pd.DataFrame(cv_agg).sort_values("CV_RMSLE_mean", ascending=True).reset_index(drop=True)
    best_model_name = str(cv_rank_df.iloc[0]["model"])

    if verbose:
        print(
            f"[3/5] Chien thang theo CV_RMSLE_mean: {best_model_name} "
            f"| median_best_iter(LightGBM)={median_best_iter}. Cham Holdout tai origin={holdout_origin.date()}..."
        )

    grid_holdout, _ = get_feature_grid_for_origin(holdout_origin)
    cv_pool = grid_holdout[grid_holdout["date"] < holdout_cutoff].reset_index(drop=True)
    holdout_df = grid_holdout[grid_holdout["date"] >= holdout_cutoff].reset_index(drop=True)

    holdout_rows: List[Dict[str, Any]] = []
    holdout_preds_store: Dict[str, np.ndarray] = {}
    holdout_eval_models: Dict[str, Any] = {}
    holdout_rel_mask = holdout_df["is_reliable_target"].to_numpy(dtype=bool)
    holdout_cov_pct = round(100.0 * float(holdout_rel_mask.mean()), 2)

    for model_name in model_names:
        eval_mdl, preds_hold, sec_hold = _fit_and_predict_fixed(
            model_name, cv_pool, holdout_df, lgb_n_estimators=median_best_iter
        )
        holdout_eval_models[model_name] = eval_mdl
        holdout_preds_store[model_name] = preds_hold
        m_rel = compute_metrics(
            holdout_df.loc[holdout_rel_mask, "sales"].to_numpy(),
            preds_hold[holdout_rel_mask],
            holdout_df.loc[holdout_rel_mask, "is_actual_holiday"].to_numpy(),
        )
        m_all = compute_metrics(
            holdout_df["sales"].to_numpy(),
            preds_hold,
            holdout_df["is_actual_holiday"].to_numpy(),
        )
        cv_row = cv_rank_df.loc[cv_rank_df["model"] == model_name].iloc[0]
        holdout_rows.append({
            "model": model_name,
            "CV_RMSLE_mean": float(cv_row["CV_RMSLE_mean"]),
            "CV_RMSLE_std": float(cv_row["CV_RMSLE_std"]),
            "CV_WMAE_mean": float(cv_row["CV_WMAE_mean"]),
            "Holdout_coverage_pct": holdout_cov_pct,
            "Holdout_RMSLE": m_rel["RMSLE"],
            "Holdout_WMAE": m_rel["WMAE"],
            "Holdout_RMSE": m_rel["RMSE"],
            "Holdout_MAE": m_rel["MAE"],
            "Holdout_n_positive": int(m_rel["n_positive"]),
            "Holdout_positive_share_pct": m_rel["positive_share_pct"],
            "Holdout_MAPE_positive": m_rel["MAPE_positive"],
            "Holdout_R2": m_rel["R2"],
            "Holdout_All_RMSLE": m_all["RMSLE"],
            "Holdout_All_WMAE": m_all["WMAE"],
            "Holdout_fit_sec": sec_hold,
        })

    comparison_df = pd.DataFrame(holdout_rows).sort_values("CV_RMSLE_mean", ascending=True).reset_index(drop=True)
    for col in ("CV_RMSLE_mean", "CV_RMSLE_std", "Holdout_RMSLE", "Holdout_R2", "Holdout_All_RMSLE"):
        comparison_df[col] = comparison_df[col].round(5)
    for col in ("CV_WMAE_mean", "Holdout_WMAE", "Holdout_RMSE", "Holdout_MAE", "Holdout_All_WMAE"):
        comparison_df[col] = comparison_df[col].round(3)
    comparison_df["Holdout_MAPE_positive"] = comparison_df["Holdout_MAPE_positive"].round(2)

    cv_round_cols5 = ["RMSLE", "R2", "All_RMSLE"]
    cv_round_cols3 = ["WMAE", "RMSE", "MAE", "All_WMAE"]
    for c in cv_round_cols5:
        cv_df[c] = cv_df[c].round(5)
    for c in cv_round_cols3:
        cv_df[c] = cv_df[c].round(3)
    cv_df["MAPE_positive"] = cv_df["MAPE_positive"].round(2)

    eval_best_model = holdout_eval_models[best_model_name]
    train_df, test_df = get_feature_grid_for_origin(final_origin)
    final_best_model, test_pred_sales, _ = _fit_and_predict_fixed(
        best_model_name, train_df, test_df, lgb_n_estimators=median_best_iter
    )
    fi_df = _extract_feature_importance(best_model_name, eval_best_model, final_best_model, holdout_df)
    err_breakdown_df = _compute_error_breakdown(holdout_df, holdout_preds_store[best_model_name], best_model_name)
    err_ext_df = _compute_error_breakdown_extended(
        holdout_df,
        holdout_preds_store[best_model_name],
        holdout_preds_store["Seasonal Naive (Same-DOW)"],
        best_model_name,
    )

    # F18 & F20: Đối chứng nhạy cảm RF_50_Sensitivity (n_estimators=50 vs 25) & Duan's Smearing trên LightGBM
    sens_rows: List[Dict[str, Any]] = []
    h_y_rel = holdout_df.loc[holdout_rel_mask, "sales"].to_numpy(dtype=np.float64)
    h_hol_rel = holdout_df.loc[holdout_rel_mask, "is_actual_holiday"].to_numpy()
    rf25_row = comparison_df.loc[comparison_df["model"] == "Random Forest"].iloc[0]
    t_rf50 = time.perf_counter()
    rf50_mdl = _make_rf_pipeline(
        n_estimators=50, max_samples=compute_effective_rf_max_samples(len(cv_pool), cap=80_000)
    )
    rf50_mdl.fit(
        cv_pool[FEATURE_COLUMNS].to_numpy(dtype=np.float32),
        cv_pool["target_log1p"].to_numpy(dtype=np.float32),
    )
    rf50_pred = np.clip(np.expm1(rf50_mdl.predict(holdout_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))), 0.0, None)
    rf50_sec = round(time.perf_counter() - t_rf50, 3)
    m_rf50 = compute_metrics(h_y_rel, rf50_pred[holdout_rel_mask], h_hol_rel)
    rf25_preds = holdout_preds_store["Random Forest"]
    rf25_bias = float(np.mean(rf25_preds[holdout_rel_mask] - h_y_rel))
    rf50_bias = float(np.mean(rf50_pred[holdout_rel_mask] - h_y_rel))
    sens_rows.append({
        "check_group": "RandomForest_Estimators",
        "variant": "RF_25_Baseline",
        "param_value": "n_estimators=25",
        "Holdout_RMSLE": round(float(rf25_row["Holdout_RMSLE"]), 5),
        "Holdout_WMAE": round(float(rf25_row["Holdout_WMAE"]), 3),
        "Holdout_RMSE": round(float(rf25_row["Holdout_RMSE"]), 3),
        "Holdout_Bias": round(rf25_bias, 3),
        "delta_RMSLE": 0.0,
        "delta_WMAE": 0.0,
        "fit_sec": round(float(rf25_row["Holdout_fit_sec"]), 3),
    })
    sens_rows.append({
        "check_group": "RandomForest_Estimators",
        "variant": "RF_50_Sensitivity",
        "param_value": "n_estimators=50",
        "Holdout_RMSLE": round(float(m_rf50["RMSLE"]), 5),
        "Holdout_WMAE": round(float(m_rf50["WMAE"]), 3),
        "Holdout_RMSE": round(float(m_rf50["RMSE"]), 3),
        "Holdout_Bias": round(rf50_bias, 3),
        "delta_RMSLE": round(float(m_rf50["RMSLE"]) - float(rf25_row["Holdout_RMSLE"]), 5),
        "delta_WMAE": round(float(m_rf50["WMAE"]) - float(rf25_row["Holdout_WMAE"]), 3),
        "fit_sec": rf50_sec,
    })

    # Duan's smearing factor c_hat = mean(exp(e_i)) tu phan du OOF CV LightGBM
    oof_flat = np.concatenate(lgb_oof_log_resids) if lgb_oof_log_resids else np.array([0.0], dtype=np.float64)
    duan_c = float(np.mean(np.exp(np.clip(oof_flat, -4.0, 4.0))))
    lgb_hold_expm1 = holdout_preds_store["LightGBM"]
    lgb_hold_smear = np.clip(duan_c * (lgb_hold_expm1 + 1.0) - 1.0, 0.0, None)
    lgb_row_cmp = comparison_df.loc[comparison_df["model"] == "LightGBM"].iloc[0]
    m_smear = compute_metrics(h_y_rel, lgb_hold_smear[holdout_rel_mask], h_hol_rel)
    lgb_expm1_bias = float(np.mean(lgb_hold_expm1[holdout_rel_mask] - h_y_rel))
    lgb_smear_bias = float(np.mean(lgb_hold_smear[holdout_rel_mask] - h_y_rel))
    sens_rows.append({
        "check_group": "Inverse_Log_Transform",
        "variant": "LightGBM_Standard_Expm1",
        "param_value": "duan_c=1.0",
        "Holdout_RMSLE": round(float(lgb_row_cmp["Holdout_RMSLE"]), 5),
        "Holdout_WMAE": round(float(lgb_row_cmp["Holdout_WMAE"]), 3),
        "Holdout_RMSE": round(float(lgb_row_cmp["Holdout_RMSE"]), 3),
        "Holdout_Bias": round(lgb_expm1_bias, 3),
        "delta_RMSLE": 0.0,
        "delta_WMAE": 0.0,
        "fit_sec": round(float(lgb_row_cmp["Holdout_fit_sec"]), 3),
    })
    sens_rows.append({
        "check_group": "Inverse_Log_Transform",
        "variant": "LightGBM_Duan_Smearing",
        "param_value": f"duan_c={duan_c:.6f}",
        "Holdout_RMSLE": round(float(m_smear["RMSLE"]), 5),
        "Holdout_WMAE": round(float(m_smear["WMAE"]), 3),
        "Holdout_RMSE": round(float(m_smear["RMSE"]), 3),
        "Holdout_Bias": round(lgb_smear_bias, 3),
        "delta_RMSLE": round(float(m_smear["RMSLE"]) - float(lgb_row_cmp["Holdout_RMSLE"]), 5),
        "delta_WMAE": round(float(m_smear["WMAE"]) - float(lgb_row_cmp["Holdout_WMAE"]), 3),
        "fit_sec": 0.0,
    })
    sensitivity_df = pd.DataFrame(sens_rows)

    # F21: Phân tích rủi ro sai số chênh lệch (Algorithmic Bias) trên nhóm cửa hàng / ngành hàng
    bias_risk_parts: List[pd.DataFrame] = []
    for gtype in ("store_nbr", "family", "store_type"):
        sub_g = err_ext_df[err_ext_df["group_type"] == gtype].dropna(subset=["WMAE", "Bias"]).copy()
        if sub_g.empty:
            continue
        sub_g["abs_bias"] = sub_g["Bias"].abs()
        top_wmae = sub_g.nlargest(5, "WMAE").assign(risk_criterion="Top_WMAE")
        top_bias = sub_g.nlargest(5, "abs_bias").assign(risk_criterion="Top_Abs_Bias")
        bias_risk_parts.extend([top_wmae, top_bias])

    # W08: Bổ sung cặp store_nbr x family có WMAE và |Bias| (pred - actual) cao nhất trên Holdout reliable targets
    sf_rows: List[Dict[str, Any]] = []
    h_sf = holdout_df[["date", "store_nbr", "family", "sales", "is_actual_holiday", "is_reliable_target"]].copy()
    h_sf["pred"] = np.asarray(holdout_preds_store[best_model_name], dtype=np.float64)
    h_sf["pred_base"] = np.asarray(holdout_preds_store["Seasonal Naive (Same-DOW)"], dtype=np.float64)
    for (st_val, fam_val), grp in h_sf.groupby(["store_nbr", "family"], observed=True):
        rel_m = grp["is_reliable_target"].to_numpy(dtype=bool)
        n_tot = int(len(grp))
        n_rel = int(rel_m.sum())
        if n_rel == 0:
            continue
        sub_sf = grp.loc[rel_m]
        yt = sub_sf["sales"].to_numpy(dtype=np.float64)
        yp = sub_sf["pred"].to_numpy(dtype=np.float64)
        yb = sub_sf["pred_base"].to_numpy(dtype=np.float64)
        hol = sub_sf["is_actual_holiday"].to_numpy()
        m_sf = compute_metrics(yt, yp, hol)
        m_sf_b = compute_metrics(yt, yb, hol)
        sf_rows.append({
            "model": best_model_name,
            "group_type": "store_family",
            "group_value": f"Store {int(st_val)} | {fam_val}",
            "n_total": n_tot,
            "n_reliable": n_rel,
            "coverage_pct": round(100.0 * n_rel / max(n_tot, 1), 2),
            "RMSLE": round(m_sf["RMSLE"], 5) if np.isfinite(m_sf["RMSLE"]) else float("nan"),
            "WMAE": round(m_sf["WMAE"], 3) if np.isfinite(m_sf["WMAE"]) else float("nan"),
            "MAE": round(m_sf["MAE"], 3) if np.isfinite(m_sf["MAE"]) else float("nan"),
            "Bias": round(float(np.mean(yp - yt)), 3),
            "Baseline_RMSLE": round(m_sf_b["RMSLE"], 5) if np.isfinite(m_sf_b["RMSLE"]) else float("nan"),
        })
    if sf_rows:
        sf_df = pd.DataFrame(sf_rows).dropna(subset=["WMAE", "Bias"])
        sf_df["abs_bias"] = sf_df["Bias"].abs()
        bias_risk_parts.append(sf_df.nlargest(5, "WMAE").assign(risk_criterion="Top_WMAE"))
        bias_risk_parts.append(sf_df.nlargest(5, "abs_bias").assign(risk_criterion="Top_Abs_Bias"))

    bias_risk_df = (
        pd.concat(bias_risk_parts, ignore_index=True)
        .drop(columns=["abs_bias"], errors="ignore")
        .assign(bias_sign_convention="pred_minus_actual")
        if bias_risk_parts
        else pd.DataFrame()
    )

    if verbose:
        print("[4/5] Dang chay Ablation Study X01 (15 fold metrics) & kiem chung origin_checks.csv...")
    lgb_full_rows = [r for r in cv_rows if r["model"] == "LightGBM"]
    ablation_df = run_ablation_study(
        cv_pool=cv_pool,
        full_fold_rows=lgb_full_rows,
        save_outputs=save_outputs,
        verbose=verbose,
        feature_grid_getter=get_feature_grid_for_origin,
        train_start_date=train_start_date,
    )
    origin_checks_df = generate_origin_checks_table(
        *loaded_tables,
        holdout_origin=str(holdout_origin.date()),
        save_outputs=save_outputs,
    )

    val_pred_df = holdout_df[["id", "date", "store_nbr", "family", "sales", "is_reliable_target"]].copy()
    val_pred_df["pred_best"] = holdout_preds_store[best_model_name].astype(np.float32)
    val_pred_df["pred_baseline"] = holdout_preds_store["Seasonal Naive (Same-DOW)"].astype(np.float32)
    val_pred_df["best_model_name"] = best_model_name
    val_pred_df["wmae_weight"] = np.where(
        holdout_df["is_actual_holiday"].to_numpy(dtype=np.float64) == 1.0,
        HOLIDAY_WEIGHT,
        1.0,
    ).astype(np.float32)

    test_pred_out = pd.DataFrame({
        "id": test_df["id"].astype(np.int32),
        "date": test_df["date"],
        "store_nbr": test_df["store_nbr"],
        "family": test_df["family"],
        "onpromotion": test_df["onpromotion"],
        "sales": np.round(test_pred_sales, 4).astype(np.float32),
    })
    submission_out = test_pred_out[["id", "sales"]].copy()

    best_hold_rmsle = float(comparison_df.loc[comparison_df["model"] == best_model_name, "Holdout_RMSLE"].iloc[0])
    base_hold_rmsle = float(
        comparison_df.loc[comparison_df["model"] == "Seasonal Naive (Same-DOW)", "Holdout_RMSLE"].iloc[0]
    )
    best_hold_wmae = float(comparison_df.loc[comparison_df["model"] == best_model_name, "Holdout_WMAE"].iloc[0])
    base_hold_wmae = float(
        comparison_df.loc[comparison_df["model"] == "Seasonal Naive (Same-DOW)", "Holdout_WMAE"].iloc[0]
    )

    summary = {
        "train_rows_used": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "n_features": len(FEATURE_COLUMNS),
        "cv_folds": 3,
        "cv_horizon_days": 16,
        "lgb_best_iterations_per_fold": lgb_best_iters,
        "lgb_median_best_iter": median_best_iter,
        "holdout_start": str(holdout_cutoff.date()),
        "holdout_end": str(pd.Timestamp(unique_dates[-1]).date()),
        "holdout_reliable_coverage_pct": holdout_cov_pct,
        "wmae_holiday_weight": HOLIDAY_WEIGHT,
        "best_model": best_model_name,
        "best_cv_rmsle_mean": float(
            comparison_df.loc[comparison_df["model"] == best_model_name, "CV_RMSLE_mean"].iloc[0]
        ),
        "best_holdout_rmsle": best_hold_rmsle,
        "best_holdout_wmae": best_hold_wmae,
        "baseline_holdout_rmsle": base_hold_rmsle,
        "baseline_holdout_wmae": base_hold_wmae,
        "rmsle_improvement_vs_baseline_pct": round(
            100.0 * (base_hold_rmsle - best_hold_rmsle) / max(base_hold_rmsle, 1e-9), 2
        ),
        "wmae_improvement_vs_baseline_pct": round(
            100.0 * (base_hold_wmae - best_hold_wmae) / max(base_hold_wmae, 1e-9), 2
        ),
        "test_pred_mean": round(float(test_pred_sales.mean()), 2),
        "test_pred_median": round(float(np.median(test_pred_sales)), 2),
        "test_pred_total": round(float(test_pred_sales.sum()), 2),
        "lgb_categorical_features": LGB_CATEGORICAL_COLUMNS,
        "ridge_columntransformer_scope": "fit_per_fold_train_only",
        "duan_smearing_factor": round(duan_c, 6),
        "duan_smearing_holdout_rmsle": round(float(m_smear["RMSLE"]), 5),
        "duan_smearing_holdout_wmae": round(float(m_smear["WMAE"]), 3),
        "rf50_sensitivity_holdout_rmsle": round(float(m_rf50["RMSLE"]), 5),
        "rf50_sensitivity_holdout_wmae": round(float(m_rf50["WMAE"]), 3),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    if save_outputs:
        if verbose:
            print("[5/5] Dang luu ket qua mo hinh, ablation_study.csv, run_manifest.json & du bao test...")
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(PROCESSED_DATA_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")
        cv_df.to_csv(PROCESSED_DATA_DIR / "cv_fold_metrics.csv", index=False, encoding="utf-8-sig")
        fi_df.to_csv(PROCESSED_DATA_DIR / "feature_importance.csv", index=False, encoding="utf-8-sig")
        err_breakdown_df.to_csv(PROCESSED_DATA_DIR / "error_breakdown.csv", index=False, encoding="utf-8-sig")
        err_ext_df.to_csv(PROCESSED_DATA_DIR / "error_breakdown_extended.csv", index=False, encoding="utf-8-sig")
        sensitivity_df.to_csv(PROCESSED_DATA_DIR / "ml_sensitivity_checks.csv", index=False, encoding="utf-8-sig")
        if not bias_risk_df.empty:
            bias_risk_df.to_csv(
                PROCESSED_DATA_DIR / "error_bias_risk_summary.csv", index=False, encoding="utf-8-sig"
            )
        ablation_df.to_csv(PROCESSED_DATA_DIR / "ablation_study.csv", index=False, encoding="utf-8-sig")
        val_pred_df.to_parquet(PROCESSED_DATA_DIR / "validation_predictions.parquet", index=False)
        test_pred_out.to_parquet(PROCESSED_DATA_DIR / "predictions_test_full.parquet", index=False)
        submission_out.to_csv(PROCESSED_DATA_DIR / "predictions_test.csv", index=False)
        with open(PROCESSED_DATA_DIR / "modeling_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        # F02 + R01: Hợp nhất run_manifest.json an toàn bằng dict.update() & ghi atomic (bảo toàn dashboard_release)
        manifest_path = PROCESSED_DATA_DIR / "run_manifest.json"
        existing_manifest: Dict[str, Any] = {}
        if manifest_path.exists():
            try:
                existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                existing_manifest = {}

        existing_manifest.update({
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "random_seed": RANDOM_STATE,
            "runtime_versions": collect_runtime_versions(),
            "date_windows": {
                "imputation_selection_cutoff": IMPUTATION_SELECTION_CUTOFF,
                "imputation_max_selection_date": existing_manifest.get("date_windows", {}).get(
                    "imputation_max_selection_date", "2017-06-12"
                ),
                "modeling_train_start": train_start_date,
                "cv_folds": cv_fold_windows,
                "holdout_start": summary["holdout_start"],
                "holdout_end": summary["holdout_end"],
                "test_start": TEST_START,
                "test_end": TEST_END,
            },
            "chosen_imputation_method": existing_manifest.get("chosen_imputation_method", "rolling_median_14"),
            "locked_model_config": {
                "best_model": best_model_name,
                "n_features": len(FEATURE_COLUMNS),
                "lgb_categorical_features": LGB_CATEGORICAL_COLUMNS,
                "wmae_holiday_weight": HOLIDAY_WEIGHT,
                "lightgbm_params": {
                    "n_estimators_locked": median_best_iter,
                    "learning_rate": 0.05,
                    "num_leaves": 63,
                    "subsample": 0.85,
                    "colsample_bytree": 0.85,
                    "min_child_samples": 40,
                    "reg_alpha": 0.5,
                    "reg_lambda": 1.0,
                },
                "ridge_params": {
                    "alpha": 50.0,
                    "solver": "lsqr",
                    "columntransformer_scope": "fit_per_fold_train_only",
                    "nominal_columns": LINEAR_NOMINAL_COLUMNS,
                    "n_numeric_columns": len(LINEAR_NUMERIC_COLUMNS),
                },
                "random_forest_pipeline": {
                    "steps": ["SimpleImputer(strategy='median')", "RandomForestRegressor(n_estimators=25)"],
                    "fit_scope": "fit_per_fold_train_only",
                    "max_depth": 11,
                    "min_samples_leaf": 80,
                    "max_samples_cap": 80_000,
                    "max_samples_rule": "min(80_000, len(X_fit))",
                    "max_features": 0.6,
                },
            },
            "ml_pipeline": summary,
            "process_resource_profile": existing_manifest.get("process_resource_profile", {}),
            "raw_csv_checksums": existing_manifest.get("raw_csv_checksums") or collect_raw_checksums(),
            "source_code_checksums": collect_source_checksums(),
        })
        tmp_manifest = manifest_path.with_suffix(".json.tmp")
        tmp_manifest.write_text(json.dumps(existing_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)

    return {
        "comparison": comparison_df,
        "cv_folds": cv_df,
        "feature_importance": fi_df,
        "error_breakdown": err_breakdown_df,
        "error_breakdown_extended": err_ext_df,
        "sensitivity_checks": sensitivity_df,
        "bias_risk_summary": bias_risk_df,
        "ablation_study": ablation_df,
        "origin_checks": origin_checks_df,
        "validation_predictions": val_pred_df,
        "test_predictions": test_pred_out,
        "summary": summary,
    }


def verify_five_window_origin_parity(
    train_start_date: str = "2016-01-01",
    tables: Optional[
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
    ] = None,
) -> pd.DataFrame:
    """F05 & F12: Đối chiếu ma trận X theo từng origin (5 cửa sổ 2017) với mốc cuối 2017-08-15."""
    loaded_tables = tables if tables is not None else load_clean_tables_tuple()
    getter = create_origin_feature_cache(train_start_date=train_start_date, tables=loaded_tables)
    ref_tr, ref_te = getter("2017-08-15")
    windows = [
        ("CV_Fold1", "2017-06-12", "2017-06-13", "2017-06-28"),
        ("CV_Fold2", "2017-06-28", "2017-06-29", "2017-07-14"),
        ("CV_Fold3", "2017-07-14", "2017-07-15", "2017-07-30"),
        ("Holdout", "2017-07-30", "2017-07-31", "2017-08-15"),
        ("Final_Test", "2017-08-15", "2017-08-16", "2017-08-31"),
    ]
    rows: List[Dict[str, Any]] = []
    for win_name, origin_str, eval_start_str, eval_end_str in windows:
        tr_o, te_o = getter(origin_str)
        o_ts = pd.Timestamp(origin_str)
        ev_s = pd.Timestamp(eval_start_str)
        ev_e = pd.Timestamp(eval_end_str)

        fit_o = tr_o[tr_o["date"] <= o_ts][FEATURE_COLUMNS].to_numpy()
        fit_ref = ref_tr[ref_tr["date"] <= o_ts][FEATURE_COLUMNS].to_numpy()
        fit_eq = bool(np.array_equal(fit_o, fit_ref, equal_nan=True))

        if win_name == "Final_Test":
            eval_o = te_o[FEATURE_COLUMNS].to_numpy()
            eval_ref = ref_te[FEATURE_COLUMNS].to_numpy()
        else:
            m_o = (tr_o["date"] >= ev_s) & (tr_o["date"] <= ev_e)
            m_r = (ref_tr["date"] >= ev_s) & (ref_tr["date"] <= ev_e)
            eval_o = tr_o.loc[m_o, FEATURE_COLUMNS].to_numpy()
            eval_ref = ref_tr.loc[m_r, FEATURE_COLUMNS].to_numpy()
        eval_eq = bool(np.array_equal(eval_o, eval_ref, equal_nan=True))

        rows.append({
            "window": win_name,
            "origin_date": origin_str,
            "eval_range": f"{eval_start_str}..{eval_end_str}",
            "n_fit_rows": int(len(fit_o)),
            "n_eval_rows": int(len(eval_o)),
            "fit_X_parity_100pct": fit_eq,
            "eval_X_parity_100pct": eval_eq,
        })
    return pd.DataFrame(rows)


def _compare_window_components(
    fit_o: pd.DataFrame,
    fit_ref: pd.DataFrame,
    eval_o: pd.DataFrame,
    eval_ref: pd.DataFrame,
    is_final_test: bool,
) -> Dict[str, Any]:
    """F05: So sánh từng thành phần cấp cho fit/predict giữa origin riêng và mốc 2017-08-15."""
    row_cnt_ok = (len(fit_o) == len(fit_ref)) and (len(eval_o) == len(eval_ref))

    fit_id_ok = bool(
        np.array_equal(fit_o["id"].to_numpy(), fit_ref["id"].to_numpy())
        and np.array_equal(fit_o["date"].to_numpy(), fit_ref["date"].to_numpy())
    )
    eval_id_ok = bool(
        np.array_equal(eval_o["id"].to_numpy(), eval_ref["id"].to_numpy())
        and np.array_equal(eval_o["date"].to_numpy(), eval_ref["date"].to_numpy())
    )
    id_date_ok = bool(row_cnt_ok and fit_id_ok and eval_id_ok)

    fit_x_ok = bool(
        np.array_equal(
            fit_o[FEATURE_COLUMNS].to_numpy(),
            fit_ref[FEATURE_COLUMNS].to_numpy(),
            equal_nan=True,
        )
    )
    eval_x_ok = bool(
        np.array_equal(
            eval_o[FEATURE_COLUMNS].to_numpy(),
            eval_ref[FEATURE_COLUMNS].to_numpy(),
            equal_nan=True,
        )
    )

    fit_y_ok = bool(
        np.array_equal(fit_o["sales"].to_numpy(), fit_ref["sales"].to_numpy(), equal_nan=True)
        and np.array_equal(
            fit_o["target_log1p"].to_numpy(),
            fit_ref["target_log1p"].to_numpy(),
            equal_nan=True,
        )
    )
    fit_rel_ok = bool(
        np.array_equal(
            fit_o["is_reliable_target"].to_numpy(dtype=bool),
            fit_ref["is_reliable_target"].to_numpy(dtype=bool),
        )
    )
    fit_w_o = np.where(fit_o["is_actual_holiday"].to_numpy() == 1, HOLIDAY_WEIGHT, 1.0)
    fit_w_r = np.where(fit_ref["is_actual_holiday"].to_numpy() == 1, HOLIDAY_WEIGHT, 1.0)
    fit_w_ok = bool(np.array_equal(fit_w_o, fit_w_r))

    if is_final_test:
        y_ok = fit_y_ok
        rel_ok = fit_rel_ok
        eval_w_o = np.where(eval_o["is_actual_holiday"].to_numpy() == 1, HOLIDAY_WEIGHT, 1.0)
        eval_w_r = np.where(eval_ref["is_actual_holiday"].to_numpy() == 1, HOLIDAY_WEIGHT, 1.0)
        wmae_w_ok = bool(fit_w_ok and np.array_equal(eval_w_o, eval_w_r))
    else:
        eval_y_ok = bool(
            np.array_equal(eval_o["sales"].to_numpy(), eval_ref["sales"].to_numpy(), equal_nan=True)
            and np.array_equal(
                eval_o["target_log1p"].to_numpy(),
                eval_ref["target_log1p"].to_numpy(),
                equal_nan=True,
            )
        )
        eval_rel_ok = bool(
            np.array_equal(
                eval_o["is_reliable_target"].to_numpy(dtype=bool),
                eval_ref["is_reliable_target"].to_numpy(dtype=bool),
            )
        )
        eval_w_o = np.where(eval_o["is_actual_holiday"].to_numpy() == 1, HOLIDAY_WEIGHT, 1.0)
        eval_w_r = np.where(eval_ref["is_actual_holiday"].to_numpy() == 1, HOLIDAY_WEIGHT, 1.0)
        y_ok = bool(fit_y_ok and eval_y_ok)
        rel_ok = bool(fit_rel_ok and eval_rel_ok)
        wmae_w_ok = bool(fit_w_ok and np.array_equal(eval_w_o, eval_w_r))

    all_ok = bool(id_date_ok and fit_x_ok and eval_x_ok and y_ok and rel_ok and wmae_w_ok)
    return {
        "n_fit_rows": int(len(fit_o)),
        "n_eval_rows": int(len(eval_o)),
        "row_count_parity_100pct": row_cnt_ok,
        "id_date_parity_100pct": id_date_ok,
        "fit_X_parity_100pct": fit_x_ok,
        "eval_X_parity_100pct": eval_x_ok,
        "y_parity_100pct": y_ok,
        "reliable_mask_parity_100pct": rel_ok,
        "wmae_weights_parity_100pct": wmae_w_ok,
        "all_components_parity_100pct": all_ok,
    }


def verify_origin_parity_all_windows(
    train_start_date: str = "2016-01-01",
    tables: Optional[
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
    ] = None,
    save_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """F05: Đối chiếu 100% thành phần cấp cho fit/predict/early_stopping trên đủ 8 cửa sổ thực tế.

    Args:
        train_start_date: Ngày bắt đầu chuỗi huấn luyện (mặc định ``"2016-01-01"``).
        tables: Bộ 6 bảng sạch tùy chọn; tự nạp từ Parquet nếu ``None``.
        save_dir: Thư mục tùy chọn để xuất ``origin_parity_8w.csv`` và ``origin_parity_8w.txt``.

    Returns:
        DataFrame 8 dòng tương ứng 3 Inner Folds, 3 Outer Folds, Holdout Window và Final Refit Window.
    """
    loaded_tables = tables if tables is not None else load_clean_tables_tuple()
    tr_dates_all = pd.to_datetime(loaded_tables[0]["date"])
    unique_dates = np.sort(tr_dates_all[tr_dates_all >= pd.Timestamp(train_start_date)].unique())
    holdout_days = 16
    holdout_cutoff = pd.Timestamp(unique_dates[-holdout_days])
    holdout_origin = pd.Timestamp(unique_dates[-holdout_days - 1])
    final_origin = pd.Timestamp(unique_dates[-1])
    cv_dates = unique_dates[:-holdout_days]

    tscv = TimeSeriesSplit(n_splits=3, test_size=16)
    inner_specs: List[Tuple[str, str, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
    outer_specs: List[Tuple[str, str, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
    for fold_idx, (tr_d_idx, va_d_idx) in enumerate(tscv.split(cv_dates), start=1):
        tr_end_d = pd.Timestamp(cv_dates[tr_d_idx[-1]])
        va_start_d = pd.Timestamp(cv_dates[va_d_idx[0]])
        va_end_d = pd.Timestamp(cv_dates[va_d_idx[-1]])
        inner_cut_d = pd.Timestamp(cv_dates[tr_d_idx[-16]])
        inner_orig_d = (
            pd.Timestamp(cv_dates[tr_d_idx[-17]])
            if len(tr_d_idx) >= 17
            else pd.Timestamp(cv_dates[tr_d_idx[0]])
        )
        inner_specs.append((
            f"Inner Fold {fold_idx}",
            "LightGBM early_stopping & Ablation",
            inner_orig_d,
            inner_orig_d,
            inner_cut_d,
            tr_end_d,
        ))
        outer_specs.append((
            f"Outer Fold {fold_idx}",
            "3-Fold Rolling-Origin CV & Ablation",
            tr_end_d,
            tr_end_d,
            va_start_d,
            va_end_d,
        ))

    extra_specs: List[Tuple[str, str, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = [
        (
            "Holdout Window",
            "6-Model Final Holdout Evaluation",
            holdout_origin,
            holdout_origin,
            holdout_cutoff,
            final_origin,
        ),
        (
            "Final Refit Window",
            "Final Refit & Kaggle Test Forecast",
            final_origin,
            final_origin,
            pd.Timestamp(TEST_START),
            pd.Timestamp(TEST_END),
        ),
    ]

    getter = create_origin_feature_cache(train_start_date=train_start_date, tables=loaded_tables)
    ref_tr, ref_te = getter(final_origin)

    rows: List[Dict[str, Any]] = []
    for win_name, stage_lbl, orig_d, fit_end_d, ev_s, ev_e in inner_specs + outer_specs + extra_specs:
        tr_o, te_o = getter(orig_d)
        is_final_test = (win_name == "Final Refit Window")
        fit_o = tr_o[tr_o["date"] <= fit_end_d]
        fit_ref = ref_tr[ref_tr["date"] <= fit_end_d]
        if is_final_test:
            eval_o = te_o
            eval_ref = ref_te
        else:
            eval_o = tr_o[(tr_o["date"] >= ev_s) & (tr_o["date"] <= ev_e)]
            eval_ref = ref_tr[(ref_tr["date"] >= ev_s) & (ref_tr["date"] <= ev_e)]

        cmp_res = _compare_window_components(fit_o, fit_ref, eval_o, eval_ref, is_final_test)
        rows.append({
            "window": win_name,
            "stage": stage_lbl,
            "origin_date": str(orig_d.date()),
            "fit_end_date": str(fit_end_d.date()),
            "eval_range": f"{ev_s.date()}..{ev_e.date()}",
            **cmp_res,
        })

    out_df = pd.DataFrame(rows)
    if save_dir is not None:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(save_path / "origin_parity_8w.csv", index=False, encoding="utf-8-sig")
        n_pass = int(out_df["all_components_parity_100pct"].sum())
        summary_lines = [
            f"F05 ORIGIN PARITY 8-WINDOW AUDIT ({n_pass}/{len(out_df)} WINDOWS 100% IDENTICAL)",
            f"Reference matrix origin: {final_origin.date()} | Features checked: {len(FEATURE_COLUMNS)}",
            "Components verified per window: n_rows, id, date, X, y (sales/target_log1p), "
            "is_reliable_target, WMAE holiday weights.",
            "",
            out_df.to_string(index=False),
        ]
        (save_path / "origin_parity_8w.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    return out_df


def run_target_imputation_ab(
    train_start_date: str = "2016-01-01",
    save_outputs: bool = True,
    verbose: bool = True,
    tables: Optional[
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
    ] = None,
) -> pd.DataFrame:
    """E04: Thực nghiệm đối chứng A/B giữ nguyên lưới đặc trưng X, so sánh fit full vs fit reliable-only.

    Args:
        train_start_date: Ngày bắt đầu chuỗi huấn luyện (mặc định ``"2016-01-01"``).
        save_outputs: Lưu ``data/processed/target_imputation_ab.csv`` khi ``True``.
        verbose: In tiến độ và tóm tắt kết quả nếu ``True``.
        tables: Bộ 6 bảng sạch tùy chọn; tự nạp từ Parquet nếu ``None``.

    Returns:
        DataFrame đối chiếu 2 phương án A (Full_Cleaned_Target) và B (Reliable_Observed_Only)
        trên 3 Outer CV Folds và Holdout 16 ngày (chấm trên cùng tập ``is_reliable_target == True``).
    """
    loaded_tables = tables if tables is not None else load_clean_tables_tuple()
    tr_dates_all = pd.to_datetime(loaded_tables[0]["date"])
    unique_dates = np.sort(tr_dates_all[tr_dates_all >= pd.Timestamp(train_start_date)].unique())
    holdout_days = 16
    holdout_cutoff = pd.Timestamp(unique_dates[-holdout_days])
    holdout_origin = pd.Timestamp(unique_dates[-holdout_days - 1])
    cv_dates = unique_dates[:-holdout_days]

    tscv = TimeSeriesSplit(n_splits=3, test_size=16)
    getter = create_origin_feature_cache(train_start_date=train_start_date, tables=loaded_tables)

    fold_specs: List[Tuple[str, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
    for fold_idx, (tr_d_idx, va_d_idx) in enumerate(tscv.split(cv_dates), start=1):
        tr_end_d = pd.Timestamp(cv_dates[tr_d_idx[-1]])
        va_start_d = pd.Timestamp(cv_dates[va_d_idx[0]])
        va_end_d = pd.Timestamp(cv_dates[va_d_idx[-1]])
        in_cut_d = pd.Timestamp(cv_dates[tr_d_idx[-16]])
        in_orig_d = (
            pd.Timestamp(cv_dates[tr_d_idx[-17]])
            if len(tr_d_idx) >= 17
            else pd.Timestamp(cv_dates[tr_d_idx[0]])
        )
        fold_specs.append((f"CV_Fold{fold_idx}", in_orig_d, in_cut_d, tr_end_d, va_start_d, va_end_d))

    records_raw: Dict[Tuple[str, str], Dict[str, Any]] = {}
    iters_a: List[int] = []
    iters_b: List[int] = []

    for win_name, in_orig_d, in_cut_d, tr_end_d, va_start_d, va_end_d in fold_specs:
        grid_in, _ = getter(in_orig_d)
        tr_in_full = grid_in[grid_in["date"] < in_cut_d]
        va_in_full = grid_in[(grid_in["date"] >= in_cut_d) & (grid_in["date"] <= tr_end_d)]

        grid_out, _ = getter(tr_end_d)
        tr_full = grid_out[grid_out["date"] <= tr_end_d]
        va_sub = grid_out[(grid_out["date"] >= va_start_d) & (grid_out["date"] <= va_end_d)]

        rel_eval = va_sub["is_reliable_target"].to_numpy(dtype=bool)
        va_rel = va_sub.loc[rel_eval]
        y_true_rel = va_rel["sales"].to_numpy(dtype=np.float64)
        hol_rel = va_rel["is_actual_holiday"].to_numpy()

        # Phương án A: Fit trên toàn bộ nhãn đã làm sạch
        preds_a, sec_a, it_a = _fit_and_predict_lgb_fold_cols(
            tr_full, va_rel, FEATURE_COLUMNS, tr_inner_df=tr_in_full, va_inner_df=va_in_full
        )
        iters_a.append(it_a)
        m_a = compute_metrics(y_true_rel, preds_a, hol_rel)
        records_raw[("Full_Cleaned_Target", win_name)] = {
            "method": "Full_Cleaned_Target",
            "window": win_name,
            "n_fit": int(len(tr_full)),
            "n_eval": int(len(va_rel)),
            "best_iter": int(it_a),
            "RMSLE": float(m_a["RMSLE"]),
            "WMAE": float(m_a["WMAE"]),
            "RMSE": float(m_a["RMSE"]),
            "Bias": float(np.mean(preds_a - y_true_rel)),
            "fit_sec": sec_a,
        }

        # Phương án B: Chỉ giữ dòng is_reliable_target == True trong fit() và early_stopping
        tr_in_rel = tr_in_full[tr_in_full["is_reliable_target"].astype(bool)]
        va_in_rel = va_in_full[va_in_full["is_reliable_target"].astype(bool)]
        tr_rel = tr_full[tr_full["is_reliable_target"].astype(bool)]
        preds_b, sec_b, it_b = _fit_and_predict_lgb_fold_cols(
            tr_rel, va_rel, FEATURE_COLUMNS, tr_inner_df=tr_in_rel, va_inner_df=va_in_rel
        )
        iters_b.append(it_b)
        m_b = compute_metrics(y_true_rel, preds_b, hol_rel)
        records_raw[("Reliable_Observed_Only", win_name)] = {
            "method": "Reliable_Observed_Only",
            "window": win_name,
            "n_fit": int(len(tr_rel)),
            "n_eval": int(len(va_rel)),
            "best_iter": int(it_b),
            "RMSLE": float(m_b["RMSLE"]),
            "WMAE": float(m_b["WMAE"]),
            "RMSE": float(m_b["RMSE"]),
            "Bias": float(np.mean(preds_b - y_true_rel)),
            "fit_sec": sec_b,
        }
        if verbose:
            print(
                f"  [E04 {win_name}] A(Full): RMSLE={m_a['RMSLE']:.5f}, WMAE={m_a['WMAE']:.3f} | "
                f"B(Reliable): RMSLE={m_b['RMSLE']:.5f}, WMAE={m_b['WMAE']:.3f}"
            )

    # Holdout 16 ngày
    med_it_a = int(np.median(iters_a)) if iters_a else 350
    med_it_b = int(np.median(iters_b)) if iters_b else 350
    grid_hold, _ = getter(holdout_origin)
    cv_pool_a = grid_hold[grid_hold["date"] < holdout_cutoff]
    cv_pool_b = cv_pool_a[cv_pool_a["is_reliable_target"].astype(bool)]
    hold_sub = grid_hold[grid_hold["date"] >= holdout_cutoff]
    hold_rel = hold_sub[hold_sub["is_reliable_target"].astype(bool)]
    y_hold_rel = hold_rel["sales"].to_numpy(dtype=np.float64)
    hol_hold_rel = hold_rel["is_actual_holiday"].to_numpy()

    _, ph_a, sh_a = _fit_and_predict_fixed("LightGBM", cv_pool_a, hold_rel, lgb_n_estimators=med_it_a)
    ma_h = compute_metrics(y_hold_rel, ph_a, hol_hold_rel)
    records_raw[("Full_Cleaned_Target", "Holdout")] = {
        "method": "Full_Cleaned_Target",
        "window": "Holdout",
        "n_fit": int(len(cv_pool_a)),
        "n_eval": int(len(hold_rel)),
        "best_iter": med_it_a,
        "RMSLE": float(ma_h["RMSLE"]),
        "WMAE": float(ma_h["WMAE"]),
        "RMSE": float(ma_h["RMSE"]),
        "Bias": float(np.mean(ph_a - y_hold_rel)),
        "fit_sec": sh_a,
    }

    _, ph_b, sh_b = _fit_and_predict_fixed("LightGBM", cv_pool_b, hold_rel, lgb_n_estimators=med_it_b)
    mb_h = compute_metrics(y_hold_rel, ph_b, hol_hold_rel)
    records_raw[("Reliable_Observed_Only", "Holdout")] = {
        "method": "Reliable_Observed_Only",
        "window": "Holdout",
        "n_fit": int(len(cv_pool_b)),
        "n_eval": int(len(hold_rel)),
        "best_iter": med_it_b,
        "RMSLE": float(mb_h["RMSLE"]),
        "WMAE": float(mb_h["WMAE"]),
        "RMSE": float(mb_h["RMSE"]),
        "Bias": float(np.mean(ph_b - y_hold_rel)),
        "fit_sec": sh_b,
    }
    if verbose:
        print(
            f"  [E04 Holdout] A(Full): RMSLE={ma_h['RMSLE']:.5f}, WMAE={ma_h['WMAE']:.3f} | "
            f"B(Reliable): RMSLE={mb_h['RMSLE']:.5f}, WMAE={mb_h['WMAE']:.3f}"
        )

    ordered_wins = ["CV_Fold1", "CV_Fold2", "CV_Fold3", "Holdout"]
    out_rows: List[Dict[str, Any]] = []
    for meth in ("Full_Cleaned_Target", "Reliable_Observed_Only"):
        for w_lbl in ordered_wins:
            rec_a = records_raw[("Full_Cleaned_Target", w_lbl)]
            rec = dict(records_raw[(meth, w_lbl)])
            d_r = 0.0 if meth == "Full_Cleaned_Target" else rec["RMSLE"] - rec_a["RMSLE"]
            d_w = 0.0 if meth == "Full_Cleaned_Target" else rec["WMAE"] - rec_a["WMAE"]
            out_rows.append({
                "method": rec["method"],
                "window": rec["window"],
                "n_fit": rec["n_fit"],
                "n_eval": rec["n_eval"],
                "best_iter": rec["best_iter"],
                "RMSLE": round(rec["RMSLE"], 5),
                "WMAE": round(rec["WMAE"], 3),
                "RMSE": round(rec["RMSE"], 3),
                "Bias": round(rec["Bias"], 3),
                "delta_RMSLE_B_minus_A": round(d_r, 5),
                "delta_WMAE_B_minus_A": round(d_w, 3),
                "fit_sec": round(rec["fit_sec"], 3),
            })

    out_df = pd.DataFrame(out_rows)
    if save_outputs:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(PROCESSED_DATA_DIR / "target_imputation_ab.csv", index=False, encoding="utf-8-sig")
    return out_df


def evaluate_suspect_10x_downstream_sensitivity(
    train_start_date: str = "2016-01-01",
    save_outputs: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """T03: Đo tác động thực nghiệm của nhóm nghi vấn is_suspect_10x (8x–25x) lên FE_beta & CV_RMSLE/CV_WMAE."""
    from .eda_stats import compute_promo_fe_beta_on_master

    master_p = PROCESSED_DATA_DIR / "master_table.parquet"
    real_sens_p = PROCESSED_DATA_DIR / "outlier_sensitivity_real.csv"
    cv_p = PROCESSED_DATA_DIR / "cv_fold_metrics.csv"

    master_df = pd.read_parquet(master_p)
    fe_keep = compute_promo_fe_beta_on_master(master_df)

    master_cf = master_df.copy()
    if "is_suspect_10x" in master_cf.columns:
        m_susp = master_cf["is_suspect_10x"].to_numpy(dtype=bool)
        master_cf.loc[m_susp, "sales"] = (
            master_cf.loc[m_susp, "sales"].astype(np.float64) / 10.0
        ).astype(master_cf["sales"].dtype)
    fe_div10 = compute_promo_fe_beta_on_master(master_cf)
    del master_cf, master_df

    cv_df = pd.read_csv(cv_p)
    lgb_cv = cv_df[cv_df["model"] == "LightGBM"]
    cv_rmsle_keep = float(lgb_cv["RMSLE"].mean())
    cv_wmae_keep = float(lgb_cv["WMAE"].mean())

    loaded_tables = load_clean_tables_tuple()
    train_keep = loaded_tables[0]
    train_cf = train_keep.copy()
    if "is_suspect_10x" in train_cf.columns:
        t_susp = train_cf["is_suspect_10x"].to_numpy(dtype=bool)
        for col in ("sales", "sales_clean"):
            if col in train_cf.columns:
                train_cf.loc[t_susp, col] = (train_cf.loc[t_susp, col].astype(np.float64) / 10.0).astype(np.float32)

    cf_tables = (train_cf, *loaded_tables[1:])
    getter_keep = create_origin_feature_cache(train_start_date=train_start_date, tables=loaded_tables)
    getter_cf = create_origin_feature_cache(train_start_date=train_start_date, tables=cf_tables)

    tr_dates_all = pd.to_datetime(train_keep["date"])
    unique_dates = np.sort(tr_dates_all[tr_dates_all >= pd.Timestamp(train_start_date)].unique())
    cv_dates = unique_dates[:-16]
    tscv = TimeSeriesSplit(n_splits=3, test_size=16)

    cf_fold_rmsle: List[float] = []
    cf_fold_wmae: List[float] = []
    for fold_idx, (tr_d_idx, va_d_idx) in enumerate(tscv.split(cv_dates), start=1):
        tr_end_d = pd.Timestamp(cv_dates[tr_d_idx[-1]])
        va_start_d = pd.Timestamp(cv_dates[va_d_idx[0]])
        va_end_d = pd.Timestamp(cv_dates[va_d_idx[-1]])
        inner_cutoff = pd.Timestamp(cv_dates[tr_d_idx[-16]])
        inner_train_end = (
            pd.Timestamp(cv_dates[tr_d_idx[-17]])
            if len(tr_d_idx) >= 17
            else pd.Timestamp(cv_dates[tr_d_idx[0]])
        )

        grid_in_cf, _ = getter_cf(inner_train_end)
        tr_in_cf = grid_in_cf[grid_in_cf["date"] < inner_cutoff]
        va_in_cf = grid_in_cf[(grid_in_cf["date"] >= inner_cutoff) & (grid_in_cf["date"] <= tr_end_d)]

        grid_out_cf, _ = getter_cf(tr_end_d)
        tr_sub_cf = grid_out_cf[grid_out_cf["date"] <= tr_end_d]
        va_sub_cf = grid_out_cf[(grid_out_cf["date"] >= va_start_d) & (grid_out_cf["date"] <= va_end_d)]

        grid_out_keep, _ = getter_keep(tr_end_d)
        va_sub_keep = grid_out_keep[(grid_out_keep["date"] >= va_start_d) & (grid_out_keep["date"] <= va_end_d)]

        preds_va, _, _ = _fit_and_predict_lgb_fold_cols(
            tr_sub_cf, va_sub_cf, FEATURE_COLUMNS, tr_inner_df=tr_in_cf, va_inner_df=va_in_cf
        )
        rel_mask = va_sub_keep["is_reliable_target"].to_numpy(dtype=bool)
        m_eval = compute_metrics(
            va_sub_keep.loc[rel_mask, "sales"].to_numpy(),
            preds_va[rel_mask],
            va_sub_keep.loc[rel_mask, "is_actual_holiday"].to_numpy(),
        )
        cf_fold_rmsle.append(float(m_eval["RMSLE"]))
        cf_fold_wmae.append(float(m_eval["WMAE"]))
        if verbose:
            print(
                f"  [T03 SuspectDiv10 Fold {fold_idx}] RMSLE={m_eval['RMSLE']:.5f}, WMAE={m_eval['WMAE']:.3f}"
            )

    cv_rmsle_div10 = float(np.mean(cf_fold_rmsle))
    cv_wmae_div10 = float(np.mean(cf_fold_wmae))

    sens_df = pd.read_csv(real_sens_p)
    sens_df.loc[sens_df["scenario"] == "Keep_Original_Suspect_10x_Selected", "fe_beta"] = round(
        fe_keep["fe_beta"], 4
    )
    sens_df.loc[sens_df["scenario"] == "Keep_Original_Suspect_10x_Selected", "fe_beta_delta"] = 0.0
    sens_df.loc[sens_df["scenario"] == "Keep_Original_Suspect_10x_Selected", "cv_rmsle_mean"] = round(
        cv_rmsle_keep, 5
    )
    sens_df.loc[sens_df["scenario"] == "Keep_Original_Suspect_10x_Selected", "cv_rmsle_delta"] = 0.0
    sens_df.loc[sens_df["scenario"] == "Keep_Original_Suspect_10x_Selected", "cv_wmae_mean"] = round(
        cv_wmae_keep, 3
    )
    sens_df.loc[sens_df["scenario"] == "Keep_Original_Suspect_10x_Selected", "cv_wmae_delta"] = 0.0

    m_cf_row = sens_df["scenario"] == "Hypothetical_Div10_Suspect_10x_Counterfactual"
    sens_df.loc[m_cf_row, "fe_beta"] = round(fe_div10["fe_beta"], 4)
    sens_df.loc[m_cf_row, "fe_beta_delta"] = round(fe_div10["fe_beta"] - fe_keep["fe_beta"], 4)
    sens_df.loc[m_cf_row, "cv_rmsle_mean"] = round(cv_rmsle_div10, 5)
    sens_df.loc[m_cf_row, "cv_rmsle_delta"] = round(cv_rmsle_div10 - cv_rmsle_keep, 5)
    sens_df.loc[m_cf_row, "cv_wmae_mean"] = round(cv_wmae_div10, 3)
    sens_df.loc[m_cf_row, "cv_wmae_delta"] = round(cv_wmae_div10 - cv_wmae_keep, 3)

    if save_outputs:
        sens_df.to_csv(real_sens_p, index=False, encoding="utf-8-sig")
    return sens_df


def load_validation_predictions_with_weights() -> pd.DataFrame:
    """R02: Nạp validation_predictions.parquet và gắn wmae_weight chuẩn xác qua khóa (id, date, store_nbr, family)."""
    val_path = PROCESSED_DATA_DIR / "validation_predictions.parquet"
    master_path = PROCESSED_DATA_DIR / "master_table.parquet"
    if not val_path.exists():
        raise FileNotFoundError(f"Thiếu validation_predictions.parquet tại {val_path}")

    df = pd.read_parquet(val_path)
    if "wmae_weight" in df.columns:
        return df

    if not master_path.exists():
        raise FileNotFoundError(
            "Thiếu cột wmae_weight trong validation_predictions.parquet và không tìm thấy master_table.parquet."
        )
    key_cols = ["id", "date", "store_nbr", "family"]
    if not set(key_cols).issubset(df.columns):
        raise ValueError(f"validation_predictions.parquet thiếu khóa định danh bắt buộc: {key_cols}")

    mt_keys = pd.read_parquet(master_path, columns=[*key_cols, "is_actual_holiday"])
    if mt_keys.duplicated(subset=key_cols).any():
        raise ValueError("master_table.parquet có khóa trùng lặp (id, date, store_nbr, family).")

    merged = df.merge(mt_keys, on=key_cols, how="left", validate="one_to_one")
    if merged["is_actual_holiday"].isna().any():
        raise ValueError(
            "Không thể ánh xạ đầy đủ is_actual_holiday theo (id, date, store_nbr, family); "
            "từ chối fallback trọng số mặc định."
        )
    h_vals = pd.to_numeric(merged["is_actual_holiday"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isin(h_vals, [0.0, 1.0]).all():
        raise ValueError("is_actual_holiday chứa giá trị ngoài tập hợp {0, 1}.")

    merged["wmae_weight"] = np.where(h_vals == 1.0, HOLIDAY_WEIGHT, 1.0)
    return merged


def compute_paired_bootstrap_ci(
    val_df: Optional[pd.DataFrame] = None,
    n_boot: int = 2000,
    seed: int = 42,
    save_outputs: bool = False,
) -> pd.DataFrame:
    """R02: Tính Paired Cluster Bootstrap 95% CI cho ΔRMSLE và ΔWMAE theo cặp (store_nbr, family).

    Khóa chặt định danh (id, date, store_nbr, family), bắt buộc đầy đủ sales, pred_best,
    pred_baseline và wmae_weight (> 0, hữu hạn, không fallback trọng số 1); tính RMSLE và WMAE
    trên từng mẫu bootstrap bằng tổng có trọng số chia cho mẫu số toàn cục của mẫu bootstrap.
    """
    if int(n_boot) < 1:
        raise ValueError("n_boot phải >= 1.")

    if val_df is None:
        df = load_validation_predictions_with_weights()
    else:
        df = val_df.copy()

    if df.empty:
        raise ValueError("Bảng đầu vào cho compute_paired_bootstrap_ci đang rỗng.")

    required_cols = {
        "id",
        "date",
        "store_nbr",
        "family",
        "sales",
        "is_reliable_target",
        "pred_best",
        "pred_baseline",
        "wmae_weight",
    }
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Thiếu cột bắt buộc cho compute_paired_bootstrap_ci: {missing_cols}")

    id_cols = ["id", "date", "store_nbr", "family"]
    if df[id_cols].isna().any().any():
        raise ValueError("Khóa định danh (id, date, store_nbr, family) không được chứa giá trị khuyết.")

    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError("Cột date chứa giá trị ngày không hợp lệ.")
    df["date"] = parsed_dates

    if df["id"].duplicated().any():
        raise ValueError("Phát hiện id trùng lặp trong đầu vào compute_paired_bootstrap_ci.")
    if df.duplicated(subset=["date", "store_nbr", "family"]).any():
        raise ValueError("Phát hiện khóa tự nhiên (date, store_nbr, family) trùng lặp.")

    df = df.sort_values(["date", "store_nbr", "family", "id"]).reset_index(drop=True)

    for col_name in ("sales", "pred_best", "pred_baseline", "wmae_weight"):
        vals = pd.to_numeric(df[col_name], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f"Cột {col_name} chứa giá trị NaN/Inf không hợp lệ.")
        if col_name == "wmae_weight":
            if (vals <= 0.0).any():
                raise ValueError("Trọng số wmae_weight phải > 0 trên toàn bộ quan sát.")
        elif (vals < 0.0).any():
            raise ValueError(f"Cột {col_name} không được chứa giá trị âm.")

    if df["is_reliable_target"].isna().any():
        raise ValueError("Cột is_reliable_target không được chứa giá trị khuyết.")

    rel_mask = df["is_reliable_target"].to_numpy(dtype=bool)
    df_rel = df.loc[rel_mask].copy()
    if df_rel.empty:
        raise ValueError("Không có quan sát tin cậy (is_reliable_target == True) để tính bootstrap CI.")

    best_name = (
        str(df_rel["best_model_name"].dropna().iloc[0])
        if "best_model_name" in df_rel.columns and df_rel["best_model_name"].notna().any()
        else "LightGBM"
    )

    comparator_specs: List[Tuple[str, str, str]] = [
        ("pred_baseline", "Seasonal Naive (Same-DOW)", "Kiểm định xác nhận chính — Confirmatory"),
        ("pred_hgb", "HistGradientBoosting", "So sánh bổ trợ — Auxiliary, chưa hiệu chỉnh đa so sánh"),
        ("pred_rf", "Random Forest", "So sánh bổ trợ — Auxiliary, chưa hiệu chỉnh đa so sánh"),
    ]
    available_specs = [spec for spec in comparator_specs if spec[0] in df_rel.columns]

    yt = pd.to_numeric(df_rel["sales"], errors="coerce").to_numpy(dtype=np.float64)
    yb = pd.to_numeric(df_rel["pred_best"], errors="coerce").to_numpy(dtype=np.float64)
    w_arr = pd.to_numeric(df_rel["wmae_weight"], errors="coerce").to_numpy(dtype=np.float64)
    log_yt = np.log1p(yt)
    se_best = (np.log1p(yb) - log_yt) ** 2
    wae_best = w_arr * np.abs(yt - yb)

    cluster_codes, _ = pd.factorize(pd.MultiIndex.from_frame(df_rel[["store_nbr", "family"]]), sort=True)
    n_clusters = int(cluster_codes.max()) + 1
    n_obs = int(len(df_rel))

    n_g = np.bincount(cluster_codes, minlength=n_clusters).astype(np.float64)
    w_g = np.bincount(cluster_codes, weights=w_arr, minlength=n_clusters)
    ss_best_g = np.bincount(cluster_codes, weights=se_best, minlength=n_clusters)
    wae_best_g = np.bincount(cluster_codes, weights=wae_best, minlength=n_clusters)

    # Dùng chung mẫu cụm cho mọi cặp đối sánh (paired bootstrap) để giữ đúng cấu trúc phương sai ghép cặp
    rng = np.random.default_rng(int(seed))
    probs = np.full(n_clusters, 1.0 / float(n_clusters), dtype=np.float64)
    n_b = int(n_boot)
    batch_size = min(n_b, 2000)

    comp_arrays: Dict[str, Tuple[np.ndarray, np.ndarray, float, float]] = {}
    for col_name, _, _ in available_specs:
        yc = pd.to_numeric(df_rel[col_name], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(yc).all() or (yc < 0.0).any():
            raise ValueError(f"Cột {col_name} chứa giá trị NaN/Inf hoặc âm trên tập tin cậy.")
        se_c = (np.log1p(yc) - log_yt) ** 2
        wae_c = w_arr * np.abs(yt - yc)
        ss_c_g = np.bincount(cluster_codes, weights=se_c, minlength=n_clusters)
        wae_c_g = np.bincount(cluster_codes, weights=wae_c, minlength=n_clusters)
        comp_arrays[col_name] = (
            ss_c_g,
            wae_c_g,
            float(np.sqrt(ss_c_g.sum() / n_g.sum())),
            float(wae_c_g.sum() / w_g.sum()),
        )

    best_rmsle = float(np.sqrt(ss_best_g.sum() / n_g.sum()))
    best_wmae = float(wae_best_g.sum() / w_g.sum())

    boot_delta_rmsle: Dict[str, List[np.ndarray]] = {c: [] for c, _, _ in available_specs}
    boot_delta_wmae: Dict[str, List[np.ndarray]] = {c: [] for c, _, _ in available_specs}

    done = 0
    while done < n_b:
        cur = min(batch_size, n_b - done)
        counts = rng.multinomial(n_clusters, probs, size=cur).astype(np.float64)
        n_tot = counts @ n_g
        w_tot = counts @ w_g
        rmsle_b = np.sqrt((counts @ ss_best_g) / n_tot)
        wmae_b = (counts @ wae_best_g) / w_tot
        for col_name, _, _ in available_specs:
            ss_c_g, wae_c_g, _, _ = comp_arrays[col_name]
            rmsle_c = np.sqrt((counts @ ss_c_g) / n_tot)
            wmae_c = (counts @ wae_c_g) / w_tot
            boot_delta_rmsle[col_name].append(rmsle_b - rmsle_c)
            boot_delta_wmae[col_name].append(wmae_b - wmae_c)
        done += cur

    rows: List[Dict[str, Any]] = []
    for col_name, comp_label, role_label in available_specs:
        _, _, comp_rmsle, comp_wmae = comp_arrays[col_name]
        dr_samples = np.concatenate(boot_delta_rmsle[col_name])
        dw_samples = np.concatenate(boot_delta_wmae[col_name])
        dr_lo, dr_hi = np.percentile(dr_samples, [2.5, 97.5])
        dw_lo, dw_hi = np.percentile(dw_samples, [2.5, 97.5])
        delta_r = best_rmsle - comp_rmsle
        delta_w = best_wmae - comp_wmae
        rows.append({
            "comparison": f"{best_name} vs {comp_label}",
            "role": role_label,
            "best_model": best_name,
            "comparator_model": comp_label,
            "cluster_unit": "(store_nbr, family)",
            "n_clusters": n_clusters,
            "n_reliable_obs": n_obs,
            "n_boot": n_b,
            "seed": int(seed),
            "best_rmsle": round(best_rmsle, 5),
            "comparator_rmsle": round(comp_rmsle, 5),
            "delta_rmsle": round(delta_r, 5),
            "delta_rmsle_ci95_low": round(float(dr_lo), 5),
            "delta_rmsle_ci95_high": round(float(dr_hi), 5),
            "best_wmae": round(best_wmae, 3),
            "comparator_wmae": round(comp_wmae, 3),
            "delta_wmae": round(delta_w, 3),
            "delta_wmae_ci95_low": round(float(dw_lo), 3),
            "delta_wmae_ci95_high": round(float(dw_hi), 3),
            "ci95_excludes_zero_rmsle": bool(dr_hi < 0.0 or dr_lo > 0.0),
            "ci95_excludes_zero_wmae": bool(dw_hi < 0.0 or dw_lo > 0.0),
        })

    out_df = pd.DataFrame(rows)
    if save_outputs:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(PROCESSED_DATA_DIR / "paired_bootstrap_ci.csv", index=False, encoding="utf-8-sig")
    return out_df


if __name__ == "__main__":
    out = run_modeling_pipeline(save_outputs=True, verbose=True)
    print("\n=== BANG XEP HANG MO HINH (BQ-04) ===")
    print(out["comparison"].to_string(index=False))
    print("\n=== PHAN RA SAI SO HOLDOUT ===")
    print(out["error_breakdown"].head(12).to_string(index=False))
    print("\n=== TOP 12 FEATURE IMPORTANCE ===")
    print(out["feature_importance"].head(12).to_string(index=False))
    print("\n=== TOM TAT DU BAO TEST ===")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2))
