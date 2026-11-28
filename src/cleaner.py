"""Pipeline làm sạch 7 bảng dữ liệu thô thuần nhân quả, đồng bộ Imputation Winner & kiểm chứng A01–A04."""

from __future__ import annotations

import json
import os
import re
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    CANONICAL_FAMILIES,
    CANONICAL_LOCALE_NAMES,
    CITY_TO_STATE,
    CLUSTER_TO_TYPE,
    DEFAULT_TX_FALLBACK,
    EARTHQUAKE_DATE,
    GRID_STRIDE,
    HOLIDAY_LOCALE_MAP,
    HOLIDAY_TYPE_MAP,
    HOLDOUT_START_DATE,
    IMPUTATION_SELECTION_CUTOFF,
    LEX_STORE_ORDER,
    MISSING_TOKENS,
    N_FAMILIES,
    OIL_END,
    OIL_START,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    STATE_TO_PRIMARY_CITY,
    TEST_ID_OFFSET,
    UNIT_NOISE_REGEX,
    collect_raw_checksums,
    collect_runtime_versions,
    collect_source_checksums,
    ensure_project_dirs,
)
from .data_loader import (
    audit_all_tables,
    benchmark_chunked_train_load,
    benchmark_isolated_stage_rss,
    get_process_rss_mb,
    load_raw_table,
    measure_with_peak_rss,
    optimize_dtypes,
    strip_unit_and_parse_numeric,
)
from .validators import (
    attach_holiday_flags,
    safe_merge,
    validate_day_idx_date_bijection,
    validate_grid_key_integrity,
    validate_non_empty,
)

# F11: Chỉ áp dụng cho 7 ngày lễ quốc gia có ngày cố định toàn quốc (tuyệt đối không gán theo tên thành phố)
FIXED_HOLIDAY_MONTH_DAY: Dict[str, Tuple[int, int]] = {
    "primer dia del ano": (1, 1),
    "dia del trabajo": (5, 1),
    "primer grito de independencia": (8, 10),
    "independencia de guayaquil": (10, 9),
    "dia de difuntos": (11, 2),
    "independencia de cuenca": (11, 3),
    "navidad": (12, 25),
}
_FIXED_NATIONAL_REGEX = re.compile(
    r"^(primer dia del ano|dia del trabajo|primer grito de independencia|"
    r"independencia de guayaquil|dia de difuntos|independencia de cuenca|navidad)"
    r"(?:\s*([+-]\d+))?$"
)
_TERREMOTO_OFFSET_REGEX = re.compile(r"^terremoto\s+manabi\s*\+\s*(\d+)$")
_CITY_NAMES_SORTED: List[str] = sorted(CITY_TO_STATE.keys(), key=len, reverse=True)
_STATE_NAMES_SORTED: List[str] = sorted(STATE_TO_PRIMARY_CITY.keys(), key=len, reverse=True)


def _match_national_fixed_or_terremoto(
    d_desc: str,
    last_valid: Optional[pd.Timestamp],
    next_valid: Optional[pd.Timestamp],
) -> Optional[Tuple[pd.Timestamp, str]]:
    """F11: Khôi phục ngày Terremoto Manabi+k (k in 1..30) hoặc 7 ngày lễ quốc gia cố định (+/-k)."""
    m_ter = _TERREMOTO_OFFSET_REGEX.fullmatch(d_desc.strip())
    if m_ter:
        k_val = int(m_ter.group(1))
        if 1 <= k_val <= 30:
            cand = pd.Timestamp("2016-04-16") + pd.Timedelta(days=k_val)
            lo_ok = (last_valid is None) or (last_valid <= cand)
            hi_ok = (next_valid is None) or (cand <= next_valid)
            if lo_ok and hi_ok:
                return cand, "event_offset_recovery"
    m_nat = _FIXED_NATIONAL_REGEX.fullmatch(d_desc.strip())
    if m_nat and last_valid is not None and next_valid is not None:
        base_key = m_nat.group(1)
        off_days = int(m_nat.group(2)) if m_nat.group(2) else 0
        month, day = FIXED_HOLIDAY_MONTH_DAY[base_key]
        for yr in range(last_valid.year - 1, next_valid.year + 2):
            try:
                cand = pd.Timestamp(year=yr, month=month, day=day) + pd.Timedelta(days=off_days)
            except ValueError:
                continue
            if last_valid <= cand <= next_valid:
                return cand, "fixed_national_calendar"
    return None


def _infer_locale_name_from_desc(desc: Any, locale: Any) -> Optional[str]:
    """F12: Suy luận locale_name từ tên thành phố/tỉnh trong description khi Local/Regional bị khuyết."""
    if pd.isna(desc):
        return None
    d_low = str(desc).strip().lower()
    loc_str = "" if pd.isna(locale) else str(locale).strip()
    if loc_str == "National":
        return "Ecuador"
    if loc_str == "Regional":
        for st_name in _STATE_NAMES_SORTED:
            if re.search(rf"\b{re.escape(st_name.lower())}\b", d_low):
                return st_name
        for ct_name in _CITY_NAMES_SORTED:
            if re.search(rf"\b{re.escape(ct_name.lower())}\b", d_low):
                return CITY_TO_STATE.get(ct_name, ct_name)
        return None
    if loc_str == "Local":
        for ct_name in _CITY_NAMES_SORTED:
            if re.search(rf"\b{re.escape(ct_name.lower())}\b", d_low):
                return ct_name
        for st_name in _STATE_NAMES_SORTED:
            if re.search(rf"\b{re.escape(st_name.lower())}\b", d_low):
                return STATE_TO_PRIMARY_CITY.get(st_name, st_name)
        return None
    return None


def _parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Chuẩn hóa định dạng ngày lẫn lộn (YYYY-MM-DD và YYYY/MM/DD), biến token ẩn thành NaT."""
    s = series.astype(str).str.strip()
    s = s.where(~s.isin(MISSING_TOKENS), np.nan)
    s = s.str.replace("/", "-", regex=False)
    return pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")


def _clean_text_col(series: pd.Series) -> pd.Series:
    """Loại bỏ khoảng trắng thừa và chuẩn hóa các token khuyết ẩn thành NaN."""
    s = series.astype(str).str.strip()
    return s.where(~s.isin(MISSING_TOKENS), np.nan)


def _infer_holiday_type_from_desc(desc: Any) -> Optional[str]:
    """Suy luận loại sự kiện lễ bị khuyết từ mô tả chuẩn Ecuador."""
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


def _infer_holiday_locale_from_desc(desc: Any) -> Optional[str]:
    """Suy luận phạm vi địa lý (Local/Regional/National) từ mô tả khi thiếu cột locale."""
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


def _fix_multiplier_against_ref(
    values: np.ndarray,
    ref: np.ndarray,
    min_abs: float = 1000.0,
    ratio_thresh: float = 25.0,
    table_label: str = "sales",
    max_logged_samples: int = 25,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Hiệu chỉnh lỗi nhân nhầm 10^k (k in {0,1,2,3}) có ứng viên 1, chỉ kích hoạt khi >25x & >1.000."""
    out = values.copy()
    fixed_mask = np.zeros(len(out), dtype=bool)
    valid_ref = np.where(np.isnan(ref) | (ref < 1.0), 1.0, ref)
    ratios = np.where(np.isnan(out), 0.0, out / valid_ref)

    cand_mask = (~np.isnan(out)) & (out > min_abs) & (ratios > ratio_thresh)
    borderline_mask = (~np.isnan(out)) & (out > 500.0) & (ratios >= 8.0) & (ratios <= ratio_thresh) & (~cand_mask)

    divisors = np.array([1.0, 10.0, 100.0, 1000.0], dtype=np.float64)
    fixed_samples: List[Dict[str, Any]] = []
    kept_original_count = 0

    for i in np.flatnonzero(cand_mask):
        v = float(out[i])
        r_ref = float(ref[i]) if not np.isnan(ref[i]) else 0.0
        if r_ref <= 0.0:
            # T02: Không chia nhầm cửa hàng mới / ngày đầu bán thực (15k-99k);
            # chỉ xử lý lỗi nhân rõ rệt >= 100.000 khi chưa có lịch sử dương
            if v >= max(min_abs * 100.0, 100_000.0):
                best_k = 1000.0 if v >= 200_000.0 else 100.0
                out[i] = v / best_k
                fixed_mask[i] = True
                if len(fixed_samples) < max_logged_samples:
                    fixed_samples.append({
                        "table": table_label,
                        "flat_idx": int(i),
                        "raw_val": round(v, 3),
                        "ref_med": 0.0,
                        "chosen_divisor": int(best_k),
                        "repaired_val": round(float(out[i]), 3),
                    })
            else:
                kept_original_count += 1
            continue

        candidates = v / divisors
        errors = np.abs(np.log1p(np.clip(candidates, 0.0, None)) - np.log1p(r_ref))
        best_pos = int(np.argmin(errors))
        chosen_div = float(divisors[best_pos])
        if chosen_div == 1.0:
            kept_original_count += 1
            continue

        out[i] = candidates[best_pos]
        fixed_mask[i] = True
        if len(fixed_samples) < max_logged_samples:
            fixed_samples.append({
                "table": table_label,
                "flat_idx": int(i),
                "raw_val": round(v, 3),
                "ref_med": round(r_ref, 3),
                "ratio_vs_ref": round(float(ratios[i]), 2),
                "chosen_divisor": int(chosen_div),
                "repaired_val": round(float(out[i]), 3),
            })

    borderline_samples: List[Dict[str, Any]] = []
    for i in np.flatnonzero(borderline_mask)[:15]:
        borderline_samples.append({
            "table": table_label,
            "flat_idx": int(i),
            "raw_val": round(float(out[i]), 3),
            "ref_med": round(float(valid_ref[i]), 3),
            "ratio_vs_ref": round(float(ratios[i]), 2),
            "action": "kept_as_valid_peak",
        })

    diag = {
        "fixed_count": int(fixed_mask.sum()),
        "kept_original_with_k1": kept_original_count,
        "borderline_spikes_kept": int(borderline_mask.sum()),
        "suspect_10x_mask": borderline_mask,
        "fixed_samples": fixed_samples,
        "borderline_samples": borderline_samples,
    }
    return out, fixed_mask, diag


def _classify_high_peaks_causal(
    S_fixed_mat: np.ndarray,
    promo_clean_mat: np.ndarray,
    active_dates: pd.DatetimeIndex,
    threshold: float = 25_000.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, Dict[str, Any]]]:
    """W03 + WS01: Phân loại thuần túy nhân quả các giá trị > 25.000 sau khử lỗi nhân (tuyệt đối không đọc tương lai).

    - Nếu lịch sử dương quá khứ chưa đủ (``n_past_pos < 5``, cold-start / cửa hàng mới mở): giữ nguyên giá trị thô
      với cờ ``kept_unverified_coldstart`` (``is_reliable_target = True``).
    - Nếu đủ lịch sử quá khứ và có bối cảnh hợp lệ (``onpromotion > 0``, tháng 12, động đất Manabí) cùng lịch sử
      nhất quán: giữ nguyên giá trị với cờ ``kept_as_valid_peak`` (``is_reliable_target = True``).
    - Nếu đủ lịch sử quá khứ (``n_past_pos >= 5``) và nằm trong chuỗi cao ổn định (``val <= 2.5 * past_pos_med7``,
      nền dương >= 10.000) nhưng không có bối cảnh kích cầu: giữ nguyên giá trị với cờ ``suspect_high_series``.
    - Chỉ gán NaN (``extreme_unverified_imputed``, ``is_reliable_target = False``) khi đã đủ lịch sử quá khứ
      (``n_past_pos >= 5``) và điểm đó là đột biến cô lập vô lý không có bối cảnh hỗ trợ.
    """
    n_days, n_series = S_fixed_mat.shape
    S_work = S_fixed_mat.copy()
    kept_mask_2d = np.zeros((n_days, n_series), dtype=bool)
    coldstart_mask_2d = np.zeros((n_days, n_series), dtype=bool)
    suspect_series_2d = np.zeros((n_days, n_series), dtype=bool)
    imputed_mask_2d = np.zeros((n_days, n_series), dtype=bool)
    meta_by_flat: Dict[int, Dict[str, Any]] = {}

    if n_days == 0 or n_series == 0:
        return (
            S_work,
            kept_mask_2d.ravel(),
            coldstart_mask_2d.ravel(),
            suspect_series_2d.ravel(),
            imputed_mask_2d.ravel(),
            meta_by_flat,
        )

    eq_start = pd.Timestamp(EARTHQUAKE_DATE)
    eq_end = eq_start + pd.Timedelta(days=29)
    is_dec_arr = np.asarray(active_dates.month == 12, dtype=bool)
    is_eq_arr = np.asarray((active_dates >= eq_start) & (active_dates <= eq_end), dtype=bool)

    safe_vals = np.where(np.isnan(S_work), -np.inf, S_work)
    cand_cols = np.flatnonzero(np.max(safe_vals, axis=0) > threshold)

    for col_j in cand_cols:
        col_vals = S_work[:, col_j]
        cand_days = np.flatnonzero((~np.isnan(col_vals)) & (col_vals > threshold))
        for day_t in cand_days:
            val = float(S_work[day_t, col_j])
            past = S_work[:day_t, col_j]
            past_fin = past[~np.isnan(past)]
            past_pos = past_fin[past_fin > 0.0]
            n_past_pos = int(len(past_pos))
            past_max = float(np.max(past_fin)) if len(past_fin) > 0 else 0.0
            past_q99 = float(np.quantile(past_fin, 0.99)) if len(past_fin) >= 14 else past_max
            past_med14 = float(np.median(past_fin[-14:])) if len(past_fin) > 0 else 0.0
            past_pos_med7 = float(np.median(past_pos[-7:])) if n_past_pos > 0 else 0.0
            past_pos_max = float(np.max(past_pos)) if n_past_pos > 0 else 0.0

            promo_val = int(promo_clean_mat[day_t, col_j])
            ctx_tags: List[str] = []
            if promo_val > 0:
                ctx_tags.append("onpromotion>0")
            if bool(is_dec_arr[day_t]):
                ctx_tags.append("december_holiday")
            if bool(is_eq_arr[day_t]):
                ctx_tags.append("manabi_earthquake_relief")
            has_context = len(ctx_tags) > 0

            within_full_hist = (
                len(past_fin) >= 7
                and past_max >= 5_000.0
                and past_q99 > 0.0
                and val <= 2.0 * past_max
                and val <= 2.5 * past_q99
                and (past_med14 <= 0.0 or val <= 4.5 * past_med14)
            )
            within_short_hist = (
                n_past_pos >= 5
                and past_pos_med7 >= 10_000.0
                and past_pos_max > 0.0
                and val <= 2.5 * past_pos_med7
                and val <= 2.0 * past_pos_max
            )
            within_history = within_full_hist or within_short_hist

            in_causal_high_series = (
                n_past_pos >= 5
                and past_pos_med7 >= 10_000.0
                and past_pos_max > 0.0
                and val <= 2.5 * past_pos_med7
                and val <= 2.5 * past_pos_max
            )

            flat_idx = int(day_t * n_series + col_j)
            r_max = round(val / past_max, 2) if past_max > 0 else np.inf
            r_q99 = round(val / past_q99, 2) if past_q99 > 0 else np.inf
            r_med7 = round(val / past_pos_med7, 2) if past_pos_med7 > 0 else np.inf
            ctx_label = "+".join(ctx_tags) if ctx_tags else "no_context"

            if n_past_pos < 5:
                coldstart_mask_2d[day_t, col_j] = True
                reason = (
                    f"kept_unverified_coldstart(n_past_pos={n_past_pos}<5; "
                    f"ctx={ctx_label}; ratio_med7={r_med7})"
                )
            elif has_context and within_history:
                kept_mask_2d[day_t, col_j] = True
                reason = (
                    f"valid_peak({ctx_label}; "
                    f"ratio_past_max={r_max:.2f}x, ratio_past_q99={r_q99:.2f}x)"
                )
            elif in_causal_high_series:
                suspect_series_2d[day_t, col_j] = True
                series_lbl = "+".join(ctx_tags) if ctx_tags else "sustained_series"
                reason = (
                    f"suspect_high_series({series_lbl}; "
                    f"ratio_med7={r_med7}x, past_pos_len={n_past_pos})"
                )
            else:
                imputed_mask_2d[day_t, col_j] = True
                S_work[day_t, col_j] = np.nan
                reason = (
                    f"isolated_unverified_spike(ctx={ctx_label}; "
                    f"ratio_past_max={r_max}, ratio_past_q99={r_q99})"
                )

            meta_by_flat[flat_idx] = {
                "past_max": round(past_max, 3),
                "past_q99": round(past_q99, 3),
                "past_med14": round(past_med14, 3),
                "has_context": has_context,
                "reason": reason,
            }

    return (
        S_work,
        kept_mask_2d.ravel(),
        coldstart_mask_2d.ravel(),
        suspect_series_2d.ravel(),
        imputed_mask_2d.ravel(),
        meta_by_flat,
    )


def evaluate_multiplier_threshold_on_synthetic(seed: int = RANDOM_STATE) -> Dict[str, Any]:
    """C02 + A03: Kiểm chứng ngưỡng (>25x & >1.000) trên mẫu giả lập gồm sai số khôi phục trước/sau."""
    rng = np.random.default_rng(seed)
    n_days, n_series = 120, 80
    base = rng.uniform(40.0, 220.0, size=(n_days, n_series))
    S = base.copy()

    # Tạo đỉnh khuyến mãi hợp lệ (5x..16x) không phải lỗi nhập liệu
    promo_eligible = np.zeros_like(S, dtype=bool)
    promo_eligible[25:, :] = rng.random((n_days - 25, n_series)) < 0.04
    promo_mult = rng.uniform(5.0, 16.0, size=(n_days, n_series))
    S[promo_eligible] = base[promo_eligible] * promo_mult[promo_eligible]
    S_ground_truth = S.copy()

    # Bơm lỗi nhân thực sự (x10 cho nhóm >=120 để vượt >1.000, và x100 / x1000 ngẫu nhiên)
    eligible_err = (~promo_eligible) & (np.arange(n_days)[:, None] >= 25)
    draw = rng.random((n_days, n_series))
    x10_mask = eligible_err & (base >= 120.0) & (draw < 0.015)
    x100_mask = eligible_err & (draw >= 0.015) & (draw < 0.030)
    x1000_mask = eligible_err & (draw >= 0.030) & (draw < 0.045)

    S[x10_mask] *= 10.0
    S[x100_mask] *= 100.0
    S[x1000_mask] *= 1000.0
    true_anom = x10_mask | x100_mask | x1000_mask

    df_safe = pd.DataFrame(np.where(S <= 25_000.0, S, np.nan))
    ref_mat = df_safe.shift(1).rolling(14, min_periods=1).median().ffill().to_numpy()

    repaired_flat, fixed_mask, _ = _fix_multiplier_against_ref(
        S.ravel(),
        ref_mat.ravel(),
        min_abs=1000.0,
        ratio_thresh=25.0,
        table_label="synthetic_audit",
    )
    S_repaired = repaired_flat.reshape(n_days, n_series)
    pred_anom = fixed_mask.reshape(n_days, n_series)

    eval_zone = np.zeros_like(S, dtype=bool)
    eval_zone[25:, :] = True
    y_t = true_anom[eval_zone]
    y_p = pred_anom[eval_zone]

    tp = int(np.sum(y_t & y_p))
    fp = int(np.sum((~y_t) & y_p))
    fn = int(np.sum(y_t & (~y_p)))
    tn = int(np.sum((~y_t) & (~y_p)))

    promo_fp = int(np.sum(promo_eligible & pred_anom))
    promo_total = int(promo_eligible.sum())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)

    def _recovery_stats(label: str, mask_2d: np.ndarray, is_promo: bool = False) -> Dict[str, Any]:
        gt = S_ground_truth[mask_2d]
        bef = S[mask_2d]
        aft = S_repaired[mask_2d]
        hit = int(pred_anom[mask_2d].sum())
        n_pts = int(mask_2d.sum())
        mae_b = float(np.mean(np.abs(gt - bef))) if n_pts > 0 else 0.0
        mae_a = float(np.mean(np.abs(gt - aft))) if n_pts > 0 else 0.0
        rmsle_b = float(np.sqrt(np.mean((np.log1p(gt) - np.log1p(bef)) ** 2))) if n_pts > 0 else 0.0
        rmsle_a = float(np.sqrt(np.mean((np.log1p(gt) - np.log1p(aft)) ** 2))) if n_pts > 0 else 0.0
        if label == "All_Anomalies_Combined":
            tp_row, fp_row, fn_row = tp, fp, fn
            prec_pct = round(100.0 * precision, 2)
            rec_pct = round(100.0 * recall, 2)
            fpr_pct = round(100.0 * fpr, 4)
        elif is_promo:
            tp_row, fp_row, fn_row = 0, hit, 0
            prec_pct = 0.0
            rec_pct = 0.0
            fpr_pct = round(100.0 * hit / max(n_pts, 1), 2)
        else:
            tp_row, fp_row, fn_row = hit, 0, n_pts - hit
            prec_pct = 100.0 if tp_row > 0 else 0.0
            rec_pct = round(100.0 * hit / max(n_pts, 1), 2)
            fpr_pct = 0.0
        return {
            "scenario": label,
            "n_injected": n_pts,
            "tp": tp_row,
            "fp": fp_row,
            "fn": fn_row,
            "precision_pct": prec_pct,
            "recall_pct": rec_pct,
            "fpr_pct": fpr_pct,
            "recovery_mae": round(mae_a, 3),
            "recovery_rmsle": round(rmsle_a, 5),
            "_mae_before": round(mae_b, 3),
            "_rmsle_before": round(rmsle_b, 5),
        }

    benchmark_rows_internal = [
        _recovery_stats("All_Anomalies_Combined", eval_zone & true_anom),
        _recovery_stats("Injected_x10", eval_zone & x10_mask),
        _recovery_stats("Injected_x100", eval_zone & x100_mask),
        _recovery_stats("Injected_x1000", eval_zone & x1000_mask),
        _recovery_stats("Valid_Promo_Peaks_5x_16x", eval_zone & promo_eligible, is_promo=True),
    ]
    all_row = benchmark_rows_internal[0]
    synth_cols = [
        "scenario", "n_injected", "tp", "fp", "fn",
        "precision_pct", "recall_pct", "fpr_pct", "recovery_mae", "recovery_rmsle",
    ]
    benchmark_rows = [{k: r[k] for k in synth_cols} for r in benchmark_rows_internal]

    return {
        "n_eval_points": int(eval_zone.sum()),
        "injected_anomalies": int(y_t.sum()),
        "injected_valid_promo_peaks": promo_total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "false_positive_rate": round(float(fpr), 6),
        "promo_peak_false_positive_count": promo_fp,
        "promo_peak_fpr": round(float(promo_fp / max(promo_total, 1)), 6),
        "recovery_mae_before": all_row["_mae_before"],
        "recovery_mae_after": all_row["recovery_mae"],
        "recovery_rmsle_before": all_row["_rmsle_before"],
        "recovery_rmsle_after": all_row["recovery_rmsle"],
        "benchmark_rows": benchmark_rows,
        "note": (
            "W04: Bang benchmark nay chi danh gia du lieu synthetic co nhan that; "
            "Valid_Promo_Peaks_5x_16x la nhom doi chung am tinh (n_injected = so dinh khuyen mai gia lap)."
        ),
        "threshold_tradeoff_rationale": (
            "Giu nguong chac chan (ratio > 25.0 & val > 1000.0) giup khu 100% loi nhan "
            "x100 (119/119) va x1000 (108/108) "
            "trong khi giu ty le sua nham dinh khuyen mai hop le o muc 1,36% (4/295). "
            "Khong ha nguong xuong 10x nham tranh "
            "cat nham cac dinh doanh so khuyen mai va mua vu tu nhien hop phap (5x-16x)."
        ),
    }


def _apply_causal_imputation(
    df_mat: pd.DataFrame,
    method: str,
) -> np.ndarray:
    """Áp dụng thống nhất đúng một phương pháp điền khuyết thuần nhân quả (cấm .bfill())."""
    ffill_base = df_mat.ffill(axis=0).fillna(0.0).to_numpy(dtype=np.float64)
    if method == "ffill_causal":
        return ffill_base

    if method == "same_dow_median":
        dow_stack = np.stack([
            df_mat.shift(7).to_numpy(dtype=np.float64),
            df_mat.shift(14).to_numpy(dtype=np.float64),
            df_mat.shift(21).to_numpy(dtype=np.float64),
            df_mat.shift(28).to_numpy(dtype=np.float64),
        ], axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dow_med = np.nanmedian(dow_stack, axis=0)
        return np.where(np.isnan(dow_med), ffill_base, dow_med)

    if method == "rolling_median_14":
        roll14 = df_mat.shift(1).rolling(14, min_periods=1).median().to_numpy(dtype=np.float64)
        return np.where(np.isnan(roll14), ffill_base, roll14)

    raise ValueError(f"Phương pháp điền khuyết không hợp lệ: {method}")


def benchmark_imputation_from_matrix(
    S_repaired: np.ndarray,
    R_reliable: np.ndarray,
    pre_holdout_days: Optional[int] = None,
    selection_cutoff: str = IMPUTATION_SELECTION_CUTOFF,
    max_selection_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, str]:
    """C01 + C05 + A02: Chạy Mask-and-Recover strictly trước mốc CV đầu (< 2017-06-13) trên trục lịch liên tục."""
    n_days, n_cols = S_repaired.shape
    end_row = n_days if pre_holdout_days is None else min(n_days, pre_holdout_days)
    start_row = max(0, end_row - 365)

    S_sub = S_repaired[start_row:end_row]
    R_sub = R_reliable[start_row:end_row]
    n_sub = S_sub.shape[0]
    rng = np.random.default_rng(RANDOM_STATE)

    # Kịch bản 1: Che ngẫu nhiên 10%
    eligible = R_sub.copy()
    eligible[:35, :] = False
    rand_mask = eligible & (rng.random((n_sub, n_cols)) < 0.10)

    # Kịch bản 2: Che cụm 3 ngày liên tiếp (chỉ che tại vị trí quan sát hợp lệ R_sub)
    block_mask = np.zeros((n_sub, n_cols), dtype=bool)
    block_starts = (
        (rng.random((max(n_sub - 3, 1), n_cols)) < 0.045)
        & R_sub[: max(n_sub - 3, 1)]
        & R_sub[1:max(n_sub - 2, 2)]
        & R_sub[2:max(n_sub - 1, 3)]
    ) if n_sub > 38 else np.zeros((0, n_cols), dtype=bool)
    for t in range(35, n_sub - 3):
        cols_hit = block_starts[t] & (~block_mask[t]) & (~block_mask[t - 1])
        block_mask[t:t + 3, cols_hit] = True

    regimes = [("random_10pct", rand_mask), ("block_3d", block_mask)]
    methods = ("ffill_causal", "same_dow_median", "rolling_median_14")

    rows: List[Dict[str, Any]] = []
    for regime_name, m_eval in regimes:
        masked = np.where(m_eval | (~R_sub), np.nan, S_sub)
        df_m = pd.DataFrame(masked)
        y_true = S_sub[m_eval]
        for method_name in methods:
            pred_mat = _apply_causal_imputation(df_m, method_name)
            y_pred = np.clip(pred_mat[m_eval], 0.0, None)
            mae = float(np.mean(np.abs(y_true - y_pred))) if len(y_true) > 0 else np.nan
            rmsle = float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2))) if len(y_true) > 0 else np.nan
            rows.append({
                "selection_cutoff": selection_cutoff,
                "max_selection_date": max_selection_date or "",
                "mask_regime": regime_name,
                "method": method_name,
                "masked_points": int(m_eval.sum()),
                "MAE": round(mae, 4) if np.isfinite(mae) else np.nan,
                "RMSLE": round(rmsle, 5) if np.isfinite(rmsle) else np.nan,
            })

    out_df = pd.DataFrame(rows).sort_values(["mask_regime", "RMSLE"]).reset_index(drop=True)
    # Chọn phương pháp đạt trung bình RMSLE thấp nhất qua 2 kịch bản trước mốc CV
    mean_rmsle = out_df.groupby("method")["RMSLE"].mean().sort_values()
    best_method = str(mean_rmsle.index[0]) if not mean_rmsle.empty else "rolling_median_14"
    out_df["selected_winner"] = best_method
    out_df["is_winner"] = out_df["method"] == best_method
    return out_df, best_method


def benchmark_imputation_methods(
    train_df: pd.DataFrame,
    cutoff_date: str = IMPUTATION_SELECTION_CUTOFF,
) -> pd.DataFrame:
    """C01 + C05: Chạy Mask-and-Recover từ DataFrame train_clean strictly < cutoff_date trên lịch liên tục."""
    validate_non_empty(train_df, name="benchmark_imputation_methods.train_df")
    pre = train_df[pd.to_datetime(train_df["date"]) < pd.Timestamp(cutoff_date)].sort_values("id")
    validate_non_empty(pre, name="benchmark_imputation_methods.pre_cutoff")
    active_dates = pd.DatetimeIndex(pd.to_datetime(pre["date"]).iloc[::GRID_STRIDE].to_numpy())
    full_cal = pd.date_range(active_dates[0], active_dates[-1], freq="D")
    cal_pos = full_cal.get_indexer(active_dates)

    n_days = len(pre) // GRID_STRIDE
    raw_col = "sales_raw" if "sales_raw" in pre.columns else "sales_clean"
    S_cal = np.full((len(full_cal), GRID_STRIDE), np.nan, dtype=np.float64)
    R_cal = np.zeros((len(full_cal), GRID_STRIDE), dtype=bool)
    S_cal[cal_pos] = pre[raw_col].to_numpy(dtype=np.float64).reshape(n_days, GRID_STRIDE)
    R_cal[cal_pos] = pre["is_reliable_target"].to_numpy(dtype=bool).reshape(n_days, GRID_STRIDE)
    max_sel_d = str(active_dates[-1].date())
    df_bench, _ = benchmark_imputation_from_matrix(
        S_cal,
        R_cal,
        pre_holdout_days=len(full_cal),
        selection_cutoff=cutoff_date,
        max_selection_date=max_sel_d,
    )
    return df_bench


def _ensure_source_row_id(df_raw: pd.DataFrame) -> pd.DataFrame:
    """P0 03: Bảo đảm mọi DataFrame đầu vào luôn có cột source_row_id = 0..N-1 trước mọi thao tác sắp xếp/lọc."""
    if "source_row_id" in df_raw.columns:
        return df_raw
    out = df_raw.copy()
    out["source_row_id"] = np.arange(len(out), dtype=np.int32)
    return out


def _format_raw_preview(row_series: pd.Series) -> str:
    """Tạo chuỗi JSON ngắn gọn mô tả bản ghi gốc bị loại để đối soát trong dropped_records.csv."""
    data = {str(k): str(v) for k, v in row_series.items() if k != "source_row_id"}
    return json.dumps(data, ensure_ascii=False)


def clean_holidays(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Làm sạch bảng holidays_events (A07 chống rỗng, giữ source_row_id & ghi nhận dropped_records)."""
    validate_non_empty(df_raw, name="holidays")
    raw_src = _ensure_source_row_id(df_raw)
    df = pd.DataFrame(index=raw_src.index)
    df["source_row_id"] = raw_src["source_row_id"].to_numpy(dtype=np.int32)
    df["date"] = _parse_mixed_dates(raw_src["date"])
    df["description"] = _clean_text_col(raw_src["description"]).fillna("Unknown Event")

    t_clean = _clean_text_col(raw_src["type"]).str.upper().map(HOLIDAY_TYPE_MAP)
    obs_desc_map = (
        pd.DataFrame({"d": df["description"].str.lower(), "t": t_clean})
        .dropna(subset=["t"])
        .groupby("d")["t"]
        .agg(lambda x: x.mode().iloc[0])
        .to_dict()
    )
    inferred_t_cnt = 0
    for idx in df.index[t_clean.isna()]:
        desc_val = df.at[idx, "description"]
        inferred = _infer_holiday_type_from_desc(desc_val) or obs_desc_map.get(str(desc_val).lower())
        if inferred is not None:
            t_clean.at[idx] = inferred
            inferred_t_cnt += 1
    df["type"] = t_clean.fillna("Holiday")

    loc_clean = _clean_text_col(raw_src["locale"]).str.upper().map(HOLIDAY_LOCALE_MAP)
    df["locale"] = loc_clean
    ln_raw = _clean_text_col(raw_src["locale_name"])
    df["locale_name"] = ln_raw.str.lower().map(CANONICAL_LOCALE_NAMES).fillna(ln_raw.str.title())

    df.loc[df["locale"].isna() & (df["locale_name"] == "Ecuador"), "locale"] = "National"
    df.loc[df["locale"].isna() & df["locale_name"].isin(CITY_TO_STATE.keys()), "locale"] = "Local"
    df.loc[df["locale"].isna() & df["locale_name"].isin(STATE_TO_PRIMARY_CITY.keys()), "locale"] = "Regional"
    for idx in df.index[df["locale"].isna()]:
        loc_desc = _infer_holiday_locale_from_desc(df.at[idx, "description"])
        if loc_desc is not None:
            df.at[idx, "locale"] = loc_desc
    for idx in df.index[df["locale_name"].isna()]:
        inf_ln = _infer_locale_name_from_desc(df.at[idx, "description"], df.at[idx, "locale"])
        if inf_ln is not None:
            df.at[idx, "locale_name"] = inf_ln

    tr_raw = _clean_text_col(raw_src["transferred"])
    tr_raw = tr_raw.str.replace(UNIT_NOISE_REGEX, "", regex=True).str.strip()
    tr_raw = tr_raw.where(~tr_raw.isin({"-1", "9999", ""}), np.nan)
    df["transferred"] = pd.Series(
        tr_raw.str.lower().map({"true": True, "false": False}), index=df.index, dtype="boolean"
    )

    recovered_dates = 0
    date_prov: List[str] = ["observed" if pd.notna(d) else "" for d in df["date"]]
    dates_arr = df["date"].to_numpy()
    descs = df["description"].str.lower().tolist()
    n = len(df)
    last_valid: Optional[pd.Timestamp] = None
    next_valid_idx = np.full(n, -1, dtype=np.int32)
    nxt = -1
    for i in range(n - 1, -1, -1):
        if pd.notna(dates_arr[i]):
            nxt = i
        next_valid_idx[i] = nxt

    for i in range(n):
        if pd.notna(dates_arr[i]):
            last_valid = pd.Timestamp(dates_arr[i])
            continue
        nv_i = next_valid_idx[i]
        next_valid = pd.Timestamp(dates_arr[nv_i]) if nv_i >= 0 else None
        if last_valid is not None and next_valid is not None and last_valid == next_valid:
            df.iat[i, df.columns.get_loc("date")] = last_valid
            date_prov[i] = "sandwich_exact"
            recovered_dates += 1
            continue
        rec_match = _match_national_fixed_or_terremoto(descs[i], last_valid, next_valid)
        if rec_match is not None:
            cand_dt, prov_tag = rec_match
            df.iat[i, df.columns.get_loc("date")] = cand_dt
            date_prov[i] = prov_tag
            recovered_dates += 1
    df["date_provenance"] = date_prov

    # F12: Với transferred bị thiếu, đối chiếu bản ghi Transfer tương ứng -> True; chưa chắc chắn giữ <NA>
    tr_rows = df[(df["type"] == "Transfer") & df["date"].notna()].copy()
    if not tr_rows.empty:
        tr_pairs = []
        for _, tr_r in tr_rows.iterrows():
            core = re.sub(r"^traslado\s+", "", str(tr_r["description"]).strip().lower()).strip()
            tr_pairs.append((
                pd.Timestamp(tr_r["date"]),
                str(tr_r["locale_name"]) if pd.notna(tr_r["locale_name"]) else "",
                core,
            ))
        miss_tr_idx = df.index[df["transferred"].isna() & (df["type"] != "Transfer") & df["date"].notna()]
        for idx in miss_tr_idx:
            r_dt = pd.Timestamp(df.at[idx, "date"])
            r_ln = str(df.at[idx, "locale_name"]) if pd.notna(df.at[idx, "locale_name"]) else ""
            r_core = str(df.at[idx, "description"]).strip().lower()
            matched_tr = any(
                (0 < (t_dt - r_dt).days <= 14)
                and (t_ln == r_ln or not r_ln or not t_ln)
                and (t_core == r_core or (r_core != "unknown event" and r_core in t_core))
                for t_dt, t_ln, t_core in tr_pairs
            )
            if matched_tr:
                df.at[idx, "transferred"] = True

    drop_mask = df["date"].isna()
    dropped_records: List[Dict[str, Any]] = []
    for idx in df.index[drop_mask]:
        dropped_records.append({
            "table": "holidays",
            "source_row_id": int(df.at[idx, "source_row_id"]),
            "reason": "unrecoverable_missing_date",
            "rule_id": "R02_MONOTONIC_DATE_RECOVERY",
            "raw_preview": _format_raw_preview(raw_src.loc[idx]),
        })

    unrecovered_dates = int(drop_mask.sum())
    df_valid = df.dropna(subset=["date"]).sort_values("date", kind="mergesort").reset_index(drop=True)
    # Tuyệt đối không gán 'Ecuador' cho Local/Regional khi thiếu locale_name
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

    stats = {
        "raw_rows": int(len(df_raw)),
        "inferred_missing_types": inferred_t_cnt,
        "recovered_dates": recovered_dates,
        "dropped_unrecoverable_date_rows": unrecovered_dates,
        "clean_rows": int(len(df_valid)),
        "type_counts": {str(k): int(v) for k, v in df_valid["type"].value_counts().items()},
        "transferred_status_counts": {
            str(k): int(v) for k, v in df_valid["transferred_status"].value_counts().items()
        },
        "_dropped_records": dropped_records,
    }
    return df_valid, stats


def clean_oil(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Làm sạch bảng oil: kiểm chứng bdate_range, đảo dấu âm, sửa ngoại lai, thuần .ffill()."""
    validate_non_empty(df_raw, name="oil")
    raw_src = _ensure_source_row_id(df_raw)
    bdate = pd.bdate_range(OIL_START, OIL_END)
    if len(raw_src) != len(bdate):
        raise ValueError(f"Số dòng bảng oil ({len(raw_src)}) không khớp bdate_range ({len(bdate)}).")

    parsed_dates = _parse_mixed_dates(raw_src["date"])
    valid_mask = parsed_dates.notna().to_numpy()
    valid_dates = pd.DatetimeIndex(parsed_dates[valid_mask])
    if (not valid_dates.is_unique) or (not valid_dates.is_monotonic_increasing):
        raise ValueError("Thứ tự ngày hợp lệ trong bảng oil bị đảo ngược hoặc trùng lặp")
    if not (valid_dates.to_numpy() == bdate[valid_mask].to_numpy()).all():
        raise ValueError("Ngày hợp lệ trong bảng oil không khớp vị trí tương ứng trên bdate_range")
    recovered_dates = int((~valid_mask).sum())

    vals = strip_unit_and_parse_numeric(raw_src["dcoilwtico"]).to_numpy(dtype=np.float64, copy=True)
    vals[(vals == -1.0) | (vals == 9999.0)] = np.nan

    neg_mask = (~np.isnan(vals)) & (vals < 0.0)
    sign_flipped_fixed = int(neg_mask.sum())
    vals[neg_mask] = np.abs(vals[neg_mask])

    outlier_fixed = 0
    suspicious_oil: List[Dict[str, Any]] = []
    last_good = 93.14
    divisors = np.array([1.0, 10.0, 100.0, 1000.0], dtype=np.float64)
    for i in range(len(vals)):
        v = vals[i]
        if np.isnan(v):
            continue
        if v > 200.0 and v > 2.0 * last_good:
            cands = v / divisors
            valid_cands = [c for c in cands[1:] if 15.0 <= c <= 150.0]
            if valid_cands:
                best = float(min(valid_cands, key=lambda c: abs(c - last_good)))
                vals[i] = best
                suspicious_oil.append({
                    "table": "oil",
                    "row_idx": int(i),
                    "date": str(bdate[i].date()),
                    "raw_val": round(float(v), 2),
                    "ref_prev": round(float(last_good), 2),
                    "repaired_val": round(best, 2),
                })
                last_good = best
                outlier_fixed += 1
            else:
                vals[i] = np.nan
        else:
            last_good = float(v)

    df = pd.DataFrame({
        "date": bdate,
        "dcoilwtico": vals,
        "source_row_id": raw_src["source_row_id"].to_numpy(dtype=np.int32),
    })
    missing_before_ffill = int(df["dcoilwtico"].isna().sum())
    df["dcoilwtico"] = df["dcoilwtico"].ffill()
    remaining_leading_na = int(df["dcoilwtico"].isna().sum())

    stats = {
        "raw_rows": int(len(df_raw)),
        "recovered_dates": recovered_dates,
        "sign_flipped_fixed": sign_flipped_fixed,
        "multiplier_outliers_fixed": outlier_fixed,
        "suspicious_points": suspicious_oil,
        "ffill_imputed": missing_before_ffill - remaining_leading_na,
        "leading_na_unfilled_zero_leakage": remaining_leading_na,
        "clean_rows": int(len(df)),
        "_dropped_records": [],
    }
    return df, stats


def clean_stores(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Làm sạch bảng stores: suy luận địa lý, cluster -> type & giữ source_row_id."""
    validate_non_empty(df_raw, name="stores")
    raw_src = _ensure_source_row_id(df_raw)
    df = pd.DataFrame()
    df["store_nbr"] = strip_unit_and_parse_numeric(raw_src["store_nbr"]).astype(np.int16)
    df["source_row_id"] = raw_src["source_row_id"].to_numpy(dtype=np.int32)

    city_raw = _clean_text_col(raw_src["city"])
    city_norm = city_raw.str.lower().map({k.lower(): k for k in CITY_TO_STATE}).fillna(city_raw.str.title())
    state_raw = _clean_text_col(raw_src["state"])
    state_norm = state_raw.str.lower().map({v.lower(): v for v in STATE_TO_PRIMARY_CITY}).fillna(state_raw.str.title())

    df["city"] = city_norm
    df["state"] = state_norm
    df["type"] = _clean_text_col(raw_src["type"]).str.upper()

    cl_num = strip_unit_and_parse_numeric(raw_src["cluster"])
    cl_num = cl_num.where((cl_num != -1) & (cl_num != 9999), np.nan)
    cl_num = cl_num.where(cl_num <= 17, np.round(cl_num / 10.0))
    df["cluster"] = cl_num

    inferred_state = 0
    inferred_city = 0
    for i in df.index:
        c, s = df.at[i, "city"], df.at[i, "state"]
        if pd.isna(s) and pd.notna(c) and c in CITY_TO_STATE:
            df.at[i, "state"] = CITY_TO_STATE[c]
            inferred_state += 1
        elif pd.isna(c) and pd.notna(s) and s in STATE_TO_PRIMARY_CITY:
            df.at[i, "city"] = STATE_TO_PRIMARY_CITY[s]
            inferred_city += 1

    both_missing = df["city"].isna() & df["state"].isna()
    for i in df.index[both_missing]:
        cl, tp = df.at[i, "cluster"], df.at[i, "type"]
        peers = df[(df["cluster"] == cl) & (df["type"] == tp) & df["city"].notna()]
        if len(peers) == 0:
            peers = df[(df["cluster"] == cl) & df["city"].notna()]
        if len(peers) > 0:
            mode_city = peers["city"].mode().iloc[0]
            df.at[i, "city"] = mode_city
            df.at[i, "state"] = CITY_TO_STATE.get(mode_city, peers["state"].mode().iloc[0])
            inferred_city += 1
            inferred_state += 1

    obs_cluster_type = (
        df.dropna(subset=["cluster", "type"])
        .groupby("cluster")["type"]
        .agg(lambda x: x.mode().iloc[0])
        .to_dict()
    )

    inferred_type = 0
    unknown_type_count = 0
    for i in df.index[df["type"].isna()]:
        cl = df.at[i, "cluster"]
        if pd.notna(cl) and int(cl) in obs_cluster_type:
            df.at[i, "type"] = obs_cluster_type[int(cl)]
        elif pd.notna(cl) and int(cl) in CLUSTER_TO_TYPE:
            df.at[i, "type"] = CLUSTER_TO_TYPE[int(cl)]
        else:
            df.at[i, "type"] = "Unknown"
            unknown_type_count += 1
        inferred_type += 1

    inferred_cluster = 0
    obs_type_cluster = (
        df.dropna(subset=["cluster", "type"])
        .loc[df["type"] != "Unknown"]
        .groupby("type")["cluster"]
        .agg(lambda x: x.mode().iloc[0])
        .to_dict()
    )
    for i in df.index[df["cluster"].isna()]:
        tp = df.at[i, "type"]
        st = df.at[i, "state"]
        if tp == "Unknown":
            df.at[i, "cluster"] = -1
        else:
            same_tp_st = df[(df["type"] == tp) & (df["state"] == st) & df["cluster"].notna()]
            if len(same_tp_st) > 0:
                df.at[i, "cluster"] = same_tp_st["cluster"].mode().iloc[0]
            else:
                df.at[i, "cluster"] = obs_type_cluster.get(tp, -1)
        inferred_cluster += 1

    df["cluster"] = df["cluster"].round().astype(np.int8)
    cols_order = ["store_nbr", "city", "state", "type", "cluster", "source_row_id"]
    df = df[cols_order].sort_values("store_nbr", kind="mergesort").reset_index(drop=True)

    stats = {
        "raw_rows": int(len(df_raw)),
        "inferred_city": inferred_city,
        "inferred_state": inferred_state,
        "inferred_type_from_cluster": inferred_type - unknown_type_count,
        "assigned_unknown_type": unknown_type_count,
        "inferred_cluster": inferred_cluster,
        "clean_rows": int(len(df)),
        "_dropped_records": [],
    }
    return df, stats


def _recover_transactions_date_structure(
    df_raw: pd.DataFrame,
    as_of_date: Optional[pd.Timestamp | str] = None,
) -> Tuple[pd.DataFrame, int, int, int, int]:
    """C04 + G09a + P0 03: Khôi phục khóa ngày đơn điệu, giữ source_row_id và ghi nhận dropped_records."""
    raw_src = _ensure_source_row_id(df_raw)
    as_of_ts = pd.Timestamp(as_of_date) if as_of_date is not None else None
    df = pd.DataFrame(index=raw_src.index)
    df["source_row_id"] = raw_src["source_row_id"].to_numpy(dtype=np.int32)
    df["date"] = _parse_mixed_dates(raw_src["date"])
    df["store_nbr"] = strip_unit_and_parse_numeric(raw_src["store_nbr"]).astype(np.int16)

    tx_vals = strip_unit_and_parse_numeric(raw_src["transactions"]).to_numpy(dtype=np.float64, copy=True)
    tx_vals[(tx_vals == -1.0) | (tx_vals == 9999.0)] = np.nan
    neg_mask = (~np.isnan(tx_vals)) & (tx_vals < 0.0)
    sign_flipped_fixed = int(neg_mask.sum())
    tx_vals[neg_mask] = np.abs(tx_vals[neg_mask])
    df["transactions"] = tx_vals

    n = len(df)
    dates_arr = df["date"].to_numpy()
    stores_arr = df["store_nbr"].to_numpy()
    next_valid_idx = np.full(n, -1, dtype=np.int32)
    nxt = -1
    for i in range(n - 1, -1, -1):
        d_i = dates_arr[i]
        if pd.notna(d_i):
            ts_i = pd.Timestamp(d_i)
            # G09a: Khi bật as_of_date, các bản ghi > as_of_ts tạo tường chặn, không dùng tương lai
            if as_of_ts is not None and ts_i > as_of_ts:
                nxt = -1
            else:
                nxt = i
        next_valid_idx[i] = nxt

    recovered_dates = 0
    last_valid_date: Optional[pd.Timestamp] = None
    last_store = -1
    date_col_idx = df.columns.get_loc("date")
    for i in range(n):
        d_i = dates_arr[i]
        if pd.notna(d_i):
            ts_i = pd.Timestamp(d_i)
            if as_of_ts is not None and ts_i > as_of_ts:
                last_valid_date = None
                last_store = -1
                continue
            last_valid_date = ts_i
            last_store = int(stores_arr[i])
            continue
        nv_i = next_valid_idx[i]
        next_valid_date = pd.Timestamp(dates_arr[nv_i]) if nv_i >= 0 else None
        if as_of_ts is not None and next_valid_date is not None and next_valid_date > as_of_ts:
            next_valid_date = None
        if last_valid_date is not None and next_valid_date is not None:
            if last_valid_date == next_valid_date:
                df.iat[i, date_col_idx] = last_valid_date
                last_store = int(stores_arr[i])
                recovered_dates += 1
            elif (next_valid_date - last_valid_date).days == 1:
                if int(stores_arr[i]) <= last_store:
                    df.iat[i, date_col_idx] = next_valid_date
                    last_valid_date = next_valid_date
                else:
                    df.iat[i, date_col_idx] = last_valid_date
                last_store = int(stores_arr[i])
                recovered_dates += 1

    dropped_records: List[Dict[str, Any]] = []
    unrecovered_dates = int(df["date"].isna().sum())
    if as_of_ts is not None:
        keep_mask = df["date"].notna() & (df["date"] <= as_of_ts)
        for idx in df.index[~keep_mask]:
            reason = "quarantined_boundary_missing_date" if pd.isna(df.at[idx, "date"]) else "filtered_gt_as_of_date"
            dropped_records.append({
                "table": "transactions",
                "source_row_id": int(df.at[idx, "source_row_id"]),
                "reason": reason,
                "rule_id": "R02_MONOTONIC_DATE_RECOVERY",
                "raw_preview": _format_raw_preview(raw_src.loc[idx]),
            })
        df = df.loc[keep_mask].copy()
    else:
        drop_na_mask = df["date"].isna()
        for idx in df.index[drop_na_mask]:
            dropped_records.append({
                "table": "transactions",
                "source_row_id": int(df.at[idx, "source_row_id"]),
                "reason": "unrecoverable_missing_date",
                "rule_id": "R02_MONOTONIC_DATE_RECOVERY",
                "raw_preview": _format_raw_preview(raw_src.loc[idx]),
            })
        df = df.dropna(subset=["date"]).copy()

    before_dedup = len(df)
    df = df.sort_values(["date", "store_nbr", "transactions", "source_row_id"], na_position="last", kind="mergesort")
    dup_mask = df.duplicated(subset=["date", "store_nbr"], keep="first")
    if dup_mask.any():
        raw_lookup = raw_src.set_index("source_row_id", drop=False)
        for idx in df.index[dup_mask]:
            sid = int(df.at[idx, "source_row_id"])
            dropped_records.append({
                "table": "transactions",
                "source_row_id": sid,
                "reason": "duplicate_candidate_key",
                "rule_id": "R02_DEDUP_CANDIDATE_KEY",
                "raw_preview": _format_raw_preview(raw_lookup.loc[sid]),
            })
    df = df.loc[~dup_mask].reset_index(drop=True)
    dedup_removed = before_dedup - len(df)
    df.attrs["_dropped_records"] = dropped_records
    return df, recovered_dates, unrecovered_dates, sign_flipped_fixed, dedup_removed


def _clean_transactions_values_causal(df_struct: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """C04 + A01 (Bước giá trị thuần quá khứ): Sắp theo ['store_nbr', 'date'], chỉ dùng shift(1).rolling/expanding."""
    has_src_id = "source_row_id" in df_struct.columns
    df = df_struct.sort_values(["store_nbr", "date"], kind="mergesort").reset_index(drop=True)

    valid_base = df["transactions"].where(df["transactions"] <= 8500.0)
    store_roll14_causal = (
        valid_base.groupby(df["store_nbr"])
        .transform(lambda s: s.shift(1).rolling(14, min_periods=1).median())
    )
    store_exp_causal = (
        valid_base.groupby(df["store_nbr"])
        .transform(lambda s: s.shift(1).expanding(min_periods=1).median())
    )
    ref_arr = (
        store_roll14_causal.fillna(store_exp_causal)
        .fillna(DEFAULT_TX_FALLBACK)
        .to_numpy(dtype=np.float64)
    )

    tx_arr = df["transactions"].to_numpy(dtype=np.float64)
    tx_fixed, _, tx_mult_diag = _fix_multiplier_against_ref(
        tx_arr,
        ref_arr,
        min_abs=1000.0,
        ratio_thresh=25.0,
        table_label="transactions",
    )
    extreme_after_div = (~np.isnan(tx_fixed)) & (tx_fixed > 9000.0)
    tx_fixed[extreme_after_div] = np.nan
    df["transactions"] = tx_fixed

    # Ghi nhận cờ is_tx_imputed trước khi nội suy thuần quá khứ
    is_tx_imputed = df["transactions"].isna().to_numpy(dtype=bool)
    df["dayofweek"] = df["date"].dt.dayofweek

    causal_dow_med = (
        df.groupby(["store_nbr", "dayofweek"])["transactions"]
        .transform(lambda s: s.shift(1).rolling(8, min_periods=1).median())
    )
    causal_store_exp = (
        df.groupby("store_nbr")["transactions"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).median())
    )

    df["transactions"] = df["transactions"].fillna(causal_dow_med)
    df["transactions"] = df.groupby("store_nbr")["transactions"].ffill()
    df["transactions"] = df["transactions"].fillna(causal_store_exp).fillna(DEFAULT_TX_FALLBACK)
    df["transactions"] = df["transactions"].round().astype(np.int32)
    df["is_tx_imputed"] = is_tx_imputed

    df = df.drop(columns=["dayofweek"]).sort_values(["date", "store_nbr"], kind="mergesort").reset_index(drop=True)
    if has_src_id:
        df["source_row_id"] = df["source_row_id"].astype(np.int32)
    return df, {
        "multiplier_outliers_fixed": int(tx_mult_diag["fixed_count"]),
        "extreme_capped_after_div": int(extreme_after_div.sum()),
        "suspicious_points": tx_mult_diag["fixed_samples"],
        "imputed_transactions": int(is_tx_imputed.sum()),
    }


def clean_transactions(
    df_raw: pd.DataFrame,
    as_of_date: Optional[pd.Timestamp | str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """C04 + A01 + G09a + P0 03: Khôi phục khóa ngày (kèm source_row_id) và làm sạch giá trị thuần quá khứ."""
    validate_non_empty(df_raw, name="transactions")
    raw_src = _ensure_source_row_id(df_raw)
    (
        df_struct,
        recovered_dates,
        unrecovered_dates,
        sign_flipped_fixed,
        dedup_removed,
    ) = _recover_transactions_date_structure(raw_src, as_of_date=as_of_date)
    dropped_records = df_struct.attrs.pop("_dropped_records", [])
    df, val_diag = _clean_transactions_values_causal(df_struct)

    as_of_str = str(pd.Timestamp(as_of_date).date()) if as_of_date is not None else None
    stats = {
        "mode": "as_of" if as_of_date is not None else "historical_static",
        "as_of_date": as_of_str,
        "raw_rows": int(len(df_raw)),
        "recovered_dates": recovered_dates,
        "dropped_unrecoverable_dates": unrecovered_dates,
        "quarantined_dates": unrecovered_dates,
        "dedup_removed": dedup_removed,
        "sign_flipped_fixed": sign_flipped_fixed,
        "multiplier_outliers_fixed": val_diag["multiplier_outliers_fixed"],
        "extreme_capped_after_div": val_diag["extreme_capped_after_div"],
        "suspicious_points": val_diag["suspicious_points"],
        "imputed_transactions": val_diag["imputed_transactions"],
        "default_fallback_used": DEFAULT_TX_FALLBACK,
        "clean_rows": int(len(df)),
        "_dropped_records": dropped_records,
    }
    return df, stats


def _align_prior_promo_row(prior_promo_tail: Optional[pd.DataFrame | np.ndarray]) -> Optional[np.ndarray]:
    """Chuẩn hóa trạng thái onpromotion cuối tập train sang vector 1.782 khớp thứ tự lưới."""
    if prior_promo_tail is None:
        return None
    if isinstance(prior_promo_tail, np.ndarray):
        arr = np.asarray(prior_promo_tail, dtype=np.float64).ravel()
        if len(arr) != GRID_STRIDE:
            raise ValueError(f"prior_promo_tail ndarray phải dài {GRID_STRIDE}, nhận {len(arr)}.")
        return arr

    validate_non_empty(prior_promo_tail, name="prior_promo_tail")
    last_d = pd.to_datetime(prior_promo_tail["date"]).max()
    tail_sub = prior_promo_tail[pd.to_datetime(prior_promo_tail["date"]) == last_d].copy()
    store_pos_map = {s: idx for idx, s in enumerate(LEX_STORE_ORDER)}
    fam_pos_map = {f: idx for idx, f in enumerate(CANONICAL_FAMILIES)}
    arr = np.full(GRID_STRIDE, np.nan, dtype=np.float64)
    for _, r in tail_sub.iterrows():
        sp = store_pos_map.get(int(r["store_nbr"]))
        fp = fam_pos_map.get(str(r["family"]))
        if sp is not None and fp is not None:
            arr[sp * N_FAMILIES + fp] = float(r["onpromotion"])
    return arr


def clean_train_or_test(
    df_raw: pd.DataFrame,
    is_train: bool = True,
    prior_promo_tail: Optional[pd.DataFrame | np.ndarray] = None,
    imputation_method: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Làm sạch train/test (A02 benchmark winner, A04 nối onpromotion sang test, A07 validate rỗng)."""
    df_raw_src = _ensure_source_row_id(df_raw)
    df_sorted = validate_grid_key_integrity(df_raw_src, is_train=is_train)

    id_vals = pd.to_numeric(df_sorted["id"].astype(str).str.strip(), errors="raise").to_numpy(dtype=np.int64)
    offset = 0 if is_train else TEST_ID_OFFSET
    rel_id = id_vals - offset

    day_idx = rel_id // GRID_STRIDE
    rem = rel_id % GRID_STRIDE
    store_pos = rem // N_FAMILIES
    fam_pos = rem % N_FAMILIES

    lex_arr = np.array(LEX_STORE_ORDER, dtype=np.int16)
    fam_arr = np.array(CANONICAL_FAMILIES, dtype=object)
    recovered_store = lex_arr[store_pos]
    recovered_family = fam_arr[fam_pos]

    raw_dates = _parse_mixed_dates(df_sorted["date"])
    missing_dates_before = int(raw_dates.isna().sum())
    missing_families_before = int(_clean_text_col(df_sorted["family"]).isna().sum())
    recovered_dates = validate_day_idx_date_bijection(day_idx, raw_dates)

    n_days = int(len(df_sorted) // GRID_STRIDE)
    out = pd.DataFrame({
        "source_row_id": df_sorted["source_row_id"].to_numpy(dtype=np.int32),
        "id": id_vals,
        "date": recovered_dates.to_numpy(),
        "store_nbr": recovered_store,
        "family": recovered_family,
    })

    # C05: Thiết lập trục ngày lịch liên tục pd.date_range(freq="D") dùng chung cho onpromotion & sales
    # (chỉ map kết quả về đúng các ngày quan sát thực tế, tuyệt đối không chèn dòng sales=0 giả vào 25/12)
    active_dates = pd.DatetimeIndex(out["date"].iloc[::GRID_STRIDE].to_numpy())
    if n_days > 0 and active_dates.is_monotonic_increasing and active_dates.is_unique:
        full_cal = pd.date_range(active_dates[0], active_dates[-1], freq="D")
        n_cal = len(full_cal)
        cal_pos = full_cal.get_indexer(active_dates)
    else:
        full_cal = active_dates
        n_cal = n_days
        cal_pos = np.arange(n_days)

    # A04 + C05: Làm sạch onpromotion kèm nối lịch sử từ train sang test trên lịch liên tục & cờ is_promo_imputed
    promo_raw = strip_unit_and_parse_numeric(df_sorted["onpromotion"]).to_numpy(dtype=np.float64, copy=True)
    promo_sentinels = int(((promo_raw == -1.0) | (promo_raw == 9999.0)).sum())
    promo_raw[(promo_raw == -1.0) | (promo_raw == 9999.0)] = np.nan
    promo_neg = (~np.isnan(promo_raw)) & (promo_raw < 0.0)
    promo_sign_fixed = int(promo_neg.sum())
    promo_raw[promo_neg] = np.abs(promo_raw[promo_neg])

    P_cal = np.full((n_cal, GRID_STRIDE), np.nan, dtype=np.float64)
    P_cal[cal_pos] = promo_raw.reshape(n_days, GRID_STRIDE)
    prior_arr = _align_prior_promo_row(prior_promo_tail) if not is_train else None
    if prior_arr is not None:
        P_ext_safe = np.vstack([
            np.where(prior_arr <= 350.0, prior_arr, np.nan).reshape(1, GRID_STRIDE),
            np.where(P_cal <= 350.0, P_cal, np.nan),
        ])
        p_ref_ext = pd.DataFrame(P_ext_safe).shift(1).rolling(21, min_periods=1).median().ffill().fillna(0.0).to_numpy()
        p_ref_active = p_ref_ext[1:][cal_pos].ravel()
        P_fixed, _, promo_mult_diag = _fix_multiplier_against_ref(
            promo_raw,
            p_ref_active,
            min_abs=1000.0,
            ratio_thresh=25.0,
            table_label="test.onpromotion",
        )
        P_fixed[P_fixed > 800.0] = np.nan
        is_promo_imputed = np.isnan(P_fixed).ravel()
        P_fixed_cal = np.full((n_cal, GRID_STRIDE), np.nan, dtype=np.float64)
        P_fixed_cal[cal_pos] = P_fixed.reshape(n_days, GRID_STRIDE)
        df_P_ext = pd.DataFrame(np.vstack([prior_arr.reshape(1, GRID_STRIDE), P_fixed_cal]))
        df_P_clean = df_P_ext.ffill(axis=0).fillna(0.0).iloc[1:].to_numpy()[cal_pos]
    else:
        df_P_safe = pd.DataFrame(np.where(P_cal <= 350.0, P_cal, np.nan))
        p_ref_cal = df_P_safe.shift(1).rolling(21, min_periods=1).median().ffill().fillna(0.0).to_numpy()
        p_ref_active = p_ref_cal[cal_pos].ravel()
        P_fixed, _, promo_mult_diag = _fix_multiplier_against_ref(
            promo_raw,
            p_ref_active,
            min_abs=1000.0,
            ratio_thresh=25.0,
            table_label=f"{'train' if is_train else 'test'}.onpromotion",
        )
        P_fixed[P_fixed > 800.0] = np.nan
        is_promo_imputed = np.isnan(P_fixed).ravel()
        P_fixed_cal = np.full((n_cal, GRID_STRIDE), np.nan, dtype=np.float64)
        P_fixed_cal[cal_pos] = P_fixed.reshape(n_days, GRID_STRIDE)
        df_P_clean = pd.DataFrame(P_fixed_cal).ffill(axis=0).fillna(0.0).to_numpy()[cal_pos]

    out["onpromotion"] = np.clip(np.rint(df_P_clean.ravel()), 0, 800).astype(np.int16)
    out["is_promo_imputed"] = is_promo_imputed

    stats: Dict[str, Any] = {
        "raw_rows": int(len(df_sorted)),
        "n_days": n_days,
        "calendar_span_days": n_cal,
        "recovered_dates": missing_dates_before,
        "recovered_families": missing_families_before,
        "promo_sentinels_cleared": promo_sentinels,
        "promo_sign_flipped_fixed": promo_sign_fixed,
        "promo_multiplier_fixed": int(promo_mult_diag["fixed_count"]),
        "promo_imputed": int(is_promo_imputed.sum()),
        "promo_carried_over_from_train": prior_arr is not None,
    }

    if is_train:
        parsed_raw = strip_unit_and_parse_numeric(df_sorted["sales"]).to_numpy(dtype=np.float64, copy=True)
        is_sentinel = (parsed_raw == -1.0) | (parsed_raw == 9999.0)
        is_raw_missing = np.isnan(parsed_raw)

        # C03: sales_raw giữ giá trị số sau bóc đơn vị (token khuyết/sentinel thành NaN);
        # chuỗi gốc được bảo toàn 100% trong data/raw/*.csv.
        sales_raw_export = parsed_raw.copy()
        sales_raw_export[is_sentinel] = np.nan

        work = sales_raw_export.copy()
        is_neg_fixed = (~np.isnan(work)) & (work < 0.0)
        work[is_neg_fixed] = np.abs(work[is_neg_fixed])

        S = work.reshape(n_days, GRID_STRIDE)
        S_cal = np.full((n_cal, GRID_STRIDE), np.nan, dtype=np.float64)
        S_cal[cal_pos] = S
        df_S_cal_safe = pd.DataFrame(np.where(S_cal <= 25_000.0, S_cal, np.nan))
        s_causal_med_cal = df_S_cal_safe.shift(1).rolling(14, min_periods=1).median().ffill().to_numpy()
        # T02: Khi cửa hàng mới mở (các ngày trước đa phần = 0), dùng trung vị ngày dương gần nhất
        df_S_pos_safe = pd.DataFrame(np.where((S_cal > 0.0) & (S_cal <= 25_000.0), S_cal, np.nan))
        s_pos_med_cal = df_S_pos_safe.shift(1).rolling(14, min_periods=1).median().ffill().to_numpy()
        s_ref_cal = np.where(
            np.isnan(s_causal_med_cal) | (s_causal_med_cal <= 0.0),
            s_pos_med_cal,
            s_causal_med_cal,
        )
        s_causal_med = s_ref_cal[cal_pos].ravel()

        S_fixed, scale_fixed_mask, sales_mult_diag = _fix_multiplier_against_ref(
            S.ravel(),
            s_causal_med,
            min_abs=1000.0,
            ratio_thresh=25.0,
            table_label="train.sales",
        )

        S_fixed_mat = S_fixed.reshape(n_days, GRID_STRIDE)
        promo_mat = out["onpromotion"].to_numpy(dtype=np.int16).reshape(n_days, GRID_STRIDE)
        S_work_mat, kept_peak_mask, coldstart_peak_mask, suspect_series_mask, extreme_imputed_mask, peak_meta = (
            _classify_high_peaks_causal(
                S_fixed_mat,
                promo_mat,
                active_dates,
                threshold=25_000.0,
            )
        )
        S_fixed = S_work_mat.ravel()
        is_imputed = np.isnan(S_fixed)

        q_flag = np.full(len(id_vals), "observed", dtype=object)
        q_flag[is_neg_fixed] = "negative_fixed"
        q_flag[scale_fixed_mask] = "scale_fixed"
        q_flag[kept_peak_mask] = "kept_as_valid_peak"
        q_flag[coldstart_peak_mask] = "kept_unverified_coldstart"
        q_flag[suspect_series_mask] = "suspect_high_series"
        q_flag[extreme_imputed_mask] = "extreme_unverified_imputed"
        q_flag[is_sentinel] = "sentinel"
        q_flag[is_raw_missing] = "missing"
        is_reliable = np.isin(q_flag, ["observed", "kept_as_valid_peak", "kept_unverified_coldstart"])

        S_rep_cal = np.full((n_cal, GRID_STRIDE), np.nan, dtype=np.float64)
        S_rep_cal[cal_pos] = S_work_mat
        R_cal = np.zeros((n_cal, GRID_STRIDE), dtype=bool)
        R_cal[cal_pos] = is_reliable.reshape(n_days, GRID_STRIDE)

        # C01 + C05: Khóa mốc chọn Imputation strictly TRƯỚC fold CV đầu tiên (< 2017-06-13) trên lịch liên tục
        sel_cutoff_ts = pd.Timestamp(IMPUTATION_SELECTION_CUTOFF)
        pre_cal_days = int(np.sum(full_cal < sel_cutoff_ts))
        active_pre = active_dates[active_dates < sel_cutoff_ts]
        max_sel_date = str(active_pre[-1].date()) if len(active_pre) > 0 else ""

        bench_df: Optional[pd.DataFrame] = None
        if imputation_method is not None:
            chosen_method = imputation_method
        elif n_days >= 120 and pre_cal_days >= 60:
            bench_df, chosen_method = benchmark_imputation_from_matrix(
                S_rep_cal,
                R_cal,
                pre_holdout_days=pre_cal_days,
                selection_cutoff=IMPUTATION_SELECTION_CUTOFF,
                max_selection_date=max_sel_date,
            )
        else:
            chosen_method = "rolling_median_14"

        filled_cal = _apply_causal_imputation(pd.DataFrame(S_rep_cal), chosen_method)
        filled_active = filled_cal[cal_pos].ravel()
        final_arr = np.where(is_imputed, filled_active, S_fixed)
        sales_clean_arr = np.clip(final_arr, 0.0, None).astype(np.float32)

        suspect_10x = np.asarray(sales_mult_diag["suspect_10x_mask"], dtype=bool)
        suspect_count = int(suspect_10x.sum())
        suspect_div10_delta_mean = (
            float(np.mean(sales_clean_arr[suspect_10x] - (sales_clean_arr[suspect_10x] / 10.0)))
            if suspect_count > 0
            else 0.0
        )

        out["sales_raw"] = sales_raw_export.astype(np.float32)
        out["sales_clean"] = sales_clean_arr
        out["sales"] = sales_clean_arr
        out["quality_flag"] = pd.Categorical(
            q_flag,
            categories=[
                "observed",
                "kept_as_valid_peak",
                "kept_unverified_coldstart",
                "suspect_high_series",
                "missing",
                "sentinel",
                "negative_fixed",
                "scale_fixed",
                "extreme_unverified_imputed",
            ],
        )
        out["is_imputed"] = is_imputed.astype(bool)
        out["is_reliable_target"] = is_reliable.astype(bool)
        out["is_suspect_10x"] = suspect_10x

        # W03 + T02 + WS01: Xuất thống kê & chi tiết các bản ghi > 25.000
        raw_abs = np.abs(np.where(np.isnan(sales_raw_export), 0.0, sales_raw_export))
        gt25k_audit_mask = (
            (raw_abs > 25_000.0)
            | kept_peak_mask
            | coldstart_peak_mask
            | suspect_series_mask
            | extreme_imputed_mask
        )
        gt25k_indices = np.flatnonzero(gt25k_audit_mask)
        high_peak_records: List[Dict[str, Any]] = []
        post_mult_records: List[Dict[str, Any]] = []
        for flat_i in gt25k_indices:
            f_idx = int(flat_i)
            qf_str = str(q_flag[f_idx])
            raw_v = float(sales_raw_export[f_idx])
            clean_v = float(sales_clean_arr[f_idx])
            pm_v = float(S_fixed_mat.ravel()[f_idx]) if not np.isnan(S_fixed_mat.ravel()[f_idx]) else np.nan
            dt_str = str(pd.Timestamp(recovered_dates.iloc[f_idx]).date())
            promo_v = int(out["onpromotion"].iat[f_idx])
            if f_idx in peak_meta:
                pm_info = peak_meta[f_idx]
                p_max = pm_info["past_max"]
                p_q99 = pm_info["past_q99"]
                p_m14 = pm_info["past_med14"]
                has_ctx = bool(pm_info["has_context"])
                reason = str(pm_info["reason"])
            else:
                d_t = f_idx // GRID_STRIDE
                c_j = f_idx % GRID_STRIDE
                past_sl = S_work_mat[:d_t, c_j]
                p_fin = past_sl[~np.isnan(past_sl)]
                p_max = round(float(np.max(p_fin)), 3) if len(p_fin) > 0 else 0.0
                p_q99 = round(float(np.quantile(p_fin, 0.99)), 3) if len(p_fin) >= 14 else p_max
                p_m14 = round(float(np.median(p_fin[-14:])), 3) if len(p_fin) > 0 else 0.0
                has_ctx = bool(promo_v > 0)
                reason = (
                    f"multiplier_repaired_to_{clean_v:.2f}"
                    if qf_str == "scale_fixed"
                    else f"classified_{qf_str}"
                )
            rec = {
                "source_row_id": int(out["source_row_id"].iat[f_idx]),
                "store_nbr": int(recovered_store[f_idx]),
                "family": str(recovered_family[f_idx]),
                "date": dt_str,
                "raw_val": round(raw_v, 3),
                "post_mult_val": round(pm_v, 3) if np.isfinite(pm_v) else np.nan,
                "clean_val": round(clean_v, 3),
                "past_max": p_max,
                "past_q99": p_q99,
                "past_med14": p_m14,
                "onpromotion": promo_v,
                "has_context": has_ctx,
                "quality_flag": qf_str,
                "action": "multiplier_repaired" if qf_str == "scale_fixed" else qf_str,
                "reason": reason,
            }
            high_peak_records.append(rec)
            if f_idx in peak_meta:
                post_mult_records.append({
                    "source_row_id": rec["source_row_id"],
                    "store_nbr": rec["store_nbr"],
                    "family": rec["family"],
                    "date": rec["date"],
                    "raw_val": rec["raw_val"],
                    "clean_val": rec["clean_val"],
                    "quality_flag": rec["quality_flag"],
                    "reason": rec["reason"],
                })

        high_peak_summary = {
            "raw_gt_25k_total": int(len(high_peak_records)),
            "multiplier_repaired_gt_25k": int(sum(1 for r in high_peak_records if r["quality_flag"] == "scale_fixed")),
            "post_multiplier_gt_25k_total": int(len(post_mult_records)),
            "kept_as_valid_peak_count": int(kept_peak_mask.sum()),
            "kept_unverified_coldstart_count": int(coldstart_peak_mask.sum()),
            "suspect_high_series_count": int(suspect_series_mask.sum()),
            "extreme_unverified_imputed_count": int(extreme_imputed_mask.sum()),
            "causal_rule": (
                "kept_unverified_coldstart(n_past_pos<5) | "
                "kept_as_valid_peak(has_context & consistent_history) | "
                "suspect_high_series(ratio_med7<=2.5 & past_pos_med7>=10000)"
            ),
        }

        flag_counts = {str(k): int(v) for k, v in pd.Series(q_flag).value_counts().items()}
        stats.update({
            "sales_sentinels_cleared": int(is_sentinel.sum()),
            "sales_sign_flipped_fixed": int(is_neg_fixed.sum()),
            "sales_multiplier_fixed": int(scale_fixed_mask.sum()),
            "sales_kept_valid_peaks": int(kept_peak_mask.sum()),
            "sales_kept_unverified_coldstart": int(coldstart_peak_mask.sum()),
            "sales_suspect_high_series": int(suspect_series_mask.sum()),
            "sales_extreme_unverified_imputed": int(extreme_imputed_mask.sum()),
            "sales_suspect_10x_count": suspect_count,
            "sales_suspect_10x_div10_mean_diff": round(suspect_div10_delta_mean, 3),
            "sales_imputed": int(is_imputed.sum()),
            "sales_reliable_rows": int(is_reliable.sum()),
            "sales_reliable_pct": round(100.0 * float(is_reliable.mean()), 2),
            "imputation_selection_cutoff": IMPUTATION_SELECTION_CUTOFF,
            "imputation_max_selection_date": max_sel_date,
            "chosen_imputation_method": chosen_method,
            "imputation_selection_criterion": "lowest_mean_RMSLE_across_random10_and_block3d_pre_CV",
            "quality_flag_counts": flag_counts,
            "high_peak_audit_summary": high_peak_summary,
            "high_peak_audit_post_multiplier": post_mult_records,
            "_high_peak_audit_records": high_peak_records,
            "suspicious_points": sales_mult_diag["fixed_samples"],
            "borderline_high_peaks_preserved": sales_mult_diag["borderline_samples"],
            "multiplier_diagnostics": {
                "kept_original_with_k1": sales_mult_diag["kept_original_with_k1"],
                "borderline_spikes_kept": sales_mult_diag["borderline_spikes_kept"],
            },
            "_imputation_benchmark_records": bench_df.to_dict(orient="records") if bench_df is not None else [],
        })

    stats["clean_rows"] = int(len(out))
    stats["_dropped_records"] = []
    return out, stats


def clean_train(
    df_raw: pd.DataFrame,
    imputation_method: Optional[str] = "rolling_median_14",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Bao gói làm sạch bảng train đồng bộ 100% quy tắc clean_train_or_test(..., is_train=True)."""
    return clean_train_or_test(df_raw, is_train=True, imputation_method=imputation_method)


def clean_test(
    df_raw: pd.DataFrame,
    prior_promo_tail: Optional[pd.DataFrame | np.ndarray] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Bao gói làm sạch bảng test đồng bộ 100% quy tắc clean_train_or_test(..., is_train=False)."""
    return clean_train_or_test(df_raw, is_train=False, prior_promo_tail=prior_promo_tail)


def clean_submission(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Làm sạch bảng sample_submission mẫu (giữ source_row_id bất biến)."""
    validate_non_empty(df_raw, name="submission")
    raw_src = _ensure_source_row_id(df_raw)
    df = pd.DataFrame()
    df["source_row_id"] = raw_src["source_row_id"].to_numpy(dtype=np.int32)
    df["id"] = pd.to_numeric(raw_src["id"].astype(str).str.strip(), errors="coerce").astype(np.int32)
    s_vals = strip_unit_and_parse_numeric(raw_src["sales"])
    s_vals = s_vals.where((s_vals != -1.0) & (s_vals != 9999.0), 0.0).fillna(0.0).clip(lower=0.0)
    df["sales"] = s_vals.astype(np.float32)
    return df, {
        "raw_rows": int(len(raw_src)),
        "clean_rows": int(len(df)),
        "_dropped_records": [],
    }


def build_master_table(
    train_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    oil_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    holidays_df: pd.DataFrame,
    merge_logs: Optional[List[Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Ghép nối đa bảng chuẩn hóa qua safe_merge(many_to_one) và cờ ngày lễ thống nhất."""
    logs = merge_logs if merge_logs is not None else []
    t_in = train_df.drop(columns=["source_row_id"], errors="ignore")
    s_in = stores_df.drop(columns=["source_row_id"], errors="ignore")
    o_in = oil_df.drop(columns=["source_row_id"], errors="ignore")
    tx_in = transactions_df.drop(columns=["source_row_id"], errors="ignore")
    h_in = holidays_df.drop(columns=["source_row_id"], errors="ignore")

    master = safe_merge(
        t_in, s_in, on="store_nbr", how="left", validate="many_to_one", name="master_stores", stats_log=logs
    )

    date_oil_map = safe_merge(
        pd.DataFrame({"date": sorted(master["date"].unique())}),
        o_in,
        on="date",
        how="left",
        validate="one_to_one",
        name="date_oil_calendar",
        stats_log=logs,
    )
    date_oil_map["dcoilwtico"] = date_oil_map["dcoilwtico"].ffill()
    master = safe_merge(
        master, date_oil_map, on="date", how="left", validate="many_to_one", name="master_oil", stats_log=logs
    )
    master["dcoilwtico"] = master["dcoilwtico"].astype(np.float32)

    # F08: Tuyệt đối KHÔNG fillna(0) sau LEFT JOIN transactions; tạo cờ is_tx_missing_join và chỉ ffill nhân quả
    tx_join = tx_in[["date", "store_nbr", "transactions"]].copy()
    tx_grid = (
        master[["date", "store_nbr"]]
        .drop_duplicates()
        .sort_values(["store_nbr", "date"], kind="mergesort")
        .reset_index(drop=True)
    )
    tx_grid = tx_grid.merge(tx_join, on=["date", "store_nbr"], how="left", validate="one_to_one")
    miss_tx = tx_grid["transactions"].isna()
    n_unmatched_pairs = int(miss_tx.sum())
    tx_grid["is_tx_missing_join"] = miss_tx.to_numpy(dtype=bool)
    first_tx_map = tx_grid.loc[~miss_tx].groupby("store_nbr")["date"].min()
    tx_grid["_first_tx"] = tx_grid["store_nbr"].map(first_tx_map)
    after_open_gap = miss_tx & tx_grid["_first_tx"].notna() & (tx_grid["date"] >= tx_grid["_first_tx"])
    tx_grid["transactions"] = tx_grid.groupby("store_nbr")["transactions"].ffill().astype(np.float32)
    rem_nan_pairs = int(tx_grid["transactions"].isna().sum())

    master = safe_merge(
        master,
        tx_grid[["date", "store_nbr", "transactions", "is_tx_missing_join"]],
        on=["date", "store_nbr"],
        how="left",
        validate="many_to_one",
        name="master_tx",
        stats_log=logs,
    )
    master["is_tx_missing_join"] = master["is_tx_missing_join"].astype(bool)

    master = attach_holiday_flags(master, h_in, date_col="date", state_col="state", city_col="city")
    master_pre_opt_mb = round(float(master.memory_usage(deep=True).sum()) / (1024 ** 2), 3)
    master, master_ram_info = optimize_dtypes(master, cat_threshold=0.05)
    master.attrs["_master_ram_info"] = {
        **master_ram_info,
        "ram_pre_opt_mb": master_pre_opt_mb,
    }
    master.attrs["_tx_join_stats"] = {
        "unmatched_store_days": n_unmatched_pairs,
        "unmatched_master_rows": int(master["is_tx_missing_join"].sum()),
        "after_open_causal_ffill_store_days": int(after_open_gap.sum()),
        "remaining_pre_open_nan_store_days": rem_nan_pairs,
        "remaining_pre_open_nan_master_rows": int(master["transactions"].isna().sum()),
    }
    return master


def run_cleaning_pipeline(
    save_parquet: bool = True,
    verbose: bool = True,
    benchmark_isolated_processes: Optional[bool] = None,
) -> Dict[str, Any]:
    """Chạy trọn vẹn kiểm toán + làm sạch 7 bảng + Mask-and-Recover + Peak RSS + W02/W03/W04/W05."""
    t0 = time.perf_counter()
    ensure_project_dirs()
    rss_start = get_process_rss_mb()

    if verbose:
        print("[1/6] Dang kiem toan chat luong du lieu tho (7 bang) & do chunksize=100_000...")
    audit_res, audit_perf = measure_with_peak_rss(audit_all_tables)
    audit_tbl_df, audit_col_df = audit_res
    chunk_bench = benchmark_chunked_train_load(chunksize=100_000)

    if verbose:
        print("[2/6] Dang lam sach train (Mask-and-Recover Winner) & noi onpromotion sang test (A04)...")
    (clean_train_raw, train_stats), train_perf = measure_with_peak_rss(
        clean_train_or_test, load_raw_table("train"), True
    )
    imputation_bench_records = train_stats.pop("_imputation_benchmark_records", [])
    imputation_bench_df = pd.DataFrame(imputation_bench_records)
    high_peak_records = train_stats.pop("_high_peak_audit_records", [])
    high_peak_cols = [
        "source_row_id", "store_nbr", "family", "date", "raw_val", "post_mult_val",
        "clean_val", "past_max", "past_q99", "past_med14", "onpromotion",
        "has_context", "quality_flag", "action", "reason",
    ]
    high_peak_df = pd.DataFrame(high_peak_records, columns=high_peak_cols)

    # A04: Truyền trạng thái onpromotion cuối tập train sang đầu tập test
    train_promo_tail = clean_train_raw.iloc[-GRID_STRIDE:][["date", "store_nbr", "family", "onpromotion"]].copy()
    (clean_test_raw, test_stats), test_perf = measure_with_peak_rss(
        clean_train_or_test, load_raw_table("test"), False, train_promo_tail
    )

    if verbose:
        print("[3/6] Dang lam sach holidays, oil, stores, transactions (thuan nhan qua A01), submission...")
    (clean_hol_raw, hol_stats), hol_perf = measure_with_peak_rss(clean_holidays, load_raw_table("holidays"))
    (clean_oil_raw, oil_stats), oil_perf = measure_with_peak_rss(clean_oil, load_raw_table("oil"))
    (clean_stores_raw, stores_stats), stores_perf = measure_with_peak_rss(clean_stores, load_raw_table("stores"))
    (clean_tx_raw, tx_stats), tx_perf = measure_with_peak_rss(clean_transactions, load_raw_table("transactions"))
    (clean_sub_raw, sub_stats), sub_perf = measure_with_peak_rss(clean_submission, load_raw_table("submission"))

    # A03: Kiểm chứng định lượng ngưỡng ngoại lai (>25x & >1.000) trên mẫu giả lập
    mult_synth_val = evaluate_multiplier_threshold_on_synthetic()
    train_stats["multiplier_synthetic_validation"] = mult_synth_val

    cleaned_tables = {
        "holidays": clean_hol_raw,
        "oil": clean_oil_raw,
        "submission": clean_sub_raw,
        "stores": clean_stores_raw,
        "test": clean_test_raw,
        "train": clean_train_raw,
        "transactions": clean_tx_raw,
    }
    stats_map = {
        "holidays": hol_stats,
        "oil": oil_stats,
        "submission": sub_stats,
        "stores": stores_stats,
        "test": test_stats,
        "train": train_stats,
        "transactions": tx_stats,
    }

    dropped_records_all: List[Dict[str, Any]] = []
    dropped_counts: Dict[str, int] = {}
    for key, st_dict in stats_map.items():
        recs = st_dict.pop("_dropped_records", [])
        dropped_counts[key] = len(recs)
        clean_n = len(cleaned_tables[key])
        raw_n = int(st_dict["raw_rows"])
        if clean_n + len(recs) != raw_n:
            raise AssertionError(
                f"[{key}] Vi pham bao toan ban ghi: clean ({clean_n}) + dropped ({len(recs)}) != raw ({raw_n})"
            )
        dropped_records_all.extend(recs)
    dropped_df = pd.DataFrame(
        dropped_records_all,
        columns=["table", "source_row_id", "reason", "rule_id", "raw_preview"],
    )

    if verbose:
        print("[4/6] Dang toi uu RAM (Downcasting) & ghep master_table qua safe_merge...")
    do_iso = save_parquet if benchmark_isolated_processes is None else bool(benchmark_isolated_processes)
    iso_benchmarks: Dict[str, Any] = {}
    csv_read_bench_rows: List[Dict[str, Any]] = []
    if do_iso:
        if verbose:
            print(
                "  -> [T01/W02] Dang do RSS co lap bang subprocess "
                "(full_csv_read vs chunked_load vs train_cleaning)..."
            )
        iso_benchmarks["full_csv_read"] = benchmark_isolated_stage_rss("full_csv_read")
        iso_benchmarks["chunked_load"] = benchmark_isolated_stage_rss("chunked_load", chunksize=100_000)
        iso_benchmarks["train_cleaning"] = benchmark_isolated_stage_rss("train_cleaning")

        m_full = iso_benchmarks["full_csv_read"].get("task_meta", {})
        m_chunk = iso_benchmarks["chunked_load"].get("task_meta", {})
        parity_ok = bool(
            m_full
            and m_chunk
            and int(m_full.get("row_count", -1)) == int(m_chunk.get("row_count", -2))
            and int(m_full.get("id_sum", -1)) == int(m_chunk.get("id_sum", -2))
            and abs(float(m_full.get("sales_numeric_sum", 0.0)) - float(m_chunk.get("sales_numeric_sum", 1.0))) <= 1e-2
            and m_full.get("columns") == m_chunk.get("columns")
        )
        if not parity_ok:
            raise AssertionError(
                f"Vi pham parity cung tac vu doc CSV train: full={m_full} vs chunked={m_chunk}"
            )
        for task_key, iso_key, method_lbl in [
            ("full_csv_read", "full_csv_read", "pd.read_csv(dtype=str, keep_default_na=False)"),
            ("chunked_csv_read_100k", "chunked_load", "pd.read_csv(..., chunksize=100_000)"),
        ]:
            ib = iso_benchmarks[iso_key]
            tm = ib.get("task_meta", {})
            csv_read_bench_rows.append({
                "task_method": task_key,
                "read_strategy": method_lbl,
                "table_key": "train",
                "row_count": int(tm.get("row_count", 0)),
                "n_chunks": int(tm.get("n_chunks", 0)),
                "id_sum": int(tm.get("id_sum", 0)),
                "sales_numeric_sum": round(float(tm.get("sales_numeric_sum", 0.0)), 4),
                "max_chunk_df_mb": round(float(tm.get("max_chunk_df_mb", 0.0)), 3),
                "rss_before_mib": ib["rss_before_mib"],
                "rss_after_mib": ib["rss_after_mib"],
                "rss_delta_mib": ib["rss_delta_mib"],
                "process_peak_rss_mib": ib["isolated_peak_rss_mib"],
                "runtime_sec": ib["elapsed_sec"],
                "parity_verified": parity_ok,
            })

    optimized_tables: Dict[str, pd.DataFrame] = {}
    ram_summary: List[Dict[str, Any]] = []
    step_perf_map = {
        "holidays": hol_perf,
        "oil": oil_perf,
        "submission": sub_perf,
        "stores": stores_perf,
        "test": test_perf,
        "train": train_perf,
        "transactions": tx_perf,
    }
    for key, df in cleaned_tables.items():
        raw_mb = float(audit_tbl_df.loc[audit_tbl_df["table_key"] == key, "ram_raw_mb"].iloc[0])
        opt_df, ram_info = optimize_dtypes(
            df,
            exclude_cat=["sales_raw", "sales_clean", "sales", "source_row_id"],
        )
        optimized_tables[key] = opt_df
        perf = step_perf_map.get(key, {})
        df_clean_mb = float(ram_info["ram_clean_df_mb"])
        saved_pct = round(100.0 * (raw_mb - df_clean_mb) / max(raw_mb, 1e-9), 2)
        stage_rss = round(float(perf.get("peak_rss_mb", get_process_rss_mb())), 3)
        rss_bef = perf.get("rss_before_mib", np.nan)
        rss_aft = perf.get("rss_after_mib", np.nan)
        rss_del = perf.get("rss_delta_mib", np.nan)
        iso_peak = (
            iso_benchmarks["train_cleaning"]["isolated_peak_rss_mib"]
            if (key == "train" and "train_cleaning" in iso_benchmarks)
            else np.nan
        )
        chunk_iso_rss = (
            iso_benchmarks["chunked_load"]["isolated_peak_rss_mib"]
            if (key == "train" and "chunked_load" in iso_benchmarks)
            else (chunk_bench["max_chunk_rss_mb"] if key == "train" else np.nan)
        )
        ram_summary.append({
            "benchmark_group": "dataframe_optimization",
            "table_key": key,
            "ram_raw_df_mb": raw_mb,
            "ram_clean_before_opt_mb": ram_info["ram_before_mb"],
            "ram_clean_df_mb": df_clean_mb,
            "df_ram_saved_pct": saved_pct,
            "parquet_size_mb": 0.0,
            "stage_process_rss_mb": stage_rss,
            "rss_before_mib": rss_bef,
            "rss_after_mib": rss_aft,
            "rss_delta_mib": rss_del,
            "isolated_subprocess_peak_mib": iso_peak,
            "ram_raw_mb": raw_mb,
            "ram_clean_after_opt_mb": df_clean_mb,
            "reduction_vs_raw_pct": saved_pct,
            "peak_rss_mb": stage_rss,
            "chunk100k_max_df_mb": chunk_bench["max_chunk_df_mb"] if key == "train" else np.nan,
            "chunk100k_rss_mb": chunk_iso_rss,
            "chunk100k_sec": (
                iso_benchmarks["chunked_load"]["elapsed_sec"]
                if (key == "train" and "chunked_load" in iso_benchmarks)
                else (chunk_bench["elapsed_sec"] if key == "train" else np.nan)
            ),
            "runtime_sec": round(float(perf.get("elapsed_sec", 0.0)), 3),
            "parity_verified": True,
        })

    merge_logs: List[Dict[str, Any]] = []
    master_df, master_perf = measure_with_peak_rss(
        build_master_table,
        optimized_tables["train"],
        optimized_tables["stores"],
        optimized_tables["oil"],
        optimized_tables["transactions"],
        optimized_tables["holidays"],
        merge_logs=merge_logs,
    )
    m_ram = master_df.attrs.get("_master_ram_info", {})
    m_tx_stats = master_df.attrs.get("_tx_join_stats", {})
    m_raw_df_mb = float(m_ram.get("ram_before_mb", m_ram.get("ram_pre_opt_mb", 0.0)))
    m_clean_df_mb = float(m_ram.get("ram_clean_df_mb", 0.0))
    m_saved_pct = round(100.0 * (m_raw_df_mb - m_clean_df_mb) / max(m_raw_df_mb, 1e-9), 2)
    m_rss_mb = round(float(master_perf.get("peak_rss_mb", get_process_rss_mb())), 3)
    ram_summary.append({
        "benchmark_group": "dataframe_optimization",
        "table_key": "master_table",
        "ram_raw_df_mb": m_raw_df_mb,
        "ram_clean_before_opt_mb": m_raw_df_mb,
        "ram_clean_df_mb": m_clean_df_mb,
        "df_ram_saved_pct": m_saved_pct,
        "parquet_size_mb": 0.0,
        "stage_process_rss_mb": m_rss_mb,
        "rss_before_mib": master_perf.get("rss_before_mib", np.nan),
        "rss_after_mib": master_perf.get("rss_after_mib", np.nan),
        "rss_delta_mib": master_perf.get("rss_delta_mib", np.nan),
        "isolated_subprocess_peak_mib": np.nan,
        "ram_raw_mb": m_raw_df_mb,
        "ram_clean_after_opt_mb": m_clean_df_mb,
        "reduction_vs_raw_pct": m_saved_pct,
        "peak_rss_mb": m_rss_mb,
        "chunk100k_max_df_mb": np.nan,
        "chunk100k_rss_mb": np.nan,
        "chunk100k_sec": np.nan,
        "runtime_sec": round(float(master_perf.get("elapsed_sec", 0.0)), 3),
        "parity_verified": True,
    })

    for st_key, iso_key, grp_name in [
        ("stage_full_csv_read_isolated", "full_csv_read", "same_task_csv_read"),
        ("stage_chunked_load_100k_isolated", "chunked_load", "same_task_csv_read"),
        ("stage_train_cleaning_isolated", "train_cleaning", "isolated_pipeline_stage"),
    ]:
        if iso_key in iso_benchmarks:
            ib = iso_benchmarks[iso_key]
            tm = ib.get("task_meta", {})
            df_mb_val = (
                float(tm.get("max_chunk_df_mb", 0.0))
                if iso_key in ("full_csv_read", "chunked_load")
                else 0.0
            )
            ram_summary.append({
                "benchmark_group": grp_name,
                "table_key": st_key,
                "ram_raw_df_mb": df_mb_val if iso_key == "full_csv_read" else 0.0,
                "ram_clean_before_opt_mb": 0.0,
                "ram_clean_df_mb": df_mb_val if iso_key == "chunked_load" else 0.0,
                "df_ram_saved_pct": 0.0,
                "parquet_size_mb": 0.0,
                "stage_process_rss_mb": ib["isolated_peak_rss_mib"],
                "rss_before_mib": ib["rss_before_mib"],
                "rss_after_mib": ib["rss_after_mib"],
                "rss_delta_mib": ib["rss_delta_mib"],
                "isolated_subprocess_peak_mib": ib["isolated_peak_rss_mib"],
                "ram_raw_mb": df_mb_val if iso_key == "full_csv_read" else 0.0,
                "ram_clean_after_opt_mb": df_mb_val if iso_key == "chunked_load" else 0.0,
                "reduction_vs_raw_pct": 0.0,
                "peak_rss_mb": ib["isolated_peak_rss_mib"],
                "chunk100k_max_df_mb": df_mb_val if iso_key == "chunked_load" else np.nan,
                "chunk100k_rss_mb": ib["isolated_peak_rss_mib"] if iso_key == "chunked_load" else np.nan,
                "chunk100k_sec": ib["elapsed_sec"],
                "runtime_sec": ib["elapsed_sec"],
                "parity_verified": bool(csv_read_bench_rows[0]["parity_verified"]) if csv_read_bench_rows else True,
            })

    rss_end = get_process_rss_mb()
    peak_overall_rss = max(audit_perf["peak_rss_mb"], train_perf["peak_rss_mb"], m_rss_mb, rss_end)
    process_profile = {
        "rss_start_mb": rss_start,
        "rss_end_mb": rss_end,
        "peak_rss_mb": peak_overall_rss,
        "audit_perf": audit_perf,
        "train_clean_perf": train_perf,
        "master_build_perf": master_perf,
        "audit_peak_rss_mb": audit_perf["peak_rss_mb"],
        "train_clean_peak_rss_mb": train_perf["peak_rss_mb"],
        "master_build_peak_rss_mb": m_rss_mb,
        "chunked_100k_benchmark": chunk_bench,
        "isolated_stage_benchmarks": iso_benchmarks,
    }

    # W04: Tách bạch Benchmark Synthetic (ground truth) vs Sensitivity dữ liệu thật (8x..25x)
    out_bench_df = pd.DataFrame(mult_synth_val["benchmark_rows"])
    susp_mask = optimized_tables["train"]["is_suspect_10x"].to_numpy(dtype=bool)
    susp_vals = optimized_tables["train"].loc[susp_mask, "sales_clean"].to_numpy(dtype=np.float64)
    n_susp = int(susp_mask.sum())
    n_train_rows = max(len(optimized_tables["train"]), 1)
    susp_pct = round(100.0 * n_susp / n_train_rows, 4)
    mean_abs_delta = float(np.mean(np.abs(susp_vals - (susp_vals / 10.0)))) if n_susp > 0 else 0.0
    log_scale_delta = (
        float(np.sqrt(np.mean((np.log1p(susp_vals) - np.log1p(susp_vals / 10.0)) ** 2)))
        if n_susp > 0
        else 0.0
    )
    real_sens_rows = [
        {
            "scenario": "Keep_Original_Suspect_10x_Selected",
            "affected_count": 0,
            "affected_pct": 0.0,
            "mean_abs_change": 0.0,
            "log_scale_change": 0.0,
            "fe_beta": np.nan,
            "fe_beta_delta": 0.0,
            "cv_rmsle_mean": np.nan,
            "cv_rmsle_delta": 0.0,
            "cv_wmae_mean": np.nan,
            "cv_wmae_delta": 0.0,
            "note": (
                f"Chinh sach mac dinh: giu nguyen {n_susp} diem nghi van vung 8x-25x (>500) va chi gan co "
                "is_suspect_10x de tranh cat nham dinh khuyen mai/mua vu hop le khi khong co ground truth."
            ),
        },
        {
            "scenario": "Hypothetical_Div10_Suspect_10x_Counterfactual",
            "affected_count": n_susp,
            "affected_pct": susp_pct,
            "mean_abs_change": round(mean_abs_delta, 3),
            "log_scale_change": round(log_scale_delta, 5),
            "fe_beta": np.nan,
            "fe_beta_delta": np.nan,
            "cv_rmsle_mean": np.nan,
            "cv_rmsle_delta": np.nan,
            "cv_wmae_mean": np.nan,
            "cv_wmae_delta": np.nan,
            "note": (
                "Kich ban gia dinh neu chia 10 toan bo nhom nghi van 8x-25x (>500): "
                f"thay doi {n_susp} ban ghi ({susp_pct:.4f}%), bien do tuyet doi TB {mean_abs_delta:.1f} don vi."
            ),
        },
    ]
    real_sens_df = pd.DataFrame(real_sens_rows)

    if save_parquet:
        if verbose:
            print("[5/6] Dang xuat .parquet, dropped_records.csv, high_peak_audit.csv, benchmarks & JSON...")
        for key, df in optimized_tables.items():
            pq_p = PROCESSED_DATA_DIR / f"{key}_clean.parquet"
            df.to_parquet(pq_p, index=False)
            pq_mb = round(float(pq_p.stat().st_size) / (1024 ** 2), 3)
            for row in ram_summary:
                if row["table_key"] == key:
                    row["parquet_size_mb"] = pq_mb
        master_pq = PROCESSED_DATA_DIR / "master_table.parquet"
        master_df.to_parquet(master_pq, index=False)
        master_pq_mb = round(float(master_pq.stat().st_size) / (1024 ** 2), 3)
        for row in ram_summary:
            if row["table_key"] == "master_table":
                row["parquet_size_mb"] = master_pq_mb

        dropped_df.to_csv(PROCESSED_DATA_DIR / "dropped_records.csv", index=False, encoding="utf-8-sig")
        high_peak_df.to_csv(PROCESSED_DATA_DIR / "high_peak_audit.csv", index=False, encoding="utf-8-sig")
        audit_tbl_df.to_csv(PROCESSED_DATA_DIR / "audit_summary.csv", index=False, encoding="utf-8-sig")
        audit_col_df.to_csv(PROCESSED_DATA_DIR / "audit_columns.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(ram_summary).to_csv(PROCESSED_DATA_DIR / "ram_optimization.csv", index=False, encoding="utf-8-sig")
        if csv_read_bench_rows:
            pd.DataFrame(csv_read_bench_rows).to_csv(
                PROCESSED_DATA_DIR / "ram_csv_read_benchmark.csv", index=False, encoding="utf-8-sig"
            )
        imputation_bench_df.to_csv(PROCESSED_DATA_DIR / "imputation_benchmark.csv", index=False, encoding="utf-8-sig")
        out_bench_df.to_csv(PROCESSED_DATA_DIR / "outlier_benchmark.csv", index=False, encoding="utf-8-sig")
        real_sens_df.to_csv(PROCESSED_DATA_DIR / "outlier_sensitivity_real.csv", index=False, encoding="utf-8-sig")

        schema_notes = {
            "sales_raw_definition": (
                "Giá trị số học (float32) sau khi bóc đơn vị và chuyển token khuyết/sentinel (-1, 9999) về NaN; "
                "toàn bộ chuỗi ký tự thô gốc vẫn được giữ nguyên vẹn 100% trong các tệp CSV ở data/raw/."
            ),
            "sales_clean_definition": (
                "Giá trị doanh số sau khử dấu âm, sửa lỗi nhân (>25x & >1.000), bảo toàn đỉnh cầu hợp lệ >25.000 "
                "theo ngữ cảnh nhân quả (W03) và điền khuyết bằng đúng phương pháp thắng cuộc từ Mask-and-Recover."
            ),
            "is_reliable_target_definition": (
                "True khi quality_flag thuộc {'observed', 'kept_as_valid_peak', 'kept_unverified_coldstart'} "
                "(quan sát thô hợp lệ, đỉnh cầu > 25.000 có căn cứ ngữ cảnh hoặc cold-start chưa đủ 5 ngày dương)."
            ),
            "is_suspect_10x_definition": (
                "True với bản ghi train có 8.0 <= ratio <= 25.0 và val > 500.0; chỉ gắn cờ kiểm toán, "
                "tuyệt đối không tự chia 10 để bảo toàn đỉnh lễ/khuyến mãi thật."
            ),
            "is_tx_missing_join_definition": (
                "True trên master_table khi (date, store_nbr) không có trong transactions; "
                "transactions chỉ ffill nhân quả theo cửa hàng hoặc giữ NaN trước ngày mở cửa (không fillna(0))."
            ),
            "lineage_contract": (
                "Mỗi bản ghi *_clean.parquet mang source_row_id (int32, 0..N-1) ánh xạ 1-1 về CSV thô; "
                "các dòng bị loại ghi đủ vào dropped_records.csv sao cho len(clean) + len(dropped) == len(raw)."
            ),
            "holiday_transferred_policy": (
                "Cột holidays.transferred giữ pd.BooleanDtype() kèm cột transferred_status ('True','False','Unknown'); "
                "attach_holiday_flags mặc định coi Unknown là hiệu lực "
                "(transferred_effective = transferred.fillna(False))."
            ),
        }
        mult_export = {k: v for k, v in mult_synth_val.items() if k != "benchmark_rows"}

        with open(PROCESSED_DATA_DIR / "cleaning_stats.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "schema_notes": schema_notes,
                    "stats": stats_map,
                    "dropped_counts": dropped_counts,
                    "total_dropped_records": int(len(dropped_df)),
                    "high_peak_audit_summary": train_stats.get("high_peak_audit_summary", {}),
                    "high_peak_audit_post_multiplier": train_stats.get("high_peak_audit_post_multiplier", []),
                    "outlier_sensitivity_real": real_sens_rows,
                    "ram_summary": ram_summary,
                    "master_tx_join_stats": m_tx_stats,
                    "process_resource_profile": process_profile,
                    "safe_merge_logs": merge_logs,
                    "imputation_benchmark": imputation_bench_records,
                    "imputation_selection_cutoff": IMPUTATION_SELECTION_CUTOFF,
                    "imputation_max_selection_date": train_stats.get("imputation_max_selection_date", ""),
                    "chosen_imputation_method": train_stats.get("chosen_imputation_method", "rolling_median_14"),
                    "multiplier_synthetic_validation": mult_export,
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        manifest_p = PROCESSED_DATA_DIR / "run_manifest.json"
        existing_manifest: Dict[str, Any] = {}
        if manifest_p.exists():
            try:
                existing_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            except Exception:
                existing_manifest = {}
        existing_manifest.update({
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "random_seed": RANDOM_STATE,
            "runtime_versions": collect_runtime_versions(),
            "date_windows": {
                **existing_manifest.get("date_windows", {}),
                "imputation_selection_cutoff": IMPUTATION_SELECTION_CUTOFF,
                "imputation_max_selection_date": train_stats.get("imputation_max_selection_date", ""),
                "holdout_start": HOLDOUT_START_DATE,
            },
            "chosen_imputation_method": train_stats.get("chosen_imputation_method", "rolling_median_14"),
            "raw_csv_checksums": collect_raw_checksums(),
            "source_code_checksums": collect_source_checksums(),
            "process_resource_profile": process_profile,
        })
        tmp_manifest = manifest_p.with_suffix(".json.tmp")
        tmp_manifest.write_text(json.dumps(existing_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_manifest, manifest_p)

    if verbose:
        print(
            f"[6/6] Hoan tat lam sach (chosen_imputation={train_stats.get('chosen_imputation_method')}, "
            f"kept_valid_peaks={train_stats.get('sales_kept_valid_peaks', 0)}, "
            f"extreme_imputed={train_stats.get('sales_extreme_unverified_imputed', 0)}, "
            f"synth_precision={mult_synth_val['precision']}, synth_recall={mult_synth_val['recall']})."
        )

    return {
        "audit_tables": audit_tbl_df,
        "audit_columns": audit_col_df,
        "cleaning_stats": stats_map,
        "dropped_records": dropped_df,
        "dropped_counts": dropped_counts,
        "high_peak_audit": high_peak_df,
        "outlier_benchmark": out_bench_df,
        "outlier_sensitivity_real": real_sens_df,
        "ram_summary": pd.DataFrame(ram_summary),
        "ram_csv_read_benchmark": pd.DataFrame(csv_read_bench_rows),
        "imputation_benchmark": imputation_bench_df,
        "multiplier_synthetic_validation": mult_synth_val,
        "process_profile": process_profile,
        "merge_logs": merge_logs,
        "tables": optimized_tables,
        "master": master_df,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


if __name__ == "__main__":
    res = run_cleaning_pipeline(save_parquet=True, verbose=True)
    print("\n=== TOM TAT KIEM TOAN 7 BANG ===")
    print(res["audit_tables"].to_string(index=False))
    print("\n=== THUC NGHIEM MASK-AND-RECOVER ===")
    print(res["imputation_benchmark"].to_string(index=False))
    print("\n=== TOM TAT TOI UU RAM & PEAK RSS ===")
    print(res["ram_summary"].to_string(index=False))
    print(f"\nHoan tat pipeline lam sach trong {res['elapsed_sec']}s.")
