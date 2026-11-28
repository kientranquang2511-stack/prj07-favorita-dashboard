"""Xuất bộ 12 biểu đồ tĩnh chuẩn Storytelling with Data & Executive Dashboard 2x2 (300 DPI) vào reports/figures/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from .config import (
    EARTHQUAKE_DATE,
    FIGURES_DIR,
    PALETTE,
    PROCESSED_DATA_DIR,
    resolve_raw_file,
)
from .data_loader import load_raw_table, strip_unit_and_parse_numeric

# Thiết lập phong cách toàn cục chuẩn Storytelling with Data
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Segoe UI"],
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _add_subtitle_and_source(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    source_note: str,
) -> None:
    """Thêm tiêu đề định hướng thông điệp (takeaway), phụ đề và ghi chú nguồn."""
    fig.suptitle(title, x=0.04, y=0.985, ha="left", fontsize=13.0, fontweight="bold", color=PALETTE["dark"])
    fig.text(0.04, 0.918, subtitle, ha="left", fontsize=9.8, color=PALETTE["slate"])
    fig.text(0.04, 0.012, source_note, ha="left", fontsize=8.5, style="italic", color=PALETTE["slate"])


def plot_01_audit_missing(audit_df: pd.DataFrame, out_dir: Path) -> Path:
    """Biểu đồ 1: Khoảng mù NaN mặc định vs Tỷ lệ khuyết thực tế (9 token ẩn) trên 7 bảng."""
    df = audit_df.copy()
    df["total_cells"] = df["rows"] * df["cols"]
    df["default_pct"] = 100.0 * df["total_default_na"] / df["total_cells"]
    df["actual_pct"] = 100.0 * df["total_actual_missing"] / df["total_cells"]
    df = df.sort_values("actual_pct", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 5.4))
    y = np.arange(len(df))
    h = 0.36
    ax.barh(y - h / 2, df["default_pct"], height=h, color=PALETTE["slate"], alpha=0.65, label="NaN mặc định")
    ax.barh(y + h / 2, df["actual_pct"], height=h, color=PALETTE["coral"], label="Khuyết thực tế (9 token ẩn)")

    for idx, (_, r) in enumerate(df.iterrows()):
        ax.text(
            r["default_pct"] + 0.18, idx - h / 2, f"{r['default_pct']:.2f}%",
            va="center", fontsize=8.5, color=PALETTE["slate"],
        )
        ax.text(
            r["actual_pct"] + 0.18, idx + h / 2,
            f"{r['actual_pct']:.2f}% (+{r['hidden_missing_gap']:,} ô)",
            va="center", fontsize=8.5, fontweight="bold", color=PALETTE["coral"],
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df["table_key"].str.upper())
    ax.set_xlabel("Tỷ lệ ô dữ liệu bị khuyết trên tổng số ô của bảng (%)")
    ax.set_xlim(0, df["actual_pct"].max() * 1.35)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=False)
    _add_subtitle_and_source(
        fig,
        "NaN mặc định bỏ sót tới 29–37% dữ liệu khuyết thực tế do các token chuỗi ẩn",
        (
            "So sánh tỷ lệ ô khuyết phát hiện bởi trình đọc chuẩn vs bộ lọc 9 token ẩn "
            "('', '-', '?', 'null', 'chưa rõ', 'unknown'...)"
        ),
        "Nguồn: Kiểm toán trực tiếp 7 tệp CSV thô Corporación Favorita (Nhóm 23).",
    )
    plt.tight_layout(rect=[0.02, 0.04, 0.99, 0.86])
    out = out_dir / "fig01_data_audit_missing.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_02_pseudo_dups_and_ram(audit_df: pd.DataFrame, ram_df: pd.DataFrame, out_dir: Path) -> Path:
    """Biểu đồ 2: Giải phẫu Bẫy trùng lặp giả & Hiệu quả nén RAM sang Parquet."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.0))

    # Panel trái: Bẫy trùng lặp giả ở train & test
    train_row = audit_df.loc[audit_df["table_key"] == "train"].iloc[0]
    test_row = audit_df.loc[audit_df["table_key"] == "test"].iloc[0]
    cats = ["train (3.000.888 dòng)", "test (28.512 dòng)"]
    collisions = [train_row["key_collisions"], test_row["key_collisions"]]
    recovered = [train_row["rows"] - train_row["key_collisions"], test_row["rows"] - test_row["key_collisions"]]

    x = np.arange(len(cats))
    ax1.bar(x, recovered, color=PALETTE["navy"], width=0.5, label="Khóa tự nhiên hợp lệ ban đầu")
    ax1.bar(
        x, collisions, bottom=recovered, color=PALETTE["coral"], width=0.5,
        label="Va chạm giả (sẽ bị mất nếu drop_duplicates!)",
    )
    for i, (rec, col) in enumerate(zip(recovered, collisions)):
        tot = rec + col
        pct = 100.0 * col / tot
        ax1.text(
            i, tot + tot * 0.02, f"Va chạm giả:\n{col:,} ({pct:.1f}%)",
            ha="center", va="bottom", fontsize=9, fontweight="bold", color=PALETTE["coral"],
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_yscale("log")
    ax1.set_ylim(1e4, 1.5e7)
    ax1.set_ylabel("Số bản ghi (thang log)")
    ax1.set_title("Bẫy trùng lặp giả trước khi khôi phục lưới id", fontsize=11, pad=10)
    ax1.legend(loc="lower left", frameon=False, fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel phải: RAM thô vs RAM sau Downcasting (7 bảng CSV thô -> Parquet)
    raw_col = "ram_raw_df_mb" if "ram_raw_df_mb" in ram_df.columns else "ram_raw_mb"
    clean_col = "ram_clean_df_mb" if "ram_clean_df_mb" in ram_df.columns else "ram_clean_after_opt_mb"
    pct_col = "df_ram_saved_pct" if "df_ram_saved_pct" in ram_df.columns else "reduction_vs_raw_pct"
    r_sub = ram_df[
        (~ram_df["table_key"].astype(str).isin({"master_table"}))
        & (~ram_df["table_key"].astype(str).str.startswith("stage_"))
        & (ram_df[raw_col].fillna(0.0) >= 0.05)
    ].sort_values(raw_col, ascending=True)
    y = np.arange(len(r_sub))
    h = 0.35
    ax2.barh(
        y + h / 2, r_sub[raw_col], height=h, color=PALETTE["slate"], alpha=0.65,
        label="CSV thô trong RAM (MB)",
    )
    ax2.barh(
        y - h / 2, r_sub[clean_col], height=h, color=PALETTE["teal"],
        label="Sau Downcasting & Category (MB)",
    )
    for idx, (_, r) in enumerate(r_sub.iterrows()):
        ax2.text(
            r[raw_col] + 15, idx + h / 2, f"{r[raw_col]:.1f} MB",
            va="center", fontsize=8.5, color=PALETTE["slate"],
        )
        ax2.text(
            r[clean_col] + 15, idx - h / 2,
            f"{r[clean_col]:.1f} MB (-{r[pct_col]:.1f}%)",
            va="center", fontsize=8.5, fontweight="bold", color=PALETTE["teal"],
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels(r_sub["table_key"].str.upper())
    ax2.set_xlim(0, r_sub[raw_col].max() * 1.32)
    ax2.set_xlabel("Dung lượng bộ nhớ (MB)")
    ax2.set_title("Hiệu quả tối ưu RAM nhờ Downcasting kiểu dữ liệu", fontsize=11, pad=10)
    ax2.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)

    tr_pct_rows = ram_df.loc[ram_df["table_key"] == "train", pct_col]
    train_saved_pct = float(tr_pct_rows.iloc[0]) if not tr_pct_rows.empty else 0.0
    _add_subtitle_and_source(
        fig,
        f"Khôi phục lưới id bảo toàn 100% chuỗi và Downcasting tiết kiệm {train_saved_pct:.1f}% RAM cho bảng train",
        (
            "Đối chiếu số dòng va chạm khóa tự nhiên (date, store_nbr, family) "
            "và mức giảm bộ nhớ DataFrame trước/sau tối ưu"
        ),
        "Nguồn: Pipeline src/cleaner.py & src/data_loader.py (Nhóm 23).",
    )
    plt.tight_layout(rect=[0.02, 0.04, 0.99, 0.86])
    out = out_dir / "fig02_pseudo_duplicates_recovery.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_03_before_after_cleaning(oil_clean: pd.DataFrame, out_dir: Path) -> Path:
    """Biểu đồ 3: Phân phối Trước vs Sau làm sạch ngoại lai 10x–1000x & Sentinel trên oil và train sales."""
    raw_oil = load_raw_table("oil")

    raw_train = pd.read_csv(
        resolve_raw_file("train"),
        usecols=["sales"],
        dtype=str,
        keep_default_na=False,
        nrows=250_000,
    )
    sales_raw_sample = strip_unit_and_parse_numeric(raw_train["sales"]).dropna()
    train_clean_sample = pd.read_parquet(
        PROCESSED_DATA_DIR / "train_clean.parquet", columns=["sales"]
    ).iloc[:250_000]["sales"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.9))

    # Panel 1: Giá dầu thô WTI trước & sau làm sạch
    bdate = pd.bdate_range("2013-01-01", "2017-08-31")
    raw_series = strip_unit_and_parse_numeric(raw_oil["dcoilwtico"]).to_numpy()
    anom_mask = (~np.isnan(raw_series)) & ((raw_series > 200) | (raw_series < 0))

    ax1.plot(
        oil_clean["date"], oil_clean["dcoilwtico"],
        color=PALETTE["teal"], linewidth=1.4, label="Giá dầu WTI sạch (.ffill())",
    )
    ax1.scatter(
        bdate[anom_mask], np.clip(raw_series[anom_mask], -120, 150),
        color=PALETTE["coral"], s=18, zorder=5,
        label=f"Điểm lỗi bị ghim/dị tật ({int(anom_mask.sum())} điểm)",
    )
    ax1.set_title("Giá dầu WTI: Khử âm, Sentinel & lỗi nhân 10x–1000x", fontsize=11)
    ax1.set_ylabel("Giá dầu WTI (USD/thùng)")
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel 2: Phân phối log10(|sales|+1) trước vs sau lọc (250k dòng đầu)
    raw_log = np.log10(np.clip(sales_raw_sample.to_numpy(), 0, None) + 1.0)
    clean_log = np.log10(np.clip(train_clean_sample.to_numpy(), 0, None) + 1.0)
    bins = np.linspace(0, 7.2, 45)
    ax2.hist(
        raw_log, bins=bins, alpha=0.5, color=PALETTE["coral"], density=True,
        label="Thô (dính Sentinel 9999 & 100x–1000x)",
    )
    ax2.hist(
        clean_log, bins=bins, alpha=0.6, color=PALETTE["navy"], density=True,
        label="Sau làm sạch (hồi quy về phân phối thật)",
    )
    if len(clean_log) > 10 and np.std(clean_log) > 1e-6:
        kde_x = np.linspace(0.0, 7.2, 300)
        kde_y = stats.gaussian_kde(clean_log)(kde_x)
        ax2.plot(
            kde_x, kde_y, color=PALETTE["teal"], linewidth=2.0,
            label="Đường mật độ KDE (lệch phải & zero-inflation)",
        )
    ax2.axvline(np.log10(10000), color=PALETTE["coral"], linestyle="--", linewidth=1.2)
    ax2.text(
        np.log10(10000) + 0.12, ax2.get_ylim()[1] * 0.45,
        "Đuôi Sentinel 9999\n& lỗi 100x–1000x",
        color=PALETTE["coral"], fontsize=8.5, fontweight="bold",
    )
    ax2.set_title("Phân phối doanh số log10(sales + 1) Trước vs Sau lọc", fontsize=11)
    ax2.set_xlabel("log10(sales + 1)")
    ax2.set_ylabel("Mật độ phân phối")
    ax2.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    _add_subtitle_and_source(
        fig,
        "Làm sạch đa tầng xử lý đột biến >25x, giá trị âm và Sentinel 9999 (bảo toàn đỉnh hợp lệ)",
        "Minh họa đối chiếu trên chuỗi giá dầu WTI (toàn bộ 1.218 ngày làm việc) và phân phối doanh số train",
        "Nguồn: So sánh dữ liệu thô với oil_clean.parquet & train_clean.parquet (Nhóm 23).",
    )
    plt.tight_layout(rect=[0.02, 0.04, 0.99, 0.86])
    out = out_dir / "fig03_outlier_cleaning_before_after.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_04_bq01_trend_stl(daily_df: pd.DataFrame, stl_df: pd.DataFrame, out_dir: Path) -> Path:
    """Biểu đồ 4: Chuỗi thời gian doanh số 2013–2017 & Thành phần xu hướng STL."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})

    dates = pd.to_datetime(daily_df["date"])
    sales_k = daily_df["total_sales"] / 1_000.0
    trend_k = stl_df["trend"] / 1_000.0

    ax1.plot(
        dates, sales_k, color=PALETTE["slate"], alpha=0.45, linewidth=0.9,
        label="Doanh số hàng ngày (nghìn USD/đơn vị)",
    )
    ax1.plot(dates, trend_k, color=PALETTE["navy"], linewidth=2.2, label="Thành phần Xu hướng STL (Trend)")

    # Chú thích đỉnh tháng 12 và cú sốc động đất
    eq_dt = pd.Timestamp(EARTHQUAKE_DATE)
    eq_val = float(sales_k.loc[dates == eq_dt].iloc[0]) if (dates == eq_dt).any() else 0.0
    ax1.axvline(eq_dt, color=PALETTE["coral"], linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.annotate(
        "Động đất Manabí\n(16/04/2016)",
        xy=(eq_dt, max(sales_k.max() * 0.72, eq_val)),
        xytext=(eq_dt - pd.Timedelta(days=170), sales_k.max() * 0.84),
        arrowprops=dict(arrowstyle="->", color=PALETTE["coral"], lw=1.2),
        fontsize=9,
        fontweight="bold",
        color=PALETTE["coral"],
    )
    for yr in [2013, 2014, 2015, 2016]:
        dec_sub = daily_df[(dates.dt.year == yr) & (dates.dt.month == 12)]
        if len(dec_sub) > 0:
            pk = dec_sub.sort_values("total_sales", ascending=False).iloc[0]
            ax1.scatter(pk["date"], pk["total_sales"] / 1000.0, color=PALETTE["amber"], s=32, zorder=6)
    ax1.scatter([], [], color=PALETTE["amber"], s=32, label="Đỉnh mùa vụ Giáng sinh (Tháng 12)")

    ax1.set_ylabel("Tổng doanh số ngày (nghìn)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}k"))
    ax1.legend(loc="upper left", frameon=False, ncol=3, fontsize=9)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel 2: Thành phần mùa vụ tuần (zoom 60 ngày cuối hoặc biên độ tuần)
    seas_k = stl_df["seasonal"] / 1_000.0
    ax2.plot(dates, seas_k, color=PALETTE["teal"], linewidth=0.8, alpha=0.85)
    ax2.axhline(0, color="#999999", linewidth=0.7)
    ax2.set_ylabel("Mùa vụ tuần STL")
    ax2.set_xlabel("Thời gian (2013 – 08/2017)")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    _add_subtitle_and_source(
        fig,
        "Doanh số toàn chuỗi tăng trưởng dài hạn rõ rệt kèm xung nhịp mùa vụ cuối năm & chu kỳ 7 ngày",
        "Phân rã STL (period=7, robust=True) trên 1.684 ngày lịch sử (01/01/2013 – 15/08/2017)",
        "Nguồn: Tổng hợp từ train_clean.parquet & src/eda_stats.py (Nhóm 23).",
    )
    plt.tight_layout(rect=[0.02, 0.04, 0.99, 0.86])
    out = out_dir / "fig04_bq01_sales_trend_stl.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_05_bq01_payday_and_dow(
    daily_df: pd.DataFrame,
    dow_df: pd.DataFrame,
    month_df: pd.DataFrame,
    metrics: Dict[str, float],
    out_dir: Path,
) -> Path:
    """Biểu đồ 5: Hiệu ứng Payday, Biến động theo Thứ trong tuần và Tháng 12 (BQ-01)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.7))

    # Panel 1: Thứ trong tuần
    colors_dow = [PALETTE["navy"] if d in (5, 6) else PALETTE["slate"] for d in dow_df["dayofweek"]]
    bars = ax1.bar(dow_df["day_name"], dow_df["mean"] / 1000.0, color=colors_dow, width=0.62)
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 10, f"{h:,.0f}k", ha="center", va="bottom", fontsize=8)
    ax1.set_title("Doanh số TB theo Thứ trong tuần", fontsize=10.5)
    ax1.set_ylabel("Doanh số TB/ngày (nghìn)")
    ax1.tick_params(axis="x", rotation=30)
    ax1.set_ylim(0, (dow_df["mean"].max() / 1000.0) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel 2: Hiệu ứng Payday (Ngày 15 & Cuối tháng vs Ngày thường)
    labels = ["Ngày thường", "Ngày lĩnh lương\n(15 & Cuối tháng)"]
    vals = [metrics["non_payday_mean"] / 1000.0, metrics["payday_mean"] / 1000.0]
    c_pay = [PALETTE["slate"], PALETTE["teal"]]
    b2 = ax2.bar(labels, vals, color=c_pay, width=0.52)
    for b in b2:
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2, h + 8, f"{h:,.1f}k",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )
    uplift = metrics["payday_uplift_mean_pct"]
    pval = metrics["payday_p_value"]
    hac_p = metrics.get("payday_ols_hac_p_value", pval)
    ax2.set_title(f"Payday (+{uplift:.2f}% | MW p={pval:.3f}, HAC p={hac_p:.3f})", fontsize=10.0)
    ax2.set_ylim(0, max(vals) * 1.2)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel 3: Doanh số TB theo tháng trong năm
    c_m = [PALETTE["amber"] if m == 12 else PALETTE["navy"] for m in month_df["month"]]
    ax3.bar(month_df["month"].astype(str), month_df["mean"] / 1000.0, color=c_m, width=0.65)
    dec_val = float(month_df.loc[month_df["month"] == 12, "mean"].iloc[0]) / 1000.0
    ax3.text(
        11, dec_val + 10, f"{dec_val:,.0f}k\n(+{metrics['december_uplift_pct']:.1f}%)",
        ha="center", va="bottom", fontsize=8, fontweight="bold", color=PALETTE["amber"],
    )
    ax3.set_title("Mùa vụ theo Tháng (Đỉnh Tháng 12)", fontsize=10.5)
    ax3.set_xlabel("Tháng")
    ax3.set_ylim(0, dec_val * 1.22)
    ax3.grid(axis="y", linestyle="--", alpha=0.3)

    _add_subtitle_and_source(
        fig,
        "Cuối tuần (T7–CN) & Tháng 12 tạo đỉnh nhu cầu rõ rệt; Payday không đạt ý nghĩa thống kê (p=0,628)",
        (
            f"Kiểm định Kruskal-Wallis (H={metrics['dow_kruskal_h']:.1f}, p<0,001), "
            "Mann-Whitney U và OLS Newey-West HAC cho Payday"
        ),
        "Nguồn: Tính toán từ eda_daily_sales.parquet (Nhóm 23).",
    )
    plt.tight_layout(rect=[0.02, 0.04, 0.99, 0.86])
    out = out_dir / "fig05_bq01_payday_dayofweek.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_06_bq02_promo_elasticity(
    fam_df: pd.DataFrame,
    type_fam_df: pd.DataFrame,
    out_dir: Path,
) -> Path:
    """Biểu đồ 6: Độ nhạy Khuyến mãi (Spearman rho & Co giãn Log-Log) theo Ngành hàng & Loại siêu thị."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel 1: Top 15 ngành hàng nhạy khuyến mãi nhất theo Log-Log Elasticity
    top_f = fam_df.sort_values("log_elasticity", ascending=True).tail(15)
    colors = [PALETTE["teal"] if e >= 0.45 else PALETTE["navy"] for e in top_f["log_elasticity"]]
    ax1.barh(top_f["family"], top_f["log_elasticity"], color=colors, height=0.65)
    for idx, (_, r) in enumerate(top_f.iterrows()):
        ax1.text(
            r["log_elasticity"] + 0.01, idx,
            f"β={r['log_elasticity']:.2f} (ρ={r['spearman_rho']:.2f})",
            va="center", fontsize=8,
        )
    ax1.set_xlim(0, top_f["log_elasticity"].max() * 1.32)
    ax1.set_xlabel("Độ co giãn Log-Log (β)")
    ax1.set_title("Top 15 Ngành hàng nhạy Khuyến mãi nhất", fontsize=11)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)

    # Panel 2: Heatmap Spearman rho theo Type (A-E) x Top 12 ngành hàng doanh số cao
    top12_fams = fam_df.sort_values("total_sales", ascending=False).head(12)["family"].tolist()
    piv = (
        type_fam_df[type_fam_df["family"].isin(top12_fams)]
        .pivot(index="family", columns="type", values="spearman_rho")
        .reindex(top12_fams)
    )
    im = ax2.imshow(piv.to_numpy(), cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(0.75, float(piv.max().max())))
    ax2.set_xticks(np.arange(len(piv.columns)))
    ax2.set_xticklabels([f"Type {c}" for c in piv.columns])
    ax2.set_yticks(np.arange(len(piv.index)))
    ax2.set_yticklabels(piv.index, fontsize=8.5)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.iloc[i, j]
            txt_c = "#FFFFFF" if val >= 0.42 else "#111827"
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=txt_c)
    ax2.set_title("Ma trận Tương quan Spearman (Type A–E × Top 12 Ngành)", fontsize=11)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.035, pad=0.03)
    cbar.set_label("Spearman ρ", fontsize=9)

    _add_subtitle_and_source(
        fig,
        "Độ nhạy khuyến mãi phân hóa sâu sắc theo từng ngành hàng và mô hình siêu thị Type A–E",
        "Ước lượng độ co giãn log(sales+1) ~ β·log(onpromotion+1) và tương quan hạng Spearman trên 3 triệu dòng",
        "Nguồn: eda_promo_family.csv & eda_promo_type_family.csv (Nhóm 23).",
    )
    plt.tight_layout(rect=[0.02, 0.04, 0.99, 0.86])
    out = out_dir / "fig06_bq02_promo_elasticity.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_07_bq03_oil_spurious(oil_daily_df: pd.DataFrame, metrics: Dict[str, float], out_dir: Path) -> Path:
    """Biểu đồ 7: Giá dầu WTI vs Doanh số — Chứng minh Tương quan giả mạo (Level) vs Sai phân dừng."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))

    # Panel 1: Dữ liệu gốc (Level) tạo tương quan âm giả mạo mạnh
    x_lvl = oil_daily_df["dcoilwtico"]
    y_lvl = oil_daily_df["total_sales"] / 1000.0
    ax1.scatter(x_lvl, y_lvl, alpha=0.35, s=14, color=PALETTE["coral"])
    z1 = np.polyfit(x_lvl, y_lvl, 1)
    xs = np.linspace(x_lvl.min(), x_lvl.max(), 100)
    ax1.plot(xs, np.polyval(z1, xs), color=PALETTE["dark"], linewidth=2.0, linestyle="--")
    ax1.set_xlabel("Giá dầu WTI gốc (USD/thùng)")
    ax1.set_ylabel("Tổng doanh số ngày (nghìn)")
    ax1.set_title(
        f"Mức gốc (Non-stationary): Spearman ρ = {metrics['oil_level_spearman']:.3f}",
        fontsize=11,
        color=PALETTE["coral"],
    )
    ax1.text(
        0.04, 0.90,
        f"ADF Oil p = {metrics['adf_oil_level_p']:.3f} (Không dừng)\nDo xu hướng trái chiều 2014–2016",
        transform=ax1.transAxes,
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor=PALETTE["coral"], alpha=0.9),
    )
    ax1.grid(True, linestyle="--", alpha=0.25)

    # Panel 2: Sai phân % thay đổi (pct_change) khử xu hướng giả mạo
    x_diff = oil_daily_df["oil_pct"] * 100.0
    y_diff = oil_daily_df["sales_pct"] * 100.0
    # Lọc nhẹ nhiễu hiển thị 99% trọng tâm để scatter rõ ràng
    mask_vis = (x_diff.between(-12, 12)) & (y_diff.between(-60, 80))
    ax2.scatter(x_diff[mask_vis], y_diff[mask_vis], alpha=0.35, s=14, color=PALETTE["teal"])
    z2 = np.polyfit(x_diff, y_diff, 1)
    xs2 = np.linspace(-10, 10, 100)
    ax2.plot(xs2, np.polyval(z2, xs2), color=PALETTE["navy"], linewidth=2.0)
    ax2.set_xlabel("Biến động giá dầu hàng ngày pct_change() (%)")
    ax2.set_ylabel("Biến động doanh số hàng ngày pct_change() (%)")
    ax2.set_title(
        f"Chuỗi sai phân dừng: Spearman ρ = {metrics['oil_diff_spearman']:.3f}",
        fontsize=11,
        color=PALETTE["teal"],
    )
    ax2.text(
        0.04, 0.90,
        "ADF Oil diff p < 0.001 (Dừng)\nTriệt tiêu bẫy Spurious Correlation",
        transform=ax2.transAxes,
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor=PALETTE["teal"], alpha=0.9),
    )
    ax2.grid(True, linestyle="--", alpha=0.25)

    _add_subtitle_and_source(
        fig,
        "Tương quan âm mạnh giữa giá dầu WTI và doanh số ở mức gốc là Tương quan giả mạo (Spurious)",
        "Kiểm định ADF và phép biến đổi sai phân pct_change() chứng minh giá dầu ngắn hạn không gây biến động tức thời",
        "Nguồn: Phân tích kinh tế lượng từ oil_clean.parquet & eda_daily_sales.parquet (Nhóm 23).",
    )
    plt.tight_layout(rect=[0.02, 0.04, 0.99, 0.86])
    out = out_dir / "fig07_bq03_oil_spurious_vs_diff.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_08_bq03_earthquake_holidays(
    eq_daily: pd.DataFrame,
    eq_fam: pd.DataFrame,
    hol_df: pd.DataFrame,
    metrics: Dict[str, float],
    out_dir: Path,
) -> Path:
    """Biểu đồ 8: Event Study Động đất Manabí (16/04/2016) & Tác động Ngày lễ đa tầng."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1.2, 1.0]})

    eq_dt = pd.Timestamp(EARTHQUAKE_DATE)
    d_vals = pd.to_datetime(eq_daily["date"])
    s_vals = eq_daily["total_sales"] / 1000.0
    pre_m = metrics["eq_pre_30d_mean"] / 1000.0

    ax1.plot(
        d_vals, s_vals, color=PALETTE["navy"], linewidth=1.8, marker="o",
        markersize=3.2, label="Doanh số hàng ngày",
    )
    ax1.axhline(
        pre_m, color=PALETTE["slate"], linestyle="--", linewidth=1.2,
        label=f"TB nền 30 ngày trước ({pre_m:,.0f}k)",
    )
    ax1.axvline(eq_dt, color=PALETTE["coral"], linestyle="-", linewidth=1.8, label="Ngày động đất 16/04/2016")
    ax1.axvspan(
        eq_dt, eq_dt + pd.Timedelta(days=6), color=PALETTE["coral"], alpha=0.12,
        label=f"Tuần sốc (+{metrics['eq_post_w1_uplift_pct']:.1f}%)",
    )
    pk_dt = pd.Timestamp(metrics["eq_peak_date"])
    pk_v = metrics["eq_peak_sales"] / 1000.0
    ax1.annotate(
        f"Đỉnh cứu trợ {pk_dt.strftime('%d/%m')}\n{pk_v:,.0f}k (+{metrics['eq_peak_uplift_pct']:.1f}%)",
        xy=(pk_dt, pk_v),
        xytext=(pk_dt + pd.Timedelta(days=1.5), pk_v + 115),
        arrowprops=dict(arrowstyle="->", color=PALETTE["coral"], lw=1.3),
        fontsize=8.8,
        fontweight="bold",
        color=PALETTE["coral"],
    )
    ax1.set_title("Event Study: Cú sốc Động đất Manabí 16/04/2016", fontsize=11)
    ax1.set_ylabel("Tổng doanh số toàn hệ thống (nghìn)")
    ax1.set_ylim(500, 1620)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Panel 2: Top 8 ngành hàng bùng nổ nhất tuần đầu sau động đất vs nền 30 ngày trước
    top_eq = eq_fam.dropna(subset=["shock_uplift_pct"]).sort_values("shock_uplift_pct", ascending=True).tail(10)
    c_eq = [PALETTE["coral"] if v >= 50 else PALETTE["teal"] for v in top_eq["shock_uplift_pct"]]
    ax2.barh(top_eq["family"], top_eq["shock_uplift_pct"], color=c_eq, height=0.62)
    for idx, (_, r) in enumerate(top_eq.iterrows()):
        ax2.text(
            r["shock_uplift_pct"] + 2.0, idx, f"+{r['shock_uplift_pct']:.1f}%",
            va="center", fontsize=8.5, fontweight="bold",
        )
    ax2.set_xlim(0, top_eq["shock_uplift_pct"].max() * 1.22)
    ax2.set_xlabel("Mức tăng doanh số tuần sau động đất (%)")
    ax2.set_title("Top 10 Ngành hàng nhu yếu phẩm tăng đột biến", fontsize=11)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)

    _add_subtitle_and_source(
        fig,
        (
            f"Động đất Manabí kích hoạt nhu cầu tích trữ nhu yếu phẩm "
            f"tăng vọt tới +{metrics['eq_peak_uplift_pct']:.1f}% tại đỉnh"
        ),
        "So sánh 30 ngày trước động đất (nền) với cửa sổ tuần sốc (16–22/04/2016) và phân rã theo ngành hàng",
        "Nguồn: Dữ liệu thực chứng master_table.parquet & eda_earthquake_family.csv (Nhóm 23).",
    )
    plt.tight_layout(rect=[0.02, 0.04, 0.99, 0.86])
    out = out_dir / "fig08_bq03_earthquake_holidays.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_09_bq04_model_comparison(comp_df: pd.DataFrame, out_dir: Path) -> Path:
    """Biểu đồ 9: So sánh hiệu năng 6 mô hình ML theo CV/Holdout RMSLE, WMAE & R^2 trên nhãn thực."""
    df = comp_df.sort_values("CV_RMSLE_mean", ascending=False).reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.1))

    best_model = df.iloc[-1]["model"]
    colors = [
        PALETTE["teal"] if m == best_model else (PALETTE["slate"] if "Naive" in m else PALETTE["navy"])
        for m in df["model"]
    ]
    ax1.barh(df["model"], df["Holdout_RMSLE"], color=colors, height=0.58)
    for idx, (_, r) in enumerate(df.iterrows()):
        ax1.text(
            r["Holdout_RMSLE"] + 0.006, idx,
            f"Hold: {r['Holdout_RMSLE']:.4f} (CV: {r['CV_RMSLE_mean']:.4f})",
            va="center", fontsize=8.3,
            fontweight="bold" if r["model"] == best_model else "normal",
        )
    ax1.set_xlim(0, df["Holdout_RMSLE"].max() * 1.38)
    ax1.set_xlabel("Holdout RMSLE trên nhãn thực tin cậy (Càng thấp càng tốt)")
    ax1.set_title("Xếp hạng Sai số Logarit (RMSLE)", fontsize=11)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)

    # Panel 2: Hệ số xác định R^2 và WMAE
    ax2.barh(df["model"], df["Holdout_R2"], color=colors, height=0.58)
    for idx, (_, r) in enumerate(df.iterrows()):
        wmae_val = r["Holdout_WMAE"] if "Holdout_WMAE" in r else r["Holdout_MAE"]
        ax2.text(
            max(0.0, r["Holdout_R2"]) + 0.015, idx,
            f"R²={r['Holdout_R2']:.4f} | WMAE={wmae_val:.1f}",
            va="center", fontsize=8.3,
        )
    ax2.set_yticklabels([])
    ax2.set_xlim(min(0.0, float(df["Holdout_R2"].min()) - 0.05), 1.36)
    ax2.set_xlabel("Hệ số giải thích R² trên Holdout 16 ngày")
    ax2.set_title("Độ phù hợp R² và Sai số trọng số ngày lễ WMAE", fontsize=11)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)

    cov = df.iloc[-1].get("Holdout_coverage_pct", 100.0)
    _add_subtitle_and_source(
        fig,
        f"{best_model} dẫn đầu theo Rolling-Origin CV 16 ngày và giữ vững vị trí trên Holdout (độ phủ {cov:.1f}%)",
        (
            "Đánh giá đồng bộ qua 3-fold CV chân trời 16 ngày (inner_val early stopping) "
            "& Holdout 16 ngày trên nhãn thực không impute"
        ),
        "Nguồn: Kết quả huấn luyện thực nghiệm từ src/models.py (Nhóm 23).",
    )
    plt.tight_layout(rect=[0.02, 0.04, 0.99, 0.86])
    out = out_dir / "fig09_bq04_model_comparison_cv.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_10_bq04_fi_and_forecast(
    fi_df: pd.DataFrame,
    val_pred: pd.DataFrame,
    test_pred: pd.DataFrame,
    out_dir: Path,
) -> Path:
    """Biểu đồ 10: Top 15 Đặc trưng (Permutation Out-of-sample Holdout) & Dự báo 16d Holdout/Test."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.4), gridspec_kw={"width_ratios": [1.0, 1.25]})

    mdl_fi = str(fi_df["model_name"].iloc[0]) if "model_name" in fi_df.columns else "LightGBM"
    if "perm_share_pos_pct" in fi_df.columns:
        score_col = "perm_share_pos_pct"
    elif "perm_importance_pct" in fi_df.columns:
        score_col = "perm_importance_pct"
    else:
        score_col = "importance_gain_pct"
    top15 = fi_df.head(15).sort_values(score_col, ascending=True)
    max_score = float(top15[score_col].max()) if len(top15) > 0 else 0.0

    c_fi = [PALETTE["teal"] if i >= len(top15) - 3 else PALETTE["navy"] for i in range(len(top15))]
    ax1.barh(top15["feature"], top15[score_col], color=c_fi, height=0.65)
    for idx, (_, r) in enumerate(top15.iterrows()):
        val = float(r[score_col])
        if "perm_delta_rmsle" in r and max_score > 0.0:
            lbl = f"{val:.1f}% (Δ={float(r['perm_delta_rmsle']):.4f})"
        else:
            lbl = f"{val:.1f}%"
        ax1.text(val + max(max_score * 0.015, 0.05), idx, lbl, va="center", fontsize=7.6)

    ax1.set_xlim(0, max(max_score * 1.32, 1.0))
    if score_col in ("perm_share_pos_pct", "perm_importance_pct") and max_score > 0.0:
        ax1.set_xlabel("Tỷ trọng permutation importance dương (%)")
        ax1.set_title(f"Top 15 Đặc trưng Out-of-sample ({mdl_fi})", fontsize=10.8)
    else:
        ax1.set_xlabel("Đóng góp Tầm quan trọng (%)")
        ax1.set_title(f"Top 15 Đặc trưng ({mdl_fi})", fontsize=10.8)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)

    # Panel 2: Tổng doanh số theo ngày trên Holdout (doanh số sau làm sạch vs dự báo) nối tiếp 16 ngày Test
    val_daily = val_pred.groupby("date", observed=True)[["sales", "pred_best", "pred_baseline"]].sum().reset_index()
    test_daily = test_pred.groupby("date", observed=True)["sales"].sum().reset_index()

    ax2.plot(
        pd.to_datetime(val_daily["date"]),
        val_daily["sales"] / 1000.0,
        color=PALETTE["dark"],
        linewidth=2.2,
        marker="o",
        markersize=4,
        label="Doanh số sau làm sạch (Holdout 31/07–15/08)",
    )
    ax2.plot(
        pd.to_datetime(val_daily["date"]),
        val_daily["pred_best"] / 1000.0,
        color=PALETTE["teal"],
        linewidth=2.0,
        linestyle="--",
        marker="s",
        markersize=3.5,
        label=f"Dự báo {val_pred['best_model_name'].iloc[0]}",
    )
    ax2.plot(
        pd.to_datetime(val_daily["date"]),
        val_daily["pred_baseline"] / 1000.0,
        color=PALETTE["slate"],
        linewidth=1.3,
        linestyle=":",
        label="Baseline Seasonal Naive",
    )
    ax2.plot(
        pd.to_datetime(test_daily["date"]),
        test_daily["sales"] / 1000.0,
        color=PALETTE["coral"],
        linewidth=2.2,
        marker="^",
        markersize=4,
        label="Dự báo 16 ngày Test (16–31/08/2017)",
    )

    split_dt = pd.to_datetime(val_daily["date"]).max() + pd.Timedelta(hours=12)
    ax2.axvline(split_dt, color="#888888", linestyle="-.", linewidth=1.0)
    ax2.set_ylim(510, 1180)
    ax2.set_title("Khớp Doanh số sau làm sạch Holdout & Dự báo 16 ngày Test", fontsize=10.8)
    ax2.set_ylabel("Tổng doanh số toàn hệ thống (nghìn)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax2.tick_params(axis="x", rotation=25)
    ax2.legend(loc="lower left", ncol=2, frameon=False, fontsize=7.4)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    _add_subtitle_and_source(
        fig,
        "Đặc trưng trễ không rò rỉ (lag 16–35) & Target Encoding dẫn dắt độ chính xác dự báo 16 ngày",
        (
            "Tỷ trọng chuẩn hóa trong tổng phần tăng ΔRMSLE dương khi xáo trộn biến "
            "trên Holdout (eval_model) & khớp Holdout/Test"
        ),
        "Nguồn: feature_importance.csv, validation_predictions.parquet & predictions_test_full.parquet (Nhóm 23).",
    )
    plt.tight_layout(rect=[0.02, 0.04, 0.99, 0.86])
    out = out_dir / "fig10_bq04_feature_importance_forecast.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_11_bq04_ablation(ablation_df: pd.DataFrame, out_dir: Path) -> Path:
    """Biểu đồ 11 (X01): Ablation Study đo mức suy giảm CV RMSLE & CV WMAE khi bỏ từng nhóm ngoại sinh."""
    df = ablation_df.copy()
    sub = df[df["variant"] != "Full Model"].sort_values("delta_RMSLE", ascending=True).reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))

    c_r = [PALETTE["coral"] if v > 0 else PALETTE["teal"] for v in sub["delta_RMSLE"]]
    ax1.barh(sub["variant"], sub["delta_RMSLE"], color=c_r, height=0.55)
    ax1.axvline(0.0, color=PALETTE["dark"], linewidth=1.0, linestyle="--")
    for idx, (_, r) in enumerate(sub.iterrows()):
        v = float(r["delta_RMSLE"])
        pad = 0.0005 if v >= 0 else -0.0005
        ha = "left" if v >= 0 else "right"
        ax1.text(
            v + pad, idx, f"{v:+.5f} (CV={r['CV_RMSLE']:.5f})",
            va="center", ha=ha, fontsize=8.3, fontweight="bold",
        )
    x_min = min(0.0, float(sub["delta_RMSLE"].min())) - 0.004
    x_max = max(0.002, float(sub["delta_RMSLE"].max())) * 1.55
    ax1.set_xlim(x_min, x_max)
    ax1.set_xlabel("Thay đổi CV RMSLE so với Full Model (Δ > 0 = Bỏ nhóm gây hại)")
    ax1.set_title("Đóng góp từng nhóm đặc trưng lên CV RMSLE", fontsize=11)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)

    c_w = [PALETTE["amber"] if v > 0 else PALETTE["teal"] for v in sub["delta_WMAE"]]
    ax2.barh(sub["variant"], sub["delta_WMAE"], color=c_w, height=0.55)
    ax2.axvline(0.0, color=PALETTE["dark"], linewidth=1.0, linestyle="--")
    for idx, (_, r) in enumerate(sub.iterrows()):
        v = float(r["delta_WMAE"])
        pad = 0.08 if v >= 0 else -0.08
        ha = "left" if v >= 0 else "right"
        ax2.text(v + pad, idx, f"{v:+.3f} (WMAE={r['CV_WMAE']:.2f})", va="center", ha=ha, fontsize=8.3)
    ax2.set_yticklabels([])
    w_min = min(0.0, float(sub["delta_WMAE"].min())) - 0.5
    w_max = max(0.5, float(sub["delta_WMAE"].max())) * 1.55
    ax2.set_xlim(w_min, w_max)
    ax2.set_xlabel("Thay đổi CV WMAE so với Full Model (đơn vị)")
    ax2.set_title("Đóng góp từng nhóm đặc trưng lên CV WMAE", fontsize=11)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)

    full_r = float(df.loc[df["variant"] == "Full Model", "CV_RMSLE"].iloc[0])
    full_w = float(df.loc[df["variant"] == "Full Model", "CV_WMAE"].iloc[0])
    _add_subtitle_and_source(
        fig,
        "Khuyến mãi là nhóm ngoại sinh tạo cải thiện lớn nhất; dầu & lịch mang lại hiệu chỉnh tinh tế",
        f"So sánh cùng 3-Fold CV 16 ngày LightGBM (Full 50 biến: CV RMSLE={full_r:.5f}, WMAE={full_w:.3f})",
        "Nguồn: Thực nghiệm Ablation Study từ data/processed/ablation_study.csv (Nhóm 23).",
    )
    plt.tight_layout(rect=[0.02, 0.04, 0.99, 0.85])
    out = out_dir / "fig11_bq04_ablation_study.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_12_bq02_eda_distributions_corr(
    master_df: pd.DataFrame,
    num_corr_df: pd.DataFrame,
    out_dir: Path,
) -> Path:
    """Biểu đồ 12 (W06): Boxplot phân phối log(1+sales) theo Type A–E (Seaborn) & Heatmap tương quan định lượng."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15]})

    sub = master_df.loc[
        master_df["type"].astype(str).isin(["A", "B", "C", "D", "E"]),
        ["type", "sales"],
    ].copy()
    sub["type"] = pd.Categorical(sub["type"].astype(str), categories=["A", "B", "C", "D", "E"], ordered=True)
    sub["log1p_sales"] = np.log1p(np.clip(sub["sales"].to_numpy(dtype=np.float32), 0.0, None))

    type_palette = {
        "A": PALETTE["navy"],
        "B": PALETTE["teal"],
        "C": PALETTE["slate"],
        "D": PALETTE["amber"],
        "E": PALETTE["coral"],
    }
    sns.boxplot(
        data=sub,
        x="type",
        y="log1p_sales",
        hue="type",
        order=["A", "B", "C", "D", "E"],
        palette=type_palette,
        width=0.52,
        dodge=False,
        showfliers=False,
        legend=False,
        ax=ax1,
    )
    meds = sub.groupby("type", observed=True)["log1p_sales"].median()
    for idx, t_key in enumerate(["A", "B", "C", "D", "E"]):
        if t_key in meds.index:
            mv = float(meds.loc[t_key])
            ax1.text(idx, mv + 0.14, f"Med={mv:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax1.set_xlabel("Loại hình Siêu thị (Type A–E)")
    ax1.set_ylabel("Phân phối ln(1 + doanh số)")
    ax1.set_title("Phân phối doanh số theo loại hình siêu thị (Seaborn Boxplot)", fontsize=10.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    sp_mat = num_corr_df[num_corr_df["method"] == "spearman"].copy()
    corr_cols = ["sales", "onpromotion", "transactions", "dcoilwtico", "active_promo_skus"]
    mat_df = sp_mat.set_index("variable")[corr_cols].reindex(index=corr_cols, columns=corr_cols)
    lbl_map = {
        "sales": "Doanh số\n(sales)",
        "onpromotion": "Lượt KM\n(onpromo)",
        "transactions": "Giao dịch\n(tx)",
        "dcoilwtico": "Giá dầu\n(WTI)",
        "active_promo_skus": "Số nhóm KM\n(active_sku)",
    }
    mat_disp = mat_df.rename(index=lbl_map, columns=lbl_map)
    sns.heatmap(
        mat_disp,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.6,
        cbar_kws={"fraction": 0.042, "pad": 0.03, "label": "Spearman ρ"},
        ax=ax2,
    )
    ax2.set_title("Ma trận tương quan định lượng cấp cửa hàng–ngày (không mã category)", fontsize=10.5)
    ax2.set_xlabel("")
    ax2.set_ylabel("")
    ax2.tick_params(axis="x", rotation=20, labelsize=8.5)
    ax2.tick_params(axis="y", rotation=0, labelsize=8.5)

    n_sd = int(sp_mat["n_store_days"].iloc[0]) if "n_store_days" in sp_mat.columns and not sp_mat.empty else 0
    _add_subtitle_and_source(
        fig,
        "Cấu trúc quy mô cửa hàng Type A–E phân tầng rõ nét và giao dịch/khuyến mãi gắn chặt với doanh số",
        f"Phân phối toàn mẫu 3.000.888 dòng trên ln(1+sales) & ma trận Spearman ρ trên {n_sd:,} cặp cửa hàng–ngày",
        "Nguồn: master_table.parquet & eda_numeric_corr.csv (Seaborn W06, Nhóm 23).",
    )
    plt.tight_layout(rect=[0.02, 0.04, 0.99, 0.86])
    out = out_dir / "fig12_bq02_eda_distributions_corr.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_13_executive_dashboard(
    out_dir: Path = FIGURES_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> Path:
    """Biểu đồ 13: Executive Dashboard tổng hợp 2x2 (300 DPI) cho báo cáo lãnh đạo & bảo vệ."""
    out_dir.mkdir(parents=True, exist_ok=True)
    navy, teal, coral = "#1B365D", "#008080", "#D9534F"

    daily_df = pd.read_parquet(processed_dir / "eda_daily_sales.parquet").sort_values("date").copy()
    daily_df["date"] = pd.to_datetime(daily_df["date"])
    fam_df = pd.read_csv(processed_dir / "eda_promo_family.csv")
    comp_df = pd.read_csv(processed_dir / "model_comparison.csv")
    val_pred = pd.read_parquet(processed_dir / "validation_predictions.parquet")
    test_pred = pd.read_parquet(processed_dir / "predictions_test_full.parquet")

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=300)
    ax_trend, ax_promo, ax_models, ax_forecast = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Ô (1,1): Xu hướng doanh số toàn hệ thống (rolling 28 ngày) + 2 chú thích mũi tên Động đất & Giáng sinh
    trend_k = daily_df["rolling_28_trend"] / 1_000.0
    sales_k = daily_df["total_sales"] / 1_000.0
    ax_trend.plot(
        daily_df["date"], sales_k, color=navy, alpha=0.16, linewidth=0.75,
        label="Doanh số hàng ngày",
    )
    ax_trend.plot(
        daily_df["date"], trend_k, color=navy, linewidth=2.3,
        label="Trung bình trượt 28 ngày",
    )

    eq_mask = (daily_df["date"] >= "2016-04-16") & (daily_df["date"] <= "2016-04-22")
    eq_pk = daily_df.loc[eq_mask].sort_values("total_sales", ascending=False).iloc[0]
    dec_mask = (daily_df["date"] >= "2016-12-01") & (daily_df["date"] <= "2016-12-31")
    dec_pk = daily_df.loc[dec_mask].sort_values("total_sales", ascending=False).iloc[0]

    for pk_row in (eq_pk, dec_pk):
        ax_trend.scatter(pk_row["date"], pk_row["total_sales"] / 1_000.0, color=coral, s=42, zorder=6)

    def _fmt_vn_k(val_k: float) -> str:
        return f"{val_k:,.1f}k".replace(",", "_").replace(".", ",").replace("_", ".")

    ax_trend.annotate(
        f"Động đất Manabí (04/2016)\nĐỉnh cứu trợ: {_fmt_vn_k(eq_pk['total_sales'] / 1000.0)}",
        xy=(eq_pk["date"], eq_pk["total_sales"] / 1_000.0),
        xytext=(pd.Timestamp("2015-01-15"), 1425.0),
        arrowprops=dict(arrowstyle="->", color=coral, lw=1.4, connectionstyle="arc3,rad=-0.12"),
        fontsize=9.0,
        fontweight="bold",
        color=coral,
    )
    ax_trend.annotate(
        f"Mùa vụ Giáng sinh (12/2016)\nĐỉnh năm: {_fmt_vn_k(dec_pk['total_sales'] / 1000.0)}",
        xy=(dec_pk["date"], dec_pk["total_sales"] / 1_000.0),
        xytext=(pd.Timestamp("2016-06-15"), 1545.0),
        arrowprops=dict(arrowstyle="->", color=coral, lw=1.4, connectionstyle="arc3,rad=0.10"),
        fontsize=9.0,
        fontweight="bold",
        color=coral,
    )
    ax_trend.set_title("(1) Xu hướng doanh số toàn hệ thống (TB trượt 28 ngày)", fontsize=11.5, loc="left", color=navy)
    ax_trend.set_ylabel("Tổng doanh số ngày (nghìn đơn vị)")
    ax_trend.set_ylim(220.0, 1730.0)
    ax_trend.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}k".replace(",", ".")))
    ax_trend.xaxis.set_major_locator(mdates.YearLocator())
    ax_trend.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_trend.legend(loc="upper left", frameon=False, ncol=2, fontsize=8.8)
    ax_trend.grid(axis="y", linestyle="--", alpha=0.28)

    # Ô (1,2): Top 8 ngành hàng nhạy khuyến mãi nhất (Spearman rho & hệ số co giãn log-log)
    top8_promo = fam_df.sort_values("spearman_rho", ascending=True).tail(8).reset_index(drop=True)
    fam_labels = [
        str(f).replace("SCHOOL AND OFFICE SUPPLIES", "SCHOOL & OFFICE\nSUPPLIES")
        .replace("HOME AND KITCHEN II", "HOME & KITCHEN II")
        for f in top8_promo["family"]
    ]
    promo_colors = [teal if i >= len(top8_promo) - 3 else navy for i in range(len(top8_promo))]
    ax_promo.barh(fam_labels, top8_promo["spearman_rho"], color=promo_colors, height=0.62)
    for idx, (_, row) in enumerate(top8_promo.iterrows()):
        rho_v = float(row["spearman_rho"])
        beta_v = float(row["log_elasticity"])
        ax_promo.text(
            rho_v + 0.008, idx,
            f"ρ = {rho_v:.3f} (β = {beta_v:.2f})".replace(".", ","),
            va="center", fontsize=8.6,
            fontweight="bold" if idx >= len(top8_promo) - 3 else "normal",
            color=teal if idx >= len(top8_promo) - 3 else navy,
        )
    ax_promo.set_xlim(0.0, float(top8_promo["spearman_rho"].max()) * 1.44)
    ax_promo.tick_params(axis="y", labelsize=9.0)
    ax_promo.set_xlabel("Tương quan hạng Spearman ρ (kèm độ co giãn β)")
    ax_promo.set_title("(2) Top 8 ngành hàng nhạy khuyến mãi dẫn đầu", fontsize=11.5, loc="left", color=navy)
    ax_promo.grid(axis="x", linestyle="--", alpha=0.28)

    # Ô (2,1): So sánh Holdout RMSLE 6 mô hình (nổi bật LightGBM vs Seasonal Naive)
    comp_sorted = comp_df.sort_values("Holdout_RMSLE", ascending=False).reset_index(drop=True)
    mdl_colors = [
        teal if m == "LightGBM" else (coral if "Naive" in m else navy)
        for m in comp_sorted["model"]
    ]
    ax_models.barh(comp_sorted["model"], comp_sorted["Holdout_RMSLE"], color=mdl_colors, height=0.58)
    naive_rmsle = float(comp_sorted.loc[comp_sorted["model"].str.contains("Naive"), "Holdout_RMSLE"].iloc[0])
    for idx, (_, row) in enumerate(comp_sorted.iterrows()):
        val = float(row["Holdout_RMSLE"])
        mdl_name = str(row["model"])
        if mdl_name == "LightGBM":
            pct_imp = 100.0 * (naive_rmsle - val) / max(naive_rmsle, 1e-9)
            lbl = f"{val:.5f} (-{pct_imp:.1f}% vs Baseline)".replace(".", ",")
            c_txt, fw = teal, "bold"
        elif "Naive" in mdl_name:
            lbl = f"{val:.5f} (Baseline)".replace(".", ",")
            c_txt, fw = coral, "bold"
        else:
            lbl = f"{val:.5f}".replace(".", ",")
            c_txt, fw = navy, "normal"
        ax_models.text(val + 0.008, idx, lbl, va="center", fontsize=8.8, fontweight=fw, color=c_txt)
    ax_models.set_xlim(0.0, float(comp_sorted["Holdout_RMSLE"].max()) * 1.34)
    ax_models.set_xlabel("Holdout RMSLE trên nhãn thực tin cậy (càng thấp càng tốt)")
    ax_models.set_title("(3) So sánh Holdout RMSLE của 6 mô hình dự báo", fontsize=11.5, loc="left", color=navy)
    ax_models.grid(axis="x", linestyle="--", alpha=0.28)

    # Ô (2,2): Đường khớp Holdout (31/07–15/08) nối tiếp mượt mà 16 ngày Test (16–31/08/2017)
    val_daily = (
        val_pred.groupby("date", observed=True)[["sales", "pred_best"]]
        .sum()
        .reset_index()
        .sort_values("date")
    )
    test_daily = (
        test_pred.groupby("date", observed=True)["sales"]
        .sum()
        .reset_index()
        .sort_values("date")
    )
    v_dates = pd.to_datetime(val_daily["date"])
    t_dates = pd.to_datetime(test_daily["date"])
    t_dates_cont = pd.DatetimeIndex([v_dates.iloc[-1], *t_dates.tolist()])
    t_vals_cont = np.concatenate([
        np.array([val_daily["pred_best"].iloc[-1] / 1_000.0]),
        test_daily["sales"].to_numpy(dtype=np.float64) / 1_000.0,
    ])

    ax_forecast.plot(
        v_dates, val_daily["sales"] / 1_000.0,
        color=navy, linewidth=2.2, marker="o", markersize=4.2,
        label="Thực tế Holdout (31/07–15/08)",
    )
    ax_forecast.plot(
        v_dates, val_daily["pred_best"] / 1_000.0,
        color=teal, linewidth=2.0, linestyle="--", marker="s", markersize=3.8,
        label="Dự báo LightGBM Holdout",
    )
    ax_forecast.plot(
        t_dates_cont, t_vals_cont,
        color=coral, linewidth=2.2,
        label="Dự báo Test 16 ngày (16–31/08)",
    )
    ax_forecast.scatter(t_dates, test_daily["sales"] / 1_000.0, color=coral, marker="^", s=34, zorder=5)

    best_row = comp_df.loc[comp_df["model"] == "LightGBM"].iloc[0]
    test_total_m = float(test_pred["sales"].sum()) / 1_000_000.0
    best_imp_pct = 100.0 * (naive_rmsle - float(best_row["Holdout_RMSLE"])) / max(naive_rmsle, 1e-9)

    split_dt = v_dates.iloc[-1] + pd.Timedelta(hours=12)
    ax_forecast.axvline(split_dt, color=navy, linestyle="-.", linewidth=1.1, alpha=0.55)
    ax_forecast.text(
        split_dt + pd.Timedelta(hours=10), 1105.0,
        f"Chân trời Test 16 ngày\n({test_total_m:.2f} triệu đơn vị)".replace(".", ","),
        fontsize=8.6, fontweight="bold", color=coral, va="top",
    )
    ax_forecast.set_ylim(510.0, 1175.0)
    ax_forecast.set_ylabel("Tổng doanh số ngày (nghìn đơn vị)")
    ax_forecast.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}k".replace(",", ".")))
    ax_forecast.set_title(
        "(4) Khớp Holdout (31/07–15/08) nối tiếp Test (16–31/08/2017)",
        fontsize=11.5, loc="left", color=navy,
    )
    ax_forecast.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax_forecast.tick_params(axis="x", rotation=20)
    ax_forecast.legend(loc="lower left", frameon=False, fontsize=8.5)
    ax_forecast.grid(axis="y", linestyle="--", alpha=0.28)

    for ax in axes.ravel():
        sns.despine(ax=ax, top=True, right=True)

    fig.suptitle(
        (
            f"LightGBM dẫn đầu với Holdout RMSLE = {best_row['Holdout_RMSLE']:.5f} "
            f"(-{best_imp_pct:.1f}% vs Baseline) & dự báo 16 ngày Test đạt {test_total_m:.2f} triệu đơn vị"
        ).replace(".", ","),
        x=0.02, y=0.982, ha="left", fontsize=14.2, fontweight="bold", color=navy,
    )
    fig.text(
        0.02, 0.942,
        (
            "Tổng hợp 4 trụ cột PRJ-07: Xu hướng 2013–2017, Độ nhạy khuyến mãi, "
            "Xếp hạng 6 mô hình ML & Khớp nối tiếp Holdout–Test"
        ),
        ha="left", fontsize=10.3, color="#475569",
    )
    fig.text(
        0.02, 0.010,
        (
            "Nguồn: eda_daily_sales.parquet, eda_promo_family.csv, model_comparison.csv, "
            "validation_predictions.parquet & predictions_test_full.parquet (Nhóm 23)."
        ),
        ha="left", fontsize=8.5, style="italic", color="#475569",
    )
    plt.tight_layout(rect=[0.01, 0.028, 0.99, 0.920])
    plt.subplots_adjust(hspace=0.34, wspace=0.38)

    out = out_dir / "executive_dashboard.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out


def generate_all_figures() -> List[Path]:
    """Đọc các tệp kết quả đã xử lý và xuất trọn bộ 13 biểu đồ 300 DPI (gồm Executive Dashboard)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    audit_df = pd.read_csv(PROCESSED_DATA_DIR / "audit_summary.csv")
    ram_df = pd.read_csv(PROCESSED_DATA_DIR / "ram_optimization.csv")
    oil_clean = pd.read_parquet(PROCESSED_DATA_DIR / "oil_clean.parquet")

    daily_df = pd.read_parquet(PROCESSED_DATA_DIR / "eda_daily_sales.parquet")
    stl_df = pd.read_parquet(PROCESSED_DATA_DIR / "eda_stl.parquet")
    dow_df = pd.read_csv(PROCESSED_DATA_DIR / "eda_dow.csv")
    month_df = pd.read_csv(PROCESSED_DATA_DIR / "eda_month.csv")
    fam_df = pd.read_csv(PROCESSED_DATA_DIR / "eda_promo_family.csv")
    type_fam_df = pd.read_csv(PROCESSED_DATA_DIR / "eda_promo_type_family.csv")
    hol_df = pd.read_csv(PROCESSED_DATA_DIR / "eda_holiday_impact.csv")
    eq_fam = pd.read_csv(PROCESSED_DATA_DIR / "eda_earthquake_family.csv")

    with open(PROCESSED_DATA_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        eda_summary = json.load(f)

    # Tái tạo oil_daily_df cho biểu đồ 7 & eq_daily cho biểu đồ 8
    oil_daily = daily_df.dropna(subset=["dcoilwtico"]).sort_values("date").copy()
    oil_daily["oil_pct"] = oil_daily["dcoilwtico"].pct_change()
    oil_daily["sales_pct"] = oil_daily["total_sales"].pct_change()
    oil_daily = oil_daily.dropna(subset=["oil_pct", "sales_pct"])

    eq_dt = pd.Timestamp(EARTHQUAKE_DATE)
    eq_daily = daily_df[
        (pd.to_datetime(daily_df["date"]) >= eq_dt - pd.Timedelta(days=30))
        & (pd.to_datetime(daily_df["date"]) <= eq_dt + pd.Timedelta(days=30))
    ][["date", "total_sales"]].copy()

    comp_df = pd.read_csv(PROCESSED_DATA_DIR / "model_comparison.csv")
    fi_df = pd.read_csv(PROCESSED_DATA_DIR / "feature_importance.csv")
    val_pred = pd.read_parquet(PROCESSED_DATA_DIR / "validation_predictions.parquet")
    test_pred = pd.read_parquet(PROCESSED_DATA_DIR / "predictions_test_full.parquet")
    ablation_path = PROCESSED_DATA_DIR / "ablation_study.csv"

    paths = [
        plot_01_audit_missing(audit_df, FIGURES_DIR),
        plot_02_pseudo_dups_and_ram(audit_df, ram_df, FIGURES_DIR),
        plot_03_before_after_cleaning(oil_clean, FIGURES_DIR),
        plot_04_bq01_trend_stl(daily_df, stl_df, FIGURES_DIR),
        plot_05_bq01_payday_and_dow(daily_df, dow_df, month_df, eda_summary["bq01"], FIGURES_DIR),
        plot_06_bq02_promo_elasticity(fam_df, type_fam_df, FIGURES_DIR),
        plot_07_bq03_oil_spurious(oil_daily, eda_summary["bq03"], FIGURES_DIR),
        plot_08_bq03_earthquake_holidays(eq_daily, eq_fam, hol_df, eda_summary["bq03"], FIGURES_DIR),
        plot_09_bq04_model_comparison(comp_df, FIGURES_DIR),
        plot_10_bq04_fi_and_forecast(fi_df, val_pred, test_pred, FIGURES_DIR),
    ]
    if ablation_path.exists():
        paths.append(plot_11_bq04_ablation(pd.read_csv(ablation_path), FIGURES_DIR))
    num_corr_path = PROCESSED_DATA_DIR / "eda_numeric_corr.csv"
    master_path = PROCESSED_DATA_DIR / "master_table.parquet"
    if num_corr_path.exists() and master_path.exists():
        m_sub = pd.read_parquet(master_path, columns=["type", "sales"])
        paths.append(plot_12_bq02_eda_distributions_corr(m_sub, pd.read_csv(num_corr_path), FIGURES_DIR))
    paths.append(plot_13_executive_dashboard(FIGURES_DIR, PROCESSED_DATA_DIR))
    return paths


if __name__ == "__main__":
    generated = generate_all_figures()
    print(f"Da xuat thanh cong {len(generated)} bieu do 300 DPI:")
    for p in generated:
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")
