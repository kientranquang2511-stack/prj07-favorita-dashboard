"""Cấu hình trung tâm cho đồ án PRJ-07 (đường dẫn tương đối, hằng số và từ điển chuẩn hóa)."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Dict, FrozenSet, List

# Định vị thư mục gốc dự án tương đối theo vị trí tệp config.py (tuyệt đối không hardcode C:/Users/...)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

# Tên 7 tệp CSV gốc theo quy ước đặt tên của đề tài PRJ-07
RAW_FILENAMES: Dict[str, str] = {
    "holidays": "23_2521001064_PRJ07_TranQuangKien1.csv",
    "oil": "23_2521001064_PRJ07_TranQuangKien2.csv",
    "submission": "23_2521001064_PRJ07_TranQuangKien3.csv",
    "stores": "23_2521001064_PRJ07_TranQuangKien4.csv",
    "test": "23_2521001064_PRJ07_TranQuangKien5.csv",
    "train": "23_2521001064_PRJ07_TranQuangKien6.csv",
    "transactions": "23_2521001064_PRJ07_TranQuangKien7.csv",
}

RAW_DISPLAY_NAMES: Dict[str, str] = {
    "holidays": "File 1: holidays_events",
    "oil": "File 2: oil",
    "submission": "File 3: sample_submission",
    "stores": "File 4: stores",
    "test": "File 5: test",
    "train": "File 6: train",
    "transactions": "File 7: transactions",
}

# 9+ token khuyết ẩn (kết hợp chuỗi rỗng '' và 9 chuỗi ngữ nghĩa)
MISSING_TOKENS: FrozenSet[str] = frozenset({
    "",
    "null",
    "NULL",
    "None",
    "N/A",
    "?",
    "-",
    "chưa rõ",
    "unknown",
    "nan",
    "NaN",
    "NAN",
})
MISSING_TOKENS_LOWER: FrozenSet[str] = frozenset(t.lower() for t in MISSING_TOKENS)

# Giá trị Sentinel đại diện cho dữ liệu thiếu/lỗi trong cột số & logic
SENTINEL_VALUES: FrozenSet[float] = frozenset({-1.0, 9999.0})

# Biểu thức chính quy bắt nhiễu đơn vị tiền tệ/khối lượng/tỷ lệ
UNIT_NOISE_REGEX = re.compile(r"(?:\s*(?:VND|USD|đ|kg|%))+", re.IGNORECASE)
SLASH_DATE_REGEX = re.compile(r"^\d{4}/\d{2}/\d{2}$")
DASH_DATE_REGEX = re.compile(r"^\d{4}-\d{2}-\d{2}$")
COMMA_DECIMAL_REGEX = re.compile(r"^-?\d+,\d+(?:\s*(?:VND|USD|đ|kg|%))?$", re.IGNORECASE)

# 33 ngành hàng chuẩn xếp theo thứ tự bảng chữ cái (trùng khớp với chỉ mục lưới id % 33)
CANONICAL_FAMILIES: List[str] = [
    "AUTOMOTIVE",
    "BABY CARE",
    "BEAUTY",
    "BEVERAGES",
    "BOOKS",
    "BREAD/BAKERY",
    "CELEBRATION",
    "CLEANING",
    "DAIRY",
    "DELI",
    "EGGS",
    "FROZEN FOODS",
    "GROCERY I",
    "GROCERY II",
    "HARDWARE",
    "HOME AND KITCHEN I",
    "HOME AND KITCHEN II",
    "HOME APPLIANCES",
    "HOME CARE",
    "LADIESWEAR",
    "LAWN AND GARDEN",
    "LINGERIE",
    "LIQUOR,WINE,BEER",
    "MAGAZINES",
    "MEATS",
    "PERSONAL CARE",
    "PET SUPPLIES",
    "PLAYERS AND ELECTRONICS",
    "POULTRY",
    "PREPARED FOODS",
    "PRODUCE",
    "SCHOOL AND OFFICE SUPPLIES",
    "SEAFOOD",
]

# Thứ tự sắp xếp store_nbr theo chuỗi (lexicographical) trong lưới id của Favorita
LEX_STORE_ORDER: List[int] = sorted(range(1, 55), key=lambda x: str(x))

# Sửa lỗi cắt cụt chuỗi ở các bảng
FAMILY_TRUNCATION_MAP: Dict[str, str] = {
    "SCHOOL AND OFFICE SUPPLI": "SCHOOL AND OFFICE SUPPLIES",
    "PLAYERS AND ELECTRONI": "PLAYERS AND ELECTRONICS",
}

HOLIDAY_TYPE_MAP: Dict[str, str] = {
    "HOLIDAY": "Holiday",
    "ADDITIONAL": "Additional",
    "ADDITION": "Additional",
    "EVENT": "Event",
    "TRANSFER": "Transfer",
    "BRIDGE": "Bridge",
    "WORK DAY": "Work Day",
}

HOLIDAY_LOCALE_MAP: Dict[str, str] = {
    "NATIONAL": "National",
    "NATION": "National",
    "REGIONAL": "Regional",
    "REGION": "Regional",
    "LOCAL": "Local",
}

# Ánh xạ địa lý chuẩn Ecuador phục vụ suy luận chéo city <-> state trong bảng stores
CITY_TO_STATE: Dict[str, str] = {
    "Quito": "Pichincha",
    "Cayambe": "Pichincha",
    "Latacunga": "Cotopaxi",
    "Riobamba": "Chimborazo",
    "Ibarra": "Imbabura",
    "Santo Domingo": "Santo Domingo de los Tsachilas",
    "Guaranda": "Bolivar",
    "Puyo": "Pastaza",
    "Ambato": "Tungurahua",
    "Guayaquil": "Guayas",
    "Salinas": "Santa Elena",
    "Daule": "Guayas",
    "Playas": "Guayas",
    "Libertad": "Santa Elena",
    "Babahoyo": "Los Rios",
    "Quevedo": "Los Rios",
    "Cuenca": "Azuay",
    "Loja": "Loja",
    "Machala": "El Oro",
    "Esmeraldas": "Esmeraldas",
    "Manta": "Manabi",
    "El Carmen": "Manabi",
}

STATE_TO_PRIMARY_CITY: Dict[str, str] = {
    "Pichincha": "Quito",
    "Cotopaxi": "Latacunga",
    "Chimborazo": "Riobamba",
    "Imbabura": "Ibarra",
    "Santo Domingo de los Tsachilas": "Santo Domingo",
    "Bolivar": "Guaranda",
    "Pastaza": "Puyo",
    "Tungurahua": "Ambato",
    "Guayas": "Guayaquil",
    "Santa Elena": "Salinas",
    "Los Rios": "Babahoyo",
    "Azuay": "Cuenca",
    "Loja": "Loja",
    "El Oro": "Machala",
    "Esmeraldas": "Esmeraldas",
    "Manabi": "Manta",
}

# Ánh xạ chuẩn hóa tên địa phương cho holidays locale_name
CANONICAL_LOCALE_NAMES: Dict[str, str] = {
    **{k.lower(): k for k in CITY_TO_STATE},
    **{v.lower(): v for v in CITY_TO_STATE.values()},
    "ecuador": "Ecuador",
}

# Ánh xạ cụm (cluster) -> loại hình siêu thị (type) dựa trên phân bố đồng nhất của bảng stores
CLUSTER_TO_TYPE: Dict[int, str] = {
    1: "D",
    2: "D",
    3: "C",
    4: "D",
    5: "A",
    6: "B",
    7: "C",   # Cửa hàng 14 (Riobamba, Chimborazo, doanh số TB ~218)
    8: "D",
    9: "B",
    10: "E",  # Mặc định phổ biến nhất cho cluster 10 (hoặc C/B tùy cửa hàng)
    11: "A",
    12: "C",
    13: "D",
    14: "A",
    15: "C",
    16: "B",
    17: "A",
}

# Tham số thời gian & mô hình
TRAIN_START = "2013-01-01"
TRAIN_END = "2017-08-15"
IMPUTATION_SELECTION_CUTOFF = "2017-06-13"  # C01: Khóa mốc chọn Imputation trước Fold CV đầu tiên (2017-06-13)
HOLDOUT_START_DATE = "2017-07-31"
TEST_START = "2017-08-16"
TEST_END = "2017-08-31"
OIL_START = "2013-01-01"
OIL_END = "2017-08-31"
EARTHQUAKE_DATE = "2016-04-16"
N_STORES = 54
N_FAMILIES = 33
GRID_STRIDE = N_STORES * N_FAMILIES  # 1,782 dòng / ngày
TEST_ID_OFFSET = 3_000_888
DEFAULT_TX_FALLBACK = 1200.0
RANDOM_STATE = 42

# Bảng màu chuẩn Storytelling with Data (nhất quán trên toàn bộ báo cáo PDF và Dashboard)
PALETTE: Dict[str, str] = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#D9534F",
    "amber": "#E69F00",
    "slate": "#6C7A89",
    "light_gray": "#E5E9F0",
    "bg": "#FFFFFF",
    "dark": "#1F2937",
    "green": "#2E8B57",
}


def resolve_raw_file(key: str) -> Path:
    """Định vị tệp CSV thô theo key trong workspace (ưu tiên data/raw, dự phòng root và thư mục con)."""
    if key not in RAW_FILENAMES:
        raise KeyError(f"Không tìm thấy khóa bảng '{key}'. Hợp lệ: {list(RAW_FILENAMES)}")
    filename = RAW_FILENAMES[key]
    candidates = [
        RAW_DATA_DIR / filename,
        PROJECT_ROOT / filename,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    matches = list(PROJECT_ROOT.rglob(filename))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu thô: {filename} trong {PROJECT_ROOT}")


def ensure_project_dirs() -> None:
    """Khởi tạo cây thư mục chuẩn và đảm bảo 7 tệp CSV gốc sẵn sàng trong data/raw/."""
    for d in (DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for key, fname in RAW_FILENAMES.items():
        dst = RAW_DATA_DIR / fname
        if not dst.exists():
            src = resolve_raw_file(key)
            if src != dst:
                try:
                    os.link(src, dst)
                except OSError:
                    import shutil
                    shutil.copy2(src, dst)


def compute_file_sha256(filepath: Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Tính mã băm SHA-256 của tệp dữ liệu lớn theo từng khối để tiết kiệm RAM."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def collect_raw_checksums() -> Dict[str, Dict[str, object]]:
    """Thu thập checksum SHA-256 và kích thước byte của 7 tệp CSV gốc."""
    manifest: Dict[str, Dict[str, object]] = {}
    for key in RAW_FILENAMES:
        p = resolve_raw_file(key)
        manifest[key] = {
            "filename": p.name,
            "relative_path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "size_bytes": int(p.stat().st_size),
            "sha256": compute_file_sha256(p),
        }
    return manifest


def collect_source_checksums() -> Dict[str, Dict[str, object]]:
    """R01: Thu thập checksum SHA-256 của toàn bộ tệp mã nguồn trong src/ và Dashboard_app.py."""
    src_files = sorted((PROJECT_ROOT / "src").glob("*.py"))
    dash = PROJECT_ROOT / "Dashboard_app.py"
    if dash.exists():
        src_files.append(dash)
    out: Dict[str, Dict[str, object]] = {}
    for p in src_files:
        rel = str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
        out[rel] = {
            "size_bytes": int(p.stat().st_size),
            "sha256": compute_file_sha256(p),
        }
    return out


def collect_runtime_versions() -> Dict[str, str]:
    """R01: Ghi nhận phiên bản Python và các thư viện phân tích dữ liệu chủ chốt."""
    import importlib.metadata
    import platform

    versions: Dict[str, str] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for pkg in (
        "pandas",
        "numpy",
        "scipy",
        "statsmodels",
        "scikit-learn",
        "lightgbm",
        "pyarrow",
        "psutil",
        "streamlit",
        "plotly",
        "matplotlib",
        "pytest",
    ):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions
