from pathlib import Path
from typing import Set, Tuple

SEED: int = 42
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = Path("/data") if Path("/data").exists() else (BASE_DIR / "data")
RESULTS_DIR: Path = Path("/results") if Path("/results").exists() else (BASE_DIR / "results")

# Daftar 22 kelas tokoh wayang kulit (Kaggle: achmatim/indonesian-wayang-traditional-puppet-show)
EXPECTED_CLASSES: Set[str] = {
    "abimanyu", "anoman", "arjuna", "bagong", "baladewa", "bima",
    "buta", "cakil", "durna", "dursasana", "duryudana", "gareng",
    "gatotkaca", "karna", "kresna", "nakula_sadewa", "patih_sabrang",
    "petruk", "puntadewa", "semar", "sengkuni", "togog",
}

VALID_EXTS: Set[str] = {".jpg", ".jpeg", ".png"}

# Parameter prapemrosesan & ekstraksi fitur
HOG_IMAGE_SIZE: Tuple[int, int] = (64, 64)
HOG_ORIENTATIONS: int = 9
HOG_PIXELS_PER_CELL: Tuple[int, int] = (8, 8)
HOG_CELLS_PER_BLOCK: Tuple[int, int] = (2, 2)
HOG_BLOCK_NORM: str = "L2-Hys"

MNET_IMAGE_SIZE: Tuple[int, int] = (160, 160)
MNET_BATCH_SIZE: int = 32

# Parameter audit duplikasi, kalibrasi fusi, dan evaluasi
PHASH_HASH_SIZE: int = 8
PHASH_THRESHOLD: int = 8
ALPHA_CANDIDATES: Tuple[float, ...] = (0.25, 0.50, 0.75)
TOP_K_PRIMARY: int = 10
TOP_K_SECONDARY: int = 5
LATENCY_SAMPLES_PER_CLASS: int = 8
LATENCY_REPEATS: int = 3
WILCOXON_ALPHA: float = 0.05
