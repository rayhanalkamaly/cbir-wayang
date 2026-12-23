import time
from pathlib import Path
from typing import Dict, List, Union

import cv2
import numpy as np
from skimage.feature import hog
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from config import (
    HOG_BLOCK_NORM,
    HOG_CELLS_PER_BLOCK,
    HOG_IMAGE_SIZE,
    HOG_ORIENTATIONS,
    HOG_PIXELS_PER_CELL,
    MNET_BATCH_SIZE,
    MNET_IMAGE_SIZE,
)

PathLike = Union[Path, str]


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalisasi vektor atau matriks baris ke norma Euclidean (L2) = 1."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x / (np.linalg.norm(x) + eps)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


def read_rgb(path: PathLike) -> np.ndarray:
    """Membaca berkas citra dari disk dan mengonversi ruang warna BGR ke RGB."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise FileNotFoundError(f"Citra gagal dibaca atau kosong: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def adjust_brightness(rgb: np.ndarray, factor: float) -> np.ndarray:
    """Mengalikan intensitas piksel dengan faktor kecerahan (0.75 atau 1.25) pada batas [0, 255]."""
    return np.clip(rgb.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def rotate_and_zoom(rgb: np.ndarray, angle_deg: float, scale: float = 1.05) -> np.ndarray:
    """Rotasi (+10/-10 derajat) dan zoom ringan (1.05x) dengan padding BORDER_REPLICATE."""
    h, w = rgb.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, scale)
    return cv2.warpAffine(rgb, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def generate_query_variants(rgb: np.ndarray, scenario: str) -> List[np.ndarray]:
    """Menghasilkan variasi citra kueri sesuai skenario S1 (asli), S2 (cahaya), atau S3 (rotasi+zoom)."""
    if scenario == "S1":
        return [rgb]
    if scenario == "S2":
        return [adjust_brightness(rgb, 0.75), adjust_brightness(rgb, 1.25)]
    if scenario == "S3":
        return [rotate_and_zoom(rgb, 10.0, 1.05), rotate_and_zoom(rgb, -10.0, 1.05)]
    raise ValueError(f"Skenario tidak dikenal: {scenario}")


def resolve_mobilenet_weights(data_dir: PathLike) -> str:
    """
    Mencari berkas bobot lokal MobileNetV2 (.h5) di /data agar kompatibel dengan
    eksekusi offline Reproducible Run di Code Ocean. Jika tidak ditemukan secara lokal
    (misal saat dijalankan di Colab/lokal), otomatis menggunakan 'imagenet'.
    """
    data_path = Path(data_dir)
    preferred = [
        data_path / "mobilenetv2_notop_160.h5",
        data_path / "model_mobilenetv2.h5",
    ]
    for candidate in preferred:
        if candidate.exists():
            return str(candidate)

    h5_matches = sorted(data_path.glob("*mobilenet*160*.h5")) + sorted(data_path.glob("*.h5"))
    if h5_matches:
        return str(h5_matches[0])

    print("[PERINGATAN] Bobot lokal .h5 tidak ditemukan di /data; mencoba memuat 'imagenet'.")
    return "imagenet"


class CBIRWayangEngine:
    """Engine ekstraksi fitur HOG (M1), MobileNetV2 pralatih beku (M2), dan Fusi Berbobot (M3)."""

    def __init__(self, weights: str = "imagenet"):
        self.weights_source = weights
        self.mobilenet = MobileNetV2(
            input_shape=(MNET_IMAGE_SIZE[0], MNET_IMAGE_SIZE[1], 3),
            include_top=False,
            weights=weights,
            pooling="avg",
        )
        self.mobilenet.trainable = False
        self._infer_mnet = tf.function(
            lambda x: self.mobilenet(x, training=False),
            reduce_retracing=True,
        )
        # Warm-up graph agar pengukuran latensi kueri pertama tidak terdistorsi tracing
        _ = self._infer_mnet(
            tf.zeros((1, MNET_IMAGE_SIZE[0], MNET_IMAGE_SIZE[1], 3), dtype=tf.float32)
        )

    def extract_hog(self, rgb: np.ndarray) -> np.ndarray:
        """Ekstraksi fitur HOG (1.764 dimensi, L2-normalized) dari citra grayscale 64x64."""
        gray_64 = cv2.resize(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
            HOG_IMAGE_SIZE,
            interpolation=cv2.INTER_AREA,
        )
        feat = hog(
            gray_64,
            orientations=HOG_ORIENTATIONS,
            pixels_per_cell=HOG_PIXELS_PER_CELL,
            cells_per_block=HOG_CELLS_PER_BLOCK,
            block_norm=HOG_BLOCK_NORM,
            feature_vector=True,
        ).astype(np.float32)
        return l2_normalize(feat)

    def extract_mobilenet_single(self, rgb: np.ndarray) -> np.ndarray:
        """Ekstraksi embedding MobileNetV2 (1.280 dimensi, L2-normalized) untuk 1 citra."""
        rgb_160 = cv2.resize(rgb, MNET_IMAGE_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
        x = preprocess_input(np.expand_dims(rgb_160, axis=0))
        feat = self._infer_mnet(tf.constant(x)).numpy().ravel().astype(np.float32)
        return l2_normalize(feat)

    def extract_mobilenet_batch(
        self,
        rgb_list: List[np.ndarray],
        batch_size: int = MNET_BATCH_SIZE,
    ) -> np.ndarray:
        """Ekstraksi embedding MobileNetV2 secara batch untuk efisiensi komputasi."""
        batches = []
        for i in range(0, len(rgb_list), batch_size):
            b_imgs = [
                cv2.resize(img, MNET_IMAGE_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
                for img in rgb_list[i : i + batch_size]
            ]
            tensor = preprocess_input(np.stack(b_imgs, axis=0))
            feats = self._infer_mnet(tf.constant(tensor)).numpy().astype(np.float32)
            batches.append(l2_normalize(feats))
        return np.vstack(batches)

    @staticmethod
    def fuse(h_norm: np.ndarray, m_norm: np.ndarray, alpha: float) -> np.ndarray:
        """Persamaan fusi berbobot: f_alpha = L2([sqrt(alpha)*h ; sqrt(1-alpha)*m])."""
        wh = np.float32(np.sqrt(alpha))
        wm = np.float32(np.sqrt(1.0 - alpha))
        axis = -1 if h_norm.ndim > 1 else 0
        return l2_normalize(np.concatenate([wh * h_norm, wm * m_norm], axis=axis))

    def index_gallery(
        self,
        gallery_paths: List[PathLike],
        batch_size: int = MNET_BATCH_SIZE,
    ) -> Dict[str, object]:
        """Membangun indeks matriks fitur HOG dan MobileNetV2 untuk seluruh citra galeri."""
        t0 = time.perf_counter()
        x_hog = np.vstack([self.extract_hog(read_rgb(p)) for p in gallery_paths])
        t_hog = time.perf_counter() - t0

        t1 = time.perf_counter()
        mnet_batches = []
        for i in range(0, len(gallery_paths), batch_size):
            imgs = [read_rgb(p) for p in gallery_paths[i : i + batch_size]]
            mnet_batches.append(self.extract_mobilenet_batch(imgs, batch_size=batch_size))
        x_mnet = np.vstack(mnet_batches)
        t_mnet = time.perf_counter() - t1

        return {
            "X_hog": x_hog,
            "X_mnet": x_mnet,
            "hog_sec": t_hog,
            "mnet_sec": t_mnet,
            "hog_bytes": int(x_hog.nbytes),
            "mnet_bytes": int(x_mnet.nbytes),
            "hog_mb": x_hog.nbytes / (1024 ** 2),
            "mnet_mb": x_mnet.nbytes / (1024 ** 2),
        }


def rank_top_k_candidates(
    sim_scores: np.ndarray,
    q_group: str,
    gal_groups: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """
    Mengecualikan kandidat galeri dari grup sumber yang sama, menangani kondisi
    jumlah kandidat valid < k secara aman, dan mengurutkan Top-K secara eksak.
    """
    valid_mask = (gal_groups != q_group) & np.isfinite(sim_scores)
    valid_indices = np.flatnonzero(valid_mask)
    n_valid = len(valid_indices)

    if n_valid == 0:
        return np.array([], dtype=np.int64)

    k_eff = min(k, n_valid)
    valid_scores = sim_scores[valid_indices]

    if n_valid <= k_eff:
        order = np.argsort(-valid_scores, kind="stable")
        return valid_indices[order]

    part_idx = np.argpartition(-valid_scores, kth=k_eff - 1)[:k_eff]
    sorted_part_idx = part_idx[np.argsort(-valid_scores[part_idx], kind="stable")]
    return valid_indices[sorted_part_idx]


def evaluate_ranking(
    sim_scores: np.ndarray,
    q_label: str,
    q_group: str,
    gal_labels: np.ndarray,
    gal_groups: np.ndarray,
) -> Dict[str, float]:
    """
    Menghitung P@5, P@10, R@10, dan AP@10 sesuai metodologi penelitian,
    serta aman menangani kondisi jumlah kandidat valid < 10 atau < 5.
    """
    valid_mask = (gal_groups != q_group) & np.isfinite(sim_scores)
    valid_indices = np.flatnonzero(valid_mask)
    n_candidates = len(valid_indices)
    r_q = int(np.sum(gal_labels[valid_indices] == q_label))

    if r_q == 0 or n_candidates == 0:
        return {
            "valid": 0,
            "R_q": r_q,
            "n_candidates": n_candidates,
            "P@5": np.nan,
            "P@10": np.nan,
            "R@10": np.nan,
            "AP@10": np.nan,
        }

    k10_eff = min(10, n_candidates)
    k5_eff = min(5, n_candidates)

    top_k10_idx = rank_top_k_candidates(sim_scores, q_group, gal_groups, k=k10_eff)
    rel = (gal_labels[top_k10_idx] == q_label).astype(np.float32)

    p5 = float(np.sum(rel[:k5_eff]) / k5_eff)
    p10 = float(np.sum(rel[:k10_eff]) / k10_eff)
    r10 = float(np.sum(rel[:k10_eff]) / r_q)

    ranks = np.arange(1, k10_eff + 1, dtype=np.float32)
    prec_at_i = np.cumsum(rel) / ranks
    denom = float(min(r_q, k10_eff))
    ap10 = float(np.sum(prec_at_i * rel) / denom)

    return {
        "valid": 1,
        "R_q": r_q,
        "n_candidates": n_candidates,
        "P@5": p5,
        "P@10": p10,
        "R@10": r10,
        "AP@10": ap10,
    }
