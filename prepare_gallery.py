"""Menyiapkan folder gallery_images/ untuk aplikasi Streamlit.

Membaca data/manifest_gallery.csv, mencari tiap citra galeri di folder dataset
Kaggle, lalu menyalinnya (dikecilkan) ke gallery_images/<class_name>/<filename>.

Contoh:
    python prepare_gallery.py --dataset-dir "D:\\dataset\\wayang"
"""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def build_index(dataset_dir: Path, classes: set) -> dict:
    """Peta (nama_kelas_lowercase, nama_file) -> path, untuk file di dalam folder kelas."""
    index = {}
    for p in dataset_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS and p.parent.name.lower() in classes:
            index.setdefault((p.parent.name.lower(), p.name), p)
    return index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", required=True, help="Folder dataset Kaggle (berisi folder 22 kelas).")
    ap.add_argument("--manifest", default="data/manifest_gallery.csv")
    ap.add_argument("--out", default="gallery_images")
    ap.add_argument("--max-side", type=int, default=200, help="Sisi terpanjang hasil, dalam piksel.")
    args = ap.parse_args()

    manifest = pd.read_csv(args.manifest)
    classes = set(manifest["class_name"].str.lower())
    index = build_index(Path(args.dataset_dir), classes)
    print(f"Ditemukan {len(index)} citra di dataset | Galeri di manifest: {len(manifest)}")

    out_root = Path(args.out)
    done, missing = 0, []
    for _, row in manifest.iterrows():
        src = index.get((row["class_name"].lower(), row["filename"]))
        if src is None:
            missing.append(f"{row['class_name']}/{row['filename']}")
            continue
        dst = out_root / row["class_name"] / row["filename"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        img.thumbnail((args.max_side, args.max_side))
        if dst.suffix.lower() == ".png":
            img.save(dst, format="PNG", optimize=True)
        else:
            img.save(dst, format="JPEG", quality=80, optimize=True)
        done += 1

    size_mb = sum(f.stat().st_size for f in out_root.rglob("*") if f.is_file()) / 1024**2
    print(f"Selesai: {done} citra disalin | Hilang: {len(missing)} | Ukuran folder: {size_mb:.1f} MB")
    if missing:
        print("Contoh yang tidak ditemukan:", missing[:5])


if __name__ == "__main__":
    main()
