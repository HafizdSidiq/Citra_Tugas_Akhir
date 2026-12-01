"""Siapkan dataset plat nomor Indonesia untuk training detektor YOLO.

Skrip ini dijalankan di luar aplikasi Streamlit. Kredensial Kaggle dibaca dari
variabel lingkungan (KAGGLE_USERNAME/KAGGLE_KEY) atau konfigurasi kagglehub.
Tidak ada kredensial yang disimpan di kode.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "indonesian-license-plate-dataset",
        help="Folder keluaran dataset yang sudah divalidasi.",
    )
    parser.add_argument(
        "--dataset",
        default="juanthomaswijaya/indonesian-license-plate-dataset",
        help="Handle dataset Kaggle (dipakai bila --local-source tidak diberikan).",
    )
    parser.add_argument(
        "--local-source",
        type=Path,
        default=None,
        help="Path folder dataset lokal/sudah diekstrak (melewati download kagglehub).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Timpa folder keluaran bila sudah ada.",
    )
    return parser.parse_args()


def _download_dataset(handle: str) -> Path:
    try:
        import kagglehub
    except ImportError as exc:  # pragma: no cover - lingkungan training
        raise SystemExit(
            "kagglehub belum terpasang. Jalankan dari lingkungan training: "
            "pip install -r requirements-train.txt"
        ) from exc
    path = kagglehub.dataset_download(handle)
    return Path(path)


def _find_split_root(downloaded: Path) -> Path:
    # Struktur umum: <root>/Indonesian License Plate Dataset/{images,labels,...}
    candidates = [downloaded, *downloaded.rglob("*")]
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        if (candidate / "images" / "train").is_dir() and (candidate / "labels" / "train").is_dir():
            return candidate
    raise FileNotFoundError(
        "Struktur dataset tidak dikenali. Harapkan folder images/train dan labels/train."
    )


def _collect_pairs(image_dir: Path, label_dir: Path) -> list[tuple[Path, Path]]:
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    pairs: list[tuple[Path, Path]] = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in image_exts:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            pairs.append((image_path, label_path))
    return pairs


def _validate_label(label_path: Path) -> None:
    text = label_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        raise ValueError(f"Label kosong: {label_path}")
    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if len(parts) < 5:
            raise ValueError(f"Format label tidak valid ({label_path}:{line_no}): {line}")
        # class xc yc w h [text...]
        cls = int(float(parts[0]))
        if cls != 0:
            raise ValueError(f"Kelas harus 0 untuk plat ({label_path}:{line_no})")
        vals = [float(v) for v in parts[1:5]]
        if any(not (0.0 <= v <= 1.0) for v in vals):
            raise ValueError(f"Koordinat YOLO di luar 0-1 ({label_path}:{line_no})")


def _copy_split(split_root: Path, output: Path, split: str) -> int:
    src_images = split_root / "images" / split
    src_labels = split_root / "labels" / split
    if not src_images.is_dir() or not src_labels.is_dir():
        raise FileNotFoundError(f"Split '{split}' tidak lengkap di {split_root}")

    dst_images = output / "images" / split
    dst_labels = output / "labels" / split
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    pairs = _collect_pairs(src_images, src_labels)
    if not pairs:
        raise FileNotFoundError(f"Tidak ada pasangan citra-label untuk split '{split}'")

    for image_path, label_path in pairs:
        _validate_label(label_path)
        shutil.copy2(image_path, dst_images / image_path.name)
        # Normalisasi label: simpan hanya 5 kolom YOLO standar (class xc yc w h)
        # agar training deteksi bersih meski sumber punya kolom teks tambahan.
        normalized_lines = []
        for line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) >= 5:
                normalized_lines.append(" ".join(parts[:5]))
        (dst_labels / label_path.name).write_text(
            "\n".join(normalized_lines) + "\n", encoding="utf-8"
        )
    return len(pairs)


def write_data_yaml(output: Path) -> Path:
    """Tulis data.yaml untuk Ultralytics YOLO."""
    yaml_path = output / "data.yaml"
    # Gunakan path absolut agar training tidak sensitif working directory.
    content = "\n".join(
        [
            f"path: {output.as_posix()}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "",
            "names:",
            "  0: plat",
            "",
        ]
    )
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def main() -> None:
    args = _parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        if not args.force:
            raise SystemExit(
                f"Folder keluaran sudah ada: {output}. Gunakan --force untuk menimpa."
            )
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    if args.local_source:
        source_root = Path(args.local_source).resolve()
        if not source_root.exists():
            raise SystemExit(f"--local-source tidak ditemukan: {source_root}")
        split_root = _find_split_root(source_root)
    else:
        downloaded = _download_dataset(args.dataset)
        split_root = _find_split_root(downloaded)

    counts = {}
    for split in ("train", "val", "test"):
        counts[split] = _copy_split(split_root, output, split)

    yaml_path = write_data_yaml(output)
    manifest = {
        "dataset": args.dataset,
        "output": str(output),
        "splits": counts,
        "data_yaml": str(yaml_path),
        "note": "Dataset lisensi Unknown; gunakan hanya untuk keperluan akademik.",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"data.yaml: {yaml_path}")


if __name__ == "__main__":
    main()
