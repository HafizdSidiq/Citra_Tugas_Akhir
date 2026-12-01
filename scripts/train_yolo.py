"""Latih detektor plat YOLO dan ekspor ke ONNX.

Skrip ini dijalankan di luar aplikasi Streamlit. Dependensi training ada di
requirements-train.txt. Aplikasi runtime hanya memakai ONNX hasil ekspor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Path ke data.yaml")
    parser.add_argument("--model", default="yolo11n.pt", help="Model dasar Ultralytics.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="", help="Contoh: 0 untuk GPU, cpu untuk CPU.")
    parser.add_argument("--project", type=Path, default=ROOT / "runs" / "detect")
    parser.add_argument("--name", default="plat_detector")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience.")
    parser.add_argument(
        "--out-model",
        type=Path,
        default=ROOT / "models" / "plat_detector.onnx",
        help="Lokasi salinan ONNX untuk aplikasi.",
    )
    parser.add_argument(
        "--out-metadata",
        type=Path,
        default=ROOT / "models" / "metadata.json",
        help="Lokasi metadata model untuk aplikasi.",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _count_images(data_yaml: Path) -> dict[str, int]:
    # Hitung berdasarkan struktur folder yang dibuat prepare_dataset.py.
    base = data_yaml.parent
    counts = {}
    for split in ("train", "val", "test"):
        folder = base / "images" / split
        if folder.is_dir():
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            counts[split] = sum(1 for p in folder.iterdir() if p.suffix.lower() in exts)
        else:
            counts[split] = 0
    return counts


def main() -> None:
    args = _parse_args()
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - lingkungan training
        raise SystemExit(
            "ultralytics belum terpasang. Jalankan: pip install -r requirements-train.txt"
        ) from exc

    data_yaml = Path(args.data).resolve()
    if not data_yaml.exists():
        raise SystemExit(f"data.yaml tidak ditemukan: {data_yaml}")

    model = YOLO(args.model)
    train_results = model.train(
        data=str(data_yaml),
        epochs=int(args.epochs),
        batch=int(args.batch),
        imgsz=int(args.imgsz),
        seed=int(args.seed),
        device=args.device,
        project=str(args.project),
        name=args.name,
        patience=int(args.patience),
        exist_ok=True,
        verbose=True,
    )

    # Evaluasi pada split test.
    metrics = model.val(data=str(data_yaml), split="test", imgsz=int(args.imgsz), device=args.device)
    # Ultralytics metrics: box.mp, box.mr, box.map50, box.map
    box = getattr(metrics, "box", None)
    test_metrics = {
        "precision": float(getattr(box, "mp", 0.0) or 0.0),
        "recall": float(getattr(box, "mr", 0.0) or 0.0),
        "mAP50": float(getattr(box, "map50", 0.0) or 0.0),
        "mAP50-95": float(getattr(box, "map", 0.0) or 0.0),
    }

    # Ekspor ONNX untuk runtime onnxruntime.
    export_path = Path(
        model.export(
            format="onnx",
            imgsz=int(args.imgsz),
            opset=12,
            simplify=True,
            dynamic=False,
        )
    )
    if not export_path.exists():
        raise SystemExit(f"Ekspor ONNX gagal, file tidak ditemukan: {export_path}")

    out_model = Path(args.out_model).resolve()
    out_model.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(export_path, out_model)

    counts = _count_images(data_yaml)
    metadata = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_model": str(args.model),
        "epochs": int(args.epochs),
        "batch": int(args.batch),
        "imgsz": int(args.imgsz),
        "seed": int(args.seed),
        "patience": int(args.patience),
        "splits": counts,
        "test_metrics": test_metrics,
        "onnx": {
            "path": str(out_model.relative_to(ROOT)).replace("\\", "/"),
            "opset": 12,
            "dynamic": False,
            "simplify": True,
        },
        "sha256": _sha256(out_model),
        "training_data_yaml": str(data_yaml),
        "ultralytics_results_dir": str(getattr(train_results, "save_dir", "")),
        "license_note": "Model dilatih untuk tugas akademik; dataset sumber berlisensi Unknown.",
    }

    out_metadata = Path(args.out_metadata).resolve()
    out_metadata.parent.mkdir(parents=True, exist_ok=True)
    out_metadata.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({"model": str(out_model), "metadata": str(out_metadata), "test_metrics": test_metrics}, indent=2))


if __name__ == "__main__":
    main()
