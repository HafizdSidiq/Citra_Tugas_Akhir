"""Evaluasi perbandingan metode klasik vs YOLO pada 100 citra uji.

Jalankan dari root repo:
    python scripts/evaluasi.py --output models/hasil_evaluasi.json

Skrip ini tidak dijalankan otomatis oleh aplikasi Streamlit. Halaman Evaluasi
hanya membaca file hasil JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.dataset import get_image_bytes, get_label_text, image_path_for, label_path_for  # noqa: E402
from core.detector import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH, get_detector_status  # noqa: E402
from core.metrics import char_accuracy, iou, normalize_text  # noqa: E402
from core.pipeline import PipelineParams, process_image  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "hasil_evaluasi.json")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--acuan", type=Path, default=ROOT / "docs" / "acuan_ocr.csv")
    return parser.parse_args()


def _load_reference_boxes(limit: int) -> list[tuple[str, list[tuple[int, int, int, int]]]]:
    # Gunakan label YOLO test sebagai ground truth kotak.
    items: list[tuple[str, list[tuple[int, int, int, int]]]] = []
    for i in range(1, limit + 1):
        name = f"test{i:03d}"
        try:
            payload = get_image_bytes(image_path_for(name))
            label = get_label_text(label_path_for(name))
        except Exception:
            continue
        # Dapatkan ukuran gambar
        import cv2
        import numpy as np

        arr = np.frombuffer(payload, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes: list[tuple[int, int, int, int]] = []
        for line in label.splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                _, xc, yc, bw, bh = [float(p) for p in parts[:5]]
            except ValueError:
                continue
            x1 = int(round((xc - bw / 2) * w))
            y1 = int(round((yc - bh / 2) * h))
            x2 = int(round((xc + bw / 2) * w))
            y2 = int(round((yc + bh / 2) * h))
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
        if boxes:
            items.append((name, boxes))
    return items


def _load_reference_texts(acuan_path: Path) -> dict[str, list[str]]:
    # Baca teks acuan manual jika diisi; kosong diabaikan.
    if not acuan_path.exists():
        return {}
    import csv

    texts: dict[str, list[str]] = {}
    with acuan_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            name = str(row.get("image_id") or "").strip()
            text = normalize_text(row.get("text"))
            if name and text:
                texts.setdefault(name, []).append(text)
    return texts


def _to_xyxy(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x, y, w, h = box
    return (int(x), int(y), int(x + w), int(y + h))


def _evaluate_method(
    name: str,
    refs: list[tuple[str, list[tuple[int, int, int, int]]]],
    ref_texts: dict[str, list[str]],
    params: PipelineParams,
) -> dict[str, Any]:
    n_images = 0
    n_refs = 0
    loc_hits = 0
    top1_hits = 0
    total_boxes = 0
    plate_correct = 0
    plate_total = 0
    char_hits = 0
    char_total = 0
    failures: list[str] = []

    for image_name, gt_boxes in refs:
        try:
            payload = get_image_bytes(image_path_for(image_name))
            result = process_image(payload, params)
        except Exception as exc:  # pragma: no cover - runtime/network
            failures.append(f"{image_name}: {type(exc).__name__}")
            continue

        n_images += 1
        n_refs += len(gt_boxes)
        # Kotak prediksi di koordinat citra asli untuk perbandingan IoU.
        asli = result.stages["original"]
        resize = result.stages.get("resize", asli)
        scale_x = float(asli.shape[1]) / float(max(1, resize.shape[1]))
        scale_y = float(asli.shape[0]) / float(max(1, resize.shape[0]))

        pred_xyxy: list[tuple[int, int, int, int]] = []
        pred_texts: list[str] = []
        for plate in result.plates:
            x, y, w, h = plate.bbox
            # bbox kandidat di pipeline klasik adalah koordinat resize; untuk yolo
            # kami juga menyimpan resize coords. Skala ke asli.
            x1 = int(round(x * scale_x))
            y1 = int(round(y * scale_y))
            x2 = int(round((x + w) * scale_x))
            y2 = int(round((y + h) * scale_y))
            pred_xyxy.append((x1, y1, x2, y2))
            pred_texts.append(normalize_text(plate.text))

        total_boxes += len(pred_xyxy)

        # Recall lokalisasi: setiap GT dihitung hit jika ada pred IoU>=0.5
        for gt in gt_boxes:
            if any(iou(gt, pred) >= 0.5 for pred in pred_xyxy):
                loc_hits += 1

        # Top-1 hit: prediksi utama (index 0) cocok dengan salah satu GT
        if pred_xyxy:
            if any(iou(gt, pred_xyxy[0]) >= 0.5 for gt in gt_boxes):
                top1_hits += 1

        # Akurasi teks bila acuan terisi
        texts = ref_texts.get(image_name, [])
        if texts:
            # Pasangkan greedy berdasarkan IoU dengan GT, pakai teks acuan urutan GT jika tersedia.
            # Jika jumlah teks acuan != jumlah GT, pakai semua teks acuan yang ada.
            for ref_text in texts:
                plate_total += 1
                best_pred = ""
                best_iou = 0.0
                for pred_box, pred_text in zip(pred_xyxy, pred_texts):
                    score = max(iou(gt, pred_box) for gt in gt_boxes) if gt_boxes else 0.0
                    if score > best_iou:
                        best_iou = score
                        best_pred = pred_text
                if best_iou >= 0.5 and best_pred == ref_text:
                    plate_correct += 1
                if best_iou >= 0.5:
                    h, t = char_accuracy(ref_text, best_pred)
                    char_hits += h
                    char_total += t
                else:
                    # miss: semua karakter acuan salah
                    char_total += len(ref_text)

    return {
        "metode": name,
        "n_citra": n_images,
        "n_kotak_acuan": n_refs,
        "recall_lokalisasi_iou05": round(loc_hits / n_refs, 4) if n_refs else None,
        "hit_top1": round(top1_hits / n_images, 4) if n_images else None,
        "rata_kotak_per_citra": round(total_boxes / n_images, 4) if n_images else None,
        "n_teks_acuan": plate_total,
        "akurasi_plat": round(plate_correct / plate_total, 4) if plate_total else None,
        "akurasi_karakter": round(char_hits / char_total, 4) if char_total else None,
        "kegagalan": failures[:20],
    }


def run_evaluation(limit: int = 100, acuan_path: Path = ROOT / "docs" / "acuan_ocr.csv") -> dict[str, Any]:
    refs = _load_reference_boxes(limit)
    ref_texts = _load_reference_texts(acuan_path)

    detector_status = get_detector_status(DEFAULT_MODEL_PATH, DEFAULT_METADATA_PATH)
    metadata = None
    if DEFAULT_METADATA_PATH.exists():
        try:
            metadata = json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))
        except Exception:
            metadata = None

    classic = _evaluate_method(
        "klasik",
        refs,
        ref_texts,
        PipelineParams(localization_method="klasik"),
    )
    yolo = _evaluate_method(
        "yolo",
        refs,
        ref_texts,
        PipelineParams(localization_method="yolo"),
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_citra_uji_diminta": int(limit),
        "n_citra_uji_dievaluasi": classic["n_citra"],
        "ground_truth_kotak": "Label YOLO test split dataset (koordinat dinormalisasi dikonversi ke piksel).",
        "ground_truth_teks": (
            str(acuan_path.relative_to(ROOT)).replace("\\", "/")
            if acuan_path.exists()
            else None
        ),
        "catatan_teks": (
            "Akurasi plat/karakter dihitung hanya jika kolom text pada acuan terisi."
            if any(ref_texts.values())
            else "Kolom text acuan kosong; metrik teks tidak dihitung."
        ),
        "model": {
            "path": str(DEFAULT_MODEL_PATH.relative_to(ROOT)).replace("\\", "/"),
            "available": detector_status.available,
            "status": detector_status.message,
            "checksum_ok": detector_status.checksum_ok,
            "metadata": metadata,
        },
        "perbandingan": [classic, yolo],
    }
    return report


def main() -> None:
    args = _parse_args()
    report = run_evaluation(limit=args.limit, acuan_path=args.acuan)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Tersimpan: {out}")


if __name__ == "__main__":
    main()
