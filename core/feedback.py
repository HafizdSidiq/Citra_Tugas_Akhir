"""Penyimpanan feedback verifikasi plat untuk evaluasi/retraining.

Feedback disimpan di luar model runtime. Tidak ada auto-training di sini.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEEDBACK_DIR = ROOT / "data" / "feedback"
FEEDBACK_JSONL = FEEDBACK_DIR / "feedback.jsonl"
FEEDBACK_IMAGES = FEEDBACK_DIR / "images"
FEEDBACK_LABELS = FEEDBACK_DIR / "labels"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_feedback_dirs() -> None:
    FEEDBACK_IMAGES.mkdir(parents=True, exist_ok=True)
    FEEDBACK_LABELS.mkdir(parents=True, exist_ok=True)


def image_digest(image_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image_bgr)
    data = buf.tobytes() if ok else image_bgr.tobytes()
    return hashlib.sha256(data).hexdigest()[:16]


def save_feedback(
    *,
    image_bgr: np.ndarray,
    source_name: str,
    predicted_text: str,
    predicted_box: list[int] | tuple[int, int, int, int] | None,
    correct_text: str,
    correct_box: list[int] | tuple[int, int, int, int] | None,
    detection_method: str,
    model_sha256: str | None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ensure_feedback_dirs()
    digest = image_digest(image_bgr)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    image_name = f"{ts}_{digest}.jpg"
    image_path = FEEDBACK_IMAGES / image_name
    cv2.imwrite(str(image_path), image_bgr)

    record = {
        "timestamp": _now(),
        "image_file": str(image_path.relative_to(ROOT)).replace("\\", "/"),
        "image_digest": digest,
        "source_name": source_name,
        "predicted_text": predicted_text,
        "predicted_box": list(predicted_box) if predicted_box else None,
        "correct_text": correct_text,
        "correct_box": list(correct_box) if correct_box else None,
        "detection_method": detection_method,
        "model_sha256": model_sha256,
        "approved_by_user": True,
    }
    if extra:
        record["extra"] = extra

    with FEEDBACK_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Ekspor label YOLO untuk deteksi (box saja) agar bisa dipakai retraining.
    if correct_box is not None:
        h, w = image_bgr.shape[:2]
        x1, y1, bw, bh = [float(v) for v in correct_box]
        xc = (x1 + bw / 2.0) / max(1.0, w)
        yc = (y1 + bh / 2.0) / max(1.0, h)
        nw = bw / max(1.0, w)
        nh = bh / max(1.0, h)
        label_path = FEEDBACK_LABELS / f"{Path(image_name).stem}.txt"
        label_path.write_text(
            f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f} {correct_text}\n",
            encoding="utf-8",
        )
        record["yolo_label_file"] = str(label_path.relative_to(ROOT)).replace("\\", "/")

    return record


def feedback_stats() -> dict[str, Any]:
    count = 0
    if FEEDBACK_JSONL.exists():
        with FEEDBACK_JSONL.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    count += 1
    return {
        "count": count,
        "jsonl": str(FEEDBACK_JSONL.relative_to(ROOT)).replace("\\", "/"),
        "images_dir": str(FEEDBACK_IMAGES.relative_to(ROOT)).replace("\\", "/"),
        "labels_dir": str(FEEDBACK_LABELS.relative_to(ROOT)).replace("\\", "/"),
    }