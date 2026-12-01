"""Detektor plat berbasis model YOLO ONNX.

Inferensi hanya memakai onnxruntime dan OpenCV. Tidak ada impor ultralytics
atau torch. Model dimuat secara malas dan di-cache oleh pemanggil.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "models" / "plat_detector.onnx"
DEFAULT_METADATA_PATH = ROOT / "models" / "metadata.json"
INPUT_SIZE = 640


@dataclass(frozen=True)
class DetectorStatus:
    """Status ketersediaan detektor YOLO."""

    available: bool
    message: str
    model_path: Path
    metadata: dict[str, Any] | None = None
    checksum_ok: bool | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_metadata(metadata_path: Path = DEFAULT_METADATA_PATH) -> dict[str, Any] | None:
    """Baca metadata model bila ada dan valid JSON."""
    if not metadata_path.exists():
        return None
    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def verify_model_checksum(
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> tuple[bool | None, str]:
    """Cocokkan checksum SHA-256 model dengan metadata.

    Mengembalikan (status, pesan). Status None bila metadata/checksum tidak ada.
    """
    metadata = load_metadata(metadata_path)
    if metadata is None:
        return None, "Metadata model tidak ditemukan; checksum tidak diperiksa."
    expected = str(metadata.get("sha256") or "").strip().lower()
    if not expected:
        return None, "Metadata tidak memiliki checksum SHA-256."
    if not model_path.exists():
        return False, "File model tidak ditemukan."
    actual = _sha256(model_path)
    if actual != expected:
        return (
            False,
            "Checksum model tidak cocok dengan metadata. "
            f"Harapan {expected[:12]}…, aktual {actual[:12]}….",
        )
    return True, "Checksum model cocok dengan metadata."


def get_detector_status(
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> DetectorStatus:
    """Periksa apakah model ONNX tersedia dan metadata dapat dibaca."""
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    if not model_path.exists():
        return DetectorStatus(
            available=False,
            message=f"Model YOLO tidak ditemukan: {model_path}. Metode klasik dipakai.",
            model_path=model_path,
        )
    metadata = load_metadata(metadata_path)
    checksum_ok, checksum_msg = verify_model_checksum(model_path, metadata_path)
    message = f"Model YOLO tersedia: {model_path.name}."
    if checksum_ok is False:
        message = f"Model YOLO tersedia, tetapi {checksum_msg}"
    elif checksum_ok is None:
        message = f"Model YOLO tersedia. {checksum_msg}"
    return DetectorStatus(
        available=True,
        message=message,
        model_path=model_path,
        metadata=metadata,
        checksum_ok=checksum_ok,
    )


def letterbox(
    image: np.ndarray,
    new_size: int = INPUT_SIZE,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Ubah ukuran citra dengan padding agar rasio aspek tetap.

    Mengembalikan (citra_letterbox, skala, (pad_x, pad_y)).
    Skala dan padding dipakai untuk memetakan kotak kembali ke citra asli.
    """
    tinggi, lebar = image.shape[:2]
    if tinggi <= 0 or lebar <= 0:
        raise ValueError("Ukuran citra tidak valid untuk letterbox.")
    skala = min(float(new_size) / float(lebar), float(new_size) / float(tinggi))
    lebar_baru = max(1, int(round(lebar * skala)))
    tinggi_baru = max(1, int(round(tinggi * skala)))
    diubah = cv2.resize(image, (lebar_baru, tinggi_baru), interpolation=cv2.INTER_LINEAR)

    pad_x = (int(new_size) - lebar_baru) // 2
    pad_y = (int(new_size) - tinggi_baru) // 2
    kanvas = np.full((int(new_size), int(new_size), 3), color, dtype=np.uint8)
    kanvas[pad_y : pad_y + tinggi_baru, pad_x : pad_x + lebar_baru] = diubah
    return kanvas, float(skala), (int(pad_x), int(pad_y))


def _to_nchw_float(image_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    array = rgb.astype(np.float32) / 255.0
    array = np.transpose(array, (2, 0, 1))
    return np.expand_dims(array, axis=0)


def decode_yolo_output(
    output: np.ndarray,
    original_shape: tuple[int, int],
    scale: float,
    pad: tuple[int, int],
    conf_threshold: float = 0.25,
) -> list[tuple[float, float, float, float, float]]:
    """Dekode keluaran YOLO menjadi kotak xyxy+skor pada citra asli.

    Mendukung bentuk umum (1, 4+nc, N) dan (1, N, 4+nc).
    """
    pred = np.asarray(output)
    if pred.ndim != 3:
        raise ValueError(f"Bentuk keluaran YOLO tidak didukung: {pred.shape}")
    if pred.shape[0] != 1:
        pred = pred[:1]

    # Normalisasi ke (N, C). Heuristik: dimensi kanal (4+nc) biasanya kecil.
    a, b = pred.shape[1], pred.shape[2]
    if a > b:
        # kemungkinan (1, N, C)
        pred = pred[0]
    else:
        # kemungkinan (1, C, N)
        pred = np.transpose(pred[0], (1, 0))
    # Fallback jika heuristik salah (N sangat kecil)
    if pred.shape[1] < 5 and pred.shape[0] >= 5:
        pred = pred.T

    if pred.shape[1] < 5:
        return []

    boxes_xywh = pred[:, :4].astype(np.float32)
    class_scores = pred[:, 4:].astype(np.float32)
    if class_scores.size == 0:
        return []
    scores = class_scores.max(axis=1)
    mask = scores >= float(conf_threshold)
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]

    # xywh (tengah) -> xyxy pada ruang letterbox
    x_c, y_c, w, h = boxes_xywh.T
    x1 = x_c - w / 2.0
    y1 = y_c - h / 2.0
    x2 = x_c + w / 2.0
    y2 = y_c + h / 2.0

    pad_x, pad_y = pad
    # Kembalikan ke koordinat citra asli
    x1 = (x1 - pad_x) / max(scale, 1e-6)
    y1 = (y1 - pad_y) / max(scale, 1e-6)
    x2 = (x2 - pad_x) / max(scale, 1e-6)
    y2 = (y2 - pad_y) / max(scale, 1e-6)

    orig_h, orig_w = original_shape
    x1 = np.clip(x1, 0, orig_w - 1)
    y1 = np.clip(y1, 0, orig_h - 1)
    x2 = np.clip(x2, 0, orig_w - 1)
    y2 = np.clip(y2, 0, orig_h - 1)

    hasil: list[tuple[float, float, float, float, float]] = []
    for bx1, by1, bx2, by2, skor in zip(x1, y1, x2, y2, scores):
        if bx2 <= bx1 or by2 <= by1:
            continue
        hasil.append((float(bx1), float(by1), float(bx2), float(by2), float(skor)))
    return hasil


def nms_boxes(
    boxes_xyxy_score: list[tuple[float, float, float, float, float]],
    iou_threshold: float = 0.45,
) -> list[tuple[float, float, float, float, float]]:
    """NMS menggunakan cv2.dnn.NMSBoxes."""
    if not boxes_xyxy_score:
        return []
    boxes = []
    scores = []
    for x1, y1, x2, y2, skor in boxes_xyxy_score:
        boxes.append([int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1))])
        scores.append(float(skor))
    indeks = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=0.0, nms_threshold=float(iou_threshold))
    if indeks is None or len(indeks) == 0:
        return []
    if isinstance(indeks, np.ndarray):
        indeks = indeks.flatten().tolist()
    else:
        indeks = [int(i) for i in indeks]
    return [boxes_xyxy_score[i] for i in indeks if 0 <= i < len(boxes_xyxy_score)]


class YoloOnnxDetector:
    """Pembungkus sesi ONNX Runtime untuk deteksi plat."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        self._session = None
        self._input_name: str | None = None

    def _ensure_session(self):
        if self._session is not None:
            return self._session
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model tidak ditemukan: {self.model_path}")
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - bergantung lingkungan
            raise RuntimeError(
                "onnxruntime belum terpasang. Jalankan `pip install onnxruntime`."
            ) from exc
        self._session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        return self._session

    def detect(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> list[tuple[int, int, int, int, float]]:
        """Deteksi plat dan kembalikan (x, y, w, h, skor) pada citra asli."""
        if image_bgr is None or image_bgr.size == 0:
            return []
        session = self._ensure_session()
        letterboxed, scale, pad = letterbox(image_bgr, INPUT_SIZE)
        input_tensor = _to_nchw_float(letterboxed)
        outputs = session.run(None, {self._input_name: input_tensor})
        if not outputs:
            return []
        # Ambil output pertama yang tampak seperti prediksi deteksi
        pred = outputs[0]
        boxes = decode_yolo_output(
            pred,
            original_shape=image_bgr.shape[:2],
            scale=scale,
            pad=pad,
            conf_threshold=conf,
        )
        boxes = nms_boxes(boxes, iou_threshold=iou)
        hasil: list[tuple[int, int, int, int, float]] = []
        for x1, y1, x2, y2, skor in boxes:
            x, y = int(round(x1)), int(round(y1))
            w = max(1, int(round(x2 - x1)))
            h = max(1, int(round(y2 - y1)))
            hasil.append((x, y, w, h, float(skor)))
        hasil.sort(key=lambda item: item[4], reverse=True)
        return hasil


_DETECTOR_CACHE: dict[str, YoloOnnxDetector] = {}


def get_detector(model_path: Path = DEFAULT_MODEL_PATH) -> YoloOnnxDetector:
    """Ambil detektor cache sederhana per path model."""
    key = str(Path(model_path).resolve())
    det = _DETECTOR_CACHE.get(key)
    if det is None:
        det = YoloOnnxDetector(model_path=Path(model_path))
        _DETECTOR_CACHE[key] = det
    return det


def detect_plates(
    image_bgr: np.ndarray,
    conf: float = 0.25,
    iou: float = 0.45,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> list[tuple[int, int, int, int, float]]:
    """API fungsional deteksi plat.

    Mengembalikan daftar (x, y, w, h, skor) pada koordinat citra asli.
    """
    detector = get_detector(model_path=model_path)
    return detector.detect(image_bgr, conf=conf, iou=iou)
