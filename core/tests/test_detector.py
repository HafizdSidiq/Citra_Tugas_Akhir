"""Tes detektor YOLO ONNX tanpa GPU/model asli."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.detector import (
    decode_yolo_output,
    get_detector_status,
    letterbox,
    nms_boxes,
)


def test_letterbox_menjaga_rasio_dan_padding() -> None:
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    out, scale, (pad_x, pad_y) = letterbox(img, new_size=640)
    assert out.shape == (640, 640, 3)
    assert scale == 640 / 200
    assert pad_x == 0
    assert pad_y == (640 - int(round(100 * scale))) // 2
    # area konten tidak semuanya padding
    assert out[pad_y : pad_y + 320, pad_x : pad_x + 640].sum() == 0


def test_decode_yolo_output_shape_cn() -> None:
    # (1, 5, N) => x,y,w,h,score
    pred = np.zeros((1, 5, 2), dtype=np.float32)
    # box tengah di 320,320 ukuran 100,50 di ruang 640, score 0.9
    pred[0, :, 0] = [320, 320, 100, 50, 0.9]
    pred[0, :, 1] = [320, 320, 100, 50, 0.1]
    boxes = decode_yolo_output(pred, original_shape=(640, 640), scale=1.0, pad=(0, 0), conf_threshold=0.25)
    assert len(boxes) == 1
    x1, y1, x2, y2, score = boxes[0]
    assert abs(score - 0.9) < 1e-5
    assert 269 <= x1 <= 271
    assert 294 <= y1 <= 296
    assert 369 <= x2 <= 371
    assert 344 <= y2 <= 346


def test_decode_yolo_output_shape_nc() -> None:
    pred = np.zeros((1, 2, 5), dtype=np.float32)
    pred[0, 0, :] = [320, 320, 100, 50, 0.8]
    pred[0, 1, :] = [100, 100, 20, 20, 0.2]
    boxes = decode_yolo_output(pred, original_shape=(640, 640), scale=1.0, pad=(0, 0), conf_threshold=0.25)
    assert len(boxes) == 1
    assert abs(boxes[0][4] - 0.8) < 1e-5


def test_nms_boxes_membuang_overlap() -> None:
    boxes = [
        (10, 10, 100, 50, 0.9),
        (12, 12, 102, 52, 0.8),  # overlap tinggi
        (200, 200, 260, 230, 0.7),
    ]
    kept = nms_boxes(boxes, iou_threshold=0.45)
    assert len(kept) == 2
    assert kept[0][4] == 0.9
    assert kept[1][4] == 0.7


def test_status_model_tidak_ada(tmp_path: Path) -> None:
    status = get_detector_status(tmp_path / "missing.onnx", tmp_path / "meta.json")
    assert status.available is False
    assert "tidak ditemukan" in status.message.lower()


def test_detect_plates_tanpa_model(tmp_path: Path) -> None:
    from core.detector import detect_plates

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    try:
        detect_plates(img, model_path=tmp_path / "missing.onnx")
        assert False, "harusnya raise karena model tidak ada"
    except Exception as exc:
        assert "tidak ditemukan" in str(exc).lower() or "not found" in str(exc).lower()


def test_detector_dengan_output_sintetis(tmp_path: Path, monkeypatch) -> None:
    # Buat file model palsu agar status available; mock session ONNX.
    model_path = tmp_path / "plat.onnx"
    model_path.write_bytes(b"fake-onnx")

    class FakeInput:
        name = "images"

    class FakeSession:
        def get_inputs(self):
            return [FakeInput()]

        def run(self, _outputs, feeds):
            assert "images" in feeds
            # output shape (1,5,1) dengan satu deteksi kuat di tengah 640x640
            pred = np.zeros((1, 5, 1), dtype=np.float32)
            pred[0, :, 0] = [320, 320, 200, 80, 0.95]
            return [pred]

    import core.detector as det

    monkeypatch.setattr(det, "_DETECTOR_CACHE", {})
    monkeypatch.setattr(det, "get_detector", lambda model_path=det.DEFAULT_MODEL_PATH: det.YoloOnnxDetector(model_path=model_path))

    detektor = det.YoloOnnxDetector(model_path=model_path)
    monkeypatch.setattr(detektor, "_ensure_session", lambda: FakeSession())
    detektor._input_name = "images"

    img = np.zeros((640, 640, 3), dtype=np.uint8)
    boxes = detektor.detect(img, conf=0.25, iou=0.45)
    assert len(boxes) == 1
    x, y, w, h, skor = boxes[0]
    assert skor > 0.9
    assert w > 0 and h > 0


def test_pipeline_otomatis_fallback_ke_klasik_tanpa_model(tmp_path: Path, monkeypatch) -> None:
    import cv2
    import core.pipeline as pipeline
    from core.pipeline import PipelineParams, process_image

    # Pastikan model default tidak ada dengan menunjuk ke path kosong
    import core.detector as det

    monkeypatch.setattr(det, "DEFAULT_MODEL_PATH", tmp_path / "missing.onnx")
    monkeypatch.setattr(det, "DEFAULT_METADATA_PATH", tmp_path / "missing.json")

    img = np.full((300, 600, 3), 200, dtype=np.uint8)
    result = process_image(img, PipelineParams(localization_method="otomatis"))
    assert result.detection_method == "klasik"
    # status yolo ada, tapi tidak memaksa error
    assert isinstance(result.yolo_status, str)
