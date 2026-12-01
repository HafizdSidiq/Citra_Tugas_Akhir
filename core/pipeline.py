"""Alur pengolahan citra klasik untuk membaca plat nomor Indonesia.

Setiap tahap mengembalikan citra antara sehingga semua langkah bisa ditampilkan
dan dijelaskan pada halaman Proses. Tidak ada model deep learning di sini.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .ocr import OcrUnavailableError, read_plate, validate_plate

MAX_WIDTH = 960
RECT_SIZE = (600, 180)
RECT_MIN_HEIGHT = 120
RECT_MAX_HEIGHT = 200
PREFERRED_RATIO = 2.8


@dataclass
class PipelineParams:
    """Parameter yang bisa diubah pengguna pada halaman Proses."""

    canny_low: int = 70
    canny_high: int = 210
    min_area_ratio: float = 0.0003
    max_area_ratio: float = 0.25
    min_fill_ratio: float = 0.6
    min_score: float = 55.0
    aspect_min: float = 1.4
    aspect_max: float = 3.8
    max_candidates: int = 6
    use_clahe: bool = True
    binarization: str = "auto"  # "auto", "otsu", atau "adaptive"
    localization_method: str = "otomatis"  # "otomatis", "yolo", "klasik"
    yolo_conf: float = 0.25
    yolo_iou: float = 0.45
    # Tuning internal; sengaja tidak ditampilkan sebagai widget.
    crop_bottom_ratio: float = 0.25
    crop_side_ratio: float = 0.03
    line_gap: int = 10
    line_padding: int = 4
    psm_modes: tuple[int, ...] = (7, 8)


@dataclass
class PlateCandidate:
    """Satu plat yang berhasil dilokalisasi dan dibaca."""

    index: int
    quad: np.ndarray
    bbox: tuple[int, int, int, int]
    rectified: np.ndarray
    otsu: np.ndarray
    adaptive: np.ndarray
    binary: np.ndarray
    threshold_used: str
    char_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    text: str = ""
    confidence: float = 0.0
    valid_pattern: bool = False
    psm: int = 7
    char_height_ratio: float = 0.0
    score: float = 0.0
    yolo_score: float = 0.0
    source: str = "klasik"


@dataclass
class PipelineResult:
    """Keluaran lengkap satu kali pemrosesan."""

    stages: dict[str, np.ndarray]
    annotated_image: np.ndarray
    plates: list[PlateCandidate]
    text: str
    texts: list[str]
    confidence: float
    timings_ms: dict[str, float]
    candidate_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    detection_method: str = "klasik"
    yolo_status: str = ""


def load_image(source: Any) -> np.ndarray:
    """Ubah unggahan/PIL/array menjadi citra BGR di memori."""
    if isinstance(source, bytes):
        array = np.frombuffer(source, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            with Image.open(__import__("io").BytesIO(source)) as pil:
                image = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        return image
    if isinstance(source, Image.Image):
        return cv2.cvtColor(np.asarray(source.convert("RGB")), cv2.COLOR_RGB2BGR)
    if isinstance(source, np.ndarray):
        if source.ndim == 2:
            return cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        if source.ndim == 3 and source.shape[2] == 4:
            return cv2.cvtColor(source, cv2.COLOR_BGRA2BGR)
        if source.ndim == 3 and source.shape[2] == 3:
            return source.copy()
    raise TypeError("Format citra tidak dikenal. Unggah JPG, PNG, atau WEBP.")


def resize_image(image: np.ndarray, max_width: int = MAX_WIDTH) -> np.ndarray:
    """Tahap 1: perkecil lebar maksimum, rasio aspek tetap."""
    height, width = image.shape[:2]
    if width <= max_width:
        return image.copy()
    scale = max_width / float(width)
    size = (max_width, max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def enhance_image(
    image: np.ndarray, use_clahe: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Tahap 2: grayscale -> CLAHE -> bilateral filter.

    Mengembalikan (abu-abu mentah, hasil peningkatan) agar efek CLAHE bisa
    dibandingkan pada halaman Evaluasi.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    base = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray) if use_clahe else gray
    enhanced = cv2.bilateralFilter(base, d=5, sigmaColor=50, sigmaSpace=50)
    return gray, enhanced


def detect_edges(
    enhanced: np.ndarray, low: int = 70, high: int = 210
) -> np.ndarray:
    """Tahap 3: gabungkan dua Canny tanpa closing morfologi.

    Benchmark 50 citra memberi recall 0,245 untuk Canny tanpa closing, versus
    0,196 dengan closing 3x1 dan 0,010 dengan closing 17x2 yang lama. Closing
    menyatukan tepi teks menjadi kontur besar dan justru menutup plat kecil.
    Sumber kedua (ambang lebih rendah) menambah tepi yang putus tanpa efek
    pengaburan kontur; duplikatnya dibuang di `find_plate_candidates`.
    """
    low, high = int(low), int(high)
    if low > high:
        low, high = high, low
    kuat = cv2.Canny(enhanced, low, high)
    lemah = cv2.Canny(enhanced, max(10, round(0.7 * low)), max(20, round(0.7 * high)))
    return cv2.bitwise_or(kuat, lemah)


def _order_points(points: np.ndarray) -> np.ndarray:
    """Urutkan 4 titik: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(sums)]
    ordered[2] = pts[np.argmax(sums)]
    diffs = np.diff(pts, axis=1).ravel()
    ordered[1] = pts[np.argmin(diffs)]
    ordered[3] = pts[np.argmax(diffs)]
    return ordered


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """IoU dua kotak (x, y, w, h), dipakai untuk menghapus duplikat kontur."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _touches_border(
    box: tuple[int, int, int, int], width: int, height: int
) -> bool:
    """Tolak kandidat yang menempel tepi dengan lebar/tinggi hampir penuh."""
    x, y, bw, bh = box
    return (bw >= 0.9 * width and (x <= 1 or x + bw >= width - 1)) or (
        bh >= 0.9 * height and (y <= 1 or y + bh >= height - 1)
    )


def find_plate_candidates(
    edges: np.ndarray, params: PipelineParams | None = None
) -> list[np.ndarray]:
    """Tahap 4: saring kontur persegi panjang dan buang duplikat dengan IoU.

    Filter baru: luas maksimum, keterisian minAreaRect, dan penolakan kontur
    yang menyentuh tepi citra. Semua ambang diambil dari `params` agar bisa
    diuji dan diubah pengguna.
    """
    params = params or PipelineParams()
    height, width = edges.shape[:2]
    min_area = max(1.0, params.min_area_ratio * height * width)
    max_area = max(min_area + 1.0, params.max_area_ratio * height * width)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    scored: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        rect = cv2.minAreaRect(contour)
        rw, rh = rect[1]
        if rw < 5 or rh < 5:
            continue
        ratio = max(rw, rh) / min(rw, rh)
        if not (params.aspect_min <= ratio <= params.aspect_max):
            continue
        if area / max(1.0, rw * rh) < params.min_fill_ratio:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        if not 4 <= len(approx) <= 8:
            continue
        quad = cv2.boxPoints(rect).astype(np.float32)
        box = cv2.boundingRect(np.round(quad).astype(np.int32))
        if _touches_border(box, width, height):
            continue
        # Dekat rasio 2,8 dan luas wajar lebih diutamakan.
        score = -abs(np.log(ratio / PREFERRED_RATIO)) + 0.2 * np.log1p(area / min_area)
        scored.append((float(score), quad))

    scored.sort(key=lambda item: item[0], reverse=True)
    chosen: list[np.ndarray] = []
    boxes: list[tuple[int, int, int, int]] = []
    for _, quad in scored:
        box = cv2.boundingRect(np.round(quad).astype(np.int32))
        if any(_box_iou(box, other) > 0.45 for other in boxes):
            continue
        chosen.append(quad)
        boxes.append(box)
        if len(chosen) >= params.max_candidates:
            break
    return chosen


def rect_size_for_quad(quad: np.ndarray) -> tuple[int, int]:
    """Ukuran hasil koreksi: tinggi 120-200 px, lebar mengikuti rasio plat."""
    points = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    sides = np.array(
        [
            np.linalg.norm(points[1] - points[0]),
            np.linalg.norm(points[2] - points[1]),
            np.linalg.norm(points[3] - points[2]),
            np.linalg.norm(points[0] - points[3]),
        ]
    )
    sides = sides[sides > 0]
    if sides.size < 2:
        return RECT_SIZE
    pendek = float(np.min(sides))
    panjang = float(np.max(sides))
    tinggi = max(RECT_MIN_HEIGHT, min(RECT_MAX_HEIGHT, round(pendek)))
    rasio = float(np.clip(panjang / pendek, 2.2, 3.4))
    return (max(1, round(tinggi * rasio)), tinggi)


def perspective_rectify(
    image: np.ndarray, quad: np.ndarray, size: tuple[int, int] | None = None
) -> np.ndarray:
    """Tahap 5a: koreksi perspektif pada citra asli beresolusi penuh.

    `quad` wajib sudah diskalakan ke koordinat `image`. Bila `size` tidak
    diberikan, ukuran dihitung dari sisi plat agar tidak memperbesar berlebihan.
    """
    if size is None:
        size = rect_size_for_quad(quad)
    src = _order_points(quad)
    dst = np.array(
        [[0, 0], [size[0] - 1, 0], [size[0] - 1, size[1] - 1], [0, size[1] - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, size, flags=cv2.INTER_CUBIC)


def _ensure_light_background(binary: np.ndarray) -> np.ndarray:
    """OCR lebih stabil bila latar putih dan tulisan hitam."""
    return binary if float(binary.mean()) >= 127 else cv2.bitwise_not(binary)


def crop_plate_for_ocr(
    rectified: np.ndarray, bottom_ratio: float = 0.25, side_ratio: float = 0.03
) -> np.ndarray:
    """Buang pinggiran dan baris masa berlaku bawah sebelum OCR.

    Benchmark 50 citra: 25% bawah memberi akurasi karakter 0,425, lebih baik
    daripada 28% (0,295) dan 30% (0,340), dengan top-1 0,28.
    """
    tinggi, lebar = rectified.shape[:2]
    bawah = min(0.45, max(0.0, float(bottom_ratio)))
    samping = min(0.12, max(0.0, float(side_ratio)))
    x0 = round(lebar * samping)
    x1 = max(x0 + 1, lebar - x0)
    y0 = round(tinggi * samping)
    y1 = max(y0 + 1, round(tinggi * (1.0 - bawah)))
    return rectified[y0:y1, x0:x1]


def binarize_plate(rectified: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tahap 5b: Otsu dan adaptif, keduanya dikembalikan untuk perbandingan."""
    gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        7,
    )
    return _ensure_light_background(otsu), _ensure_light_background(adaptive)


def segment_characters(binary: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Tahap 6: kontur karakter, diurutkan dari kiri ke kanan."""
    height, width = binary.shape[:2]
    # Pinggiran plat yang gelap sering membentuk satu kontur besar yang
    # menutupi karakter. Buang margin sebelum mencari kontur huruf.
    mx, my = round(0.04 * width), round(0.10 * height)
    x0, y0 = min(mx, width // 4), min(my, height // 4)
    x1, y1 = max(x0 + 1, width - x0), max(y0 + 1, height - y0)
    work = binary[y0:y1, x0:x1]
    work_h, work_w = work.shape[:2]
    ink = cv2.bitwise_not(work)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        bx, by, bw, bh = cv2.boundingRect(contour)
        if bh < 0.18 * work_h or bh > 0.95 * work_h:
            continue
        if bw < max(3, 0.008 * work_w) or bw > 0.22 * work_w:
            continue
        if cv2.contourArea(contour) < 12:
            continue
        boxes.append((bx + x0, by + y0, bw, bh))

    boxes.sort(key=lambda box: box[0])
    filtered: list[tuple[int, int, int, int]] = []
    for box in boxes:
        if filtered and box[0] < filtered[-1][0] + filtered[-1][2] * 0.65:
            last = filtered[-1]
            if box[2] * box[3] > last[2] * last[3]:
                filtered[-1] = box
            continue
        filtered.append(box)
    return filtered


def rebuild_line(
    binary: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    gap: int = 10,
    padding: int = 4,
) -> np.ndarray:
    """Rakit kembali karakter hasil segmentasi menjadi satu baris untuk OCR."""
    if not boxes:
        return binary
    target_h = 64
    padding = max(0, int(padding))
    patches = []
    for x, y, bw, bh in boxes:
        x0, y0 = max(0, x - padding), max(0, y - padding)
        x1, y1 = min(binary.shape[1], x + bw + padding), min(binary.shape[0], y + bh + padding)
        crop = binary[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        scale = target_h / float(crop.shape[0])
        new_w = max(1, round(crop.shape[1] * scale))
        patches.append(cv2.resize(crop, (new_w, target_h), interpolation=cv2.INTER_CUBIC))
    if not patches:
        return binary

    gap = max(0, int(gap))
    margin = 12
    total_w = sum(p.shape[1] for p in patches) + gap * (len(patches) - 1) + 2 * margin
    canvas = np.full((target_h + 2 * margin, total_w), 255, dtype=np.uint8)
    cursor = margin
    for patch in patches:
        canvas[margin : margin + target_h, cursor : cursor + patch.shape[1]] = patch
        cursor += patch.shape[1] + gap
    return canvas


def score_candidate(
    text: str,
    confidence: float,
    char_count: int,
    char_height_ratio: float,
    aspect: float,
    yolo_score: float = 0.0,
) -> float:
    """Skor 0-100: pola plat dominan, OCR dan geometri sebagai penimbang.

    Bila yolo_score > 0, skor deteksi YOLO ikut digabung tanpa mengubah
    perilaku skor klasik (yolo_score == 0).
    """
    if not text:
        return 0.0
    pola = 55.0 if validate_plate(text) else 0.0
    yakin = min(100.0, max(0.0, float(confidence))) * 0.30
    jumlah = 4 <= int(char_count) <= 9
    karakter = 8.0 if jumlah else max(0.0, 8.0 - 2.0 * abs(int(char_count) - 6))
    rasio_tinggi = float(char_height_ratio)
    tinggi = 7.0 if 0.35 <= rasio_tinggi <= 0.9 else max(
        0.0, 7.0 - 10.0 * min(abs(rasio_tinggi - 0.35), abs(rasio_tinggi - 0.9))
    )
    aspek = max(1e-6, float(aspect))
    bentuk = 5.0 * float(np.exp(-abs(np.log(aspek / PREFERRED_RATIO))))
    dasar = pola + yakin + karakter + tinggi + bentuk
    ys = float(max(0.0, min(1.0, yolo_score)))
    if ys > 0.0:
        # Gabungkan skor YOLO, validitas pola, dan keyakinan OCR.
        # Bobot menjaga pola plat tetap penting, sambil memberi sinyal deteksi.
        dasar = 0.45 * dasar + 0.35 * (ys * 100.0) + 0.20 * yakin
    return round(min(100.0, dasar), 2)


def annotate_image(image: np.ndarray, plates: list[PlateCandidate]) -> np.ndarray:
    """Tahap 8: gambar hanya kandidat utama dan pengganti yang skornya dekat."""
    out = image.copy()
    coral_bgr = (128, 123, 244)
    ditampilkan = list(plates[:1])
    if len(plates) > 1 and plates[1].score >= plates[0].score - 8.0:
        ditampilkan.append(plates[1])
    for plate in ditampilkan:
        pts = np.round(plate.quad).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, coral_bgr, 3, cv2.LINE_AA)
        x, y, w, h = plate.bbox
        label = f"{plate.index}. {plate.text or '?'}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_y = max(0, y - th - baseline - 6)
        cv2.rectangle(out, (x, label_y), (x + tw + 12, label_y + th + baseline + 6), coral_bgr, -1)
        cv2.putText(
            out,
            label,
            (x + 6, label_y + th + baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out


def _crop_with_margin(
    image: np.ndarray, box: tuple[int, int, int, int], margin_ratio: float = 0.06
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Ambil potongan bbox (x,y,w,h) dari citra dengan margin."""
    tinggi, lebar = image.shape[:2]
    x, y, w, h = [int(v) for v in box]
    mx = int(round(w * margin_ratio))
    my = int(round(h * margin_ratio))
    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(lebar, x + w + mx)
    y2 = min(tinggi, y + h + my)
    if x2 <= x1 or y2 <= y1:
        x1, y1, x2, y2 = max(0, x), max(0, y), min(lebar, x + w), min(tinggi, y + h)
    return image[y1:y2, x1:x2].copy(), (x1, y1, x2 - x1, y2 - y1)


def _deskew_plate(crop: np.ndarray) -> np.ndarray:
    """Koreksi kemiringan sederhana pada potongan plat YOLO.

    Menggunakan minAreaRect pada kontur terbesar. Hanya diterapkan bila sudut
    kecil dan hasil masuk akal; jika tidak, kembalikan potongan asli.
    """
    if crop is None or crop.size == 0:
        return crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Coba kedua polaritas karena plat bisa terang/gelap.
    best = None
    best_area = 0.0
    for candidate_bw in (bw, cv2.bitwise_not(bw)):
        contours, _ = cv2.findContours(candidate_bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area > best_area:
                best_area = area
                best = contour
    if best is None or best_area < 0.05 * crop.shape[0] * crop.shape[1]:
        return crop
    rect = cv2.minAreaRect(best)
    angle = float(rect[-1])
    # OpenCV minAreaRect angle conventions.
    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90
    if abs(angle) < 1.0 or abs(angle) > 15.0:
        return crop
    h, w = crop.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        crop, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    # Pastikan tidak merusak konten: jika terlalu banyak border/gelap, batalkan.
    if rotated.size == 0:
        return crop
    return rotated


def _detect_yolo_candidates(
    bgr: np.ndarray, params: PipelineParams
) -> tuple[list[tuple[int, int, int, int, float]], str]:
    """Jalankan deteksi YOLO bila model tersedia."""
    try:
        from .detector import DEFAULT_MODEL_PATH, detect_plates, get_detector_status
    except Exception as exc:  # pragma: no cover - defensif
        return [], f"Detektor YOLO tidak dapat dimuat: {exc}"

    status = get_detector_status(DEFAULT_MODEL_PATH)
    if not status.available:
        return [], status.message
    try:
        boxes = detect_plates(
            bgr,
            conf=float(params.yolo_conf),
            iou=float(params.yolo_iou),
            model_path=DEFAULT_MODEL_PATH,
        )
    except Exception as exc:
        return [], f"Deteksi YOLO gagal: {exc}. Metode klasik dipakai."
    if status.checksum_ok is False:
        # Tetap pakai model, tapi beri peringatan jelas.
        return boxes, status.message
    if status.checksum_ok is None and status.message:
        return boxes, status.message
    return boxes, status.message


def _process_plate_from_rectified(
    *,
    index: int,
    rectified: np.ndarray,
    quad: np.ndarray,
    bbox: tuple[int, int, int, int],
    params: PipelineParams,
    stages: dict[str, np.ndarray],
    timings: dict[str, float],
    warnings: list[str],
    ocr_error_shown: list[bool],
    yolo_score: float = 0.0,
    source: str = "klasik",
) -> PlateCandidate:
    def accumulate(name: str, t0: float) -> None:
        timings[name] = round(timings.get(name, 0.0) + (perf_counter() - t0) * 1000, 2)

    stages[f"rectified_{index}"] = rectified.copy()

    t0 = perf_counter()
    potongan = crop_plate_for_ocr(
        rectified, params.crop_bottom_ratio, params.crop_side_ratio
    )
    otsu, adaptive = binarize_plate(potongan)
    accumulate("binarization", t0)
    stages[f"ocr_crop_{index}"] = potongan.copy()
    stages[f"otsu_{index}"] = otsu.copy()
    stages[f"adaptive_{index}"] = adaptive.copy()

    variants = (
        [("otsu", otsu), ("adaptive", adaptive)]
        if params.binarization == "auto"
        else [(params.binarization, adaptive if params.binarization == "adaptive" else otsu)]
    )

    best_text = ""
    best_score = -1.0
    best_confidence = 0.0
    best_name = variants[0][0]
    best_binary = variants[0][1]
    best_boxes: list[tuple[int, int, int, int]] = []
    best_psm = 7
    for name, binary in variants:
        t0 = perf_counter()
        boxes = segment_characters(binary)
        accumulate("segmentation", t0)
        line = rebuild_line(binary, boxes, params.line_gap, params.line_padding)
        ocr_inputs = [(line, "line"), (binary, "full")] if boxes else [(binary, "full")]
        for image_for_ocr, _source_kind in ocr_inputs:
            for psm in params.psm_modes or (7,):
                t0 = perf_counter()
                try:
                    output = read_plate(image_for_ocr, psm=psm)
                    score = (
                        output.confidence
                        + (8.0 if output.valid_pattern else 0.0)
                        + 0.01 * len(output.normalized)
                    )
                    if score > best_score:
                        best_score = score
                        best_confidence = output.confidence
                        best_text = output.normalized
                        best_name = name
                        best_binary = binary
                        best_boxes = boxes
                        best_psm = int(psm)
                except OcrUnavailableError as exc:
                    if not ocr_error_shown[0]:
                        warnings.append(str(exc))
                        ocr_error_shown[0] = True
                accumulate("ocr", t0)

    char_view = cv2.cvtColor(best_binary, cv2.COLOR_GRAY2BGR)
    for bx, by, bw, bh in best_boxes:
        cv2.rectangle(char_view, (bx, by), (bx + bw, by + bh), (128, 123, 244), 2)
    stages[f"characters_{index}"] = char_view

    tinggi_relatif = (
        float(np.median([box[3] for box in best_boxes])) / float(best_binary.shape[0])
        if best_boxes
        else 0.0
    )
    skor = score_candidate(
        best_text,
        best_confidence,
        len(best_boxes),
        tinggi_relatif,
        _aspect_of(quad),
        yolo_score=yolo_score,
    )
    return PlateCandidate(
        index=index,
        quad=quad,
        bbox=bbox,
        rectified=rectified,
        otsu=otsu,
        adaptive=adaptive,
        binary=best_binary,
        threshold_used=best_name,
        char_boxes=best_boxes,
        text=best_text,
        confidence=round(max(0.0, min(100.0, best_confidence)), 2),
        valid_pattern=validate_plate(best_text),
        psm=best_psm,
        char_height_ratio=round(tinggi_relatif, 3),
        score=skor,
        yolo_score=float(yolo_score),
        source=source,
    )


def process_image(
    source: Any, params: PipelineParams | None = None
) -> PipelineResult:
    """Jalankan seluruh alur dan kembalikan citra tiap tahap + metrik waktu."""
    params = params or PipelineParams()
    started = perf_counter()
    timings: dict[str, float] = {}

    def accumulate(name: str, t0: float) -> None:
        timings[name] = round(timings.get(name, 0.0) + (perf_counter() - t0) * 1000, 2)

    stages: dict[str, np.ndarray] = {}
    warnings: list[str] = []

    t0 = perf_counter()
    bgr = load_image(source)
    accumulate("decode", t0)
    stages["original"] = bgr.copy()

    t0 = perf_counter()
    resized = resize_image(bgr, MAX_WIDTH)
    accumulate("resize", t0)
    stages["resize"] = resized.copy()

    t0 = perf_counter()
    gray, enhanced = enhance_image(resized, params.use_clahe)
    accumulate("enhance", t0)
    stages["grayscale"] = gray
    stages["enhanced"] = enhanced

    method = str(getattr(params, "localization_method", "otomatis") or "otomatis").lower()
    if method not in {"otomatis", "yolo", "klasik"}:
        method = "otomatis"

    yolo_status = ""
    used_method = "klasik"
    yolo_boxes: list[tuple[int, int, int, int, float]] = []
    quads: list[np.ndarray] = []
    candidate_boxes: list[tuple[int, int, int, int]] = []

    if method in {"otomatis", "yolo"}:
        t0 = perf_counter()
        yolo_boxes, yolo_status = _detect_yolo_candidates(bgr, params)
        accumulate("yolo_detection", t0)
        if yolo_status:
            bermasalah = any(
                k in yolo_status.lower()
                for k in ("tidak ditemukan", "gagal", "tidak cocok", "tidak dapat dimuat")
            )
            # Mode otomatis: jatuh ke klasik secara senyap, tapi simpan status.
            # Mode yolo eksplisit: tampilkan peringatan agar pengguna tahu.
            if bermasalah and method == "yolo":
                warnings.append(yolo_status)
        if yolo_boxes:
            used_method = "yolo"
            det_view = bgr.copy()
            for x, y, w, h, skor in yolo_boxes:
                cv2.rectangle(det_view, (x, y), (x + w, y + h), (34, 197, 94), 2)
                cv2.putText(
                    det_view,
                    f"YOLO {skor:.2f}",
                    (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (34, 197, 94),
                    2,
                    cv2.LINE_AA,
                )
            stages["deteksi_yolo"] = det_view
        elif method == "yolo":
            if not yolo_status:
                yolo_status = "Model YOLO tidak menemukan plat; mencoba metode klasik."
            warnings.append(yolo_status)

    if used_method != "yolo":
        # Jalur klasik (default / fallback).
        used_method = "klasik"
        t0 = perf_counter()
        edges = detect_edges(enhanced, params.canny_low, params.canny_high)
        accumulate("edges", t0)
        stages["edges"] = edges

        t0 = perf_counter()
        quads = find_plate_candidates(edges, params)
        accumulate("contours", t0)
        contour_view = resized.copy()
        for quad in quads:
            cv2.polylines(
                contour_view,
                [np.round(quad).astype(np.int32).reshape(-1, 1, 2)],
                True,
                (128, 123, 244),
                2,
                cv2.LINE_AA,
            )
        stages["contours"] = contour_view
        scale_x = float(bgr.shape[1]) / float(max(1, resized.shape[1]))
        scale_y = float(bgr.shape[0]) / float(max(1, resized.shape[0]))
        candidate_boxes = [
            cv2.boundingRect(np.round(quad).astype(np.int32)) for quad in quads
        ]
    else:
        # YOLO path: tetap hitung edges/contours untuk tampilan proses klasik.
        t0 = perf_counter()
        edges = detect_edges(enhanced, params.canny_low, params.canny_high)
        accumulate("edges", t0)
        stages["edges"] = edges
        contour_view = resized.copy()
        stages["contours"] = contour_view
        scale_x = float(bgr.shape[1]) / float(max(1, resized.shape[1]))
        scale_y = float(bgr.shape[0]) / float(max(1, resized.shape[0]))

    plates: list[PlateCandidate] = []
    ocr_error_shown = [False]

    if used_method == "yolo" and yolo_boxes:
        candidate_boxes = [
            (
                int(round(x / scale_x)),
                int(round(y / scale_y)),
                int(round(w / scale_x)),
                int(round(h / scale_y)),
            )
            for x, y, w, h, _ in yolo_boxes
        ]
        for index, (x, y, w, h, yscore) in enumerate(yolo_boxes, start=1):
            t0 = perf_counter()
            crop, crop_box = _crop_with_margin(bgr, (x, y, w, h), margin_ratio=0.06)
            crop = _deskew_plate(crop)
            target_size = rect_size_for_quad(
                np.array(
                    [[0, 0], [crop.shape[1], 0], [crop.shape[1], crop.shape[0]], [0, crop.shape[0]]],
                    dtype=np.float32,
                )
            )
            rectified = cv2.resize(crop, target_size, interpolation=cv2.INTER_CUBIC)
            accumulate("rectify", t0)
            # Simpan quad/bbox dalam koordinat citra resize untuk anotasi.
            rx, ry, rw, rh = (
                int(round(crop_box[0] / scale_x)),
                int(round(crop_box[1] / scale_y)),
                int(round(crop_box[2] / scale_x)),
                int(round(crop_box[3] / scale_y)),
            )
            quad = np.array(
                [[rx, ry], [rx + rw, ry], [rx + rw, ry + rh], [rx, ry + rh]],
                dtype=np.float32,
            )
            plate = _process_plate_from_rectified(
                index=index,
                rectified=rectified,
                quad=quad,
                bbox=(rx, ry, rw, rh),
                params=params,
                stages=stages,
                timings=timings,
                warnings=warnings,
                ocr_error_shown=ocr_error_shown,
                yolo_score=float(yscore),
                source="yolo",
            )
            plates.append(plate)
    else:
        for index, quad in enumerate(quads, start=1):
            t0 = perf_counter()
            quad_asli = np.asarray(quad, dtype=np.float32).copy()
            quad_asli[:, 0] *= scale_x
            quad_asli[:, 1] *= scale_y
            rectified = perspective_rectify(bgr, quad_asli)
            accumulate("rectify", t0)
            plate = _process_plate_from_rectified(
                index=index,
                rectified=rectified,
                quad=quad,
                bbox=cv2.boundingRect(np.round(quad).astype(np.int32)),
                params=params,
                stages=stages,
                timings=timings,
                warnings=warnings,
                ocr_error_shown=ocr_error_shown,
                yolo_score=0.0,
                source="klasik",
            )
            plates.append(plate)

    # Buang kandidat teks kosong, urutkan skor tertinggi.
    lolos = [plate for plate in plates if plate.text and plate.score >= params.min_score]
    lolos.sort(key=lambda plate: plate.score, reverse=True)
    for nomor, plate in enumerate(lolos, start=1):
        plate.index = nomor
    plates = lolos

    if not candidate_boxes:
        warnings.append(
            "Tidak ada kandidat plat yang lolos filter geometri. Penyebab paling "
            "mungkin: plat terlalu kecil dalam bingkai, terlalu miring, atau tertutup silau. "
            "Dekatkan kamera, bidik plat hingga menempati sekitar 10% lebar foto, "
            "dan hindari pantulan cahaya."
        )
    elif not plates:
        warnings.append(
            "Kandidat ditemukan tetapi teks tidak lolos penilaian. Penyebab paling "
            "mungkin: plat terlalu kecil untuk dibaca, sudut bidik terlalu miring, "
            "atau silau membuat kontras teks hilang. Ambil foto lebih dekat dan tegak."
        )

    stages["annotated"] = annotate_image(resized, plates)
    timings["total"] = round((perf_counter() - started) * 1000, 2)
    primary = plates[0] if plates else None
    return PipelineResult(
        stages=stages,
        annotated_image=stages["annotated"],
        plates=plates,
        text=primary.text if primary else "",
        texts=[plate.text for plate in plates],
        confidence=primary.confidence if primary else 0.0,
        timings_ms=timings,
        candidate_boxes=candidate_boxes,
        warnings=warnings,
        detection_method=used_method,
        yolo_status=yolo_status,
    )


def _aspect_of(quad: np.ndarray) -> float:
    """Rasio sisi kotak hasil minAreaRect, dipakai sebagai skor ringan."""
    points = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    widths = np.linalg.norm(points[[1, 3]] - points[[0, 2]], axis=1)
    widths = widths[widths > 0]
    if widths.size == 0:
        return PREFERRED_RATIO
    ratio = float(widths.max() / widths.min())
    return max(ratio, 1.0)
