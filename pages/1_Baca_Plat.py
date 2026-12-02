"""Baca Plat: tiga kartu berurutan dari pemilihan foto hingga hasil."""

from __future__ import annotations

import hashlib
import time

import pandas as pd
import streamlit as st

from core.dataset import DatasetError, dataset_status, gallery_items, get_image_bytes
from core.pipeline import PipelineParams, process_image
from ui.components import (
    append_history,
    mark_intro_done,
    page_header,
    parameter_widgets,
    performance_from_result,
    render_copy_button,
    render_empty_state,
    render_failure_card,
    render_image_card,
    render_plate_headline,
    render_scan_overlay,
    render_summary_card,
)

PRESET = {
    "Standar": {
        "canny_low": 70,
        "canny_high": 210,
        "min_area": 0.0003,
        "max_area": 0.25,
        "min_score": 55,
        "aspect_min": 1.4,
        "aspect_max": 3.8,
        "use_clahe": True,
        "binarization": "auto",
    },
    "Foto malam": {
        "canny_low": 50,
        "canny_high": 150,
        "min_area": 0.0003,
        "max_area": 0.25,
        "min_score": 40,
        "aspect_min": 1.4,
        "aspect_max": 3.8,
        "use_clahe": True,
        "binarization": "adaptive",
    },
    "Plat miring": {
        "canny_low": 60,
        "canny_high": 180,
        "min_area": 0.0002,
        "max_area": 0.35,
        "min_score": 40,
        "aspect_min": 1.4,
        "aspect_max": 4.2,
        "use_clahe": True,
        "binarization": "auto",
    },
}

TAHAPAN_TAMPIL = [
    ("deteksi_yolo", "Deteksi YOLO", "Model YOLO mendeteksi kotak plat pada citra asli (bila dipakai)."),
    ("resize", "Perkecil citra", "Deteksi memakai citra maksimal 960 px dengan rasio tetap."),
    ("grayscale", "Ubah ke abu-abu", "Warna dihapus agar kontras teks lebih mudah diukur."),
    ("enhanced", "Perkuat kontras", "CLAHE dan filter bilateral menaikkan kontras sekaligus menekan noise."),
    ("edges", "Temukan tepi", "Dua ambang Canny digabung tanpa closing agar tepi plat tidak melebur."),
    ("contours", "Pilih kontur plat", "Kontur disaring memakai rasio, luas minimum/maksimum, dan keterisian."),
    ("rectified_1", "Luruskan plat", "Quad dari deteksi diskalakan ke citra asli lalu diluruskan."),
    ("ocr_crop_1", "Pangkas plat", "Pinggiran dan baris bawah dibuang sebelum OCR."),
    ("otsu_1", "Binerisasi", "Plat diubah ke hitam putih dengan Otsu atau ambang adaptif."),
    ("characters_1", "Segmentasi karakter", "Karakter dipisahkan dari kiri ke kanan sebelum dibaca OCR."),
]


@st.cache_data(show_spinner=False)
def _proses_tersimpan(digest: str, kunci_params: tuple, payload: bytes):
    """Jalankan pipeline sekali per kombinasi citra dan parameter."""
    del digest  # sudah menjadi bagian kunci cache
    return process_image(payload, PipelineParams(**dict(kunci_params)))


def _terapkan_preset() -> None:
    """Salin nilai preset ke widget sebelum widget dibuat."""
    nilai = PRESET[st.session_state["preset_baca"]]
    for kunci, isi in nilai.items():
        st.session_state[kunci] = isi


def _terjemah_pesan(pesan: str) -> str:
    """Samakan istilah luaran core dengan bahasa antarmuka."""
    return str(pesan).replace("miss", "luput")


with st.container(border=True, key="kartu_baca"):
    page_header(
        "Baca Plat",
        "Pilih foto, atur pengolahan, lalu baca platnya. Pemrosesan berjalan "
        "hanya ketika tombol Baca plat ditekan.",
    )

    # -------------------------------------------------- 1. Pilih foto
    st.subheader("1 · Pilih foto")
    tab_unggah, tab_contoh = st.tabs(["Unggah", "Contoh dataset"])

    with tab_unggah:
        unggahan = st.file_uploader(
            "Pilih berkas foto kendaraan (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="unggahan_foto",
        )
        if unggahan is not None:
            st.session_state["sumber_bytes"] = unggahan.getvalue()
            st.session_state["sumber_nama"] = unggahan.name
            st.session_state["sumber_jenis"] = "Unggah"
        else:
            st.caption(
                "Belum ada foto. Pilih berkas di area ini atau buka tab Contoh dataset."
            )

    with tab_contoh:
        if st.button("Muat 24 contoh dari Kaggle", key="muat_galeri"):
            st.session_state["galeri_dimuat"] = True
        if st.session_state.get("galeri_dimuat"):
            status = dataset_status()
            if not status["available"]:
                render_failure_card(
                    status["message"]
                    + " Galeri dinonaktifkan sementara; unggah foto lokal tetap berfungsi."
                )
            else:
                st.caption(
                    "Klik thumbnail untuk memilih contoh. Unduhan terjadi setelah "
                    "tombol ditekan, bukan saat halaman dimuat."
                )
                contoh = gallery_items(42, 24)
                kolom = st.columns(4)
                for indeks, item in enumerate(contoh):
                    with kolom[indeks % 4]:
                        try:
                            data = get_image_bytes(item["image_path"])
                        except DatasetError:
                            st.caption(f"{item['label']}: gagal dimuat")
                            continue
                        st.markdown('<div class="gallery-item">', unsafe_allow_html=True)
                        st.image(data, width="stretch")
                        st.markdown("</div>", unsafe_allow_html=True)
                        if st.button(
                            item["label"],
                            key=f"pilih_{item['label']}",
                            width="stretch",
                        ):
                            st.session_state["contoh_terpilih"] = item
                            st.session_state["sumber_bytes"] = data
                            st.session_state["sumber_nama"] = item["label"] + ".jpg"
                            st.session_state["sumber_jenis"] = "Contoh dataset"
                terpilih = st.session_state.get("contoh_terpilih")
                if terpilih:
                    st.caption(
                        f"Contoh terpilih: **{terpilih['label']}**. "
                        "Lanjut ke langkah 3 lalu tekan Baca plat."
                    )
        else:
            render_empty_state(
                "Galeri belum dimuat",
                "Tombol di atas mengambil 24 contoh hanya saat Anda membuka pilihan ini.",
            )

    sumber_bytes = st.session_state.get("sumber_bytes")
    sumber_nama = str(st.session_state.get("sumber_nama", ""))
    if sumber_bytes is not None:
        st.caption(f"Sumber aktif: **{sumber_nama}**")
        pratinjau, _ruang = st.columns([1, 1])
        with pratinjau:
            st.image(sumber_bytes, caption=sumber_nama, width="stretch")

    tombol_baca = st.button(
        "Baca plat",
        type="primary",
        width="stretch",
        disabled=sumber_bytes is None,
        key="tombol_baca",
    )
    if sumber_bytes is not None:
        st.caption(
            "Tombol ini memproses foto di atas dengan pengaturan yang sedang aktif."
        )

    # ----------------------------------------------------- 2. Atur
    st.subheader("2 · Atur")
    st.selectbox(
        "Preset pengolahan",
        list(PRESET),
        key="preset_baca",
        on_change=_terapkan_preset,
        help="Preset mengisi slider di bawah. Anda masih bisa mengubahnya sendiri.",
    )
    params = parameter_widgets()

    # ---------------------------------------------------- 3. Hasil
    st.subheader("3 · Hasil")
    st.caption(
        "Hasil muncul di sini setelah tombol Baca plat ditekan. Citra dan parameter "
        "yang sama disimpan sementara agar tidak dihitung ulang."
    )
    if tombol_baca:
        if sumber_bytes is None:
            render_failure_card(
                "Belum ada citra yang dipilih. Pilih foto pada Langkah 1 atau "
                "muat contoh dataset, lalu tekan Baca plat kembali."
            )
        else:
            render_scan_overlay()
            progress = st.progress(0.0, text="Menyiapkan citra…")
            kunci_params = tuple(sorted(vars(params).items()))
            digest = hashlib.sha256(sumber_bytes).hexdigest()
            try:
                with st.status("Membaca plat…", expanded=True) as status:
                    hasil = _proses_tersimpan(digest, kunci_params, sumber_bytes)
                    for indeks, (_, judul, _) in enumerate(TAHAPAN_TAMPIL, start=1):
                        status.write(f"{indeks}. {judul}")
                        progress.progress(
                            indeks / len(TAHAPAN_TAMPIL),
                            text=f"Tahap {indeks} dari {len(TAHAPAN_TAMPIL)}: {judul}",
                        )
                        time.sleep(0.03)
                    status.update(label="Pembacaan selesai", state="complete", expanded=False)
                st.session_state["result"] = hasil
                append_history(hasil.text or "?", hasil.confidence)
            except Exception as exc:
                render_failure_card(
                    "Pemrosesan tidak berhasil. Periksa berkas Tesseract dan format "
                    f"citra, lalu coba lagi. Rincian: {exc}"
                )

    result = st.session_state.get("result")
    if result is None:
        render_empty_state(
            "Hasil belum tersedia",
            "Pilih foto pada Langkah 1, lalu tekan tombol Baca plat.",
        )
    else:
        if result.text:
            utama = result.plates[0]
            render_plate_headline(
                result.text, result.confidence, len(result.plates), skor=utama.score
            )
            render_copy_button(result.text)
        else:
            render_failure_card(
                "Plat belum terbaca. Penyebabnya bisa plat terlalu kecil di bingkai, "
                "sudut bidik terlalu miring, atau silau pada permukaan plat. Dekatkan "
                "kamera dan bidik tegak, lalu coba lagi."
            )

        render_image_card(
            result.annotated_image,
            "Citra dengan kotak plat terdeteksi",
            css_class="result-card",
        )

        for amaran in result.warnings:
            render_failure_card(_terjemah_pesan(amaran))
        status_yolo = str(getattr(result, "yolo_status", "") or "").strip()
        if status_yolo and status_yolo not in result.warnings:
            if "tidak ditemukan" in status_yolo.lower():
                render_info_card("Model YOLO", status_yolo + " Metode klasik dipakai.")
            else:
                st.caption(f"Status YOLO: {status_yolo}")

        if len(result.plates) > 1:
            with st.expander("Kandidat lain", expanded=False):
                baris = [
                    {
                        "Plat": plate.index,
                        "Teks": plate.text or "—",
                        "Skor": plate.score,
                        "Keyakinan (%)": plate.confidence,
                        "Pola valid": "Ya" if plate.valid_pattern else "Tidak",
                        "PSM": plate.psm,
                        "Binerisasi": plate.threshold_used,
                        "Karakter": len(plate.char_boxes),
                    }
                    for plate in result.plates[1:]
                ]
                st.dataframe(pd.DataFrame(baris), hide_index=True, width="stretch")
                st.caption(
                    "Hanya kandidat utama dan satu alternatif dengan skor terdekat "
                    "yang digambar pada citra di atas."
                )

        tab_tahapan, tab_waktu = st.tabs(["Tahapan", "Waktu"])
        with tab_tahapan:
            metode = getattr(result, "detection_method", "klasik")
            st.caption(
                f"Metode lokalisasi: **{metode}**. Tahap pengolahan ditampilkan per langkah."
            )
            tersedia = {
                kunci: gambar
                for kunci, gambar in result.stages.items()
                if not any(kunci.endswith(f"_{i}") for i in range(2, 7))
            }
            tahap_ada = [(k, j, p) for k, j, p in TAHAPAN_TAMPIL if k in tersedia]
            for pasangan in range(0, len(tahap_ada), 2):
                kiri, kanan = st.columns(2)
                for kolom, (kunci, judul, penjelasan) in zip(
                    (kiri, kanan), tahap_ada[pasangan : pasangan + 2]
                ):
                    with kolom:
                        gambar = tersedia.get(kunci)
                        render_image_card(
                            gambar,
                            f"{judul} — {penjelasan}",
                            delay_ms=pasangan * 90,
                        )
        with tab_waktu:
            waktu = pd.DataFrame(
                [
                    {"Tahap": nama, "Waktu (ms)": nilai}
                    for nama, nilai in result.timings_ms.items()
                ]
            )
            st.dataframe(waktu, hide_index=True, width="stretch")

        render_summary_card(
            performance_from_result(result),
            note="Ringkasan ini muncul hanya setelah ada hasil pembacaan.",
        )

# ------------------------------------------------ Verifikasi / Feedback
st.divider()
st.subheader("Verifikasi hasil")
st.caption(
    "Konfirmasi hasil bacaan. Jika salah, koreksi teks/box dan simpan sebagai feedback "
    "untuk evaluasi atau retraining di luar aplikasi."
)

result = st.session_state.get("result")
if result is None:
    st.info("Belum ada hasil untuk diverifikasi. Jalankan Baca plat terlebih dulu.")
else:
    import cv2
    import numpy as np
    from core.feedback import feedback_stats, save_feedback
    from core.detector import get_detector_status, DEFAULT_MODEL_PATH, DEFAULT_METADATA_PATH

    status_verif = st.radio(
        "Apakah hasil plat sudah benar?",
        ["Belum diverifikasi", "Benar", "Salah"],
        horizontal=True,
        key="verif_status",
    )

    asli = result.stages.get("original")
    resize = result.stages.get("resize", asli)
    sx = float(asli.shape[1]) / float(max(1, resize.shape[1]))
    sy = float(asli.shape[0]) / float(max(1, resize.shape[0]))

    def _to_orig(box):
        x, y, w, h = [int(v) for v in box]
        return [int(round(x * sx)), int(round(y * sy)), int(round(w * sx)), int(round(h * sy))]

    kandidat_boxes = []
    kandidat_labels = []
    for p in result.plates:
        b = _to_orig(p.bbox)
        kandidat_boxes.append(b)
        kandidat_labels.append(f"{p.index}. {p.text or '?'} | skor {p.score:.1f} | box {b}")

    if status_verif == "Salah":
        if st.button("Cari ulang deteksi (conf rendah / lebih banyak kandidat)", key="btn_cari_ulang"):
            try:
                params2 = PipelineParams(**{**vars(params), "min_score": 0.0, "yolo_conf": 0.1, "max_candidates": 12})
                hasil2 = _proses_tersimpan(
                    hashlib.sha256(st.session_state.get("sumber_bytes", b"")).hexdigest() + ":ulang",
                    tuple(sorted(vars(params2).items())),
                    st.session_state.get("sumber_bytes", b""),
                )
                st.session_state["result_cari_ulang"] = hasil2
                st.success("Deteksi ulang selesai. Kandidat diperbarui di bawah.")
            except Exception as exc:
                st.error(f"Gagal cari ulang: {exc}")

        hasil_ulang = st.session_state.get("result_cari_ulang")
        if hasil_ulang is not None:
            for p in hasil_ulang.plates:
                b = _to_orig(p.bbox)
                label = f"ULANG {p.index}. {p.text or '?'} | skor {p.score:.1f} | box {b}"
                if b not in kandidat_boxes:
                    kandidat_boxes.append(b)
                    kandidat_labels.append(label)

        if not kandidat_labels:
            kandidat_labels = ["(tidak ada kandidat)"]
            kandidat_boxes = [[0, 0, 0, 0]]

        pilih = st.selectbox("Pilih kandidat box", options=list(range(len(kandidat_labels))), format_func=lambda i: kandidat_labels[i], key="pilih_box_koreksi")
        correct_text = st.text_input("Teks plat yang benar", value=result.text or "", key="correct_text_input")
        correct_box = kandidat_boxes[pilih] if kandidat_boxes else [0, 0, 0, 0]

        if st.button("Simpan koreksi feedback", type="primary", key="btn_simpan_feedback"):
            norm = "".join(ch for ch in correct_text.upper() if ch.isalnum())
            if not norm:
                st.error("Isi teks plat yang benar.")
            else:
                det_status = get_detector_status(DEFAULT_MODEL_PATH, DEFAULT_METADATA_PATH)
                sha = None
                if det_status.metadata:
                    sha = det_status.metadata.get("sha256")
                pred_box = _to_orig(result.plates[0].bbox) if result.plates else None
                rec = save_feedback(
                    image_bgr=asli,
                    source_name=str(st.session_state.get("sumber_nama", "")),
                    predicted_text=result.text or "",
                    predicted_box=pred_box,
                    correct_text=norm,
                    correct_box=correct_box,
                    detection_method=getattr(result, "detection_method", "klasik"),
                    model_sha256=sha,
                    extra={"verification": "salah", "selected_candidate": kandidat_labels[pilih] if kandidat_labels else None},
                )
                st.success(f"Feedback tersimpan: {rec.get('image_file')}")
                st.json(feedback_stats())

    elif status_verif == "Benar":
        if st.button("Simpan konfirmasi benar", key="btn_simpan_benar"):
            det_status = get_detector_status(DEFAULT_MODEL_PATH, DEFAULT_METADATA_PATH)
            sha = det_status.metadata.get("sha256") if det_status.metadata else None
            pred_box = _to_orig(result.plates[0].bbox) if result.plates else None
            rec = save_feedback(
                image_bgr=asli,
                source_name=str(st.session_state.get("sumber_nama", "")),
                predicted_text=result.text or "",
                predicted_box=pred_box,
                correct_text=result.text or "",
                correct_box=pred_box,
                detection_method=getattr(result, "detection_method", "klasik"),
                model_sha256=sha,
                extra={"verification": "benar"},
            )
            st.success(f"Konfirmasi tersimpan: {rec.get('image_file')}")
            st.json(feedback_stats())

    with st.expander("Statistik feedback", expanded=False):
        st.json(feedback_stats())

mark_intro_done()
