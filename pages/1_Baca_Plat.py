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

mark_intro_done()
