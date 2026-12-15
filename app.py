import json
import os
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Prototipe Deteksi Wajah & Barang",
    page_icon="📷",
    layout="centered",
)

# ---------- 1. Muat Model MediaPipe (Wajah & Barang) ----------
FACE_MODEL_PATH = "face_landmarker.task"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

OBJ_MODEL_PATH = "efficientdet_lite0.tflite"
OBJ_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "object_detector/efficientdet_lite0/float16/latest/efficientdet_lite0.tflite"
)


@st.cache_resource
def muat_detektor_wajah():
    if not os.path.exists(FACE_MODEL_PATH) or os.path.getsize(FACE_MODEL_PATH) < 1_000_000:
        urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)

    with open(FACE_MODEL_PATH, "rb") as f:
        model_bytes = f.read()

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=model_bytes),
        running_mode=VisionRunningMode.IMAGE,
        num_faces=3,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )
    return FaceLandmarker.create_from_options(options)


@st.cache_resource
def muat_detektor_barang():
    if not os.path.exists(OBJ_MODEL_PATH) or os.path.getsize(OBJ_MODEL_PATH) < 1_000_000:
        urllib.request.urlretrieve(OBJ_MODEL_URL, OBJ_MODEL_PATH)

    with open(OBJ_MODEL_PATH, "rb") as f:
        model_bytes = f.read()

    BaseOptions = mp.tasks.BaseOptions
    ObjectDetector = mp.tasks.vision.ObjectDetector
    ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = ObjectDetectorOptions(
        base_options=BaseOptions(model_asset_buffer=model_bytes),
        running_mode=VisionRunningMode.IMAGE,
        score_threshold=0.38,
        max_results=5,
        category_denylist=["person"],  # fokus mendeteksi benda, bukan orangnya
    )
    return ObjectDetector.create_from_options(options)


# ---------- 2. Pemetaan Barang ke 3 Kategori Tugas ----------
KAMUS_BARANG = {
    # Perlengkapan di Rumah
    "chair": ("Kursi", "Perlengkapan di Rumah", (255, 175, 65)),
    "couch": ("Sofa", "Perlengkapan di Rumah", (255, 175, 65)),
    "bed": ("Tempat Tidur", "Perlengkapan di Rumah", (255, 175, 65)),
    "dining table": ("Meja Makan", "Perlengkapan di Rumah", (255, 175, 65)),
    "tv": ("Televisi", "Perlengkapan di Rumah", (255, 175, 65)),
    "refrigerator": ("Kulkas", "Perlengkapan di Rumah", (255, 175, 65)),
    "microwave": ("Microwave", "Perlengkapan di Rumah", (255, 175, 65)),
    "oven": ("Oven", "Perlengkapan di Rumah", (255, 175, 65)),
    "toaster": ("Pemanggang Roti", "Perlengkapan di Rumah", (255, 175, 65)),
    "sink": ("Wastafel", "Perlengkapan di Rumah", (255, 175, 65)),
    "clock": ("Jam Dinding", "Perlengkapan di Rumah", (255, 175, 65)),
    "vase": ("Vas Bunga", "Perlengkapan di Rumah", (255, 175, 65)),
    "potted plant": ("Tanaman Hias", "Perlengkapan di Rumah", (255, 175, 65)),
    "cup": ("Cangkir / Gelas", "Perlengkapan di Rumah", (255, 175, 65)),
    "wine glass": ("Gelas Kaca", "Perlengkapan di Rumah", (255, 175, 65)),
    "bowl": ("Mangkuk", "Perlengkapan di Rumah", (255, 175, 65)),
    "fork": ("Garpu", "Perlengkapan di Rumah", (255, 175, 65)),
    "knife": ("Pisau", "Perlengkapan di Rumah", (255, 175, 65)),
    "spoon": ("Sendok", "Perlengkapan di Rumah", (255, 175, 65)),
    "toothbrush": ("Sikat Gigi", "Perlengkapan di Rumah", (255, 175, 65)),
    "hair drier": ("Pengering Rambut", "Perlengkapan di Rumah", (255, 175, 65)),
    "teddy bear": ("Boneka", "Perlengkapan di Rumah", (255, 175, 65)),
    "remote": ("Remot TV", "Perlengkapan di Rumah", (255, 175, 65)),
    # Perlengkapan di Tas
    "backpack": ("Tas Ransel", "Perlengkapan di Tas", (85, 215, 115)),
    "handbag": ("Tas Tangan", "Perlengkapan di Tas", (85, 215, 115)),
    "suitcase": ("Koper", "Perlengkapan di Tas", (85, 215, 115)),
    "bottle": ("Botol Minum", "Perlengkapan di Tas", (85, 215, 115)),
    "cell phone": ("Handphone", "Perlengkapan di Tas", (85, 215, 115)),
    "umbrella": ("Payung", "Perlengkapan di Tas", (85, 215, 115)),
    "tie": ("Dasi", "Perlengkapan di Tas", (85, 215, 115)),
    # Perlengkapan di Kelas / Kampus
    "laptop": ("Laptop", "Perlengkapan di Kelas/Kampus", (90, 145, 255)),
    "book": ("Buku", "Perlengkapan di Kelas/Kampus", (90, 145, 255)),
    "mouse": ("Mouse Komputer", "Perlengkapan di Kelas/Kampus", (90, 145, 255)),
    "keyboard": ("Keyboard", "Perlengkapan di Kelas/Kampus", (90, 145, 255)),
    "scissors": ("Gunting", "Perlengkapan di Kelas/Kampus", (90, 145, 255)),
}


def klasifikasi_dan_gambar_barang(frame, detections):
    daftar_suara = []
    ringkasan = []

    for det in detections:
        kat_en = det.categories[0].category_name.lower()
        skor = det.categories[0].score
        bbox = det.bounding_box

        if kat_en in KAMUS_BARANG:
            nama_id, lokasi, warna = KAMUS_BARANG[kat_en]
        else:
            nama_id = kat_en.title()
            lokasi = "Barang Umum"
            warna = (0, 215, 255)

        x1 = max(0, int(bbox.origin_x))
        y1 = max(0, int(bbox.origin_y))
        x2 = min(frame.shape[1], int(bbox.origin_x + bbox.width))
        y2 = min(frame.shape[0], int(bbox.origin_y + bbox.height))

        cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 3)

        label = f"{nama_id} - {lokasi} ({skor * 100:.0f}%)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        y_label = max(th + 14, y1)
        cv2.rectangle(frame, (x1, y_label - th - 12), (x1 + tw + 14, y_label), warna, -1)
        cv2.putText(
            frame,
            label,
            (x1 + 7, y_label - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )

        lokasi_suara = lokasi.replace("/", " atau ").lower()
        daftar_suara.append(f"Ini {lokasi_suara}, {nama_id}")
        ringkasan.append((nama_id, lokasi, skor))

    return daftar_suara, ringkasan


# ---------- 3. Fungsi Ekstraksi Fitur & Klasifikasi 5 Kategori Usia Wajah ----------
def hitung_tekstur_kulit(gray, cx, cy, ukuran_roi):
    h, w = gray.shape
    r = max(8, int(ukuran_roi))
    x1, y1 = max(0, int(cx - r)), max(0, int(cy - r))
    x2, y2 = min(w, int(cx + r)), min(h, int(cy + r))
    potongan = gray[y1:y2, x1:x2]
    if potongan.size < 64:
        return 0.0

    patch = cv2.resize(potongan, (48, 48)).astype(np.float32)
    std_lokal = float(np.std(patch))
    if std_lokal < 1e-3:
        return 0.0
    patch_norm = (patch - np.mean(patch)) / std_lokal
    lap = cv2.Laplacian(patch_norm, cv2.CV_32F, ksize=3)
    return float(np.var(lap))


def ekstrak_fitur_wajah(frame, landmarks):
    h, w = frame.shape[:2]

    def pt(idx):
        return np.array([landmarks[idx].x * w, landmarks[idx].y * h], dtype=np.float32)

    p_dahi = pt(10)
    p_dagu = pt(152)
    p_pipi_kiri = pt(234)
    p_pipi_kanan = pt(454)

    mata_kiri_luar, mata_kiri_dalam = pt(33), pt(133)
    mata_kanan_dalam, mata_kanan_luar = pt(362), pt(263)
    pusat_mata = (
        mata_kiri_luar + mata_kiri_dalam + mata_kanan_dalam + mata_kanan_luar
    ) / 4.0

    tinggi_wajah = max(1.0, float(np.linalg.norm(p_dagu - p_dahi)))
    lebar_pipi = max(1.0, float(np.linalg.norm(p_pipi_kanan - p_pipi_kiri)))

    tinggi_dahi = float(np.linalg.norm(pusat_mata - p_dahi))
    tinggi_bawah = float(np.linalg.norm(p_dagu - pusat_mata))
    lebar_mata_rata2 = 0.5 * (
        float(np.linalg.norm(mata_kiri_dalam - mata_kiri_luar))
        + float(np.linalg.norm(mata_kanan_luar - mata_kanan_dalam))
    )

    rasio_bulat = lebar_pipi / tinggi_wajah
    rasio_dahi = tinggi_dahi / max(1.0, (tinggi_dahi + tinggi_bawah))
    rasio_mata = lebar_mata_rata2 / lebar_pipi

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    titik_tengah_dahi = 0.5 * (p_dahi + pusat_mata)
    roi_ukuran = lebar_pipi * 0.14

    kerutan_dahi = hitung_tekstur_kulit(
        gray, titik_tengah_dahi[0], titik_tengah_dahi[1], roi_ukuran * 1.2
    )
    kerutan_mata_kiri = hitung_tekstur_kulit(
        gray, mata_kiri_luar[0] - roi_ukuran * 0.6, mata_kiri_luar[1], roi_ukuran * 0.85
    )
    kerutan_mata_kanan = hitung_tekstur_kulit(
        gray, mata_kanan_luar[0] + roi_ukuran * 0.6, mata_kanan_luar[1], roi_ukuran * 0.85
    )
    skor_kerutan = (
        0.50 * kerutan_dahi + 0.25 * kerutan_mata_kiri + 0.25 * kerutan_mata_kanan
    )

    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))

    return {
        "rasio_bulat": rasio_bulat,
        "rasio_dahi": rasio_dahi,
        "rasio_mata": rasio_mata,
        "skor_kerutan": skor_kerutan,
        "bbox": bbox,
        "titik_ukur": {
            "dahi": tuple(p_dahi.astype(int)),
            "dagu": tuple(p_dagu.astype(int)),
            "pipi_kiri": tuple(p_pipi_kiri.astype(int)),
            "pipi_kanan": tuple(p_pipi_kanan.astype(int)),
            "pusat_mata": tuple(pusat_mata.astype(int)),
        },
    }


def klasifikasi_usia_wajah(fitur):
    skor_bulat = float(np.clip((0.93 - fitur["rasio_bulat"]) / (0.93 - 0.74), 0.0, 1.0))
    skor_dahi = float(np.clip((0.44 - fitur["rasio_dahi"]) / (0.44 - 0.34), 0.0, 1.0))
    skor_mata = float(np.clip((0.225 - fitur["rasio_mata"]) / (0.225 - 0.175), 0.0, 1.0))

    indeks_dewasa = 0.45 * skor_bulat + 0.35 * skor_dahi + 0.20 * skor_mata
    kerutan = fitur["skor_kerutan"]

    if indeks_dewasa >= 0.48 and kerutan >= 1.35:
        return {
            "kategori": "Orang Tua",
            "suara": "Ini orang tua",
            "warna": (180, 105, 255),
            "indeks": indeks_dewasa,
        }
    if indeks_dewasa < 0.26:
        return {
            "kategori": "Bayi / Balita",
            "suara": "Ini bayi atau balita",
            "warna": (255, 180, 50),
            "indeks": indeks_dewasa,
        }
    if indeks_dewasa < 0.49:
        return {
            "kategori": "Anak-anak",
            "suara": "Ini anak-anak",
            "warna": (80, 220, 100),
            "indeks": indeks_dewasa,
        }
    if indeks_dewasa < 0.73:
        return {
            "kategori": "Remaja",
            "suara": "Ini remaja",
            "warna": (0, 215, 255),
            "indeks": indeks_dewasa,
        }
    return {
        "kategori": "Dewasa",
        "suara": "Ini dewasa",
        "warna": (255, 110, 90),
        "indeks": indeks_dewasa,
    }


def gambar_hasil_wajah(frame, fitur, hasil_kelas):
    x1, y1, x2, y2 = fitur["bbox"]
    warna = hasil_kelas["warna"]
    kategori = hasil_kelas["kategori"]

    cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 3)

    tu = fitur["titik_ukur"]
    cv2.line(frame, tu["dahi"], tu["dagu"], (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(frame, tu["pipi_kiri"], tu["pipi_kanan"], (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(frame, tu["pusat_mata"], 4, (0, 255, 255), -1, cv2.LINE_AA)

    label = f"{kategori} (Skor: {hasil_kelas['indeks']:.2f})"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    y_label = max(th + 14, y1)
    cv2.rectangle(frame, (x1, y_label - th - 12), (x1 + tw + 14, y_label), warna, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 7, y_label - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )


# ---------- 4. Pemutar Suara Otomatis di Browser Pengguna ----------
def pemutar_suara_browser(kalimat):
    teks_js = json.dumps(kalimat)
    html_code = f"""
    <div style="display:flex; align-items:center; gap:10px; font-family:sans-serif;">
        <button onclick="ucapkan()" style="
            background:#2563eb; color:white; border:none; padding:8px 16px;
            border-radius:8px; cursor:pointer; font-size:14px; font-weight:600;">
            🔊 Ulangi Suara
        </button>
        <span style="color:#4b5563; font-size:14px;">"{kalimat}"</span>
    </div>
    <script>
        function ucapkan() {{
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
                const msg = new SpeechSynthesisUtterance({teks_js});
                msg.lang = 'id-ID';
                msg.rate = 0.95;
                msg.pitch = 1.0;
                window.speechSynthesis.speak(msg);
            }}
        }}
        setTimeout(ucapkan, 250);
    </script>
    """
    components.html(html_code, height=52)


# ---------- 5. Antarmuka Utama Web ----------
st.title("📷 Prototipe Deteksi Wajah & Barang")

mode = st.radio(
    "Pilih Mode Deteksi:",
    [
        "🧑 Deteksi Kategori Usia Wajah (Bayi, Anak, Remaja, Dewasa, Orang Tua)",
        "🎒 Deteksi Kategori Barang (Rumah, Tas, Kelas/Kampus)",
    ],
    horizontal=False,
)

is_mode_wajah = mode.startswith("🧑")

if is_mode_wajah:
    st.caption(
        "Pindai sampel wajah secara terpisah: **Bayi/Balita**, **Anak-anak**, "
        "**Remaja**, **Dewasa**, atau **Orang Tua**."
    )
else:
    st.caption(
        "Pindai sampel barang secara terpisah: **Perlengkapan di Rumah** (cangkir, kursi, jam, remot), "
        "**Perlengkapan di Tas** (botol minum, HP, tas, payung), atau **Perlengkapan di Kelas/Kampus** (buku, laptop, mouse, gunting)."
    )

tab_kamera, tab_galeri = st.tabs(["📸 Scan Kamera Langsung", "🖼️ Unggah dari Galeri"])

sumber_gambar = None
with tab_kamera:
    foto_kamera = st.camera_input(
        "Arahkan kamera ke objek/wajah dengan cahaya terang, lalu ambil foto",
        key=f"cam_{is_mode_wajah}",
    )
    if foto_kamera is not None:
        sumber_gambar = foto_kamera

with tab_galeri:
    foto_upload = st.file_uploader(
        "Pilih foto nyata dari galeri (JPG, JPEG, PNG, atau WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"up_{is_mode_wajah}",
    )
    if foto_upload is not None:
        sumber_gambar = foto_upload

if sumber_gambar is not None:
    data_bytes = np.asarray(bytearray(sumber_gambar.read()), dtype=np.uint8)
    frame = cv2.imdecode(data_bytes, cv2.IMREAD_COLOR)

    if frame is None:
        st.error("Gambar tidak dapat dibaca. Coba gunakan file foto lain.")
    else:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if is_mode_wajah:
            detector = muat_detektor_wajah()
            hasil = detector.detect(mp_image)

            if not hasil.face_landmarks:
                st.warning("Wajah tidak terdeteksi. Pastikan wajah menghadap depan dan cukup cahaya.")
                pemutar_suara_browser("Wajah tidak terdeteksi")
                st.image(rgb, use_container_width=True)
            else:
                daftar_suara = []
                detail_wajah = []
                for idx, lm in enumerate(hasil.face_landmarks, start=1):
                    fitur = ekstrak_fitur_wajah(frame, lm)
                    kelas = klasifikasi_usia_wajah(fitur)
                    gambar_hasil_wajah(frame, fitur, kelas)
                    daftar_suara.append(kelas["suara"])
                    detail_wajah.append((idx, kelas, fitur))

                kalimat_suara = ". ".join(dict.fromkeys(daftar_suara))
                st.success(f"Hasil Deteksi Wajah: **{kalimat_suara}**")
                pemutar_suara_browser(kalimat_suara)

                st.image(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    caption="Hasil Deteksi Kategori Usia Wajah",
                    use_container_width=True,
                )

                for idx, kelas, fitur in detail_wajah:
                    with st.expander(f"Rincian Fitur — Wajah {idx} ({kelas['kategori']})"):
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Rasio Bulat Pipi", f"{fitur['rasio_bulat']:.2f}")
                        c2.metric("Rasio Dahi", f"{fitur['rasio_dahi']:.2f}")
                        c3.metric("Rasio Mata", f"{fitur['rasio_mata']:.2f}")
                        c4.metric("Skor Kerutan", f"{fitur['skor_kerutan']:.2f}")

                ok, buf_jpg = cv2.imencode(".jpg", frame)
                if ok:
                    st.download_button(
                        label="⬇️ Unduh Foto Hasil Deteksi Wajah",
                        data=buf_jpg.tobytes(),
                        file_name="hasil_deteksi_wajah.jpg",
                        mime="image/jpeg",
                    )

        else:
            detector_barang = muat_detektor_barang()
            hasil_barang = detector_barang.detect(mp_image)

            if not hasil_barang.detections:
                st.warning(
                    "Barang belum terdeteksi. Dekatkan barang ke kamera dengan latar polos dan cahaya cukup."
                )
                pemutar_suara_browser("Barang tidak terdeteksi")
                st.image(rgb, use_container_width=True)
            else:
                daftar_suara, ringkasan = klasifikasi_dan_gambar_barang(
                    frame, hasil_barang.detections
                )
                kalimat_suara = ". ".join(dict.fromkeys(daftar_suara))
                st.success(f"Hasil Deteksi Barang: **{kalimat_suara}**")
                pemutar_suara_browser(kalimat_suara)

                st.image(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    caption="Hasil Deteksi Kategori Barang",
                    use_container_width=True,
                )

                for nama_id, lokasi, skor in ringkasan:
                    st.info(f"**{nama_id}** → Kategori: **{lokasi}** (Keyakinan: {skor * 100:.0f}%)")

                ok, buf_jpg = cv2.imencode(".jpg", frame)
                if ok:
                    st.download_button(
                        label="⬇️ Unduh Foto Hasil Deteksi Barang",
                        data=buf_jpg.tobytes(),
                        file_name="hasil_deteksi_barang.jpg",
                        mime="image/jpeg",
                    )
