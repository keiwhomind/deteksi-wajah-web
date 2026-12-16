from collections import Counter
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

# ---------- 1. Unduh & Muat Model AI (Wajah + YOLOv8s Barang) ----------
FACE_MODEL_PATH = "face_landmarker.task"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

YOLO_MODEL_PATH = "yolov8s.onnx"
YOLO_MODEL_URL = "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8s.onnx"

FALLBACK_OBJ_PATH = "efficientdet_lite2.tflite"
FALLBACK_OBJ_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "object_detector/efficientdet_lite2/float16/latest/efficientdet_lite2.tflite"
)

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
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
        min_face_detection_confidence=0.45,
        min_face_presence_confidence=0.45,
    )
    return FaceLandmarker.create_from_options(options)


@st.cache_resource
def muat_detektor_barang():
    try:
        if not os.path.exists(YOLO_MODEL_PATH) or os.path.getsize(YOLO_MODEL_PATH) < 10_000_000:
            urllib.request.urlretrieve(YOLO_MODEL_URL, YOLO_MODEL_PATH)
        net = cv2.dnn.readNetFromONNX(YOLO_MODEL_PATH)
        return ("yolo", net)
    except Exception:
        if not os.path.exists(FALLBACK_OBJ_PATH) or os.path.getsize(FALLBACK_OBJ_PATH) < 1_000_000:
            urllib.request.urlretrieve(FALLBACK_OBJ_URL, FALLBACK_OBJ_PATH)
        with open(FALLBACK_OBJ_PATH, "rb") as f:
            model_bytes = f.read()
        BaseOptions = mp.tasks.BaseOptions
        ObjectDetector = mp.tasks.vision.ObjectDetector
        ObjectDetectorOptions = mp.tasks.vision.ObjectDetectorOptions
        VisionRunningMode = mp.tasks.vision.RunningMode
        options = ObjectDetectorOptions(
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=VisionRunningMode.IMAGE,
            score_threshold=0.20,
            max_results=25,
        )
        return ("mediapipe", ObjectDetector.create_from_options(options))


# ---------- 2. Kamus Lengkap 80 Objek COCO + Cermin & Kalkulator ----------
WARNA_KATEGORI = {
    "Perlengkapan di Rumah": (255, 175, 65),
    "Perlengkapan di Tas": (85, 215, 115),
    "Perlengkapan di Kelas/Kampus": (90, 145, 255),
    "Makanan & Buah": (80, 195, 255),
    "Kendaraan & Fasilitas": (235, 155, 95),
    "Hewan & Manusia": (205, 130, 255),
    "Olahraga & Mainan": (110, 225, 215),
}

KAMUS_BARANG = {
    # Perlengkapan di Rumah
    "chair": ("Kursi", "Perlengkapan di Rumah"),
    "couch": ("Sofa", "Perlengkapan di Rumah"),
    "bed": ("Tempat Tidur", "Perlengkapan di Rumah"),
    "dining table": ("Meja", "Perlengkapan di Rumah"),
    "toilet": ("Toilet", "Perlengkapan di Rumah"),
    "tv": ("Televisi / Monitor", "Perlengkapan di Rumah"),
    "refrigerator": ("Kulkas", "Perlengkapan di Rumah"),
    "microwave": ("Microwave", "Perlengkapan di Rumah"),
    "oven": ("Oven", "Perlengkapan di Rumah"),
    "toaster": ("Pemanggang Roti", "Perlengkapan di Rumah"),
    "sink": ("Wastafel", "Perlengkapan di Rumah"),
    "clock": ("Jam", "Perlengkapan di Rumah"),
    "vase": ("Vas Bunga", "Perlengkapan di Rumah"),
    "potted plant": ("Tanaman Hias", "Perlengkapan di Rumah"),
    "cup": ("Cangkir / Gelas", "Perlengkapan di Rumah"),
    "wine glass": ("Gelas Kaca", "Perlengkapan di Rumah"),
    "bowl": ("Mangkuk", "Perlengkapan di Rumah"),
    "fork": ("Garpu", "Perlengkapan di Rumah"),
    "knife": ("Pisau", "Perlengkapan di Rumah"),
    "spoon": ("Sendok", "Perlengkapan di Rumah"),
    "toothbrush": ("Sikat Gigi", "Perlengkapan di Rumah"),
    "hair drier": ("Pengering Rambut", "Perlengkapan di Rumah"),
    "teddy bear": ("Boneka", "Perlengkapan di Rumah"),
    "remote": ("Remot TV", "Perlengkapan di Rumah"),
    # Perlengkapan di Tas
    "cermin": ("Cermin", "Perlengkapan di Tas"),
    "backpack": ("Tas Ransel", "Perlengkapan di Tas"),
    "handbag": ("Tas Tangan", "Perlengkapan di Tas"),
    "suitcase": ("Koper", "Perlengkapan di Tas"),
    "bottle": ("Botol Minum", "Perlengkapan di Tas"),
    "cell phone": ("Handphone", "Perlengkapan di Tas"),
    "umbrella": ("Payung", "Perlengkapan di Tas"),
    "tie": ("Dasi", "Perlengkapan di Tas"),
    # Perlengkapan di Kelas / Kampus
    "laptop": ("Laptop", "Perlengkapan di Kelas/Kampus"),
    "book": ("Buku", "Perlengkapan di Kelas/Kampus"),
    "mouse": ("Mouse Komputer", "Perlengkapan di Kelas/Kampus"),
    "keyboard": ("Keyboard", "Perlengkapan di Kelas/Kampus"),
    "scissors": ("Gunting", "Perlengkapan di Kelas/Kampus"),
    "kalkulator": ("Kalkulator", "Perlengkapan di Kelas/Kampus"),
    # Makanan & Buah
    "banana": ("Pisang", "Makanan & Buah"),
    "apple": ("Apel", "Makanan & Buah"),
    "sandwich": ("Roti Lapis", "Makanan & Buah"),
    "orange": ("Jeruk", "Makanan & Buah"),
    "broccoli": ("Brokoli", "Makanan & Buah"),
    "carrot": ("Wortel", "Makanan & Buah"),
    "hot dog": ("Hot Dog", "Makanan & Buah"),
    "pizza": ("Pizza", "Makanan & Buah"),
    "donut": ("Donat", "Makanan & Buah"),
    "cake": ("Kue", "Makanan & Buah"),
    # Kendaraan & Fasilitas
    "bicycle": ("Sepeda", "Kendaraan & Fasilitas"),
    "car": ("Mobil", "Kendaraan & Fasilitas"),
    "motorcycle": ("Sepeda Motor", "Kendaraan & Fasilitas"),
    "airplane": ("Pesawat", "Kendaraan & Fasilitas"),
    "bus": ("Bus", "Kendaraan & Fasilitas"),
    "train": ("Kereta Api", "Kendaraan & Fasilitas"),
    "truck": ("Truk", "Kendaraan & Fasilitas"),
    "boat": ("Perahu", "Kendaraan & Fasilitas"),
    "traffic light": ("Lampu Lalu Lintas", "Kendaraan & Fasilitas"),
    "fire hydrant": ("Hidran Pemadam", "Kendaraan & Fasilitas"),
    "stop sign": ("Rambu Stop", "Kendaraan & Fasilitas"),
    "parking meter": ("Meteran Parkir", "Kendaraan & Fasilitas"),
    "bench": ("Bangku", "Kendaraan & Fasilitas"),
    # Hewan & Manusia
    "person": ("Orang", "Hewan & Manusia"),
    "bird": ("Burung", "Hewan & Manusia"),
    "cat": ("Kucing", "Hewan & Manusia"),
    "dog": ("Anjing", "Hewan & Manusia"),
    "horse": ("Kuda", "Hewan & Manusia"),
    "sheep": ("Domba", "Hewan & Manusia"),
    "cow": ("Sapi", "Hewan & Manusia"),
    "elephant": ("Gajah", "Hewan & Manusia"),
    "bear": ("Beruang", "Hewan & Manusia"),
    "zebra": ("Zebra", "Hewan & Manusia"),
    "giraffe": ("Jerapah", "Hewan & Manusia"),
    # Olahraga & Mainan
    "frisbee": ("Piringan Frisbee", "Olahraga & Mainan"),
    "skis": ("Papan Ski", "Olahraga & Mainan"),
    "snowboard": ("Papan Seluncur Salju", "Olahraga & Mainan"),
    "sports ball": ("Bola", "Olahraga & Mainan"),
    "kite": ("Layang-layang", "Olahraga & Mainan"),
    "baseball bat": ("Tongkat Bisbol", "Olahraga & Mainan"),
    "baseball glove": ("Sarung Tangan Bisbol", "Olahraga & Mainan"),
    "skateboard": ("Papan Seluncur", "Olahraga & Mainan"),
    "surfboard": ("Papan Selancar", "Olahraga & Mainan"),
    "tennis racket": ("Raket Tenis", "Olahraga & Mainan"),
}


def tingkatkan_kontras(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l_eq, a, b)), cv2.COLOR_LAB2BGR)


def jalankan_yolo_sekali(net, gambar_bgr, conf_thresh=0.22, abaikan_orang=True):
    orig_h, orig_w = gambar_bgr.shape[:2]
    target = 640
    scale = min(target / orig_w, target / orig_h)
    new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))
    pad_x = (target - new_w) // 2
    pad_y = (target - new_h) // 2

    resized = cv2.resize(gambar_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target, target, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (target, target), swapRB=True, crop=False)
    net.setInput(blob)
    preds = net.forward()[0]

    if preds.shape[0] == 84 and preds.shape[1] > 84:
        preds = preds.T

    scores_matrix = preds[:, 4:]
    class_ids = np.argmax(scores_matrix, axis=1)
    max_scores = scores_matrix[np.arange(len(preds)), class_ids]

    if abaikan_orang:
        mask = (max_scores >= conf_thresh) & (class_ids != 0)
    else:
        mask = max_scores >= conf_thresh

    preds_f = preds[mask]
    class_ids_f = class_ids[mask]
    scores_f = max_scores[mask]

    if len(preds_f) == 0:
        return []

    boxes_xywh = []
    boxes_xyxy = []
    for row in preds_f:
        cx, cy, bw, bh = row[:4]
        x1 = (cx - bw * 0.5 - pad_x) / scale
        y1 = (cy - bh * 0.5 - pad_y) / scale
        x2 = (cx + bw * 0.5 - pad_x) / scale
        y2 = (cy + bh * 0.5 - pad_y) / scale

        x1 = max(0, min(orig_w - 1, int(round(x1))))
        y1 = max(0, min(orig_h - 1, int(round(y1))))
        x2 = max(x1 + 1, min(orig_w, int(round(x2))))
        y2 = max(y1 + 1, min(orig_h, int(round(y2))))

        boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
        boxes_xyxy.append((x1, y1, x2, y2))

    idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores_f.tolist(), conf_thresh, 0.45)
    if len(idxs) == 0:
        return []

    hasil = []
    for i in np.array(idxs).flatten():
        hasil.append({
            "label_en": COCO_CLASSES[int(class_ids_f[i])],
            "skor": float(scores_f[i]),
            "bbox": boxes_xyxy[int(i)],
        })
    return hasil


def gabung_deteksi_nms(semua_det, conf_thresh=0.20, iou_thresh=0.45):
    """Menghilangkan kotak duplikat per jenis objek setelah pemindaian berlapis."""
    if not semua_det:
        return []

    per_kelas = {}
    for d in semua_det:
        per_kelas.setdefault(d["label_en"], []).append(d)

    hasil_bersih = []
    for label_en, items in per_kelas.items():
        boxes = [[x1, y1, x2 - x1, y2 - y1] for (x1, y1, x2, y2) in (it["bbox"] for it in items)]
        scores = [it["skor"] for it in items]
        idxs = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, iou_thresh)
        if len(idxs) > 0:
            for i in np.array(idxs).flatten():
                hasil_bersih.append(items[int(i)])

    # Urutkan dari kiri atas ke kanan bawah agar penomoran rapi
    hasil_bersih.sort(key=lambda d: (d["bbox"][1] // 80, d["bbox"][0]))
    return hasil_bersih


def hitung_tombol_grid(roi_bgr):
    h, w = roi_bgr.shape[:2]
    if h < 40 or w < 30:
        return 0
    area_roi = float(h * w)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
    )
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tombol = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area_roi * 0.003 <= area <= area_roi * 0.045:
            _, _, cw, ch = cv2.boundingRect(cnt)
            if ch > 0 and 0.45 <= (cw / float(ch)) <= 2.3:
                tombol += 1
    return tombol


def analisis_khusus_benda(frame, det, face_detector):
    label_en = det["label_en"]
    x1, y1, x2, y2 = det["bbox"]

    if label_en not in ("cell phone", "remote"):
        return label_en

    h, w = frame.shape[:2]
    pad_x = int((x2 - x1) * 0.15)
    pad_y = int((y2 - y1) * 0.15)
    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    roi = frame[cy1:cy2, cx1:cx2]

    if roi.size == 0:
        return label_en

    try:
        rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        mp_roi = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_roi)
        hasil_wajah = face_detector.detect(mp_roi)
        if hasil_wajah.face_landmarks:
            return "cermin"
    except Exception:
        pass

    if hitung_tombol_grid(roi) >= 11:
        return "kalkulator"

    roi_dalam = frame[y1:y2, x1:x2]
    if roi_dalam.size > 0:
        hsv = cv2.cvtColor(roi_dalam, cv2.COLOR_BGR2HSV)
        mean_v = float(np.mean(hsv[:, :, 2]))
        edges = cv2.Canny(cv2.cvtColor(roi_dalam, cv2.COLOR_BGR2GRAY), 60, 150)
        edge_density = float(np.mean(edges > 0))
        if mean_v > 170 and edge_density < 0.055:
            return "cermin"

    return label_en


def deteksi_semua_barang(
    frame,
    detector_info,
    face_detector,
    mode_banyak_objek=False,
    conf_thresh=0.22,
    sertakan_orang=False,
):
    """Deteksi benda tunggal maupun multi-objek berlapis (full frame + 4 kuadran)."""
    tipe, model = detector_info
    frame_tajam = tingkatkan_kontras(frame)
    h, w = frame.shape[:2]

    if tipe == "yolo":
        dets = jalankan_yolo_sekali(
            model, frame_tajam, conf_thresh=conf_thresh, abaikan_orang=not sertakan_orang
        )

        if mode_banyak_objek:
            # Pindai juga 4 kuadran yang saling tumpang tindih agar benda kecil ikut terbaca
            kandidat = list(dets)
            kw, kh = int(w * 0.56), int(h * 0.56)
            posisi_kuadran = [
                (0, 0),
                (w - kw, 0),
                (0, h - kh),
                (w - kw, h - kh),
            ]
            for ox, oy in posisi_kuadran:
                potongan = frame_tajam[oy : oy + kh, ox : ox + kw]
                sub_dets = jalankan_yolo_sekali(
                    model,
                    potongan,
                    conf_thresh=max(0.16, conf_thresh - 0.03),
                    abaikan_orang=not sertakan_orang,
                )
                for d in sub_dets:
                    bx1, by1, bx2, by2 = d["bbox"]
                    kandidat.append({
                        "label_en": d["label_en"],
                        "skor": d["skor"],
                        "bbox": (bx1 + ox, by1 + oy, bx2 + ox, by2 + oy),
                    })
            dets = gabung_deteksi_nms(kandidat, conf_thresh=max(0.16, conf_thresh - 0.03))
        elif not dets:
            x_off, y_off = int(w * 0.175), int(h * 0.175)
            crop = frame_tajam[y_off : h - y_off, x_off : w - x_off]
            dets_crop = jalankan_yolo_sekali(
                model, crop, conf_thresh=0.18, abaikan_orang=not sertakan_orang
            )
            for d in dets_crop:
                bx1, by1, bx2, by2 = d["bbox"]
                d["bbox"] = (bx1 + x_off, by1 + y_off, bx2 + x_off, by2 + y_off)
            dets = dets_crop
    else:
        rgb = cv2.cvtColor(frame_tajam, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = model.detect(mp_img)
        dets = []
        for d in res.detections:
            kat_en = d.categories[0].category_name.lower()
            if not sertakan_orang and kat_en == "person":
                continue
            bb = d.bounding_box
            dets.append({
                "label_en": kat_en,
                "skor": float(d.categories[0].score),
                "bbox": (
                    max(0, int(bb.origin_x)),
                    max(0, int(bb.origin_y)),
                    min(w, int(bb.origin_x + bb.width)),
                    min(h, int(bb.origin_y + bb.height)),
                ),
            })

    ringkasan = []
    for idx, det in enumerate(dets, start=1):
        kat_final = analisis_khusus_benda(frame, det, face_detector)
        skor = det["skor"]
        x1, y1, x2, y2 = det["bbox"]

        if kat_final in KAMUS_BARANG:
            nama_id, lokasi = KAMUS_BARANG[kat_final]
        else:
            nama_id = kat_final.title()
            lokasi = "Barang Umum"

        warna = WARNA_KATEGORI.get(lokasi, (0, 215, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 3)

        if mode_banyak_objek:
            label = f"#{idx} {nama_id} ({skor * 100:.0f}%)"
            skala_font = 0.62
        else:
            label = f"{nama_id} - {lokasi} ({skor * 100:.0f}%)"
            skala_font = 0.70

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, skala_font, 2)
        y_label = max(th + 12, y1)
        cv2.rectangle(frame, (x1, y_label - th - 10), (x1 + tw + 12, y_label), warna, -1)
        cv2.putText(
            frame,
            label,
            (x1 + 6, y_label - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            skala_font,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )

        ringkasan.append((idx, nama_id, lokasi, skor))

    if not ringkasan:
        return "", []

    if mode_banyak_objek:
        hitungan = Counter(item[1] for item in ringkasan)
        daftar_hitung = [f"{jml} {nama}" for nama, jml in hitungan.items()]
        kalimat_suara = (
            f"Terdeteksi {len(ringkasan)} objek: "
            + ", ".join(daftar_hitung).replace("/", " atau ")
        )
    else:
        kalimat_unik = list(
            dict.fromkeys(
                f"Ini {lokasi.replace('/', ' atau ').lower()}, {nama}"
                for _, nama, lokasi, _ in ringkasan
            )
        )
        kalimat_suara = ". ".join(kalimat_unik)

    return kalimat_suara, ringkasan


# ---------- 3. Fungsi Ekstraksi Fitur & Klasifikasi 5 Kategori Usia Wajah ----------
def hitung_kedalaman_kerutan(gray, cx, cy, rx, ry):
    h, w = gray.shape
    rx_i = max(8, int(rx))
    ry_i = max(6, int(ry))
    x1, y1 = max(0, int(cx - rx_i)), max(0, int(cy - ry_i))
    x2, y2 = min(w, int(cx + rx_i)), min(h, int(cy + ry_i))
    potongan = gray[y1:y2, x1:x2]
    if potongan.size < 48:
        return 0.0

    patch = cv2.resize(potongan, (64, 64)).astype(np.float32)
    mean_cahaya = max(35.0, float(np.mean(patch)))
    patch_norm = (patch / mean_cahaya) * 128.0

    halus = cv2.GaussianBlur(patch_norm, (3, 3), 0)
    gx = cv2.Sobel(halus, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(halus, cv2.CV_32F, 0, 1, ksize=3)
    gradien = np.sqrt(gx * gx + gy * gy)
    return float(np.mean(gradien))


def hitung_indeks_uban(frame_bgr, p_dahi, lebar_pipi, tinggi_wajah):
    h, w = frame_bgr.shape[:2]
    cx = int(p_dahi[0])
    y_bawah = max(0, int(p_dahi[1] - tinggi_wajah * 0.02))
    y_atas = max(0, int(p_dahi[1] - tinggi_wajah * 0.24))
    rx = max(12, int(lebar_pipi * 0.32))
    x1, x2 = max(0, cx - rx), min(w, cx + rx)

    if y_bawah - y_atas < 8 or x2 - x1 < 12:
        return 0.0

    roi_rambut = frame_bgr[y_atas:y_bawah, x1:x2]
    hsv = cv2.cvtColor(roi_rambut, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    piksel_uban = (sat < 48) & (val >= 105) & (val <= 238)
    proporsi = float(np.mean(piksel_uban))
    return float(np.clip((proporsi - 0.15) / 0.45, 0.0, 1.0))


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
    mata_kiri_atas, mata_kiri_bawah = pt(159), pt(145)
    mata_kanan_atas, mata_kanan_bawah = pt(386), pt(374)

    pusat_mata = (
        mata_kiri_luar + mata_kiri_dalam + mata_kanan_dalam + mata_kanan_luar
    ) / 4.0

    tinggi_wajah = max(1.0, float(np.linalg.norm(p_dagu - p_dahi)))
    lebar_pipi = max(1.0, float(np.linalg.norm(p_pipi_kanan - p_pipi_kiri)))

    tinggi_dahi = float(np.linalg.norm(pusat_mata - p_dahi))
    tinggi_bawah = float(np.linalg.norm(p_dagu - pusat_mata))

    lebar_mata_kiri = max(1.0, float(np.linalg.norm(mata_kiri_dalam - mata_kiri_luar)))
    lebar_mata_kanan = max(1.0, float(np.linalg.norm(mata_kanan_luar - mata_kanan_dalam)))
    lebar_mata_rata2 = 0.5 * (lebar_mata_kiri + lebar_mata_kanan)

    bukaan_kiri = float(np.linalg.norm(mata_kiri_bawah - mata_kiri_atas)) / lebar_mata_kiri
    bukaan_kanan = float(np.linalg.norm(mata_kanan_bawah - mata_kanan_atas)) / lebar_mata_kanan
    rasio_bukaan_mata = 0.5 * (bukaan_kiri + bukaan_kanan)

    rasio_bulat = lebar_pipi / tinggi_wajah
    rasio_dahi = tinggi_dahi / max(1.0, (tinggi_dahi + tinggi_bawah))
    rasio_mata = lebar_mata_rata2 / lebar_pipi

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    tengah_dahi = 0.5 * (p_dahi + pusat_mata)

    k_dahi = hitung_kedalaman_kerutan(
        gray, tengah_dahi[0], tengah_dahi[1], lebar_pipi * 0.24, tinggi_dahi * 0.24
    )
    k_sudut_kiri = hitung_kedalaman_kerutan(
        gray, mata_kiri_luar[0] - lebar_pipi * 0.07, mata_kiri_luar[1], lebar_pipi * 0.08, lebar_pipi * 0.08
    )
    k_sudut_kanan = hitung_kedalaman_kerutan(
        gray, mata_kanan_luar[0] + lebar_pipi * 0.07, mata_kanan_luar[1], lebar_pipi * 0.08, lebar_pipi * 0.08
    )
    bawah_kiri = pt(111)
    bawah_kanan = pt(340)
    k_bawah_mata = 0.5 * (
        hitung_kedalaman_kerutan(gray, bawah_kiri[0], bawah_kiri[1], lebar_pipi * 0.09, lebar_pipi * 0.06)
        + hitung_kedalaman_kerutan(gray, bawah_kanan[0], bawah_kanan[1], lebar_pipi * 0.09, lebar_pipi * 0.06)
    )
    naso_kiri = pt(205)
    naso_kanan = pt(425)
    k_nasolabial = 0.5 * (
        hitung_kedalaman_kerutan(gray, naso_kiri[0], naso_kiri[1], lebar_pipi * 0.09, lebar_pipi * 0.10)
        + hitung_kedalaman_kerutan(gray, naso_kanan[0], naso_kanan[1], lebar_pipi * 0.09, lebar_pipi * 0.10)
    )

    skor_kerutan = (
        0.30 * k_dahi
        + 0.25 * (0.5 * (k_sudut_kiri + k_sudut_kanan))
        + 0.20 * k_bawah_mata
        + 0.25 * k_nasolabial
    )

    skor_uban = hitung_indeks_uban(frame, p_dahi, lebar_pipi, tinggi_wajah)

    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))

    return {
        "rasio_bulat": rasio_bulat,
        "rasio_dahi": rasio_dahi,
        "rasio_mata": rasio_mata,
        "rasio_bukaan_mata": rasio_bukaan_mata,
        "skor_kerutan": skor_kerutan,
        "skor_uban": skor_uban,
        "bbox": bbox,
        "titik_ukur": {
            "dahi": tuple(p_dahi.astype(int)),
            "dagu": tuple(p_dagu.astype(int)),
            "pipi_kiri": tuple(p_pipi_kiri.astype(int)),
            "pipi_kanan": tuple(p_pipi_kanan.astype(int)),
            "pusat_mata": tuple(pusat_mata.astype(int)),
        },
    }


def klasifikasi_usia_wajah(fitur, batas_lansia=0.44):
    skor_bulat = float(np.clip((0.93 - fitur["rasio_bulat"]) / (0.93 - 0.74), 0.0, 1.0))
    skor_dahi = float(np.clip((0.44 - fitur["rasio_dahi"]) / (0.44 - 0.34), 0.0, 1.0))
    skor_mata = float(np.clip((0.225 - fitur["rasio_mata"]) / (0.225 - 0.175), 0.0, 1.0))

    indeks_dewasa = 0.45 * skor_bulat + 0.35 * skor_dahi + 0.20 * skor_mata

    norm_kerutan = float(np.clip((fitur["skor_kerutan"] - 12.0) / (23.0 - 12.0), 0.0, 1.0))
    norm_mata_sipit = float(np.clip((0.275 - fitur["rasio_bukaan_mata"]) / (0.275 - 0.17), 0.0, 1.0))
    skor_lansia = 0.65 * norm_kerutan + 0.20 * norm_mata_sipit + 0.15 * fitur["skor_uban"]

    if indeks_dewasa >= 0.30 and (skor_lansia >= batas_lansia or fitur["skor_kerutan"] >= 19.5):
        return {
            "kategori": "Orang Tua",
            "suara": "Ini orang tua",
            "warna": (180, 105, 255),
            "indeks": skor_lansia,
        }

    if indeks_dewasa < 0.27:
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
    if indeks_dewasa < 0.72:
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
        "🎒 Deteksi Kategori Barang (1 Sampel Tugas: Rumah, Tas, Kelas/Kampus)",
        "🔍 Deteksi Banyak Objek Sekaligus (Multi-Objek dalam 1 Foto)",
    ],
    horizontal=False,
)

if mode.startswith("🧑"):
    mode_aktif = "wajah"
    st.caption(
        "Pindai sampel wajah secara terpisah: **Bayi/Balita**, **Anak-anak**, "
        "**Remaja**, **Dewasa**, atau **Orang Tua**."
    )
    batas_lansia = st.slider(
        "Ambang Sensitivitas Deteksi Orang Tua (turunkan jika foto lansia agak buram/halus):",
        min_value=0.25,
        max_value=0.65,
        value=0.44,
        step=0.02,
    )
elif mode.startswith("🎒"):
    mode_aktif = "barang_tunggal"
    st.caption(
        "Pindai sampel barang secara terpisah (beri jarak ~30–40 cm agar tepi benda terlihat utuh): "
        "**Rumah** (cangkir/gelas, jam, kursi, remot), **Tas** (botol minum, HP, tas, cermin), "
        "atau **Kelas/Kampus** (buku, keyboard, kalkulator, laptop, mouse, gunting)."
    )
else:
    mode_aktif = "banyak_objek"
    st.caption(
        "Unggah atau potret **1 foto yang berisi banyak benda sekaligus** (misalnya isi tas, "
        "meja belajar, meja makan, atau kamar) untuk mengenali semua objek di dalamnya."
    )
    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        conf_multi = st.slider(
            "Kepekaan Deteksi (turunkan untuk objek kecil):",
            min_value=0.14,
            max_value=0.45,
            value=0.22,
            step=0.02,
        )
    with col_opt2:
        sertakan_orang = st.checkbox("Sertakan deteksi Orang (Person)", value=False)

mirror_foto = st.checkbox("🪞 Balik Gambar (Mirror Horizontal)", value=False)

tab_kamera, tab_galeri = st.tabs(
    ["📸 Scan Kamera Langsung", "📷 Kamera Belakang / 🖼️ Galeri"]
)

sumber_gambar = None
with tab_kamera:
    foto_kamera = st.camera_input(
        "Di HP: ketuk ikon tukar kamera di pojok pratinjau untuk beralih ke kamera belakang",
        key=f"cam_{mode_aktif}",
    )
    if foto_kamera is not None:
        sumber_gambar = foto_kamera

with tab_galeri:
    foto_upload = st.file_uploader(
        "Tekan Browse files untuk memilih foto dari galeri atau membuka kamera belakang HP",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"up_{mode_aktif}",
    )
    if foto_upload is not None:
        sumber_gambar = foto_upload

if sumber_gambar is not None:
    data_bytes = np.asarray(bytearray(sumber_gambar.read()), dtype=np.uint8)
    frame = cv2.imdecode(data_bytes, cv2.IMREAD_COLOR)

    if frame is not None and mirror_foto:
        frame = cv2.flip(frame, 1)

    if frame is None:
        st.error("Gambar tidak dapat dibaca. Coba gunakan file foto lain.")
    else:
        face_detector = muat_detektor_wajah()

        if mode_aktif == "wajah":
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            hasil = face_detector.detect(mp_image)

            if not hasil.face_landmarks:
                st.warning("Wajah tidak terdeteksi. Pastikan wajah menghadap depan dan cukup cahaya.")
                pemutar_suara_browser("Wajah tidak terdeteksi")
                st.image(rgb, use_container_width=True)
            else:
                daftar_suara = []
                detail_wajah = []
                for idx, lm in enumerate(hasil.face_landmarks, start=1):
                    fitur = ekstrak_fitur_wajah(frame, lm)
                    kelas = klasifikasi_usia_wajah(fitur, batas_lansia=batas_lansia)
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
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Rasio Bulat Pipi", f"{fitur['rasio_bulat']:.2f}")
                        c2.metric("Rasio Dahi", f"{fitur['rasio_dahi']:.2f}")
                        c3.metric("Bukaan Mata", f"{fitur['rasio_bukaan_mata']:.2f}")
                        c4, c5, c6 = st.columns(3)
                        c4.metric("Skor Kerutan", f"{fitur['skor_kerutan']:.1f}")
                        c5.metric("Indeks Uban", f"{fitur['skor_uban']:.2f}")
                        c6.metric("Rasio Lebar Mata", f"{fitur['rasio_mata']:.2f}")

                ok, buf_jpg = cv2.imencode(".jpg", frame)
                if ok:
                    st.download_button(
                        label="⬇️ Unduh Foto Hasil Deteksi Wajah",
                        data=buf_jpg.tobytes(),
                        file_name="hasil_deteksi_wajah.jpg",
                        mime="image/jpeg",
                    )

        else:
            is_multi = mode_aktif == "banyak_objek"
            detector_barang = muat_detektor_barang()
            kalimat_suara, ringkasan = deteksi_semua_barang(
                frame,
                detector_barang,
                face_detector,
                mode_banyak_objek=is_multi,
                conf_thresh=conf_multi if is_multi else 0.22,
                sertakan_orang=sertakan_orang if is_multi else False,
            )

            if not ringkasan:
                st.warning(
                    "Objek belum terdeteksi. Pastikan foto memiliki pencahayaan cukup atau "
                    "turunkan sedikit pengatur kepekaan deteksi."
                )
                pemutar_suara_browser("Objek tidak terdeteksi")
                st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
            else:
                st.success(f"**{kalimat_suara}**")
                pemutar_suara_browser(kalimat_suara)

                st.image(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    caption=f"Hasil Deteksi ({len(ringkasan)} Objek Ditemukan)",
                    use_container_width=True,
                )

                if is_multi:
                    hitungan = Counter(nama for _, nama, _, _ in ringkasan)
                    rekap_teks = " | ".join(
                        f"**{nama}**: {jml}x" for nama, jml in hitungan.items()
                    )
                    st.markdown(f"**Ringkasan Jumlah Objek:** {rekap_teks}")

                    with st.expander("📋 Daftar Lengkap Setiap Objek yang Terdeteksi", expanded=True):
                        for idx, nama_id, lokasi, skor in ringkasan:
                            st.write(
                                f"**#{idx}** — **{nama_id}** *(Kategori: {lokasi}, Keyakinan: {skor * 100:.0f}%)*"
                            )
                else:
                    for _, nama_id, lokasi, skor in ringkasan:
                        st.info(
                            f"**{nama_id}** → Kategori: **{lokasi}** (Keyakinan: {skor * 100:.0f}%)"
                        )

                ok, buf_jpg = cv2.imencode(".jpg", frame)
                if ok:
                    st.download_button(
                        label="⬇️ Unduh Foto Hasil Deteksi Objek",
                        data=buf_jpg.tobytes(),
                        file_name="hasil_deteksi_banyak_objek.jpg"
                        if is_multi
                        else "hasil_deteksi_barang.jpg",
                        mime="image/jpeg",
                    )
