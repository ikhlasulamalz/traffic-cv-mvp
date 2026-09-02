"""Streamlit dashboard for the traffic-anomaly MVP."""
import csv
import tempfile
from collections import Counter
from io import StringIO
from pathlib import Path
from typing import List

import cv2
import numpy as np
import streamlit as st
import yaml

from src.anomaly_rules import (
    Violation,
    ViolationMonitor,
    check_illegal_stop,
    check_wrong_way,
)
from src.detector import VehicleDetector
from src.plate_recognizer import OllamaPlateRecognizer, PlateResult, crop_vehicle
from src.tracker import ObjectTracker

PROJECT_ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_detector(model_path: str, confidence: float, classes: tuple) -> VehicleDetector:
    return VehicleDetector(model_path, confidence, classes)


def load_config() -> dict:
    with (PROJECT_ROOT / "config.yaml").open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    required = ["allowed_direction_deg", "wrong_way_angle_tolerance_deg"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Konfigurasi wajib belum diisi: {', '.join(missing)}")
    return config


def resolve_zone(config: dict, width: int, height: int) -> List[List[float]]:
    normalized = config.get("no_stopping_zone_normalized")
    if normalized:
        return [[x * width, y * height] for x, y in normalized]
    return config.get("no_stopping_zone", [])


def display_plate(plate: str, show_raw: bool) -> str:
    if show_raw:
        return plate
    parts = plate.split()
    return " ".join([parts[0], "****", *parts[2:]]) if len(parts) >= 2 else "****"


def violations_to_csv(
    violations: List[Violation], plates: dict, show_raw_plates: bool
) -> str:
    output = StringIO()
    writer = csv.DictWriter(
        output, fieldnames=["track_id", "plat", "jenis", "frame", "timestamp_seconds"]
    )
    writer.writeheader()
    for violation in violations:
        writer.writerow(
            {
                "track_id": violation.track_id,
                "plat": display_plate(
                    plates[violation.track_id].plate, show_raw_plates
                ) if violation.track_id in plates else "",
                "jenis": violation.kind,
                "frame": violation.frame_idx,
                "timestamp_seconds": f"{violation.timestamp_seconds:.2f}",
            }
        )
    return output.getvalue()


st.set_page_config(page_title="Traffic Anomaly MVP (Indonesia)", layout="wide")
st.title("MVP Deteksi Anomali Lalu Lintas — CCTV Indonesia")
st.caption(
    "Demo rule-based di atas YOLOv8 + ByteTrack. Kalibrasi zona/arah "
    "manual per kamera; hasil bukan bukti pelanggaran resmi."
)
show_raw_plates = st.sidebar.checkbox(
    "Tampilkan nomor plat lengkap",
    value=False,
    help="Aktifkan hanya untuk penggunaan lokal yang sah. CSV mengikuti pilihan ini.",
)

try:
    cfg = load_config()
except (OSError, ValueError, yaml.YAMLError) as exc:
    st.error(f"Gagal membaca config.yaml: {exc}")
    st.stop()

uploaded = st.file_uploader("Upload video CCTV", type=["mp4", "avi", "mov"])

if uploaded is None:
    st.info("Upload klip CCTV pendek (<30 detik) untuk memulai.")
    st.stop()

suffix = Path(uploaded.name).suffix.lower()
temporary_path = None
try:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary_file:
        temporary_file.write(uploaded.getbuffer())
        temporary_path = Path(temporary_file.name)

    cap = cv2.VideoCapture(str(temporary_path))
    if not cap.isOpened():
        st.error("Video tidak dapat dibuka. Periksa format atau codec file.")
        st.stop()

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        st.error("Resolusi video tidak dapat dibaca.")
        st.stop()

    zone = resolve_zone(cfg, width, height)
    if len(zone) < 3:
        st.warning("Zona larangan belum valid; deteksi berhenti ilegal dinonaktifkan.")

    stationary_frames = max(5, round(float(cfg.get("stationary_seconds", 3.0)) * fps))
    classes = tuple(cfg.get("vehicle_classes", ["car", "motorcycle", "bus", "truck"]))
    detector = load_detector(
        str(PROJECT_ROOT / cfg.get("model_path", "yolov8n.pt")),
        float(cfg.get("confidence_threshold", 0.35)),
        classes,
    )
    tracker = ObjectTracker(
        history_len=max(stationary_frames, 30),
        stale_after_frames=max(round(fps * 5), 30),
    )
    monitor = ViolationMonitor(int(cfg.get("wrong_way_confirmation_frames", 8)))
    plate_cfg = cfg.get("plate_recognition", {})
    plate_recognizer = None
    plate_results: dict[int, PlateResult] = {}
    if plate_cfg.get("enabled", True):
        plate_recognizer = OllamaPlateRecognizer(
            model=plate_cfg.get("model", "qwen3-vl:8b"),
            base_url=plate_cfg.get("base_url", "http://127.0.0.1:11434"),
            timeout_seconds=float(plate_cfg.get("timeout_seconds", 30)),
            interval_frames=int(plate_cfg.get("interval_frames", round(fps))),
            max_attempts_per_track=int(plate_cfg.get("max_attempts_per_track", 3)),
            votes_required=int(plate_cfg.get("votes_required", 2)),
            min_crop_width=int(plate_cfg.get("min_vehicle_crop_width", 160)),
            min_crop_height=int(plate_cfg.get("min_vehicle_crop_height", 80)),
            min_sharpness=float(plate_cfg.get("min_sharpness", 35)),
        )
        ollama_ready, ollama_message = plate_recognizer.healthcheck()
        if ollama_ready:
            st.success(ollama_message)
            st.warning("Plat disamarkan secara default karena termasuk data sensitif.")
        else:
            st.warning(f"OCR plat dinonaktifkan untuk proses ini. {ollama_message}")
            plate_recognizer = None

    frame_placeholder = st.empty()
    progress_placeholder = st.progress(0, text="Menyiapkan pemrosesan…")
    stats_placeholder = st.empty()
    violations: List[Violation] = []
    frame_idx = 0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        tracked = tracker.update(detector.detect(frame))
        clean_frame = frame.copy()
        tracker_ids = tracked.tracker_id if tracked.tracker_id is not None else []
        class_names = tracked.data.get("class_name", ["vehicle"] * len(tracked))
        ollama_called_this_frame = False

        if len(zone) >= 3:
            cv2.polylines(frame, [np.asarray(zone, dtype=np.int32)], True, (0, 165, 255), 2)

        for xyxy, track_id, class_name in zip(tracked.xyxy, tracker_ids, class_names):
            track_id = int(track_id)
            class_name = str(class_name)
            road_point = ((xyxy[0] + xyxy[2]) / 2, xyxy[3])
            wrong_way = check_wrong_way(
                tracker,
                track_id,
                float(cfg["allowed_direction_deg"]),
                float(cfg["wrong_way_angle_tolerance_deg"]),
                float(cfg.get("wrong_way_min_displacement_px", 20)),
            )
            if monitor.update_wrong_way(track_id, wrong_way):
                violations.append(Violation(track_id, "wrong_way", frame_idx, frame_idx / fps))

            illegal_stop = len(zone) >= 3 and check_illegal_stop(
                tracker,
                track_id,
                road_point,
                zone,
                stationary_frames,
                float(cfg.get("stationary_pixel_threshold", 8)),
            )
            if illegal_stop and monitor.emit_once(track_id, "illegal_stop"):
                violations.append(Violation(track_id, "illegal_stop", frame_idx, frame_idx / fps))

            if plate_recognizer is not None and not ollama_called_this_frame:
                attempted, result = plate_recognizer.recognize_if_due(
                    track_id, frame_idx, crop_vehicle(clean_frame, xyxy)
                )
                ollama_called_this_frame = attempted
                if result is not None:
                    plate_results[track_id] = result

            is_wrong = (track_id, "wrong_way") in monitor.emitted
            is_stopped = (track_id, "illegal_stop") in monitor.emitted
            color = (0, 0, 255) if is_wrong else (0, 165, 255) if is_stopped else (0, 200, 0)
            cv2.rectangle(
                frame, (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3])), color, 2
            )
            cv2.circle(frame, (int(road_point[0]), int(road_point[1])), 3, color, -1)
            plate_label = (
                f" | {display_plate(plate_results[track_id].plate, show_raw_plates)}"
                if track_id in plate_results
                else ""
            )
            cv2.putText(
                frame,
                f"ID{track_id} | {class_name}{plate_label}",
                (int(xyxy[0]), max(15, int(xyxy[1]) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        monitor.cleanup(tracker.active_track_ids())
        frame_placeholder.image(frame, channels="BGR")
        if frame_idx % 10 == 0 or frame_idx == total_frames:
            counts = Counter(v.kind for v in violations)
            progress_placeholder.progress(
                min(frame_idx / total_frames, 1.0),
                text=f"Frame {frame_idx}/{total_frames} • {fps:.1f} FPS sumber",
            )
            stats_placeholder.write(
                f"Salah arah: {counts.get('wrong_way', 0)} | "
                f"Berhenti ilegal: {counts.get('illegal_stop', 0)}"
            )

    cap.release()
    progress_placeholder.progress(1.0, text="Pemrosesan selesai")
    st.subheader("Ringkasan Pelanggaran")
    if violations:
        rows = [
            {
                "track_id": v.track_id,
                "plat": display_plate(
                    plate_results[v.track_id].plate, show_raw_plates
                ) if v.track_id in plate_results else "Belum terbaca",
                "jenis": v.kind,
                "frame": v.frame_idx,
                "waktu (detik)": round(v.timestamp_seconds, 2),
            }
            for v in violations
        ]
        st.dataframe(rows, use_container_width=True)
        st.download_button(
            "Unduh hasil CSV",
            violations_to_csv(violations, plate_results, show_raw_plates),
            file_name="traffic_violations.csv",
            mime="text/csv",
        )
    else:
        st.write("Tidak ada anomali terdeteksi. Periksa kembali kalibrasi arah dan zona.")

    if plate_results:
        st.subheader("Hasil OCR Plat")
        st.dataframe(
            [
                {
                    "track_id": track_id,
                    "plat": display_plate(result.plate, show_raw_plates),
                    "confidence voting": round(result.confidence, 2),
                    "sampel valid": result.samples,
                }
                for track_id, result in sorted(plate_results.items())
            ],
            use_container_width=True,
        )
finally:
    if temporary_path is not None:
        temporary_path.unlink(missing_ok=True)
