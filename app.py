"""Streamlit presentation layer for the Traffic CV MVP."""
from __future__ import annotations

import csv
import tempfile
from io import StringIO
from pathlib import Path

import streamlit as st

from src.config import load_config
from src.detector import VehicleDetector
from src.pipeline import process_video
from src.plate_recognizer import OllamaPlateRecognizer, PlateResult

PROJECT_ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_detector(model_path: str, confidence: float, classes: tuple[str, ...]) -> VehicleDetector:
    return VehicleDetector(model_path, confidence, classes)


def display_plate(plate: str, show_raw: bool) -> str:
    """Mask sensitive plate data unless the operator explicitly opts in."""
    if show_raw:
        return plate
    parts = plate.split()
    return " ".join([parts[0], "****", *parts[2:]]) if len(parts) >= 2 else "****"


def violations_to_csv(violations, plates: dict[int, PlateResult], show_raw: bool) -> str:
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=["track_id", "plat", "jenis", "frame", "timestamp_seconds"])
    writer.writeheader()
    for item in violations:
        plate = plates.get(item.track_id)
        writer.writerow({"track_id": item.track_id, "plat": display_plate(plate.plate, show_raw) if plate else "",
                         "jenis": item.kind, "frame": item.frame_idx, "timestamp_seconds": f"{item.timestamp_seconds:.2f}"})
    return output.getvalue()


def main() -> None:
    st.set_page_config(page_title="Traffic Anomaly MVP (Indonesia)", layout="wide")
    st.title("MVP Deteksi Anomali Lalu Lintas — CCTV Indonesia")
    st.caption("Demo rule-based di atas YOLOv8 + ByteTrack. Kalibrasi zona/arah manual per kamera; hasil bukan bukti pelanggaran resmi.")
    show_raw = st.sidebar.checkbox("Tampilkan nomor plat lengkap", value=False, help="Aktifkan hanya untuk penggunaan lokal yang sah. CSV mengikuti pilihan ini.")
    try:
        config = load_config(PROJECT_ROOT / "config.yaml")
    except (OSError, ValueError) as exc:
        st.error(f"Gagal membaca config.yaml: {exc}")
        st.stop()
    uploaded = st.file_uploader("Upload video CCTV", type=["mp4", "avi", "mov"])
    if uploaded is None:
        st.info("Upload klip CCTV pendek (<30 detik) untuk memulai.")
        return
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix.lower()) as temp:
        temp.write(uploaded.getbuffer())
        video_path = Path(temp.name)
    try:
        detector = load_detector(str(PROJECT_ROOT / config.model_path), config.confidence_threshold, config.vehicle_classes)
        recognizer = _create_recognizer(config)
        frame_view, progress, stats = st.empty(), st.progress(0, text="Menyiapkan pemrosesan…"), st.empty()
        def render(frame, index, total, fps, counts):
            frame_view.image(frame, channels="BGR")
            if index % 10 == 0 or index == total:
                progress.progress(min(index / total, 1.0), text=f"Frame {index}/{total} • {fps:.1f} FPS sumber")
                stats.write(f"Salah arah: {counts.get('wrong_way', 0)} | Berhenti ilegal: {counts.get('illegal_stop', 0)}")
        result = process_video(video_path, config, detector, render, recognizer)
        progress.progress(1.0, text="Pemrosesan selesai")
        _render_results(result.violations, result.plates, show_raw)
    except ValueError as exc:
        st.error(str(exc))
    finally:
        video_path.unlink(missing_ok=True)


def _create_recognizer(config):
    settings = config.plate_recognition
    if not settings.enabled:
        return None
    recognizer = OllamaPlateRecognizer(
        model=settings.model, base_url=settings.base_url, timeout_seconds=settings.timeout_seconds,
        interval_frames=settings.interval_frames, max_attempts_per_track=settings.max_attempts_per_track,
        votes_required=settings.votes_required, min_crop_width=settings.min_vehicle_crop_width,
        min_crop_height=settings.min_vehicle_crop_height, min_sharpness=settings.min_sharpness,
    )
    ready, message = recognizer.healthcheck()
    if ready:
        st.success(message)
        return recognizer
    st.warning(f"OCR plat dinonaktifkan untuk proses ini. {message}")
    return None


def _render_results(violations, plates, show_raw) -> None:
    st.subheader("Ringkasan Pelanggaran")
    if not violations:
        st.write("Tidak ada anomali terdeteksi. Periksa kembali kalibrasi arah dan zona.")
        return
    rows = [{"track_id": item.track_id, "plat": display_plate(plates[item.track_id].plate, show_raw) if item.track_id in plates else "Belum terbaca", "jenis": item.kind, "frame": item.frame_idx, "waktu (detik)": round(item.timestamp_seconds, 2)} for item in violations]
    st.dataframe(rows, use_container_width=True)
    st.download_button("Unduh hasil CSV", violations_to_csv(violations, plates, show_raw), file_name="traffic_violations.csv", mime="text/csv")


if __name__ == "__main__":
    main()
