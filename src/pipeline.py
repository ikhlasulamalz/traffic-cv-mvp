"""Video-processing orchestration independent from Streamlit."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from src.anomaly_rules import Violation, ViolationMonitor, check_illegal_stop, check_wrong_way
from src.config import AppConfig
from src.detector import VehicleDetector
from src.plate_recognizer import OllamaPlateRecognizer, PlateResult, crop_vehicle
from src.tracker import ObjectTracker

FrameCallback = Callable[[np.ndarray, int, int, float, Counter[str]], None]


@dataclass
class ProcessingResult:
    violations: list[Violation] = field(default_factory=list)
    plates: dict[int, PlateResult] = field(default_factory=dict)
    fps: float = 0.0
    total_frames: int = 0


def process_video(video_path: Path, config: AppConfig, detector: VehicleDetector,
                  on_frame: Optional[FrameCallback] = None,
                  recognizer: Optional[OllamaPlateRecognizer] = None) -> ProcessingResult:
    """Detect, track, and evaluate violations in a single local video."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("Video tidak dapat dibuka. Periksa format atau codec file.")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        total = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise ValueError("Resolusi video tidak dapat dibaca.")
        zone, stationary_frames = config.zone_for_frame(width, height), max(5, round(config.stationary_seconds * fps))
        tracker = ObjectTracker(max(stationary_frames, 30), max(round(fps * 5), 30))
        monitor, result, frame_idx = ViolationMonitor(config.wrong_way_confirmation_frames), ProcessingResult(fps=fps, total_frames=total), 0
        while capture.isOpened():
            ok, frame = capture.read()
            if not ok:
                break
            frame_idx += 1
            tracked = tracker.update(detector.detect(frame))
            _evaluate(frame, tracked, tracker, monitor, config, zone, stationary_frames, frame_idx, fps, result, recognizer)
            _annotate(frame, tracked, monitor, zone)
            monitor.cleanup(tracker.active_track_ids())
            if on_frame:
                on_frame(frame, frame_idx, total, fps, Counter(v.kind for v in result.violations))
        return result
    finally:
        capture.release()


def _evaluate(frame, tracked, tracker, monitor, config, zone, stationary_frames, frame_idx, fps, result, recognizer) -> None:
    track_ids = tracked.tracker_id if tracked.tracker_id is not None else []
    ocr_attempted = False
    for xyxy, raw_id in zip(tracked.xyxy, track_ids):
        track_id, contact = int(raw_id), ((xyxy[0] + xyxy[2]) / 2, xyxy[3])
        wrong_way = check_wrong_way(tracker, track_id, config.allowed_direction_deg, config.wrong_way_angle_tolerance_deg, config.wrong_way_min_displacement_px)
        if monitor.update_wrong_way(track_id, wrong_way):
            result.violations.append(Violation(track_id, "wrong_way", frame_idx, frame_idx / fps))
        stopped = len(zone) >= 3 and check_illegal_stop(tracker, track_id, contact, zone, stationary_frames, config.stationary_pixel_threshold)
        if stopped and monitor.emit_once(track_id, "illegal_stop"):
            result.violations.append(Violation(track_id, "illegal_stop", frame_idx, frame_idx / fps))
        if recognizer and not ocr_attempted:
            attempted, plate = recognizer.recognize_if_due(track_id, frame_idx, crop_vehicle(frame, xyxy))
            ocr_attempted = attempted
            if plate:
                result.plates[track_id] = plate


def _annotate(frame, tracked, monitor, zone) -> None:
    if len(zone) >= 3:
        cv2.polylines(frame, [np.asarray(zone, dtype=np.int32)], True, (0, 165, 255), 2)
    ids = tracked.tracker_id if tracked.tracker_id is not None else []
    names = tracked.data.get("class_name", ["vehicle"] * len(tracked))
    for xyxy, raw_id, name in zip(tracked.xyxy, ids, names):
        track_id = int(raw_id)
        color = (0, 0, 255) if (track_id, "wrong_way") in monitor.emitted else (0, 165, 255) if (track_id, "illegal_stop") in monitor.emitted else (0, 200, 0)
        cv2.rectangle(frame, tuple(xyxy[:2].astype(int)), tuple(xyxy[2:].astype(int)), color, 2)
        cv2.putText(frame, f"ID{track_id} | {name}", (int(xyxy[0]), max(15, int(xyxy[1]) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
