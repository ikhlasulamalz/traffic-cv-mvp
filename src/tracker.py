"""ByteTrack wrapper with bounded trajectory history."""
from __future__ import annotations

from collections import defaultdict, deque
from typing import TYPE_CHECKING, Deque, Dict, List, Set, Tuple

import numpy as np

if TYPE_CHECKING:
    from src.detector import Detection
    import supervision as sv

Point = Tuple[float, float]


class ObjectTracker:
    def __init__(self, history_len: int = 120, stale_after_frames: int = 150):
        import supervision as sv

        self.tracker = sv.ByteTrack()
        self.history_len = history_len
        self.stale_after_frames = stale_after_frames
        self.history: Dict[int, Deque[Point]] = defaultdict(
            lambda: deque(maxlen=self.history_len)
        )
        self.last_seen: Dict[int, int] = {}
        self.frame_idx = 0

    def update(self, detections: List[Detection]) -> sv.Detections:
        self.frame_idx += 1
        if not detections:
            sv_dets = sv.Detections.empty()
        else:
            sv_dets = sv.Detections(
                xyxy=np.asarray([d.xyxy for d in detections], dtype=float),
                confidence=np.asarray([d.confidence for d in detections], dtype=float),
                data={"class_name": np.asarray([d.class_name for d in detections])},
            )

        tracked = self.tracker.update_with_detections(sv_dets)
        tracker_ids = tracked.tracker_id if tracked.tracker_id is not None else []
        for xyxy, track_id in zip(tracked.xyxy, tracker_ids):
            track_id = int(track_id)
            center = ((xyxy[0] + xyxy[2]) / 2, xyxy[3])
            self.history[track_id].append(center)
            self.last_seen[track_id] = self.frame_idx

        self._remove_stale_tracks()
        return tracked

    def _remove_stale_tracks(self) -> None:
        stale_ids = [
            track_id
            for track_id, last_frame in self.last_seen.items()
            if self.frame_idx - last_frame > self.stale_after_frames
        ]
        for track_id in stale_ids:
            self.history.pop(track_id, None)
            self.last_seen.pop(track_id, None)

    def active_track_ids(self) -> Set[int]:
        return {
            track_id
            for track_id, last_frame in self.last_seen.items()
            if self.frame_idx - last_frame <= self.stale_after_frames
        }

    def get_direction_deg(self, track_id: int, window: int = 15) -> float | None:
        """Estimate direction with a least-squares line over recent positions."""
        hist = self.history.get(track_id)
        if hist is None or len(hist) < 5:
            return None
        points = np.asarray(list(hist)[-window:], dtype=float)
        time_axis = np.arange(len(points), dtype=float)
        dx = np.polyfit(time_axis, points[:, 0], 1)[0] * (len(points) - 1)
        dy = np.polyfit(time_axis, points[:, 1], 1)[0] * (len(points) - 1)
        if np.hypot(dx, dy) < 2:
            return None
        return float(np.degrees(np.arctan2(dy, dx)) % 360)

    def get_displacement(self, track_id: int, window: int | None = None) -> float:
        hist = self.history.get(track_id)
        if hist is None or len(hist) < 5:
            return float("inf")
        points = list(hist)[-window:] if window else list(hist)
        return float(np.hypot(points[-1][0] - points[0][0], points[-1][1] - points[0][1]))

    def is_stationary(self, track_id: int, required_frames: int, radius_px: float) -> bool:
        """True when every recent position stays near the window's median point."""
        hist = self.history.get(track_id)
        if hist is None or len(hist) < required_frames:
            return False
        points = np.asarray(list(hist)[-required_frames:], dtype=float)
        center = np.median(points, axis=0)
        distances = np.linalg.norm(points - center, axis=1)
        return bool(np.max(distances) <= radius_px)
