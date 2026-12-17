"""Stateful, rule-based traffic anomaly detection."""
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Set, Tuple

if TYPE_CHECKING:
    from src.tracker import ObjectTracker

Point = Tuple[float, float]


@dataclass(frozen=True)
class Violation:
    track_id: int
    kind: str
    frame_idx: int
    timestamp_seconds: float


def point_in_polygon(point: Point, polygon: List[List[float]]) -> bool:
    """Return whether a point is inside a polygon using ray casting."""
    if len(polygon) < 3:
        return False
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def check_wrong_way(
    tracker: ObjectTracker,
    track_id: int,
    allowed_direction_deg: float,
    tolerance_deg: float,
    minimum_displacement_px: float = 20,
) -> bool:
    direction = tracker.get_direction_deg(track_id)
    if direction is None or tracker.get_displacement(track_id, window=15) < minimum_displacement_px:
        return False
    diff = abs((direction - allowed_direction_deg + 180) % 360 - 180)
    return diff >= 180 - tolerance_deg


def check_illegal_stop(
    tracker: ObjectTracker,
    track_id: int,
    road_contact_point: Point,
    no_stopping_zone: List[List[float]],
    stationary_frame_threshold: int,
    stationary_pixel_threshold: float,
) -> bool:
    return point_in_polygon(road_contact_point, no_stopping_zone) and tracker.is_stationary(
        track_id, stationary_frame_threshold, stationary_pixel_threshold
    )


class ViolationMonitor:
    """Confirm noisy rules across frames and emit each violation once per track."""

    def __init__(self, wrong_way_confirmation_frames: int = 8):
        self.confirmation_frames = wrong_way_confirmation_frames
        self.wrong_way_streak: Dict[int, int] = {}
        self.emitted: Set[Tuple[int, str]] = set()

    def update_wrong_way(self, track_id: int, matches_rule: bool) -> bool:
        self.wrong_way_streak[track_id] = (
            self.wrong_way_streak.get(track_id, 0) + 1 if matches_rule else 0
        )
        key = (track_id, "wrong_way")
        if self.wrong_way_streak[track_id] >= self.confirmation_frames and key not in self.emitted:
            self.emitted.add(key)
            return True
        return False

    def emit_once(self, track_id: int, kind: str) -> bool:
        key = (track_id, kind)
        if key in self.emitted:
            return False
        self.emitted.add(key)
        return True

    def cleanup(self, active_track_ids: Set[int]) -> None:
        self.wrong_way_streak = {
            track_id: streak
            for track_id, streak in self.wrong_way_streak.items()
            if track_id in active_track_ids
        }
