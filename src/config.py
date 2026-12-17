"""Typed configuration loading and validation for the application."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml

Point = tuple[float, float]


@dataclass(frozen=True)
class PlateRecognitionConfig:
    enabled: bool = True
    model: str = "qwen3-vl:8b"
    base_url: str = "http://127.0.0.1:11434"
    timeout_seconds: float = 30.0
    interval_frames: int = 25
    max_attempts_per_track: int = 3
    votes_required: int = 2
    min_vehicle_crop_width: int = 160
    min_vehicle_crop_height: int = 80
    min_sharpness: float = 35.0


@dataclass(frozen=True)
class AppConfig:
    model_path: str
    confidence_threshold: float
    allowed_direction_deg: float
    wrong_way_angle_tolerance_deg: float
    wrong_way_min_displacement_px: float
    wrong_way_confirmation_frames: int
    no_stopping_zone_normalized: tuple[Point, ...]
    stationary_seconds: float
    stationary_pixel_threshold: float
    vehicle_classes: tuple[str, ...]
    plate_recognition: PlateRecognitionConfig

    def zone_for_frame(self, width: int, height: int) -> list[list[float]]:
        return [[x * width, y * height] for x, y in self.no_stopping_zone_normalized]


def load_config(path: Path) -> AppConfig:
    """Load YAML settings and fail early with an actionable error."""
    with path.open(encoding="utf-8") as config_file:
        raw = yaml.safe_load(config_file) or {}
    if not isinstance(raw, dict):
        raise ValueError("config.yaml harus berisi mapping YAML.")

    required = ("allowed_direction_deg", "wrong_way_angle_tolerance_deg")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"Konfigurasi wajib belum diisi: {', '.join(missing)}")

    zone = _parse_normalized_zone(raw.get("no_stopping_zone_normalized", ()))
    plate_raw = raw.get("plate_recognition", {})
    if not isinstance(plate_raw, dict):
        raise ValueError("plate_recognition harus berupa mapping YAML.")
    plate_config = PlateRecognitionConfig(**_pick(plate_raw, PlateRecognitionConfig))
    config = AppConfig(
        model_path=str(raw.get("model_path", "yolov8n.pt")),
        confidence_threshold=float(raw.get("confidence_threshold", 0.35)),
        allowed_direction_deg=float(raw["allowed_direction_deg"]),
        wrong_way_angle_tolerance_deg=float(raw["wrong_way_angle_tolerance_deg"]),
        wrong_way_min_displacement_px=float(raw.get("wrong_way_min_displacement_px", 20)),
        wrong_way_confirmation_frames=int(raw.get("wrong_way_confirmation_frames", 8)),
        no_stopping_zone_normalized=zone,
        stationary_seconds=float(raw.get("stationary_seconds", 3.0)),
        stationary_pixel_threshold=float(raw.get("stationary_pixel_threshold", 8)),
        vehicle_classes=tuple(raw.get("vehicle_classes", ("car", "motorcycle", "bus", "truck"))),
        plate_recognition=plate_config,
    )
    _validate(config)
    return config


def _pick(values: dict[str, Any], cls: type[Any]) -> dict[str, Any]:
    return {name: values[name] for name in cls.__dataclass_fields__ if name in values}


def _parse_normalized_zone(value: Sequence[Sequence[float]]) -> tuple[Point, ...]:
    zone = tuple((float(point[0]), float(point[1])) for point in value)
    if zone and len(zone) < 3:
        raise ValueError("no_stopping_zone_normalized memerlukan minimal 3 titik.")
    if any(not 0 <= coordinate <= 1 for point in zone for coordinate in point):
        raise ValueError("Koordinat zona normalized harus berada di rentang 0 sampai 1.")
    return zone


def _validate(config: AppConfig) -> None:
    if not 0 < config.confidence_threshold <= 1:
        raise ValueError("confidence_threshold harus berada di rentang (0, 1].")
    if not 0 <= config.allowed_direction_deg < 360:
        raise ValueError("allowed_direction_deg harus berada di rentang [0, 360).")
    if not 0 < config.wrong_way_angle_tolerance_deg <= 180:
        raise ValueError("wrong_way_angle_tolerance_deg harus berada di rentang (0, 180].")
    if config.stationary_seconds <= 0 or config.wrong_way_confirmation_frames < 1:
        raise ValueError("Durasi dan jumlah frame konfirmasi harus bernilai positif.")
