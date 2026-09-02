"""Optional Ollama vision integration for Indonesian license-plate OCR."""
from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Counter as CounterType, Dict, Optional, Tuple

import cv2
import numpy as np

INDONESIAN_PLATE_PATTERN = re.compile(r"^[A-Z]{1,2}[0-9]{1,4}[A-Z]{0,3}$")


@dataclass(frozen=True)
class PlateResult:
    plate: str
    confidence: float
    samples: int


def normalize_plate(value: str) -> Optional[str]:
    """Normalize and conservatively validate a common Indonesian plate format."""
    normalized = re.sub(r"[^A-Z0-9]", "", str(value).upper())
    if not INDONESIAN_PLATE_PATTERN.fullmatch(normalized):
        return None
    match = re.fullmatch(r"([A-Z]{1,2})([0-9]{1,4})([A-Z]{0,3})", normalized)
    if match is None:
        return None
    return " ".join(part for part in match.groups() if part)


def crop_vehicle(frame: np.ndarray, xyxy: np.ndarray, padding_ratio: float = 0.04) -> np.ndarray:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = map(float, xyxy)
    pad_x = (x2 - x1) * padding_ratio
    pad_y = (y2 - y1) * padding_ratio
    left = max(0, int(x1 - pad_x))
    top = max(0, int(y1 - pad_y))
    right = min(width, int(x2 + pad_x))
    bottom = min(height, int(y2 + pad_y))
    return frame[top:bottom, left:right]


def crop_is_readable(crop: np.ndarray, min_width: int, min_height: int, min_sharpness: float) -> bool:
    if crop.size == 0 or crop.shape[1] < min_width or crop.shape[0] < min_height:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()) >= min_sharpness


class OllamaPlateRecognizer:
    def __init__(
        self,
        model: str = "qwen3-vl:8b",
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 30,
        interval_frames: int = 30,
        max_attempts_per_track: int = 3,
        votes_required: int = 2,
        min_crop_width: int = 160,
        min_crop_height: int = 80,
        min_sharpness: float = 35,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.interval_frames = interval_frames
        self.max_attempts = max_attempts_per_track
        self.votes_required = votes_required
        self.min_crop_width = min_crop_width
        self.min_crop_height = min_crop_height
        self.min_sharpness = min_sharpness
        self.attempts: Dict[int, int] = defaultdict(int)
        self.last_attempt_frame: Dict[int, int] = {}
        self.votes: Dict[int, CounterType[str]] = defaultdict(Counter)
        self.results: Dict[int, PlateResult] = {}
        self.last_error: Optional[str] = None

    def healthcheck(self) -> Tuple[bool, str]:
        try:
            request = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(request, timeout=2) as response:
                payload = json.loads(response.read().decode("utf-8"))
            models = {item.get("name", "") for item in payload.get("models", [])}
            model_available = self.model in models
            if not model_available:
                return False, f"Model {self.model} belum tersedia. Jalankan: ollama pull {self.model}"
            return True, f"Ollama siap dengan {self.model}"
        except (OSError, ValueError, urllib.error.URLError) as exc:
            return False, f"Ollama tidak dapat dihubungi: {exc}"

    def should_attempt(self, track_id: int, frame_idx: int) -> bool:
        if track_id in self.results or self.attempts[track_id] >= self.max_attempts:
            return False
        last_frame = self.last_attempt_frame.get(track_id)
        return last_frame is None or frame_idx - last_frame >= self.interval_frames

    def recognize_if_due(
        self, track_id: int, frame_idx: int, vehicle_crop: np.ndarray
    ) -> Tuple[bool, Optional[PlateResult]]:
        """Return (API request attempted, stable result if available)."""
        if not self.should_attempt(track_id, frame_idx):
            return False, self.results.get(track_id)
        if not crop_is_readable(
            vehicle_crop, self.min_crop_width, self.min_crop_height, self.min_sharpness
        ):
            return False, None

        self.attempts[track_id] += 1
        self.last_attempt_frame[track_id] = frame_idx
        plate = self._request_ocr(vehicle_crop)
        if plate is None:
            return True, None

        self.votes[track_id][plate] += 1
        winner, count = self.votes[track_id].most_common(1)[0]
        valid_samples = sum(self.votes[track_id].values())
        if count >= self.votes_required:
            self.results[track_id] = PlateResult(winner, count / valid_samples, valid_samples)
        return True, self.results.get(track_id)

    def _request_ocr(self, crop: np.ndarray) -> Optional[str]:
        scale = max(1.0, 640 / max(crop.shape[:2]))
        if scale > 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            return None

        schema = {
            "type": "object",
            "properties": {
                "readable": {"type": "boolean"},
                "plate": {"type": "string"},
            },
            "required": ["readable", "plate"],
            "additionalProperties": False,
        }
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Baca nomor plat kendaraan Indonesia pada gambar ini. "
                        "Jangan menebak. Jika tidak terlihat jelas, readable=false dan plate=''. "
                        "Abaikan tulisan lain, tanggal pajak, logo, dan nomor kendaraan pada bodi."
                    ),
                    "images": [base64.b64encode(encoded.tobytes()).decode("ascii")],
                }
            ],
            "format": schema,
            "stream": False,
            "options": {"temperature": 0},
            "keep_alive": "5m",
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
            content = json.loads(body["message"]["content"])
            if not content.get("readable"):
                return None
            self.last_error = None
            return normalize_plate(content.get("plate", ""))
        except (KeyError, json.JSONDecodeError, OSError, ValueError, urllib.error.URLError) as exc:
            self.last_error = str(exc)
            return None
