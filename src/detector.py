"""
Wrapper deteksi objek berbasis YOLOv8 pretrained (COCO).

Catatan jujur: model ini dilatih di dataset Barat (COCO), BUKAN kondisi
jalan Indonesia. Bagian dari nilai proyek ini justru mendokumentasikan
di mana model ini gagal (motor berdempetan, sudut kamera ekstrem,
oklusi tinggi) sebagai bukti domain gap.
"""
from dataclasses import dataclass
from typing import Iterable, List

import numpy as np
from ultralytics import YOLO

COCO_RELEVANT_CLASSES = {"car", "motorcycle", "bus", "truck", "person"}


@dataclass
class Detection:
    xyxy: np.ndarray       # [x1, y1, x2, y2]
    class_name: str
    confidence: float


class VehicleDetector:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.35,
        allowed_classes: Iterable[str] = COCO_RELEVANT_CLASSES,
    ):
        """
        model_path: gunakan 'yolov8n.pt' untuk baseline cepat (pretrained COCO).
        Setelah domain-gap terdokumentasi, ganti ke checkpoint hasil
        fine-tuning lokal (mis. 'runs/detect/train/weights/best.pt').
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.allowed_classes = set(allowed_classes)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model(frame, verbose=False, conf=self.conf_threshold)[0]
        detections = []
        for box in results.boxes:
            class_name = self.model.names[int(box.cls[0])]
            if class_name not in self.allowed_classes:
                continue
            detections.append(
                Detection(
                    xyxy=box.xyxy[0].cpu().numpy(),
                    class_name=class_name,
                    confidence=float(box.conf[0]),
                )
            )
        return detections
