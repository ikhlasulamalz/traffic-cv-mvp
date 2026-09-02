import unittest

import numpy as np

from src.plate_recognizer import (
    OllamaPlateRecognizer,
    crop_is_readable,
    crop_vehicle,
    normalize_plate,
)


class PlateNormalizationTests(unittest.TestCase):
    def test_normalizes_common_indonesian_plate(self):
        self.assertEqual(normalize_plate("b 1234 xyz"), "B 1234 XYZ")
        self.assertEqual(normalize_plate("AB-12-CD"), "AB 12 CD")

    def test_rejects_unreliable_text(self):
        self.assertIsNone(normalize_plate("tidak terlihat"))
        self.assertIsNone(normalize_plate("12345678"))
        self.assertIsNone(normalize_plate("B 12345 ABC"))


class CropTests(unittest.TestCase):
    def test_crop_is_clamped_to_frame(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        crop = crop_vehicle(frame, np.array([-10, -5, 80, 50]))
        self.assertGreater(crop.size, 0)
        self.assertLessEqual(crop.shape[0], 100)
        self.assertLessEqual(crop.shape[1], 200)

    def test_quality_gate_rejects_small_or_blurry_crop(self):
        small = np.zeros((20, 20, 3), dtype=np.uint8)
        blurry = np.zeros((100, 200, 3), dtype=np.uint8)
        self.assertFalse(crop_is_readable(small, 100, 50, 0))
        self.assertFalse(crop_is_readable(blurry, 100, 50, 10))


class VotingTests(unittest.TestCase):
    def test_requires_repeated_result(self):
        recognizer = OllamaPlateRecognizer(
            interval_frames=1,
            votes_required=2,
            max_attempts_per_track=3,
            min_crop_width=1,
            min_crop_height=1,
            min_sharpness=0,
        )
        recognizer._request_ocr = lambda crop: "B 1234 XYZ"
        crop = np.zeros((10, 10, 3), dtype=np.uint8)

        attempted, result = recognizer.recognize_if_due(1, 1, crop)
        self.assertTrue(attempted)
        self.assertIsNone(result)
        attempted, result = recognizer.recognize_if_due(1, 2, crop)
        self.assertTrue(attempted)
        self.assertEqual(result.plate, "B 1234 XYZ")
        self.assertEqual(result.confidence, 1.0)


if __name__ == "__main__":
    unittest.main()
