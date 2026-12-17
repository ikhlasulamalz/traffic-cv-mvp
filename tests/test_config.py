import tempfile
import unittest
from pathlib import Path

from src.config import load_config


class ConfigTests(unittest.TestCase):
    def write_config(self, content: str) -> Path:
        handle = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
        self.addCleanup(lambda: Path(handle.name).unlink(missing_ok=True))
        handle.write(content)
        handle.close()
        return Path(handle.name)

    def test_loads_typed_configuration_and_scales_zone(self):
        path = self.write_config("""allowed_direction_deg: 90
wrong_way_angle_tolerance_deg: 60
no_stopping_zone_normalized: [[0, 0], [1, 0], [1, 1]]
""")
        config = load_config(path)
        self.assertEqual(config.vehicle_classes, ("car", "motorcycle", "bus", "truck"))
        self.assertEqual(config.zone_for_frame(200, 100), [[0.0, 0.0], [200.0, 0.0], [200.0, 100.0]])

    def test_rejects_zone_outside_normalized_range(self):
        path = self.write_config("""allowed_direction_deg: 90
wrong_way_angle_tolerance_deg: 60
no_stopping_zone_normalized: [[0, 0], [1.1, 0], [1, 1]]
""")
        with self.assertRaisesRegex(ValueError, "rentang"):
            load_config(path)


if __name__ == "__main__":
    unittest.main()
