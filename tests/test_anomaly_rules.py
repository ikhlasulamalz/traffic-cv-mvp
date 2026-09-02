import unittest
from collections import deque

from src.anomaly_rules import (
    ViolationMonitor,
    check_illegal_stop,
    check_wrong_way,
    point_in_polygon,
)
from src.tracker import ObjectTracker


class FakeTracker:
    def __init__(self, direction=None, displacement=float("inf"), stationary=False):
        self.direction = direction
        self.displacement = displacement
        self.stationary = stationary

    def get_direction_deg(self, track_id):
        return self.direction

    def get_displacement(self, track_id, window=None):
        return self.displacement

    def is_stationary(self, track_id, required_frames, radius_px):
        return self.stationary


class PolygonTests(unittest.TestCase):
    def test_inside_and_outside_polygon(self):
        square = [[0, 0], [10, 0], [10, 10], [0, 10]]
        self.assertTrue(point_in_polygon((5, 5), square))
        self.assertFalse(point_in_polygon((15, 5), square))

    def test_invalid_polygon_is_false(self):
        self.assertFalse(point_in_polygon((0, 0), [[0, 0], [1, 1]]))


class RuleTests(unittest.TestCase):
    def test_wrong_way_requires_meaningful_motion(self):
        self.assertFalse(check_wrong_way(FakeTracker(270, 5), 1, 90, 60, 20))
        self.assertTrue(check_wrong_way(FakeTracker(270, 50), 1, 90, 60, 20))

    def test_direction_wraparound_is_not_wrong_way(self):
        self.assertFalse(check_wrong_way(FakeTracker(355, 50), 1, 5, 20, 20))

    def test_illegal_stop_requires_zone_and_full_stationary_window(self):
        zone = [[0, 0], [10, 0], [10, 10], [0, 10]]
        self.assertTrue(check_illegal_stop(FakeTracker(stationary=True), 1, (5, 5), zone, 30, 8))
        self.assertFalse(check_illegal_stop(FakeTracker(stationary=True), 1, (15, 5), zone, 30, 8))
        self.assertFalse(check_illegal_stop(FakeTracker(stationary=False), 1, (5, 5), zone, 30, 8))

    def test_monitor_confirms_and_emits_once(self):
        monitor = ViolationMonitor(wrong_way_confirmation_frames=3)
        self.assertFalse(monitor.update_wrong_way(7, True))
        self.assertFalse(monitor.update_wrong_way(7, True))
        self.assertTrue(monitor.update_wrong_way(7, True))
        self.assertFalse(monitor.update_wrong_way(7, True))


class TrackerMathTests(unittest.TestCase):
    def tracker_with_points(self, points):
        tracker = ObjectTracker.__new__(ObjectTracker)
        tracker.history = {1: deque(points, maxlen=120)}
        return tracker

    def test_stationary_uses_entire_window(self):
        stable = self.tracker_with_points([(100 + i % 2, 200) for i in range(30)])
        moving = self.tracker_with_points([(i, 200) for i in range(30)])
        self.assertTrue(stable.is_stationary(1, 30, 2))
        self.assertFalse(moving.is_stationary(1, 30, 2))

    def test_direction_uses_trajectory_regression(self):
        tracker = self.tracker_with_points([(100, i * 10) for i in range(15)])
        self.assertAlmostEqual(tracker.get_direction_deg(1), 90.0, places=3)


if __name__ == "__main__":
    unittest.main()
