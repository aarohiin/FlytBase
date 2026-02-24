"""
Unit tests for the UAV Strategic Deconfliction System.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import unittest
import numpy as np
from datetime import datetime, timedelta

from src.models import Waypoint, DroneMission, TimeWindow, FlightSchedule, Conflict
from src.deconfliction import (
    DeconflictionEngine, PathInterpolator, SpatialDeconfliction
)


class TestWaypoint(unittest.TestCase):
    """Test Waypoint class."""
    
    def test_waypoint_creation(self):
        wp = Waypoint(x=10, y=20, z=30, speed=5)
        self.assertEqual(wp.x, 10)
        self.assertEqual(wp.y, 20)
        self.assertEqual(wp.z, 30)
        self.assertEqual(wp.speed, 5)
    
    def test_waypoint_to_array(self):
        wp = Waypoint(x=1, y=2, z=3)
        arr = wp.to_array()
        np.testing.assert_array_equal(arr, np.array([1, 2, 3]))
    
    def test_waypoint_distance(self):
        wp1 = Waypoint(x=0, y=0, z=0)
        wp2 = Waypoint(x=3, y=4, z=0)
        self.assertEqual(wp1.distance_to(wp2), 5.0)


class TestTimeWindow(unittest.TestCase):
    """Test TimeWindow class."""
    
    def setUp(self):
        self.start = datetime(2024, 1, 1, 10, 0, 0)
        self.end = datetime(2024, 1, 1, 11, 0, 0)
        self.window = TimeWindow(self.start, self.end)
    
    def test_duration(self):
        self.assertEqual(self.window.duration(), timedelta(hours=1))
    
    def test_contains(self):
        middle = datetime(2024, 1, 1, 10, 30, 0)
        self.assertTrue(self.window.contains(middle))
        
        before = datetime(2024, 1, 1, 9, 0, 0)
        self.assertFalse(self.window.contains(before))
    
    def test_overlaps(self):
        # Overlapping window
        other = TimeWindow(
            datetime(2024, 1, 1, 10, 30, 0),
            datetime(2024, 1, 1, 11, 30, 0)
        )
        self.assertTrue(self.window.overlaps(other))
        
        # Non-overlapping window
        other2 = TimeWindow(
            datetime(2024, 1, 1, 12, 0, 0),
            datetime(2024, 1, 1, 13, 0, 0)
        )
        self.assertFalse(self.window.overlaps(other2))


class TestDroneMission(unittest.TestCase):
    """Test DroneMission class."""
    
    def setUp(self):
        self.base_time = datetime(2024, 1, 1, 10, 0, 0)
        self.waypoints = [
            Waypoint(x=0, y=0, z=10, speed=5),
            Waypoint(x=100, y=0, z=10, speed=5),
            Waypoint(x=100, y=100, z=10, speed=5),
        ]
        self.mission = DroneMission(
            drone_id="test_drone",
            waypoints=self.waypoints,
            time_window=TimeWindow(self.base_time, self.base_time + timedelta(minutes=10)),
            safety_buffer=10.0
        )
    
    def test_total_distance(self):
        # Distance should be 100 + 100 = 200
        self.assertEqual(self.mission.total_distance(), 200.0)
    
    def test_mission_validation(self):
        # Should raise error for single waypoint
        with self.assertRaises(ValueError):
            DroneMission(
                drone_id="bad",
                waypoints=[Waypoint(x=0, y=0)],
                time_window=TimeWindow(self.base_time, self.base_time + timedelta(minutes=5)),
                safety_buffer=10.0
            )
        
        # Should raise error for negative safety buffer
        with self.assertRaises(ValueError):
            DroneMission(
                drone_id="bad",
                waypoints=self.waypoints,
                time_window=TimeWindow(self.base_time, self.base_time + timedelta(minutes=5)),
                safety_buffer=-5.0
            )


class TestPathInterpolator(unittest.TestCase):
    """Test PathInterpolator class."""
    
    def test_linear_interpolate(self):
        p1 = np.array([0, 0, 0])
        p2 = np.array([10, 10, 10])
        
        # Test midpoint
        result = PathInterpolator.linear_interpolate(p1, p2, 0.5)
        np.testing.assert_array_equal(result, np.array([5, 5, 5]))
        
        # Test start point
        result = PathInterpolator.linear_interpolate(p1, p2, 0)
        np.testing.assert_array_equal(result, p1)
        
        # Test end point
        result = PathInterpolator.linear_interpolate(p1, p2, 1)
        np.testing.assert_array_equal(result, p2)
    
    def test_sample_path(self):
        waypoints = [
            Waypoint(x=0, y=0, z=0),
            Waypoint(x=10, y=0, z=0),
            Waypoint(x=10, y=10, z=0),
        ]
        
        samples = PathInterpolator.sample_path(waypoints, num_samples=5)
        self.assertEqual(len(samples), 5)
        
        # First sample should be at start
        np.testing.assert_array_almost_equal(samples[0], np.array([0, 0, 0]))
        
        # Last sample should be at end
        np.testing.assert_array_almost_equal(samples[-1], np.array([10, 10, 0]))


class TestSpatialDeconfliction(unittest.TestCase):
    """Test SpatialDeconfliction class."""
    
    def setUp(self):
        self.engine = SpatialDeconfliction(safety_buffer=10.0)
    
    def test_point_to_segment_distance(self):
        # Point directly above segment midpoint
        point = np.array([5, 5, 10])
        seg_start = np.array([0, 0, 0])
        seg_end = np.array([10, 10, 0])
        
        dist = self.engine.point_to_segment_distance(point, seg_start, seg_end)
        # Distance from (5,5,10) to line from (0,0,0) to (10,10,0)
        # Closest point on line is (5,5,0), so distance is 10 (just Z difference)
        self.assertAlmostEqual(dist, 10.0, places=5)
    
    def test_segment_to_segment_distance_parallel(self):
        # Two parallel segments 5 units apart
        seg1_start = np.array([0, 0, 0])
        seg1_end = np.array([10, 0, 0])
        seg2_start = np.array([0, 5, 0])
        seg2_end = np.array([10, 5, 0])
        
        dist = self.engine.segment_to_segment_distance(
            seg1_start, seg1_end, seg2_start, seg2_end
        )
        self.assertAlmostEqual(dist, 5.0, places=5)
    
    def test_segment_to_segment_distance_crossing(self):
        # Two crossing segments (X pattern)
        seg1_start = np.array([0, 0, 0])
        seg1_end = np.array([10, 10, 0])
        seg2_start = np.array([0, 10, 0])
        seg2_end = np.array([10, 0, 0])
        
        dist = self.engine.segment_to_segment_distance(
            seg1_start, seg1_end, seg2_start, seg2_end
        )
        self.assertAlmostEqual(dist, 0.0, places=5)


class TestDeconflictionEngine(unittest.TestCase):
    """Test DeconflictionEngine class."""
    
    def setUp(self):
        self.engine = DeconflictionEngine(default_safety_buffer=10.0)
        self.base_time = datetime(2024, 1, 1, 10, 0, 0)
    
    def test_no_conflict_parallel_paths(self):
        """Two parallel paths with safe separation - no conflict."""
        # Primary drone
        waypoints1 = [
            Waypoint(x=0, y=0, z=10, speed=5),
            Waypoint(x=100, y=0, z=10, speed=5),
        ]
        mission1 = DroneMission(
            drone_id="drone_1",
            waypoints=waypoints1,
            time_window=TimeWindow(self.base_time, self.base_time + timedelta(minutes=5)),
            safety_buffer=10.0
        )
        
        # Other drone - parallel, 50m separation
        waypoints2 = [
            Waypoint(x=0, y=50, z=10, speed=5),
            Waypoint(x=100, y=50, z=10, speed=5),
        ]
        mission2 = DroneMission(
            drone_id="drone_2",
            waypoints=waypoints2,
            time_window=TimeWindow(self.base_time, self.base_time + timedelta(minutes=5)),
            safety_buffer=10.0
        )
        
        schedule = FlightSchedule()
        schedule.add_flight(mission2)
        
        result = self.engine.check_mission(mission1, schedule)
        self.assertTrue(result.is_safe)
        self.assertEqual(len(result.conflicts), 0)
    
    def test_conflict_crossing_paths(self):
        """Two crossing paths - conflict expected."""
        # Primary drone
        waypoints1 = [
            Waypoint(x=0, y=0, z=10, speed=5),
            Waypoint(x=100, y=100, z=10, speed=5),
        ]
        mission1 = DroneMission(
            drone_id="drone_1",
            waypoints=waypoints1,
            time_window=TimeWindow(self.base_time, self.base_time + timedelta(minutes=5)),
            safety_buffer=10.0
        )
        
        # Other drone - crossing path
        waypoints2 = [
            Waypoint(x=0, y=100, z=10, speed=5),
            Waypoint(x=100, y=0, z=10, speed=5),
        ]
        mission2 = DroneMission(
            drone_id="drone_2",
            waypoints=waypoints2,
            time_window=TimeWindow(self.base_time, self.base_time + timedelta(minutes=5)),
            safety_buffer=10.0
        )
        
        schedule = FlightSchedule()
        schedule.add_flight(mission2)
        
        result = self.engine.check_mission(mission1, schedule)
        self.assertFalse(result.is_safe)
        self.assertGreater(len(result.conflicts), 0)
    
    def test_temporal_separation_no_conflict(self):
        """Same spatial path but different times - no conflict."""
        waypoints = [
            Waypoint(x=0, y=0, z=10, speed=5),
            Waypoint(x=100, y=0, z=10, speed=5),
        ]
        
        # Primary drone - 10:00 to 10:05
        mission1 = DroneMission(
            drone_id="drone_1",
            waypoints=waypoints,
            time_window=TimeWindow(self.base_time, self.base_time + timedelta(minutes=5)),
            safety_buffer=10.0
        )
        
        # Other drone - 10:10 to 10:15
        mission2 = DroneMission(
            drone_id="drone_2",
            waypoints=waypoints,
            time_window=TimeWindow(
                self.base_time + timedelta(minutes=10),
                self.base_time + timedelta(minutes=15)
            ),
            safety_buffer=10.0
        )
        
        schedule = FlightSchedule()
        schedule.add_flight(mission2)
        
        result = self.engine.check_mission(mission1, schedule)
        self.assertTrue(result.is_safe)


class TestConflict(unittest.TestCase):
    """Test Conflict class."""
    
    def test_conflict_severity_calculation(self):
        base_time = datetime.now()
        
        # Critical conflict (very close)
        conflict_critical = Conflict(
            primary_drone_id="A",
            conflicting_drone_id="B",
            location=np.array([0, 0, 10]),
            time=base_time,
            distance=2.0,  # Very close
            required_separation=10.0
        )
        self.assertEqual(conflict_critical.severity, "CRITICAL")
        
        # High conflict
        conflict_high = Conflict(
            primary_drone_id="A",
            conflicting_drone_id="B",
            location=np.array([0, 0, 10]),
            time=base_time,
            distance=5.0,  # 50% of required
            required_separation=10.0
        )
        self.assertEqual(conflict_high.severity, "HIGH")
        
        # Low conflict (just barely)
        conflict_low = Conflict(
            primary_drone_id="A",
            conflicting_drone_id="B",
            location=np.array([0, 0, 10]),
            time=base_time,
            distance=9.5,  # Just under required
            required_separation=10.0
        )
        self.assertEqual(conflict_low.severity, "LOW")


class TestFlightSchedule(unittest.TestCase):
    """Test FlightSchedule class."""
    
    def setUp(self):
        self.schedule = FlightSchedule()
        self.base_time = datetime(2024, 1, 1, 10, 0, 0)
    
    def test_add_and_get_flight(self):
        mission = DroneMission(
            drone_id="test",
            waypoints=[Waypoint(x=0, y=0), Waypoint(x=10, y=10)],
            time_window=TimeWindow(self.base_time, self.base_time + timedelta(minutes=5)),
            safety_buffer=10.0
        )
        
        self.schedule.add_flight(mission)
        retrieved = self.schedule.get_flight("test")
        
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.drone_id, "test")
    
    def test_remove_flight(self):
        mission = DroneMission(
            drone_id="test",
            waypoints=[Waypoint(x=0, y=0), Waypoint(x=10, y=10)],
            time_window=TimeWindow(self.base_time, self.base_time + timedelta(minutes=5)),
            safety_buffer=10.0
        )
        
        self.schedule.add_flight(mission)
        self.schedule.remove_flight("test")
        
        self.assertIsNone(self.schedule.get_flight("test"))
    
    def test_get_flights_in_time_window(self):
        # Add flights at different times
        mission1 = DroneMission(
            drone_id="flight_1",
            waypoints=[Waypoint(x=0, y=0), Waypoint(x=10, y=10)],
            time_window=TimeWindow(self.base_time, self.base_time + timedelta(minutes=5)),
            safety_buffer=10.0
        )
        
        mission2 = DroneMission(
            drone_id="flight_2",
            waypoints=[Waypoint(x=0, y=0), Waypoint(x=10, y=10)],
            time_window=TimeWindow(
                self.base_time + timedelta(hours=2),
                self.base_time + timedelta(hours=3)
            ),
            safety_buffer=10.0
        )
        
        self.schedule.add_flight(mission1)
        self.schedule.add_flight(mission2)
        
        # Query for first time window
        query_window = TimeWindow(self.base_time, self.base_time + timedelta(minutes=30))
        flights = self.schedule.get_flights_in_time_window(query_window)
        
        self.assertEqual(len(flights), 1)
        self.assertEqual(flights[0].drone_id, "flight_1")


def run_tests():
    """Run all tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestWaypoint))
    suite.addTests(loader.loadTestsFromTestCase(TestTimeWindow))
    suite.addTests(loader.loadTestsFromTestCase(TestDroneMission))
    suite.addTests(loader.loadTestsFromTestCase(TestPathInterpolator))
    suite.addTests(loader.loadTestsFromTestCase(TestSpatialDeconfliction))
    suite.addTests(loader.loadTestsFromTestCase(TestDeconflictionEngine))
    suite.addTests(loader.loadTestsFromTestCase(TestConflict))
    suite.addTests(loader.loadTestsFromTestCase(TestFlightSchedule))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
