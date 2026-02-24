"""
Strategic Deconfliction Engine for UAV missions.
Implements spatial and temporal conflict detection algorithms.
"""

import numpy as np
from typing import List, Tuple, Optional
from datetime import datetime, timedelta
from scipy.spatial.distance import cdist

from .models import (
    Waypoint, DroneMission, FlightSchedule, Conflict, 
    DeconflictionResult, TimeWindow
)


class PathInterpolator:
    """
    Handles interpolation between waypoints for continuous path representation.
    """
    
    @staticmethod
    def linear_interpolate(p1: np.ndarray, p2: np.ndarray, t: float) -> np.ndarray:
        """
        Linear interpolation between two points.
        
        Args:
            p1: Start point
            p2: End point
            t: Interpolation parameter [0, 1]
        
        Returns:
            Interpolated point
        """
        return p1 + t * (p2 - p1)
    
    @staticmethod
    def get_segment_position(waypoints: List[Waypoint], distance_along_path: float) -> np.ndarray:
        """
        Get position at a specific distance along the path.
        
        Args:
            waypoints: List of waypoints defining the path
            distance_along_path: Distance from start of path
        
        Returns:
            3D position at that distance
        """
        if distance_along_path <= 0:
            return waypoints[0].to_array()
        
        cumulative_dist = 0.0
        for i in range(len(waypoints) - 1):
            segment_dist = waypoints[i].distance_to(waypoints[i + 1])
            
            if cumulative_dist + segment_dist >= distance_along_path:
                # Position is within this segment
                t = (distance_along_path - cumulative_dist) / segment_dist if segment_dist > 0 else 0
                return PathInterpolator.linear_interpolate(
                    waypoints[i].to_array(),
                    waypoints[i + 1].to_array(),
                    t
                )
            
            cumulative_dist += segment_dist
        
        # Past the end, return last waypoint
        return waypoints[-1].to_array()
    
    @staticmethod
    def sample_path(waypoints: List[Waypoint], num_samples: int) -> np.ndarray:
        """
        Sample points along the path at uniform distance intervals.
        
        Args:
            waypoints: List of waypoints
            num_samples: Number of samples to generate
        
        Returns:
            Array of shape (num_samples, 3) with sampled positions
        """
        # Calculate total path length
        total_length = sum(
            waypoints[i].distance_to(waypoints[i + 1])
            for i in range(len(waypoints) - 1)
        )
        
        samples = []
        for i in range(num_samples):
            dist = total_length * i / (num_samples - 1) if num_samples > 1 else 0
            samples.append(PathInterpolator.get_segment_position(waypoints, dist))
        
        return np.array(samples)


class SpatialDeconfliction:
    """
    Handles spatial conflict detection between drone paths.
    """
    
    def __init__(self, safety_buffer: float = 10.0):
        """
        Initialize spatial deconfliction.
        
        Args:
            safety_buffer: Minimum safe distance between drones (meters)
        """
        self.safety_buffer = safety_buffer
    
    def point_to_segment_distance(
        self, 
        point: np.ndarray, 
        seg_start: np.ndarray, 
        seg_end: np.ndarray
    ) -> float:
        """
        Calculate minimum distance from a point to a line segment.
        
        Args:
            point: Query point
            seg_start: Segment start point
            seg_end: Segment end point
        
        Returns:
            Minimum distance
        """
        # Vector from seg_start to seg_end
        segment_vec = seg_end - seg_start
        # Vector from seg_start to point
        point_vec = point - seg_start
        
        # Project point onto line
        segment_len_sq = np.dot(segment_vec, segment_vec)
        
        if segment_len_sq == 0:
            # Segment is a point
            return np.linalg.norm(point_vec)
        
        # Calculate projection parameter
        t = max(0, min(1, np.dot(point_vec, segment_vec) / segment_len_sq))
        
        # Closest point on segment
        closest = seg_start + t * segment_vec
        
        return np.linalg.norm(point - closest)
    
    def segment_to_segment_distance(
        self,
        seg1_start: np.ndarray,
        seg1_end: np.ndarray,
        seg2_start: np.ndarray,
        seg2_end: np.ndarray
    ) -> float:
        """
        Calculate minimum distance between two line segments in 3D.
        
        Uses the algorithm for finding closest points between two line segments.
        """
        # Direction vectors
        d1 = seg1_end - seg1_start
        d2 = seg2_end - seg2_start
        r = seg1_start - seg2_start
        
        a = np.dot(d1, d1)
        e = np.dot(d2, d2)
        f = np.dot(d2, r)
        
        # Check if either segment is a point
        if a <= 1e-10 and e <= 1e-10:
            return np.linalg.norm(seg1_start - seg2_start)
        
        if a <= 1e-10:
            # First segment is a point
            return self.point_to_segment_distance(seg1_start, seg2_start, seg2_end)
        
        if e <= 1e-10:
            # Second segment is a point
            return self.point_to_segment_distance(seg2_start, seg1_start, seg1_end)
        
        b = np.dot(d1, d2)
        c = np.dot(d1, r)
        
        # Calculate parameters for closest points
        denom = a * e - b * b
        
        if denom != 0:
            s = max(0, min(1, (b * f - c * e) / denom))
        else:
            s = 0
        
        t = (b * s + f) / e
        
        if t < 0:
            t = 0
            s = max(0, min(1, -c / a))
        elif t > 1:
            t = 1
            s = max(0, min(1, (b - c) / a))
        
        closest1 = seg1_start + s * d1
        closest2 = seg2_start + t * d2
        
        return np.linalg.norm(closest1 - closest2)
    
    def check_path_proximity(
        self,
        waypoints1: List[Waypoint],
        waypoints2: List[Waypoint],
        num_samples: int = 100
    ) -> Tuple[bool, float, Tuple[np.ndarray, np.ndarray]]:
        """
        Check if two paths come within safety buffer of each other.
        
        Args:
            waypoints1: First path waypoints
            waypoints2: Second path waypoints
            num_samples: Number of samples per path segment
        
        Returns:
            (has_conflict, min_distance, (closest_point1, closest_point2))
        """
        min_distance = float('inf')
        closest_pair = (None, None)
        
        # Check all segment pairs
        for i in range(len(waypoints1) - 1):
            seg1_start = waypoints1[i].to_array()
            seg1_end = waypoints1[i + 1].to_array()
            
            for j in range(len(waypoints2) - 1):
                seg2_start = waypoints2[j].to_array()
                seg2_end = waypoints2[j + 1].to_array()
                
                dist = self.segment_to_segment_distance(
                    seg1_start, seg1_end, seg2_start, seg2_end
                )
                
                if dist < min_distance:
                    min_distance = dist
                    # Approximate closest points (midpoints for simplicity)
                    closest_pair = (
                        (seg1_start + seg1_end) / 2,
                        (seg2_start + seg2_end) / 2
                    )
        
        has_conflict = min_distance < self.safety_buffer
        return has_conflict, min_distance, closest_pair
    
    def find_closest_approach(
        self,
        mission1: DroneMission,
        mission2: DroneMission,
        num_samples: int = 200
    ) -> Tuple[float, datetime, np.ndarray, np.ndarray]:
        """
        Find the closest approach between two missions in space and time.
        
        Args:
            mission1: First drone mission
            mission2: Second drone mission
            num_samples: Number of time samples to check
        
        Returns:
            (min_distance, time_at_closest, pos1, pos2)
        """
        # Find overlapping time window
        overlap_start = max(mission1.time_window.start, mission2.time_window.start)
        overlap_end = min(mission1.time_window.end, mission2.time_window.end)
        
        if overlap_start >= overlap_end:
            # No temporal overlap, check spatial proximity only
            has_conflict, min_dist, (p1, p2) = self.check_path_proximity(
                mission1.waypoints, mission2.waypoints
            )
            return min_dist, overlap_start, p1, p2
        
        # Sample positions at regular time intervals
        min_distance = float('inf')
        closest_time = overlap_start
        closest_pos1 = None
        closest_pos2 = None
        
        duration = (overlap_end - overlap_start).total_seconds()
        
        for i in range(num_samples):
            t = overlap_start + timedelta(seconds=(duration * i / (num_samples - 1)))
            
            pos1 = mission1.get_position_at_time(t)
            pos2 = mission2.get_position_at_time(t)
            
            if pos1 is not None and pos2 is not None:
                dist = np.linalg.norm(pos1 - pos2)
                if dist < min_distance:
                    min_distance = dist
                    closest_time = t
                    closest_pos1 = pos1
                    closest_pos2 = pos2
        
        return min_distance, closest_time, closest_pos1, closest_pos2


class TemporalDeconfliction:
    """
    Handles temporal conflict detection - ensuring drones don't occupy
    the same space at the same time.
    """
    
    def __init__(self, time_tolerance: float = 1.0):
        """
        Initialize temporal deconfliction.
        
        Args:
            time_tolerance: Time tolerance in seconds for synchronization
        """
        self.time_tolerance = time_tolerance
    
    def check_temporal_overlap(
        self,
        window1: TimeWindow,
        window2: TimeWindow
    ) -> Tuple[bool, TimeWindow]:
        """
        Check if two time windows overlap.
        
        Returns:
            (overlaps, overlap_window)
        """
        if not window1.overlaps(window2):
            return False, None
        
        overlap_start = max(window1.start, window2.start)
        overlap_end = min(window1.end, window2.end)
        
        return True, TimeWindow(overlap_start, overlap_end)


class DeconflictionEngine:
    """
    Main engine for strategic deconfliction.
    Combines spatial and temporal checks.
    """
    
    def __init__(
        self,
        default_safety_buffer: float = 10.0,
        time_tolerance: float = 1.0,
        spatial_samples: int = 100
    ):
        """
        Initialize the deconfliction engine.
        
        Args:
            default_safety_buffer: Default minimum safe distance (meters)
            time_tolerance: Time tolerance for synchronization (seconds)
            spatial_samples: Number of samples for spatial checking
        """
        self.default_safety_buffer = default_safety_buffer
        self.time_tolerance = time_tolerance
        self.spatial_samples = spatial_samples
        self.spatial_engine = SpatialDeconfliction(default_safety_buffer)
        self.temporal_engine = TemporalDeconfliction(time_tolerance)
    
    def check_mission(
        self,
        primary_mission: DroneMission,
        flight_schedule: FlightSchedule,
        check_spatial: bool = True,
        check_temporal: bool = True
    ) -> DeconflictionResult:
        """
        Check a primary mission against all flights in the schedule.
        
        Args:
            primary_mission: The mission to validate
            flight_schedule: Schedule of other drone flights
            check_spatial: Whether to perform spatial checks
            check_temporal: Whether to perform temporal checks
        
        Returns:
            DeconflictionResult with conflicts and recommendations
        """
        result = DeconflictionResult(is_safe=True)
        
        # Get relevant flights (those with temporal overlap)
        relevant_flights = flight_schedule.get_flights_in_time_window(
            primary_mission.time_window
        )
        
        if not relevant_flights:
            result.add_recommendation(
                "No other flights in the same time window - mission is clear"
            )
            return result
        
        for other_mission in relevant_flights:
            if other_mission.drone_id == primary_mission.drone_id:
                continue
            
            # Determine effective safety buffer
            effective_buffer = max(
                primary_mission.safety_buffer,
                other_mission.safety_buffer,
                self.default_safety_buffer
            )
            
            # Update spatial engine with effective buffer
            self.spatial_engine.safety_buffer = effective_buffer
            
            # Find closest approach in space and time
            min_dist, conflict_time, pos1, pos2 = self.spatial_engine.find_closest_approach(
                primary_mission, other_mission, num_samples=self.spatial_samples
            )
            
            # Check if this is a conflict
            if min_dist < effective_buffer:
                # Determine conflict location (midpoint)
                conflict_location = (pos1 + pos2) / 2 if pos1 is not None and pos2 is not None else pos1
                
                conflict = Conflict(
                    primary_drone_id=primary_mission.drone_id,
                    conflicting_drone_id=other_mission.drone_id,
                    location=conflict_location,
                    time=conflict_time,
                    distance=min_dist,
                    required_separation=effective_buffer,
                    description=f"Proximity violation with {other_mission.drone_id}"
                )
                
                result.add_conflict(conflict)
                
                # Add specific recommendation based on severity
                if conflict.severity == "CRITICAL":
                    result.add_recommendation(
                        f"CRITICAL: Immediate conflict with {other_mission.drone_id} "
                        f"at ({conflict_location[0]:.1f}, {conflict_location[1]:.1f}, "
                        f"{conflict_location[2]:.1f}) - Mission must be delayed or rerouted"
                    )
                elif conflict.severity == "HIGH":
                    result.add_recommendation(
                        f"HIGH: Significant proximity violation with {other_mission.drone_id} "
                        f"- Consider delaying by {(effective_buffer - min_dist) / 2:.1f} seconds"
                    )
                else:
                    result.add_recommendation(
                        f"MEDIUM: Minor separation issue with {other_mission.drone_id} "
                        f"- Monitor during flight"
                    )
        
        # Add general recommendations
        if result.is_safe:
            result.add_recommendation("Mission is safe to execute")
        else:
            # Sort conflicts by severity
            severity_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
            result.conflicts.sort(key=lambda c: severity_order.get(c.severity, 4))
            
            # Add summary recommendation
            critical_count = sum(1 for c in result.conflicts if c.severity == "CRITICAL")
            if critical_count > 0:
                result.add_recommendation(
                    f"{critical_count} critical conflict(s) detected. "
                    "Mission requires significant modification before approval."
                )
        
        return result
    
    def batch_check(
        self,
        missions: List[DroneMission],
        flight_schedule: FlightSchedule
    ) -> dict:
        """
        Check multiple missions against the flight schedule.
        
        Args:
            missions: List of missions to check
            flight_schedule: Current flight schedule
        
        Returns:
            Dictionary mapping mission_id to DeconflictionResult
        """
        results = {}
        for mission in missions:
            results[mission.drone_id] = self.check_mission(mission, flight_schedule)
        return results
