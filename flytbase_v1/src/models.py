"""
Core data models for the UAV Strategic Deconfliction System.
Defines Waypoint, DroneMission, FlightSchedule, and Conflict classes.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from datetime import datetime, timedelta
import numpy as np


@dataclass
class Waypoint:
    """
    Represents a single waypoint in 3D space with an optional timestamp.
    
    Attributes:
        x: X coordinate (meters)
        y: Y coordinate (meters)
        z: Z coordinate/altitude (meters)
        timestamp: Optional timestamp for temporal planning
        speed: Speed to reach this waypoint (m/s)
    """
    x: float
    y: float
    z: float = 0.0
    timestamp: Optional[datetime] = None
    speed: float = 5.0  # Default speed 5 m/s
    
    def to_array(self) -> np.ndarray:
        """Convert waypoint to numpy array [x, y, z]."""
        return np.array([self.x, self.y, self.z])
    
    def distance_to(self, other: 'Waypoint') -> float:
        """Calculate Euclidean distance to another waypoint."""
        return np.linalg.norm(self.to_array() - other.to_array())
    
    def __repr__(self) -> str:
        if self.timestamp:
            return f"Waypoint(x={self.x:.2f}, y={self.y:.2f}, z={self.z:.2f}, t={self.timestamp.strftime('%H:%M:%S')})"
        return f"Waypoint(x={self.x:.2f}, y={self.y:.2f}, z={self.z:.2f})"


@dataclass
class TimeWindow:
    """
    Represents a time window for mission execution.
    
    Attributes:
        start: Start time of the window
        end: End time of the window
    """
    start: datetime
    end: datetime
    
    def duration(self) -> timedelta:
        """Get the duration of the time window."""
        return self.end - self.start
    
    def contains(self, time: datetime) -> bool:
        """Check if a given time falls within the window."""
        return self.start <= time <= self.end
    
    def overlaps(self, other: 'TimeWindow') -> bool:
        """Check if this time window overlaps with another."""
        return self.start < other.end and other.start < self.end
    
    def __repr__(self) -> str:
        return f"TimeWindow({self.start.strftime('%H:%M:%S')} - {self.end.strftime('%H:%M:%S')})"


@dataclass
class DroneMission:
    """
    Represents a drone's planned mission with waypoints and time constraints.
    
    Attributes:
        drone_id: Unique identifier for the drone
        waypoints: List of waypoints defining the route
        time_window: Overall time window for mission completion
        safety_buffer: Minimum safe distance from other drones (meters)
        priority: Mission priority (higher = more important)
    """
    drone_id: str
    waypoints: List[Waypoint]
    time_window: TimeWindow
    safety_buffer: float = 10.0  # Default 10m safety buffer
    priority: int = 1
    
    def __post_init__(self):
        """Validate mission parameters."""
        if len(self.waypoints) < 2:
            raise ValueError("Mission must have at least 2 waypoints")
        if self.safety_buffer <= 0:
            raise ValueError("Safety buffer must be positive")
    
    def total_distance(self) -> float:
        """Calculate total path distance."""
        total = 0.0
        for i in range(len(self.waypoints) - 1):
            total += self.waypoints[i].distance_to(self.waypoints[i + 1])
        return total
    
    def estimated_duration(self) -> timedelta:
        """Estimate mission duration based on waypoints and speeds."""
        total_seconds = 0.0
        for i in range(len(self.waypoints) - 1):
            dist = self.waypoints[i].distance_to(self.waypoints[i + 1])
            speed = self.waypoints[i + 1].speed if self.waypoints[i + 1].speed > 0 else 5.0
            total_seconds += dist / speed
        return timedelta(seconds=total_seconds)
    
    def get_position_at_time(self, time: datetime) -> Optional[np.ndarray]:
        """
        Interpolate position at a given time along the mission path.
        Returns None if time is outside mission window.
        """
        if not self.time_window.contains(time):
            return None
        
        # Calculate elapsed time from start
        elapsed = (time - self.time_window.start).total_seconds()
        
        # Find which segment we're in
        current_time = 0.0
        for i in range(len(self.waypoints) - 1):
            dist = self.waypoints[i].distance_to(self.waypoints[i + 1])
            speed = self.waypoints[i + 1].speed if self.waypoints[i + 1].speed > 0 else 5.0
            segment_duration = dist / speed
            
            if current_time <= elapsed <= current_time + segment_duration:
                # Interpolate within this segment
                t = (elapsed - current_time) / segment_duration if segment_duration > 0 else 0
                pos1 = self.waypoints[i].to_array()
                pos2 = self.waypoints[i + 1].to_array()
                return pos1 + t * (pos2 - pos1)
            
            current_time += segment_duration
        
        # At or past the last waypoint
        return self.waypoints[-1].to_array()
    
    def get_trajectory_samples(self, num_samples: int = 100) -> List[Tuple[datetime, np.ndarray]]:
        """
        Sample positions along the trajectory at regular time intervals.
        
        Returns:
            List of (timestamp, position) tuples
        """
        samples = []
        duration = self.time_window.duration().total_seconds()
        for i in range(num_samples):
            t = self.time_window.start + timedelta(seconds=(duration * i / (num_samples - 1)))
            pos = self.get_position_at_time(t)
            if pos is not None:
                samples.append((t, pos))
        return samples


@dataclass
class FlightSchedule:
    """
    Represents the flight schedule of other drones in the airspace.
    
    Attributes:
        flights: Dictionary mapping drone_id to DroneMission
    """
    flights: dict = field(default_factory=dict)
    
    def add_flight(self, mission: DroneMission) -> None:
        """Add a flight to the schedule."""
        self.flights[mission.drone_id] = mission
    
    def remove_flight(self, drone_id: str) -> None:
        """Remove a flight from the schedule."""
        if drone_id in self.flights:
            del self.flights[drone_id]
    
    def get_flight(self, drone_id: str) -> Optional[DroneMission]:
        """Get a specific flight by drone ID."""
        return self.flights.get(drone_id)
    
    def get_all_flights(self) -> List[DroneMission]:
        """Get all flights in the schedule."""
        return list(self.flights.values())
    
    def get_flights_in_time_window(self, window: TimeWindow) -> List[DroneMission]:
        """Get all flights that overlap with a given time window."""
        return [f for f in self.flights.values() if f.time_window.overlaps(window)]


@dataclass
class Conflict:
    """
    Represents a detected conflict between drone missions.
    
    Attributes:
        primary_drone_id: ID of the primary drone being checked
        conflicting_drone_id: ID of the drone causing conflict
        location: 3D coordinates of the conflict location
        time: Timestamp when conflict occurs
        distance: Actual distance between drones at conflict time
        required_separation: Minimum required separation distance
        severity: Conflict severity ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')
    """
    primary_drone_id: str
    conflicting_drone_id: str
    location: np.ndarray
    time: datetime
    distance: float
    required_separation: float
    severity: str = "MEDIUM"
    description: str = ""
    
    def __post_init__(self):
        """Calculate severity based on distance violation."""
        if self.distance < self.required_separation * 0.3:
            self.severity = "CRITICAL"
        elif self.distance < self.required_separation * 0.6:
            self.severity = "HIGH"
        elif self.distance < self.required_separation * 0.9:
            self.severity = "MEDIUM"
        else:
            self.severity = "LOW"
    
    def separation_violation(self) -> float:
        """Calculate how much the separation requirement is violated."""
        return max(0, self.required_separation - self.distance)
    
    def __repr__(self) -> str:
        return (f"Conflict({self.primary_drone_id} vs {self.conflicting_drone_id}, "
                f"severity={self.severity}, distance={self.distance:.2f}m, "
                f"time={self.time.strftime('%H:%M:%S')})")


@dataclass
class DeconflictionResult:
    """
    Result of a deconfliction check.
    
    Attributes:
        is_safe: Whether the mission is safe to execute
        conflicts: List of detected conflicts
        warnings: List of warning messages
        recommendations: List of actionable recommendations
    """
    is_safe: bool
    conflicts: List[Conflict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    
    def add_conflict(self, conflict: Conflict) -> None:
        """Add a conflict to the result."""
        self.conflicts.append(conflict)
        self.is_safe = False
    
    def add_warning(self, warning: str) -> None:
        """Add a warning message."""
        self.warnings.append(warning)
    
    def add_recommendation(self, recommendation: str) -> None:
        """Add a recommendation."""
        self.recommendations.append(recommendation)
    
    def get_summary(self) -> str:
        """Get a human-readable summary of the result."""
        lines = []
        lines.append(f"Deconfliction Result: {'SAFE' if self.is_safe else 'UNSAFE'}")
        lines.append(f"Conflicts detected: {len(self.conflicts)}")
        
        if self.conflicts:
            lines.append("\nConflicts:")
            for c in self.conflicts:
                lines.append(f"  - {c}")
        
        if self.warnings:
            lines.append("\nWarnings:")
            for w in self.warnings:
                lines.append(f"  - {w}")
        
        if self.recommendations:
            lines.append("\nRecommendations:")
            for r in self.recommendations:
                lines.append(f"  - {r}")
        
        return "\n".join(lines)
