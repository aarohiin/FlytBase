"""
Query Interface for the UAV Strategic Deconfliction System.
Provides Python API and CLI for mission validation.
"""

import argparse
import json
from typing import List, Dict, Optional, Union
from datetime import datetime, timedelta
from pathlib import Path

from .models import Waypoint, DroneMission, TimeWindow, FlightSchedule, DeconflictionResult
from .deconfliction import DeconflictionEngine
from .ai_explanation import AIExplanationGenerator
from .simulation import PyBulletSimulation


class DeconflictionService:
    """
    Main service interface for deconfliction operations.
    Provides high-level API for mission validation.
    """
    
    def __init__(
        self,
        default_safety_buffer: float = 10.0,
        enable_ai: bool = False
    ):
        """
        Initialize the deconfliction service.
        
        Args:
            default_safety_buffer: Default minimum safe distance
            enable_ai: Whether to enable AI-powered explanations
        """
        self.engine = DeconflictionEngine(default_safety_buffer=default_safety_buffer)
        self.schedule = FlightSchedule()
        self.ai_generator = AIExplanationGenerator() if enable_ai else None
    
    def validate_mission(
        self,
        mission: DroneMission,
        generate_explanation: bool = True
    ) -> Dict:
        """
        Validate a single mission against the current flight schedule.
        
        Args:
            mission: Mission to validate
            generate_explanation: Whether to generate AI explanation
        
        Returns:
            Dictionary with validation results
        """
        result = self.engine.check_mission(mission, self.schedule)
        
        response = {
            "is_safe": result.is_safe,
            "mission_id": mission.drone_id,
            "timestamp": datetime.now().isoformat(),
            "conflicts": [
                {
                    "primary_drone": c.primary_drone_id,
                    "conflicting_drone": c.conflicting_drone_id,
                    "severity": c.severity,
                    "distance": c.distance,
                    "required_separation": c.required_separation,
                    "location": c.location.tolist() if c.location is not None else None,
                    "time": c.time.isoformat(),
                }
                for c in result.conflicts
            ],
            "recommendations": result.recommendations,
            "warnings": result.warnings,
        }
        
        if generate_explanation and self.ai_generator:
            response["explanation"] = self.ai_generator.generate_explanation(
                result, mission, use_ai=False
            )
        
        return response
    
    def add_flight(self, mission: DroneMission) -> None:
        """Add a flight to the schedule."""
        self.schedule.add_flight(mission)
    
    def remove_flight(self, drone_id: str) -> None:
        """Remove a flight from the schedule."""
        self.schedule.remove_flight(drone_id)
    
    def get_schedule(self) -> Dict:
        """Get current flight schedule."""
        return {
            "flights": [
                {
                    "drone_id": m.drone_id,
                    "waypoints": len(m.waypoints),
                    "time_window": {
                        "start": m.time_window.start.isoformat(),
                        "end": m.time_window.end.isoformat(),
                    },
                    "safety_buffer": m.safety_buffer,
                }
                for m in self.schedule.get_all_flights()
            ]
        }
    
    def clear_schedule(self) -> None:
        """Clear all flights from schedule."""
        self.schedule = FlightSchedule()


def create_waypoint(
    x: float,
    y: float,
    z: float = 0.0,
    speed: float = 5.0
) -> Waypoint:
    """Helper function to create a waypoint."""
    return Waypoint(x=x, y=y, z=z, speed=speed)


def create_mission(
    drone_id: str,
    waypoints: List[Waypoint],
    start_time: datetime,
    end_time: datetime,
    safety_buffer: float = 10.0,
    priority: int = 1
) -> DroneMission:
    """Helper function to create a mission."""
    time_window = TimeWindow(start=start_time, end=end_time)
    return DroneMission(
        drone_id=drone_id,
        waypoints=waypoints,
        time_window=time_window,
        safety_buffer=safety_buffer,
        priority=priority
    )


def load_mission_from_json(file_path: Union[str, Path]) -> DroneMission:
    """
    Load a mission from a JSON file.
    
    JSON format:
    {
        "drone_id": "drone_001",
        "waypoints": [
            {"x": 0, "y": 0, "z": 10, "speed": 5},
            {"x": 100, "y": 0, "z": 10, "speed": 5}
        ],
        "time_window": {
            "start": "2024-01-01T10:00:00",
            "end": "2024-01-01T10:05:00"
        },
        "safety_buffer": 10.0,
        "priority": 1
    }
    """
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    waypoints = [
        Waypoint(
            x=w["x"],
            y=w["y"],
            z=w.get("z", 0.0),
            speed=w.get("speed", 5.0)
        )
        for w in data["waypoints"]
    ]
    
    time_window = TimeWindow(
        start=datetime.fromisoformat(data["time_window"]["start"]),
        end=datetime.fromisoformat(data["time_window"]["end"])
    )
    
    return DroneMission(
        drone_id=data["drone_id"],
        waypoints=waypoints,
        time_window=time_window,
        safety_buffer=data.get("safety_buffer", 10.0),
        priority=data.get("priority", 1)
    )


def save_mission_to_json(mission: DroneMission, file_path: Union[str, Path]) -> None:
    """Save a mission to a JSON file."""
    data = {
        "drone_id": mission.drone_id,
        "waypoints": [
            {"x": w.x, "y": w.y, "z": w.z, "speed": w.speed}
            for w in mission.waypoints
        ],
        "time_window": {
            "start": mission.time_window.start.isoformat(),
            "end": mission.time_window.end.isoformat(),
        },
        "safety_buffer": mission.safety_buffer,
        "priority": mission.priority,
    }
    
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)


def run_cli():
    """Run the command-line interface."""
    parser = argparse.ArgumentParser(
        description="UAV Strategic Deconfliction System"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Validate command
    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate a mission against the flight schedule"
    )
    validate_parser.add_argument(
        "mission_file",
        type=str,
        help="Path to mission JSON file"
    )
    validate_parser.add_argument(
        "--schedule",
        "-s",
        type=str,
        help="Path to schedule JSON file"
    )
    validate_parser.add_argument(
        "--visualize",
        "-v",
        action="store_true",
        help="Launch PyBullet visualization"
    )
    validate_parser.add_argument(
        "--explain",
        "-e",
        action="store_true",
        help="Generate detailed explanation"
    )
    
    # Simulate command
    simulate_parser = subparsers.add_parser(
        "simulate",
        help="Run simulation with multiple drones"
    )
    simulate_parser.add_argument(
        "--schedule",
        "-s",
        type=str,
        required=True,
        help="Path to schedule JSON file"
    )
    simulate_parser.add_argument(
        "--duration",
        "-d",
        type=float,
        default=60.0,
        help="Simulation duration in seconds"
    )
    
    # Check command
    check_parser = subparsers.add_parser(
        "check",
        help="Check for conflicts in a schedule"
    )
    check_parser.add_argument(
        "schedule_file",
        type=str,
        help="Path to schedule JSON file"
    )
    
    args = parser.parse_args()
    
    if args.command == "validate":
        # Load mission
        mission = load_mission_from_json(args.mission_file)
        
        # Initialize service
        service = DeconflictionService()
        
        # Load schedule if provided
        if args.schedule:
            with open(args.schedule, 'r') as f:
                schedule_data = json.load(f)
            for flight_data in schedule_data.get("flights", []):
                flight = load_mission_from_json(flight_data)
                service.add_flight(flight)
        
        # Validate
        result = service.validate_mission(mission, generate_explanation=args.explain)
        
        # Print results
        print(json.dumps(result, indent=2))
        
        # Visualize if requested
        if args.visualize:
            sim = PyBulletSimulation(gui=True)
            sim.add_drone(mission, color=[0, 1, 0, 1])  # Green for primary
            
            for flight in service.schedule.get_all_flights():
                sim.add_drone(flight, color=[1, 0, 0, 1])  # Red for others
            
            if result["conflicts"]:
                conflicts = [
                    Conflict(
                        primary_drone_id=c["primary_drone"],
                        conflicting_drone_id=c["conflicting_drone"],
                        location=np.array(c["location"]) if c["location"] else None,
                        time=datetime.fromisoformat(c["time"]),
                        distance=c["distance"],
                        required_separation=c["required_separation"],
                        severity=c["severity"],
                    )
                    for c in result["conflicts"]
                ]
                sim.visualize_conflicts(conflicts)
            
            input("Press Enter to exit...")
            sim.close()
    
    elif args.command == "simulate":
        # Load schedule
        with open(args.schedule, 'r') as f:
            schedule_data = json.load(f)
        
        schedule = FlightSchedule()
        for flight_file in schedule_data.get("flights", []):
            mission = load_mission_from_json(flight_file)
            schedule.add_flight(mission)
        
        # Run simulation
        sim = PyBulletSimulation(gui=True)
        sim.simulate_multiple(schedule, duration_seconds=args.duration)
        input("Press Enter to exit...")
        sim.close()
    
    elif args.command == "check":
        # Load schedule
        with open(args.schedule_file, 'r') as f:
            schedule_data = json.load(f)
        
        service = DeconflictionService()
        
        # Add all flights
        flights = []
        for flight_file in schedule_data.get("flights", []):
            mission = load_mission_from_json(flight_file)
            flights.append(mission)
        
        # Check all pairs
        results = []
        for i, flight in enumerate(flights):
            # Add previous flights to schedule
            for j in range(i):
                service.add_flight(flights[j])
            
            # Check current flight
            result = service.validate_mission(flight)
            results.append(result)
        
        print(json.dumps(results, indent=2))
    
    else:
        parser.print_help()


# Convenience functions for programmatic use

def quick_check(
    primary_waypoints: List[tuple],
    other_missions: List[List[tuple]],
    safety_buffer: float = 10.0
) -> DeconflictionResult:
    """
    Quick check function for simple use cases.
    
    Args:
        primary_waypoints: List of (x, y, z) tuples for primary mission
        other_missions: List of waypoint lists for other drones
        safety_buffer: Minimum safe distance
    
    Returns:
        DeconflictionResult
    """
    service = DeconflictionService(default_safety_buffer=safety_buffer)
    
    # Create base time
    base_time = datetime.now()
    
    # Add other missions to schedule
    for i, waypoints in enumerate(other_missions):
        mission = create_mission(
            drone_id=f"drone_{i+1}",
            waypoints=[Waypoint(x=w[0], y=w[1], z=w[2] if len(w) > 2 else 0) for w in waypoints],
            start_time=base_time,
            end_time=base_time + timedelta(minutes=5),
            safety_buffer=safety_buffer
        )
        service.add_flight(mission)
    
    # Create and check primary mission
    primary = create_mission(
        drone_id="primary",
        waypoints=[Waypoint(x=w[0], y=w[1], z=w[2] if len(w) > 2 else 0) for w in primary_waypoints],
        start_time=base_time,
        end_time=base_time + timedelta(minutes=5),
        safety_buffer=safety_buffer
    )
    
    return service.engine.check_mission(primary, service.schedule)


__all__ = [
    "DeconflictionService",
    "create_waypoint",
    "create_mission",
    "load_mission_from_json",
    "save_mission_to_json",
    "quick_check",
    "run_cli",
]
