"""
Example scenarios demonstrating the UAV Strategic Deconfliction System.
Includes various conflict scenarios for testing and demonstration.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from datetime import datetime, timedelta
import numpy as np

from src.models import Waypoint, DroneMission, TimeWindow, FlightSchedule
from src.deconfliction import DeconflictionEngine
from src.ai_explanation import AIExplanationGenerator

try:
    from src.simulation import PyBulletSimulation
    SIMULATION_AVAILABLE = True
except ImportError:
    SIMULATION_AVAILABLE = False
    PyBulletSimulation = None


def create_waypoints_straight_line(
    start: tuple,
    end: tuple,
    num_points: int = 5,
    altitude: float = 10.0
) -> list:
    """Create waypoints along a straight line."""
    waypoints = []
    for i in range(num_points):
        t = i / (num_points - 1)
        x = start[0] + t * (end[0] - start[0])
        y = start[1] + t * (end[1] - start[1])
        waypoints.append(Waypoint(x=x, y=y, z=altitude, speed=5.0))
    return waypoints


def scenario_1_no_conflict():
    """
    Scenario 1: Two drones flying parallel paths with safe separation.
    Expected: No conflicts detected.
    """
    print("\n" + "="*70)
    print("SCENARIO 1: Parallel Paths - No Conflict Expected")
    print("="*70)
    
    base_time = datetime.now()
    
    # Drone 1: Flying from (0, 0) to (100, 0)
    waypoints1 = create_waypoints_straight_line((0, 0), (100, 0), altitude=10)
    mission1 = DroneMission(
        drone_id="Drone_A",
        waypoints=waypoints1,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    
    # Drone 2: Flying from (0, 50) to (100, 50) - parallel, 50m separation
    waypoints2 = create_waypoints_straight_line((0, 50), (100, 50), altitude=10)
    mission2 = DroneMission(
        drone_id="Drone_B",
        waypoints=waypoints2,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    
    # Check for conflicts
    schedule = FlightSchedule()
    schedule.add_flight(mission2)
    
    engine = DeconflictionEngine()
    result = engine.check_mission(mission1, schedule)
    
    print(f"\nResult: {'✓ SAFE' if result.is_safe else '✗ UNSAFE'}")
    print(f"Conflicts detected: {len(result.conflicts)}")
    
    if result.recommendations:
        print("\nRecommendations:")
        for rec in result.recommendations:
            print(f"  - {rec}")
    
    return mission1, mission2, result


def scenario_2_direct_conflict():
    """
    Scenario 2: Two drones on collision course (crossing paths).
    Expected: CRITICAL conflict detected at intersection point.
    """
    print("\n" + "="*70)
    print("SCENARIO 2: Crossing Paths - Direct Conflict Expected")
    print("="*70)
    
    base_time = datetime.now()
    
    # Drone 1: Flying from (0, 0) to (100, 100)
    waypoints1 = create_waypoints_straight_line((0, 0), (100, 100), altitude=10)
    mission1 = DroneMission(
        drone_id="Drone_A",
        waypoints=waypoints1,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    
    # Drone 2: Flying from (0, 100) to (100, 0) - crossing path
    waypoints2 = create_waypoints_straight_line((0, 100), (100, 0), altitude=10)
    mission2 = DroneMission(
        drone_id="Drone_B",
        waypoints=waypoints2,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    
    # Check for conflicts
    schedule = FlightSchedule()
    schedule.add_flight(mission2)
    
    engine = DeconflictionEngine()
    result = engine.check_mission(mission1, schedule)
    
    print(f"\nResult: {'✓ SAFE' if result.is_safe else '✗ UNSAFE'}")
    print(f"Conflicts detected: {len(result.conflicts)}")
    
    for conflict in result.conflicts:
        print(f"\n  Conflict Details:")
        print(f"    - Severity: {conflict.severity}")
        print(f"    - Distance: {conflict.distance:.2f}m")
        print(f"    - Location: ({conflict.location[0]:.1f}, {conflict.location[1]:.1f}, {conflict.location[2]:.1f})")
        print(f"    - Time: {conflict.time.strftime('%H:%M:%S')}")
    
    if result.recommendations:
        print("\nRecommendations:")
        for rec in result.recommendations:
            print(f"  - {rec}")
    
    return mission1, mission2, result


def scenario_3_temporal_separation():
    """
    Scenario 3: Same spatial path but different times (temporal separation).
    Expected: No conflict due to temporal separation.
    """
    print("\n" + "="*70)
    print("SCENARIO 3: Temporal Separation - No Conflict Expected")
    print("="*70)
    
    base_time = datetime.now()
    
    # Drone 1: Flying from (0, 0) to (100, 0) - 10:00 to 10:05
    waypoints1 = create_waypoints_straight_line((0, 0), (100, 0), altitude=10)
    mission1 = DroneMission(
        drone_id="Drone_A",
        waypoints=waypoints1,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    
    # Drone 2: Same path but 10 minutes later
    waypoints2 = create_waypoints_straight_line((0, 0), (100, 0), altitude=10)
    mission2 = DroneMission(
        drone_id="Drone_B",
        waypoints=waypoints2,
        time_window=TimeWindow(
            base_time + timedelta(minutes=10),
            base_time + timedelta(minutes=15)
        ),
        safety_buffer=10.0
    )
    
    # Check for conflicts
    schedule = FlightSchedule()
    schedule.add_flight(mission2)
    
    engine = DeconflictionEngine()
    result = engine.check_mission(mission1, schedule)
    
    print(f"\nResult: {'✓ SAFE' if result.is_safe else '✗ UNSAFE'}")
    print(f"Conflicts detected: {len(result.conflicts)}")
    print(f"\nNote: Same spatial path but 10-minute temporal separation")
    
    if result.recommendations:
        print("\nRecommendations:")
        for rec in result.recommendations:
            print(f"  - {rec}")
    
    return mission1, mission2, result


def scenario_4_multiple_drone_conflict():
    """
    Scenario 4: Primary drone conflicts with multiple other drones.
    Expected: Multiple conflicts detected with different severities.
    """
    print("\n" + "="*70)
    print("SCENARIO 4: Multiple Drone Conflicts")
    print("="*70)
    
    base_time = datetime.now()
    
    # Primary drone: Flying from (0, 0) to (100, 100)
    waypoints_primary = create_waypoints_straight_line((0, 0), (100, 100), altitude=10)
    primary = DroneMission(
        drone_id="Primary_Drone",
        waypoints=waypoints_primary,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=15.0
    )
    
    # Other drones with different paths
    schedule = FlightSchedule()
    
    # Drone 1: Crossing path (close conflict)
    waypoints1 = create_waypoints_straight_line((0, 100), (100, 0), altitude=10)
    schedule.add_flight(DroneMission(
        drone_id="Drone_1_Crossing",
        waypoints=waypoints1,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    ))
    
    # Drone 2: Parallel but close (medium conflict)
    waypoints2 = create_waypoints_straight_line((5, 0), (105, 100), altitude=10)
    schedule.add_flight(DroneMission(
        drone_id="Drone_2_Close_Parallel",
        waypoints=waypoints2,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    ))
    
    # Drone 3: Far away (no conflict)
    waypoints3 = create_waypoints_straight_line((0, 200), (100, 200), altitude=10)
    schedule.add_flight(DroneMission(
        drone_id="Drone_3_Far_Away",
        waypoints=waypoints3,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    ))
    
    # Check for conflicts
    engine = DeconflictionEngine()
    result = engine.check_mission(primary, schedule)
    
    print(f"\nResult: {'✓ SAFE' if result.is_safe else '✗ UNSAFE'}")
    print(f"Conflicts detected: {len(result.conflicts)}")
    
    for conflict in result.conflicts:
        print(f"\n  Conflict with {conflict.conflicting_drone_id}:")
        print(f"    - Severity: {conflict.severity}")
        print(f"    - Distance: {conflict.distance:.2f}m")
    
    if result.recommendations:
        print("\nRecommendations:")
        for rec in result.recommendations:
            print(f"  - {rec}")
    
    return primary, schedule, result


def scenario_5_3d_altitude_separation():
    """
    Scenario 5: Same ground path but different altitudes.
    Expected: No conflict due to vertical separation.
    """
    print("\n" + "="*70)
    print("SCENARIO 5: 3D Altitude Separation - No Conflict Expected")
    print("="*70)
    
    base_time = datetime.now()
    
    # Drone 1: Flying at 10m altitude
    waypoints1 = create_waypoints_straight_line((0, 0), (100, 0), altitude=10)
    mission1 = DroneMission(
        drone_id="Drone_Low",
        waypoints=waypoints1,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    
    # Drone 2: Same ground path but at 50m altitude
    waypoints2 = create_waypoints_straight_line((0, 0), (100, 0), altitude=50)
    mission2 = DroneMission(
        drone_id="Drone_High",
        waypoints=waypoints2,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    
    # Check for conflicts
    schedule = FlightSchedule()
    schedule.add_flight(mission2)
    
    engine = DeconflictionEngine()
    result = engine.check_mission(mission1, schedule)
    
    print(f"\nResult: {'✓ SAFE' if result.is_safe else '✗ UNSAFE'}")
    print(f"Conflicts detected: {len(result.conflicts)}")
    print(f"\nNote: Same ground path but 40m vertical separation")
    print(f"  Drone_Low altitude: 10m")
    print(f"  Drone_High altitude: 50m")
    
    if result.recommendations:
        print("\nRecommendations:")
        for rec in result.recommendations:
            print(f"  - {rec}")
    
    return mission1, mission2, result


def run_pybullet_visualization(mission1, mission2, conflicts=None):
    """
    Run PyBullet visualization for a scenario.
    """
    if not SIMULATION_AVAILABLE:
        print("\nPyBullet not available. Skipping visualization.")
        print("Install PyBullet with: pip install pybullet")
        return
    
    print("\n" + "="*70)
    print("Launching PyBullet Visualization...")
    print("="*70)
    print("Close the PyBullet window to continue")
    
    sim = PyBulletSimulation(gui=True)
    
    # Add drones
    sim.add_drone(mission1, color=[0, 1, 0, 1])  # Green for primary
    sim.add_drone(mission2, color=[1, 0, 0, 1])  # Red for secondary
    
    # Visualize conflicts if any
    if conflicts:
        sim.visualize_conflicts(conflicts)
    
    # Run simulation
    schedule = FlightSchedule()
    schedule.add_flight(mission1)
    schedule.add_flight(mission2)
    
    sim.simulate_multiple(schedule, duration_seconds=30.0)
    
    input("\nPress Enter to close visualization...")
    sim.close()


def generate_ai_explanation_demo():
    """
    Demonstrate AI-powered conflict explanation generation.
    """
    print("\n" + "="*70)
    print("AI-Powered Conflict Explanation Demo")
    print("="*70)
    
    # Create a conflict scenario
    base_time = datetime.now()
    
    waypoints1 = create_waypoints_straight_line((0, 0), (100, 100), altitude=10)
    mission1 = DroneMission(
        drone_id="Primary_Drone",
        waypoints=waypoints1,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    
    waypoints2 = create_waypoints_straight_line((0, 100), (100, 0), altitude=10)
    mission2 = DroneMission(
        drone_id="Conflicting_Drone",
        waypoints=waypoints2,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    
    schedule = FlightSchedule()
    schedule.add_flight(mission2)
    
    engine = DeconflictionEngine()
    result = engine.check_mission(mission1, schedule)
    
    # Generate explanation
    generator = AIExplanationGenerator()
    explanation = generator.generate_explanation(result, mission1, use_ai=False)
    
    print("\n" + explanation)


def main():
    """Run all example scenarios."""
    print("\n" + "="*70)
    print("UAV STRATEGIC DECONFLICTION SYSTEM - EXAMPLE SCENARIOS")
    print("="*70)
    
    # Run all scenarios
    scenario_1_no_conflict()
    scenario_2_direct_conflict()
    scenario_3_temporal_separation()
    scenario_4_multiple_drone_conflict()
    scenario_5_3d_altitude_separation()
    
    # AI explanation demo
    generate_ai_explanation_demo()
    
    print("\n" + "="*70)
    print("All scenarios completed!")
    print("="*70)
    
    # Ask if user wants to see visualization
    response = input("\nWould you like to see PyBullet visualization for Scenario 2? (y/n): ")
    if response.lower() == 'y':
        m1, m2, result = scenario_2_direct_conflict()
        run_pybullet_visualization(m1, m2, result.conflicts)


if __name__ == "__main__":
    main()
