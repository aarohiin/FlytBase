#!/usr/bin/env python3
"""
Simple demonstration of the UAV Strategic Deconfliction System.
This is a minimal example showing the core functionality.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from datetime import datetime, timedelta
from src.models import Waypoint, DroneMission, TimeWindow, FlightSchedule
from src.deconfliction import DeconflictionEngine
from src.ai_explanation import AIExplanationGenerator


def main():
    print("=" * 70)
    print("UAV STRATEGIC DECONFLICTION SYSTEM - SIMPLE DEMO")
    print("=" * 70)
    
    # Create a base time for all missions
    base_time = datetime.now()
    
    # ============================================
    # Define Primary Mission
    # ============================================
    print("\n[1] Creating primary drone mission...")
    
    primary_waypoints = [
        Waypoint(x=0, y=0, z=10, speed=5),
        Waypoint(x=50, y=50, z=10, speed=5),
        Waypoint(x=100, y=100, z=10, speed=5),
    ]
    
    primary_mission = DroneMission(
        drone_id="Primary_Drone",
        waypoints=primary_waypoints,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0,
        priority=1
    )
    
    print(f"   Mission: {primary_mission.drone_id}")
    print(f"   Waypoints: {len(primary_waypoints)}")
    print(f"   Total Distance: {primary_mission.total_distance():.1f}m")
    print(f"   Time Window: {primary_mission.time_window}")
    
    # ============================================
    # Define Other Drone Missions (Flight Schedule)
    # ============================================
    print("\n[2] Creating flight schedule with other drones...")
    
    schedule = FlightSchedule()
    
    # Drone A - Flying parallel (safe separation)
    drone_a_waypoints = [
        Waypoint(x=0, y=30, z=10, speed=5),
        Waypoint(x=50, y=80, z=10, speed=5),
        Waypoint(x=100, y=130, z=10, speed=5),
    ]
    drone_a = DroneMission(
        drone_id="Drone_A_Parallel",
        waypoints=drone_a_waypoints,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    schedule.add_flight(drone_a)
    print(f"   Added: {drone_a.drone_id} (parallel path, safe)")
    
    # Drone B - Flying crossing path (CONFLICT!)
    drone_b_waypoints = [
        Waypoint(x=0, y=100, z=10, speed=5),
        Waypoint(x=50, y=50, z=10, speed=5),
        Waypoint(x=100, y=0, z=10, speed=5),
    ]
    drone_b = DroneMission(
        drone_id="Drone_B_Crossing",
        waypoints=drone_b_waypoints,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    schedule.add_flight(drone_b)
    print(f"   Added: {drone_b.drone_id} (crossing path, conflict expected)")
    
    # Drone C - Same time but far away (safe)
    drone_c_waypoints = [
        Waypoint(x=200, y=200, z=10, speed=5),
        Waypoint(x=300, y=200, z=10, speed=5),
    ]
    drone_c = DroneMission(
        drone_id="Drone_C_FarAway",
        waypoints=drone_c_waypoints,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    schedule.add_flight(drone_c)
    print(f"   Added: {drone_c.drone_id} (far away, safe)")
    
    # ============================================
    # Run Deconfliction Check
    # ============================================
    print("\n[3] Running deconfliction check...")
    
    engine = DeconflictionEngine(default_safety_buffer=10.0)
    result = engine.check_mission(primary_mission, schedule)
    
    print(f"\n   {'='*50}")
    print(f"   RESULT: {'✓ SAFE TO PROCEED' if result.is_safe else '✗ UNSAFE - CONFLICTS DETECTED'}")
    print(f"   {'='*50}")
    print(f"   Total Conflicts: {len(result.conflicts)}")
    
    if result.conflicts:
        print("\n   Conflict Details:")
        for i, conflict in enumerate(result.conflicts, 1):
            print(f"\n   Conflict #{i}:")
            print(f"     - Drones: {conflict.primary_drone_id} vs {conflict.conflicting_drone_id}")
            print(f"     - Severity: {conflict.severity}")
            print(f"     - Distance: {conflict.distance:.2f}m (required: {conflict.required_separation}m)")
            print(f"     - Location: ({conflict.location[0]:.1f}, {conflict.location[1]:.1f}, {conflict.location[2]:.1f})")
            print(f"     - Time: {conflict.time.strftime('%H:%M:%S')}")
    
    if result.recommendations:
        print("\n   Recommendations:")
        for rec in result.recommendations:
            print(f"     • {rec}")
    
    # ============================================
    # Generate AI Explanation
    # ============================================
    print("\n[4] Generating detailed explanation...")
    
    generator = AIExplanationGenerator()
    explanation = generator.generate_explanation(
        result, 
        primary_mission, 
        use_ai=False  # Use template-based explanation
    )
    
    print("\n" + explanation)
    
    # ============================================
    # Summary
    # ============================================
    print("\n" + "=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)
    print("\nKey Takeaways:")
    print("  • System detected conflict with Drone_B (crossing path)")
    print("  • No conflict with Drone_A (parallel, safe separation)")
    print("  • No conflict with Drone_C (far away)")
    print("  • Recommendations provided for conflict resolution")
    print("\nNext Steps:")
    print("  • Run 'python examples/example_scenarios.py' for more scenarios")
    print("  • Run 'python tests/test_deconfliction.py' for unit tests")
    print("  • Try PyBullet visualization for 3D view")
    print()


if __name__ == "__main__":
    main()
