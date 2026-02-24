#!/usr/bin/env python3
"""
Run Matplotlib-based visualization (no PyBullet required).
Shows 2D/3D views of drone missions and conflicts.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from datetime import datetime, timedelta
from src.models import Waypoint, DroneMission, TimeWindow, FlightSchedule
from src.deconfliction import DeconflictionEngine
from src.matplotlib_viz import MatplotlibVisualization


def main():
    print("="*70)
    print("UAV DECONFLICTION - MATPLOTLIB VISUALIZATION")
    print("="*70)
    
    base_time = datetime.now()
    
    # Create primary mission
    print("\n[1] Creating primary mission...")
    primary_waypoints = [
        Waypoint(x=0, y=0, z=10, speed=5),
        Waypoint(x=50, y=50, z=10, speed=5),
        Waypoint(x=100, y=100, z=10, speed=5),
    ]
    primary = DroneMission(
        drone_id="Primary",
        waypoints=primary_waypoints,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    print(f"   Created: {primary.drone_id}")
    
    # Create schedule with conflicting drones
    print("\n[2] Creating flight schedule...")
    schedule = FlightSchedule()
    
    # Drone A - Parallel (safe)
    waypoints_a = [
        Waypoint(x=0, y=30, z=10, speed=5),
        Waypoint(x=50, y=80, z=10, speed=5),
        Waypoint(x=100, y=130, z=10, speed=5),
    ]
    drone_a = DroneMission(
        drone_id="Drone_A_Parallel",
        waypoints=waypoints_a,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    schedule.add_flight(drone_a)
    print(f"   Added: {drone_a.drone_id}")
    
    # Drone B - Crossing (CONFLICT!)
    waypoints_b = [
        Waypoint(x=0, y=100, z=10, speed=5),
        Waypoint(x=50, y=50, z=10, speed=5),
        Waypoint(x=100, y=0, z=10, speed=5),
    ]
    drone_b = DroneMission(
        drone_id="Drone_B_Crossing",
        waypoints=waypoints_b,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    schedule.add_flight(drone_b)
    print(f"   Added: {drone_b.drone_id}")
    
    # Drone C - Far away (safe)
    waypoints_c = [
        Waypoint(x=200, y=200, z=10, speed=5),
        Waypoint(x=300, y=200, z=10, speed=5),
    ]
    drone_c = DroneMission(
        drone_id="Drone_C_Far",
        waypoints=waypoints_c,
        time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
        safety_buffer=10.0
    )
    schedule.add_flight(drone_c)
    print(f"   Added: {drone_c.drone_id}")
    
    # Check for conflicts
    print("\n[3] Running deconfliction check...")
    engine = DeconflictionEngine()
    result = engine.check_mission(primary, schedule)
    
    print(f"   Result: {'SAFE' if result.is_safe else 'UNSAFE'}")
    print(f"   Conflicts: {len(result.conflicts)}")
    
    for c in result.conflicts:
        print(f"   - {c.primary_drone_id} vs {c.conflicting_drone_id}: {c.severity}")
    
    # Create visualization
    print("\n[4] Creating visualization...")
    viz = MatplotlibVisualization(figsize=(14, 10))
    
    # 2D plot
    print("   Generating 2D view...")
    viz.plot_schedule_2d(schedule, primary, result.conflicts)
    viz.save("/Users/apple/Desktop/FB/flytbase_v1/deconfliction_2d.png")
    
    # 3D plot
    print("   Generating 3D view...")
    viz.plot_schedule_3d(schedule, primary, result.conflicts)
    viz.save("/Users/apple/Desktop/FB/flytbase_v1/deconfliction_3d.png")
    
    print("\n" + "="*70)
    print("VISUALIZATION COMPLETE")
    print("="*70)
    print("\nOutput files:")
    print("  - deconfliction_2d.png (Top-down view)")
    print("  - deconfliction_3d.png (3D perspective)")
    print("\nLegend:")
    print("  - Green triangle: Start position")
    print("  - Red square: End position")
    print("  - Dashed circles: Safety buffers")
    print("  - X markers: Conflict locations")
    print("  - Colors: Different drones")
    print()


if __name__ == "__main__":
    main()
