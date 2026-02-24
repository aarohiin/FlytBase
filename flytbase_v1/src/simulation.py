"""
PyBullet-based 3D simulation for UAV deconfliction visualization.
Provides realistic physics simulation and visualization of drone missions.
"""

import pybullet as p
import pybullet_data
import numpy as np
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import time
import threading

from .models import DroneMission, Waypoint, Conflict, FlightSchedule


class DroneVisualizer:
    """
    Visual representation of a drone in PyBullet.
    """
    
    def __init__(
        self,
        drone_id: str,
        color: List[float],
        initial_position: np.ndarray = None,
        size: float = 0.3
    ):
        """
        Initialize drone visual representation.
        
        Args:
            drone_id: Unique drone identifier
            color: RGBA color [r, g, b, a]
            initial_position: Initial 3D position
            size: Visual size of the drone
        """
        self.drone_id = drone_id
        self.color = color
        self.size = size
        self.position = initial_position if initial_position is not None else np.array([0, 0, 1])
        
        # Create visual shape
        self.visual_shape = p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=size,
            rgbaColor=color
        )
        
        # Create collision shape (for safety zone visualization)
        self.collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_SPHERE,
            radius=size * 0.5
        )
        
        # Create multi-body
        self.body_id = p.createMultiBody(
            baseMass=1.0,
            baseCollisionShapeIndex=self.collision_shape,
            baseVisualShapeIndex=self.visual_shape,
            basePosition=self.position.tolist(),
            baseOrientation=[0, 0, 0, 1]
        )
        
        # Trajectory trail
        self.trail_points = []
        self.trail_line_id = None
        
        # Safety zone visualization
        self.safety_zone_id = None
    
    def update_position(self, position: np.ndarray) -> None:
        """Update drone position."""
        self.position = position
        p.resetBasePositionAndOrientation(
            self.body_id,
            position.tolist(),
            [0, 0, 0, 1]
        )
        
        # Add to trail
        self.trail_points.append(position.copy())
        if len(self.trail_points) > 100:
            self.trail_points.pop(0)
    
    def draw_trajectory(self, waypoints: List[Waypoint]) -> None:
        """Draw planned trajectory line."""
        points = [w.to_array() for w in waypoints]
        if len(points) >= 2:
            # Create line for each segment
            for i in range(len(points) - 1):
                p.addUserDebugLine(
                    points[i].tolist(),
                    points[i + 1].tolist(),
                    self.color[:3],
                    lineWidth=2,
                    lifeTime=0
                )
    
    def draw_safety_zone(self, radius: float) -> None:
        """Visualize safety buffer as a transparent sphere."""
        # Remove existing safety zone
        if self.safety_zone_id is not None:
            try:
                p.removeBody(self.safety_zone_id)
            except:
                pass
        
        # Create transparent visual shape for safety zone
        zone_visual = p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=radius,
            rgbaColor=[self.color[0], self.color[1], self.color[2], 0.1]
        )
        
        self.safety_zone_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=zone_visual,
            basePosition=self.position.tolist(),
            baseOrientation=[0, 0, 0, 1]
        )
    
    def remove(self) -> None:
        """Remove drone from simulation."""
        if self.body_id is not None:
            p.removeBody(self.body_id)
        if self.safety_zone_id is not None:
            try:
                p.removeBody(self.safety_zone_id)
            except:
                pass


class PyBulletSimulation:
    """
    Main PyBullet simulation environment for UAV deconfliction.
    """
    
    def __init__(
        self,
        gui: bool = True,
        time_scale: float = 1.0,
        ground_size: float = 100.0
    ):
        """
        Initialize PyBullet simulation.
        
        Args:
            gui: Whether to show GUI
            time_scale: Simulation speed multiplier (1.0 = real-time)
            ground_size: Size of the ground plane
        """
        self.gui = gui
        self.time_scale = time_scale
        self.ground_size = ground_size
        
        # Connect to PyBullet
        if gui:
            self.physics_client = p.connect(p.GUI)
        else:
            self.physics_client = p.connect(p.DIRECT)
        
        # Set data path for built-in models
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        
        # Set gravity
        p.setGravity(0, 0, -9.81)
        
        # Create ground plane
        self.ground_id = p.loadURDF("plane.urdf")
        p.changeVisualShape(self.ground_id, -1, rgbaColor=[0.3, 0.3, 0.3, 1])
        
        # Scale ground
        p.resetBasePositionAndOrientation(self.ground_id, [0, 0, 0], [0, 0, 0, 1])
        
        # Create grid on ground
        self._create_grid()
        
        # Drone visualizers
        self.drones: Dict[str, DroneVisualizer] = {}
        
        # Simulation state
        self.is_running = False
        self.simulation_time = datetime.now()
        self.conflict_visualizations = []
        
        # Camera setup
        if gui:
            p.resetDebugVisualizerCamera(
                cameraDistance=50,
                cameraYaw=45,
                cameraPitch=-30,
                cameraTargetPosition=[0, 0, 10]
            )
    
    def _create_grid(self, spacing: float = 10.0) -> None:
        """Create a grid on the ground for reference."""
        half_size = self.ground_size / 2
        num_lines = int(self.ground_size / spacing)
        
        for i in range(-num_lines // 2, num_lines // 2 + 1):
            x = i * spacing
            # Lines parallel to Y axis
            p.addUserDebugLine(
                [x, -half_size, 0.05],
                [x, half_size, 0.05],
                [0.5, 0.5, 0.5],
                lineWidth=1,
                lifeTime=0
            )
            # Lines parallel to X axis
            p.addUserDebugLine(
                [-half_size, x, 0.05],
                [half_size, x, 0.05],
                [0.5, 0.5, 0.5],
                lineWidth=1,
                lifeTime=0
            )
        
        # Add axis labels
        p.addUserDebugText("X", [half_size + 2, 0, 0.5], [1, 0, 0], textSize=2)
        p.addUserDebugText("Y", [0, half_size + 2, 0.5], [0, 1, 0], textSize=2)
    
    def add_drone(
        self,
        mission: DroneMission,
        color: Optional[List[float]] = None
    ) -> DroneVisualizer:
        """
        Add a drone to the simulation.
        
        Args:
            mission: Drone mission
            color: Optional RGBA color
        
        Returns:
            DroneVisualizer instance
        """
        if color is None:
            # Generate random color
            color = [
                np.random.uniform(0.3, 1.0),
                np.random.uniform(0.3, 1.0),
                np.random.uniform(0.3, 1.0),
                1.0
            ]
        
        # Create drone visualizer
        initial_pos = mission.waypoints[0].to_array() if mission.waypoints else np.array([0, 0, 1])
        drone = DroneVisualizer(
            drone_id=mission.drone_id,
            color=color,
            initial_position=initial_pos
        )
        
        # Draw planned trajectory
        drone.draw_trajectory(mission.waypoints)
        
        # Draw safety zone
        drone.draw_safety_zone(mission.safety_buffer)
        
        self.drones[mission.drone_id] = drone
        return drone
    
    def visualize_conflicts(self, conflicts: List[Conflict]) -> None:
        """
        Visualize conflict locations in the simulation.
        
        Args:
            conflicts: List of detected conflicts
        """
        # Clear previous conflict visualizations
        self.conflict_visualizations = []
        
        for conflict in conflicts:
            location = conflict.location
            
            # Determine color based on severity
            if conflict.severity == "CRITICAL":
                color = [1, 0, 0]  # Red
                size = 1.5
            elif conflict.severity == "HIGH":
                color = [1, 0.5, 0]  # Orange
                size = 1.2
            else:
                color = [1, 1, 0]  # Yellow
                size = 1.0
            
            # Create conflict marker
            marker_visual = p.createVisualShape(
                shapeType=p.GEOM_SPHERE,
                radius=size,
                rgbaColor=[color[0], color[1], color[2], 0.5]
            )
            
            marker_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=marker_visual,
                basePosition=location.tolist(),
                baseOrientation=[0, 0, 0, 1]
            )
            
            self.conflict_visualizations.append(marker_id)
            
            # Add text label
            p.addUserDebugText(
                f"CONFLICT: {conflict.primary_drone_id} vs {conflict.conflicting_drone_id}",
                [location[0], location[1], location[2] + 2],
                color,
                textSize=1.5,
                lifeTime=0
            )
            
            # Draw line connecting conflicting drones
            if conflict.primary_drone_id in self.drones:
                p.addUserDebugLine(
                    self.drones[conflict.primary_drone_id].position.tolist(),
                    location.tolist(),
                    color,
                    lineWidth=3,
                    lifeTime=0
                )
    
    def simulate_mission(
        self,
        mission: DroneMission,
        real_time: bool = True
    ) -> None:
        """
        Simulate a single mission in real-time.
        
        Args:
            mission: Mission to simulate
            real_time: Whether to run in real-time
        """
        if mission.drone_id not in self.drones:
            self.add_drone(mission)
        
        drone = self.drones[mission.drone_id]
        
        # Calculate simulation parameters
        duration = mission.time_window.duration().total_seconds()
        start_time = time.time()
        
        while time.time() - start_time < duration / self.time_scale:
            # Calculate current simulation time
            elapsed = (time.time() - start_time) * self.time_scale
            current_sim_time = mission.time_window.start + timedelta(seconds=elapsed)
            
            # Get position at current time
            position = mission.get_position_at_time(current_sim_time)
            
            if position is not None:
                drone.update_position(position)
            
            # Step physics
            p.stepSimulation()
            
            # Control simulation speed
            if real_time:
                time.sleep(1.0 / 240.0)  # 240 Hz physics
    
    def simulate_multiple(
        self,
        schedule: FlightSchedule,
        duration_seconds: float = 60.0,
        real_time: bool = True
    ) -> None:
        """
        Simulate multiple drones simultaneously.
        
        Args:
            schedule: Flight schedule with all missions
            duration_seconds: How long to simulate
            real_time: Whether to run in real-time
        """
        # Add all drones
        colors = [
            [1, 0, 0, 1],  # Red
            [0, 1, 0, 1],  # Green
            [0, 0, 1, 1],  # Blue
            [1, 1, 0, 1],  # Yellow
            [1, 0, 1, 1],  # Magenta
            [0, 1, 1, 1],  # Cyan
        ]
        
        for i, mission in enumerate(schedule.get_all_flights()):
            color = colors[i % len(colors)]
            self.add_drone(mission, color)
        
        # Run simulation
        start_time = time.time()
        sim_start_time = min(
            m.time_window.start for m in schedule.get_all_flights()
        ) if schedule.get_all_flights() else datetime.now()
        
        while time.time() - start_time < duration_seconds / self.time_scale:
            elapsed = (time.time() - start_time) * self.time_scale
            current_sim_time = sim_start_time + timedelta(seconds=elapsed)
            
            # Update all drones
            for mission in schedule.get_all_flights():
                if mission.drone_id in self.drones:
                    position = mission.get_position_at_time(current_sim_time)
                    if position is not None:
                        self.drones[mission.drone_id].update_position(position)
            
            # Step physics
            p.stepSimulation()
            
            if real_time:
                time.sleep(1.0 / 240.0)
    
    def capture_screenshot(self, filename: str = "simulation.png") -> None:
        """Capture a screenshot of the current simulation view."""
        if self.gui:
            # Get camera image
            width, height, rgbImg, depthImg, segImg = p.getCameraImage(
                1920, 1080,
                renderer=p.ER_BULLET_HARDWARE_OPENGL
            )
            
            # Save image
            import matplotlib.pyplot as plt
            plt.imsave(filename, rgbImg)
            print(f"Screenshot saved to {filename}")
    
    def reset(self) -> None:
        """Reset the simulation."""
        # Remove all drones
        for drone in self.drones.values():
            drone.remove()
        self.drones.clear()
        
        # Remove conflict markers
        for marker_id in self.conflict_visualizations:
            try:
                p.removeBody(marker_id)
            except:
                pass
        self.conflict_visualizations = []
        
        # Clear debug items
        p.removeAllUserDebugItems()
        
        # Recreate grid
        self._create_grid()
    
    def close(self) -> None:
        """Close the simulation."""
        self.reset()
        p.disconnect()
