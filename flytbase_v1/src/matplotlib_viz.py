"""
Matplotlib-based 2D/3D visualization for UAV missions.
Alternative to PyBullet when PyBullet is not available.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Optional
from datetime import datetime

from .models import DroneMission, Conflict, FlightSchedule


class MatplotlibVisualization:
    """
    2D/3D visualization using matplotlib.
    Lightweight alternative to PyBullet.
    """
    
    def __init__(self, figsize: tuple = (12, 10)):
        """Initialize visualization."""
        self.figsize = figsize
        self.colors = ['green', 'red', 'blue', 'orange', 'purple', 'cyan', 'magenta']
    
    def plot_mission_2d(
        self,
        mission: DroneMission,
        color: str = 'blue',
        label: str = None,
        show_safety_buffer: bool = True,
        ax = None
    ):
        """Plot a mission in 2D (top-down view)."""
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        
        # Extract waypoints
        x = [w.x for w in mission.waypoints]
        y = [w.y for w in mission.waypoints]
        
        label = label or mission.drone_id
        
        # Plot trajectory
        ax.plot(x, y, 'o-', color=color, label=f'{label} (path)', linewidth=2, markersize=8)
        
        # Plot start and end
        ax.scatter(x[0], y[0], color='green', s=200, marker='^', 
                  edgecolors='black', linewidths=2, zorder=5, label=f'{label} start')
        ax.scatter(x[-1], y[-1], color='red', s=200, marker='s', 
                  edgecolors='black', linewidths=2, zorder=5, label=f'{label} end')
        
        # Draw safety buffer circles at waypoints
        if show_safety_buffer:
            for wp in mission.waypoints:
                circle = plt.Circle(
                    (wp.x, wp.y), 
                    mission.safety_buffer, 
                    color=color, 
                    fill=False, 
                    linestyle='--', 
                    alpha=0.5,
                    linewidth=1
                )
                ax.add_patch(circle)
        
        ax.set_xlabel('X (meters)', fontsize=12)
        ax.set_ylabel('Y (meters)', fontsize=12)
        ax.set_title('UAV Mission Trajectories (Top-Down View)', fontsize=14)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        ax.axis('equal')
        
        return ax
    
    def plot_mission_3d(
        self,
        mission: DroneMission,
        color: str = 'blue',
        label: str = None,
        ax = None
    ):
        """Plot a mission in 3D."""
        if ax is None:
            fig = plt.figure(figsize=self.figsize)
            ax = fig.add_subplot(111, projection='3d')
        
        # Extract waypoints
        x = [w.x for w in mission.waypoints]
        y = [w.y for w in mission.waypoints]
        z = [w.z for w in mission.waypoints]
        
        label = label or mission.drone_id
        
        # Plot trajectory
        ax.plot(x, y, z, 'o-', color=color, label=f'{label} (path)', linewidth=2, markersize=8)
        
        # Plot start and end
        ax.scatter(x[0], y[0], z[0], color='green', s=200, marker='^', 
                  edgecolors='black', linewidths=2, label=f'{label} start')
        ax.scatter(x[-1], y[-1], z[-1], color='red', s=200, marker='s', 
                  edgecolors='black', linewidths=2, label=f'{label} end')
        
        ax.set_xlabel('X (meters)', fontsize=12)
        ax.set_ylabel('Y (meters)', fontsize=12)
        ax.set_zlabel('Z/Altitude (meters)', fontsize=12)
        ax.set_title('UAV Mission Trajectories (3D View)', fontsize=14)
        ax.legend(loc='best')
        
        return ax
    
    def plot_schedule_2d(
        self,
        schedule: FlightSchedule,
        primary_mission: Optional[DroneMission] = None,
        conflicts: Optional[List[Conflict]] = None
    ):
        """Plot all missions in schedule with conflicts."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot primary mission first
        if primary_mission:
            self.plot_mission_2d(
                primary_mission, 
                color='green', 
                label=f'{primary_mission.drone_id} (PRIMARY)',
                show_safety_buffer=True,
                ax=ax
            )
        
        # Plot other missions
        for i, mission in enumerate(schedule.get_all_flights()):
            if primary_mission and mission.drone_id == primary_mission.drone_id:
                continue
            
            color = self.colors[(i + 1) % len(self.colors)]
            self.plot_mission_2d(
                mission, 
                color=color, 
                label=mission.drone_id,
                show_safety_buffer=True,
                ax=ax
            )
        
        # Plot conflicts
        if conflicts:
            for conflict in conflicts:
                if conflict.location is not None:
                    # Determine color based on severity
                    if conflict.severity == 'CRITICAL':
                        color = 'darkred'
                        size = 300
                    elif conflict.severity == 'HIGH':
                        color = 'red'
                        size = 250
                    elif conflict.severity == 'MEDIUM':
                        color = 'orange'
                        size = 200
                    else:
                        color = 'yellow'
                        size = 150
                    
                    ax.scatter(
                        conflict.location[0], 
                        conflict.location[1],
                        color=color,
                        s=size,
                        marker='X',
                        edgecolors='black',
                        linewidths=2,
                        zorder=10,
                        label=f'Conflict: {conflict.primary_drone_id} vs {conflict.conflicting_drone_id}'
                    )
                    
                    # Add text annotation
                    ax.annotate(
                        f'{conflict.severity}\n{conflict.distance:.1f}m',
                        (conflict.location[0], conflict.location[1]),
                        xytext=(10, 10),
                        textcoords='offset points',
                        fontsize=9,
                        bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.7)
                    )
        
        ax.set_title('UAV Deconfliction Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig, ax
    
    def plot_schedule_3d(
        self,
        schedule: FlightSchedule,
        primary_mission: Optional[DroneMission] = None,
        conflicts: Optional[List[Conflict]] = None
    ):
        """Plot all missions in 3D with conflicts."""
        fig = plt.figure(figsize=self.figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot primary mission
        if primary_mission:
            self.plot_mission_3d(
                primary_mission, 
                color='green', 
                label=f'{primary_mission.drone_id} (PRIMARY)',
                ax=ax
            )
        
        # Plot other missions
        for i, mission in enumerate(schedule.get_all_flights()):
            if primary_mission and mission.drone_id == primary_mission.drone_id:
                continue
            
            color = self.colors[(i + 1) % len(self.colors)]
            self.plot_mission_3d(mission, color=color, label=mission.drone_id, ax=ax)
        
        # Plot conflicts
        if conflicts:
            for conflict in conflicts:
                if conflict.location is not None:
                    if conflict.severity == 'CRITICAL':
                        color = 'darkred'
                        size = 300
                    elif conflict.severity == 'HIGH':
                        color = 'red'
                        size = 250
                    elif conflict.severity == 'MEDIUM':
                        color = 'orange'
                        size = 200
                    else:
                        color = 'yellow'
                        size = 150
                    
                    ax.scatter(
                        conflict.location[0], 
                        conflict.location[1],
                        conflict.location[2],
                        color=color,
                        s=size,
                        marker='X',
                        edgecolors='black',
                        linewidths=2,
                        label=f'Conflict: {conflict.severity}'
                    )
        
        ax.set_title('UAV Deconfliction Analysis (3D)', fontsize=16, fontweight='bold')
        return fig, ax
    
    def show(self):
        """Display the plot."""
        plt.show()
    
    def save(self, filename: str):
        """Save the plot to file."""
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {filename}")


def quick_visualize(
    primary_mission: DroneMission,
    schedule: FlightSchedule,
    conflicts: Optional[List[Conflict]] = None,
    save_path: Optional[str] = None
):
    """
    Quick visualization function.
    
    Usage:
        from src.matplotlib_viz import quick_visualize
        quick_visualize(mission, schedule, conflicts, save_path="output.png")
    """
    viz = MatplotlibVisualization()
    viz.plot_schedule_2d(schedule, primary_mission, conflicts)
    
    if save_path:
        viz.save(save_path)
    else:
        viz.show()
