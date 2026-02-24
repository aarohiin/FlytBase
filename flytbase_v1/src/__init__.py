"""
FlytBase V1 UAV Strategic Deconfliction System

A strategic deconfliction system that verifies whether a drone's planned 
waypoint mission is safe to execute in shared airspace.
"""

__version__ = "1.0.0"
__author__ = "FlytBase Assignment"

from .models import Waypoint, DroneMission, FlightSchedule, Conflict
from .deconfliction import DeconflictionEngine

try:
    from .simulation import PyBulletSimulation
    SIMULATION_AVAILABLE = True
except ImportError:
    SIMULATION_AVAILABLE = False
    PyBulletSimulation = None

__all__ = [
    "Waypoint",
    "DroneMission", 
    "FlightSchedule",
    "Conflict",
    "DeconflictionEngine",
]

if SIMULATION_AVAILABLE:
    __all__.append("PyBulletSimulation")
