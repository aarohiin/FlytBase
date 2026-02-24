# FlytBase V1 UAV Strategic Deconfliction System

A strategic deconfliction system that verifies whether a drone's planned waypoint mission is safe to execute in shared airspace. The system checks for conflicts in both space (3D coordinates) and time against simulated flight paths of multiple other drones.

## Features

- **4D Conflict Detection**: Detects conflicts in 3D space (x, y, z) + time
- **Spatial Deconfliction**: Minimum distance checking between drone trajectories
- **Temporal Deconfliction**: Time-synchronized conflict detection
- **PyBullet Simulation**: 3D visualization of drone missions and conflicts
- **AI-Powered Explanations**: Natural language conflict descriptions and recommendations
- **Flexible API**: Python API and CLI for mission validation

## Architecture

```
flytbase_v1/
├── src/
│   ├── models.py          # Core data models (Waypoint, DroneMission, etc.)
│   ├── deconfliction.py   # Deconfliction engine algorithms
│   ├── simulation.py      # PyBullet 3D visualization
│   ├── ai_explanation.py  # AI-powered conflict explanations
│   └── api.py             # Service API and CLI
├── tests/
│   └── test_deconfliction.py  # Unit tests
├── examples/
│   └── example_scenarios.py   # Demo scenarios
└── requirements.txt
```

## Installation

1. Create a virtual environment:
```bash
cd flytbase_v1
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### Basic Usage

```python
from datetime import datetime, timedelta
from src.models import Waypoint, DroneMission, TimeWindow, FlightSchedule
from src.deconfliction import DeconflictionEngine

# Create waypoints for primary mission
waypoints = [
    Waypoint(x=0, y=0, z=10, speed=5),
    Waypoint(x=100, y=0, z=10, speed=5),
    Waypoint(x=100, y=100, z=10, speed=5),
]

# Create mission
base_time = datetime.now()
mission = DroneMission(
    drone_id="Primary_Drone",
    waypoints=waypoints,
    time_window=TimeWindow(base_time, base_time + timedelta(minutes=5)),
    safety_buffer=10.0
)

# Create schedule with other flights
schedule = FlightSchedule()
# ... add other missions to schedule

# Check for conflicts
engine = DeconflictionEngine()
result = engine.check_mission(mission, schedule)

print(f"Is Safe: {result.is_safe}")
print(f"Conflicts: {len(result.conflicts)}")
for conflict in result.conflicts:
    print(f"  - {conflict}")
```

### Running Examples

```bash
python examples/example_scenarios.py
```

This will run through 5 different scenarios:
1. Parallel paths (no conflict)
2. Crossing paths (direct conflict)
3. Temporal separation (no conflict)
4. Multiple drone conflicts
5. 3D altitude separation (no conflict)

### PyBullet Visualization

```python
from src.simulation import PyBulletSimulation

# Create simulation
sim = PyBulletSimulation(gui=True)

# Add drones
sim.add_drone(mission1, color=[0, 1, 0, 1])  # Green
sim.add_drone(mission2, color=[1, 0, 0, 1])  # Red

# Visualize conflicts
sim.visualize_conflicts(result.conflicts)

# Run simulation
sim.simulate_multiple(schedule, duration_seconds=60)
```

### Running Tests

```bash
python tests/test_deconfliction.py
```

## CLI Usage

```bash
# Validate a mission
python -m src.api validate mission.json --schedule schedule.json --visualize

# Simulate multiple drones
python -m src.api simulate --schedule schedule.json --duration 60

# Check schedule for conflicts
python -m src.api check schedule.json
```

## AI-Powered Explanations

Set your OpenAI API key to enable AI-powered conflict explanations:

```bash
export OPENAI_API_KEY="your-api-key"
```

```python
from src.ai_explanation import AIExplanationGenerator

generator = AIExplanationGenerator()
explanation = generator.generate_explanation(result, mission)
print(explanation)
```

## Key Components

### Models

- **Waypoint**: 3D position with optional timestamp and speed
- **DroneMission**: Complete mission with waypoints and time window
- **FlightSchedule**: Collection of scheduled drone flights
- **Conflict**: Detected conflict with severity and location

### Deconfliction Engine

- **SpatialDeconfliction**: Checks minimum distance between paths
- **TemporalDeconfliction**: Validates time-based separation
- **PathInterpolator**: Interpolates positions along trajectories

### Simulation

- **PyBulletSimulation**: 3D visualization environment
- **DroneVisualizer**: Visual representation of drones
- Real-time trajectory visualization
- Conflict zone highlighting

## Configuration

### Safety Parameters

```python
engine = DeconflictionEngine(
    default_safety_buffer=10.0,  # Minimum safe distance (meters)
    time_tolerance=1.0,          # Time synchronization tolerance (seconds)
    spatial_samples=100          # Path sampling resolution
)
```

### Mission Parameters

```python
mission = DroneMission(
    drone_id="Drone_001",
    waypoints=waypoints,
    time_window=time_window,
    safety_buffer=15.0,  # Drone-specific safety buffer
    priority=2           # Mission priority level
)
```

## AI Tool Usage Documentation

This project was developed using AI-assisted tools to expedite development:

### How AI Tools Helped

1. **Code Structure Design**: AI helped design the modular architecture with clear separation of concerns between models, deconfliction logic, simulation, and API layers.

2. **Algorithm Implementation**: AI assisted in implementing complex geometric algorithms for:
   - Point-to-segment distance calculations
   - Segment-to-segment distance in 3D
   - Path interpolation and sampling

3. **Documentation**: AI helped generate comprehensive docstrings and this README.

4. **Testing**: AI helped create comprehensive unit tests covering various scenarios.

5. **Example Scenarios**: AI helped design realistic test scenarios that demonstrate different conflict types.

### Development Time Savings

Using AI tools reduced development time significantly:
- **Architecture Design**: ~2 hours saved
- **Core Algorithm Implementation**: ~4 hours saved
- **Documentation**: ~2 hours saved
- **Testing**: ~2 hours saved
- **Total**: ~10 hours of development time saved

## Requirements

- Python 3.8+
- PyBullet 3.2.5+
- NumPy 1.24+
- Matplotlib 3.7+
- OpenAI Python SDK (optional, for AI explanations)

## License

This project is created for the FlytBase Robotics Assignment 2026.

## Author

Developed as part of the FlytBase Robotics Assignment V1.
