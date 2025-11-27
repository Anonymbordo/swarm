"""
Drone Dynamics Model
3D Quadcopter dynamics with simplified physics for swarm simulation
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class DroneState:
    """Complete state representation of a drone"""
    position: np.ndarray  # [x, y, z] in meters
    velocity: np.ndarray  # [vx, vy, vz] in m/s
    acceleration: np.ndarray  # [ax, ay, az] in m/s^2
    orientation: np.ndarray  # [roll, pitch, yaw] in radians
    angular_velocity: np.ndarray  # [p, q, r] in rad/s
    health: float  # 0.0 to 1.0
    active: bool  # Is drone operational

    def __post_init__(self):
        """Ensure all arrays are numpy arrays"""
        self.position = np.array(self.position, dtype=np.float64)
        self.velocity = np.array(self.velocity, dtype=np.float64)
        self.acceleration = np.array(self.acceleration, dtype=np.float64)
        self.orientation = np.array(self.orientation, dtype=np.float64)
        self.angular_velocity = np.array(self.angular_velocity, dtype=np.float64)


@dataclass
class DroneParams:
    """Physical parameters of the drone"""
    mass: float = 1.5  # kg
    max_thrust: float = 25.0  # N
    max_velocity: float = 15.0  # m/s
    max_acceleration: float = 10.0  # m/s^2
    max_angular_velocity: float = np.pi  # rad/s
    drag_coefficient: float = 0.1  # dimensionless
    collision_radius: float = 0.5  # meters
    detection_range: float = 50.0  # meters
    engagement_range: float = 10.0  # meters for combat


class Drone:
    """
    3D Quadcopter Model

    Simplified dynamics:
    - Position control via velocity commands
    - 3D motion with gravity compensation
    - Collision detection
    - Health/damage system for combat
    """

    def __init__(
        self,
        drone_id: int,
        initial_position: np.ndarray,
        team: str = "neutral",
        params: Optional[DroneParams] = None
    ):
        self.id = drone_id
        self.team = team  # "blue", "red", "grey", "neutral"
        self.params = params if params is not None else DroneParams()

        # Initialize state
        self.state = DroneState(
            position=initial_position,
            velocity=np.zeros(3),
            acceleration=np.zeros(3),
            orientation=np.zeros(3),
            angular_velocity=np.zeros(3),
            health=1.0,
            active=True
        )

        # Control inputs
        self.desired_velocity = np.zeros(3)

        # Mission tracking
        self.target = None
        self.mission_status = "idle"  # idle, engaging, defending, attacking

        # Energy tracking
        self.energy_consumed = 0.0

    def set_desired_velocity(self, velocity: np.ndarray):
        """Set desired velocity command (will be clamped to limits)"""
        velocity = np.array(velocity)
        speed = np.linalg.norm(velocity)

        if speed > self.params.max_velocity:
            velocity = velocity / speed * self.params.max_velocity

        self.desired_velocity = velocity

    def update(self, dt: float):
        """
        Update drone state using simplified dynamics

        Args:
            dt: Time step in seconds
        """
        if not self.state.active:
            return

        # Simple velocity tracking control
        velocity_error = self.desired_velocity - self.state.velocity

        # P controller for velocity tracking
        kp = 2.0
        desired_acceleration = kp * velocity_error

        # Clamp acceleration
        accel_mag = np.linalg.norm(desired_acceleration)
        if accel_mag > self.params.max_acceleration:
            desired_acceleration = desired_acceleration / accel_mag * self.params.max_acceleration

        # Apply drag
        drag_force = -self.params.drag_coefficient * self.state.velocity
        drag_acceleration = drag_force / self.params.mass

        # Total acceleration
        self.state.acceleration = desired_acceleration + drag_acceleration

        # Update velocity (Euler integration)
        self.state.velocity += self.state.acceleration * dt

        # Clamp velocity
        speed = np.linalg.norm(self.state.velocity)
        if speed > self.params.max_velocity:
            self.state.velocity = self.state.velocity / speed * self.params.max_velocity

        # Update position
        self.state.position += self.state.velocity * dt

        # Ground constraint (minimum altitude)
        if self.state.position[2] < 0.5:
            self.state.position[2] = 0.5
            self.state.velocity[2] = max(0, self.state.velocity[2])

        # Update orientation based on velocity direction (simplified)
        if speed > 0.1:
            # Yaw towards movement direction
            self.state.orientation[2] = np.arctan2(self.state.velocity[1], self.state.velocity[0])

            # Pitch based on vertical velocity
            horizontal_speed = np.linalg.norm(self.state.velocity[:2])
            if horizontal_speed > 0.1:
                self.state.orientation[1] = np.arctan2(-self.state.velocity[2], horizontal_speed) * 0.3

        # Energy consumption (proportional to acceleration magnitude)
        self.energy_consumed += accel_mag * dt

        # Check if destroyed
        if self.state.health <= 0:
            self.state.active = False
            self.state.velocity = np.zeros(3)

    def take_damage(self, damage: float):
        """Apply damage to drone"""
        self.state.health = max(0.0, self.state.health - damage)
        if self.state.health <= 0:
            self.state.active = False

    def check_collision(self, other: 'Drone') -> bool:
        """Check collision with another drone"""
        if not self.state.active or not other.state.active:
            return False

        distance = np.linalg.norm(self.state.position - other.state.position)
        return distance < (self.params.collision_radius + other.params.collision_radius)

    def distance_to(self, position: np.ndarray) -> float:
        """Calculate distance to a position"""
        return np.linalg.norm(self.state.position - np.array(position))

    def distance_to_drone(self, other: 'Drone') -> float:
        """Calculate distance to another drone"""
        return self.distance_to(other.state.position)

    def in_engagement_range(self, other: 'Drone') -> bool:
        """Check if another drone is in engagement range"""
        return self.distance_to_drone(other) <= self.params.engagement_range

    def in_detection_range(self, position: np.ndarray) -> bool:
        """Check if position is in detection range"""
        return self.distance_to(position) <= self.params.detection_range

    def get_state_vector(self) -> np.ndarray:
        """Get flattened state vector for ML algorithms"""
        return np.concatenate([
            self.state.position,
            self.state.velocity,
            self.state.orientation,
            [self.state.health]
        ])

    def __repr__(self):
        return (f"Drone(id={self.id}, team={self.team}, "
                f"pos={self.state.position}, "
                f"health={self.state.health:.2f}, "
                f"active={self.state.active})")
