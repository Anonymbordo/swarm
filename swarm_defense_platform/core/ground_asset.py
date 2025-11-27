"""
Ground Asset Model
Represents ground targets that need protection or are attack objectives
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class GroundAssetParams:
    """Parameters for ground asset"""
    max_health: float = 100.0
    detection_radius: float = 100.0  # Can detect threats within this radius
    defense_radius: float = 30.0  # Radius to be defended
    critical_radius: float = 10.0  # If threat enters, critical damage
    size: float = 5.0  # Physical size in meters
    mobile: bool = False  # Can it move?
    max_speed: float = 2.0  # m/s if mobile


class GroundAsset:
    """
    Ground Asset (Target to protect or attack)

    Features:
    - Health system
    - Threat detection
    - Defense zone definition
    - Optional mobility
    - Sensor simulation (radar-like detection)
    """

    def __init__(
        self,
        asset_id: int,
        position: np.ndarray,
        name: str = "Ground Asset",
        params: Optional[GroundAssetParams] = None
    ):
        self.id = asset_id
        self.name = name
        self.params = params if params is not None else GroundAssetParams()

        # Position (2D for ground, z=0)
        self.position = np.array(position, dtype=np.float64)
        if len(self.position) == 2:
            self.position = np.array([position[0], position[1], 0.0])

        # State
        self.health = self.params.max_health
        self.active = True
        self.under_attack = False

        # Threat tracking
        self.detected_threats = []
        self.threat_history = []

        # Defense metrics
        self.total_damage_received = 0.0
        self.critical_breaches = 0  # Times enemy entered critical radius
        self.time_under_threat = 0.0

        # Movement (if mobile)
        self.velocity = np.zeros(3)
        self.desired_position = self.position.copy()

    def detect_threats(self, drones: List) -> List:
        """
        Detect threatening drones within detection radius

        Args:
            drones: List of Drone objects

        Returns:
            List of detected threat drones
        """
        self.detected_threats = []

        for drone in drones:
            if not drone.state.active:
                continue

            distance = np.linalg.norm(drone.state.position - self.position)

            if distance <= self.params.detection_radius:
                self.detected_threats.append({
                    'drone': drone,
                    'distance': distance,
                    'bearing': self._calculate_bearing(drone.state.position),
                    'threat_level': self._assess_threat_level(drone, distance)
                })

        # Sort by threat level
        self.detected_threats.sort(key=lambda x: x['threat_level'], reverse=True)

        return self.detected_threats

    def _calculate_bearing(self, drone_position: np.ndarray) -> float:
        """Calculate bearing angle to drone (radians)"""
        diff = drone_position[:2] - self.position[:2]
        return np.arctan2(diff[1], diff[0])

    def _assess_threat_level(self, drone, distance: float) -> float:
        """
        Assess threat level of a drone (0.0 to 1.0)

        Factors:
        - Distance (closer = higher threat)
        - Velocity towards asset (approaching = higher threat)
        - Drone health (healthier = higher threat)
        """
        # Distance component (inverse)
        distance_threat = 1.0 - min(distance / self.params.detection_radius, 1.0)

        # Velocity component (approaching drones are more threatening)
        to_asset = self.position - drone.state.position
        to_asset_norm = to_asset / (np.linalg.norm(to_asset) + 1e-6)
        velocity_alignment = np.dot(drone.state.velocity, to_asset_norm)
        velocity_threat = max(0, velocity_alignment) / (drone.params.max_velocity + 1e-6)

        # Health component
        health_threat = drone.state.health

        # Combined threat (weighted average)
        threat = 0.5 * distance_threat + 0.3 * velocity_threat + 0.2 * health_threat

        return threat

    def check_breach(self, drones: List) -> dict:
        """
        Check if any hostile drones breached defense zones

        Returns:
            dict with breach information
        """
        breach_info = {
            'defense_breached': False,
            'critical_breached': False,
            'breaching_drones': []
        }

        for drone in drones:
            if not drone.state.active:
                continue

            distance = np.linalg.norm(drone.state.position - self.position)

            if distance <= self.params.critical_radius:
                breach_info['critical_breached'] = True
                breach_info['breaching_drones'].append((drone, 'critical'))
                self.critical_breaches += 1
            elif distance <= self.params.defense_radius:
                breach_info['defense_breached'] = True
                breach_info['breaching_drones'].append((drone, 'defense'))

        self.under_attack = len(breach_info['breaching_drones']) > 0

        return breach_info

    def take_damage(self, damage: float, source: str = "unknown"):
        """Apply damage to ground asset"""
        self.health = max(0.0, self.health - damage)
        self.total_damage_received += damage

        self.threat_history.append({
            'damage': damage,
            'source': source,
            'health_remaining': self.health
        })

        if self.health <= 0:
            self.active = False

    def update(self, dt: float):
        """Update ground asset state"""
        if not self.active:
            return

        # If mobile, update position
        if self.params.mobile:
            # Simple movement towards desired position
            to_desired = self.desired_position - self.position
            distance = np.linalg.norm(to_desired)

            if distance > 0.1:
                direction = to_desired / distance
                speed = min(self.params.max_speed, distance / dt)
                self.velocity = direction * speed
                self.position += self.velocity * dt
            else:
                self.velocity = np.zeros(3)

        # Update time under threat
        if self.under_attack:
            self.time_under_threat += dt

    def get_defense_zone_boundary(self, num_points: int = 32) -> np.ndarray:
        """Get points forming the defense zone circle for visualization"""
        angles = np.linspace(0, 2 * np.pi, num_points)
        points = np.zeros((num_points, 3))
        points[:, 0] = self.position[0] + self.params.defense_radius * np.cos(angles)
        points[:, 1] = self.position[1] + self.params.defense_radius * np.sin(angles)
        points[:, 2] = self.position[2]
        return points

    def get_critical_zone_boundary(self, num_points: int = 32) -> np.ndarray:
        """Get points forming the critical zone circle for visualization"""
        angles = np.linspace(0, 2 * np.pi, num_points)
        points = np.zeros((num_points, 3))
        points[:, 0] = self.position[0] + self.params.critical_radius * np.cos(angles)
        points[:, 1] = self.position[1] + self.params.critical_radius * np.sin(angles)
        points[:, 2] = self.position[2]
        return points

    def get_status(self) -> dict:
        """Get current status summary"""
        return {
            'id': self.id,
            'name': self.name,
            'position': self.position.copy(),
            'health': self.health,
            'health_percent': (self.health / self.params.max_health) * 100,
            'active': self.active,
            'under_attack': self.under_attack,
            'detected_threats': len(self.detected_threats),
            'critical_breaches': self.critical_breaches,
            'total_damage': self.total_damage_received,
            'time_under_threat': self.time_under_threat
        }

    def __repr__(self):
        return (f"GroundAsset(id={self.id}, name={self.name}, "
                f"health={self.health:.1f}/{self.params.max_health}, "
                f"active={self.active})")
