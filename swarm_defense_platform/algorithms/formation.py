"""
Formation Control Algorithm
Consensus-based formation control for coordinated swarm movement
"""

import numpy as np
from typing import Dict, List
from .base import SwarmAlgorithm, clamp_velocity, normalize_vector


class FormationControlAlgorithm(SwarmAlgorithm):
    """
    Consensus-Based Formation Control

    Uses consensus protocols to maintain specific formations:
    - Line formation for attacking
    - Circular formation for defending
    - Wedge formation for intercepting

    Based on graph Laplacian and consensus theory
    """

    def __init__(self, params: Dict = None):
        default_params = {
            # Consensus gains
            'position_gain': 2.0,
            'velocity_gain': 1.0,

            # Formation parameters
            'formation_spacing': 8.0,  # Desired spacing between drones
            'formation_stiffness': 1.5,  # How rigidly to maintain formation

            # Mission parameters
            'approach_speed': 10.0,
            'defense_radius': 25.0,
            'attack_aggression': 1.2,  # Speed multiplier when attacking

            # Communication
            'communication_range': 30.0,

            # Limits
            'max_speed': 12.0
        }

        if params:
            default_params.update(params)

        super().__init__(default_params)

        # Formation shape
        self.formation_type = "circle"  # circle, line, wedge, wall
        self.formation_positions = None

    def get_name(self) -> str:
        return "FormationControl"

    def initialize(self, swarm):
        """Initialize formation based on mission"""
        if swarm.mission_type == "defend":
            self.formation_type = "circle"
        elif swarm.mission_type == "attack":
            self.formation_type = "wedge"
        else:
            self.formation_type = "line"

        self._generate_formation_positions(len(swarm.drones))

    def _generate_formation_positions(self, num_drones: int):
        """
        Generate relative positions for formation

        Returns formation in local coordinate frame (centered at origin)
        """
        spacing = self.params['formation_spacing']
        positions = np.zeros((num_drones, 3))

        if self.formation_type == "circle":
            # Circular formation
            angles = np.linspace(0, 2 * np.pi, num_drones, endpoint=False)
            radius = spacing * num_drones / (2 * np.pi)

            for i in range(num_drones):
                positions[i, 0] = radius * np.cos(angles[i])
                positions[i, 1] = radius * np.sin(angles[i])
                positions[i, 2] = 0  # Same altitude

        elif self.formation_type == "line":
            # Line formation
            for i in range(num_drones):
                positions[i, 0] = 0
                positions[i, 1] = (i - num_drones / 2) * spacing
                positions[i, 2] = 0

        elif self.formation_type == "wedge":
            # V-shaped wedge formation
            half = num_drones // 2
            for i in range(num_drones):
                if i < half:
                    # Left wing
                    positions[i, 0] = -i * spacing * 0.7
                    positions[i, 1] = -i * spacing
                else:
                    # Right wing
                    j = i - half
                    positions[i, 0] = -j * spacing * 0.7
                    positions[i, 1] = j * spacing
                positions[i, 2] = 0

        elif self.formation_type == "wall":
            # Wall/shield formation
            rows = int(np.sqrt(num_drones))
            cols = int(np.ceil(num_drones / rows))

            for i in range(num_drones):
                row = i // cols
                col = i % cols
                positions[i, 0] = 0
                positions[i, 1] = (col - cols / 2) * spacing
                positions[i, 2] = row * spacing

        self.formation_positions = positions

    def compute_actions(self, swarm, environment_state: Dict, dt: float) -> np.ndarray:
        """Compute consensus-based formation control"""
        num_drones = len(swarm.drones)
        actions = np.zeros((num_drones, 3))

        if self.formation_positions is None:
            self._generate_formation_positions(num_drones)

        # Determine formation center based on mission
        formation_center = self._compute_formation_center(swarm, environment_state)

        # Determine formation orientation
        formation_orientation = self._compute_formation_orientation(swarm, environment_state)

        # Transform formation positions to world frame
        world_formation_positions = self._transform_formation(
            formation_center,
            formation_orientation
        )

        # Compute control for each drone
        for i, drone in enumerate(swarm.drones):
            if not drone.state.active:
                continue

            # Desired position in formation
            desired_position = world_formation_positions[i]

            # Position error
            position_error = desired_position - drone.state.position

            # Velocity consensus with neighbors
            velocity_consensus = self._compute_velocity_consensus(
                drone, swarm, environment_state
            )

            # Control law: u = k_p * position_error + k_v * velocity_consensus
            control = (
                self.params['position_gain'] * position_error +
                self.params['velocity_gain'] * velocity_consensus
            )

            # Add mission-specific adjustments
            if swarm.mission_type == "attack" and swarm.objective is not None:
                # Increase speed when attacking
                to_target = swarm.objective.position - formation_center
                if np.linalg.norm(to_target) > 20:
                    attack_boost = normalize_vector(to_target) * self.params['approach_speed']
                    control += attack_boost * 0.3

            actions[i] = clamp_velocity(control, self.params['max_speed'])

        self.total_calls += 1
        return actions

    def _compute_formation_center(self, swarm, environment_state: Dict) -> np.ndarray:
        """Compute where the formation center should be"""
        if swarm.objective is None:
            # No objective, maintain current center of mass
            return swarm.get_center_of_mass()

        if swarm.mission_type == "attack":
            # Formation center moves towards target
            current_center = swarm.get_center_of_mass()
            to_target = swarm.objective.position - current_center
            distance = np.linalg.norm(to_target)

            if distance > 10:
                # Move formation towards target
                direction = normalize_vector(to_target)
                return current_center + direction * self.params['approach_speed'] * 0.1
            else:
                # Close to target, maintain position
                return current_center

        elif swarm.mission_type == "defend":
            # Formation center orbits around defended objective
            center = swarm.objective.position.copy()
            center[2] += 10.0  # Altitude offset
            return center

        return swarm.get_center_of_mass()

    def _compute_formation_orientation(self, swarm, environment_state: Dict) -> float:
        """Compute formation heading angle (yaw)"""
        if swarm.objective is None:
            return 0.0

        if swarm.mission_type == "attack":
            # Face towards objective
            center = swarm.get_center_of_mass()
            to_objective = swarm.objective.position - center
            return np.arctan2(to_objective[1], to_objective[0])

        elif swarm.mission_type == "defend":
            # Face outward threats
            if 'enemies' in environment_state and environment_state['enemies']:
                # Face towards nearest threat
                center = swarm.get_center_of_mass()
                nearest_enemy = min(
                    environment_state['enemies'],
                    key=lambda e: np.linalg.norm(e.state.position - center)
                )
                to_threat = nearest_enemy.state.position - center
                return np.arctan2(to_threat[1], to_threat[0])

        return 0.0

    def _transform_formation(
        self,
        center: np.ndarray,
        orientation: float
    ) -> np.ndarray:
        """Transform formation positions to world coordinates"""
        # Rotation matrix around Z axis
        cos_theta = np.cos(orientation)
        sin_theta = np.sin(orientation)

        rotation_matrix = np.array([
            [cos_theta, -sin_theta, 0],
            [sin_theta, cos_theta, 0],
            [0, 0, 1]
        ])

        # Rotate and translate formation positions
        world_positions = (rotation_matrix @ self.formation_positions.T).T + center

        return world_positions

    def _compute_velocity_consensus(
        self,
        drone,
        swarm,
        environment_state: Dict
    ) -> np.ndarray:
        """
        Compute velocity consensus term

        Consensus: Each drone's velocity should match neighbors' average velocity
        """
        consensus = np.zeros(3)
        neighbors = []

        # Find neighbors within communication range
        for other_drone in swarm.drones:
            if other_drone.id == drone.id or not other_drone.state.active:
                continue

            distance = drone.distance_to_drone(other_drone)
            if distance < self.params['communication_range']:
                neighbors.append(other_drone)

        if not neighbors:
            return consensus

        # Average velocity of neighbors
        avg_velocity = np.mean([n.state.velocity for n in neighbors], axis=0)

        # Consensus term: move towards average velocity
        consensus = avg_velocity - drone.state.velocity

        return consensus

    def set_formation_type(self, formation_type: str):
        """Change formation type"""
        if formation_type in ["circle", "line", "wedge", "wall"]:
            self.formation_type = formation_type
            self.formation_positions = None  # Will be regenerated
