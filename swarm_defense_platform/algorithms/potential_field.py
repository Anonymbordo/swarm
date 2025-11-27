"""
Potential Field Swarm Algorithm
Artificial potential field method for swarm coordination
"""

import numpy as np
from typing import Dict, List
from .base import SwarmAlgorithm, clamp_velocity, normalize_vector


class PotentialFieldAlgorithm(SwarmAlgorithm):
    """
    Potential Field-Based Swarm Control

    Creates artificial potential fields:
    - Attractive fields: Pull drones towards objectives
    - Repulsive fields: Push drones away from obstacles/threats/allies

    Drones move along the gradient of the combined potential field
    """

    def __init__(self, params: Dict = None):
        default_params = {
            # Attractive field parameters
            'goal_attraction_strength': 2.0,
            'goal_attraction_radius': 50.0,

            # Repulsive field parameters
            'obstacle_repulsion_strength': 5.0,
            'obstacle_repulsion_radius': 8.0,

            'ally_repulsion_strength': 3.0,
            'ally_repulsion_radius': 5.0,

            'enemy_repulsion_strength': 4.0,
            'enemy_repulsion_radius': 15.0,

            # Formation parameters
            'formation_attraction_strength': 1.5,

            # Speed
            'max_speed': 12.0,
            'min_speed': 2.0,

            # Defense parameters
            'defense_orbit_radius': 25.0,
            'defense_points': 8  # Number of defensive positions around objective
        }

        if params:
            default_params.update(params)

        super().__init__(default_params)

        # Defensive position assignments
        self.defense_assignments = {}

    def get_name(self) -> str:
        return "PotentialField"

    def initialize(self, swarm):
        """Assign defensive positions to drones"""
        if swarm.mission_type == "defend":
            self._assign_defense_positions(swarm)

    def _assign_defense_positions(self, swarm):
        """Assign each drone a position in defensive formation"""
        num_drones = len(swarm.drones)
        angles = np.linspace(0, 2 * np.pi, num_drones, endpoint=False)

        for i, drone in enumerate(swarm.drones):
            self.defense_assignments[drone.id] = angles[i]

    def compute_actions(self, swarm, environment_state: Dict, dt: float) -> np.ndarray:
        """Compute actions using potential field method"""
        num_drones = len(swarm.drones)
        actions = np.zeros((num_drones, 3))

        for i, drone in enumerate(swarm.drones):
            if not drone.state.active:
                continue

            # Compute total potential field gradient
            gradient = np.zeros(3)

            # 1. Attractive field from objective
            if swarm.objective is not None:
                gradient += self._compute_attractive_field(
                    drone, swarm.objective, swarm.mission_type
                )

            # 2. Repulsive field from allies (collision avoidance)
            if 'allies' in environment_state:
                for ally in environment_state['allies']:
                    if ally.id != drone.id:
                        gradient += self._compute_repulsive_field(
                            drone.state.position,
                            ally.state.position,
                            self.params['ally_repulsion_strength'],
                            self.params['ally_repulsion_radius']
                        )

            # 3. Repulsive field from enemies
            if 'enemies' in environment_state:
                for enemy in environment_state['enemies']:
                    gradient += self._compute_repulsive_field(
                        drone.state.position,
                        enemy.state.position,
                        self.params['enemy_repulsion_strength'],
                        self.params['enemy_repulsion_radius']
                    )

            # Convert gradient to velocity command
            if np.linalg.norm(gradient) > 1e-6:
                desired_velocity = normalize_vector(gradient) * self.params['max_speed']
            else:
                # No gradient, maintain position
                desired_velocity = np.zeros(3)

            actions[i] = clamp_velocity(desired_velocity, self.params['max_speed'])

        self.total_calls += 1
        return actions

    def _compute_attractive_field(self, drone, objective, mission_type: str) -> np.ndarray:
        """
        Compute attractive potential field gradient

        V_att = 0.5 * k_att * distance^2 (quadratic model)
        F_att = -grad(V_att) = -k_att * (current_pos - goal_pos)
        """
        gradient = np.zeros(3)

        if mission_type == "attack":
            # Simple attractive field towards target
            to_goal = objective.position - drone.state.position
            distance = np.linalg.norm(to_goal)

            # Quadratic potential (linear force)
            if distance > 0:
                gradient = self.params['goal_attraction_strength'] * to_goal

        elif mission_type == "defend":
            # Defend: attract to orbital position around objective
            if drone.id in self.defense_assignments:
                angle = self.defense_assignments[drone.id]
            else:
                # Fallback: use drone ID to determine angle
                angle = (drone.id * 2 * np.pi) / max(1, len([d for d in drone.__class__.__dict__ if hasattr(d, 'id')]))

            # Compute target position in orbit
            radius = self.params['defense_orbit_radius']
            target_pos = objective.position.copy()
            target_pos[0] += radius * np.cos(angle)
            target_pos[1] += radius * np.sin(angle)
            target_pos[2] = objective.position[2] + 10.0  # Altitude offset

            # Attractive field to orbital position
            to_target = target_pos - drone.state.position
            gradient = self.params['formation_attraction_strength'] * to_target

        return gradient

    def _compute_repulsive_field(
        self,
        position: np.ndarray,
        obstacle_position: np.ndarray,
        strength: float,
        radius: float
    ) -> np.ndarray:
        """
        Compute repulsive potential field gradient

        V_rep = 0.5 * k_rep * (1/distance - 1/radius)^2  if distance < radius
              = 0                                         otherwise

        F_rep = k_rep * (1/distance - 1/radius) * (1/distance^2) * direction
        """
        gradient = np.zeros(3)

        diff = position - obstacle_position
        distance = np.linalg.norm(diff)

        if 0 < distance < radius:
            # Repulsive force (inversely proportional to distance)
            magnitude = strength * (1.0/distance - 1.0/radius) * (1.0/(distance**2))
            direction = normalize_vector(diff)
            gradient = magnitude * direction

        return gradient

    def _compute_tangential_field(self, position: np.ndarray, center: np.ndarray) -> np.ndarray:
        """Compute tangential field for orbital motion"""
        to_center = center - position
        # Tangent vector (perpendicular in XY plane)
        tangent = np.array([-to_center[1], to_center[0], 0])
        return normalize_vector(tangent) * self.params['max_speed'] * 0.5
