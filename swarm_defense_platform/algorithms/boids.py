"""
Boids-Based Swarm Algorithm
Classic flocking behavior with mission objectives
"""

import numpy as np
from typing import Dict
from .base import SwarmAlgorithm, clamp_velocity, normalize_vector


class BoidsAlgorithm(SwarmAlgorithm):
    """
    Boids-based swarm control with tactical extensions

    Classical Boids rules:
    1. Separation: Avoid crowding neighbors
    2. Alignment: Steer towards average heading of neighbors
    3. Cohesion: Steer towards average position of neighbors

    Tactical extensions:
    4. Objective seeking: Move towards objective (attack/defend)
    5. Threat avoidance: Evade enemy drones
    6. Formation keeping: Maintain defensive/offensive formation
    """

    def __init__(self, params: Dict = None):
        default_params = {
            # Boids parameters
            'separation_radius': 5.0,
            'alignment_radius': 10.0,
            'cohesion_radius': 15.0,
            'separation_weight': 2.0,
            'alignment_weight': 1.0,
            'cohesion_weight': 1.0,

            # Tactical parameters
            'objective_weight': 1.5,
            'threat_avoidance_weight': 2.5,
            'threat_detection_radius': 20.0,

            # Speed limits
            'max_speed': 12.0,
            'cruise_speed': 8.0,

            # Mission-specific
            'defense_radius': 25.0,  # Orbit radius when defending
            'attack_approach_distance': 15.0
        }

        if params:
            default_params.update(params)

        super().__init__(default_params)

    def get_name(self) -> str:
        return "Boids"

    def compute_actions(self, swarm, environment_state: Dict, dt: float) -> np.ndarray:
        """Compute Boids-based velocity commands"""
        num_drones = len(swarm.drones)
        actions = np.zeros((num_drones, 3))

        # Get active drones
        active_indices = [i for i, d in enumerate(swarm.drones) if d.state.active]

        if not active_indices:
            return actions

        # Extract positions and velocities
        positions = np.array([swarm.drones[i].state.position for i in active_indices])
        velocities = np.array([swarm.drones[i].state.velocity for i in active_indices])

        # Compute boids components for each active drone
        for idx, drone_idx in enumerate(active_indices):
            drone = swarm.drones[drone_idx]

            # Initialize components
            separation = np.zeros(3)
            alignment = np.zeros(3)
            cohesion = np.zeros(3)
            objective_seeking = np.zeros(3)
            threat_avoidance = np.zeros(3)

            # Compute boids rules
            separation = self._compute_separation(idx, positions, active_indices)
            alignment = self._compute_alignment(idx, positions, velocities, active_indices)
            cohesion = self._compute_cohesion(idx, positions, active_indices)

            # Compute tactical components
            if swarm.objective is not None:
                objective_seeking = self._compute_objective_seeking(
                    drone, swarm.objective, swarm.mission_type
                )

            # Threat avoidance from enemies
            if 'enemies' in environment_state:
                threat_avoidance = self._compute_threat_avoidance(
                    drone, environment_state['enemies']
                )

            # Weighted sum of all components
            desired_velocity = (
                self.params['separation_weight'] * separation +
                self.params['alignment_weight'] * alignment +
                self.params['cohesion_weight'] * cohesion +
                self.params['objective_weight'] * objective_seeking +
                self.params['threat_avoidance_weight'] * threat_avoidance
            )

            # Clamp to max speed
            actions[drone_idx] = clamp_velocity(desired_velocity, self.params['max_speed'])

        self.total_calls += 1
        return actions

    def _compute_separation(
        self,
        drone_idx: int,
        positions: np.ndarray,
        active_indices: list
    ) -> np.ndarray:
        """Compute separation force (avoid crowding)"""
        separation = np.zeros(3)
        my_pos = positions[drone_idx]
        count = 0

        for other_idx in range(len(positions)):
            if other_idx == drone_idx:
                continue

            diff = my_pos - positions[other_idx]
            distance = np.linalg.norm(diff)

            if 0 < distance < self.params['separation_radius']:
                # Repulsion inversely proportional to distance
                separation += normalize_vector(diff) / (distance + 0.1)
                count += 1

        if count > 0:
            separation = separation / count * self.params['cruise_speed']

        return separation

    def _compute_alignment(
        self,
        drone_idx: int,
        positions: np.ndarray,
        velocities: np.ndarray,
        active_indices: list
    ) -> np.ndarray:
        """Compute alignment force (match velocity with neighbors)"""
        alignment = np.zeros(3)
        my_pos = positions[drone_idx]
        count = 0

        for other_idx in range(len(positions)):
            if other_idx == drone_idx:
                continue

            distance = np.linalg.norm(my_pos - positions[other_idx])

            if distance < self.params['alignment_radius']:
                alignment += velocities[other_idx]
                count += 1

        if count > 0:
            alignment = alignment / count

        return alignment

    def _compute_cohesion(
        self,
        drone_idx: int,
        positions: np.ndarray,
        active_indices: list
    ) -> np.ndarray:
        """Compute cohesion force (move towards center of mass)"""
        cohesion = np.zeros(3)
        my_pos = positions[drone_idx]
        count = 0
        center_of_mass = np.zeros(3)

        for other_idx in range(len(positions)):
            if other_idx == drone_idx:
                continue

            distance = np.linalg.norm(my_pos - positions[other_idx])

            if distance < self.params['cohesion_radius']:
                center_of_mass += positions[other_idx]
                count += 1

        if count > 0:
            center_of_mass = center_of_mass / count
            desired_direction = center_of_mass - my_pos
            cohesion = normalize_vector(desired_direction) * self.params['cruise_speed']

        return cohesion

    def _compute_objective_seeking(self, drone, objective, mission_type: str) -> np.ndarray:
        """Compute velocity towards mission objective"""
        seeking = np.zeros(3)

        if mission_type == "attack":
            # Attack: move directly towards objective
            to_objective = objective.position - drone.state.position
            distance = np.linalg.norm(to_objective)

            if distance > self.params['attack_approach_distance']:
                seeking = normalize_vector(to_objective) * self.params['max_speed']
            else:
                # Close to target, reduce speed for precision
                seeking = normalize_vector(to_objective) * (self.params['cruise_speed'] * 0.5)

        elif mission_type == "defend":
            # Defend: orbit around objective
            to_objective = objective.position - drone.state.position
            distance = np.linalg.norm(to_objective)

            defense_radius = self.params['defense_radius']

            if distance > defense_radius * 1.2:
                # Too far, move closer
                seeking = normalize_vector(to_objective) * self.params['cruise_speed']
            elif distance < defense_radius * 0.8:
                # Too close, move away
                seeking = -normalize_vector(to_objective) * self.params['cruise_speed'] * 0.5
            else:
                # At good distance, orbit
                # Tangent vector for circular motion
                if np.linalg.norm(to_objective[:2]) > 0.1:
                    tangent = np.array([-to_objective[1], to_objective[0], 0])
                    seeking = normalize_vector(tangent) * self.params['cruise_speed']

        return seeking

    def _compute_threat_avoidance(self, drone, enemies: list) -> np.ndarray:
        """Compute avoidance vector from nearby threats"""
        avoidance = np.zeros(3)
        threat_radius = self.params['threat_detection_radius']

        for enemy in enemies:
            diff = drone.state.position - enemy.state.position
            distance = np.linalg.norm(diff)

            if 0 < distance < threat_radius:
                # Stronger avoidance for closer threats
                strength = (1.0 - distance / threat_radius) ** 2
                avoidance += normalize_vector(diff) * strength * self.params['max_speed']

        return avoidance
