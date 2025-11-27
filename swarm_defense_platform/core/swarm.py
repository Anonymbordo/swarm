"""
Swarm Management
Manages a collection of drones operating as a coordinated swarm
"""

import numpy as np
from typing import List, Optional, Dict, Any
from .drone import Drone, DroneParams


class Swarm:
    """
    Swarm Manager

    Manages multiple drones and their collective behavior:
    - Centralized state management
    - Inter-drone communication simulation
    - Collective metrics
    - Formation management
    """

    def __init__(
        self,
        swarm_id: int,
        team: str,
        num_drones: int,
        initial_positions: np.ndarray,
        drone_params: Optional[DroneParams] = None,
        algorithm=None
    ):
        """
        Initialize swarm

        Args:
            swarm_id: Unique swarm identifier
            team: Team name ("blue", "red", "grey")
            num_drones: Number of drones in swarm
            initial_positions: Array of shape (num_drones, 3)
            drone_params: Physical parameters for drones
            algorithm: Swarm control algorithm
        """
        self.id = swarm_id
        self.team = team
        self.num_drones = num_drones
        self.algorithm = algorithm

        # Create drones
        self.drones: List[Drone] = []
        for i in range(num_drones):
            drone = Drone(
                drone_id=i,
                initial_position=initial_positions[i],
                team=team,
                params=drone_params
            )
            self.drones.append(drone)

        # Mission parameters
        self.objective = None  # Target to attack or defend
        self.mission_type = "idle"  # "attack", "defend", "patrol"

        # Performance tracking
        self.casualties = 0
        self.total_damage_dealt = 0.0
        self.total_energy_consumed = 0.0

        # Communication network (simplified - all drones can communicate)
        self.communication_enabled = True

    def set_algorithm(self, algorithm):
        """Set the control algorithm for this swarm"""
        self.algorithm = algorithm
        if hasattr(algorithm, 'initialize'):
            algorithm.initialize(self)

    def set_objective(self, objective: Any, mission_type: str):
        """Set swarm mission objective"""
        self.objective = objective
        self.mission_type = mission_type

    def update(self, dt: float, environment_state: Dict = None):
        """
        Update all drones in the swarm

        Args:
            dt: Time step
            environment_state: Information about environment (other swarms, obstacles, etc.)
        """
        if self.algorithm is None:
            # No algorithm, drones hover
            for drone in self.drones:
                if drone.state.active:
                    drone.set_desired_velocity(np.zeros(3))
                    drone.update(dt)
            return

        # Get actions from algorithm
        try:
            actions = self.algorithm.compute_actions(
                swarm=self,
                environment_state=environment_state,
                dt=dt
            )

            # Apply actions to drones
            for i, drone in enumerate(self.drones):
                if drone.state.active and i < len(actions):
                    drone.set_desired_velocity(actions[i])
                drone.update(dt)

        except Exception as e:
            print(f"Error in swarm {self.id} algorithm: {e}")
            # Fallback: hover
            for drone in self.drones:
                if drone.state.active:
                    drone.set_desired_velocity(np.zeros(3))
                drone.update(dt)

        # Update metrics
        self._update_metrics()

    def _update_metrics(self):
        """Update swarm-level metrics"""
        self.casualties = sum(1 for d in self.drones if not d.state.active)
        self.total_energy_consumed = sum(d.energy_consumed for d in self.drones)

    def get_active_drones(self) -> List[Drone]:
        """Get list of active (not destroyed) drones"""
        return [d for d in self.drones if d.state.active]

    def get_center_of_mass(self) -> np.ndarray:
        """Calculate center of mass of active drones"""
        active = self.get_active_drones()
        if not active:
            return np.zeros(3)

        positions = np.array([d.state.position for d in active])
        return np.mean(positions, axis=0)

    def get_average_velocity(self) -> np.ndarray:
        """Calculate average velocity of active drones"""
        active = self.get_active_drones()
        if not active:
            return np.zeros(3)

        velocities = np.array([d.state.velocity for d in active])
        return np.mean(velocities, axis=0)

    def get_formation_spread(self) -> float:
        """Calculate spatial spread of formation (standard deviation of positions)"""
        active = self.get_active_drones()
        if len(active) < 2:
            return 0.0

        positions = np.array([d.state.position for d in active])
        center = np.mean(positions, axis=0)
        distances = np.linalg.norm(positions - center, axis=1)
        return np.std(distances)

    def get_swarm_health(self) -> float:
        """Get average health of swarm (0.0 to 1.0)"""
        if not self.drones:
            return 0.0
        return np.mean([d.state.health for d in self.drones])

    def get_combat_effectiveness(self) -> float:
        """
        Calculate combat effectiveness (0.0 to 1.0)

        Based on:
        - Number of active drones
        - Average health
        - Formation cohesion
        """
        if not self.drones:
            return 0.0

        active_ratio = len(self.get_active_drones()) / len(self.drones)
        avg_health = self.get_swarm_health()
        formation_quality = 1.0 / (1.0 + self.get_formation_spread() / 10.0)

        effectiveness = 0.5 * active_ratio + 0.3 * avg_health + 0.2 * formation_quality
        return effectiveness

    def get_positions_array(self) -> np.ndarray:
        """Get array of all drone positions (including inactive)"""
        return np.array([d.state.position for d in self.drones])

    def get_velocities_array(self) -> np.ndarray:
        """Get array of all drone velocities"""
        return np.array([d.state.velocity for d in self.drones])

    def get_state_matrix(self) -> np.ndarray:
        """Get state matrix for all drones (N x state_dim)"""
        return np.array([d.get_state_vector() for d in self.drones])

    def detect_collisions_internal(self) -> List[tuple]:
        """Detect collisions between drones in this swarm"""
        collisions = []
        active = self.get_active_drones()

        for i, drone_i in enumerate(active):
            for j, drone_j in enumerate(active[i + 1:], start=i + 1):
                if drone_i.check_collision(drone_j):
                    collisions.append((drone_i, drone_j))

        return collisions

    def check_engagement_with_swarm(self, other_swarm: 'Swarm') -> List[tuple]:
        """
        Check which drones from this swarm can engage with other swarm

        Returns:
            List of (our_drone, their_drone) pairs in engagement range
        """
        engagements = []

        for our_drone in self.get_active_drones():
            for their_drone in other_swarm.get_active_drones():
                if our_drone.in_engagement_range(their_drone):
                    engagements.append((our_drone, their_drone))

        return engagements

    def apply_combat_damage(self, engagements: List[tuple], dt: float, damage_rate: float = 0.1):
        """
        Apply combat damage to drones in engagement

        Args:
            engagements: List of (attacker, target) drone pairs
            dt: Time step
            damage_rate: Damage per second during engagement
        """
        for attacker, target in engagements:
            if attacker.state.active and target.state.active:
                damage = damage_rate * dt
                target.take_damage(damage)

                # Track damage dealt
                if target.team != attacker.team:
                    self.total_damage_dealt += damage

    def get_status_summary(self) -> dict:
        """Get comprehensive swarm status"""
        return {
            'id': self.id,
            'team': self.team,
            'total_drones': self.num_drones,
            'active_drones': len(self.get_active_drones()),
            'casualties': self.casualties,
            'average_health': self.get_swarm_health(),
            'combat_effectiveness': self.get_combat_effectiveness(),
            'center_of_mass': self.get_center_of_mass(),
            'formation_spread': self.get_formation_spread(),
            'total_energy': self.total_energy_consumed,
            'total_damage_dealt': self.total_damage_dealt,
            'mission_type': self.mission_type
        }

    def __repr__(self):
        return (f"Swarm(id={self.id}, team={self.team}, "
                f"active={len(self.get_active_drones())}/{self.num_drones}, "
                f"health={self.get_swarm_health():.2f})")
