"""
Simulation Environment
Main environment managing all entities and physics simulation
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from .swarm import Swarm
from .drone import Drone
from .ground_asset import GroundAsset


class BattleEnvironment:
    """
    Multi-Swarm Battle Environment

    Manages:
    - Multiple swarms (blue, red, grey, etc.)
    - Ground assets
    - Combat mechanics
    - Collision detection
    - Time management
    - Environment state
    """

    def __init__(
        self,
        bounds: Tuple[float, float, float] = (200.0, 200.0, 100.0),
        dt: float = 0.05,
        combat_damage_rate: float = 0.15
    ):
        """
        Initialize battle environment

        Args:
            bounds: (x_max, y_max, z_max) environment boundaries
            dt: Simulation time step in seconds
            combat_damage_rate: Damage per second during drone combat
        """
        self.bounds = np.array(bounds)
        self.dt = dt
        self.combat_damage_rate = combat_damage_rate

        # Entities
        self.swarms: Dict[str, Swarm] = {}  # team_name -> Swarm
        self.ground_assets: List[GroundAsset] = []

        # Simulation state
        self.time = 0.0
        self.step_count = 0
        self.running = True

        # Event log
        self.events = []

        # Performance metrics
        self.collision_count = 0
        self.total_engagements = 0

    def add_swarm(self, swarm: Swarm):
        """Add a swarm to the environment"""
        self.swarms[swarm.team] = swarm
        self.log_event(f"Swarm {swarm.team} added with {swarm.num_drones} drones")

    def add_ground_asset(self, asset: GroundAsset):
        """Add a ground asset to the environment"""
        self.ground_assets.append(asset)
        self.log_event(f"Ground asset '{asset.name}' added at {asset.position}")

    def log_event(self, message: str):
        """Log an event with timestamp"""
        self.events.append({
            'time': self.time,
            'step': self.step_count,
            'message': message
        })

    def get_all_drones(self) -> List[Drone]:
        """Get all drones from all swarms"""
        all_drones = []
        for swarm in self.swarms.values():
            all_drones.extend(swarm.drones)
        return all_drones

    def get_drones_by_team(self, team: str) -> List[Drone]:
        """Get all drones from a specific team"""
        if team in self.swarms:
            return self.swarms[team].drones
        return []

    def get_environment_state(self, for_team: str = None) -> Dict:
        """
        Get complete environment state

        Args:
            for_team: If specified, return state from this team's perspective

        Returns:
            Dictionary with environment information
        """
        state = {
            'time': self.time,
            'dt': self.dt,
            'bounds': self.bounds.copy(),
            'swarms': {},
            'ground_assets': [],
            'all_drones': []
        }

        # Swarm information
        for team, swarm in self.swarms.items():
            state['swarms'][team] = {
                'team': team,
                'drones': swarm.drones,
                'active_count': len(swarm.get_active_drones()),
                'center_of_mass': swarm.get_center_of_mass(),
                'objective': swarm.objective
            }

        # Ground assets
        for asset in self.ground_assets:
            state['ground_assets'].append({
                'id': asset.id,
                'position': asset.position.copy(),
                'health': asset.health,
                'active': asset.active
            })

        # All active drones
        state['all_drones'] = self.get_all_drones()

        # Team-specific state (enemies, allies)
        if for_team:
            state['allies'] = []
            state['enemies'] = []

            for drone in self.get_all_drones():
                if drone.state.active:
                    if drone.team == for_team:
                        state['allies'].append(drone)
                    else:
                        state['enemies'].append(drone)

        return state

    def step(self) -> bool:
        """
        Execute one simulation step

        Returns:
            True if simulation should continue, False if terminated
        """
        # Update all swarms
        for team, swarm in self.swarms.items():
            env_state = self.get_environment_state(for_team=team)
            swarm.update(self.dt, env_state)

        # Update ground assets
        for asset in self.ground_assets:
            # Detect threats
            all_drones = self.get_all_drones()
            asset.detect_threats(all_drones)

            # Check breaches
            asset.check_breach(all_drones)

            asset.update(self.dt)

        # Handle combat between swarms
        self._process_combat()

        # Handle collisions
        self._process_collisions()

        # Apply ground asset damage from close enemies
        self._process_ground_asset_attacks()

        # Check boundary violations
        self._enforce_boundaries()

        # Update time
        self.time += self.dt
        self.step_count += 1

        # Check termination conditions
        if not self._check_continuation():
            self.running = False
            return False

        return True

    def _process_combat(self):
        """Process air-to-air combat between swarms"""
        swarm_list = list(self.swarms.values())

        # Check all swarm pairs for engagements
        for i, swarm_a in enumerate(swarm_list):
            for swarm_b in swarm_list[i + 1:]:
                # Only fight if different teams
                if swarm_a.team != swarm_b.team:
                    engagements = swarm_a.check_engagement_with_swarm(swarm_b)

                    if engagements:
                        self.total_engagements += len(engagements)

                        # Apply mutual damage
                        for drone_a, drone_b in engagements:
                            # Both drones damage each other
                            damage = self.combat_damage_rate * self.dt

                            drone_a.take_damage(damage)
                            drone_b.take_damage(damage)

                            swarm_a.total_damage_dealt += damage
                            swarm_b.total_damage_dealt += damage

    def _process_collisions(self):
        """Detect and handle all collisions"""
        all_drones = self.get_all_drones()

        # Check all drone pairs
        for i, drone_i in enumerate(all_drones):
            if not drone_i.state.active:
                continue

            for drone_j in all_drones[i + 1:]:
                if not drone_j.state.active:
                    continue

                if drone_i.check_collision(drone_j):
                    # Collision! Apply damage
                    collision_damage = 0.3  # 30% damage on collision
                    drone_i.take_damage(collision_damage)
                    drone_j.take_damage(collision_damage)

                    self.collision_count += 1
                    self.log_event(
                        f"Collision: {drone_i.team} drone {drone_i.id} "
                        f"<-> {drone_j.team} drone {drone_j.id}"
                    )

    def _process_ground_asset_attacks(self):
        """Process attacks on ground assets by nearby enemy drones"""
        for asset in self.ground_assets:
            if not asset.active:
                continue

            # Check all drones
            for drone in self.get_all_drones():
                if not drone.state.active:
                    continue

                distance = np.linalg.norm(drone.state.position - asset.position)

                # If drone is very close, it damages the asset
                if distance < asset.params.critical_radius:
                    # Damage rate increases as drone gets closer
                    damage = (0.2 * self.dt) * (1.0 - distance / asset.params.critical_radius)
                    asset.take_damage(damage, source=f"{drone.team}_drone_{drone.id}")

    def _enforce_boundaries(self):
        """Keep drones within environment boundaries"""
        for drone in self.get_all_drones():
            if not drone.state.active:
                continue

            # Check each dimension
            for i in range(3):
                if drone.state.position[i] < 0:
                    drone.state.position[i] = 0
                    drone.state.velocity[i] = max(0, drone.state.velocity[i])
                elif drone.state.position[i] > self.bounds[i]:
                    drone.state.position[i] = self.bounds[i]
                    drone.state.velocity[i] = min(0, drone.state.velocity[i])

    def _check_continuation(self) -> bool:
        """Check if simulation should continue"""
        # Stop if all ground assets destroyed
        if all(not asset.active for asset in self.ground_assets):
            self.log_event("All ground assets destroyed - simulation terminated")
            return False

        # Stop if all swarms destroyed
        active_swarms = sum(1 for s in self.swarms.values() if len(s.get_active_drones()) > 0)
        if active_swarms == 0:
            self.log_event("All swarms destroyed - simulation terminated")
            return False

        # Stop after maximum time (safety)
        if self.time > 300.0:  # 5 minutes max
            self.log_event("Maximum simulation time reached")
            return False

        return True

    def get_metrics(self) -> Dict:
        """Get comprehensive environment metrics"""
        metrics = {
            'time': self.time,
            'steps': self.step_count,
            'total_collisions': self.collision_count,
            'total_engagements': self.total_engagements,
            'swarms': {},
            'ground_assets': {}
        }

        # Swarm metrics
        for team, swarm in self.swarms.items():
            metrics['swarms'][team] = swarm.get_status_summary()

        # Ground asset metrics
        for asset in self.ground_assets:
            metrics['ground_assets'][asset.name] = asset.get_status()

        return metrics

    def reset(self):
        """Reset environment to initial state"""
        self.time = 0.0
        self.step_count = 0
        self.running = True
        self.events = []
        self.collision_count = 0
        self.total_engagements = 0

        # Note: This doesn't reset swarms/assets - they need to be recreated

    def __repr__(self):
        return (f"BattleEnvironment(time={self.time:.2f}s, "
                f"swarms={len(self.swarms)}, "
                f"assets={len(self.ground_assets)})")
