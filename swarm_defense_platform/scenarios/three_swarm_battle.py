"""
Three-Swarm Battle Scenario

Scenario:
- Blue Swarm (4 drones): Defends Ground Asset 1
- Red Swarm (4 drones): Attacks Ground Asset 1 (fights Blue)
- Grey Swarm (4 drones): Attacks Ground Asset 2

This scenario tests:
- Air-to-air combat (Blue vs Red)
- Defensive tactics (Blue protecting asset)
- Multi-objective attacks (Red and Grey)
- Swarm coordination under combat stress
"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.environment import BattleEnvironment
from core.swarm import Swarm
from core.ground_asset import GroundAsset, GroundAssetParams
from core.drone import DroneParams


class ThreeSwarmBattleScenario:
    """
    Three-Swarm Battle Scenario Setup

    Configurable scenario with different algorithm combinations
    """

    def __init__(
        self,
        blue_algorithm,
        red_algorithm,
        grey_algorithm,
        random_seed: int = 42
    ):
        """
        Initialize scenario

        Args:
            blue_algorithm: Algorithm for blue (defender) swarm
            red_algorithm: Algorithm for red (attacker 1) swarm
            grey_algorithm: Algorithm for grey (attacker 2) swarm
            random_seed: Random seed for reproducibility
        """
        self.blue_algorithm = blue_algorithm
        self.red_algorithm = red_algorithm
        self.grey_algorithm = grey_algorithm

        np.random.seed(random_seed)

        # Create environment
        self.env = BattleEnvironment(
            bounds=(200.0, 200.0, 80.0),
            dt=0.05,
            combat_damage_rate=0.12
        )

        # Setup scenario
        self._create_ground_assets()
        self._create_swarms()

    def _create_ground_assets(self):
        """Create ground assets to defend/attack"""
        # Ground Asset 1 - Defended by Blue, Attacked by Red
        asset1_params = GroundAssetParams(
            max_health=100.0,
            detection_radius=80.0,
            defense_radius=30.0,
            critical_radius=12.0,
            mobile=False
        )

        self.asset1 = GroundAsset(
            asset_id=1,
            position=np.array([50.0, 50.0, 0.0]),
            name="Primary Base",
            params=asset1_params
        )

        # Ground Asset 2 - Attacked by Grey
        asset2_params = GroundAssetParams(
            max_health=80.0,
            detection_radius=60.0,
            defense_radius=25.0,
            critical_radius=10.0,
            mobile=False
        )

        self.asset2 = GroundAsset(
            asset_id=2,
            position=np.array([150.0, 150.0, 0.0]),
            name="Secondary Outpost",
            params=asset2_params
        )

        self.env.add_ground_asset(self.asset1)
        self.env.add_ground_asset(self.asset2)

    def _create_swarms(self):
        """Create three swarms with their initial positions"""
        # Drone parameters (same for all)
        drone_params = DroneParams(
            mass=1.5,
            max_thrust=25.0,
            max_velocity=15.0,
            max_acceleration=10.0,
            collision_radius=0.5,
            detection_range=50.0,
            engagement_range=10.0
        )

        # BLUE SWARM - Defenders
        # Start near Asset 1 in defensive positions
        blue_positions = self._generate_defensive_positions(
            center=self.asset1.position,
            radius=25.0,
            num_drones=4,
            altitude=12.0
        )

        self.blue_swarm = Swarm(
            swarm_id=1,
            team="blue",
            num_drones=4,
            initial_positions=blue_positions,
            drone_params=drone_params,
            algorithm=self.blue_algorithm
        )

        self.blue_swarm.set_objective(self.asset1, "defend")

        if hasattr(self.blue_algorithm, 'initialize'):
            self.blue_algorithm.initialize(self.blue_swarm)

        # RED SWARM - Attackers (targeting Asset 1)
        # Start from opposite side, approaching Asset 1
        red_positions = self._generate_attack_positions(
            target=self.asset1.position,
            distance=60.0,
            num_drones=4,
            altitude=15.0,
            spread=10.0
        )

        self.red_swarm = Swarm(
            swarm_id=2,
            team="red",
            num_drones=4,
            initial_positions=red_positions,
            drone_params=drone_params,
            algorithm=self.red_algorithm
        )

        self.red_swarm.set_objective(self.asset1, "attack")

        if hasattr(self.red_algorithm, 'initialize'):
            self.red_algorithm.initialize(self.red_swarm)

        # GREY SWARM - Attackers (targeting Asset 2)
        # Start from different direction, approaching Asset 2
        grey_positions = self._generate_attack_positions(
            target=self.asset2.position,
            distance=50.0,
            num_drones=4,
            altitude=18.0,
            spread=12.0
        )

        self.grey_swarm = Swarm(
            swarm_id=3,
            team="grey",
            num_drones=4,
            initial_positions=grey_positions,
            drone_params=drone_params,
            algorithm=self.grey_algorithm
        )

        self.grey_swarm.set_objective(self.asset2, "attack")

        if hasattr(self.grey_algorithm, 'initialize'):
            self.grey_algorithm.initialize(self.grey_swarm)

        # Add swarms to environment
        self.env.add_swarm(self.blue_swarm)
        self.env.add_swarm(self.red_swarm)
        self.env.add_swarm(self.grey_swarm)

    def _generate_defensive_positions(
        self,
        center: np.ndarray,
        radius: float,
        num_drones: int,
        altitude: float
    ) -> np.ndarray:
        """Generate positions in defensive circle around center"""
        positions = np.zeros((num_drones, 3))
        angles = np.linspace(0, 2 * np.pi, num_drones, endpoint=False)

        for i in range(num_drones):
            positions[i, 0] = center[0] + radius * np.cos(angles[i])
            positions[i, 1] = center[1] + radius * np.sin(angles[i])
            positions[i, 2] = altitude

        return positions

    def _generate_attack_positions(
        self,
        target: np.ndarray,
        distance: float,
        num_drones: int,
        altitude: float,
        spread: float
    ) -> np.ndarray:
        """Generate attack formation positions approaching target"""
        positions = np.zeros((num_drones, 3))

        # Random approach angle
        approach_angle = np.random.uniform(0, 2 * np.pi)

        # Base position at distance from target
        base_x = target[0] + distance * np.cos(approach_angle)
        base_y = target[1] + distance * np.sin(approach_angle)

        # Spread drones around base position
        for i in range(num_drones):
            offset_x = np.random.uniform(-spread, spread)
            offset_y = np.random.uniform(-spread, spread)

            positions[i, 0] = base_x + offset_x
            positions[i, 1] = base_y + offset_y
            positions[i, 2] = altitude + np.random.uniform(-3, 3)

        return positions

    def run(self, max_steps: int = 10000, verbose: bool = True) -> dict:
        """
        Run the scenario simulation

        Args:
            max_steps: Maximum simulation steps
            verbose: Print progress

        Returns:
            Dictionary with simulation results and metrics
        """
        if verbose:
            print("=" * 60)
            print("THREE-SWARM BATTLE SCENARIO")
            print("=" * 60)
            print(f"Blue (Defender): {self.blue_algorithm.get_name()}")
            print(f"Red (Attacker 1): {self.red_algorithm.get_name()}")
            print(f"Grey (Attacker 2): {self.grey_algorithm.get_name()}")
            print("=" * 60)

        step = 0
        history = {
            'blue_active': [],
            'red_active': [],
            'grey_active': [],
            'asset1_health': [],
            'asset2_health': [],
            'time': []
        }

        while self.env.running and step < max_steps:
            # Run simulation step
            self.env.step()

            # Record history
            history['blue_active'].append(len(self.blue_swarm.get_active_drones()))
            history['red_active'].append(len(self.red_swarm.get_active_drones()))
            history['grey_active'].append(len(self.grey_swarm.get_active_drones()))
            history['asset1_health'].append(self.asset1.health)
            history['asset2_health'].append(self.asset2.health)
            history['time'].append(self.env.time)

            # Print progress
            if verbose and step % 200 == 0:
                print(f"\n[t={self.env.time:.1f}s]")
                print(f"  Blue: {len(self.blue_swarm.get_active_drones())}/4 drones")
                print(f"  Red:  {len(self.red_swarm.get_active_drones())}/4 drones")
                print(f"  Grey: {len(self.grey_swarm.get_active_drones())}/4 drones")
                print(f"  Asset 1: {self.asset1.health:.1f}/100.0 HP")
                print(f"  Asset 2: {self.asset2.health:.1f}/80.0 HP")

            step += 1

        # Get final metrics
        final_metrics = self.env.get_metrics()

        if verbose:
            print("\n" + "=" * 60)
            print("SIMULATION COMPLETED")
            print("=" * 60)
            self._print_results(final_metrics)

        return {
            'final_metrics': final_metrics,
            'history': history,
            'total_steps': step,
            'total_time': self.env.time
        }

    def _print_results(self, metrics: dict):
        """Print detailed results"""
        print("\nFINAL STATUS:")
        print("-" * 60)

        # Swarm results
        for team in ['blue', 'red', 'grey']:
            if team in metrics['swarms']:
                swarm_data = metrics['swarms'][team]
                print(f"\n{team.upper()} SWARM:")
                print(f"  Survivors: {swarm_data['active_drones']}/{swarm_data['total_drones']}")
                print(f"  Avg Health: {swarm_data['average_health']:.2%}")
                print(f"  Damage Dealt: {swarm_data['total_damage_dealt']:.2f}")
                print(f"  Energy Used: {swarm_data['total_energy']:.2f}")

        # Ground asset results
        print("\nGROUND ASSETS:")
        for asset_name, asset_data in metrics['ground_assets'].items():
            status = "✓ ALIVE" if asset_data['active'] else "✗ DESTROYED"
            print(f"\n  {asset_name}: {status}")
            print(f"    Health: {asset_data['health']:.1f}/{asset_data['health_percent']:.1f}%")
            print(f"    Critical Breaches: {asset_data['critical_breaches']}")
            print(f"    Time Under Threat: {asset_data['time_under_threat']:.1f}s")

        # Combat statistics
        print("\nCOMBAT STATISTICS:")
        print(f"  Total Collisions: {metrics['total_collisions']}")
        print(f"  Total Engagements: {metrics['total_engagements']}")

    def get_results_summary(self) -> dict:
        """Get compact results summary"""
        metrics = self.env.get_metrics()

        return {
            'blue_survivors': metrics['swarms']['blue']['active_drones'],
            'red_survivors': metrics['swarms']['red']['active_drones'],
            'grey_survivors': metrics['swarms']['grey']['active_drones'],
            'asset1_survived': self.asset1.active,
            'asset2_survived': self.asset2.active,
            'asset1_health_percent': (self.asset1.health / 100.0) * 100,
            'asset2_health_percent': (self.asset2.health / 80.0) * 100,
            'blue_damage_dealt': metrics['swarms']['blue']['total_damage_dealt'],
            'red_damage_dealt': metrics['swarms']['red']['total_damage_dealt'],
            'grey_damage_dealt': metrics['swarms']['grey']['total_damage_dealt'],
            'simulation_time': self.env.time
        }
