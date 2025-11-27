#!/usr/bin/env python3
"""
Advanced Simulation Runner
Runs simulations from configuration files with full control
"""

import sys
import os
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Any
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config_loader import ConfigLoader
from core.environment import BattleEnvironment
from core.swarm import Swarm
from core.ground_asset import GroundAsset, GroundAssetParams
from core.drone import DroneParams

from algorithms.boids import BoidsAlgorithm
from algorithms.potential_field import PotentialFieldAlgorithm
from algorithms.formation import FormationControlAlgorithm
from algorithms.simple_rl import SimpleRLAlgorithm

from metrics.evaluator import PerformanceEvaluator
from metrics.visualizer import BattleVisualizer


# Algorithm registry
ALGORITHM_REGISTRY = {
    'boids': BoidsAlgorithm,
    'potential_field': PotentialFieldAlgorithm,
    'formation': FormationControlAlgorithm,
    'simple_rl': SimpleRLAlgorithm
}


class SimulationRunner:
    """
    Advanced simulation runner with configuration support

    Features:
    - Load from YAML config
    - Multiple run support
    - Automatic evaluation
    - Flexible output management
    """

    def __init__(self, config: ConfigLoader):
        """
        Initialize runner with configuration

        Args:
            config: ConfigLoader instance
        """
        self.config = config
        self.results = []
        self.evaluator = PerformanceEvaluator()

        # Get configs
        self.sim_config = config.get_simulation_config()
        self.env_config = config.get_environment_config()
        self.output_config = config.get_output_config()
        self.logging_config = config.get_logging_config()

        # Setup output directory
        self.output_dir = self.output_config.get('base_directory', 'results')
        os.makedirs(self.output_dir, exist_ok=True)

    def create_algorithm(self, name: str, params: Dict = None) -> Any:
        """
        Create algorithm instance

        Args:
            name: Algorithm name
            params: Algorithm parameters

        Returns:
            Algorithm instance
        """
        if name not in ALGORITHM_REGISTRY:
            raise ValueError(f"Unknown algorithm: {name}")

        if params:
            return ALGORITHM_REGISTRY[name](params)
        else:
            return ALGORITHM_REGISTRY[name]()

    def create_environment(self) -> BattleEnvironment:
        """Create simulation environment from config"""
        bounds_config = self.env_config.get('bounds', {})
        bounds = (
            bounds_config.get('x_max', 200.0),
            bounds_config.get('y_max', 200.0),
            bounds_config.get('z_max', 80.0)
        )

        dt = self.sim_config.get('dt', 0.05)
        combat_damage_rate = self.env_config.get('combat_damage_rate', 0.12)

        env = BattleEnvironment(
            bounds=bounds,
            dt=dt,
            combat_damage_rate=combat_damage_rate
        )

        return env

    def create_ground_assets(self, env: BattleEnvironment) -> Dict[str, GroundAsset]:
        """Create ground assets from config"""
        assets_config = self.config.get_ground_assets_config()
        assets = {}

        for asset_id, (name, asset_cfg) in enumerate(assets_config.items(), start=1):
            params = GroundAssetParams(
                max_health=asset_cfg.get('max_health', 100.0),
                detection_radius=asset_cfg.get('detection_radius', 80.0),
                defense_radius=asset_cfg.get('defense_radius', 30.0),
                critical_radius=asset_cfg.get('critical_radius', 12.0),
                mobile=asset_cfg.get('mobile', False)
            )

            asset = GroundAsset(
                asset_id=asset_id,
                position=np.array(asset_cfg.get('position', [50.0, 50.0, 0.0])),
                name=asset_cfg.get('name', f'Asset_{asset_id}'),
                params=params
            )

            env.add_ground_asset(asset)
            assets[name] = asset

        return assets

    def create_swarm(
        self,
        swarm_id: int,
        team: str,
        env: BattleEnvironment,
        assets: Dict[str, GroundAsset]
    ) -> Swarm:
        """
        Create swarm from configuration

        Args:
            swarm_id: Swarm ID
            team: Team name
            env: Environment
            assets: Ground assets dict

        Returns:
            Swarm instance
        """
        swarm_config = self.config.get_swarm_config(team)
        if not swarm_config:
            raise ValueError(f"No configuration for team: {team}")

        # Drone parameters
        drone_params_cfg = self.config.get_drone_params()
        drone_params = DroneParams(**drone_params_cfg) if drone_params_cfg else DroneParams()

        # Number of drones
        num_drones = swarm_config.get('num_drones', 4)

        # Initial positions
        initial_positions = self._generate_initial_positions(
            swarm_config.get('initial_formation', {}),
            num_drones
        )

        # Algorithm
        algo_name = swarm_config.get('algorithm', 'boids')
        algo_params = swarm_config.get('algorithm_params', {})
        algorithm = self.create_algorithm(algo_name, algo_params)

        # Create swarm
        swarm = Swarm(
            swarm_id=swarm_id,
            team=team,
            num_drones=num_drones,
            initial_positions=initial_positions,
            drone_params=drone_params,
            algorithm=algorithm
        )

        # Set mission
        mission_type = swarm_config.get('mission_type', 'patrol')
        objective_name = swarm_config.get('objective')

        if objective_name and objective_name in assets:
            swarm.set_objective(assets[objective_name], mission_type)

        # Initialize algorithm
        if hasattr(algorithm, 'initialize'):
            algorithm.initialize(swarm)

        env.add_swarm(swarm)

        return swarm

    def _generate_initial_positions(
        self,
        formation_config: Dict,
        num_drones: int
    ) -> np.ndarray:
        """Generate initial positions from formation config"""
        formation_type = formation_config.get('type', 'random')
        positions = np.zeros((num_drones, 3))

        if formation_type == 'defensive_circle':
            center = np.array(formation_config.get('center', [50.0, 50.0, 12.0]))
            radius = formation_config.get('radius', 25.0)
            altitude = formation_config.get('altitude', 12.0)

            angles = np.linspace(0, 2 * np.pi, num_drones, endpoint=False)
            for i in range(num_drones):
                positions[i, 0] = center[0] + radius * np.cos(angles[i])
                positions[i, 1] = center[1] + radius * np.sin(angles[i])
                positions[i, 2] = altitude

        elif formation_type in ['attack_wedge', 'line']:
            target = np.array(formation_config.get('target', [50.0, 50.0, 0.0]))
            distance = formation_config.get('distance', 50.0)
            altitude = formation_config.get('altitude', 15.0)
            spread = formation_config.get('spread', 10.0)

            # Random approach angle if not specified
            approach_angle = formation_config.get('angle', np.random.uniform(0, 2 * np.pi))

            base_x = target[0] + distance * np.cos(approach_angle)
            base_y = target[1] + distance * np.sin(approach_angle)

            for i in range(num_drones):
                offset_x = np.random.uniform(-spread, spread)
                offset_y = np.random.uniform(-spread, spread)

                positions[i, 0] = base_x + offset_x
                positions[i, 1] = base_y + offset_y
                positions[i, 2] = altitude + np.random.uniform(-3, 3)

        else:  # random
            bounds = formation_config.get('bounds', [200.0, 200.0, 50.0])
            for i in range(num_drones):
                positions[i, 0] = np.random.uniform(10, bounds[0] - 10)
                positions[i, 1] = np.random.uniform(10, bounds[1] - 10)
                positions[i, 2] = np.random.uniform(10, bounds[2] - 10)

        return positions

    def run_single_simulation(
        self,
        seed: Optional[int] = None,
        verbose: bool = True
    ) -> Dict:
        """
        Run a single simulation

        Args:
            seed: Random seed (overrides config)
            verbose: Print progress

        Returns:
            Results dictionary
        """
        # Set seed
        if seed is None:
            seed = self.sim_config.get('random_seed', 42)
        np.random.seed(seed)

        if verbose:
            print("=" * 80)
            print(f"SIMULATION: {self.sim_config.get('name', 'Unnamed')}")
            print(f"Seed: {seed}")
            print("=" * 80)

        # Create environment
        env = self.create_environment()

        # Create ground assets
        assets = self.create_ground_assets(env)

        # Create swarms
        swarms_config = self.config.get_all_swarms_config()
        swarms = {}

        for swarm_id, (team, _) in enumerate(swarms_config.items(), start=1):
            swarms[team] = self.create_swarm(swarm_id, team, env, assets)

        if verbose:
            for team, swarm in swarms.items():
                algo_name = swarm.algorithm.get_name() if swarm.algorithm else "None"
                print(f"  {team.capitalize()} ({swarm.mission_type}): {algo_name}")

        # Run simulation
        max_steps = self.sim_config.get('max_steps', 10000)

        step = 0
        history = {
            'time': [],
            **{f'{team}_active': [] for team in swarms.keys()},
            **{f'asset_{i}_health': [] for i in range(1, len(assets) + 1)}
        }

        progress_interval = self.logging_config.get('progress_interval', 200)

        while env.running and step < max_steps:
            env.step()

            # Record history
            history['time'].append(env.time)
            for team, swarm in swarms.items():
                history[f'{team}_active'].append(len(swarm.get_active_drones()))

            for i, asset in enumerate(assets.values(), start=1):
                history[f'asset_{i}_health'].append(asset.health)

            # Progress
            if verbose and step % progress_interval == 0:
                print(f"[t={env.time:.1f}s] ", end="")
                for team, swarm in swarms.items():
                    print(f"{team}:{len(swarm.get_active_drones())}/4 ", end="")
                print()

            step += 1

        # Get metrics
        final_metrics = env.get_metrics()

        results = {
            'final_metrics': final_metrics,
            'history': history,
            'total_steps': step,
            'total_time': env.time,
            'seed': seed,
            'config': self.sim_config
        }

        # Evaluation
        if self.config.get_evaluation_config().get('enable', True):
            for team in swarms.keys():
                algo_name = swarms[team].algorithm.get_name()
                eval_result = self.evaluator.evaluate_run(results, algo_name, team)
                if verbose:
                    print(f"\n{team.capitalize()}: {eval_result['overall_score']:.3f}")

        # Visualization
        if self.output_config.get('generate_visualizations', True):
            self._generate_visualizations(env, results, seed)

        # Save results
        if self.output_config.get('export_json', True):
            self._save_json_results(results, seed)

        return results

    def _generate_visualizations(self, env, results, seed):
        """Generate and save visualizations"""
        vis_config = self.config.get_visualization_config()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        visualizer = BattleVisualizer(env)

        if vis_config.get('enable_2d', True):
            path = os.path.join(self.output_dir, f"snapshot_2d_{seed}_{timestamp}.png")
            visualizer.plot_2d_snapshot(
                show_defense_zones=vis_config.get('show_defense_zones', True),
                show_velocities=vis_config.get('show_velocity_vectors', True),
                save_path=path
            )

        if vis_config.get('enable_3d', True):
            path = os.path.join(self.output_dir, f"snapshot_3d_{seed}_{timestamp}.png")
            visualizer.plot_3d_snapshot(save_path=path)

        if vis_config.get('enable_history_plots', True):
            path = os.path.join(self.output_dir, f"history_{seed}_{timestamp}.png")
            visualizer.plot_history(results['history'], save_path=path)

        visualizer.close_all()

    def _save_json_results(self, results, seed):
        """Save results to JSON"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.output_dir, f"results_{seed}_{timestamp}.json")

        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            return obj

        json_safe_results = convert_numpy(results)

        with open(filename, 'w') as f:
            json.dump(json_safe_results, f, indent=2)

        print(f"Results saved to: {filename}")

    def run_multiple_simulations(
        self,
        num_runs: int,
        seeds: Optional[List[int]] = None
    ) -> List[Dict]:
        """
        Run multiple simulations with different seeds

        Args:
            num_runs: Number of runs
            seeds: List of seeds (if None, generated automatically)

        Returns:
            List of results dictionaries
        """
        if seeds is None:
            base_seed = self.sim_config.get('random_seed', 42)
            seeds = [base_seed + i * 100 for i in range(num_runs)]

        all_results = []

        for i, seed in enumerate(seeds[:num_runs]):
            print(f"\n{'=' * 80}")
            print(f"RUN {i + 1}/{num_runs}")
            print(f"{'=' * 80}")

            results = self.run_single_simulation(seed=seed, verbose=True)
            all_results.append(results)

        # Summary
        print(f"\n{'=' * 80}")
        print(f"COMPLETED {num_runs} RUNS")
        print(f"{'=' * 80}")

        # Generate aggregate report
        if self.output_config.get('generate_visualizations', True):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = os.path.join(self.output_dir, f"report_{timestamp}.txt")
            self.evaluator.generate_report(report_path)
            print(f"Report saved to: {report_path}")

        return all_results


def main():
    """Main entry point for config-based runner"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Simulation Runner - Run simulations from config files"
    )

    parser.add_argument(
        'config',
        type=str,
        help='Path to YAML configuration file'
    )

    parser.add_argument(
        '--num-runs',
        type=int,
        default=1,
        help='Number of simulation runs'
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed (overrides config)'
    )

    args = parser.parse_args()

    # Load config
    config = ConfigLoader(args.config)

    # Create runner
    runner = SimulationRunner(config)

    # Run
    if args.num_runs > 1:
        runner.run_multiple_simulations(args.num_runs)
    else:
        runner.run_single_simulation(seed=args.seed)


if __name__ == "__main__":
    main()
