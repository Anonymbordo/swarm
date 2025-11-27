#!/usr/bin/env python3
"""
Swarm Defense Platform - Main Entry Point

Three-Swarm Battle Scenario for Algorithm Testing

Usage:
    python main.py --blue boids --red potential_field --grey formation
    python main.py --test-all
    python main.py --compare
"""

import argparse
import sys
import os
import numpy as np
from datetime import datetime

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from algorithms.boids import BoidsAlgorithm
from algorithms.potential_field import PotentialFieldAlgorithm
from algorithms.formation import FormationControlAlgorithm
from algorithms.simple_rl import SimpleRLAlgorithm

from scenarios.three_swarm_battle import ThreeSwarmBattleScenario
from metrics.evaluator import PerformanceEvaluator
from metrics.visualizer import BattleVisualizer


# Algorithm registry
ALGORITHMS = {
    'boids': BoidsAlgorithm,
    'potential_field': PotentialFieldAlgorithm,
    'formation': FormationControlAlgorithm,
    'simple_rl': SimpleRLAlgorithm
}


def create_algorithm(name: str):
    """Create algorithm instance from name"""
    if name not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {name}. Available: {list(ALGORITHMS.keys())}")

    return ALGORITHMS[name]()


def run_single_scenario(
    blue_algo: str,
    red_algo: str,
    grey_algo: str,
    seed: int = 42,
    visualize: bool = True,
    output_dir: str = "results"
):
    """
    Run a single battle scenario

    Args:
        blue_algo: Algorithm for blue swarm (defender)
        red_algo: Algorithm for red swarm (attacker)
        grey_algo: Algorithm for grey swarm (attacker)
        seed: Random seed
        visualize: Generate visualizations
        output_dir: Directory for outputs
    """
    print("\n" + "=" * 80)
    print("SWARM DEFENSE PLATFORM - BATTLE SIMULATION")
    print("=" * 80)
    print(f"Configuration:")
    print(f"  Blue (Defender):  {blue_algo}")
    print(f"  Red (Attacker 1): {red_algo}")
    print(f"  Grey (Attacker 2): {grey_algo}")
    print(f"  Random Seed: {seed}")
    print("=" * 80)

    # Create algorithms
    blue_algorithm = create_algorithm(blue_algo)
    red_algorithm = create_algorithm(red_algo)
    grey_algorithm = create_algorithm(grey_algo)

    # Create scenario
    scenario = ThreeSwarmBattleScenario(
        blue_algorithm=blue_algorithm,
        red_algorithm=red_algorithm,
        grey_algorithm=grey_algorithm,
        random_seed=seed
    )

    # Run simulation
    results = scenario.run(max_steps=10000, verbose=True)

    # Evaluate performance
    evaluator = PerformanceEvaluator()

    blue_eval = evaluator.evaluate_run(results, blue_algo, "blue")
    red_eval = evaluator.evaluate_run(results, red_algo, "red")
    grey_eval = evaluator.evaluate_run(results, grey_algo, "grey")

    print("\n" + "=" * 80)
    print("PERFORMANCE EVALUATION")
    print("=" * 80)

    for team, eval_data in [("Blue", blue_eval), ("Red", red_eval), ("Grey", grey_eval)]:
        print(f"\n{team} Swarm ({eval_data['algorithm']}):")
        print(f"  Overall Score:        {eval_data['overall_score']:.3f}")
        print(f"  Mission Success:      {eval_data['mission_success']['score']:.3f}")
        print(f"  Combat Effectiveness: {eval_data['combat_effectiveness']['score']:.3f}")
        print(f"  Efficiency:           {eval_data['efficiency']['score']:.3f}")
        print(f"  Robustness:           {eval_data['robustness']['score']:.3f}")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save results
    report_file = os.path.join(output_dir, f"report_{timestamp}.txt")
    evaluator.generate_report(report_file)
    print(f"\nReport saved to: {report_file}")

    json_file = os.path.join(output_dir, f"results_{timestamp}.json")
    evaluator.export_json(json_file)
    print(f"JSON results saved to: {json_file}")

    # Generate visualizations
    if visualize:
        print("\nGenerating visualizations...")

        visualizer = BattleVisualizer(scenario.env)

        # 2D snapshot
        snapshot_2d = os.path.join(output_dir, f"snapshot_2d_{timestamp}.png")
        visualizer.plot_2d_snapshot(save_path=snapshot_2d)

        # 3D snapshot
        snapshot_3d = os.path.join(output_dir, f"snapshot_3d_{timestamp}.png")
        visualizer.plot_3d_snapshot(save_path=snapshot_3d)

        # History plots
        history_plot = os.path.join(output_dir, f"history_{timestamp}.png")
        visualizer.plot_history(results['history'], save_path=history_plot)

        # Metrics comparison
        metrics_plot = os.path.join(output_dir, f"metrics_{timestamp}.png")
        visualizer.plot_metrics_comparison(
            [blue_eval, red_eval, grey_eval],
            save_path=metrics_plot
        )

        visualizer.close_all()

        print(f"Visualizations saved to: {output_dir}/")

    return results, evaluator


def run_algorithm_comparison(
    test_algorithms: list = None,
    num_runs: int = 5,
    output_dir: str = "results/comparison"
):
    """
    Compare multiple algorithms

    Runs each algorithm combination multiple times and compares performance
    """
    if test_algorithms is None:
        test_algorithms = list(ALGORITHMS.keys())

    print("\n" + "=" * 80)
    print("ALGORITHM COMPARISON MODE")
    print("=" * 80)
    print(f"Testing algorithms: {test_algorithms}")
    print(f"Runs per configuration: {num_runs}")
    print("=" * 80)

    evaluator = PerformanceEvaluator()
    all_results = []

    # Test each algorithm as Blue (defender)
    print("\n### TESTING DEFENSIVE ALGORITHMS (Blue Swarm) ###\n")

    for algo_name in test_algorithms:
        print(f"\nTesting {algo_name} as defender...")

        for run in range(num_runs):
            print(f"  Run {run + 1}/{num_runs}...")

            # Create scenario: test algo as blue, others fixed
            blue_algorithm = create_algorithm(algo_name)
            red_algorithm = create_algorithm('boids')  # Fixed opponent
            grey_algorithm = create_algorithm('boids')

            scenario = ThreeSwarmBattleScenario(
                blue_algorithm=blue_algorithm,
                red_algorithm=red_algorithm,
                grey_algorithm=grey_algorithm,
                random_seed=42 + run
            )

            results = scenario.run(max_steps=10000, verbose=False)

            # Evaluate
            eval_result = evaluator.evaluate_run(results, algo_name, "blue")
            all_results.append(eval_result)

    # Test each algorithm as Red/Grey (attackers)
    print("\n### TESTING OFFENSIVE ALGORITHMS (Red/Grey Swarms) ###\n")

    for algo_name in test_algorithms:
        print(f"\nTesting {algo_name} as attacker...")

        for run in range(num_runs):
            print(f"  Run {run + 1}/{num_runs}...")

            blue_algorithm = create_algorithm('formation')  # Fixed defender
            red_algorithm = create_algorithm(algo_name)
            grey_algorithm = create_algorithm(algo_name)

            scenario = ThreeSwarmBattleScenario(
                blue_algorithm=blue_algorithm,
                red_algorithm=red_algorithm,
                grey_algorithm=grey_algorithm,
                random_seed=100 + run
            )

            results = scenario.run(max_steps=10000, verbose=False)

            # Evaluate both attackers
            red_eval = evaluator.evaluate_run(results, algo_name, "red")
            grey_eval = evaluator.evaluate_run(results, algo_name, "grey")

            all_results.append(red_eval)
            all_results.append(grey_eval)

    # Generate comparison
    print("\n" + "=" * 80)
    print("COMPARISON RESULTS")
    print("=" * 80)

    comparison = evaluator.compare_algorithms(all_results)

    for team, data in comparison.items():
        print(f"\n{team.upper()} SWARM RANKINGS:")
        for rank_data in data['rankings']:
            print(f"  {rank_data['rank']}. {rank_data['algorithm']}: "
                  f"{rank_data['overall_score']:.3f}")

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_file = os.path.join(output_dir, f"comparison_report_{timestamp}.txt")
    evaluator.generate_report(report_file)

    json_file = os.path.join(output_dir, f"comparison_results_{timestamp}.json")
    evaluator.export_json(json_file)

    print(f"\nComparison results saved to: {output_dir}/")

    # Visualize comparisons by team
    visualizer_dummy = BattleVisualizer(None)

    for team in ['blue', 'red', 'grey']:
        team_evals = [r for r in all_results if r['team'] == team]
        if team_evals:
            metrics_plot = os.path.join(
                output_dir,
                f"comparison_{team}_{timestamp}.png"
            )

            # Get unique algorithms for this team
            unique_algos = {}
            for eval_data in team_evals:
                algo = eval_data['algorithm']
                if algo not in unique_algos:
                    unique_algos[algo] = []
                unique_algos[algo].append(eval_data)

            # Average results for each algorithm
            averaged_evals = []
            for algo, evals in unique_algos.items():
                # Average scores
                avg_eval = {
                    'algorithm': algo,
                    'team': team,
                    'overall_score': np.mean([e['overall_score'] for e in evals]),
                    'mission_success': {'score': np.mean([e['mission_success']['score'] for e in evals])},
                    'combat_effectiveness': {'score': np.mean([e['combat_effectiveness']['score'] for e in evals])},
                    'efficiency': {'score': np.mean([e['efficiency']['score'] for e in evals])},
                    'robustness': {'score': np.mean([e['robustness']['score'] for e in evals])},
                    'formation_quality': {'score': np.mean([e['formation_quality']['score'] for e in evals])}
                }
                averaged_evals.append(avg_eval)

            from metrics.visualizer import BattleVisualizer
            viz = BattleVisualizer(None)
            viz.plot_metrics_comparison(averaged_evals, save_path=metrics_plot)
            viz.close_all()

    print(f"Comparison visualizations saved to: {output_dir}/")

    return all_results, comparison


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Swarm Defense Platform - Multi-Swarm Battle Simulator"
    )

    parser.add_argument(
        '--blue',
        type=str,
        default='formation',
        choices=list(ALGORITHMS.keys()),
        help='Algorithm for Blue swarm (defender)'
    )

    parser.add_argument(
        '--red',
        type=str,
        default='boids',
        choices=list(ALGORITHMS.keys()),
        help='Algorithm for Red swarm (attacker 1)'
    )

    parser.add_argument(
        '--grey',
        type=str,
        default='boids',
        choices=list(ALGORITHMS.keys()),
        help='Algorithm for Grey swarm (attacker 2)'
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='results',
        help='Output directory for results'
    )

    parser.add_argument(
        '--no-visualize',
        action='store_true',
        help='Disable visualization generation'
    )

    parser.add_argument(
        '--compare',
        action='store_true',
        help='Run algorithm comparison mode'
    )

    parser.add_argument(
        '--num-runs',
        type=int,
        default=5,
        help='Number of runs per algorithm in comparison mode'
    )

    args = parser.parse_args()

    if args.compare:
        # Comparison mode
        run_algorithm_comparison(
            num_runs=args.num_runs,
            output_dir=args.output
        )
    else:
        # Single scenario mode
        run_single_scenario(
            blue_algo=args.blue,
            red_algo=args.red,
            grey_algo=args.grey,
            seed=args.seed,
            visualize=not args.no_visualize,
            output_dir=args.output
        )

    print("\n" + "=" * 80)
    print("SIMULATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
