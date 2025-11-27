#!/usr/bin/env python3
"""
Batch Experiment Runner
Run systematic algorithm comparison experiments
"""

import sys
import os
import numpy as np
from datetime import datetime
from typing import List, Dict, Any
import itertools
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config_loader import ConfigLoader
from simulation_runner import SimulationRunner, ALGORITHM_REGISTRY
from metrics.evaluator import PerformanceEvaluator
from metrics.visualizer import BattleVisualizer


class BatchExperimentRunner:
    """
    Run batch experiments with multiple algorithm combinations

    Features:
    - Test matrix execution
    - Statistical analysis
    - Comparison reports
    """

    def __init__(self, config: ConfigLoader):
        """
        Initialize batch runner

        Args:
            config: Configuration with test_matrix
        """
        self.config = config
        self.test_matrix = config.get_test_matrix()

        if not self.test_matrix:
            raise ValueError("Config must include 'test_matrix' for batch experiments")

        self.output_dir = config.get_output_config().get('base_directory', 'results/batch')
        os.makedirs(self.output_dir, exist_ok=True)

        self.evaluator = PerformanceEvaluator()
        self.all_results = []

    def generate_experiment_configs(self) -> List[Dict[str, str]]:
        """
        Generate all experiment configurations from test matrix

        Returns:
            List of configuration dictionaries
        """
        blue_algos = self.test_matrix.get('blue_algorithms', ['formation'])
        red_algos = self.test_matrix.get('red_algorithms', ['boids'])
        grey_algos = self.test_matrix.get('grey_algorithms', ['boids'])

        # Generate all combinations
        experiments = []

        for blue, red, grey in itertools.product(blue_algos, red_algos, grey_algos):
            experiments.append({
                'blue': blue,
                'red': red,
                'grey': grey
            })

        return experiments

    def run_experiment(
        self,
        experiment_config: Dict[str, str],
        num_runs: int,
        seeds: List[int]
    ) -> List[Dict]:
        """
        Run single experiment configuration multiple times

        Args:
            experiment_config: Algorithm configuration
            num_runs: Number of runs
            seeds: Random seeds

        Returns:
            List of results
        """
        blue_algo = experiment_config['blue']
        red_algo = experiment_config['red']
        grey_algo = experiment_config['grey']

        print(f"\n{'=' * 80}")
        print(f"EXPERIMENT: Blue={blue_algo}, Red={red_algo}, Grey={grey_algo}")
        print(f"{'=' * 80}")

        # Update config with current algorithms
        swarms_config = self.config.get_all_swarms_config()

        if 'blue' in swarms_config:
            swarms_config['blue']['algorithm'] = blue_algo
        if 'red' in swarms_config:
            swarms_config['red']['algorithm'] = red_algo
        if 'grey' in swarms_config:
            swarms_config['grey']['algorithm'] = grey_algo

        # Run multiple times
        experiment_results = []

        for run_idx, seed in enumerate(seeds[:num_runs]):
            print(f"\n--- Run {run_idx + 1}/{num_runs} (seed={seed}) ---")

            runner = SimulationRunner(self.config)
            results = runner.run_single_simulation(seed=seed, verbose=False)

            # Evaluate each team
            for team in ['blue', 'red', 'grey']:
                algo_name = experiment_config[team]
                eval_result = self.evaluator.evaluate_run(results, algo_name, team)
                experiment_results.append({
                    'experiment': experiment_config,
                    'run': run_idx,
                    'seed': seed,
                    'team': team,
                    'algorithm': algo_name,
                    'evaluation': eval_result
                })

            print(f"  Blue: {experiment_results[-3]['evaluation']['overall_score']:.3f}")
            print(f"  Red:  {experiment_results[-2]['evaluation']['overall_score']:.3f}")
            print(f"  Grey: {experiment_results[-1]['evaluation']['overall_score']:.3f}")

        return experiment_results

    def run_all_experiments(self) -> Dict[str, Any]:
        """
        Run all experiments in test matrix

        Returns:
            Complete results with statistics
        """
        experiments = self.generate_experiment_configs()
        num_runs = self.test_matrix.get('num_runs_per_config', 5)
        seeds = self.test_matrix.get('random_seeds', list(range(42, 42 + num_runs)))

        print(f"\n{'=' * 80}")
        print(f"BATCH EXPERIMENT RUNNER")
        print(f"{'=' * 80}")
        print(f"Total experiments: {len(experiments)}")
        print(f"Runs per experiment: {num_runs}")
        print(f"Total simulations: {len(experiments) * num_runs}")
        print(f"{'=' * 80}")

        all_experiment_results = []

        for exp_idx, exp_config in enumerate(experiments):
            print(f"\n\n### EXPERIMENT {exp_idx + 1}/{len(experiments)} ###")

            exp_results = self.run_experiment(exp_config, num_runs, seeds)
            all_experiment_results.extend(exp_results)

        # Compile results
        compiled_results = self._compile_results(all_experiment_results)

        # Save results
        self._save_batch_results(compiled_results)

        # Generate report
        self._generate_batch_report(compiled_results)

        # Generate visualizations
        self._generate_batch_visualizations(compiled_results)

        return compiled_results

    def _compile_results(self, all_results: List[Dict]) -> Dict[str, Any]:
        """Compile and aggregate results"""
        # Group by team and algorithm
        by_team_algo = {}

        for result in all_results:
            team = result['team']
            algo = result['algorithm']
            key = f"{team}_{algo}"

            if key not in by_team_algo:
                by_team_algo[key] = {
                    'team': team,
                    'algorithm': algo,
                    'scores': [],
                    'evaluations': []
                }

            by_team_algo[key]['scores'].append(
                result['evaluation']['overall_score']
            )
            by_team_algo[key]['evaluations'].append(result['evaluation'])

        # Compute statistics
        statistics = {}

        for key, data in by_team_algo.items():
            scores = np.array(data['scores'])

            statistics[key] = {
                'team': data['team'],
                'algorithm': data['algorithm'],
                'mean_score': float(np.mean(scores)),
                'std_score': float(np.std(scores)),
                'min_score': float(np.min(scores)),
                'max_score': float(np.max(scores)),
                'median_score': float(np.median(scores)),
                'num_runs': len(scores),
                'scores': scores.tolist()
            }

        # Rankings by team
        rankings = {}
        for team in ['blue', 'red', 'grey']:
            team_stats = {k: v for k, v in statistics.items() if v['team'] == team}

            sorted_algos = sorted(
                team_stats.items(),
                key=lambda x: x[1]['mean_score'],
                reverse=True
            )

            rankings[team] = [
                {
                    'rank': i + 1,
                    'algorithm': data['algorithm'],
                    'mean_score': data['mean_score'],
                    'std_score': data['std_score']
                }
                for i, (key, data) in enumerate(sorted_algos)
            ]

        return {
            'statistics': statistics,
            'rankings': rankings,
            'raw_results': all_results
        }

    def _save_batch_results(self, results: Dict):
        """Save batch results to JSON"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.output_dir, f"batch_results_{timestamp}.json")

        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\nBatch results saved to: {filename}")

    def _generate_batch_report(self, results: Dict):
        """Generate text report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.output_dir, f"batch_report_{timestamp}.txt")

        lines = []
        lines.append("=" * 80)
        lines.append("BATCH EXPERIMENT RESULTS")
        lines.append("=" * 80)

        for team, rankings in results['rankings'].items():
            lines.append(f"\n{team.upper()} SWARM RANKINGS:")
            lines.append("-" * 80)

            for rank_data in rankings:
                lines.append(
                    f"  {rank_data['rank']}. {rank_data['algorithm']:20s} "
                    f"Mean: {rank_data['mean_score']:.3f} "
                    f"(±{rank_data['std_score']:.3f})"
                )

        lines.append("\n" + "=" * 80)
        lines.append("DETAILED STATISTICS")
        lines.append("=" * 80)

        for key, stats in results['statistics'].items():
            lines.append(f"\n{stats['team'].upper()} - {stats['algorithm']}:")
            lines.append(f"  Runs:   {stats['num_runs']}")
            lines.append(f"  Mean:   {stats['mean_score']:.4f}")
            lines.append(f"  Std:    {stats['std_score']:.4f}")
            lines.append(f"  Median: {stats['median_score']:.4f}")
            lines.append(f"  Min:    {stats['min_score']:.4f}")
            lines.append(f"  Max:    {stats['max_score']:.4f}")

        report_text = "\n".join(lines)

        with open(filename, 'w') as f:
            f.write(report_text)

        print(f"Batch report saved to: {filename}")
        print("\n" + report_text)

    def _generate_batch_visualizations(self, results: Dict):
        """Generate comparison visualizations"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create visualizations for each team
        for team in ['blue', 'red', 'grey']:
            team_stats = {
                k: v for k, v in results['statistics'].items()
                if v['team'] == team
            }

            if not team_stats:
                continue

            # Prepare data for visualization
            evaluations = []

            for key, stats in team_stats.items():
                # Create averaged evaluation dict
                eval_dict = {
                    'algorithm': stats['algorithm'],
                    'team': stats['team'],
                    'overall_score': stats['mean_score'],
                    'mission_success': {'score': 0},
                    'combat_effectiveness': {'score': 0},
                    'efficiency': {'score': 0},
                    'robustness': {'score': 0},
                    'formation_quality': {'score': 0}
                }

                # Find raw evaluations for this algorithm
                raw_evals = [
                    r['evaluation'] for r in results['raw_results']
                    if r['team'] == team and r['algorithm'] == stats['algorithm']
                ]

                # Average metrics
                for metric in ['mission_success', 'combat_effectiveness',
                              'efficiency', 'robustness', 'formation_quality']:
                    scores = [e[metric]['score'] for e in raw_evals]
                    eval_dict[metric]['score'] = np.mean(scores)

                evaluations.append(eval_dict)

            # Generate visualization
            viz = BattleVisualizer(None)
            plot_path = os.path.join(
                self.output_dir,
                f"batch_comparison_{team}_{timestamp}.png"
            )
            viz.plot_metrics_comparison(evaluations, save_path=plot_path)
            viz.close_all()

        print(f"Batch visualizations saved to: {self.output_dir}/")


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(
        description="Batch Experiment Runner - Systematic algorithm comparison"
    )

    parser.add_argument(
        'config',
        type=str,
        help='Path to YAML configuration file with test_matrix'
    )

    args = parser.parse_args()

    # Load config
    config = ConfigLoader(args.config)

    # Create batch runner
    batch_runner = BatchExperimentRunner(config)

    # Run all experiments
    results = batch_runner.run_all_experiments()

    print("\n" + "=" * 80)
    print("BATCH EXPERIMENTS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
