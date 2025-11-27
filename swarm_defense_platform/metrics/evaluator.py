"""
Performance Evaluation System
Comprehensive metrics for comparing swarm algorithms
"""

import numpy as np
from typing import Dict, List
import json


class PerformanceEvaluator:
    """
    Evaluates and compares swarm algorithm performance

    Metrics categories:
    1. Mission Success
    2. Combat Effectiveness
    3. Efficiency
    4. Robustness
    5. Formation Quality
    """

    def __init__(self):
        self.results = []

    def evaluate_run(
        self,
        scenario_results: Dict,
        algorithm_name: str,
        team: str
    ) -> Dict:
        """
        Evaluate a single simulation run

        Args:
            scenario_results: Results from scenario.run()
            algorithm_name: Name of algorithm being tested
            team: Team name ("blue", "red", "grey")

        Returns:
            Dictionary of metrics
        """
        metrics = scenario_results['final_metrics']
        history = scenario_results['history']

        evaluation = {
            'algorithm': algorithm_name,
            'team': team,
            'mission_success': self._evaluate_mission_success(metrics, team),
            'combat_effectiveness': self._evaluate_combat_effectiveness(metrics, team),
            'efficiency': self._evaluate_efficiency(metrics, history, team),
            'robustness': self._evaluate_robustness(metrics, history, team),
            'formation_quality': self._evaluate_formation_quality(metrics, history, team),
            'overall_score': 0.0  # Will be computed
        }

        # Compute overall score (weighted average)
        evaluation['overall_score'] = (
            0.35 * evaluation['mission_success']['score'] +
            0.25 * evaluation['combat_effectiveness']['score'] +
            0.15 * evaluation['efficiency']['score'] +
            0.15 * evaluation['robustness']['score'] +
            0.10 * evaluation['formation_quality']['score']
        )

        self.results.append(evaluation)

        return evaluation

    def _evaluate_mission_success(self, metrics: Dict, team: str) -> Dict:
        """
        Evaluate mission success

        For defenders: Did they protect the asset?
        For attackers: Did they destroy the asset?
        """
        swarm_data = metrics['swarms'][team]

        if swarm_data['mission_type'] == "defend":
            # Defender mission
            asset_name = "Primary Base"  # Assumes blue defends primary
            asset_data = metrics['ground_assets'][asset_name]

            # Success metrics
            asset_survived = asset_data['active']
            asset_health_percent = asset_data['health_percent']
            critical_breaches = asset_data['critical_breaches']

            # Score calculation
            if asset_survived and asset_health_percent > 80:
                score = 1.0
            elif asset_survived and asset_health_percent > 50:
                score = 0.8
            elif asset_survived:
                score = 0.6
            else:
                score = 0.0

            # Penalty for breaches
            breach_penalty = min(0.3, critical_breaches * 0.05)
            score = max(0, score - breach_penalty)

            return {
                'score': score,
                'asset_survived': asset_survived,
                'asset_health_percent': asset_health_percent,
                'critical_breaches': critical_breaches
            }

        else:
            # Attacker mission
            # Determine which asset they're attacking
            if team == "red":
                asset_name = "Primary Base"
            else:  # grey
                asset_name = "Secondary Outpost"

            asset_data = metrics['ground_assets'][asset_name]

            # Success: destroy the asset
            asset_destroyed = not asset_data['active']
            damage_dealt = asset_data['total_damage']

            if asset_destroyed:
                score = 1.0
            else:
                # Partial credit for damage
                score = min(0.8, damage_dealt / asset_data['health_percent'])

            return {
                'score': score,
                'asset_destroyed': asset_destroyed,
                'damage_dealt': damage_dealt
            }

    def _evaluate_combat_effectiveness(self, metrics: Dict, team: str) -> Dict:
        """
        Evaluate combat performance

        Metrics:
        - Survival rate
        - Damage dealt vs received
        - Casualties
        """
        swarm_data = metrics['swarms'][team]

        # Survival rate
        survival_rate = swarm_data['active_drones'] / swarm_data['total_drones']

        # Average health of survivors
        avg_health = swarm_data['average_health']

        # Damage metrics
        damage_dealt = swarm_data['total_damage_dealt']

        # Combat effectiveness score
        # High survival + good damage = high score
        score = (
            0.5 * survival_rate +
            0.3 * avg_health +
            0.2 * min(1.0, damage_dealt / 2.0)  # Normalize damage
        )

        return {
            'score': score,
            'survival_rate': survival_rate,
            'average_health': avg_health,
            'casualties': swarm_data['casualties'],
            'damage_dealt': damage_dealt
        }

    def _evaluate_efficiency(self, metrics: Dict, history: Dict, team: str) -> Dict:
        """
        Evaluate resource efficiency

        Metrics:
        - Energy consumption
        - Time to objective
        - Unnecessary maneuvers
        """
        swarm_data = metrics['swarms'][team]

        # Energy efficiency (lower is better, normalize)
        total_energy = swarm_data['total_energy']
        energy_per_drone = total_energy / swarm_data['total_drones']

        # Lower energy = higher score
        energy_score = max(0, 1.0 - energy_per_drone / 1000.0)

        # Formation stability (lower spread = higher efficiency)
        formation_spread = swarm_data['formation_spread']
        formation_score = max(0, 1.0 - formation_spread / 20.0)

        # Combined score
        score = 0.6 * energy_score + 0.4 * formation_score

        return {
            'score': score,
            'total_energy': total_energy,
            'energy_per_drone': energy_per_drone,
            'formation_spread': formation_spread
        }

    def _evaluate_robustness(self, metrics: Dict, history: Dict, team: str) -> Dict:
        """
        Evaluate robustness and adaptability

        Metrics:
        - Recovery from damage
        - Adaptation to threats
        - Consistency over time
        """
        # Get team history
        team_active_key = f'{team}_active'

        if team_active_key in history:
            active_history = np.array(history[team_active_key])

            # Consistency: How stable was the swarm size?
            if len(active_history) > 0:
                consistency = 1.0 - (np.std(active_history) / (np.mean(active_history) + 1e-6))
                consistency = np.clip(consistency, 0, 1)
            else:
                consistency = 0.0
        else:
            consistency = 0.5  # Default

        swarm_data = metrics['swarms'][team]

        # Combat effectiveness maintained despite losses
        if swarm_data['casualties'] > 0:
            maintained_effectiveness = swarm_data['combat_effectiveness']
        else:
            maintained_effectiveness = 1.0

        # Robustness score
        score = 0.5 * consistency + 0.5 * maintained_effectiveness

        return {
            'score': score,
            'consistency': consistency,
            'maintained_effectiveness': maintained_effectiveness
        }

    def _evaluate_formation_quality(self, metrics: Dict, history: Dict, team: str) -> Dict:
        """
        Evaluate formation keeping quality

        Metrics:
        - Formation stability
        - Coordination level
        """
        swarm_data = metrics['swarms'][team]

        # Formation spread (lower is better for tight formations)
        formation_spread = swarm_data['formation_spread']

        # Combat effectiveness as proxy for coordination
        combat_eff = swarm_data['combat_effectiveness']

        # Score: balance between tight formation and effectiveness
        spread_score = max(0, 1.0 - formation_spread / 25.0)

        score = 0.6 * spread_score + 0.4 * combat_eff

        return {
            'score': score,
            'formation_spread': formation_spread,
            'combat_effectiveness': combat_eff
        }

    def compare_algorithms(self, results_list: List[Dict]) -> Dict:
        """
        Compare multiple algorithm results

        Args:
            results_list: List of evaluation dictionaries

        Returns:
            Comparison summary with rankings
        """
        if not results_list:
            return {}

        # Group by team
        teams = set(r['team'] for r in results_list)

        comparison = {}

        for team in teams:
            team_results = [r for r in results_list if r['team'] == team]

            # Sort by overall score
            team_results.sort(key=lambda x: x['overall_score'], reverse=True)

            comparison[team] = {
                'rankings': [
                    {
                        'rank': i + 1,
                        'algorithm': r['algorithm'],
                        'overall_score': r['overall_score'],
                        'mission_success': r['mission_success']['score'],
                        'combat_effectiveness': r['combat_effectiveness']['score'],
                        'efficiency': r['efficiency']['score']
                    }
                    for i, r in enumerate(team_results)
                ],
                'best_algorithm': team_results[0]['algorithm'] if team_results else None
            }

        return comparison

    def generate_report(self, output_file: str = None) -> str:
        """Generate detailed text report"""
        report = []
        report.append("=" * 80)
        report.append("SWARM ALGORITHM PERFORMANCE EVALUATION REPORT")
        report.append("=" * 80)

        for result in self.results:
            report.append(f"\nAlgorithm: {result['algorithm']} (Team: {result['team']})")
            report.append("-" * 80)

            report.append(f"Overall Score: {result['overall_score']:.3f}")
            report.append(f"\nMetric Breakdown:")
            report.append(f"  Mission Success:      {result['mission_success']['score']:.3f}")
            report.append(f"  Combat Effectiveness: {result['combat_effectiveness']['score']:.3f}")
            report.append(f"  Efficiency:           {result['efficiency']['score']:.3f}")
            report.append(f"  Robustness:           {result['robustness']['score']:.3f}")
            report.append(f"  Formation Quality:    {result['formation_quality']['score']:.3f}")

        report.append("\n" + "=" * 80)

        report_text = "\n".join(report)

        if output_file:
            with open(output_file, 'w') as f:
                f.write(report_text)

        return report_text

    def export_json(self, output_file: str):
        """Export results as JSON"""
        with open(output_file, 'w') as f:
            json.dump(self.results, f, indent=2)

    def get_summary_statistics(self) -> Dict:
        """Get summary statistics across all evaluations"""
        if not self.results:
            return {}

        scores = [r['overall_score'] for r in self.results]

        return {
            'total_evaluations': len(self.results),
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'min_score': np.min(scores),
            'max_score': np.max(scores),
            'algorithms_tested': list(set(r['algorithm'] for r in self.results))
        }
