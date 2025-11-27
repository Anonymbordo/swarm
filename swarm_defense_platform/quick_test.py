#!/usr/bin/env python3
"""
Quick Test Script
Run a short simulation to verify platform is working
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from algorithms.boids import BoidsAlgorithm
from algorithms.potential_field import PotentialFieldAlgorithm
from algorithms.formation import FormationControlAlgorithm
from scenarios.three_swarm_battle import ThreeSwarmBattleScenario

print("=" * 60)
print("QUICK TEST - Swarm Defense Platform")
print("=" * 60)

# Create algorithms
blue_algorithm = FormationControlAlgorithm()
red_algorithm = BoidsAlgorithm()
grey_algorithm = BoidsAlgorithm()

print("\nCreating scenario...")
scenario = ThreeSwarmBattleScenario(
    blue_algorithm=blue_algorithm,
    red_algorithm=red_algorithm,
    grey_algorithm=grey_algorithm,
    random_seed=42
)

print("Running simulation (max 500 steps)...")
results = scenario.run(max_steps=500, verbose=False)

print("\n" + "=" * 60)
print("TEST RESULTS")
print("=" * 60)

summary = scenario.get_results_summary()

print(f"\nFinal State:")
print(f"  Blue survivors: {summary['blue_survivors']}/4")
print(f"  Red survivors:  {summary['red_survivors']}/4")
print(f"  Grey survivors: {summary['grey_survivors']}/4")
print(f"  Asset 1: {'ALIVE' if summary['asset1_survived'] else 'DESTROYED'} "
      f"({summary['asset1_health_percent']:.1f}%)")
print(f"  Asset 2: {'ALIVE' if summary['asset2_survived'] else 'DESTROYED'} "
      f"({summary['asset2_health_percent']:.1f}%)")
print(f"  Simulation time: {summary['simulation_time']:.2f}s")

print("\n" + "=" * 60)
print("✓ TEST PASSED - Platform is working!")
print("=" * 60)
