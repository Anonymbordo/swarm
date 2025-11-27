"""
Visualization Tools
Real-time and post-simulation visualization
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from typing import Dict, List
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments


class BattleVisualizer:
    """
    Visualize swarm battle simulations

    Features:
    - Real-time 2D/3D visualization
    - Post-simulation analysis plots
    - Metric visualization
    """

    def __init__(self, environment):
        """
        Initialize visualizer

        Args:
            environment: BattleEnvironment instance
        """
        self.env = environment
        self.fig = None
        self.ax = None

    def plot_2d_snapshot(
        self,
        show_defense_zones: bool = True,
        show_velocities: bool = True,
        save_path: str = None
    ):
        """
        Create 2D top-down view snapshot

        Args:
            show_defense_zones: Show defensive perimeters
            show_velocities: Show velocity vectors
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(12, 10))

        # Set bounds
        ax.set_xlim(0, self.env.bounds[0])
        ax.set_ylim(0, self.env.bounds[1])
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title(f'Battle View - t={self.env.time:.1f}s')

        # Plot ground assets
        for asset in self.env.ground_assets:
            # Asset position
            color = 'green' if asset.active else 'red'
            ax.plot(asset.position[0], asset.position[1], 's',
                   color=color, markersize=15, label=f'{asset.name}')

            if show_defense_zones and asset.active:
                # Defense zone
                defense_circle = Circle(
                    (asset.position[0], asset.position[1]),
                    asset.params.defense_radius,
                    color='green', fill=False, linestyle='--', linewidth=2
                )
                ax.add_patch(defense_circle)

                # Critical zone
                critical_circle = Circle(
                    (asset.position[0], asset.position[1]),
                    asset.params.critical_radius,
                    color='red', fill=False, linestyle=':', linewidth=2
                )
                ax.add_patch(critical_circle)

        # Plot swarms
        team_colors = {
            'blue': 'blue',
            'red': 'red',
            'grey': 'gray'
        }

        for team, swarm in self.env.swarms.items():
            color = team_colors.get(team, 'black')

            for drone in swarm.drones:
                if not drone.state.active:
                    # Crashed drone
                    ax.plot(drone.state.position[0], drone.state.position[1],
                           'x', color=color, markersize=8, alpha=0.3)
                    continue

                # Active drone
                alpha = drone.state.health  # Transparency based on health

                # Position
                ax.plot(drone.state.position[0], drone.state.position[1],
                       'o', color=color, markersize=10, alpha=alpha,
                       label=f'{team.capitalize()}' if drone.id == 0 else '')

                # Velocity vector
                if show_velocities and np.linalg.norm(drone.state.velocity) > 0.1:
                    ax.arrow(
                        drone.state.position[0],
                        drone.state.position[1],
                        drone.state.velocity[0],
                        drone.state.velocity[1],
                        head_width=2, head_length=1.5,
                        fc=color, ec=color, alpha=alpha * 0.5
                    )

        # Legend
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='upper right')

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved snapshot to {save_path}")

        return fig, ax

    def plot_3d_snapshot(self, save_path: str = None):
        """Create 3D visualization"""
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')

        ax.set_xlim(0, self.env.bounds[0])
        ax.set_ylim(0, self.env.bounds[1])
        ax.set_zlim(0, self.env.bounds[2])
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m) - Altitude')
        ax.set_title(f'3D Battle View - t={self.env.time:.1f}s')

        # Ground assets
        for asset in self.env.ground_assets:
            color = 'green' if asset.active else 'red'
            ax.scatter(asset.position[0], asset.position[1], asset.position[2],
                      c=color, marker='s', s=200, label=asset.name)

        # Drones
        team_colors = {'blue': 'blue', 'red': 'red', 'grey': 'gray'}

        for team, swarm in self.env.swarms.items():
            color = team_colors.get(team, 'black')

            positions = swarm.get_positions_array()
            active_mask = np.array([d.state.active for d in swarm.drones])

            if np.any(active_mask):
                ax.scatter(
                    positions[active_mask, 0],
                    positions[active_mask, 1],
                    positions[active_mask, 2],
                    c=color, marker='o', s=100,
                    label=f'{team.capitalize()} Swarm'
                )

        ax.legend()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved 3D snapshot to {save_path}")

        return fig, ax

    def plot_history(self, history: Dict, save_path: str = None):
        """
        Plot time-series metrics from simulation history

        Args:
            history: History dictionary from scenario
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Simulation History', fontsize=16)

        time = np.array(history['time'])

        # Active drones over time
        ax = axes[0, 0]
        ax.plot(time, history['blue_active'], 'b-', label='Blue', linewidth=2)
        ax.plot(time, history['red_active'], 'r-', label='Red', linewidth=2)
        ax.plot(time, history['grey_active'], color='gray', label='Grey', linewidth=2)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Active Drones')
        ax.set_title('Drone Survival')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Asset health over time
        ax = axes[0, 1]

        # Find asset health keys (flexible naming)
        asset_keys = [k for k in history.keys() if 'asset' in k and 'health' in k]
        colors = ['g', 'orange', 'purple', 'brown']

        for i, key in enumerate(asset_keys):
            color = colors[i % len(colors)]
            label = f'Asset {i+1}'
            ax.plot(time, history[key], color=color, label=label, linewidth=2)

        ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Health Points')
        ax.set_title('Ground Asset Health')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Casualty rates
        ax = axes[1, 0]
        blue_casualties = 4 - np.array(history['blue_active'])
        red_casualties = 4 - np.array(history['red_active'])
        grey_casualties = 4 - np.array(history['grey_active'])

        ax.plot(time, blue_casualties, 'b-', label='Blue Casualties', linewidth=2)
        ax.plot(time, red_casualties, 'r-', label='Red Casualties', linewidth=2)
        ax.plot(time, grey_casualties, color='gray', label='Grey Casualties', linewidth=2)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Casualties')
        ax.set_title('Cumulative Losses')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Battle phases
        ax = axes[1, 1]
        total_active = (np.array(history['blue_active']) +
                       np.array(history['red_active']) +
                       np.array(history['grey_active']))
        ax.plot(time, total_active, 'k-', linewidth=2)
        ax.fill_between(time, 0, total_active, alpha=0.3)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Total Active Drones')
        ax.set_title('Battle Intensity')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved history plot to {save_path}")

        return fig

    def plot_metrics_comparison(
        self,
        evaluations: List[Dict],
        save_path: str = None
    ):
        """
        Plot comparison of algorithm performance metrics

        Args:
            evaluations: List of evaluation dictionaries
            save_path: Path to save figure
        """
        if not evaluations:
            return None

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Algorithm Performance Comparison', fontsize=16)

        algorithms = [e['algorithm'] for e in evaluations]
        x_pos = np.arange(len(algorithms))

        # Overall scores
        ax = axes[0, 0]
        overall_scores = [e['overall_score'] for e in evaluations]
        ax.bar(x_pos, overall_scores, color='steelblue')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(algorithms, rotation=45, ha='right')
        ax.set_ylabel('Score')
        ax.set_title('Overall Performance')
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')

        # Mission success
        ax = axes[0, 1]
        mission_scores = [e['mission_success']['score'] for e in evaluations]
        ax.bar(x_pos, mission_scores, color='green')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(algorithms, rotation=45, ha='right')
        ax.set_ylabel('Score')
        ax.set_title('Mission Success')
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')

        # Combat effectiveness
        ax = axes[0, 2]
        combat_scores = [e['combat_effectiveness']['score'] for e in evaluations]
        ax.bar(x_pos, combat_scores, color='red')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(algorithms, rotation=45, ha='right')
        ax.set_ylabel('Score')
        ax.set_title('Combat Effectiveness')
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')

        # Efficiency
        ax = axes[1, 0]
        efficiency_scores = [e['efficiency']['score'] for e in evaluations]
        ax.bar(x_pos, efficiency_scores, color='orange')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(algorithms, rotation=45, ha='right')
        ax.set_ylabel('Score')
        ax.set_title('Efficiency')
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')

        # Robustness
        ax = axes[1, 1]
        robustness_scores = [e['robustness']['score'] for e in evaluations]
        ax.bar(x_pos, robustness_scores, color='purple')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(algorithms, rotation=45, ha='right')
        ax.set_ylabel('Score')
        ax.set_title('Robustness')
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')

        # Formation quality
        ax = axes[1, 2]
        formation_scores = [e['formation_quality']['score'] for e in evaluations]
        ax.bar(x_pos, formation_scores, color='teal')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(algorithms, rotation=45, ha='right')
        ax.set_ylabel('Score')
        ax.set_title('Formation Quality')
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved metrics comparison to {save_path}")

        return fig

    def close_all(self):
        """Close all plot windows"""
        plt.close('all')
