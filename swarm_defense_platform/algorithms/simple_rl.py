"""
Simple RL-Based Swarm Algorithm
Simplified reinforcement learning approach using heuristic policies
"""

import numpy as np
from typing import Dict, List
from .base import SwarmAlgorithm, clamp_velocity, normalize_vector


class SimpleRLAlgorithm(SwarmAlgorithm):
    """
    Simplified RL-Based Control

    Uses heuristic policy functions that mimic learned behaviors:
    - Target prioritization (Q-value like selection)
    - Action selection based on state evaluation
    - Simple reward-based decision making

    Note: This is a heuristic approximation, not true RL training
    """

    def __init__(self, params: Dict = None):
        default_params = {
            # Policy parameters
            'exploration_rate': 0.1,  # Epsilon for exploration
            'discount_factor': 0.95,  # Gamma

            # Reward weights
            'objective_reward_weight': 10.0,
            'survival_reward_weight': 5.0,
            'formation_reward_weight': 3.0,
            'threat_penalty_weight': -8.0,

            # Behavior parameters
            'target_selection_threshold': 0.3,
            'engagement_preference': 0.7,  # How aggressive (0=defensive, 1=aggressive)

            # Speed
            'max_speed': 12.0,
            'min_speed': 3.0
        }

        if params:
            default_params.update(params)

        super().__init__(default_params)

        # Action space (discrete actions mapped to continuous velocities)
        self.action_templates = self._define_action_space()

        # Value estimates (simplified Q-values)
        self.state_values = {}

    def get_name(self) -> str:
        return "SimpleRL"

    def _define_action_space(self) -> List[np.ndarray]:
        """Define discrete action templates"""
        speed = self.params['max_speed']
        actions = []

        # Movement directions (8 compass + up/down + hover)
        # Horizontal movements
        for angle in np.linspace(0, 2*np.pi, 8, endpoint=False):
            actions.append(np.array([
                speed * np.cos(angle),
                speed * np.sin(angle),
                0
            ]))

        # Vertical movements
        actions.append(np.array([0, 0, speed * 0.7]))  # Up
        actions.append(np.array([0, 0, -speed * 0.5]))  # Down

        # Hover
        actions.append(np.array([0, 0, 0]))

        return actions

    def compute_actions(self, swarm, environment_state: Dict, dt: float) -> np.ndarray:
        """Compute actions using heuristic RL policy"""
        num_drones = len(swarm.drones)
        actions = np.zeros((num_drones, 3))

        for i, drone in enumerate(swarm.drones):
            if not drone.state.active:
                continue

            # Get state representation
            state = self._get_state_representation(drone, swarm, environment_state)

            # Select action based on policy
            action = self._select_action(state, drone, swarm, environment_state)

            actions[i] = action

        self.total_calls += 1
        return actions

    def _get_state_representation(
        self,
        drone,
        swarm,
        environment_state: Dict
    ) -> Dict:
        """Extract relevant state features"""
        state = {
            'position': drone.state.position.copy(),
            'velocity': drone.state.velocity.copy(),
            'health': drone.state.health,
            'nearest_ally_distance': float('inf'),
            'nearest_enemy_distance': float('inf'),
            'objective_distance': float('inf'),
            'threat_level': 0.0
        }

        # Nearest ally
        if 'allies' in environment_state:
            allies = [a for a in environment_state['allies'] if a.id != drone.id]
            if allies:
                distances = [drone.distance_to_drone(a) for a in allies]
                state['nearest_ally_distance'] = min(distances)

        # Nearest enemy and threat assessment
        if 'enemies' in environment_state and environment_state['enemies']:
            enemies = environment_state['enemies']
            distances = [drone.distance_to_drone(e) for e in enemies]
            state['nearest_enemy_distance'] = min(distances)

            # Threat level based on proximity and number
            nearby_enemies = sum(1 for d in distances if d < 20.0)
            state['threat_level'] = nearby_enemies / (len(enemies) + 1)

        # Objective distance
        if swarm.objective is not None:
            state['objective_distance'] = drone.distance_to(swarm.objective.position)

        return state

    def _select_action(
        self,
        state: Dict,
        drone,
        swarm,
        environment_state: Dict
    ) -> np.ndarray:
        """
        Select action using heuristic policy (mimics Q-learning)

        Policy structure:
        1. Evaluate all possible actions
        2. Estimate value (reward) for each action
        3. Select best action (with epsilon-greedy exploration)
        """
        # Epsilon-greedy exploration
        if np.random.random() < self.params['exploration_rate']:
            # Random action
            action_idx = np.random.randint(len(self.action_templates))
            return self.action_templates[action_idx].copy()

        # Evaluate all actions
        action_values = []

        for action_template in self.action_templates:
            # Simulate taking this action
            next_position = drone.state.position + action_template * 0.5

            # Estimate reward/value
            value = self._estimate_action_value(
                next_position,
                action_template,
                state,
                swarm,
                environment_state
            )

            action_values.append(value)

        # Select best action
        best_idx = np.argmax(action_values)
        best_action = self.action_templates[best_idx].copy()

        # Add fine-tuning based on specific situation
        refined_action = self._refine_action(
            best_action,
            drone,
            swarm,
            environment_state
        )

        return clamp_velocity(refined_action, self.params['max_speed'])

    def _estimate_action_value(
        self,
        next_position: np.ndarray,
        action: np.ndarray,
        state: Dict,
        swarm,
        environment_state: Dict
    ) -> float:
        """
        Estimate value (cumulative reward) of taking an action

        Reward components:
        - Objective progress
        - Threat avoidance
        - Formation keeping
        - Survival
        """
        value = 0.0

        # Objective progress reward
        if swarm.objective is not None:
            current_dist = np.linalg.norm(state['position'] - swarm.objective.position)
            next_dist = np.linalg.norm(next_position - swarm.objective.position)

            if swarm.mission_type == "attack":
                # Reward for getting closer
                value += self.params['objective_reward_weight'] * (current_dist - next_dist)
            elif swarm.mission_type == "defend":
                # Reward for maintaining optimal distance
                optimal_dist = 25.0
                current_error = abs(current_dist - optimal_dist)
                next_error = abs(next_dist - optimal_dist)
                value += self.params['objective_reward_weight'] * (current_error - next_error)

        # Threat avoidance
        if 'enemies' in environment_state and environment_state['enemies']:
            for enemy in environment_state['enemies']:
                enemy_dist = np.linalg.norm(next_position - enemy.state.position)

                if enemy_dist < 10.0:
                    # Penalty for being too close to enemy
                    value += self.params['threat_penalty_weight'] * (1.0 - enemy_dist / 10.0)
                elif 10.0 <= enemy_dist <= 15.0 and self.params['engagement_preference'] > 0.5:
                    # Reward for engagement range if aggressive
                    value += self.params['engagement_preference'] * 5.0

        # Formation keeping (stay with allies)
        if 'allies' in environment_state:
            allies = [a for a in environment_state['allies'] if a.state.active]
            if allies:
                ally_center = np.mean([a.state.position for a in allies], axis=0)
                dist_to_center = np.linalg.norm(next_position - ally_center)

                # Reward for staying in formation (but not too close)
                if 5.0 < dist_to_center < 20.0:
                    value += self.params['formation_reward_weight']
                elif dist_to_center < 3.0:
                    value -= 5.0  # Penalty for crowding

        # Survival (avoid risky actions when low health)
        if state['health'] < 0.3:
            # Penalty for aggressive actions when damaged
            action_aggressiveness = np.linalg.norm(action)
            value -= (1.0 - state['health']) * action_aggressiveness * 2.0

        return value

    def _refine_action(
        self,
        action: np.ndarray,
        drone,
        swarm,
        environment_state: Dict
    ) -> np.ndarray:
        """Fine-tune selected action based on immediate context"""
        refined = action.copy()

        # Emergency collision avoidance
        if 'allies' in environment_state:
            for ally in environment_state['allies']:
                if ally.id == drone.id or not ally.state.active:
                    continue

                to_ally = ally.state.position - drone.state.position
                distance = np.linalg.norm(to_ally)

                if distance < 3.0:  # Very close!
                    # Add strong repulsion
                    repulsion = -normalize_vector(to_ally) * self.params['max_speed']
                    refined += repulsion * 0.5

        # Clamp altitude (stay above ground, below ceiling)
        if drone.state.position[2] < 2.0:
            refined[2] += 3.0  # Boost upward
        elif drone.state.position[2] > 50.0:
            refined[2] -= 3.0  # Boost downward

        return refined
