"""
Base Swarm Algorithm Class
Abstract base class for all swarm control algorithms
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import List, Dict, Any, Optional


class SwarmAlgorithm(ABC):
    """
    Abstract base class for swarm control algorithms

    All swarm algorithms must implement:
    - compute_actions: Generate velocity commands for all drones
    - get_name: Return algorithm name
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Initialize algorithm

        Args:
            params: Dictionary of algorithm-specific parameters
        """
        self.params = params if params is not None else {}
        self.name = self.get_name()

        # Performance tracking
        self.computation_times = []
        self.total_calls = 0

    @abstractmethod
    def compute_actions(
        self,
        swarm,
        environment_state: Dict,
        dt: float
    ) -> np.ndarray:
        """
        Compute velocity commands for all drones in the swarm

        Args:
            swarm: Swarm object containing drones
            environment_state: Current state of environment
            dt: Time step

        Returns:
            Array of shape (num_drones, 3) with velocity commands [vx, vy, vz]
        """
        pass

    @abstractmethod
    def get_name(self) -> str:
        """Return algorithm name"""
        pass

    def initialize(self, swarm):
        """
        Optional initialization when algorithm is assigned to swarm

        Args:
            swarm: Swarm object
        """
        pass

    def get_parameter(self, key: str, default: Any = None) -> Any:
        """Get algorithm parameter"""
        return self.params.get(key, default)

    def set_parameter(self, key: str, value: Any):
        """Set algorithm parameter"""
        self.params[key] = value

    def get_statistics(self) -> Dict:
        """Get algorithm performance statistics"""
        if self.computation_times:
            return {
                'name': self.name,
                'total_calls': self.total_calls,
                'avg_computation_time': np.mean(self.computation_times),
                'max_computation_time': np.max(self.computation_times),
                'min_computation_time': np.min(self.computation_times)
            }
        return {
            'name': self.name,
            'total_calls': self.total_calls
        }

    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name})"


def clamp_velocity(velocity: np.ndarray, max_speed: float) -> np.ndarray:
    """Utility function to clamp velocity to maximum speed"""
    speed = np.linalg.norm(velocity)
    if speed > max_speed:
        return velocity / speed * max_speed
    return velocity


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """Normalize a vector (with safe division)"""
    norm = np.linalg.norm(vector)
    if norm < 1e-6:
        return np.zeros_like(vector)
    return vector / norm
