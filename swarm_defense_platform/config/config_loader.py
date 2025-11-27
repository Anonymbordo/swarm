"""
Configuration Loader
Loads and validates YAML configuration files
"""

import yaml
import os
from typing import Dict, Any, Optional
import numpy as np


class ConfigLoader:
    """Load and parse simulation configuration files"""

    def __init__(self, config_path: str):
        """
        Load configuration from YAML file

        Args:
            config_path: Path to YAML config file
        """
        self.config_path = config_path

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Apply defaults
        self._apply_defaults()

    def _apply_defaults(self):
        """Apply default values for missing keys"""
        defaults = {
            'simulation': {
                'random_seed': 42,
                'max_steps': 10000,
                'max_time': 300.0,
                'dt': 0.05
            },
            'environment': {
                'bounds': {'x_max': 200.0, 'y_max': 200.0, 'z_max': 80.0},
                'combat_damage_rate': 0.12,
                'collision_damage': 0.3
            },
            'output': {
                'base_directory': 'results',
                'generate_visualizations': True,
                'export_json': True
            },
            'logging': {
                'verbose': True,
                'progress_interval': 200
            }
        }

        # Merge defaults with loaded config
        for section, values in defaults.items():
            if section not in self.config:
                self.config[section] = {}

            if isinstance(values, dict):
                for key, default_value in values.items():
                    if key not in self.config[section]:
                        self.config[section][key] = default_value

    def get_simulation_config(self) -> Dict[str, Any]:
        """Get simulation parameters"""
        return self.config.get('simulation', {})

    def get_environment_config(self) -> Dict[str, Any]:
        """Get environment parameters"""
        return self.config.get('environment', {})

    def get_drone_params(self) -> Dict[str, Any]:
        """Get drone physical parameters"""
        return self.config.get('drone_params', {})

    def get_ground_assets_config(self) -> Dict[str, Any]:
        """Get ground asset configurations"""
        return self.config.get('ground_assets', {})

    def get_swarm_config(self, team: str) -> Optional[Dict[str, Any]]:
        """
        Get configuration for specific swarm

        Args:
            team: Team name (blue, red, grey)

        Returns:
            Swarm configuration dict or None
        """
        swarms = self.config.get('swarms', {})
        return swarms.get(team)

    def get_all_swarms_config(self) -> Dict[str, Dict[str, Any]]:
        """Get all swarm configurations"""
        return self.config.get('swarms', {})

    def get_output_config(self) -> Dict[str, Any]:
        """Get output settings"""
        return self.config.get('output', {})

    def get_visualization_config(self) -> Dict[str, Any]:
        """Get visualization settings"""
        return self.config.get('visualization', {})

    def get_evaluation_config(self) -> Dict[str, Any]:
        """Get evaluation settings"""
        return self.config.get('evaluation', {})

    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging settings"""
        return self.config.get('logging', {})

    def get_test_matrix(self) -> Optional[Dict[str, Any]]:
        """Get test matrix for algorithm comparison"""
        return self.config.get('test_matrix')

    def __getitem__(self, key: str) -> Any:
        """Allow dict-like access"""
        return self.config[key]

    def get(self, key: str, default: Any = None) -> Any:
        """Get config value with default"""
        return self.config.get(key, default)

    def save(self, output_path: str):
        """Save current configuration to file"""
        with open(output_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)

    def __repr__(self):
        return f"ConfigLoader(config_path='{self.config_path}')"


def load_config(config_path: str) -> ConfigLoader:
    """
    Convenience function to load configuration

    Args:
        config_path: Path to YAML config file

    Returns:
        ConfigLoader instance
    """
    return ConfigLoader(config_path)


def merge_configs(base_config: Dict, override_config: Dict) -> Dict:
    """
    Merge two configuration dictionaries

    Args:
        base_config: Base configuration
        override_config: Override configuration (takes precedence)

    Returns:
        Merged configuration
    """
    merged = base_config.copy()

    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value

    return merged
