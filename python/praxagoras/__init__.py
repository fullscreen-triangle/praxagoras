"""
Praxagoras: Disease-focused computational biology platform.

Based on oscillatory dynamics and categorical completion mechanisms.
"""

from praxagoras.core.entropy import SEntropy, SEntropyCoordinate
from praxagoras.core.config_space import ConfigurationSpace, Configuration
from praxagoras.core.partition import PartitionCoordinate, PartitionLag

__version__ = "0.1.0"

__all__ = [
    "SEntropy",
    "SEntropyCoordinate", 
    "ConfigurationSpace",
    "Configuration",
    "PartitionCoordinate",
    "PartitionLag",
]

