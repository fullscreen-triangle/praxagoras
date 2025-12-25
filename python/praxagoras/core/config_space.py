"""
Configuration space representations.

Defines the configuration space C = S^N for N coupled oscillators,
each with Ω accessible microstates. The system configuration is
the N-tuple c = (σ_1, σ_2, ..., σ_N) ∈ C.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Self
import math

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.entropy import SEntropy, SEntropyCoordinate


@dataclass(frozen=True, slots=True)
class Configuration:
    """
    A single configuration (microstate) of the oscillator network.
    
    Represents the N-tuple c = (σ_1, σ_2, ..., σ_N) where each
    σ_i ∈ {0, 1, ..., Ω-1} is the state of oscillator i.
    """
    
    states: tuple[int, ...]
    
    @property
    def n_oscillators(self) -> int:
        """Number of oscillators N."""
        return len(self.states)
    
    def hamming_distance(self, other: Configuration) -> int:
        """
        Hamming distance between configurations.
        
        Counts the number of oscillators in different states.
        """
        if self.n_oscillators != other.n_oscillators:
            raise ValueError("Configurations must have same number of oscillators")
        return sum(s1 != s2 for s1, s2 in zip(self.states, other.states, strict=True))
    
    def subsystem(self, indices: tuple[int, ...]) -> Configuration:
        """Extract subsystem configuration for given oscillator indices."""
        return Configuration(tuple(self.states[i] for i in indices))
    
    @classmethod
    def from_array(cls, arr: NDArray[np.int64]) -> Self:
        """Create from numpy array."""
        return cls(tuple(int(x) for x in arr))
    
    @classmethod
    def random(cls, n_oscillators: int, states_per_oscillator: int, rng: np.random.Generator | None = None) -> Self:
        """Generate random configuration."""
        if rng is None:
            rng = np.random.default_rng()
        states = rng.integers(0, states_per_oscillator, size=n_oscillators)
        return cls.from_array(states)


@dataclass
class ConfigurationSpace:
    """
    Configuration space C = S^N for coupled oscillator network.
    
    The configuration space has cardinality |C| = Ω^N where:
    - N is the number of oscillators
    - Ω is the number of accessible states per oscillator
    
    For biological systems:
    - N ~ 10^13 to 10^15 (cell count)
    - Ω ~ 10^5 (cellular oscillator states)
    
    The enormous size of this space (Ω^N) is the key to understanding
    why pathological trajectory convergence is rare.
    """
    
    n_oscillators: int
    states_per_oscillator: int
    _entropy: SEntropy = field(default_factory=SEntropy, repr=False)
    
    def __post_init__(self) -> None:
        """Validate parameters."""
        if self.n_oscillators < 1:
            raise ValueError("Must have at least 1 oscillator")
        if self.states_per_oscillator < 1:
            raise ValueError("Must have at least 1 state per oscillator")
    
    @property
    def log_cardinality(self) -> float:
        """
        Natural log of configuration space size: ln(|C|) = N ln(Ω).
        
        We use log-space because |C| = Ω^N is astronomically large.
        For N = 10^13 and Ω = 10^5, ln(|C|) ≈ 1.5 × 10^14.
        """
        return self.n_oscillators * math.log(self.states_per_oscillator)
    
    @property
    def entropy(self) -> float:
        """Configuration space entropy S = k_B N ln(Ω)."""
        return self._entropy.configuration_space_entropy(
            self.n_oscillators,
            self.states_per_oscillator,
        )
    
    def pathological_probability(
        self,
        log_attractor_size: float,
        k_coordinated: int = 1,
    ) -> float:
        """
        Probability of k oscillators converging to pathological attractor.
        
        P_k ~ exp(k × (ln|A| - N ln Ω))
        
        For large N, this is exponentially suppressed.
        
        Args:
            log_attractor_size: Natural log of attractor subset size ln|A|
            k_coordinated: Number of oscillators that must coordinate
            
        Returns:
            Probability (or log-probability if too small)
        """
        log_prob = k_coordinated * (log_attractor_size - self.log_cardinality)
        if log_prob < -700:  # exp underflow
            return 0.0
        return math.exp(log_prob)
    
    def correlation_volumes(self, correlation_length: float, system_extent: float) -> int:
        """
        Number of independent correlation volumes.
        
        For spatial decorrelation length ξ and system extent L,
        the system decomposes into approximately (L/ξ)^3 independent
        correlation volumes.
        
        Args:
            correlation_length: Spatial decorrelation length ξ
            system_extent: Linear system size L
            
        Returns:
            Number of independent volumes
        """
        if correlation_length <= 0:
            raise ValueError("Correlation length must be positive")
        if system_extent <= 0:
            raise ValueError("System extent must be positive")
        ratio = system_extent / correlation_length
        return max(1, int(ratio ** 3))
    
    def effective_subsystem_size(self, correlation_length: float, system_extent: float) -> int:
        """
        Effective number of oscillators per correlation volume.
        
        Divides total oscillators among independent correlation volumes.
        """
        n_volumes = self.correlation_volumes(correlation_length, system_extent)
        return max(1, self.n_oscillators // n_volumes)
    
    def sample_configuration(self, rng: np.random.Generator | None = None) -> Configuration:
        """Sample a random configuration from the space."""
        return Configuration.random(
            self.n_oscillators,
            self.states_per_oscillator,
            rng,
        )
    
    def sample_configurations(
        self,
        n_samples: int,
        rng: np.random.Generator | None = None,
    ) -> Iterator[Configuration]:
        """Generate n_samples random configurations."""
        if rng is None:
            rng = np.random.default_rng()
        for _ in range(n_samples):
            yield self.sample_configuration(rng)


@dataclass
class AttractorSubset:
    """
    A distinguished subset A ⊂ C of the configuration space.
    
    Represents pathological configurations that the system may
    converge to. The key quantity is the ratio |A|/|C| which
    determines convergence probability.
    """
    
    log_size: float  # ln|A|
    config_space: ConfigurationSpace
    
    @property
    def log_probability(self) -> float:
        """Log of probability mass: ln(|A|/|C|)."""
        return self.log_size - self.config_space.log_cardinality
    
    @property
    def probability(self) -> float:
        """Probability mass |A|/|C| (may underflow to 0)."""
        log_p = self.log_probability
        if log_p < -700:
            return 0.0
        return math.exp(log_p)
    
    def coordinated_probability(self, k: int) -> float:
        """
        Probability of k oscillators simultaneously in attractor.
        
        P_k = (|A|/|C|)^k
        """
        log_p = k * self.log_probability
        if log_p < -700:
            return 0.0
        return math.exp(log_p)

