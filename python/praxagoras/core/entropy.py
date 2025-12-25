"""
S-Entropy coordinate system implementation.

The S-entropy coordinates (S_k, S_t, S_e) compress molecular complexity
into sufficient statistics for dynamical prediction.

- S_k: Knowledge entropy (categorical state information)
- S_t: Temporal entropy (partition lag accumulation)  
- S_e: Evolution entropy (trajectory deviation from reference)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.constants import BOLTZMANN_CONSTANT


@dataclass(frozen=True, slots=True)
class SEntropyCoordinate:
    """
    A point in S-entropy space.
    
    The three coordinates represent:
    - s_k: Knowledge entropy - information about categorical state
    - s_t: Temporal entropy - accumulated partition lag
    - s_e: Evolution entropy - deviation from reference trajectory
    
    All values are in natural units (k_B = 1).
    """
    
    s_k: float
    s_t: float
    s_e: float
    
    def __post_init__(self) -> None:
        """Validate coordinate values."""
        if self.s_k < 0 or self.s_t < 0 or self.s_e < 0:
            raise ValueError("S-entropy coordinates must be non-negative")
    
    @property
    def total(self) -> float:
        """Total S-entropy magnitude."""
        return self.s_k + self.s_t + self.s_e
    
    @property
    def as_array(self) -> NDArray[np.float64]:
        """Convert to numpy array [s_k, s_t, s_e]."""
        return np.array([self.s_k, self.s_t, self.s_e], dtype=np.float64)
    
    def distance_to(self, other: SEntropyCoordinate) -> float:
        """
        Euclidean distance in S-entropy space.
        
        This distance is independent of spatial separation -
        enabling prediction across arbitrary physical distances.
        """
        return float(np.linalg.norm(self.as_array - other.as_array))
    
    def categorical_distance(self, other: SEntropyCoordinate) -> float:
        """
        Categorical distance in S-entropy space.
        
        Uses the evolution entropy component as the primary measure,
        as this captures trajectory deviation between states.
        """
        return abs(self.s_e - other.s_e)
    
    @classmethod
    def from_array(cls, arr: NDArray[np.float64]) -> Self:
        """Create from numpy array."""
        if arr.shape != (3,):
            raise ValueError(f"Expected shape (3,), got {arr.shape}")
        return cls(s_k=float(arr[0]), s_t=float(arr[1]), s_e=float(arr[2]))
    
    @classmethod
    def ground_state(cls) -> Self:
        """Return the ground state (zero entropy)."""
        return cls(s_k=0.0, s_t=0.0, s_e=0.0)
    
    def __add__(self, other: SEntropyCoordinate) -> SEntropyCoordinate:
        """Add two S-entropy coordinates."""
        return SEntropyCoordinate(
            s_k=self.s_k + other.s_k,
            s_t=self.s_t + other.s_t,
            s_e=self.s_e + other.s_e,
        )
    
    def __mul__(self, scalar: float) -> SEntropyCoordinate:
        """Scale S-entropy coordinate."""
        return SEntropyCoordinate(
            s_k=self.s_k * scalar,
            s_t=self.s_t * scalar,
            s_e=self.s_e * scalar,
        )
    
    def __rmul__(self, scalar: float) -> SEntropyCoordinate:
        """Scale S-entropy coordinate (reverse)."""
        return self.__mul__(scalar)


class SEntropy:
    """
    S-Entropy calculator for partition operations.
    
    Implements the fundamental identity:
        S = k_B M ln n
    
    where:
    - k_B is Boltzmann's constant
    - M is the number of partition operations
    - n is the number of categories per partition
    """
    
    def __init__(self, k_b: float = BOLTZMANN_CONSTANT) -> None:
        """Initialize with Boltzmann constant (default: SI units)."""
        self._k_b = k_b
    
    @property
    def k_b(self) -> float:
        """Boltzmann constant."""
        return self._k_b
    
    def partition_entropy(self, m: int, n: int) -> float:
        """
        Calculate entropy from M partition operations into n categories.
        
        S = k_B M ln n
        
        Args:
            m: Number of partition operations
            n: Number of categories per partition
            
        Returns:
            Entropy in units of k_B (natural units if k_B=1)
        """
        if m < 0:
            raise ValueError("Number of partitions must be non-negative")
        if n < 1:
            raise ValueError("Number of categories must be at least 1")
        if n == 1:
            return 0.0  # No uncertainty with single category
        return self._k_b * m * np.log(n)
    
    def configuration_space_entropy(
        self, 
        n_oscillators: int, 
        states_per_oscillator: int
    ) -> float:
        """
        Calculate entropy of configuration space |C| = Ω^N.
        
        For N oscillators each with Ω states, the configuration space
        has Ω^N configurations, giving entropy:
        
        S = k_B ln(Ω^N) = k_B N ln(Ω)
        
        Args:
            n_oscillators: Number of coupled oscillators (N)
            states_per_oscillator: Accessible states per oscillator (Ω)
            
        Returns:
            Configuration space entropy
        """
        return self.partition_entropy(n_oscillators, states_per_oscillator)
    
    def sliding_window_entropy(
        self,
        cross_section_entropy: float,
        window_count: int,
    ) -> float:
        """
        Calculate total entropy using S-sliding window extension.
        
        A 2D cross-section with entropy S_2D is extended by window_count
        sliding windows to represent the full 3D volume:
        
        S_total = S_2D + k_B ln(window_count)
        
        Args:
            cross_section_entropy: Entropy of the 2D cross-section
            window_count: Number of S-entropy sliding windows
            
        Returns:
            Total entropy of the extended representation
        """
        if window_count < 1:
            raise ValueError("Window count must be at least 1")
        return cross_section_entropy + self._k_b * np.log(window_count)
    
    def trajectory_probability(
        self,
        attractor_size: int,
        config_space_size: float,
        k_coordinated: int = 1,
    ) -> float:
        """
        Probability of k spatially separated oscillators converging to attractor.
        
        P_k ~ (|A|/|C|)^k = (|A|/Ω^N)^k
        
        This vanishes exponentially in N for |A|/Ω^N < 1.
        
        Args:
            attractor_size: Size of attractor subset |A|
            config_space_size: Size of configuration space |C| = Ω^N
            k_coordinated: Number of oscillators that must coordinate
            
        Returns:
            Probability of coordinated convergence
        """
        if attractor_size > config_space_size:
            raise ValueError("Attractor cannot exceed configuration space")
        ratio = attractor_size / config_space_size
        return ratio ** k_coordinated

