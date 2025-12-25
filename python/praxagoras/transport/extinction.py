"""
Partition extinction and dissipationless states.

Implements the partition extinction theorem: when carriers become
categorically unified through phase-locking, partition operations
become undefined, leading to discontinuous transitions to
dissipationless transport states.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable
import math

import numpy as np
from numpy.typing import NDArray


class DissipationlessState(Enum):
    """Types of dissipationless transport states."""
    
    NORMAL = "normal"  # Normal dissipative transport
    SUPERCONDUCTING = "superconducting"  # Zero electrical resistance
    SUPERFLUID = "superfluid"  # Zero viscosity
    BEC = "bec"  # Bose-Einstein condensate
    PHASE_LOCKED = "phase_locked"  # Generic phase-locked state


@dataclass
class PartitionExtinction:
    """
    Models the extinction of partition operations.
    
    When carriers become categorically unified through phase-locking,
    partition operations become undefined. This leads to:
    - Superconductivity (electrical carriers)
    - Superfluidity (momentum carriers)
    - BEC (bosonic particles)
    
    The transition is discontinuous (not a crossover).
    """
    
    carrier_count: int
    phase_coherence: float  # r ∈ [0, 1]
    critical_coherence: float = 0.99  # Threshold for extinction
    temperature: float = 300.0  # Kelvin
    
    @property
    def partition_defined(self) -> bool:
        """Check if partition operations are still defined."""
        return self.phase_coherence < self.critical_coherence
    
    @property
    def state(self) -> DissipationlessState:
        """Current transport state."""
        if self.partition_defined:
            return DissipationlessState.NORMAL
        else:
            return DissipationlessState.PHASE_LOCKED
    
    @property
    def order_parameter(self) -> float:
        """
        Order parameter for the transition.
        
        Ψ = 0 in normal state
        Ψ > 0 in ordered (dissipationless) state
        """
        if self.partition_defined:
            return 0.0
        return self.phase_coherence - self.critical_coherence
    
    @property
    def dissipation_factor(self) -> float:
        """
        Factor by which dissipation is reduced.
        
        0 in dissipationless state
        1 in normal state
        """
        if not self.partition_defined:
            return 0.0
        
        # Smooth decrease as coherence approaches critical
        margin = self.critical_coherence - self.phase_coherence
        if margin <= 0:
            return 0.0
        return min(1.0, margin / (1 - self.critical_coherence))
    
    def critical_temperature(self, coupling_energy: float) -> float:
        """
        Estimate critical temperature for transition.
        
        T_c ∝ coupling_energy / k_B
        """
        k_b = 1.380649e-23
        return coupling_energy / k_b
    
    def is_below_tc(self, coupling_energy: float) -> bool:
        """Check if temperature is below critical."""
        t_c = self.critical_temperature(coupling_energy)
        return self.temperature < t_c
    
    def gap_energy(self, coupling_energy: float) -> float:
        """
        Energy gap in the ordered state.
        
        Δ = 0 above T_c
        Δ > 0 below T_c
        """
        t_c = self.critical_temperature(coupling_energy)
        if self.temperature >= t_c:
            return 0.0
        
        # BCS-like temperature dependence
        reduced_t = self.temperature / t_c
        return coupling_energy * math.sqrt(1 - reduced_t)
    
    def coherence_length(self, velocity: float) -> float:
        """
        Coherence length of the ordered state.
        
        ξ = ℏv_F / (π Δ)
        """
        hbar = 1.054571817e-34
        gap = self.gap_energy(1e-21)  # Typical coupling energy
        if gap == 0:
            return float("inf")
        return hbar * velocity / (math.pi * gap)
    
    def update_coherence(self, new_coherence: float) -> None:
        """Update phase coherence and check for transition."""
        old_state = self.state
        self.phase_coherence = max(0.0, min(1.0, new_coherence))
        new_state = self.state
        
        # Transition is discontinuous
        if old_state != new_state:
            # Could emit event or log transition
            pass


@dataclass
class CategoricalUnification:
    """
    Models the unification of carriers into a single categorical state.
    
    When carriers become indistinguishable in categorical space,
    they form a unified state where partition is undefined.
    """
    
    n_carriers: int
    categorical_spread: float  # Spread in S-entropy space
    
    @property
    def is_unified(self) -> bool:
        """Check if carriers are categorically unified."""
        # Unified when spread is negligible compared to n_carriers
        threshold = 1.0 / math.sqrt(self.n_carriers)
        return self.categorical_spread < threshold
    
    @property
    def unification_degree(self) -> float:
        """
        Degree of categorical unification.
        
        1 = perfectly unified
        0 = maximally spread
        """
        threshold = 1.0 / math.sqrt(self.n_carriers)
        if self.categorical_spread >= threshold:
            return 0.0
        return 1 - self.categorical_spread / threshold
    
    def partition_probability(self, n_partitions: int) -> float:
        """
        Probability that partition operation succeeds.
        
        Approaches 0 as carriers unify.
        """
        if self.is_unified:
            return 0.0
        
        # Probability decreases with unification
        return (1 - self.unification_degree) ** n_partitions
    
    @classmethod
    def from_phase_distribution(
        cls,
        phases: NDArray[np.float64],
    ) -> CategoricalUnification:
        """Create from distribution of carrier phases."""
        n_carriers = len(phases)
        
        # Compute circular spread
        cos_mean = np.mean(np.cos(phases))
        sin_mean = np.mean(np.sin(phases))
        r = math.sqrt(cos_mean**2 + sin_mean**2)
        
        # Spread is inversely related to r
        spread = 1 - r
        
        return cls(n_carriers=n_carriers, categorical_spread=spread)

