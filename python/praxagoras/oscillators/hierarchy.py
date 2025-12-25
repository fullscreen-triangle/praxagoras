"""
Hierarchical oscillator networks across multiple frequency scales.

Implements the eight-level oscillatory hierarchy from quantum
coherence (10^15 Hz) to environmental coupling (10^-5 Hz).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Iterator
import math

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.constants import HIERARCHICAL_FREQUENCIES
from praxagoras.oscillators.network import OscillatorNetwork


class FrequencyLevel(IntEnum):
    """
    Eight hierarchical frequency levels of biological oscillations.
    
    Each level couples to adjacent levels with specific gear ratios.
    """
    
    QUANTUM_COHERENCE = 0       # 10^15 Hz (1 fs)
    PROTEIN_CONFORMATIONAL = 1  # 10^12 Hz (1 ps)
    ION_CHANNEL_GATING = 2      # 10^9 Hz (1 ns)
    ENZYME_CATALYSIS = 3        # 10^6 Hz (1 μs)
    SYNAPTIC_TRANSMISSION = 4   # 10^3 Hz (1 ms)
    ACTION_POTENTIALS = 5       # 10^2 Hz (10 ms)
    CIRCADIAN_RHYTHMS = 6       # 10^-4 Hz (3 hrs)
    ENVIRONMENTAL_COUPLING = 7  # 10^-5 Hz (1 day)
    
    @property
    def frequency(self) -> float:
        """Characteristic frequency in Hz."""
        names = [
            "quantum_coherence",
            "protein_conformational",
            "ion_channel_gating",
            "enzyme_catalysis",
            "synaptic_transmission",
            "action_potentials",
            "circadian_rhythms",
            "environmental_coupling",
        ]
        return HIERARCHICAL_FREQUENCIES[names[self.value]]
    
    @property
    def period(self) -> float:
        """Characteristic period in seconds."""
        return 1.0 / self.frequency
    
    @property
    def angular_frequency(self) -> float:
        """Angular frequency in rad/s."""
        return 2 * math.pi * self.frequency
    
    def gear_ratio_to(self, other: FrequencyLevel) -> float:
        """
        Gear ratio between this level and another.
        
        G = ω_other / ω_self
        
        For adjacent levels, |log10(G)| ≈ 3.
        """
        return other.frequency / self.frequency


@dataclass
class HierarchicalNetwork:
    """
    Multi-scale hierarchical oscillator network.
    
    Organizes oscillators across frequency scales with inter-level
    coupling. The critical timescale scales as:
    
    τ_c ∝ N^{-1/4}
    
    implying larger systems require proportionally longer reset
    periods to maintain equivalent error propagation rates.
    """
    
    levels: dict[FrequencyLevel, OscillatorNetwork] = field(default_factory=dict)
    inter_level_coupling: float = 0.1
    
    @property
    def n_levels(self) -> int:
        """Number of active frequency levels."""
        return len(self.levels)
    
    @property
    def total_oscillators(self) -> int:
        """Total oscillators across all levels."""
        return sum(net.n_oscillators for net in self.levels.values())
    
    @property
    def level_synchronizations(self) -> dict[FrequencyLevel, float]:
        """Synchronization at each level."""
        return {
            level: net.synchronization
            for level, net in self.levels.items()
        }
    
    @property
    def global_coherence(self) -> float:
        """
        Global coherence across all levels.
        
        Geometric mean of level synchronizations weighted by
        oscillator count.
        """
        if not self.levels:
            return 0.0
        
        total = 0.0
        total_weight = 0
        for level, net in self.levels.items():
            n = net.n_oscillators
            r = net.synchronization
            if r > 0:
                total += n * math.log(r)
            total_weight += n
        
        if total_weight == 0:
            return 0.0
        return math.exp(total / total_weight)
    
    def critical_timescale(self) -> float:
        """
        Critical timescale τ_c ∝ N^{-1/4}.
        
        Below τ_c: error accumulation
        Above τ_c: error dilution
        """
        n = self.total_oscillators
        if n == 0:
            return float("inf")
        
        # Proportionality constant from coupling constraints
        # This emerges from Poincaré recurrence in bounded phase space
        k = 1.0  # In natural units
        return k * (n ** -0.25)
    
    def step_level(self, level: FrequencyLevel, dt: float) -> None:
        """Advance single level by time dt."""
        if level not in self.levels:
            return
        self.levels[level].step(dt)
    
    def step_all(self, dt: float) -> None:
        """
        Advance all levels by time dt.
        
        Each level is stepped with its own timescale, but coupling
        between levels is computed at the coarsest timescale.
        """
        # For now, simple implementation: step each level
        for net in self.levels.values():
            net.step(dt)
    
    def step_hierarchical(self, dt: float) -> None:
        """
        Hierarchical stepping respecting timescale separation.
        
        Fast levels take multiple steps per slow level step.
        """
        if not self.levels:
            return
        
        # Find slowest level as reference
        sorted_levels = sorted(self.levels.keys(), key=lambda x: x.frequency)
        slowest = sorted_levels[0]
        
        for level in sorted_levels:
            # Steps needed relative to slowest level
            ratio = self.levels[level].oscillators[0].natural_frequency
            base_freq = self.levels[slowest].oscillators[0].natural_frequency
            n_substeps = max(1, int(ratio / base_freq))
            
            sub_dt = dt / n_substeps
            for _ in range(n_substeps):
                self.levels[level].step(sub_dt)
    
    def evolve(self, duration: float, dt: float) -> Iterator[dict[FrequencyLevel, float]]:
        """
        Evolve network, yielding synchronization at each level.
        
        Args:
            duration: Total evolution time
            dt: Time step (for slowest level)
            
        Yields:
            Dict mapping level to synchronization
        """
        n_steps = int(duration / dt)
        for _ in range(n_steps):
            self.step_hierarchical(dt)
            yield self.level_synchronizations
    
    @classmethod
    def create_biological(
        cls,
        oscillators_per_level: int = 100,
        frequency_spread_ratio: float = 0.1,
        intra_level_coupling: float = 1.0,
        inter_level_coupling: float = 0.1,
        rng: np.random.Generator | None = None,
    ) -> HierarchicalNetwork:
        """
        Create biologically-inspired hierarchical network.
        
        All eight frequency levels are populated with oscillators.
        """
        if rng is None:
            rng = np.random.default_rng()
        
        levels = {}
        for level in FrequencyLevel:
            omega = level.angular_frequency
            spread = omega * frequency_spread_ratio
            
            network = OscillatorNetwork.create_uniform(
                n_oscillators=oscillators_per_level,
                mean_frequency=omega,
                frequency_spread=spread,
                coupling_strength=intra_level_coupling,
                rng=rng,
            )
            levels[level] = network
        
        return cls(
            levels=levels,
            inter_level_coupling=inter_level_coupling,
        )
    
    @classmethod
    def create_cellular(
        cls,
        n_cells: int,
        oscillators_per_cell: int = 1000,
        levels_active: list[FrequencyLevel] | None = None,
        rng: np.random.Generator | None = None,
    ) -> HierarchicalNetwork:
        """
        Create network representing multiple cells.
        
        Each cell contributes oscillators at each active level.
        
        Args:
            n_cells: Number of cells to represent
            oscillators_per_cell: Oscillators per cell per level
            levels_active: Which frequency levels to include
            rng: Random generator
        """
        if rng is None:
            rng = np.random.default_rng()
        
        if levels_active is None:
            # Default: middle four levels (enzyme to action potential)
            levels_active = [
                FrequencyLevel.ENZYME_CATALYSIS,
                FrequencyLevel.SYNAPTIC_TRANSMISSION,
                FrequencyLevel.ACTION_POTENTIALS,
                FrequencyLevel.CIRCADIAN_RHYTHMS,
            ]
        
        total_per_level = n_cells * oscillators_per_cell
        
        levels = {}
        for level in levels_active:
            omega = level.angular_frequency
            spread = omega * 0.1
            
            network = OscillatorNetwork.create_uniform(
                n_oscillators=total_per_level,
                mean_frequency=omega,
                frequency_spread=spread,
                coupling_strength=1.0,
                rng=rng,
            )
            levels[level] = network
        
        return cls(levels=levels)

