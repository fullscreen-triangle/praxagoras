"""
Cell population dynamics.

Models populations of cells using the S-entropy sliding window
representation. This enables efficient modeling of large cell
populations (10^13 to 10^16 cells) without explicit simulation
of each individual cell.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator
import math

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.entropy import SEntropyCoordinate
from praxagoras.core.config_space import ConfigurationSpace
from praxagoras.cells.abstract_cell import AbstractCell, CrossSection2D
from praxagoras.cells.sliding_window import SlidingWindow, WindowEnsemble


@dataclass
class CellPopulation:
    """
    Population of cells represented via S-entropy windows.
    
    Instead of simulating each cell, the population is represented
    by a distribution over S-entropy space. This captures the
    essential statistics for disease probability calculations.
    """
    
    n_cells: int
    representative_cells: list[AbstractCell]
    window_ensemble: WindowEnsemble | None = None
    
    def __post_init__(self) -> None:
        """Initialize window ensemble from representative cells."""
        if self.window_ensemble is None and self.representative_cells:
            self.window_ensemble = WindowEnsemble.from_cells(self.representative_cells)
    
    @property
    def log_configuration_space(self) -> float:
        """
        Log of configuration space size.
        
        This is the key quantity for Peto's paradox:
        larger populations have larger configuration spaces.
        """
        if self.representative_cells:
            # Use oscillator count from first cell
            n_osc = self.representative_cells[0].oscillators.n_oscillators
            omega = self.representative_cells[0].oscillators.states_per_oscillator
            # Scale by number of cells
            return self.n_cells * n_osc * math.log(omega)
        return self.n_cells * math.log(100)  # Default estimate
    
    @property
    def trajectory_space_size(self) -> float:
        """
        Effective size of trajectory space.
        
        This grows exponentially with cell count, diluting the
        probability of pathological trajectories.
        """
        if self.window_ensemble:
            return math.exp(self.window_ensemble.configuration_space_log_size)
        return math.exp(self.log_configuration_space)
    
    def pathological_probability(
        self,
        attractor_log_size: float,
        k_cells_required: int = 1,
    ) -> float:
        """
        Probability of pathological trajectory convergence.
        
        P ~ (|A|/|C|)^k = exp(k × (ln|A| - ln|C|))
        
        For large populations, |C| >> |A| so P → 0.
        """
        log_prob = k_cells_required * (attractor_log_size - self.log_configuration_space)
        if log_prob < -700:
            return 0.0
        return math.exp(log_prob)
    
    def expected_pathological_cells(
        self,
        single_cell_prob: float,
    ) -> float:
        """
        Expected number of pathological cells.
        
        E[n_path] = N × p_single
        
        But p_single decreases with N, so this may be sublinear.
        """
        # Account for trajectory dilution
        dilution_factor = 1.0 / (1 + math.log(self.n_cells))
        return self.n_cells * single_cell_prob * dilution_factor
    
    def s_coordinate_distribution(
        self,
        n_samples: int = 1000,
        rng: np.random.Generator | None = None,
    ) -> NDArray[np.float64]:
        """
        Sample S-entropy coordinates from population.
        
        Returns array of shape (n_samples, 3) with [s_k, s_t, s_e].
        """
        if rng is None:
            rng = np.random.default_rng()
        
        samples = np.zeros((n_samples, 3))
        
        if self.window_ensemble and self.window_ensemble.windows:
            # Sample from window ensemble
            for i in range(n_samples):
                window = rng.choice(self.window_ensemble.windows)
                coord = window.sample_position(rng)
                samples[i] = coord.as_array
        else:
            # Sample from representative cells
            for i in range(n_samples):
                cell_idx = rng.integers(0, len(self.representative_cells))
                coord = self.representative_cells[cell_idx].s_coordinate
                # Add noise to represent population variation
                noise = rng.normal(0, 0.1, size=3)
                samples[i] = np.abs(coord.as_array + noise)
        
        return samples
    
    @classmethod
    def create_organism(
        cls,
        n_cells: int,
        n_representative: int = 100,
        rng: np.random.Generator | None = None,
    ) -> CellPopulation:
        """
        Create cell population for an organism.
        
        Args:
            n_cells: Total number of cells
            n_representative: Number of representative cells to simulate
            rng: Random generator
        """
        if rng is None:
            rng = np.random.default_rng()
        
        cells = [
            AbstractCell.create_typical(rng=rng)
            for _ in range(n_representative)
        ]
        
        return cls(
            n_cells=n_cells,
            representative_cells=cells,
        )


@dataclass
class PopulationDynamics:
    """
    Dynamics of a cell population over time.
    
    Tracks population-level statistics and their evolution,
    including division, death, and trajectory deviation.
    """
    
    population: CellPopulation
    division_rate: float = 0.1  # per day
    death_rate: float = 0.1  # per day
    reset_period: float = 1.0  # days (cell cycle)
    
    @property
    def critical_reset_period(self) -> float:
        """
        Critical reset period τ_c ∝ N^{-1/4}.
        
        Larger populations have smaller τ_c, putting them
        naturally in the error-dilution regime.
        """
        n = self.population.n_cells
        return n ** -0.25
    
    @property
    def in_error_dilution_regime(self) -> bool:
        """Check if population is in error-dilution regime."""
        return self.reset_period > self.critical_reset_period
    
    def step(self, dt: float, rng: np.random.Generator | None = None) -> None:
        """
        Advance population dynamics by time dt.
        
        Updates representative cells and handles division/death.
        """
        if rng is None:
            rng = np.random.default_rng()
        
        # Advance each representative cell
        for cell in self.population.representative_cells:
            cell.step(dt)
        
        # Population-level updates would go here
        # (birth, death, etc. - simplified for now)
    
    def evolve(
        self,
        duration: float,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> Iterator[dict[str, float]]:
        """
        Evolve population, yielding statistics at each step.
        
        Yields dict with:
        - mean_s_k, mean_s_t, mean_s_e: Mean S-coordinates
        - coherence: Global phase coherence
        - pathological_prob: Estimated pathological probability
        """
        if rng is None:
            rng = np.random.default_rng()
        
        n_steps = int(duration / dt)
        for step in range(n_steps):
            self.step(dt, rng)
            
            # Compute statistics
            if self.population.window_ensemble:
                mean_coord = self.population.window_ensemble.mean_coordinate()
            elif self.population.representative_cells:
                coords = [c.s_coordinate for c in self.population.representative_cells]
                mean_coord = SEntropyCoordinate(
                    s_k=np.mean([c.s_k for c in coords]),
                    s_t=np.mean([c.s_t for c in coords]),
                    s_e=np.mean([c.s_e for c in coords]),
                )
            else:
                mean_coord = SEntropyCoordinate.ground_state()
            
            # Coherence from representative cells
            if self.population.representative_cells:
                coherence = np.mean([
                    c.oscillators.synchronization
                    for c in self.population.representative_cells
                ])
            else:
                coherence = 0.0
            
            yield {
                "step": step,
                "time": step * dt,
                "mean_s_k": mean_coord.s_k,
                "mean_s_t": mean_coord.s_t,
                "mean_s_e": mean_coord.s_e,
                "coherence": coherence,
                "pathological_prob": self.population.pathological_probability(10),  # ln|A| = 10
            }
    
    def compare_organisms(
        self,
        cell_counts: dict[str, int],
    ) -> dict[str, float]:
        """
        Compare pathological probabilities across organisms.
        
        Demonstrates the Peto's paradox resolution:
        pathological probability does not scale with cell count.
        
        Args:
            cell_counts: Dict mapping organism name to cell count
            
        Returns:
            Dict mapping organism name to pathological probability
        """
        results = {}
        for name, n_cells in cell_counts.items():
            pop = CellPopulation.create_organism(n_cells, n_representative=10)
            # Use fixed attractor size
            prob = pop.pathological_probability(attractor_log_size=10)
            results[name] = prob
        return results

