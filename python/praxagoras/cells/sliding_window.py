"""
S-entropy sliding window implementation.

The sliding window technique extends a 2D cross-section along the
evolution entropy axis to represent 3D cell dynamics. This allows
a single cell model to represent all other cells through S-entropy
transformations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Callable
import math

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.entropy import SEntropyCoordinate, SEntropy
from praxagoras.cells.abstract_cell import AbstractCell, CrossSection2D, CellBoundary


@dataclass
class SlidingWindow:
    """
    S-entropy sliding window for dimensional extension.
    
    Takes a 2D cross-section and extends it along the s_e axis
    to represent the full 3D cell state. Different window positions
    correspond to different cells in the population.
    """
    
    cross_section: CrossSection2D
    s_e_min: float = 0.0
    s_e_max: float = 1.0
    n_positions: int = 100
    
    @property
    def window_positions(self) -> NDArray[np.float64]:
        """Array of s_e positions in the window."""
        return np.linspace(self.s_e_min, self.s_e_max, self.n_positions)
    
    @property
    def window_width(self) -> float:
        """Width of each window position."""
        return (self.s_e_max - self.s_e_min) / self.n_positions
    
    def coordinate_at(self, position_idx: int) -> SEntropyCoordinate:
        """Get full S-entropy coordinate at window position."""
        s_e = self.window_positions[position_idx]
        return self.cross_section.to_full_coordinate(s_e)
    
    def all_coordinates(self) -> Iterator[SEntropyCoordinate]:
        """Iterate over all coordinates in the window."""
        for s_e in self.window_positions:
            yield self.cross_section.to_full_coordinate(s_e)
    
    def entropy_contribution(self) -> float:
        """
        Entropy contribution from the sliding window.
        
        S_window = k_B ln(n_positions)
        """
        return math.log(self.n_positions)  # In natural units
    
    def overlap_with(self, other: SlidingWindow) -> float:
        """
        Fraction of overlap between two windows.
        
        Based on cross-section distance and s_e range overlap.
        """
        # Cross-section distance
        cs_dist = self.cross_section.distance_to(other.cross_section)
        cs_overlap = math.exp(-cs_dist)
        
        # s_e range overlap
        overlap_min = max(self.s_e_min, other.s_e_min)
        overlap_max = min(self.s_e_max, other.s_e_max)
        if overlap_max <= overlap_min:
            se_overlap = 0.0
        else:
            total_range = max(self.s_e_max, other.s_e_max) - min(self.s_e_min, other.s_e_min)
            se_overlap = (overlap_max - overlap_min) / total_range
        
        return cs_overlap * se_overlap
    
    def shift(self, delta_s_e: float) -> SlidingWindow:
        """Return window shifted along s_e axis."""
        return SlidingWindow(
            cross_section=self.cross_section,
            s_e_min=self.s_e_min + delta_s_e,
            s_e_max=self.s_e_max + delta_s_e,
            n_positions=self.n_positions,
        )
    
    def sample_position(self, rng: np.random.Generator | None = None) -> SEntropyCoordinate:
        """Sample random position in window."""
        if rng is None:
            rng = np.random.default_rng()
        s_e = rng.uniform(self.s_e_min, self.s_e_max)
        return self.cross_section.to_full_coordinate(s_e)


@dataclass
class WindowEnsemble:
    """
    Ensemble of sliding windows representing a cell population.
    
    Each window corresponds to a cell's S-entropy trajectory.
    The ensemble enables modeling all cells through transformations
    of a single reference cross-section.
    """
    
    windows: list[SlidingWindow]
    reference_cross_section: CrossSection2D | None = None
    
    def __post_init__(self) -> None:
        """Set reference from first window if not provided."""
        if self.reference_cross_section is None and self.windows:
            self.reference_cross_section = self.windows[0].cross_section
    
    @property
    def n_cells(self) -> int:
        """Number of cells (windows) in ensemble."""
        return len(self.windows)
    
    @property
    def total_positions(self) -> int:
        """Total number of S-entropy positions across all windows."""
        return sum(w.n_positions for w in self.windows)
    
    @property
    def configuration_space_log_size(self) -> float:
        """Log of effective configuration space size."""
        return math.log(self.total_positions)
    
    def mean_coordinate(self) -> SEntropyCoordinate:
        """Mean S-entropy coordinate across all windows."""
        if not self.windows:
            return SEntropyCoordinate.ground_state()
        
        total_s_k = 0.0
        total_s_t = 0.0
        total_s_e = 0.0
        count = 0
        
        for window in self.windows:
            for coord in window.all_coordinates():
                total_s_k += coord.s_k
                total_s_t += coord.s_t
                total_s_e += coord.s_e
                count += 1
        
        if count == 0:
            return SEntropyCoordinate.ground_state()
        
        return SEntropyCoordinate(
            s_k=total_s_k / count,
            s_t=total_s_t / count,
            s_e=total_s_e / count,
        )
    
    def coordinate_variance(self) -> SEntropyCoordinate:
        """Variance of S-entropy coordinates."""
        mean = self.mean_coordinate()
        
        var_s_k = 0.0
        var_s_t = 0.0
        var_s_e = 0.0
        count = 0
        
        for window in self.windows:
            for coord in window.all_coordinates():
                var_s_k += (coord.s_k - mean.s_k) ** 2
                var_s_t += (coord.s_t - mean.s_t) ** 2
                var_s_e += (coord.s_e - mean.s_e) ** 2
                count += 1
        
        if count == 0:
            return SEntropyCoordinate.ground_state()
        
        return SEntropyCoordinate(
            s_k=var_s_k / count,
            s_t=var_s_t / count,
            s_e=var_s_e / count,
        )
    
    def pathological_probability(self, attractor_log_size: float) -> float:
        """
        Probability of converging to pathological attractor.
        
        P ~ exp(ln|A| - ln|C|)
        """
        log_prob = attractor_log_size - self.configuration_space_log_size
        if log_prob < -700:
            return 0.0
        return math.exp(log_prob)
    
    def add_cell(
        self,
        s_e_shift: float,
        cross_section: CrossSection2D | None = None,
    ) -> None:
        """
        Add a new cell to the ensemble.
        
        If cross_section is None, uses reference with s_e shift.
        """
        if cross_section is None:
            if self.reference_cross_section is None:
                raise ValueError("No reference cross-section set")
            cross_section = self.reference_cross_section
        
        window = SlidingWindow(
            cross_section=cross_section,
            s_e_min=s_e_shift,
            s_e_max=s_e_shift + 1.0,
        )
        self.windows.append(window)
    
    @classmethod
    def create_uniform(
        cls,
        n_cells: int,
        cross_section: CrossSection2D,
        s_e_range: tuple[float, float] = (0.0, 10.0),
        rng: np.random.Generator | None = None,
    ) -> WindowEnsemble:
        """
        Create ensemble with uniformly distributed windows.
        
        Windows are distributed across the s_e range.
        """
        if rng is None:
            rng = np.random.default_rng()
        
        s_e_min, s_e_max = s_e_range
        cell_range = (s_e_max - s_e_min) / n_cells
        
        windows = []
        for i in range(n_cells):
            window_start = s_e_min + i * cell_range
            window = SlidingWindow(
                cross_section=cross_section,
                s_e_min=window_start,
                s_e_max=window_start + cell_range,
            )
            windows.append(window)
        
        return cls(
            windows=windows,
            reference_cross_section=cross_section,
        )
    
    @classmethod
    def from_cells(cls, cells: list[AbstractCell]) -> WindowEnsemble:
        """Create ensemble from list of cells."""
        windows = []
        for i, cell in enumerate(cells):
            cs = CrossSection2D.from_cell(cell)
            window = SlidingWindow(
                cross_section=cs,
                s_e_min=float(i),
                s_e_max=float(i + 1),
            )
            windows.append(window)
        
        ref = CrossSection2D.from_cell(cells[0]) if cells else None
        return cls(windows=windows, reference_cross_section=ref)

