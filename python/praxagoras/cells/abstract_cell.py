"""
Abstract cell model without explicit membrane.

A cell is represented as an abstract boundary in S-entropy space.
The boundary is defined by categorical constraints, not physical
membrane dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator
import math

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.entropy import SEntropyCoordinate, SEntropy
from praxagoras.core.config_space import ConfigurationSpace
from praxagoras.categorical.completion import CategoricalCompletion, HierarchicalCompletion
from praxagoras.oscillators.network import OscillatorNetwork


@dataclass
class CellBoundary:
    """
    Abstract boundary defining a cell in S-entropy space.
    
    Unlike physical membranes, this boundary is defined by categorical
    constraints that determine what is "inside" vs "outside" the cell.
    """
    
    center: SEntropyCoordinate
    radius: float  # Characteristic size in S-entropy space
    categorical_depth: int = 5  # Hierarchical levels
    
    def contains(self, coord: SEntropyCoordinate) -> bool:
        """Check if coordinate is inside the cell boundary."""
        return self.center.distance_to(coord) < self.radius
    
    def distance_to_boundary(self, coord: SEntropyCoordinate) -> float:
        """Distance from coordinate to boundary (negative if inside)."""
        return self.center.distance_to(coord) - self.radius
    
    @property
    def volume(self) -> float:
        """Volume in S-entropy space (3D sphere)."""
        return (4/3) * math.pi * self.radius ** 3
    
    @property
    def surface_area(self) -> float:
        """Surface area in S-entropy space."""
        return 4 * math.pi * self.radius ** 2
    
    def expand(self, factor: float) -> CellBoundary:
        """Return expanded boundary."""
        return CellBoundary(
            center=self.center,
            radius=self.radius * factor,
            categorical_depth=self.categorical_depth,
        )


@dataclass
class AbstractCell:
    """
    Abstract cell without explicit membrane dynamics.
    
    The cell is defined by:
    - A boundary in S-entropy space
    - An oscillator network representing internal dynamics
    - A hierarchical categorical completion state
    
    This model enables representation of any cell using a 2D cross-section
    extended by S-entropy sliding windows.
    """
    
    boundary: CellBoundary
    oscillators: OscillatorNetwork
    completion: HierarchicalCompletion
    _s_entropy: SEntropy = field(default_factory=SEntropy, repr=False)
    
    @property
    def s_coordinate(self) -> SEntropyCoordinate:
        """Current S-entropy coordinate of the cell."""
        return self.oscillators.s_entropy_coordinate()
    
    @property
    def is_viable(self) -> bool:
        """
        Check if cell is viable.
        
        A cell is viable if:
        - Its S-coordinate is within boundary
        - It has sufficient hierarchical completion
        """
        in_boundary = self.boundary.contains(self.s_coordinate)
        has_completion = self.completion.is_living
        return in_boundary and has_completion
    
    @property
    def categorical_state(self) -> int:
        """Current categorical state (from oscillator configuration)."""
        config = self.oscillators.configuration
        # Hash configuration to get state
        return hash(config.states) % 1000000
    
    def step(self, dt: float) -> None:
        """Advance cell dynamics by time dt."""
        self.oscillators.step(dt)
        
        # Update completion based on synchronization
        sync = self.oscillators.synchronization
        for level in self.completion.levels:
            level.update_phase_lock(sync)
    
    def evolve(self, duration: float, dt: float) -> Iterator[SEntropyCoordinate]:
        """
        Evolve cell, yielding S-coordinates.
        
        Args:
            duration: Total evolution time
            dt: Time step
            
        Yields:
            S-entropy coordinate at each step
        """
        n_steps = int(duration / dt)
        for _ in range(n_steps):
            self.step(dt)
            yield self.s_coordinate
    
    def can_interact_with(self, other: AbstractCell, threshold: float = 0.5) -> bool:
        """
        Check if two cells can interact.
        
        Interaction requires sufficient S-entropy overlap.
        """
        distance = self.s_coordinate.distance_to(other.s_coordinate)
        overlap_radius = self.boundary.radius + other.boundary.radius
        return distance < overlap_radius * threshold
    
    def trajectory_deviation(self, reference: AbstractCell) -> float:
        """
        Compute trajectory deviation from reference cell.
        
        This is the key quantity for Peto's paradox resolution:
        larger systems have more possible trajectories, diluting
        pathological convergence probability.
        """
        return self.s_coordinate.distance_to(reference.s_coordinate)
    
    @classmethod
    def create_typical(
        cls,
        n_oscillators: int = 1000,
        states_per_oscillator: int = 100,
        categorical_levels: int = 5,
        rng: np.random.Generator | None = None,
    ) -> AbstractCell:
        """
        Create a typical eukaryotic cell model.
        
        Args:
            n_oscillators: Number of internal oscillators
            states_per_oscillator: States per oscillator
            categorical_levels: Hierarchical depth
            rng: Random generator
        """
        if rng is None:
            rng = np.random.default_rng()
        
        # Create oscillator network
        oscillators = OscillatorNetwork.create_uniform(
            n_oscillators=n_oscillators,
            mean_frequency=2 * math.pi * 1.0,  # 1 Hz base
            frequency_spread=0.1 * 2 * math.pi,
            states_per_oscillator=states_per_oscillator,
            rng=rng,
        )
        
        # Create hierarchical completion
        completion = HierarchicalCompletion.create_eukaryotic()
        
        # Initial S-coordinate from oscillators
        initial_coord = oscillators.s_entropy_coordinate()
        
        # Boundary centered on initial state
        boundary = CellBoundary(
            center=initial_coord,
            radius=1.0,  # Characteristic S-entropy radius
            categorical_depth=categorical_levels,
        )
        
        return cls(
            boundary=boundary,
            oscillators=oscillators,
            completion=completion,
        )


@dataclass
class CrossSection2D:
    """
    2D cross-section of a cell in S-entropy space.
    
    This cross-section captures the essential dynamics and can be
    extended using S-sliding windows to represent the full cell
    and all other cells in the population.
    """
    
    s_k: float  # Knowledge entropy coordinate
    s_t: float  # Temporal entropy coordinate
    # Evolution entropy is the "depth" dimension handled by sliding windows
    
    @property
    def as_array(self) -> NDArray[np.float64]:
        """Convert to numpy array."""
        return np.array([self.s_k, self.s_t])
    
    def to_full_coordinate(self, s_e: float) -> SEntropyCoordinate:
        """Extend to full 3D S-entropy coordinate."""
        return SEntropyCoordinate(s_k=self.s_k, s_t=self.s_t, s_e=s_e)
    
    @classmethod
    def from_cell(cls, cell: AbstractCell) -> CrossSection2D:
        """Extract 2D cross-section from cell."""
        coord = cell.s_coordinate
        return cls(s_k=coord.s_k, s_t=coord.s_t)
    
    def distance_to(self, other: CrossSection2D) -> float:
        """Distance in the 2D cross-section plane."""
        return float(np.linalg.norm(self.as_array - other.as_array))

