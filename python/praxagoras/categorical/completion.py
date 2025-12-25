"""
Categorical completion mechanisms.

Implements the fundamental partition-oscillation-category equivalence:
    S = k_B M ln n

Categorical completion is the process by which a system reaches a
stable categorical state through oscillatory dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Self
import math

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.entropy import SEntropy, SEntropyCoordinate
from praxagoras.core.constants import BOLTZMANN_CONSTANT


class CompletionState(Enum):
    """States of categorical completion."""
    
    INCOMPLETE = "incomplete"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    LOCKED = "locked"  # Stable completion with phase-lock


@dataclass
class CategoricalCompletion:
    """
    Tracks categorical completion of a system.
    
    Completion occurs when the system's oscillatory dynamics
    converge to a stable categorical configuration. The entropy
    of the completed state follows S = k_B M ln n.
    """
    
    n_categories: int
    n_partitions: int = 0
    current_category: int = 0
    phase_lock_strength: float = 0.0
    _entropy_calc: SEntropy | None = None
    
    def __post_init__(self) -> None:
        """Initialize entropy calculator."""
        self._entropy_calc = SEntropy(k_b=1.0)  # Natural units
    
    @property
    def entropy(self) -> float:
        """Current entropy S = k_B M ln n."""
        if self._entropy_calc is None:
            self._entropy_calc = SEntropy(k_b=1.0)
        return self._entropy_calc.partition_entropy(self.n_partitions, self.n_categories)
    
    @property
    def state(self) -> CompletionState:
        """Current completion state."""
        if self.n_partitions == 0:
            return CompletionState.INCOMPLETE
        if self.phase_lock_strength > 0.9:
            return CompletionState.LOCKED
        if self.phase_lock_strength > 0.5:
            return CompletionState.COMPLETED
        return CompletionState.IN_PROGRESS
    
    @property
    def is_complete(self) -> bool:
        """Check if categorically complete."""
        return self.state in (CompletionState.COMPLETED, CompletionState.LOCKED)
    
    def partition_once(self, category: int) -> None:
        """
        Apply one partition operation.
        
        Args:
            category: Result of partition (0 to n_categories-1)
        """
        if not (0 <= category < self.n_categories):
            raise ValueError(f"Category must be in [0, {self.n_categories})")
        self.current_category = category
        self.n_partitions += 1
    
    def update_phase_lock(self, strength: float) -> None:
        """Update phase-lock strength from oscillator network."""
        self.phase_lock_strength = max(0.0, min(1.0, strength))
    
    def categorical_distance(self, other: CategoricalCompletion) -> float:
        """
        Distance between two categorical completions.
        
        Based on entropy difference and category mismatch.
        """
        entropy_diff = abs(self.entropy - other.entropy)
        category_match = 1.0 if self.current_category == other.current_category else 0.0
        return entropy_diff + (1 - category_match)
    
    def copy(self) -> CategoricalCompletion:
        """Create a copy of this completion state."""
        return CategoricalCompletion(
            n_categories=self.n_categories,
            n_partitions=self.n_partitions,
            current_category=self.current_category,
            phase_lock_strength=self.phase_lock_strength,
        )


@dataclass
class CategoricalSpace:
    """
    Space of categorical completions.
    
    Represents the M-dimensional category space where each dimension
    corresponds to a partition operation outcome.
    """
    
    n_categories: int
    n_dimensions: int  # M partitions
    
    @property
    def log_volume(self) -> float:
        """Log of space volume: ln(n^M) = M ln n."""
        return self.n_dimensions * math.log(self.n_categories)
    
    @property
    def entropy_capacity(self) -> float:
        """Maximum entropy capacity S_max = k_B M ln n."""
        return BOLTZMANN_CONSTANT * self.log_volume
    
    def contains(self, completion: CategoricalCompletion) -> bool:
        """Check if completion is in this space."""
        return (
            completion.n_categories == self.n_categories
            and completion.n_partitions <= self.n_dimensions
        )
    
    def random_completion(
        self,
        rng: np.random.Generator | None = None,
    ) -> CategoricalCompletion:
        """Generate random categorical completion in this space."""
        if rng is None:
            rng = np.random.default_rng()
        
        completion = CategoricalCompletion(n_categories=self.n_categories)
        for _ in range(self.n_dimensions):
            category = rng.integers(0, self.n_categories)
            completion.partition_once(category)
        
        return completion
    
    def enumeration_fraction(self, subset_size: int) -> float:
        """
        Fraction of space covered by subset of given size.
        
        Returns subset_size / n^M.
        """
        log_frac = math.log(subset_size) - self.log_volume
        if log_frac < -700:
            return 0.0
        return math.exp(log_frac)


@dataclass
class HierarchicalCompletion:
    """
    Hierarchical categorical completion across multiple levels.
    
    Life is defined as recursive state transitions across multiple
    organizational levels. Categorical depth distinguishes living
    from non-living systems:
    - Viruses: 1 level
    - Prokaryotes: 2-3 levels
    - Eukaryotes: 5-7 levels
    """
    
    levels: list[CategoricalCompletion]
    
    @property
    def depth(self) -> int:
        """Number of hierarchical levels (categorical depth)."""
        return len(self.levels)
    
    @property
    def total_entropy(self) -> float:
        """Total entropy across all levels."""
        return sum(level.entropy for level in self.levels)
    
    @property
    def is_living(self) -> bool:
        """
        Check if system meets living criteria.
        
        Requires at least 2 levels of categorical completion.
        """
        complete_levels = sum(1 for level in self.levels if level.is_complete)
        return complete_levels >= 2
    
    @property
    def global_coherence(self) -> float:
        """
        Global coherence across levels.
        
        Geometric mean of phase-lock strengths.
        """
        if not self.levels:
            return 0.0
        
        product = 1.0
        for level in self.levels:
            product *= max(0.01, level.phase_lock_strength)
        
        return product ** (1.0 / len(self.levels))
    
    @classmethod
    def create_eukaryotic(
        cls,
        n_categories_per_level: list[int] | None = None,
    ) -> HierarchicalCompletion:
        """
        Create hierarchical completion for eukaryotic cell.
        
        Default: 5 levels with increasing categorical richness.
        """
        if n_categories_per_level is None:
            n_categories_per_level = [10, 100, 1000, 10000, 100000]
        
        levels = [
            CategoricalCompletion(n_categories=n)
            for n in n_categories_per_level
        ]
        
        return cls(levels=levels)

