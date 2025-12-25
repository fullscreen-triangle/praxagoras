"""
Coupling matrices and phase-locking mechanisms.

Implements the coupling structure between oscillators that
enables phase-locking and collective synchronization.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np
from numpy.typing import NDArray
from scipy import sparse


class CouplingTopology(Enum):
    """Common coupling topologies."""
    
    ALL_TO_ALL = "all_to_all"
    NEAREST_NEIGHBOR = "nearest_neighbor"
    SMALL_WORLD = "small_world"
    RANDOM = "random"


@dataclass
class CouplingMatrix:
    """
    Coupling matrix K_ij between oscillators.
    
    The coupling determines phase dynamics:
    dφ_i/dt = ω_i + Σ_j K_ij sin(φ_j - φ_i)
    """
    
    matrix: NDArray[np.float64]
    
    def __post_init__(self) -> None:
        """Validate matrix shape."""
        if self.matrix.ndim != 2:
            raise ValueError("Coupling matrix must be 2D")
        if self.matrix.shape[0] != self.matrix.shape[1]:
            raise ValueError("Coupling matrix must be square")
    
    @property
    def n_oscillators(self) -> int:
        """Number of oscillators."""
        return self.matrix.shape[0]
    
    @property
    def mean_coupling(self) -> float:
        """Mean coupling strength."""
        return float(np.mean(self.matrix))
    
    @property
    def is_symmetric(self) -> bool:
        """Check if coupling is symmetric."""
        return np.allclose(self.matrix, self.matrix.T)
    
    def coupling_to(self, i: int) -> NDArray[np.float64]:
        """Get coupling from all oscillators to oscillator i."""
        return self.matrix[:, i]
    
    def coupling_from(self, i: int) -> NDArray[np.float64]:
        """Get coupling from oscillator i to all others."""
        return self.matrix[i, :]
    
    def spectral_gap(self) -> float:
        """
        Spectral gap of the coupling matrix.
        
        Larger gap indicates faster synchronization.
        """
        eigenvalues = np.linalg.eigvalsh(self.matrix)
        sorted_eigs = np.sort(eigenvalues)[::-1]
        if len(sorted_eigs) < 2:
            return 0.0
        return float(sorted_eigs[0] - sorted_eigs[1])
    
    @classmethod
    def all_to_all(cls, n: int, strength: float = 1.0) -> CouplingMatrix:
        """Create all-to-all coupling with given strength."""
        matrix = np.full((n, n), strength / n)
        np.fill_diagonal(matrix, 0)
        return cls(matrix=matrix)
    
    @classmethod
    def nearest_neighbor(
        cls,
        n: int,
        strength: float = 1.0,
        periodic: bool = True,
    ) -> CouplingMatrix:
        """Create nearest-neighbor coupling on a ring."""
        matrix = np.zeros((n, n))
        for i in range(n):
            j_left = (i - 1) % n if periodic else max(0, i - 1)
            j_right = (i + 1) % n if periodic else min(n - 1, i + 1)
            
            if j_left != i:
                matrix[j_left, i] = strength / 2
            if j_right != i:
                matrix[j_right, i] = strength / 2
        
        return cls(matrix=matrix)
    
    @classmethod
    def random_sparse(
        cls,
        n: int,
        density: float = 0.1,
        strength: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> CouplingMatrix:
        """Create sparse random coupling."""
        if rng is None:
            rng = np.random.default_rng()
        
        mask = rng.random((n, n)) < density
        np.fill_diagonal(mask, False)
        
        matrix = np.where(mask, strength / (n * density), 0.0)
        return cls(matrix=matrix)


@dataclass
class PhaseLocker:
    """
    Phase-locking detector and maintenance.
    
    Phase-locking occurs when oscillators maintain fixed phase
    relationships despite frequency differences. This is the
    basis for categorical aperture selection.
    """
    
    threshold: float = 0.9  # r threshold for "locked"
    window_size: int = 100  # Time steps to average over
    _history: list[float] | None = None
    
    def __post_init__(self) -> None:
        """Initialize history."""
        self._history = []
    
    @property
    def history(self) -> list[float]:
        """Synchronization history."""
        if self._history is None:
            self._history = []
        return self._history
    
    def update(self, synchronization: float) -> None:
        """Record new synchronization value."""
        self.history.append(synchronization)
        if len(self.history) > self.window_size:
            self.history.pop(0)
    
    @property
    def is_locked(self) -> bool:
        """Check if currently phase-locked."""
        if len(self.history) < self.window_size // 2:
            return False
        return np.mean(self.history) > self.threshold
    
    @property
    def lock_stability(self) -> float:
        """
        Stability of phase lock.
        
        1.0 = perfectly stable lock
        0.0 = no lock
        """
        if not self.history:
            return 0.0
        mean_r = np.mean(self.history)
        std_r = np.std(self.history)
        
        if mean_r < self.threshold:
            return 0.0
        
        # Stability is high when mean is high and std is low
        return float(mean_r * (1 - std_r))
    
    def time_to_lock(self, history: list[float]) -> int | None:
        """
        Find first index where sustained lock occurs.
        
        Returns None if lock never achieved.
        """
        n = len(history)
        half_window = self.window_size // 2
        
        for i in range(half_window, n - half_window):
            window = history[i - half_window : i + half_window]
            if np.mean(window) > self.threshold:
                return i
        
        return None
    
    @staticmethod
    def phase_difference(phi1: float, phi2: float) -> float:
        """
        Compute phase difference wrapped to [-π, π).
        """
        diff = (phi1 - phi2) % (2 * math.pi)
        if diff > math.pi:
            diff -= 2 * math.pi
        return diff
    
    @staticmethod
    def pairwise_locking(phases: NDArray[np.float64], threshold: float = 0.1) -> float:
        """
        Fraction of oscillator pairs that are phase-locked.
        
        Two oscillators are locked if their phase difference
        has low variance over time.
        """
        n = len(phases)
        if n < 2:
            return 1.0
        
        # Compute all pairwise phase differences
        diffs = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                diffs[i, j] = abs(PhaseLocker.phase_difference(phases[i], phases[j]))
        
        # Count pairs with small phase difference
        locked_pairs = np.sum(diffs < threshold)
        total_pairs = n * (n - 1) // 2
        
        return locked_pairs / total_pairs if total_pairs > 0 else 1.0

