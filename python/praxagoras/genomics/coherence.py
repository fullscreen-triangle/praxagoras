"""
Oscillatory coherence analysis for DNA trajectories.

Quantifies periodic structure in coordinate-space trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from .cardinal import DNATrajectory


@dataclass
class OscillatoryCoherence:
    """Result of coherence analysis."""
    
    coherence: float  # R_coh value
    dominant_frequency: float  # Most prominent frequency
    power_spectrum: NDArray[np.float64]  # Full power spectrum
    frequencies: NDArray[np.float64]  # Frequency axis
    
    @property
    def is_high_coherence(self) -> bool:
        """Whether coherence exceeds the 0.7 threshold."""
        return self.coherence > 0.7
    
    @property
    def period(self) -> float:
        """Dominant period in base pairs."""
        if self.dominant_frequency > 0:
            return 1.0 / self.dominant_frequency
        return float('inf')


class CoherenceAnalyzer:
    """
    Analyze oscillatory coherence in DNA trajectories.
    
    Computes R_coh = (power in biological frequency band) / (total power)
    """
    
    def __init__(
        self,
        f_min: float = 1/200,  # ~200 bp period
        f_max: float = 1/3,     # ~3 bp period (codon)
        nperseg: Optional[int] = None
    ):
        """
        Initialize analyzer.
        
        Args:
            f_min: Minimum frequency of interest (cycles per bp)
            f_max: Maximum frequency of interest (cycles per bp)
            nperseg: Segment length for Welch's method
        """
        self.f_min = f_min
        self.f_max = f_max
        self.nperseg = nperseg
    
    def analyze(self, trajectory: DNATrajectory) -> OscillatoryCoherence:
        """
        Compute oscillatory coherence for a trajectory.
        
        Args:
            trajectory: DNA trajectory from cardinal transformation
            
        Returns:
            OscillatoryCoherence result
        """
        # Use x and y components of trajectory
        x = trajectory.trajectory[:, 0]
        y = trajectory.trajectory[:, 1]
        
        n = len(x)
        if n < 10:
            return OscillatoryCoherence(
                coherence=0.0,
                dominant_frequency=0.0,
                power_spectrum=np.array([0.0]),
                frequencies=np.array([0.0])
            )
        
        # Segment length for Welch's method
        nperseg = self.nperseg or min(256, n // 4)
        nperseg = max(8, nperseg)
        
        # Compute power spectral density for both components
        try:
            f_x, psd_x = signal.welch(x, fs=1.0, nperseg=nperseg)
            f_y, psd_y = signal.welch(y, fs=1.0, nperseg=nperseg)
        except ValueError:
            # Fallback for very short sequences
            return OscillatoryCoherence(
                coherence=0.0,
                dominant_frequency=0.0,
                power_spectrum=np.array([0.0]),
                frequencies=np.array([0.0])
            )
        
        # Combined power spectrum
        psd = psd_x + psd_y
        frequencies = f_x
        
        # Find power in biological frequency band
        band_mask = (frequencies >= self.f_min) & (frequencies <= self.f_max)
        
        total_power = np.sum(psd)
        band_power = np.sum(psd[band_mask])
        
        # Coherence ratio
        coherence = band_power / total_power if total_power > 0 else 0.0
        
        # Dominant frequency
        if np.any(band_mask) and band_power > 0:
            band_psd = psd[band_mask]
            band_freqs = frequencies[band_mask]
            dominant_idx = np.argmax(band_psd)
            dominant_frequency = band_freqs[dominant_idx]
        else:
            dominant_frequency = 0.0
        
        return OscillatoryCoherence(
            coherence=float(coherence),
            dominant_frequency=float(dominant_frequency),
            power_spectrum=psd,
            frequencies=frequencies
        )
    
    def analyze_sequence(self, sequence: str) -> OscillatoryCoherence:
        """Convenience method to analyze a raw sequence."""
        from .cardinal import CardinalTransform
        traj = CardinalTransform().transform(sequence)
        return self.analyze(traj)


def compute_coherence(sequence: str) -> float:
    """Convenience function to get coherence value for a sequence."""
    return CoherenceAnalyzer().analyze_sequence(sequence).coherence

