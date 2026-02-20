"""
Charge analysis for DNA sequences.

Analyzes electrostatic properties of DNA based on the charge capacitor model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from .cardinal import DNATrajectory


# Physical constants
ELEMENTARY_CHARGE = 1.602176634e-19  # Coulombs
PHOSPHATE_CHARGE = -1.0  # Elementary charges per phosphate
CHARGES_PER_BP = 2.0  # Two phosphate groups per base pair


@dataclass
class ChargeProfile:
    """Electrostatic charge profile of a DNA sequence."""
    
    sequence_length: int
    total_phosphate_charge: float  # Elementary charges
    total_phosphate_coulombs: float  # Coulombs
    charge_density: float  # Charges per base pair
    
    # Trajectory-based metrics
    gc_content: float
    at_content: float
    gc_skew: float  # (G - C) / (G + C)
    at_skew: float  # (A - T) / (A + T)
    
    # Net displacement in coordinate space
    x_displacement: float  # G - C count
    y_displacement: float  # A - T count
    
    @property
    def normalized_charge(self) -> float:
        """Charge normalized by sequence length."""
        return self.total_phosphate_charge / self.sequence_length if self.sequence_length > 0 else 0.0
    
    @property
    def capacitive_energy_estimate(self) -> float:
        """
        Rough estimate of capacitive energy (Joules).
        
        Uses E ~ Q²/C with approximate cellular capacitance.
        """
        # Very rough estimate - actual value depends on chromatin structure
        Q = self.total_phosphate_coulombs
        C_approx = 1e-12  # ~1 pF approximate nuclear capacitance
        return 0.5 * Q * Q / C_approx


class ChargeAnalyzer:
    """
    Analyze electrostatic charge properties of DNA sequences.
    
    Based on the genome-as-charge-capacitor model.
    """
    
    def __init__(self):
        """Initialize analyzer."""
        pass
    
    def analyze(self, trajectory: DNATrajectory) -> ChargeProfile:
        """
        Analyze charge properties of a DNA trajectory.
        
        Args:
            trajectory: DNA trajectory from cardinal transformation
            
        Returns:
            ChargeProfile with charge metrics
        """
        seq = trajectory.sequence.upper()
        n = len(seq)
        
        if n == 0:
            return ChargeProfile(
                sequence_length=0,
                total_phosphate_charge=0.0,
                total_phosphate_coulombs=0.0,
                charge_density=0.0,
                gc_content=0.0,
                at_content=0.0,
                gc_skew=0.0,
                at_skew=0.0,
                x_displacement=0.0,
                y_displacement=0.0
            )
        
        # Count nucleotides
        n_a = seq.count('A')
        n_t = seq.count('T')
        n_g = seq.count('G')
        n_c = seq.count('C')
        
        # Total phosphate charge (negative)
        total_charge = -CHARGES_PER_BP * n  # Two phosphates per bp
        total_coulombs = total_charge * ELEMENTARY_CHARGE
        
        # Content fractions
        gc_content = (n_g + n_c) / n
        at_content = (n_a + n_t) / n
        
        # Skew calculations
        gc_sum = n_g + n_c
        at_sum = n_a + n_t
        gc_skew = (n_g - n_c) / gc_sum if gc_sum > 0 else 0.0
        at_skew = (n_a - n_t) / at_sum if at_sum > 0 else 0.0
        
        # Displacement from trajectory
        x_disp = trajectory.x_displacement()  # G - C
        y_disp = trajectory.y_displacement()  # A - T
        
        return ChargeProfile(
            sequence_length=n,
            total_phosphate_charge=total_charge,
            total_phosphate_coulombs=total_coulombs,
            charge_density=total_charge / n,
            gc_content=gc_content,
            at_content=at_content,
            gc_skew=gc_skew,
            at_skew=at_skew,
            x_displacement=x_disp,
            y_displacement=y_disp
        )
    
    def analyze_sequence(self, sequence: str) -> ChargeProfile:
        """Convenience method to analyze a raw sequence."""
        from .cardinal import CardinalTransform
        traj = CardinalTransform().transform(sequence)
        return self.analyze(traj)
    
    def compare_charges(
        self, 
        profiles: list[ChargeProfile]
    ) -> dict[str, float]:
        """
        Compare charge properties across multiple sequences.
        
        Args:
            profiles: List of ChargeProfile objects
            
        Returns:
            Statistics on charge variation
        """
        if not profiles:
            return {}
        
        # Normalized charges (per bp) - should be constant!
        norm_charges = [p.normalized_charge for p in profiles]
        
        # Content variations
        gc_contents = [p.gc_content for p in profiles]
        
        return {
            'charge_mean': float(np.mean(norm_charges)),
            'charge_std': float(np.std(norm_charges)),
            'charge_cv': float(np.std(norm_charges) / np.mean(norm_charges)) if np.mean(norm_charges) != 0 else 0.0,
            'gc_mean': float(np.mean(gc_contents)),
            'gc_std': float(np.std(gc_contents)),
            'gc_cv': float(np.std(gc_contents) / np.mean(gc_contents)) if np.mean(gc_contents) != 0 else 0.0,
        }


def analyze_charge(sequence: str) -> ChargeProfile:
    """Convenience function to analyze charge of a sequence."""
    return ChargeAnalyzer().analyze_sequence(sequence)


def charge_density(sequence: str) -> float:
    """Get charge density (charges per bp) for a sequence."""
    profile = analyze_charge(sequence)
    return profile.charge_density

