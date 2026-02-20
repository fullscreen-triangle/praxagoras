"""
Cardinal coordinate transformation for DNA sequences.

Maps nucleotides to cardinal directions:
    A -> North (+y)
    T -> South (-y)
    G -> East (+x)
    C -> West (-x)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray


# Cardinal direction mapping
CARDINAL_MAP = {
    'A': np.array([0, 1]),    # North
    'T': np.array([0, -1]),   # South
    'G': np.array([1, 0]),    # East
    'C': np.array([-1, 0]),   # West
    'a': np.array([0, 1]),
    't': np.array([0, -1]),
    'g': np.array([1, 0]),
    'c': np.array([-1, 0]),
}

# Complement mapping for reverse complement
COMPLEMENT = {
    'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G',
    'a': 't', 't': 'a', 'g': 'c', 'c': 'g',
}


@dataclass
class DNATrajectory:
    """Result of cardinal coordinate transformation."""
    
    sequence: str
    trajectory: NDArray[np.float64]  # Shape: (n+1, 2)
    displacements: NDArray[np.float64]  # Shape: (n, 2)
    
    @property
    def length(self) -> int:
        """Sequence length."""
        return len(self.sequence)
    
    @property
    def endpoint(self) -> NDArray[np.float64]:
        """Final position in coordinate space."""
        return self.trajectory[-1]
    
    @property
    def net_displacement(self) -> NDArray[np.float64]:
        """Net displacement from origin."""
        return self.trajectory[-1] - self.trajectory[0]
    
    @property
    def total_distance(self) -> float:
        """Total path length (always equals sequence length for unit steps)."""
        return float(self.length)
    
    @property
    def end_to_end_distance(self) -> float:
        """Euclidean distance from start to end."""
        return float(np.linalg.norm(self.net_displacement))
    
    @property
    def gc_content(self) -> float:
        """GC content fraction."""
        gc = sum(1 for b in self.sequence if b.upper() in ('G', 'C'))
        return gc / self.length if self.length > 0 else 0.0
    
    @property
    def at_content(self) -> float:
        """AT content fraction."""
        return 1.0 - self.gc_content
    
    def x_displacement(self) -> float:
        """Net x-displacement (G - C count)."""
        return float(self.net_displacement[0])
    
    def y_displacement(self) -> float:
        """Net y-displacement (A - T count)."""
        return float(self.net_displacement[1])


class CardinalTransform:
    """
    Cardinal coordinate transformation for DNA sequences.
    
    Converts DNA sequences into 2D coordinate trajectories using:
        A -> North (+y)
        T -> South (-y)
        G -> East (+x)
        C -> West (-x)
    """
    
    def __init__(self, handle_unknown: str = 'skip'):
        """
        Initialize transformer.
        
        Args:
            handle_unknown: How to handle non-ATGC characters.
                'skip': Skip unknown characters
                'error': Raise ValueError
                'zero': Treat as zero displacement
        """
        self.handle_unknown = handle_unknown
    
    def transform(self, sequence: str) -> DNATrajectory:
        """
        Transform DNA sequence to coordinate trajectory.
        
        Args:
            sequence: DNA sequence string (A, T, G, C)
            
        Returns:
            DNATrajectory with trajectory and metadata
        """
        # Filter or validate sequence
        if self.handle_unknown == 'skip':
            clean_seq = ''.join(b for b in sequence if b.upper() in 'ATGC')
        elif self.handle_unknown == 'error':
            for i, b in enumerate(sequence):
                if b.upper() not in 'ATGC':
                    raise ValueError(f"Invalid nucleotide '{b}' at position {i}")
            clean_seq = sequence
        else:  # 'zero'
            clean_seq = sequence
        
        n = len(clean_seq)
        
        # Compute displacements
        displacements = np.zeros((n, 2), dtype=np.float64)
        for i, base in enumerate(clean_seq):
            if base in CARDINAL_MAP:
                displacements[i] = CARDINAL_MAP[base]
            # else: remains zero
        
        # Compute trajectory (cumulative sum with origin at 0,0)
        trajectory = np.zeros((n + 1, 2), dtype=np.float64)
        trajectory[1:] = np.cumsum(displacements, axis=0)
        
        return DNATrajectory(
            sequence=clean_seq,
            trajectory=trajectory,
            displacements=displacements
        )
    
    def reverse_complement(self, sequence: str) -> str:
        """
        Compute reverse complement of DNA sequence.
        
        Args:
            sequence: DNA sequence
            
        Returns:
            Reverse complement sequence
        """
        comp = [COMPLEMENT.get(b, b) for b in sequence]
        return ''.join(reversed(comp))
    
    def transform_dual(self, sequence: str) -> tuple[DNATrajectory, DNATrajectory]:
        """
        Transform both forward and reverse complement strands.
        
        Args:
            sequence: DNA sequence (forward strand)
            
        Returns:
            Tuple of (forward_trajectory, reverse_complement_trajectory)
        """
        forward = self.transform(sequence)
        rev_comp = self.reverse_complement(sequence)
        reverse = self.transform(rev_comp)
        
        return forward, reverse


def transform_sequence(sequence: str) -> DNATrajectory:
    """Convenience function to transform a single sequence."""
    return CardinalTransform().transform(sequence)


def transform_dual_strand(sequence: str) -> tuple[DNATrajectory, DNATrajectory]:
    """Convenience function to transform both strands."""
    return CardinalTransform().transform_dual(sequence)

