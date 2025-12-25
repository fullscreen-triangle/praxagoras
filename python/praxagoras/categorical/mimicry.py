"""
Categorical molecular mimicry.

Implements the unified theory of disease where pathogens, dysregulated
cells, or misfolded proteins adopt categorical signatures resembling
high-categorical-richness (R > 10^5) hub proteins, exploiting
oscillatory surveillance blind spots.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterator
import math

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.entropy import SEntropyCoordinate


class MimicryType(Enum):
    """Types of categorical mimicry."""
    
    PATHOGEN = "pathogen"  # Virus/bacteria mimicking host
    CANCER = "cancer"  # Dysregulated cell mimicking normal
    AUTOIMMUNE = "autoimmune"  # Self mimicking pathogen
    PRION = "prion"  # Misfolded protein mimicking normal


@dataclass
class CategoricalSignature:
    """
    Categorical signature of a molecular entity.
    
    Defined by S-entropy coordinates and categorical richness R.
    """
    
    coordinate: SEntropyCoordinate
    categorical_richness: float  # R value
    
    @property
    def is_hub(self) -> bool:
        """Check if signature indicates hub protein (R > 10^5)."""
        return self.categorical_richness > 1e5
    
    def similarity_to(self, other: CategoricalSignature) -> float:
        """
        Similarity between signatures.
        
        Based on coordinate distance and richness ratio.
        """
        coord_dist = self.coordinate.distance_to(other.coordinate)
        richness_ratio = min(self.categorical_richness, other.categorical_richness) / (
            max(self.categorical_richness, other.categorical_richness) + 1e-10
        )
        
        # Similarity is high when distance is low and richness is similar
        return richness_ratio * math.exp(-coord_dist)
    
    def mimics(self, other: CategoricalSignature, threshold: float = 0.8) -> bool:
        """Check if this signature mimics another."""
        return self.similarity_to(other) > threshold


@dataclass
class CategoricalMimicry:
    """
    Represents a mimicry relationship between molecular entities.
    
    The mimic adopts a categorical signature similar to the target,
    exploiting surveillance blind spots.
    """
    
    mimic: CategoricalSignature
    target: CategoricalSignature
    mimicry_type: MimicryType
    
    @property
    def fidelity(self) -> float:
        """
        Mimicry fidelity (similarity between mimic and target).
        """
        return self.mimic.similarity_to(self.target)
    
    @property
    def exploits_hub(self) -> bool:
        """Check if mimicry exploits hub protein blind spot."""
        return self.target.is_hub
    
    def detection_probability(self, surveillance_sensitivity: float) -> float:
        """
        Probability of surveillance detecting the mimic.
        
        Lower fidelity makes detection easier.
        Higher target categorical richness makes detection harder.
        """
        # Base detection probability inversely related to fidelity
        base_prob = 1 - self.fidelity
        
        # Hub targets reduce detection (blind spot)
        if self.target.is_hub:
            hub_factor = 1 / math.log10(self.target.categorical_richness + 1)
        else:
            hub_factor = 1.0
        
        return min(1.0, base_prob * hub_factor * surveillance_sensitivity)


@dataclass
class MimicryDetector:
    """
    Detector for categorical mimicry.
    
    Models the oscillatory surveillance system that attempts to
    distinguish self from non-self based on categorical signatures.
    """
    
    self_signatures: list[CategoricalSignature]
    sensitivity: float = 1.0
    false_positive_rate: float = 0.01
    
    def is_self(
        self,
        query: CategoricalSignature,
        threshold: float = 0.9,
    ) -> bool:
        """
        Check if query matches any self signature.
        
        Returns True if query is recognized as self.
        """
        for self_sig in self.self_signatures:
            if query.similarity_to(self_sig) > threshold:
                return True
        return False
    
    def detect_mimic(
        self,
        query: CategoricalSignature,
    ) -> tuple[bool, float]:
        """
        Attempt to detect if query is a mimic.
        
        Returns (is_detected, confidence).
        """
        # Check against all self signatures
        max_similarity = 0.0
        best_match = None
        
        for self_sig in self.self_signatures:
            sim = query.similarity_to(self_sig)
            if sim > max_similarity:
                max_similarity = sim
                best_match = self_sig
        
        if best_match is None:
            # No match at all - clearly foreign
            return (True, 1.0)
        
        # High similarity to hub proteins is suspicious
        if best_match.is_hub and max_similarity > 0.9:
            # In blind spot - harder to detect
            confidence = (1 - max_similarity) * self.sensitivity
        else:
            # Normal detection
            confidence = max(0, 1 - max_similarity) * self.sensitivity
        
        is_detected = confidence > 0.5
        return (is_detected, confidence)
    
    def scan_population(
        self,
        population: list[CategoricalSignature],
    ) -> list[tuple[int, float]]:
        """
        Scan population for potential mimics.
        
        Returns list of (index, confidence) for detected entities.
        """
        detections = []
        for i, sig in enumerate(population):
            is_detected, confidence = self.detect_mimic(sig)
            if is_detected:
                detections.append((i, confidence))
        return detections
    
    def surveillance_coverage(self) -> float:
        """
        Fraction of categorical space covered by surveillance.
        
        Based on number and richness of self signatures.
        """
        if not self.self_signatures:
            return 0.0
        
        total_coverage = 0.0
        for sig in self.self_signatures:
            # Coverage inversely related to richness (hubs have blind spots)
            if sig.is_hub:
                coverage = 1.0 / math.log10(sig.categorical_richness + 1)
            else:
                coverage = 1.0
            total_coverage += coverage
        
        # Normalize by number of signatures
        return min(1.0, total_coverage / len(self.self_signatures))


def generate_cancer_mimic(
    normal_signature: CategoricalSignature,
    mutation_strength: float = 0.1,
    rng: np.random.Generator | None = None,
) -> CategoricalMimicry:
    """
    Generate a cancer cell's categorical signature.
    
    Cancer cells accumulate mutations but must maintain enough
    similarity to normal cells to evade surveillance.
    """
    if rng is None:
        rng = np.random.default_rng()
    
    # Perturb the normal signature
    offset = SEntropyCoordinate(
        s_k=abs(rng.normal(0, mutation_strength)),
        s_t=abs(rng.normal(0, mutation_strength)),
        s_e=abs(rng.normal(0, mutation_strength)),
    )
    
    mimic_coord = normal_signature.coordinate + offset
    
    # Cancer cells often upregulate hub-like proteins
    mimic_richness = normal_signature.categorical_richness * rng.uniform(1.0, 10.0)
    
    mimic = CategoricalSignature(
        coordinate=mimic_coord,
        categorical_richness=mimic_richness,
    )
    
    return CategoricalMimicry(
        mimic=mimic,
        target=normal_signature,
        mimicry_type=MimicryType.CANCER,
    )

