"""
Categorical aperture selection.

Implements the framework where topological structures in phase-lock
network space permit molecular passage based on configurational
compatibility, not kinetics. This achieves catalysis through
zero Shannon information processing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import math

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.entropy import SEntropyCoordinate


@dataclass
class CategoricalAperture:
    """
    A categorical aperture that permits passage based on configuration.
    
    The aperture is defined by:
    - A categorical signature (S-entropy bounds)
    - A selectivity (how sharply it discriminates)
    
    Molecules pass if their categorical signature matches the aperture.
    """
    
    center: SEntropyCoordinate
    selectivity: float = 1.0  # Higher = sharper selection
    
    @property
    def categorical_richness(self) -> float:
        """
        Categorical richness R of this aperture.
        
        Higher R means more states accessible through this aperture.
        Hub proteins have R > 10^5.
        """
        # R scales with the inverse of selectivity
        return 1.0 / (self.selectivity + 1e-10)
    
    def passage_probability(self, molecule_coord: SEntropyCoordinate) -> float:
        """
        Probability of molecule passing through aperture.
        
        Based on categorical distance from aperture center.
        """
        distance = self.center.distance_to(molecule_coord)
        # Gaussian-like selection
        return math.exp(-self.selectivity * distance ** 2)
    
    def matches(self, molecule_coord: SEntropyCoordinate, threshold: float = 0.5) -> bool:
        """Check if molecule matches this aperture."""
        return self.passage_probability(molecule_coord) > threshold
    
    def turnover_rate(self, passage_prob: float, attempt_frequency: float) -> float:
        """
        Effective turnover rate k_cat.
        
        Reinterpreted as categorical distance traversed per unit time.
        k_cat = ν × P_passage
        
        where ν is the attempt frequency.
        """
        return passage_prob * attempt_frequency


@dataclass
class ApertureSelector:
    """
    Selector that routes molecules through categorical apertures.
    
    Implements catalysis as geometric aperture selection rather than
    temporal acceleration. The catalyst provides an aperture that
    only compatible configurations can pass through.
    """
    
    apertures: list[CategoricalAperture]
    
    def select_aperture(
        self,
        molecule_coord: SEntropyCoordinate,
    ) -> tuple[int, float] | None:
        """
        Find the best matching aperture for a molecule.
        
        Returns (aperture_index, passage_probability) or None if no match.
        """
        best_idx = -1
        best_prob = 0.0
        
        for i, aperture in enumerate(self.apertures):
            prob = aperture.passage_probability(molecule_coord)
            if prob > best_prob:
                best_prob = prob
                best_idx = i
        
        if best_idx < 0 or best_prob < 0.01:
            return None
        
        return (best_idx, best_prob)
    
    def total_passage_probability(
        self,
        molecule_coord: SEntropyCoordinate,
    ) -> float:
        """
        Total probability of passage through any aperture.
        
        Assumes independent apertures (sum of probabilities bounded by 1).
        """
        total = sum(
            ap.passage_probability(molecule_coord)
            for ap in self.apertures
        )
        return min(1.0, total)
    
    def selectivity_profile(
        self,
        coord_range: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Compute selectivity profile over coordinate range.
        
        Returns probability of passage at each coordinate.
        """
        probs = np.zeros(len(coord_range))
        for i, s in enumerate(coord_range):
            coord = SEntropyCoordinate(s_k=s, s_t=0, s_e=0)
            probs[i] = self.total_passage_probability(coord)
        return probs
    
    @classmethod
    def create_enzyme_like(
        cls,
        active_site_coord: SEntropyCoordinate,
        substrate_selectivity: float = 10.0,
        n_apertures: int = 1,
    ) -> ApertureSelector:
        """
        Create enzyme-like aperture selector.
        
        Enzymes have high selectivity (narrow apertures) for specific
        substrate configurations.
        """
        apertures = [
            CategoricalAperture(
                center=active_site_coord,
                selectivity=substrate_selectivity,
            )
            for _ in range(n_apertures)
        ]
        return cls(apertures=apertures)
    
    @classmethod
    def create_hub_protein(
        cls,
        center_coord: SEntropyCoordinate,
        n_interaction_sites: int = 100,
        selectivity_range: tuple[float, float] = (0.1, 1.0),
        rng: np.random.Generator | None = None,
    ) -> ApertureSelector:
        """
        Create hub protein with many low-selectivity apertures.
        
        Hub proteins (R > 10^5) have many interaction partners
        and thus many accessible apertures.
        """
        if rng is None:
            rng = np.random.default_rng()
        
        apertures = []
        for _ in range(n_interaction_sites):
            # Vary center slightly around main coordinate
            offset = SEntropyCoordinate(
                s_k=rng.normal(0, 0.1),
                s_t=rng.normal(0, 0.1),
                s_e=rng.normal(0, 0.1),
            )
            center = center_coord + offset
            center = SEntropyCoordinate(
                s_k=max(0, center.s_k),
                s_t=max(0, center.s_t),
                s_e=max(0, center.s_e),
            )
            
            selectivity = rng.uniform(*selectivity_range)
            apertures.append(CategoricalAperture(center=center, selectivity=selectivity))
        
        return cls(apertures=apertures)


@dataclass
class ApertureCascade:
    """
    Cascade of aperture selectors for multi-step processes.
    
    Models pathways where a molecule must pass through multiple
    sequential apertures (e.g., metabolic pathways, signaling cascades).
    """
    
    selectors: list[ApertureSelector]
    
    @property
    def n_steps(self) -> int:
        """Number of steps in the cascade."""
        return len(self.selectors)
    
    def pathway_probability(
        self,
        molecule_coords: list[SEntropyCoordinate],
    ) -> float:
        """
        Probability of completing entire pathway.
        
        Assumes the molecule transforms at each step, with
        molecule_coords[i] being the coordinate after step i-1.
        """
        if len(molecule_coords) != len(self.selectors):
            raise ValueError("Must provide coordinate for each step")
        
        prob = 1.0
        for selector, coord in zip(self.selectors, molecule_coords, strict=True):
            step_prob = selector.total_passage_probability(coord)
            prob *= step_prob
        
        return prob
    
    def bottleneck_step(
        self,
        molecule_coords: list[SEntropyCoordinate],
    ) -> int:
        """
        Find the rate-limiting step in the cascade.
        
        Returns index of step with lowest passage probability.
        """
        min_prob = 1.0
        min_idx = 0
        
        for i, (selector, coord) in enumerate(
            zip(self.selectors, molecule_coords, strict=True)
        ):
            prob = selector.total_passage_probability(coord)
            if prob < min_prob:
                min_prob = prob
                min_idx = i
        
        return min_idx

