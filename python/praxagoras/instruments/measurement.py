"""
Categorical measurement framework.

Implements the measurement process for categorical instruments,
including spatial-independent prediction and triangular amplification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import time
import math

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.entropy import SEntropyCoordinate
from praxagoras.instruments.categorical import CategoricalInstrument


@dataclass
class MeasurementResult:
    """
    Result of a categorical measurement.
    
    Contains the measured value along with metadata about
    the measurement process.
    """
    
    value: float
    coordinate: SEntropyCoordinate
    instrument_name: str
    timestamp: float = field(default_factory=time.time)
    uncertainty: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    
    @property
    def age(self) -> float:
        """Time since measurement in seconds."""
        return time.time() - self.timestamp
    
    def is_compatible_with(self, other: MeasurementResult, tolerance: float = 0.1) -> bool:
        """Check if two measurements are compatible within tolerance."""
        return abs(self.value - other.value) < tolerance * (self.uncertainty + other.uncertainty + 1)
    
    def combine_with(self, other: MeasurementResult) -> MeasurementResult:
        """
        Combine two measurements (weighted average).
        
        Weights inversely proportional to uncertainty.
        """
        if self.uncertainty == 0 and other.uncertainty == 0:
            # Equal weight
            new_value = (self.value + other.value) / 2
            new_uncertainty = 0.0
        else:
            w1 = 1 / (self.uncertainty + 1e-10)
            w2 = 1 / (other.uncertainty + 1e-10)
            new_value = (w1 * self.value + w2 * other.value) / (w1 + w2)
            new_uncertainty = 1 / math.sqrt(w1 + w2)
        
        # Mean coordinate
        new_coord = SEntropyCoordinate(
            s_k=(self.coordinate.s_k + other.coordinate.s_k) / 2,
            s_t=(self.coordinate.s_t + other.coordinate.s_t) / 2,
            s_e=(self.coordinate.s_e + other.coordinate.s_e) / 2,
        )
        
        return MeasurementResult(
            value=new_value,
            coordinate=new_coord,
            instrument_name=f"{self.instrument_name}+{other.instrument_name}",
            uncertainty=new_uncertainty,
            metadata={"combined_from": [self.metadata, other.metadata]},
        )


@dataclass
class CategoricalMeasurement:
    """
    Categorical measurement process.
    
    Implements:
    - Spatial-independent prediction (no physical propagation needed)
    - Triangular amplification (recursive categorical references)
    - Zero quantum backaction (through categorical distance measurement)
    """
    
    instrument: CategoricalInstrument
    history: list[MeasurementResult] = field(default_factory=list)
    
    def measure(
        self,
        target: SEntropyCoordinate,
        rng: np.random.Generator | None = None,
    ) -> MeasurementResult:
        """
        Perform categorical measurement.
        
        The measurement is spatial-independent: it can predict
        categorical states across arbitrary spatial separations.
        """
        if rng is None:
            rng = np.random.default_rng()
        
        value = self.instrument.measure(target, rng)
        
        result = MeasurementResult(
            value=value,
            coordinate=target,
            instrument_name=self.instrument.name,
            uncertainty=self.instrument.measurement_noise,
        )
        
        self.history.append(result)
        return result
    
    def predict_at_distance(
        self,
        reference: SEntropyCoordinate,
        target: SEntropyCoordinate,
    ) -> float:
        """
        Predict value at target from reference measurement.
        
        This is spatial-independent prediction: the prediction
        depends only on categorical distance, not physical distance.
        """
        # First measure reference
        ref_result = self.measure(reference)
        
        # Categorical distance
        cat_dist = reference.categorical_distance(target)
        
        # Prediction based on categorical relationship
        # Value changes proportionally to categorical distance
        predicted = ref_result.value * math.exp(-cat_dist)
        
        return predicted
    
    def triangular_amplification(
        self,
        targets: list[SEntropyCoordinate],
        depth: int = 3,
    ) -> list[MeasurementResult]:
        """
        Perform triangular amplification.
        
        Uses recursive categorical references to exponentially
        speed up information access. Each level of the triangle
        references the level below.
        
        Args:
            targets: Coordinates to measure
            depth: Recursion depth for amplification
            
        Returns:
            Amplified measurement results
        """
        if not targets:
            return []
        
        if depth == 0:
            # Base case: direct measurement
            return [self.measure(t) for t in targets]
        
        # Split targets into groups
        n_groups = min(3, len(targets))
        group_size = len(targets) // n_groups
        
        results = []
        for i in range(n_groups):
            start = i * group_size
            end = start + group_size if i < n_groups - 1 else len(targets)
            group = targets[start:end]
            
            # Recursively amplify each group
            group_results = self.triangular_amplification(group, depth - 1)
            
            # Combine group results
            if group_results:
                combined = group_results[0]
                for r in group_results[1:]:
                    combined = combined.combine_with(r)
                results.append(combined)
        
        return results
    
    def batch_measure(
        self,
        targets: list[SEntropyCoordinate],
        rng: np.random.Generator | None = None,
    ) -> list[MeasurementResult]:
        """
        Measure multiple targets in batch.
        
        Returns list of results in same order as targets.
        """
        return [self.measure(t, rng) for t in targets]
    
    def mean_value(self) -> float:
        """Mean value from measurement history."""
        if not self.history:
            return 0.0
        return sum(r.value for r in self.history) / len(self.history)
    
    def variance(self) -> float:
        """Variance of measurement history."""
        if len(self.history) < 2:
            return 0.0
        mean = self.mean_value()
        return sum((r.value - mean) ** 2 for r in self.history) / len(self.history)


@dataclass 
class SpatialIndependentPredictor:
    """
    Predictor that works across arbitrary spatial separations.
    
    Based on the mathematical independence of spatial and
    categorical distance in S-entropy space.
    """
    
    measurement: CategoricalMeasurement
    reference_library: dict[int, MeasurementResult] = field(default_factory=dict)
    
    def add_reference(self, key: int, coord: SEntropyCoordinate) -> None:
        """Add reference measurement to library."""
        result = self.measurement.measure(coord)
        self.reference_library[key] = result
    
    def predict(
        self,
        target: SEntropyCoordinate,
        use_nearest_reference: bool = True,
    ) -> float:
        """
        Predict value at target using reference library.
        
        No physical propagation is needed - prediction works
        across any spatial separation.
        """
        if not self.reference_library:
            # No references - direct measurement
            return self.measurement.measure(target).value
        
        if use_nearest_reference:
            # Find nearest reference in categorical space
            min_dist = float("inf")
            best_ref = None
            
            for result in self.reference_library.values():
                dist = result.coordinate.categorical_distance(target)
                if dist < min_dist:
                    min_dist = dist
                    best_ref = result
            
            if best_ref is None:
                return 0.0
            
            # Predict from nearest reference
            return best_ref.value * math.exp(-min_dist)
        else:
            # Weight all references
            total_weight = 0.0
            weighted_sum = 0.0
            
            for result in self.reference_library.values():
                dist = result.coordinate.categorical_distance(target)
                weight = math.exp(-dist)
                weighted_sum += weight * result.value
                total_weight += weight
            
            if total_weight == 0:
                return 0.0
            return weighted_sum / total_weight
    
    def prediction_uncertainty(self, target: SEntropyCoordinate) -> float:
        """
        Estimate prediction uncertainty.
        
        Uncertainty increases with categorical distance to references.
        """
        if not self.reference_library:
            return float("inf")
        
        min_dist = min(
            r.coordinate.categorical_distance(target)
            for r in self.reference_library.values()
        )
        
        # Uncertainty scales with distance
        base_uncertainty = self.measurement.instrument.measurement_noise
        return base_uncertainty * (1 + min_dist)

