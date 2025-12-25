"""
Categorical instruments.

Implements instruments that exist only during measurement and do not
require the physical medium. A spectrometer does not require light;
a thermometer does not require thermal contact. These instruments
harvest hardware processes and map them onto measurement tasks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Any
import time
import math

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.entropy import SEntropyCoordinate


class InstrumentState(Enum):
    """States of a categorical instrument."""
    
    DORMANT = "dormant"  # Not measuring, does not "exist"
    MEASURING = "measuring"  # Actively measuring, exists
    CALIBRATING = "calibrating"  # Calibration mode
    ERROR = "error"  # Error state


@dataclass
class CategoricalInstrument:
    """
    A categorical instrument for measurement.
    
    Key properties:
    - Exists only during measurement
    - Does not require physical medium (e.g., light for spectrometer)
    - Harvests hardware processes for measurement
    - Achieves zero quantum backaction through categorical distance
    
    This enables spatial-independent prediction: the ability to predict
    categorical states across arbitrary spatial separations without
    physical propagation.
    """
    
    name: str
    measurement_function: Callable[[SEntropyCoordinate], float]
    state: InstrumentState = InstrumentState.DORMANT
    calibration_offset: float = 0.0
    measurement_noise: float = 0.01
    _last_measurement_time: float | None = field(default=None, repr=False)
    
    @property
    def exists(self) -> bool:
        """
        Check if instrument currently exists.
        
        Instruments exist only during measurement.
        """
        return self.state == InstrumentState.MEASURING
    
    @property
    def time_since_measurement(self) -> float | None:
        """Time since last measurement (None if never measured)."""
        if self._last_measurement_time is None:
            return None
        return time.time() - self._last_measurement_time
    
    def measure(
        self,
        target: SEntropyCoordinate,
        rng: np.random.Generator | None = None,
    ) -> float:
        """
        Perform measurement on target S-entropy coordinate.
        
        The instrument exists only during this call.
        """
        if rng is None:
            rng = np.random.default_rng()
        
        # Instrument now exists
        self.state = InstrumentState.MEASURING
        self._last_measurement_time = time.time()
        
        try:
            # Perform measurement
            raw_value = self.measurement_function(target)
            noise = rng.normal(0, self.measurement_noise)
            result = raw_value + self.calibration_offset + noise
            return result
        finally:
            # Instrument ceases to exist
            self.state = InstrumentState.DORMANT
    
    def calibrate(self, reference: SEntropyCoordinate, expected: float) -> None:
        """
        Calibrate instrument against reference.
        
        Adjusts calibration_offset to match expected value.
        """
        self.state = InstrumentState.CALIBRATING
        try:
            measured = self.measurement_function(reference)
            self.calibration_offset = expected - measured
        finally:
            self.state = InstrumentState.DORMANT
    
    def categorical_distance_measurement(
        self,
        coord1: SEntropyCoordinate,
        coord2: SEntropyCoordinate,
    ) -> float:
        """
        Measure categorical distance between two coordinates.
        
        This measurement is independent of spatial separation.
        """
        val1 = self.measure(coord1)
        val2 = self.measure(coord2)
        return abs(val1 - val2)
    
    @classmethod
    def entropy_meter(cls) -> CategoricalInstrument:
        """Create an entropy-measuring instrument."""
        return cls(
            name="S-entropy meter",
            measurement_function=lambda c: c.total,
        )
    
    @classmethod
    def evolution_entropy_meter(cls) -> CategoricalInstrument:
        """Create instrument measuring evolution entropy."""
        return cls(
            name="Evolution entropy meter",
            measurement_function=lambda c: c.s_e,
        )
    
    @classmethod
    def categorical_thermometer(cls) -> CategoricalInstrument:
        """
        Create categorical thermometer.
        
        Measures temperature as categorical distance from ground state
        in evolution entropy space. Achieves zero quantum backaction.
        """
        ground = SEntropyCoordinate.ground_state()
        return cls(
            name="Categorical thermometer",
            measurement_function=lambda c: c.categorical_distance(ground),
        )


@dataclass
class InstrumentSuite:
    """
    Suite of categorical instruments for comprehensive measurement.
    
    Provides access to multiple measurement modalities through
    a unified interface.
    """
    
    instruments: dict[str, CategoricalInstrument] = field(default_factory=dict)
    
    def add(self, instrument: CategoricalInstrument) -> None:
        """Add instrument to suite."""
        self.instruments[instrument.name] = instrument
    
    def measure_all(
        self,
        target: SEntropyCoordinate,
        rng: np.random.Generator | None = None,
    ) -> dict[str, float]:
        """
        Measure target with all instruments.
        
        Returns dict mapping instrument name to measurement.
        """
        if rng is None:
            rng = np.random.default_rng()
        
        return {
            name: inst.measure(target, rng)
            for name, inst in self.instruments.items()
        }
    
    def active_instruments(self) -> list[str]:
        """List names of currently measuring instruments."""
        return [
            name for name, inst in self.instruments.items()
            if inst.exists
        ]
    
    @classmethod
    def create_standard(cls) -> InstrumentSuite:
        """Create suite with standard instruments."""
        suite = cls()
        suite.add(CategoricalInstrument.entropy_meter())
        suite.add(CategoricalInstrument.evolution_entropy_meter())
        suite.add(CategoricalInstrument.categorical_thermometer())
        return suite

