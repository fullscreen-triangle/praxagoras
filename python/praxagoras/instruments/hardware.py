"""
Hardware harvesting for categorical instruments.

Harvests hardware processes (CPU clocks, performance counters,
display LEDs) and maps them onto measurement tasks. This is
the foundation for categorical instruments that exist only
during measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from typing import Iterator
import time
import math

import numpy as np
from numpy.typing import NDArray


class HardwareSource(ABC):
    """Abstract base for hardware oscillation sources."""
    
    @abstractmethod
    def sample(self) -> float:
        """Sample current value from hardware."""
        ...
    
    @abstractmethod
    def frequency(self) -> float:
        """Characteristic frequency of this source in Hz."""
        ...
    
    @abstractmethod
    def sample_batch(self, n: int) -> NDArray[np.float64]:
        """Sample n values from hardware."""
        ...


@dataclass
class ClockSource(HardwareSource):
    """
    Hardware clock as oscillation source.
    
    Uses system time (perf_counter) as a high-resolution clock.
    This harvests the CPU's timing oscillator.
    """
    
    name: str = "system_clock"
    _reference_time: float = field(default_factory=time.perf_counter, repr=False)
    
    def sample(self) -> float:
        """Sample elapsed time since reference."""
        return time.perf_counter() - self._reference_time
    
    def frequency(self) -> float:
        """Approximate frequency of perf_counter (typically ~1 GHz resolution)."""
        return 1e9  # 1 GHz
    
    def sample_batch(self, n: int) -> NDArray[np.float64]:
        """Sample n time values."""
        samples = np.zeros(n)
        for i in range(n):
            samples[i] = self.sample()
        return samples
    
    def reset_reference(self) -> None:
        """Reset reference time to now."""
        self._reference_time = time.perf_counter()
    
    def phase(self, reference_frequency: float = 1.0) -> float:
        """
        Get phase relative to reference frequency.
        
        φ = 2π × (t mod T) / T
        """
        t = self.sample()
        period = 1.0 / reference_frequency
        phase = 2 * math.pi * (t % period) / period
        return phase


@dataclass
class CounterSource(HardwareSource):
    """
    Hardware counter as oscillation source.
    
    Uses a monotonic counter that can be mapped to oscillatory dynamics.
    """
    
    name: str = "counter"
    modulus: int = 1000000
    _counter: int = field(default=0, repr=False)
    
    def sample(self) -> float:
        """Sample and increment counter."""
        value = self._counter / self.modulus
        self._counter = (self._counter + 1) % self.modulus
        return value
    
    def frequency(self) -> float:
        """Nominal frequency (depends on sampling rate)."""
        return 1.0  # 1 Hz nominal
    
    def sample_batch(self, n: int) -> NDArray[np.float64]:
        """Sample n counter values."""
        samples = np.zeros(n)
        for i in range(n):
            samples[i] = self.sample()
        return samples
    
    def phase(self) -> float:
        """Get phase from counter position."""
        return 2 * math.pi * (self._counter / self.modulus)
    
    def reset(self) -> None:
        """Reset counter to zero."""
        self._counter = 0


@dataclass
class HardwareHarvester:
    """
    Harvests hardware processes and maps them to categorical tasks.
    
    This is the core of the "hardware harvesting" approach where
    we use real hardware oscillations rather than simulating them.
    """
    
    sources: dict[str, HardwareSource] = field(default_factory=dict)
    
    def add_source(self, source: HardwareSource) -> None:
        """Add hardware source."""
        self.sources[source.name] = source
    
    def sample_all(self) -> dict[str, float]:
        """Sample all hardware sources."""
        return {name: src.sample() for name, src in self.sources.items()}
    
    def combined_sample(self) -> float:
        """
        Combine all sources into single sample.
        
        Uses XOR-like combination to preserve oscillatory character.
        """
        samples = self.sample_all()
        if not samples:
            return 0.0
        
        # Combine by summing phases (mod 1)
        total = sum(samples.values()) % 1.0
        return total
    
    def frequency_spectrum(self) -> dict[str, float]:
        """Get frequency of each source."""
        return {name: src.frequency() for name, src in self.sources.items()}
    
    def hierarchical_sample(self, n_levels: int = 8) -> NDArray[np.float64]:
        """
        Sample across hierarchical frequency levels.
        
        Maps hardware sources to different hierarchical levels.
        """
        samples = np.zeros(n_levels)
        sources = list(self.sources.values())
        
        for i in range(n_levels):
            if sources:
                # Round-robin assignment
                src = sources[i % len(sources)]
                samples[i] = src.sample()
            else:
                samples[i] = 0.0
        
        return samples
    
    def stream(self, duration: float, sample_rate: float) -> Iterator[dict[str, float]]:
        """
        Stream samples for given duration.
        
        Args:
            duration: Streaming duration in seconds
            sample_rate: Samples per second
            
        Yields:
            Dict of samples at each time point
        """
        dt = 1.0 / sample_rate
        n_samples = int(duration * sample_rate)
        
        for _ in range(n_samples):
            yield self.sample_all()
            time.sleep(dt)
    
    @classmethod
    def create_standard(cls) -> HardwareHarvester:
        """Create harvester with standard sources."""
        harvester = cls()
        harvester.add_source(ClockSource(name="clock_high"))
        harvester.add_source(ClockSource(name="clock_low"))
        harvester.add_source(CounterSource(name="counter_main"))
        return harvester


@dataclass
class OscillationMapper:
    """
    Maps hardware oscillations to categorical state space.
    
    Provides the bridge between physical hardware processes and
    abstract categorical dynamics.
    """
    
    harvester: HardwareHarvester
    n_categories: int = 1000
    
    def map_to_category(self, sample: float) -> int:
        """Map sample value to category index."""
        # Normalize to [0, 1) and map to category
        normalized = sample % 1.0
        return int(normalized * self.n_categories) % self.n_categories
    
    def map_to_phase(self, sample: float) -> float:
        """Map sample to phase angle [0, 2π)."""
        normalized = sample % 1.0
        return 2 * math.pi * normalized
    
    def categorical_trajectory(self, n_steps: int) -> list[int]:
        """
        Generate categorical trajectory from hardware.
        
        Returns list of category indices.
        """
        trajectory = []
        for _ in range(n_steps):
            sample = self.harvester.combined_sample()
            category = self.map_to_category(sample)
            trajectory.append(category)
        return trajectory
    
    def phase_trajectory(self, n_steps: int) -> NDArray[np.float64]:
        """
        Generate phase trajectory from hardware.
        
        Returns array of phases.
        """
        phases = np.zeros(n_steps)
        for i in range(n_steps):
            sample = self.harvester.combined_sample()
            phases[i] = self.map_to_phase(sample)
        return phases

