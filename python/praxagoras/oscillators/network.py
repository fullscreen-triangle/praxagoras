"""
Coupled oscillator network implementation.

Implements networks of phase-coupled oscillators that explore
configuration space through their collective dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator
import math

import numpy as np
from numpy.typing import NDArray
from numba import jit

from praxagoras.core.config_space import Configuration, ConfigurationSpace
from praxagoras.core.entropy import SEntropyCoordinate


@dataclass
class Oscillator:
    """
    A single oscillator in the network.
    
    Each oscillator has:
    - A natural frequency ω_0
    - A current phase φ ∈ [0, 2π)
    - A discrete state index σ ∈ {0, 1, ..., Ω-1}
    """
    
    natural_frequency: float  # ω_0 in rad/s
    phase: float = 0.0  # φ in radians
    state: int = 0  # Discrete state σ
    index: int = 0  # Position in network
    
    def __post_init__(self) -> None:
        """Normalize phase to [0, 2π)."""
        self.phase = self.phase % (2 * math.pi)
    
    def advance(self, dt: float) -> None:
        """Advance oscillator by time dt without coupling."""
        self.phase = (self.phase + self.natural_frequency * dt) % (2 * math.pi)
    
    def discretize_state(self, n_states: int) -> None:
        """Update discrete state from continuous phase."""
        # Map phase [0, 2π) to state [0, n_states)
        self.state = int(self.phase / (2 * math.pi) * n_states) % n_states
    
    @property
    def as_complex(self) -> complex:
        """Represent as complex exponential e^{iφ}."""
        return complex(math.cos(self.phase), math.sin(self.phase))


@dataclass
class OscillatorNetwork:
    """
    Network of coupled oscillators.
    
    The network explores a configuration space C = S^N where:
    - N is the number of oscillators
    - S = {0, 1, ..., Ω-1} is the state space per oscillator
    
    Dynamics are governed by Kuramoto-like coupling:
    dφ_i/dt = ω_i + Σ_j K_ij sin(φ_j - φ_i)
    """
    
    oscillators: list[Oscillator]
    coupling_strength: float = 1.0
    states_per_oscillator: int = 100
    _config_space: ConfigurationSpace | None = field(default=None, repr=False)
    
    def __post_init__(self) -> None:
        """Initialize configuration space."""
        self._config_space = ConfigurationSpace(
            n_oscillators=len(self.oscillators),
            states_per_oscillator=self.states_per_oscillator,
        )
    
    @property
    def n_oscillators(self) -> int:
        """Number of oscillators N."""
        return len(self.oscillators)
    
    @property
    def config_space(self) -> ConfigurationSpace:
        """The configuration space of the network."""
        if self._config_space is None:
            self._config_space = ConfigurationSpace(
                n_oscillators=self.n_oscillators,
                states_per_oscillator=self.states_per_oscillator,
            )
        return self._config_space
    
    @property
    def phases(self) -> NDArray[np.float64]:
        """Array of all oscillator phases."""
        return np.array([osc.phase for osc in self.oscillators])
    
    @phases.setter
    def phases(self, values: NDArray[np.float64]) -> None:
        """Set all oscillator phases."""
        for osc, phi in zip(self.oscillators, values, strict=True):
            osc.phase = float(phi) % (2 * math.pi)
    
    @property
    def frequencies(self) -> NDArray[np.float64]:
        """Array of natural frequencies."""
        return np.array([osc.natural_frequency for osc in self.oscillators])
    
    @property
    def configuration(self) -> Configuration:
        """Current discrete configuration."""
        for osc in self.oscillators:
            osc.discretize_state(self.states_per_oscillator)
        return Configuration(tuple(osc.state for osc in self.oscillators))
    
    @property
    def order_parameter(self) -> complex:
        """
        Kuramoto order parameter r·e^{iψ}.
        
        r = 1 indicates perfect synchronization.
        r = 0 indicates complete incoherence.
        """
        z = sum(osc.as_complex for osc in self.oscillators) / self.n_oscillators
        return z
    
    @property
    def synchronization(self) -> float:
        """Synchronization magnitude r ∈ [0, 1]."""
        return abs(self.order_parameter)
    
    def step(self, dt: float) -> None:
        """
        Advance network by time dt using Kuramoto dynamics.
        
        dφ_i/dt = ω_i + (K/N) Σ_j sin(φ_j - φ_i)
        """
        phases = self.phases
        new_phases = _kuramoto_step(
            phases,
            self.frequencies,
            self.coupling_strength,
            dt,
        )
        self.phases = new_phases
    
    def evolve(self, duration: float, dt: float) -> Iterator[Configuration]:
        """
        Evolve network for given duration, yielding configurations.
        
        Args:
            duration: Total evolution time
            dt: Time step
            
        Yields:
            Configuration at each time step
        """
        n_steps = int(duration / dt)
        for _ in range(n_steps):
            self.step(dt)
            yield self.configuration
    
    def s_entropy_coordinate(self) -> SEntropyCoordinate:
        """
        Compute current S-entropy coordinate of the network.
        
        - S_k: From synchronization (low sync = high knowledge entropy)
        - S_t: From phase variance (temporal spread)
        - S_e: From configuration distance to reference
        """
        r = self.synchronization
        phases = self.phases
        
        # Knowledge entropy: inversely related to synchronization
        s_k = -math.log(r + 1e-10)  # Avoid log(0)
        
        # Temporal entropy: circular variance of phases
        cos_mean = np.mean(np.cos(phases))
        sin_mean = np.mean(np.sin(phases))
        circular_var = 1 - math.sqrt(cos_mean**2 + sin_mean**2)
        s_t = circular_var
        
        # Evolution entropy: variance of phases
        s_e = float(np.var(phases))
        
        return SEntropyCoordinate(s_k=s_k, s_t=s_t, s_e=s_e)
    
    @classmethod
    def create_uniform(
        cls,
        n_oscillators: int,
        mean_frequency: float,
        frequency_spread: float = 0.0,
        states_per_oscillator: int = 100,
        coupling_strength: float = 1.0,
        rng: np.random.Generator | None = None,
    ) -> OscillatorNetwork:
        """
        Create network with uniform frequency distribution.
        
        Args:
            n_oscillators: Number of oscillators
            mean_frequency: Mean natural frequency (rad/s)
            frequency_spread: Half-width of uniform distribution
            states_per_oscillator: Discrete states per oscillator
            coupling_strength: Coupling parameter K
            rng: Random generator
        """
        if rng is None:
            rng = np.random.default_rng()
        
        frequencies = rng.uniform(
            mean_frequency - frequency_spread,
            mean_frequency + frequency_spread,
            size=n_oscillators,
        )
        phases = rng.uniform(0, 2 * math.pi, size=n_oscillators)
        
        oscillators = [
            Oscillator(
                natural_frequency=float(freq),
                phase=float(phi),
                index=i,
            )
            for i, (freq, phi) in enumerate(zip(frequencies, phases, strict=True))
        ]
        
        return cls(
            oscillators=oscillators,
            coupling_strength=coupling_strength,
            states_per_oscillator=states_per_oscillator,
        )


@jit(nopython=True, cache=True)
def _kuramoto_step(
    phases: NDArray[np.float64],
    frequencies: NDArray[np.float64],
    coupling: float,
    dt: float,
) -> NDArray[np.float64]:
    """
    Numba-accelerated Kuramoto step.
    
    dφ_i/dt = ω_i + (K/N) Σ_j sin(φ_j - φ_i)
    """
    n = len(phases)
    k_over_n = coupling / n
    
    # Compute coupling term for each oscillator
    dphi = np.zeros(n)
    for i in range(n):
        coupling_sum = 0.0
        for j in range(n):
            coupling_sum += np.sin(phases[j] - phases[i])
        dphi[i] = frequencies[i] + k_over_n * coupling_sum
    
    # Euler step
    new_phases = phases + dphi * dt
    
    # Wrap to [0, 2π)
    return new_phases % (2 * np.pi)

