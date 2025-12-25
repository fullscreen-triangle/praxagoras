"""
Transport coefficients derived from partition dynamics.

Implements the universal form of transport coefficients related
to partition lag and coupling strength.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import math

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.partition import PartitionLag


@dataclass
class TransportCoefficient:
    """
    A transport coefficient derived from partition dynamics.
    
    Transport coefficients (diffusion, conductivity, viscosity) have
    a universal form related to partition lag and coupling strength:
    
    χ = (coupling_strength)² × partition_lag × phase_space_factor
    """
    
    name: str
    coupling_strength: float
    partition_lag: PartitionLag
    phase_space_factor: float = 1.0
    
    @property
    def value(self) -> float:
        """Compute transport coefficient value."""
        return (
            self.coupling_strength ** 2
            * self.partition_lag.lag_time
            * self.phase_space_factor
        )
    
    @property
    def entropy_production_rate(self) -> float:
        """
        Rate of entropy production during transport.
        
        dS/dt = χ × (gradient)² / T
        
        Returns coefficient part (multiply by gradient² / T).
        """
        return self.value
    
    def transport_flux(self, gradient: float) -> float:
        """
        Compute transport flux for given gradient.
        
        J = -χ × gradient
        """
        return -self.value * gradient
    
    def relaxation_time(self, length_scale: float) -> float:
        """
        Relaxation time for transport over given length scale.
        
        τ = L² / χ
        """
        if self.value == 0:
            return float("inf")
        return length_scale ** 2 / self.value
    
    @classmethod
    def diffusion(
        cls,
        particle_size: float,
        temperature: float,
        viscosity: float,
        partition_lag: PartitionLag,
    ) -> TransportCoefficient:
        """
        Create diffusion coefficient.
        
        D = k_B T / (6π η r) (Stokes-Einstein-like)
        
        Here derived from partition dynamics.
        """
        k_b = 1.380649e-23
        coupling = math.sqrt(k_b * temperature / viscosity)
        phase_factor = 1 / (6 * math.pi * particle_size)
        
        return cls(
            name="diffusion",
            coupling_strength=coupling,
            partition_lag=partition_lag,
            phase_space_factor=phase_factor,
        )
    
    @classmethod
    def conductivity(
        cls,
        carrier_density: float,
        carrier_charge: float,
        effective_mass: float,
        partition_lag: PartitionLag,
    ) -> TransportCoefficient:
        """
        Create electrical conductivity.
        
        σ = n e² τ / m (Drude-like)
        
        Here derived from partition dynamics.
        """
        coupling = carrier_charge * math.sqrt(carrier_density)
        phase_factor = 1 / effective_mass
        
        return cls(
            name="conductivity",
            coupling_strength=coupling,
            partition_lag=partition_lag,
            phase_space_factor=phase_factor,
        )


@dataclass
class UniversalTransport:
    """
    Universal transport framework from partition dynamics.
    
    All transport phenomena emerge from the same underlying
    partition dynamics, with different coupling structures.
    """
    
    partition_lag: PartitionLag
    base_coupling: float = 1.0
    
    def diffusion_coefficient(self, temperature: float) -> float:
        """
        Diffusion coefficient at given temperature.
        
        D ∝ T × τ_p
        """
        k_b = 1.380649e-23
        return k_b * temperature * self.partition_lag.lag_time * self.base_coupling
    
    def conductivity(self, carrier_density: float, charge: float, mass: float) -> float:
        """
        Electrical conductivity.
        
        σ ∝ n e² τ_p / m
        """
        return carrier_density * charge ** 2 * self.partition_lag.lag_time / mass
    
    def viscosity(self, density: float, temperature: float) -> float:
        """
        Dynamic viscosity.
        
        η ∝ ρ k_B T τ_p
        """
        k_b = 1.380649e-23
        return density * k_b * temperature * self.partition_lag.lag_time
    
    def thermal_conductivity(self, heat_capacity: float) -> float:
        """
        Thermal conductivity.
        
        κ ∝ C_v × D
        """
        d = self.diffusion_coefficient(300)  # Room temperature
        return heat_capacity * d
    
    def correlation_function(self, time: float) -> float:
        """
        Velocity autocorrelation function.
        
        C(t) = C(0) × exp(-t/τ_p)
        """
        return math.exp(-time / self.partition_lag.lag_time)
    
    def mean_free_path(self, velocity: float) -> float:
        """
        Mean free path.
        
        λ = v × τ_p
        """
        return velocity * self.partition_lag.lag_time

