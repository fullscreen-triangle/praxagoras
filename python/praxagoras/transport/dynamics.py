"""
Transport dynamics for carriers in S-entropy space.

Models the dynamics of carriers (particles, quasiparticles, excitations)
as they transport through S-entropy space.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator
import math

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.entropy import SEntropyCoordinate
from praxagoras.transport.coefficients import TransportCoefficient, UniversalTransport
from praxagoras.transport.extinction import PartitionExtinction, CategoricalUnification


@dataclass
class CarrierState:
    """
    State of a carrier in S-entropy space.
    
    Carriers can be electrons, phonons, ions, or any other
    transported entity.
    """
    
    coordinate: SEntropyCoordinate
    velocity: NDArray[np.float64]  # [v_k, v_t, v_e]
    mass: float = 1.0
    charge: float = 0.0
    
    @property
    def kinetic_energy(self) -> float:
        """Kinetic energy of carrier."""
        v_squared = float(np.sum(self.velocity ** 2))
        return 0.5 * self.mass * v_squared
    
    @property
    def momentum(self) -> NDArray[np.float64]:
        """Momentum vector."""
        return self.mass * self.velocity
    
    def step(self, dt: float, force: NDArray[np.float64] | None = None) -> None:
        """
        Advance carrier by time dt.
        
        Uses simple Euler integration.
        """
        if force is not None:
            # F = ma -> a = F/m
            acceleration = force / self.mass
            self.velocity = self.velocity + acceleration * dt
        
        # Update coordinate
        new_coord = SEntropyCoordinate(
            s_k=max(0, self.coordinate.s_k + self.velocity[0] * dt),
            s_t=max(0, self.coordinate.s_t + self.velocity[1] * dt),
            s_e=max(0, self.coordinate.s_e + self.velocity[2] * dt),
        )
        self.coordinate = new_coord
    
    @classmethod
    def random(
        cls,
        mean_coord: SEntropyCoordinate,
        coord_spread: float = 0.1,
        velocity_scale: float = 1.0,
        mass: float = 1.0,
        charge: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> CarrierState:
        """Create carrier with random state."""
        if rng is None:
            rng = np.random.default_rng()
        
        coord = SEntropyCoordinate(
            s_k=max(0, mean_coord.s_k + rng.normal(0, coord_spread)),
            s_t=max(0, mean_coord.s_t + rng.normal(0, coord_spread)),
            s_e=max(0, mean_coord.s_e + rng.normal(0, coord_spread)),
        )
        
        velocity = rng.normal(0, velocity_scale, size=3)
        
        return cls(
            coordinate=coord,
            velocity=velocity,
            mass=mass,
            charge=charge,
        )


@dataclass
class TransportDynamics:
    """
    Dynamics of carrier transport in S-entropy space.
    
    Combines transport coefficients with carrier dynamics
    to model transport phenomena.
    """
    
    carriers: list[CarrierState]
    transport: UniversalTransport
    extinction: PartitionExtinction | None = None
    _unification: CategoricalUnification | None = field(default=None, repr=False)
    
    def __post_init__(self) -> None:
        """Initialize extinction tracker."""
        if self.extinction is None:
            self.extinction = PartitionExtinction(
                carrier_count=len(self.carriers),
                phase_coherence=0.0,
            )
    
    @property
    def n_carriers(self) -> int:
        """Number of carriers."""
        return len(self.carriers)
    
    @property
    def mean_coordinate(self) -> SEntropyCoordinate:
        """Mean position in S-entropy space."""
        if not self.carriers:
            return SEntropyCoordinate.ground_state()
        
        mean_k = np.mean([c.coordinate.s_k for c in self.carriers])
        mean_t = np.mean([c.coordinate.s_t for c in self.carriers])
        mean_e = np.mean([c.coordinate.s_e for c in self.carriers])
        
        return SEntropyCoordinate(s_k=mean_k, s_t=mean_t, s_e=mean_e)
    
    @property
    def mean_velocity(self) -> NDArray[np.float64]:
        """Mean velocity of carriers."""
        if not self.carriers:
            return np.zeros(3)
        return np.mean([c.velocity for c in self.carriers], axis=0)
    
    @property
    def coordinate_spread(self) -> float:
        """Spread of carriers in S-entropy space."""
        if len(self.carriers) < 2:
            return 0.0
        
        coords = np.array([c.coordinate.as_array for c in self.carriers])
        return float(np.std(coords))
    
    @property
    def phase_coherence(self) -> float:
        """
        Phase coherence of carriers.
        
        Based on velocity alignment.
        """
        if len(self.carriers) < 2:
            return 1.0
        
        velocities = np.array([c.velocity for c in self.carriers])
        # Normalize velocities
        norms = np.linalg.norm(velocities, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1)
        normalized = velocities / norms
        
        # Coherence is mean alignment
        mean_dir = np.mean(normalized, axis=0)
        return float(np.linalg.norm(mean_dir))
    
    def update_extinction(self) -> None:
        """Update extinction state based on current coherence."""
        if self.extinction is not None:
            self.extinction.update_coherence(self.phase_coherence)
    
    def step(
        self,
        dt: float,
        external_force: NDArray[np.float64] | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        """
        Advance all carriers by time dt.
        
        Includes:
        - External force
        - Random thermal force
        - Dissipation (unless in extinction state)
        """
        if rng is None:
            rng = np.random.default_rng()
        
        # Check if in dissipationless state
        dissipation = 1.0
        if self.extinction is not None:
            dissipation = self.extinction.dissipation_factor
        
        for carrier in self.carriers:
            # Start with external force
            force = external_force.copy() if external_force is not None else np.zeros(3)
            
            # Add thermal noise (Langevin dynamics)
            if dissipation > 0:
                # Noise strength from fluctuation-dissipation
                noise_strength = math.sqrt(2 * dissipation * self.transport.partition_lag.lag_time)
                force += rng.normal(0, noise_strength, size=3)
                
                # Damping
                gamma = 1.0 / self.transport.partition_lag.lag_time
                force -= gamma * dissipation * carrier.velocity * carrier.mass
            
            carrier.step(dt, force)
        
        # Update extinction state
        self.update_extinction()
    
    def evolve(
        self,
        duration: float,
        dt: float,
        external_force: NDArray[np.float64] | None = None,
        rng: np.random.Generator | None = None,
    ) -> Iterator[dict[str, float]]:
        """
        Evolve carriers, yielding statistics at each step.
        
        Yields dict with:
        - mean_s_k, mean_s_t, mean_s_e: Mean coordinates
        - spread: Coordinate spread
        - coherence: Phase coherence
        - dissipation: Dissipation factor
        """
        if rng is None:
            rng = np.random.default_rng()
        
        n_steps = int(duration / dt)
        for step in range(n_steps):
            self.step(dt, external_force, rng)
            
            mean = self.mean_coordinate
            yield {
                "step": step,
                "time": step * dt,
                "mean_s_k": mean.s_k,
                "mean_s_t": mean.s_t,
                "mean_s_e": mean.s_e,
                "spread": self.coordinate_spread,
                "coherence": self.phase_coherence,
                "dissipation": self.extinction.dissipation_factor if self.extinction else 1.0,
            }
    
    def current_density(self) -> NDArray[np.float64]:
        """
        Compute current density from carrier motion.
        
        J = Σ q_i v_i
        """
        if not self.carriers:
            return np.zeros(3)
        return sum(c.charge * c.velocity for c in self.carriers)
    
    @classmethod
    def create_electron_gas(
        cls,
        n_electrons: int,
        temperature: float,
        mean_coord: SEntropyCoordinate | None = None,
        rng: np.random.Generator | None = None,
    ) -> TransportDynamics:
        """
        Create electron gas for transport simulation.
        
        Args:
            n_electrons: Number of electrons
            temperature: Temperature in Kelvin
            mean_coord: Mean position in S-entropy space
            rng: Random generator
        """
        if rng is None:
            rng = np.random.default_rng()
        
        if mean_coord is None:
            mean_coord = SEntropyCoordinate(s_k=1.0, s_t=1.0, s_e=1.0)
        
        # Thermal velocity scale
        k_b = 1.380649e-23
        m_e = 9.10938e-31
        v_thermal = math.sqrt(k_b * temperature / m_e)
        
        carriers = [
            CarrierState.random(
                mean_coord=mean_coord,
                velocity_scale=v_thermal,
                mass=m_e,
                charge=-1.602176634e-19,
                rng=rng,
            )
            for _ in range(n_electrons)
        ]
        
        from praxagoras.core.partition import PartitionLag
        
        lag = PartitionLag.from_frequency(1e12)  # THz scale
        transport = UniversalTransport(partition_lag=lag)
        
        return cls(carriers=carriers, transport=transport)

