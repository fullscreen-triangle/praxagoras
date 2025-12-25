"""
Reset dynamics for oscillator networks.

Implements the reset operator R that restores states toward
initial conditions, modeling cell division and other periodic
restoration processes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import math

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.config_space import Configuration
from praxagoras.oscillators.network import OscillatorNetwork


@dataclass
class ResetOperator:
    """
    Reset operator R that restores configuration toward reference.
    
    Models cell division as a state reset that:
    - Restores configurations toward initial/reference state
    - Does not perfectly replicate (introduces variation)
    - Acts periodically with period τ
    
    The critical reset period τ_c ∝ N^{-1/4} determines whether
    errors accumulate (τ < τ_c) or dilute (τ > τ_c).
    """
    
    reference_phases: NDArray[np.float64]
    restoration_strength: float = 0.5  # α ∈ [0, 1]
    noise_amplitude: float = 0.1
    
    def apply(
        self,
        network: OscillatorNetwork,
        rng: np.random.Generator | None = None,
    ) -> None:
        """
        Apply reset to network.
        
        New phases are:
        φ'_i = α × φ_ref,i + (1-α) × φ_i + η_i
        
        where η_i is noise.
        """
        if rng is None:
            rng = np.random.default_rng()
        
        current = network.phases
        noise = rng.normal(0, self.noise_amplitude, size=len(current))
        
        new_phases = (
            self.restoration_strength * self.reference_phases
            + (1 - self.restoration_strength) * current
            + noise
        )
        
        network.phases = new_phases
    
    @property
    def error_decay_rate(self) -> float:
        """
        Rate at which errors decay per reset.
        
        λ = α for simple linear restoration.
        """
        return self.restoration_strength
    
    def multi_generation_deviation(self, generations: int, initial_deviation: float) -> float:
        """
        Deviation after multiple generations of reset.
        
        For τ > τ_c (error dilution regime):
        Δ_n = Δ_0 × (1-α)^n + noise accumulation
        """
        decay_factor = (1 - self.restoration_strength) ** generations
        noise_accumulation = self.noise_amplitude * math.sqrt(generations)
        return initial_deviation * decay_factor + noise_accumulation
    
    @classmethod
    def from_configuration(
        cls,
        config: Configuration,
        states_per_oscillator: int,
        restoration_strength: float = 0.5,
        noise_amplitude: float = 0.1,
    ) -> ResetOperator:
        """Create reset operator from discrete configuration."""
        # Convert discrete states to phases
        phases = np.array([
            2 * math.pi * state / states_per_oscillator
            for state in config.states
        ])
        return cls(
            reference_phases=phases,
            restoration_strength=restoration_strength,
            noise_amplitude=noise_amplitude,
        )


@dataclass
class ResetDynamics:
    """
    Dynamics with periodic reset events.
    
    Combines continuous evolution between resets with discrete
    reset events at period τ.
    """
    
    network: OscillatorNetwork
    reset_operator: ResetOperator
    reset_period: float  # τ
    
    @property
    def critical_period(self) -> float:
        """
        Critical reset period τ_c ∝ N^{-1/4}.
        
        Below τ_c: error accumulation
        Above τ_c: error dilution
        """
        n = self.network.n_oscillators
        # Constant depends on coupling and frequency spread
        k = 1.0
        return k * (n ** -0.25)
    
    @property
    def regime(self) -> str:
        """Current dynamical regime."""
        if self.reset_period < self.critical_period:
            return "error_accumulation"
        else:
            return "error_dilution"
    
    def evolve_generation(
        self,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> list[Configuration]:
        """
        Evolve for one generation (one reset period).
        
        Returns configurations at each step.
        """
        configs = []
        n_steps = int(self.reset_period / dt)
        
        for _ in range(n_steps):
            self.network.step(dt)
            configs.append(self.network.configuration)
        
        # Apply reset at end of generation
        self.reset_operator.apply(self.network, rng)
        
        return configs
    
    def evolve_generations(
        self,
        n_generations: int,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> list[list[Configuration]]:
        """
        Evolve for multiple generations.
        
        Returns list of configuration lists, one per generation.
        """
        if rng is None:
            rng = np.random.default_rng()
        
        all_configs = []
        for _ in range(n_generations):
            gen_configs = self.evolve_generation(dt, rng)
            all_configs.append(gen_configs)
        
        return all_configs
    
    def deviation_evolution(
        self,
        n_generations: int,
        dt: float,
        rng: np.random.Generator | None = None,
    ) -> NDArray[np.float64]:
        """
        Track phase deviation from reference across generations.
        
        Returns array of mean squared deviations per generation.
        """
        if rng is None:
            rng = np.random.default_rng()
        
        deviations = np.zeros(n_generations)
        ref_phases = self.reset_operator.reference_phases
        
        for gen in range(n_generations):
            # Evolve one generation
            n_steps = int(self.reset_period / dt)
            for _ in range(n_steps):
                self.network.step(dt)
            
            # Compute deviation before reset
            current = self.network.phases
            diff = current - ref_phases
            diff = (diff + math.pi) % (2 * math.pi) - math.pi  # Wrap
            deviations[gen] = float(np.mean(diff ** 2))
            
            # Reset
            self.reset_operator.apply(self.network, rng)
        
        return deviations


def error_rate_scaling(
    n_oscillators: int,
    states_per_oscillator: int,
    local_error_probability: float,
    reset_period: float,
    critical_period: float,
) -> float:
    """
    Compute error propagation rate Γ_error.
    
    Γ_error ∝ (N × p_local) / Ω^N × f(τ/τ_c)
    
    where f(x) → 0 as x → ∞ (error dilution).
    
    Args:
        n_oscillators: Number of oscillators N
        states_per_oscillator: States per oscillator Ω
        local_error_probability: Single-oscillator error probability
        reset_period: Reset period τ
        critical_period: Critical period τ_c
        
    Returns:
        Error propagation rate (may be effectively 0)
    """
    # Numerator: N × p_local
    numerator = n_oscillators * local_error_probability
    
    # Denominator: Ω^N (in log space to avoid overflow)
    log_denominator = n_oscillators * math.log(states_per_oscillator)
    
    # Reset function: f(τ/τ_c) = exp(-τ/τ_c)
    ratio = reset_period / critical_period
    f_reset = math.exp(-ratio)
    
    # Combine in log space
    log_rate = math.log(numerator) - log_denominator + math.log(f_reset)
    
    if log_rate < -700:
        return 0.0
    
    return math.exp(log_rate)

