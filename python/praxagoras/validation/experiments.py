"""
Validation experiments for the praxagoras theoretical framework.

Each experiment tests a specific theoretical prediction and saves
results to JSON for later visualization.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import json
import math
import time

import numpy as np
from numpy.typing import NDArray

from praxagoras.core.entropy import SEntropy, SEntropyCoordinate
from praxagoras.core.config_space import ConfigurationSpace
from praxagoras.core.constants import TYPICAL_CELL_COUNTS, HIERARCHICAL_FREQUENCIES
from praxagoras.oscillators.network import OscillatorNetwork
from praxagoras.oscillators.hierarchy import HierarchicalNetwork, FrequencyLevel
from praxagoras.oscillators.reset import ResetDynamics, ResetOperator, error_rate_scaling
from praxagoras.cells.population import CellPopulation, PopulationDynamics
from praxagoras.cells.sliding_window import WindowEnsemble
from praxagoras.cells.abstract_cell import CrossSection2D


@dataclass
class ExperimentResult:
    """Container for experiment results."""
    
    name: str
    description: str
    parameters: dict[str, Any]
    data: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    def save(self, path: Path) -> None:
        """Save results to JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=_json_serializer)
    
    @classmethod
    def load(cls, path: Path) -> ExperimentResult:
        """Load results from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls(**data)


def _json_serializer(obj: Any) -> Any:
    """Custom JSON serializer for numpy types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


@dataclass
class PetosParadoxExperiment:
    """
    Experiment validating Peto's paradox resolution.
    
    Tests that pathological probability does NOT increase with cell count
    due to configuration space explosion.
    """
    
    cell_counts: list[float] = field(default_factory=lambda: [
        1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16
    ])
    attractor_log_sizes: list[float] = field(default_factory=lambda: [5, 10, 15, 20])
    n_representative: int = 20
    
    def run(self, rng: np.random.Generator | None = None) -> ExperimentResult:
        """Run the experiment."""
        if rng is None:
            rng = np.random.default_rng(42)
        
        start_time = time.time()
        
        results: dict[str, list[float]] = {
            "cell_counts": [],
            "log_config_space": [],
            "critical_timescales": [],
        }
        
        # Add columns for each attractor size
        for log_a in self.attractor_log_sizes:
            results[f"prob_log_a_{int(log_a)}"] = []
        
        for n_cells in self.cell_counts:
            pop = CellPopulation.create_organism(
                n_cells=int(n_cells),
                n_representative=self.n_representative,
                rng=rng,
            )
            
            results["cell_counts"].append(n_cells)
            results["log_config_space"].append(pop.log_configuration_space)
            
            # Critical timescale
            dynamics = PopulationDynamics(population=pop)
            results["critical_timescales"].append(dynamics.critical_reset_period)
            
            # Pathological probability for each attractor size
            for log_a in self.attractor_log_sizes:
                prob = pop.pathological_probability(log_a)
                results[f"prob_log_a_{int(log_a)}"].append(prob)
        
        # Named organism comparison
        organism_results: dict[str, dict[str, float]] = {}
        for name, n_cells in TYPICAL_CELL_COUNTS.items():
            pop = CellPopulation.create_organism(
                n_cells=int(n_cells),
                n_representative=self.n_representative,
                rng=rng,
            )
            organism_results[name] = {
                "cell_count": n_cells,
                "log_config_space": pop.log_configuration_space,
                "prob_log_a_10": pop.pathological_probability(10),
                "critical_timescale": PopulationDynamics(population=pop).critical_reset_period,
            }
        
        elapsed = time.time() - start_time
        
        return ExperimentResult(
            name="petos_paradox",
            description="Validation of Peto's paradox resolution through configuration space explosion",
            parameters={
                "cell_counts": self.cell_counts,
                "attractor_log_sizes": self.attractor_log_sizes,
                "n_representative": self.n_representative,
            },
            data={
                "scaling": results,
                "organisms": organism_results,
            },
            metadata={
                "elapsed_seconds": elapsed,
                "seed": 42,
            },
        )


@dataclass
class OscillatorSynchronizationExperiment:
    """
    Experiment validating oscillator synchronization dynamics.
    
    Tests that coupling leads to phase synchronization following
    Kuramoto-like dynamics.
    """
    
    n_oscillators_list: list[int] = field(default_factory=lambda: [10, 50, 100, 200, 500])
    coupling_strengths: list[float] = field(default_factory=lambda: [0.1, 0.5, 1.0, 2.0, 5.0])
    n_steps: int = 1000
    dt: float = 0.01
    
    def run(self, rng: np.random.Generator | None = None) -> ExperimentResult:
        """Run the experiment."""
        if rng is None:
            rng = np.random.default_rng(42)
        
        start_time = time.time()
        
        # Synchronization vs coupling strength (fixed N=100)
        sync_vs_coupling: dict[str, list[float]] = {
            "coupling": [],
            "initial_sync": [],
            "final_sync": [],
            "sync_time": [],  # Steps to reach r > 0.9
        }
        
        for k in self.coupling_strengths:
            network = OscillatorNetwork.create_uniform(
                n_oscillators=100,
                mean_frequency=2 * math.pi,
                frequency_spread=0.5 * math.pi,
                coupling_strength=k,
                rng=rng,
            )
            
            initial_sync = network.synchronization
            sync_history = [initial_sync]
            sync_time = None
            
            for step in range(self.n_steps):
                network.step(self.dt)
                r = network.synchronization
                sync_history.append(r)
                if sync_time is None and r > 0.9:
                    sync_time = step
            
            sync_vs_coupling["coupling"].append(k)
            sync_vs_coupling["initial_sync"].append(initial_sync)
            sync_vs_coupling["final_sync"].append(network.synchronization)
            sync_vs_coupling["sync_time"].append(sync_time if sync_time else self.n_steps)
        
        # Synchronization vs N (fixed coupling=1.0)
        sync_vs_n: dict[str, list[float]] = {
            "n_oscillators": [],
            "initial_sync": [],
            "final_sync": [],
            "sync_time": [],
        }
        
        for n in self.n_oscillators_list:
            network = OscillatorNetwork.create_uniform(
                n_oscillators=n,
                mean_frequency=2 * math.pi,
                frequency_spread=0.5 * math.pi,
                coupling_strength=1.0,
                rng=rng,
            )
            
            initial_sync = network.synchronization
            sync_time = None
            
            for step in range(self.n_steps):
                network.step(self.dt)
                if sync_time is None and network.synchronization > 0.9:
                    sync_time = step
            
            sync_vs_n["n_oscillators"].append(n)
            sync_vs_n["initial_sync"].append(initial_sync)
            sync_vs_n["final_sync"].append(network.synchronization)
            sync_vs_n["sync_time"].append(sync_time if sync_time else self.n_steps)
        
        # Time evolution for selected parameters
        time_evolution: dict[str, list[float]] = {
            "time": [],
            "sync_k_0.5": [],
            "sync_k_1.0": [],
            "sync_k_2.0": [],
        }
        
        networks = {
            "sync_k_0.5": OscillatorNetwork.create_uniform(
                n_oscillators=100, mean_frequency=2*math.pi, frequency_spread=0.5*math.pi,
                coupling_strength=0.5, states_per_oscillator=100, rng=rng
            ),
            "sync_k_1.0": OscillatorNetwork.create_uniform(
                n_oscillators=100, mean_frequency=2*math.pi, frequency_spread=0.5*math.pi,
                coupling_strength=1.0, states_per_oscillator=100, rng=rng
            ),
            "sync_k_2.0": OscillatorNetwork.create_uniform(
                n_oscillators=100, mean_frequency=2*math.pi, frequency_spread=0.5*math.pi,
                coupling_strength=2.0, states_per_oscillator=100, rng=rng
            ),
        }
        
        for step in range(self.n_steps):
            time_evolution["time"].append(step * self.dt)
            for key, net in networks.items():
                time_evolution[key].append(net.synchronization)
                net.step(self.dt)
        
        elapsed = time.time() - start_time
        
        return ExperimentResult(
            name="oscillator_synchronization",
            description="Validation of Kuramoto-like synchronization dynamics",
            parameters={
                "n_oscillators_list": self.n_oscillators_list,
                "coupling_strengths": self.coupling_strengths,
                "n_steps": self.n_steps,
                "dt": self.dt,
            },
            data={
                "sync_vs_coupling": sync_vs_coupling,
                "sync_vs_n": sync_vs_n,
                "time_evolution": time_evolution,
            },
            metadata={
                "elapsed_seconds": elapsed,
                "seed": 42,
            },
        )


@dataclass
class ConfigurationSpaceExperiment:
    """
    Experiment validating configuration space scaling.
    
    Tests that configuration space grows as Ω^N and that
    pathological subset probability decreases accordingly.
    """
    
    n_oscillators_range: list[int] = field(default_factory=lambda: [10, 20, 50, 100, 200, 500, 1000])
    states_per_oscillator_range: list[int] = field(default_factory=lambda: [10, 50, 100, 500, 1000])
    
    def run(self, rng: np.random.Generator | None = None) -> ExperimentResult:
        """Run the experiment."""
        if rng is None:
            rng = np.random.default_rng(42)
        
        start_time = time.time()
        
        # Log cardinality vs N (fixed Ω=100)
        log_card_vs_n: dict[str, list[float]] = {
            "n_oscillators": [],
            "log_cardinality": [],
            "entropy": [],
        }
        
        s_entropy = SEntropy(k_b=1.0)
        for n in self.n_oscillators_range:
            space = ConfigurationSpace(n_oscillators=n, states_per_oscillator=100)
            log_card_vs_n["n_oscillators"].append(n)
            log_card_vs_n["log_cardinality"].append(space.log_cardinality)
            log_card_vs_n["entropy"].append(space.entropy)
        
        # Log cardinality vs Ω (fixed N=100)
        log_card_vs_omega: dict[str, list[float]] = {
            "states_per_oscillator": [],
            "log_cardinality": [],
            "entropy": [],
        }
        
        for omega in self.states_per_oscillator_range:
            space = ConfigurationSpace(n_oscillators=100, states_per_oscillator=omega)
            log_card_vs_omega["states_per_oscillator"].append(omega)
            log_card_vs_omega["log_cardinality"].append(space.log_cardinality)
            log_card_vs_omega["entropy"].append(space.entropy)
        
        # Correlation volumes vs system size
        correlation_volumes: dict[str, list[float]] = {
            "system_extent": [],
            "n_volumes_xi_1": [],
            "n_volumes_xi_10": [],
            "n_volumes_xi_100": [],
        }
        
        extents = [10, 50, 100, 500, 1000, 5000, 10000]
        space = ConfigurationSpace(n_oscillators=1000, states_per_oscillator=100)
        
        for L in extents:
            correlation_volumes["system_extent"].append(L)
            correlation_volumes["n_volumes_xi_1"].append(space.correlation_volumes(1.0, L))
            correlation_volumes["n_volumes_xi_10"].append(space.correlation_volumes(10.0, L))
            correlation_volumes["n_volumes_xi_100"].append(space.correlation_volumes(100.0, L))
        
        # S-entropy sliding window contribution
        sliding_window: dict[str, list[float]] = {
            "n_windows": [],
            "entropy_contribution": [],
            "total_entropy": [],
        }
        
        base_entropy = 10.0  # Base cross-section entropy
        for n_win in [1, 10, 100, 1000, 10000]:
            contribution = s_entropy.sliding_window_entropy(base_entropy, n_win) - base_entropy
            sliding_window["n_windows"].append(n_win)
            sliding_window["entropy_contribution"].append(contribution)
            sliding_window["total_entropy"].append(base_entropy + contribution)
        
        elapsed = time.time() - start_time
        
        return ExperimentResult(
            name="configuration_space",
            description="Validation of configuration space scaling |C| = Omega^N",
            parameters={
                "n_oscillators_range": self.n_oscillators_range,
                "states_per_oscillator_range": self.states_per_oscillator_range,
            },
            data={
                "log_card_vs_n": log_card_vs_n,
                "log_card_vs_omega": log_card_vs_omega,
                "correlation_volumes": correlation_volumes,
                "sliding_window": sliding_window,
            },
            metadata={
                "elapsed_seconds": elapsed,
                "seed": 42,
            },
        )


@dataclass
class ResetDynamicsExperiment:
    """
    Experiment validating reset dynamics and error dilution.
    
    Tests the critical timescale τ_c ∝ N^{-1/4} and error
    accumulation vs dilution regimes.
    """
    
    n_oscillators_range: list[int] = field(default_factory=lambda: [100, 500, 1000, 5000, 10000])
    n_generations: int = 50
    dt: float = 0.01
    
    def run(self, rng: np.random.Generator | None = None) -> ExperimentResult:
        """Run the experiment."""
        if rng is None:
            rng = np.random.default_rng(42)
        
        start_time = time.time()
        
        # Critical timescale vs N
        critical_timescale: dict[str, list[float]] = {
            "n_oscillators": [],
            "tau_c": [],
            "tau_c_theoretical": [],  # N^{-1/4}
        }
        
        for n in self.n_oscillators_range:
            network = OscillatorNetwork.create_uniform(
                n_oscillators=n,
                mean_frequency=2 * math.pi,
                coupling_strength=1.0,
                rng=rng,
            )
            
            reference_phases = np.zeros(n)
            reset_op = ResetOperator(
                reference_phases=reference_phases,
                restoration_strength=0.5,
                noise_amplitude=0.1,
            )
            
            dynamics = ResetDynamics(
                network=network,
                reset_operator=reset_op,
                reset_period=1.0,
            )
            
            critical_timescale["n_oscillators"].append(n)
            critical_timescale["tau_c"].append(dynamics.critical_period)
            critical_timescale["tau_c_theoretical"].append(n ** -0.25)
        
        # Error rate scaling
        error_rates: dict[str, list[float]] = {
            "n_oscillators": [],
            "error_rate": [],
            "log_error_rate": [],
        }
        
        for n in [10, 100, 1000, 10000, 100000]:
            rate = error_rate_scaling(
                n_oscillators=n,
                states_per_oscillator=100,
                local_error_probability=0.01,
                reset_period=1.0,
                critical_period=n ** -0.25,
            )
            error_rates["n_oscillators"].append(n)
            error_rates["error_rate"].append(rate)
            error_rates["log_error_rate"].append(math.log10(rate + 1e-300))
        
        # Deviation evolution over generations
        deviation_evolution: dict[str, list[float]] = {
            "generation": list(range(self.n_generations)),
            "deviation_accum": [],  # τ < τ_c
            "deviation_dilute": [],  # τ > τ_c
        }
        
        # Accumulation regime
        n_test = 100
        network_accum = OscillatorNetwork.create_uniform(n_test, 2*math.pi, 0.1, 1.0, rng=rng)
        reset_accum = ResetOperator(np.zeros(n_test), 0.3, 0.2)  # Weak restoration, high noise
        dynamics_accum = ResetDynamics(network_accum, reset_accum, 0.1)  # Short period
        
        # Dilution regime
        network_dilute = OscillatorNetwork.create_uniform(n_test, 2*math.pi, 0.1, 1.0, rng=rng)
        reset_dilute = ResetOperator(np.zeros(n_test), 0.8, 0.05)  # Strong restoration, low noise
        dynamics_dilute = ResetDynamics(network_dilute, reset_dilute, 10.0)  # Long period
        
        devs_accum = dynamics_accum.deviation_evolution(self.n_generations, self.dt, rng)
        devs_dilute = dynamics_dilute.deviation_evolution(self.n_generations, self.dt, rng)
        
        deviation_evolution["deviation_accum"] = devs_accum.tolist()
        deviation_evolution["deviation_dilute"] = devs_dilute.tolist()
        
        elapsed = time.time() - start_time
        
        return ExperimentResult(
            name="reset_dynamics",
            description="Validation of reset dynamics and tau_c proportional to N^{-1/4} scaling",
            parameters={
                "n_oscillators_range": self.n_oscillators_range,
                "n_generations": self.n_generations,
                "dt": self.dt,
            },
            data={
                "critical_timescale": critical_timescale,
                "error_rates": error_rates,
                "deviation_evolution": deviation_evolution,
            },
            metadata={
                "elapsed_seconds": elapsed,
                "seed": 42,
            },
        )


@dataclass
class HierarchicalCouplingExperiment:
    """
    Experiment validating hierarchical oscillatory coupling.
    
    Tests the multi-scale frequency hierarchy and inter-level
    synchronization.
    """
    
    oscillators_per_level: int = 50
    n_steps: int = 500
    dt: float = 0.001
    
    def run(self, rng: np.random.Generator | None = None) -> ExperimentResult:
        """Run the experiment."""
        if rng is None:
            rng = np.random.default_rng(42)
        
        start_time = time.time()
        
        # Frequency levels data
        frequency_levels: dict[str, list[Any]] = {
            "level_name": [],
            "frequency_hz": [],
            "period_s": [],
            "log_frequency": [],
        }
        
        for level in FrequencyLevel:
            frequency_levels["level_name"].append(level.name)
            frequency_levels["frequency_hz"].append(level.frequency)
            frequency_levels["period_s"].append(level.period)
            frequency_levels["log_frequency"].append(math.log10(level.frequency))
        
        # Gear ratios between adjacent levels
        gear_ratios: dict[str, list[float]] = {
            "from_level": [],
            "to_level": [],
            "ratio": [],
            "log_ratio": [],
        }
        
        levels = list(FrequencyLevel)
        for i in range(len(levels) - 1):
            ratio = levels[i].gear_ratio_to(levels[i + 1])
            gear_ratios["from_level"].append(levels[i].name)
            gear_ratios["to_level"].append(levels[i + 1].name)
            gear_ratios["ratio"].append(ratio)
            gear_ratios["log_ratio"].append(math.log10(ratio) if ratio > 0 else 0)
        
        # Create hierarchical network with middle 4 levels
        active_levels = [
            FrequencyLevel.ENZYME_CATALYSIS,
            FrequencyLevel.SYNAPTIC_TRANSMISSION,
            FrequencyLevel.ACTION_POTENTIALS,
            FrequencyLevel.CIRCADIAN_RHYTHMS,
        ]
        
        network = HierarchicalNetwork.create_cellular(
            n_cells=1,
            oscillators_per_cell=self.oscillators_per_level,
            levels_active=active_levels,
            rng=rng,
        )
        
        # Evolution of synchronization at each level
        level_sync_evolution: dict[str, list[float]] = {
            "step": [],
        }
        for level in active_levels:
            level_sync_evolution[level.name] = []
        level_sync_evolution["global_coherence"] = []
        
        for step in range(self.n_steps):
            level_sync_evolution["step"].append(step)
            
            syncs = network.level_synchronizations
            for level in active_levels:
                level_sync_evolution[level.name].append(syncs.get(level, 0))
            
            level_sync_evolution["global_coherence"].append(network.global_coherence)
            
            network.step_all(self.dt)
        
        # Critical timescale for hierarchical network
        critical_data: dict[str, float] = {
            "total_oscillators": network.total_oscillators,
            "critical_timescale": network.critical_timescale(),
            "n_levels": network.n_levels,
        }
        
        elapsed = time.time() - start_time
        
        return ExperimentResult(
            name="hierarchical_coupling",
            description="Validation of multi-scale hierarchical oscillatory coupling",
            parameters={
                "oscillators_per_level": self.oscillators_per_level,
                "n_steps": self.n_steps,
                "dt": self.dt,
                "active_levels": [l.name for l in active_levels],
            },
            data={
                "frequency_levels": frequency_levels,
                "gear_ratios": gear_ratios,
                "level_sync_evolution": level_sync_evolution,
                "critical_data": critical_data,
            },
            metadata={
                "elapsed_seconds": elapsed,
                "seed": 42,
            },
        )


def run_all_experiments(
    output_dir: Path | str = "results",
    rng: np.random.Generator | None = None,
) -> dict[str, ExperimentResult]:
    """
    Run all validation experiments and save results.
    
    Args:
        output_dir: Directory to save results
        rng: Random generator for reproducibility
        
    Returns:
        Dictionary mapping experiment name to result
    """
    if rng is None:
        rng = np.random.default_rng(42)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    experiments = [
        PetosParadoxExperiment(),
        OscillatorSynchronizationExperiment(),
        ConfigurationSpaceExperiment(),
        ResetDynamicsExperiment(),
        HierarchicalCouplingExperiment(),
    ]
    
    results: dict[str, ExperimentResult] = {}
    
    for exp in experiments:
        print(f"Running {exp.__class__.__name__}...")
        result = exp.run(rng)
        result.save(output_path / f"{result.name}.json")
        results[result.name] = result
        print(f"  Completed in {result.metadata['elapsed_seconds']:.2f}s")
    
    # Save summary
    summary = {
        "experiments": list(results.keys()),
        "total_elapsed": sum(r.metadata["elapsed_seconds"] for r in results.values()),
    }
    with open(output_path / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nAll experiments completed. Results saved to {output_path}")
    return results

