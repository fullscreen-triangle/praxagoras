"""
C-Value Paradox Validation Experiments.

Tests the charge-capacitor hypothesis:
1. Charge is conserved despite sequence variation
2. Information enhancement is independent of length
3. Coherence determines function, not genome size
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json
import time

import numpy as np
from numpy.typing import NDArray

from ..genomics.cardinal import CardinalTransform
from ..genomics.coherence import CoherenceAnalyzer
from ..genomics.charge import ChargeAnalyzer
from ..genomics.dual_strand import DualStrandAnalyzer


@dataclass
class ExperimentResult:
    """Result from a validation experiment."""
    
    name: str
    description: str
    parameters: dict[str, Any]
    data: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "data": self.data,
            "metadata": self.metadata
        }
    
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)


def generate_random_sequence(length: int, gc_content: float = 0.5, rng: np.random.Generator = None) -> str:
    """Generate random DNA sequence with specified GC content."""
    if rng is None:
        rng = np.random.default_rng()
    
    # Probabilities for each nucleotide
    p_g = gc_content / 2
    p_c = gc_content / 2
    p_a = (1 - gc_content) / 2
    p_t = (1 - gc_content) / 2
    
    nucleotides = ['A', 'T', 'G', 'C']
    probs = [p_a, p_t, p_g, p_c]
    
    seq = rng.choice(nucleotides, size=length, p=probs)
    return ''.join(seq)


def run_charge_conservation_experiment(seed: int = 42) -> ExperimentResult:
    """
    Test that charge is conserved despite sequence variation.
    
    Key prediction: charge density (charges per bp) is constant
    regardless of sequence composition.
    """
    start_time = time.time()
    rng = np.random.default_rng(seed)
    
    charge_analyzer = ChargeAnalyzer()
    
    # Test different GC contents
    gc_contents = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    sequence_length = 10000
    n_replicates = 10
    
    results = {
        'gc_content': [],
        'charge_density_mean': [],
        'charge_density_std': [],
        'gc_skew_mean': [],
        'gc_skew_std': [],
    }
    
    for gc in gc_contents:
        densities = []
        skews = []
        
        for _ in range(n_replicates):
            seq = generate_random_sequence(sequence_length, gc, rng)
            profile = charge_analyzer.analyze_sequence(seq)
            densities.append(profile.charge_density)
            skews.append(profile.gc_skew)
        
        results['gc_content'].append(gc)
        results['charge_density_mean'].append(float(np.mean(densities)))
        results['charge_density_std'].append(float(np.std(densities)))
        results['gc_skew_mean'].append(float(np.mean(skews)))
        results['gc_skew_std'].append(float(np.std(skews)))
    
    # Compute coefficient of variation for charge density
    all_densities = results['charge_density_mean']
    charge_cv = np.std(all_densities) / np.mean(all_densities)
    
    # Compare to GC content CV
    gc_cv = np.std(gc_contents) / np.mean(gc_contents)
    
    elapsed = time.time() - start_time
    
    return ExperimentResult(
        name="charge_conservation",
        description="Charge density is conserved despite sequence composition variation",
        parameters={
            "sequence_length": sequence_length,
            "gc_contents": gc_contents,
            "n_replicates": n_replicates,
        },
        data={
            **results,
            "charge_density_cv": float(charge_cv),
            "gc_content_cv": float(gc_cv),
            "conservation_ratio": float(gc_cv / charge_cv) if charge_cv > 0 else float('inf'),
        },
        metadata={
            "elapsed_seconds": elapsed,
            "seed": seed,
            "prediction": "charge_cv << gc_cv (charge conserved, composition varies)"
        }
    )


def run_length_independence_experiment(seed: int = 42) -> ExperimentResult:
    """
    Test that information enhancement is independent of sequence length.
    
    Key prediction: enhancement factor ~2.0 regardless of length.
    """
    start_time = time.time()
    rng = np.random.default_rng(seed)
    
    dual_analyzer = DualStrandAnalyzer()
    
    # Test different lengths
    lengths = [100, 500, 1000, 5000, 10000, 50000]
    n_replicates = 5
    
    results = {
        'length': [],
        'enhancement_mean': [],
        'enhancement_std': [],
        'coherence_mean': [],
        'coherence_std': [],
        'charge_conservation_mean': [],
    }
    
    for length in lengths:
        enhancements = []
        coherences = []
        charge_conservations = []
        
        for _ in range(n_replicates):
            seq = generate_random_sequence(length, gc_content=0.5, rng=rng)
            result = dual_analyzer.analyze(seq)
            
            enhancements.append(result.enhancement_factor)
            coherences.append(result.mean_coherence)
            charge_conservations.append(result.charge_conservation)
        
        results['length'].append(length)
        results['enhancement_mean'].append(float(np.mean(enhancements)))
        results['enhancement_std'].append(float(np.std(enhancements)))
        results['coherence_mean'].append(float(np.mean(coherences)))
        results['coherence_std'].append(float(np.std(coherences)))
        results['charge_conservation_mean'].append(float(np.mean(charge_conservations)))
    
    # Check length independence
    enhancements = results['enhancement_mean']
    enhancement_cv = np.std(enhancements) / np.mean(enhancements)
    mean_enhancement = np.mean(enhancements)
    
    elapsed = time.time() - start_time
    
    return ExperimentResult(
        name="length_independence",
        description="Information enhancement is independent of sequence length",
        parameters={
            "lengths": lengths,
            "n_replicates": n_replicates,
        },
        data={
            **results,
            "enhancement_cv": float(enhancement_cv),
            "mean_enhancement": float(mean_enhancement),
            "length_correlation": float(np.corrcoef(lengths, enhancements)[0, 1]),
        },
        metadata={
            "elapsed_seconds": elapsed,
            "seed": seed,
            "prediction": "enhancement ~2.0 independent of length"
        }
    )


def run_coherence_variation_experiment(seed: int = 42) -> ExperimentResult:
    """
    Test that coherence varies with sequence structure, not length.
    
    Key prediction: coherence varies across sequences of same length
    based on periodic structure.
    """
    start_time = time.time()
    rng = np.random.default_rng(seed)
    
    coherence_analyzer = CoherenceAnalyzer()
    cardinal = CardinalTransform()
    
    length = 10000
    n_random = 20
    
    results = {
        'sequence_type': [],
        'coherence': [],
        'dominant_frequency': [],
        'gc_content': [],
    }
    
    # Random sequences (low expected coherence)
    for i in range(n_random):
        gc = rng.uniform(0.3, 0.7)
        seq = generate_random_sequence(length, gc, rng)
        traj = cardinal.transform(seq)
        coh = coherence_analyzer.analyze(traj)
        
        results['sequence_type'].append('random')
        results['coherence'].append(float(coh.coherence))
        results['dominant_frequency'].append(float(coh.dominant_frequency))
        results['gc_content'].append(gc)
    
    # Periodic sequences (high expected coherence)
    # Codon-like periodicity (period 3)
    for i in range(n_random):
        motif = ''.join(rng.choice(['A', 'T', 'G', 'C'], size=3))
        seq = motif * (length // 3)
        traj = cardinal.transform(seq)
        coh = coherence_analyzer.analyze(traj)
        
        results['sequence_type'].append('periodic_3')
        results['coherence'].append(float(coh.coherence))
        results['dominant_frequency'].append(float(coh.dominant_frequency))
        results['gc_content'].append(traj.gc_content)
    
    # Nucleosome-like periodicity (period ~147)
    for i in range(n_random):
        motif = generate_random_sequence(147, 0.5, rng)
        repeats = length // 147
        seq = motif * repeats
        traj = cardinal.transform(seq)
        coh = coherence_analyzer.analyze(traj)
        
        results['sequence_type'].append('periodic_147')
        results['coherence'].append(float(coh.coherence))
        results['dominant_frequency'].append(float(coh.dominant_frequency))
        results['gc_content'].append(traj.gc_content)
    
    # Compute statistics by type
    random_coh = [c for t, c in zip(results['sequence_type'], results['coherence']) if t == 'random']
    periodic3_coh = [c for t, c in zip(results['sequence_type'], results['coherence']) if t == 'periodic_3']
    periodic147_coh = [c for t, c in zip(results['sequence_type'], results['coherence']) if t == 'periodic_147']
    
    elapsed = time.time() - start_time
    
    return ExperimentResult(
        name="coherence_variation",
        description="Coherence varies with sequence structure, not just length or composition",
        parameters={
            "length": length,
            "n_per_type": n_random,
        },
        data={
            **results,
            "random_coherence_mean": float(np.mean(random_coh)),
            "random_coherence_std": float(np.std(random_coh)),
            "periodic3_coherence_mean": float(np.mean(periodic3_coh)),
            "periodic3_coherence_std": float(np.std(periodic3_coh)),
            "periodic147_coherence_mean": float(np.mean(periodic147_coh)),
            "periodic147_coherence_std": float(np.std(periodic147_coh)),
        },
        metadata={
            "elapsed_seconds": elapsed,
            "seed": seed,
            "prediction": "periodic > random coherence at same length"
        }
    )


def run_c_value_simulation_experiment(seed: int = 42) -> ExperimentResult:
    """
    Simulate genomes of different C-values and compare properties.
    
    Key predictions:
    1. Charge density constant across C-values
    2. Functional capacity (coherence) varies independently of size
    """
    start_time = time.time()
    rng = np.random.default_rng(seed)
    
    charge_analyzer = ChargeAnalyzer()
    coherence_analyzer = CoherenceAnalyzer()
    cardinal = CardinalTransform()
    
    # Simulate different "organisms" with varying C-values
    # (scaled down for computational tractability)
    organisms = {
        'bird': {'c_value_pg': 1.5, 'length': 1000},  # Small C-value
        'mammal': {'c_value_pg': 3.5, 'length': 2500},  # Medium C-value
        'amphibian': {'c_value_pg': 30, 'length': 20000},  # Large C-value
        'lungfish': {'c_value_pg': 130, 'length': 100000},  # Very large C-value
    }
    
    n_replicates = 5
    
    results = {
        'organism': [],
        'c_value_pg': [],
        'simulated_length': [],
        'charge_density': [],
        'coherence': [],
        'gc_content': [],
        'enhancement_factor': [],
    }
    
    dual_analyzer = DualStrandAnalyzer()
    
    for org_name, org_data in organisms.items():
        for _ in range(n_replicates):
            # Random GC content for diversity
            gc = rng.uniform(0.35, 0.55)
            seq = generate_random_sequence(org_data['length'], gc, rng)
            
            traj = cardinal.transform(seq)
            charge_profile = charge_analyzer.analyze(traj)
            coh = coherence_analyzer.analyze(traj)
            
            # Only compute enhancement for shorter sequences (expensive)
            if org_data['length'] <= 20000:
                enhancement = dual_analyzer.analyze(seq).enhancement_factor
            else:
                # Subsample for very long sequences
                subsample = seq[:20000]
                enhancement = dual_analyzer.analyze(subsample).enhancement_factor
            
            results['organism'].append(org_name)
            results['c_value_pg'].append(org_data['c_value_pg'])
            results['simulated_length'].append(org_data['length'])
            results['charge_density'].append(float(charge_profile.charge_density))
            results['coherence'].append(float(coh.coherence))
            results['gc_content'].append(float(charge_profile.gc_content))
            results['enhancement_factor'].append(float(enhancement))
    
    # Compute cross-organism statistics
    densities = results['charge_density']
    c_values = results['c_value_pg']
    coherences = results['coherence']
    
    # Charge density should be constant
    charge_density_cv = np.std(densities) / np.mean(densities)
    
    # C-value correlation with charge density (should be ~0)
    c_value_charge_corr = np.corrcoef(c_values, densities)[0, 1]
    
    # C-value correlation with coherence (should be ~0)
    c_value_coherence_corr = np.corrcoef(c_values, coherences)[0, 1]
    
    elapsed = time.time() - start_time
    
    return ExperimentResult(
        name="c_value_simulation",
        description="Genome size (C-value) does not determine charge density or functional capacity",
        parameters={
            "organisms": organisms,
            "n_replicates": n_replicates,
        },
        data={
            **results,
            "charge_density_cv": float(charge_density_cv),
            "c_value_charge_correlation": float(c_value_charge_corr) if not np.isnan(c_value_charge_corr) else 0.0,
            "c_value_coherence_correlation": float(c_value_coherence_corr) if not np.isnan(c_value_coherence_corr) else 0.0,
            "mean_enhancement": float(np.mean(results['enhancement_factor'])),
        },
        metadata={
            "elapsed_seconds": elapsed,
            "seed": seed,
            "prediction": "charge_density constant, coherence varies independently of C-value"
        }
    )


def run_all_c_value_experiments(seed: int = 42) -> dict[str, ExperimentResult]:
    """Run all C-value paradox validation experiments."""
    print("Running C-Value Paradox Validation Experiments...")
    print("=" * 60)
    
    experiments = {}
    
    print("\n1. Charge Conservation Experiment...")
    experiments['charge_conservation'] = run_charge_conservation_experiment(seed)
    print(f"   Charge CV: {experiments['charge_conservation'].data['charge_density_cv']:.6f}")
    print(f"   GC CV: {experiments['charge_conservation'].data['gc_content_cv']:.4f}")
    
    print("\n2. Length Independence Experiment...")
    experiments['length_independence'] = run_length_independence_experiment(seed)
    print(f"   Mean Enhancement: {experiments['length_independence'].data['mean_enhancement']:.3f}")
    print(f"   Length Correlation: {experiments['length_independence'].data['length_correlation']:.4f}")
    
    print("\n3. Coherence Variation Experiment...")
    experiments['coherence_variation'] = run_coherence_variation_experiment(seed)
    print(f"   Random Coherence: {experiments['coherence_variation'].data['random_coherence_mean']:.3f}")
    print(f"   Periodic-3 Coherence: {experiments['coherence_variation'].data['periodic3_coherence_mean']:.3f}")
    
    print("\n4. C-Value Simulation Experiment...")
    experiments['c_value_simulation'] = run_c_value_simulation_experiment(seed)
    print(f"   Charge-C Correlation: {experiments['c_value_simulation'].data['c_value_charge_correlation']:.4f}")
    print(f"   Coherence-C Correlation: {experiments['c_value_simulation'].data['c_value_coherence_correlation']:.4f}")
    
    print("\n" + "=" * 60)
    print("All C-value experiments completed!")
    
    return experiments


if __name__ == "__main__":
    results = run_all_c_value_experiments()
    
    # Save results
    output_dir = Path("results/validation/c_value")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for name, result in results.items():
        result.save(output_dir / f"{name}.json")
    
    print(f"\nResults saved to {output_dir}")

