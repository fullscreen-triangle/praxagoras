#!/usr/bin/env python
"""
Run all validation experiments and generate results.

Usage:
    python -m praxagoras.validation.run_validation
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

from praxagoras.validation.experiments import run_all_experiments


def main() -> int:
    """Run all validation experiments."""
    print("=" * 60)
    print("PRAXAGORAS VALIDATION EXPERIMENTS")
    print("=" * 60)
    print()
    print("Running comprehensive validation of theoretical framework:")
    print("  1. Peto's Paradox Resolution")
    print("  2. Oscillator Synchronization Dynamics")
    print("  3. Configuration Space Scaling")
    print("  4. Reset Dynamics and Error Dilution")
    print("  5. Hierarchical Oscillatory Coupling")
    print()
    
    # Use fixed seed for reproducibility
    rng = np.random.default_rng(42)
    
    # Output directory
    output_dir = Path("results/validation")
    
    try:
        results = run_all_experiments(output_dir, rng)
        
        print()
        print("=" * 60)
        print("VALIDATION SUMMARY")
        print("=" * 60)
        
        for name, result in results.items():
            print(f"\n{result.name}:")
            print(f"  Description: {result.description}")
            print(f"  Elapsed: {result.metadata['elapsed_seconds']:.2f}s")
            
            # Print key findings
            if name == "petos_paradox":
                orgs = result.data["organisms"]
                print("  Key findings:")
                for org_name, data in orgs.items():
                    print(f"    {org_name}: cells={data['cell_count']:.2e}, "
                          f"log|C|={data['log_config_space']:.2e}, "
                          f"P_path={data['prob_log_a_10']:.2e}")
            
            elif name == "oscillator_synchronization":
                sync_data = result.data["sync_vs_coupling"]
                print("  Key findings (coupling -> final sync):")
                for k, sync in zip(sync_data["coupling"], sync_data["final_sync"]):
                    print(f"    K={k}: r_final={sync:.3f}")
            
            elif name == "configuration_space":
                n_data = result.data["log_card_vs_n"]
                print("  Key findings (N -> log|C|):")
                for n, log_c in zip(n_data["n_oscillators"][:5], n_data["log_cardinality"][:5]):
                    print(f"    N={n}: log|C|={log_c:.1f}")
            
            elif name == "reset_dynamics":
                tau_data = result.data["critical_timescale"]
                print("  Key findings (N -> τ_c):")
                for n, tau in zip(tau_data["n_oscillators"], tau_data["tau_c"]):
                    print(f"    N={n}: τ_c={tau:.4f}")
            
            elif name == "hierarchical_coupling":
                freq_data = result.data["frequency_levels"]
                print("  Frequency hierarchy:")
                for name_l, freq in zip(freq_data["level_name"][:4], freq_data["frequency_hz"][:4]):
                    print(f"    {name_l}: {freq:.0e} Hz")
        
        print()
        print(f"All results saved to: {output_dir.absolute()}")
        return 0
        
    except Exception as e:
        print(f"Error running experiments: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

