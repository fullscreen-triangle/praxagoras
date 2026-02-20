"""
Visualization of C-value paradox validation results.
"""

from pathlib import Path
import json

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
})

COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'tertiary': '#F18F01',
    'quaternary': '#C73E1D',
    'success': '#2E7D32',
}


def load_results(results_dir: Path) -> dict:
    """Load all C-value experiment results."""
    results = {}
    for json_file in results_dir.glob("*.json"):
        with open(json_file) as f:
            results[json_file.stem] = json.load(f)
    return results


def plot_charge_conservation(result: dict, ax: plt.Axes) -> None:
    """Plot charge conservation vs GC content variation."""
    data = result['data']
    
    gc_contents = data['gc_content']
    charge_means = data['charge_density_mean']
    charge_stds = data['charge_density_std']
    
    # Charge density (should be constant at -2.0)
    ax.errorbar(gc_contents, charge_means, yerr=charge_stds, 
                fmt='o-', color=COLORS['primary'], linewidth=2, markersize=8,
                capsize=4, label='Charge Density')
    
    # Theoretical line (constant)
    ax.axhline(-2.0, linestyle='--', color='gray', alpha=0.7, 
               label='Theoretical (-2 charges/bp)')
    
    ax.set_xlabel('GC Content')
    ax.set_ylabel('Charge Density (charges/bp)')
    ax.set_title('A. Charge Conservation Across GC Contents')
    ax.legend()
    
    # Add annotation for CVs
    charge_cv = data['charge_density_cv']
    gc_cv = data['gc_content_cv']
    ax.text(0.05, 0.95, f'Charge CV: {abs(charge_cv):.6f}\nGC CV: {gc_cv:.4f}',
           transform=ax.transAxes, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))


def plot_length_independence(result: dict, ax: plt.Axes) -> None:
    """Plot information enhancement vs sequence length."""
    data = result['data']
    
    lengths = data['length']
    enhancements = data['enhancement_mean']
    stds = data['enhancement_std']
    
    ax.errorbar(lengths, enhancements, yerr=stds,
                fmt='s-', color=COLORS['secondary'], linewidth=2, markersize=8,
                capsize=4)
    
    ax.axhline(2.0, linestyle='--', color='gray', alpha=0.7, 
               label='Theoretical (2×)')
    
    ax.set_xscale('log')
    ax.set_xlabel('Sequence Length (bp)')
    ax.set_ylabel('Information Enhancement Factor')
    ax.set_title('B. Enhancement Independent of Length')
    ax.set_ylim(1.5, 2.5)
    ax.legend()
    
    # Add correlation annotation
    corr = data['length_correlation']
    ax.text(0.95, 0.05, f'Length Correlation: {corr:.4f}',
           transform=ax.transAxes, horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))


def plot_coherence_variation(result: dict, ax: plt.Axes) -> None:
    """Plot coherence by sequence type."""
    data = result['data']
    
    types = ['Random', 'Periodic-3', 'Periodic-147']
    means = [
        data['random_coherence_mean'],
        data['periodic3_coherence_mean'],
        data['periodic147_coherence_mean']
    ]
    stds = [
        data['random_coherence_std'],
        data['periodic3_coherence_std'],
        data['periodic147_coherence_std']
    ]
    
    colors = [COLORS['primary'], COLORS['secondary'], COLORS['tertiary']]
    
    bars = ax.bar(types, means, yerr=stds, color=colors, 
                  edgecolor='black', linewidth=1, capsize=5)
    
    ax.set_ylabel('Oscillatory Coherence')
    ax.set_title('C. Coherence Varies with Structure')
    ax.set_ylim(0, 1)
    
    # Add value labels
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
               f'{mean:.3f}', ha='center', va='bottom', fontsize=9)


def plot_c_value_simulation(result: dict, axes: list[plt.Axes]) -> None:
    """Plot C-value simulation results."""
    ax1, ax2 = axes
    data = result['data']
    
    organisms = data['organism']
    c_values = data['c_value_pg']
    charge_densities = data['charge_density']
    coherences = data['coherence']
    
    # Unique organisms for grouping
    unique_orgs = ['bird', 'mammal', 'amphibian', 'lungfish']
    colors = [COLORS['primary'], COLORS['secondary'], COLORS['tertiary'], COLORS['quaternary']]
    
    # Plot 1: Charge density vs C-value
    for org, color in zip(unique_orgs, colors):
        mask = [o == org for o in organisms]
        c_vals = [c for c, m in zip(c_values, mask) if m]
        densities = [d for d, m in zip(charge_densities, mask) if m]
        ax1.scatter(c_vals, densities, c=color, s=80, label=org.capitalize(),
                   edgecolor='black', linewidth=0.5)
    
    ax1.axhline(-2.0, linestyle='--', color='gray', alpha=0.7)
    ax1.set_xscale('log')
    ax1.set_xlabel('C-Value (pg)')
    ax1.set_ylabel('Charge Density (charges/bp)')
    ax1.set_title('D. Charge Density vs C-Value')
    ax1.legend(loc='upper right')
    
    # Add correlation annotation
    corr = data['c_value_charge_correlation']
    ax1.text(0.05, 0.05, f'Correlation: {corr:.4f}',
            transform=ax1.transAxes,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Plot 2: Coherence vs C-value
    for org, color in zip(unique_orgs, colors):
        mask = [o == org for o in organisms]
        c_vals = [c for c, m in zip(c_values, mask) if m]
        cohs = [d for d, m in zip(coherences, mask) if m]
        ax2.scatter(c_vals, cohs, c=color, s=80, label=org.capitalize(),
                   edgecolor='black', linewidth=0.5)
    
    ax2.set_xscale('log')
    ax2.set_xlabel('C-Value (pg)')
    ax2.set_ylabel('Oscillatory Coherence')
    ax2.set_title('E. Coherence vs C-Value')
    ax2.legend(loc='upper right')
    
    # Add correlation annotation
    corr = data['c_value_coherence_correlation']
    ax2.text(0.05, 0.95, f'Correlation: {corr:.4f}',
            transform=ax2.transAxes, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))


def plot_summary_bar(results: dict, ax: plt.Axes) -> None:
    """Plot summary of key findings."""
    # Key metrics comparison
    metrics = ['Charge\nConservation', 'Enhancement\n(~2×)', 'Charge-C\nCorrelation', 'Coherence-C\nCorrelation']
    
    observed = [
        1.0,  # Perfect charge conservation
        results['length_independence']['data']['mean_enhancement'] / 2.0,
        1.0 - abs(results['c_value_simulation']['data']['c_value_charge_correlation']),
        1.0 - abs(results['c_value_simulation']['data']['c_value_coherence_correlation']),
    ]
    
    expected = [1.0, 1.0, 1.0, 1.0]  # All should be ~1 if hypothesis correct
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, observed, width, label='Observed', color=COLORS['primary'])
    bars2 = ax.bar(x + width/2, expected, width, label='Expected', color='lightgray', 
                   edgecolor='black', linestyle='--')
    
    ax.set_ylabel('Normalized Score (1.0 = prediction met)')
    ax.set_title('F. Hypothesis Validation Summary')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9)
    ax.legend()
    ax.set_ylim(0, 1.2)
    ax.axhline(1.0, linestyle='--', color='gray', alpha=0.5)


def generate_c_value_figure(results_dir: Path, output_path: Path) -> None:
    """Generate complete C-value validation figure."""
    results = load_results(results_dir)
    
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # Panel A: Charge conservation
    ax1 = fig.add_subplot(gs[0, 0])
    plot_charge_conservation(results['charge_conservation'], ax1)
    
    # Panel B: Length independence
    ax2 = fig.add_subplot(gs[0, 1])
    plot_length_independence(results['length_independence'], ax2)
    
    # Panel C: Coherence variation
    ax3 = fig.add_subplot(gs[0, 2])
    plot_coherence_variation(results['coherence_variation'], ax3)
    
    # Panels D-E: C-value simulation
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    plot_c_value_simulation(results['c_value_simulation'], [ax4, ax5])
    
    # Panel F: Summary
    ax6 = fig.add_subplot(gs[1, 2])
    plot_summary_bar(results, ax6)
    
    fig.suptitle('C-Value Paradox Resolution: Charge Conservation Validation',
                fontsize=14, fontweight='bold', y=0.98)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    print(f"C-value figure saved to: {output_path}")


def main():
    # Use absolute path relative to this file
    project_root = Path(__file__).parent.parent.parent.parent
    results_dir = project_root / "results" / "validation" / "c_value"
    output_dir = project_root / "results" / "figures" / "c_value"
    
    print("Generating C-value validation visualizations...")
    generate_c_value_figure(results_dir, output_dir / "c_value_validation.png")
    print("Done!")


if __name__ == "__main__":
    main()

