"""
Visualization of validation experiment results.

Generates publication-quality panel charts for all experiments.
"""

from __future__ import annotations

from pathlib import Path
import json
import math

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

# Style configuration for publication-quality figures
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 14,
    'axes.linewidth': 1.0,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})

# Color palette
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'tertiary': '#F18F01',
    'quaternary': '#C73E1D',
    'quinary': '#3B1F2B',
    'success': '#2E7D32',
    'warning': '#F57C00',
}


def load_results(results_dir: Path) -> dict[str, dict]:
    """Load all experiment results from directory."""
    results = {}
    for json_file in results_dir.glob("*.json"):
        if json_file.name != "summary.json":
            with open(json_file) as f:
                results[json_file.stem] = json.load(f)
    return results


def plot_petos_paradox(result: dict, ax_main: plt.Axes, ax_inset: plt.Axes) -> None:
    """Plot Peto's paradox results."""
    scaling = result["data"]["scaling"]
    
    cell_counts = np.array(scaling["cell_counts"])
    log_config = np.array(scaling["log_config_space"])
    tau_c = np.array(scaling["critical_timescales"])
    
    # Main plot: Configuration space vs cell count
    ax_main.loglog(cell_counts, log_config, 'o-', color=COLORS['primary'], 
                   linewidth=2, markersize=6, label='log|C| = N ln(Ω)')
    
    ax_main.set_xlabel('Cell Count N')
    ax_main.set_ylabel('log Configuration Space |C|')
    ax_main.set_title('A. Configuration Space Explosion')
    
    # Add organism annotations
    organisms = result["data"]["organisms"]
    org_colors = {'mouse': COLORS['tertiary'], 'human': COLORS['secondary'], 
                  'elephant': COLORS['quaternary'], 'whale': COLORS['quinary']}
    
    for name, data in organisms.items():
        ax_main.axvline(data["cell_count"], linestyle=':', alpha=0.5, color=org_colors[name])
        ax_main.annotate(name.capitalize(), 
                        xy=(data["cell_count"], data["log_config_space"]),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8, color=org_colors[name])
    
    # Inset: Critical timescale scaling
    ax_inset.loglog(cell_counts, tau_c, 's-', color=COLORS['secondary'], 
                    linewidth=1.5, markersize=4)
    
    # Theoretical line: N^{-1/4}
    n_theory = np.logspace(6, 16, 100)
    tau_theory = n_theory ** -0.25
    ax_inset.loglog(n_theory, tau_theory, '--', color='gray', alpha=0.7, 
                    label=r'$\tau_c \propto N^{-1/4}$')
    
    ax_inset.set_xlabel('N', fontsize=8)
    ax_inset.set_ylabel(r'$\tau_c$', fontsize=8)
    ax_inset.tick_params(labelsize=7)
    ax_inset.legend(fontsize=6, loc='upper right')
    ax_inset.set_title('Critical Timescale', fontsize=8)


def plot_oscillator_sync(result: dict, axes: list[plt.Axes]) -> None:
    """Plot oscillator synchronization results."""
    ax1, ax2, ax3 = axes
    
    # Time evolution
    time_data = result["data"]["time_evolution"]
    time = np.array(time_data["time"])
    
    colors = [COLORS['primary'], COLORS['secondary'], COLORS['tertiary']]
    labels = ['K=0.5', 'K=1.0', 'K=2.0']
    keys = ['sync_k_0.5', 'sync_k_1.0', 'sync_k_2.0']
    
    for key, color, label in zip(keys, colors, labels):
        ax1.plot(time, time_data[key], color=color, linewidth=1.5, label=label)
    
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Order Parameter r')
    ax1.set_title('B. Synchronization Dynamics')
    ax1.legend(loc='lower right')
    ax1.set_ylim(0, 1.05)
    ax1.axhline(0.9, linestyle='--', color='gray', alpha=0.5, label='Lock threshold')
    
    # Sync vs coupling strength
    sync_coupling = result["data"]["sync_vs_coupling"]
    k_values = np.array(sync_coupling["coupling"])
    final_sync = np.array(sync_coupling["final_sync"])
    
    ax2.plot(k_values, final_sync, 'o-', color=COLORS['primary'], linewidth=2, markersize=8)
    ax2.axhline(0.9, linestyle='--', color='gray', alpha=0.5)
    ax2.set_xlabel('Coupling Strength K')
    ax2.set_ylabel('Final Synchronization r')
    ax2.set_title('C. Coupling Dependence')
    ax2.set_ylim(0, 1.05)
    
    # Add critical coupling annotation
    # Kuramoto critical coupling K_c ≈ 2Δω/π for uniform distribution
    k_c = 2 * 0.5 * np.pi / np.pi  # Δω = 0.5π
    ax2.axvline(k_c, linestyle=':', color=COLORS['quaternary'], alpha=0.7)
    ax2.annotate(f'$K_c \\approx {k_c:.1f}$', xy=(k_c, 0.5), 
                xytext=(k_c + 0.5, 0.6), fontsize=8, color=COLORS['quaternary'])
    
    # Sync vs N
    sync_n = result["data"]["sync_vs_n"]
    n_values = np.array(sync_n["n_oscillators"])
    final_sync_n = np.array(sync_n["final_sync"])
    
    ax3.semilogx(n_values, final_sync_n, 's-', color=COLORS['secondary'], linewidth=2, markersize=8)
    ax3.axhline(0.9, linestyle='--', color='gray', alpha=0.5)
    ax3.set_xlabel('Number of Oscillators N')
    ax3.set_ylabel('Final Synchronization r')
    ax3.set_title('D. Size Dependence (K=1)')
    ax3.set_ylim(0, 1.05)


def plot_config_space(result: dict, axes: list[plt.Axes]) -> None:
    """Plot configuration space results."""
    ax1, ax2 = axes
    
    # Log cardinality vs N
    n_data = result["data"]["log_card_vs_n"]
    n_values = np.array(n_data["n_oscillators"])
    log_card = np.array(n_data["log_cardinality"])
    
    ax1.semilogy(n_values, log_card, 'o-', color=COLORS['primary'], linewidth=2, markersize=6)
    
    # Theoretical: N × ln(100)
    n_theory = np.linspace(10, 1000, 100)
    log_theory = n_theory * np.log(100)
    ax1.semilogy(n_theory, log_theory, '--', color='gray', alpha=0.7, label=r'$N \ln(\Omega)$')
    
    ax1.set_xlabel('Number of Oscillators N')
    ax1.set_ylabel('log|C|')
    ax1.set_title('E. Config Space vs Oscillators')
    ax1.legend()
    
    # Log cardinality vs Ω
    omega_data = result["data"]["log_card_vs_omega"]
    omega_values = np.array(omega_data["states_per_oscillator"])
    log_card_omega = np.array(omega_data["log_cardinality"])
    
    ax2.loglog(omega_values, log_card_omega, 's-', color=COLORS['secondary'], linewidth=2, markersize=6)
    
    # Theoretical: 100 × ln(Ω)
    omega_theory = np.logspace(1, 3, 100)
    log_theory_omega = 100 * np.log(omega_theory)
    ax2.loglog(omega_theory, log_theory_omega, '--', color='gray', alpha=0.7, label=r'$N \ln(\Omega)$')
    
    ax2.set_xlabel('States per Oscillator Ω')
    ax2.set_ylabel('log|C|')
    ax2.set_title('F. Config Space vs States')
    ax2.legend()


def plot_reset_dynamics(result: dict, axes: list[plt.Axes]) -> None:
    """Plot reset dynamics results."""
    ax1, ax2 = axes
    
    # Critical timescale scaling
    tau_data = result["data"]["critical_timescale"]
    n_values = np.array(tau_data["n_oscillators"])
    tau_c = np.array(tau_data["tau_c"])
    tau_theory = np.array(tau_data["tau_c_theoretical"])
    
    ax1.loglog(n_values, tau_c, 'o-', color=COLORS['primary'], linewidth=2, markersize=8, label='Computed')
    ax1.loglog(n_values, tau_theory, '--', color='gray', linewidth=2, label=r'$N^{-1/4}$')
    
    ax1.set_xlabel('Number of Oscillators N')
    ax1.set_ylabel(r'Critical Timescale $\tau_c$')
    ax1.set_title('G. Critical Timescale Scaling')
    ax1.legend()
    
    # Deviation evolution
    dev_data = result["data"]["deviation_evolution"]
    generations = np.array(dev_data["generation"])
    dev_accum = np.array(dev_data["deviation_accum"])
    dev_dilute = np.array(dev_data["deviation_dilute"])
    
    ax2.semilogy(generations, dev_accum, '-', color=COLORS['quaternary'], linewidth=2, 
                 label='Error Accumulation')
    ax2.semilogy(generations, dev_dilute, '-', color=COLORS['success'], linewidth=2,
                 label='Error Dilution')
    
    ax2.set_xlabel('Generation')
    ax2.set_ylabel('Mean Squared Deviation')
    ax2.set_title('H. Error Dynamics Regimes')
    ax2.legend()


def plot_hierarchical(result: dict, axes: list[plt.Axes]) -> None:
    """Plot hierarchical coupling results."""
    ax1, ax2 = axes
    
    # Frequency hierarchy
    freq_data = result["data"]["frequency_levels"]
    levels = freq_data["level_name"]
    freqs = np.array(freq_data["frequency_hz"])
    
    y_pos = np.arange(len(levels))
    colors = plt.cm.viridis(np.linspace(0, 1, len(levels)))
    
    bars = ax1.barh(y_pos, np.log10(freqs), color=colors, edgecolor='black', linewidth=0.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([l.replace('_', '\n') for l in levels], fontsize=7)
    ax1.set_xlabel('log₁₀(Frequency / Hz)')
    ax1.set_title('I. Hierarchical Frequency Levels')
    ax1.invert_yaxis()
    
    # Level synchronization evolution
    sync_data = result["data"]["level_sync_evolution"]
    steps = np.array(sync_data["step"])
    
    active_levels = ["ENZYME_CATALYSIS", "SYNAPTIC_TRANSMISSION", 
                     "ACTION_POTENTIALS", "CIRCADIAN_RHYTHMS"]
    level_colors = [COLORS['primary'], COLORS['secondary'], 
                    COLORS['tertiary'], COLORS['quaternary']]
    
    for level, color in zip(active_levels, level_colors):
        if level in sync_data:
            ax2.plot(steps, sync_data[level], color=color, linewidth=1.5, 
                    label=level.replace('_', ' ').title(), alpha=0.8)
    
    # Global coherence
    ax2.plot(steps, sync_data["global_coherence"], 'k-', linewidth=2, 
            label='Global Coherence')
    
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Synchronization r')
    ax2.set_title('J. Multi-Scale Synchronization')
    ax2.legend(fontsize=7, loc='lower right', ncol=2)
    ax2.set_ylim(0, 1.05)


def generate_panel_figure(results_dir: Path, output_path: Path) -> None:
    """Generate comprehensive panel figure."""
    results = load_results(results_dir)
    
    # Create figure with custom layout
    fig = plt.figure(figsize=(16, 14))
    
    # Define grid
    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.35, wspace=0.3,
                          left=0.06, right=0.98, top=0.94, bottom=0.05)
    
    # Panel A: Peto's paradox main (with inset)
    ax_peto = fig.add_subplot(gs[0, 0:2])
    ax_peto_inset = ax_peto.inset_axes([0.55, 0.15, 0.4, 0.35])
    plot_petos_paradox(results["petos_paradox"], ax_peto, ax_peto_inset)
    
    # Panels B-D: Oscillator synchronization
    ax_sync1 = fig.add_subplot(gs[0, 2])
    ax_sync2 = fig.add_subplot(gs[1, 0])
    ax_sync3 = fig.add_subplot(gs[1, 1])
    plot_oscillator_sync(results["oscillator_synchronization"], [ax_sync1, ax_sync2, ax_sync3])
    
    # Panels E-F: Configuration space
    ax_config1 = fig.add_subplot(gs[1, 2])
    ax_config2 = fig.add_subplot(gs[2, 0])
    plot_config_space(results["configuration_space"], [ax_config1, ax_config2])
    
    # Panels G-H: Reset dynamics
    ax_reset1 = fig.add_subplot(gs[2, 1])
    ax_reset2 = fig.add_subplot(gs[2, 2])
    plot_reset_dynamics(results["reset_dynamics"], [ax_reset1, ax_reset2])
    
    # Panels I-J: Hierarchical coupling
    ax_hier1 = fig.add_subplot(gs[3, 0])
    ax_hier2 = fig.add_subplot(gs[3, 1:3])
    plot_hierarchical(results["hierarchical_coupling"], [ax_hier1, ax_hier2])
    
    # Main title
    fig.suptitle('Praxagoras Validation: Oscillatory Dynamics and Configuration Space Scaling',
                fontsize=14, fontweight='bold', y=0.98)
    
    # Save figure
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    print(f"Panel figure saved to: {output_path}")
    print(f"PDF version saved to: {output_path.with_suffix('.pdf')}")


def generate_individual_figures(results_dir: Path, output_dir: Path) -> None:
    """Generate individual figures for each experiment."""
    results = load_results(results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Peto's paradox figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax_main = axes[0]
    ax_inset = axes[0].inset_axes([0.55, 0.15, 0.4, 0.35])
    plot_petos_paradox(results["petos_paradox"], ax_main, ax_inset)
    
    # Second panel: organism comparison bar chart
    organisms = results["petos_paradox"]["data"]["organisms"]
    names = list(organisms.keys())
    cell_counts = [organisms[n]["cell_count"] for n in names]
    log_configs = [organisms[n]["log_config_space"] for n in names]
    
    x = np.arange(len(names))
    width = 0.35
    
    ax2 = axes[1]
    bars1 = ax2.bar(x - width/2, np.log10(cell_counts), width, label='log₁₀(Cell Count)', 
                   color=COLORS['primary'])
    bars2 = ax2.bar(x + width/2, np.log10(log_configs), width, label='log₁₀(log|C|)', 
                   color=COLORS['secondary'])
    
    ax2.set_xlabel('Organism')
    ax2.set_ylabel('log₁₀ Value')
    ax2.set_title('Organism Comparison')
    ax2.set_xticks(x)
    ax2.set_xticklabels([n.capitalize() for n in names])
    ax2.legend()
    
    fig.suptitle("Peto's Paradox Resolution: Configuration Space Explosion", fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_dir / "petos_paradox.png", dpi=300, bbox_inches='tight')
    fig.savefig(output_dir / "petos_paradox.pdf", bbox_inches='tight')
    plt.close(fig)
    
    # 2. Oscillator synchronization figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Time evolution (larger)
    ax_time = axes[0, 0]
    time_data = results["oscillator_synchronization"]["data"]["time_evolution"]
    time = np.array(time_data["time"])
    
    colors = [COLORS['primary'], COLORS['secondary'], COLORS['tertiary']]
    labels = ['K=0.5', 'K=1.0', 'K=2.0']
    keys = ['sync_k_0.5', 'sync_k_1.0', 'sync_k_2.0']
    
    for key, color, label in zip(keys, colors, labels):
        ax_time.plot(time, time_data[key], color=color, linewidth=2, label=label)
    
    ax_time.set_xlabel('Time (s)')
    ax_time.set_ylabel('Order Parameter r')
    ax_time.set_title('A. Synchronization Time Evolution')
    ax_time.legend()
    ax_time.axhline(0.9, linestyle='--', color='gray', alpha=0.5)
    ax_time.set_ylim(0, 1.05)
    
    # Sync vs coupling
    sync_coupling = results["oscillator_synchronization"]["data"]["sync_vs_coupling"]
    ax_k = axes[0, 1]
    ax_k.plot(sync_coupling["coupling"], sync_coupling["final_sync"], 'o-', 
             color=COLORS['primary'], linewidth=2, markersize=10)
    ax_k.axhline(0.9, linestyle='--', color='gray', alpha=0.5)
    ax_k.set_xlabel('Coupling Strength K')
    ax_k.set_ylabel('Final Synchronization r')
    ax_k.set_title('B. Final Sync vs Coupling')
    ax_k.set_ylim(0, 1.05)
    
    # Sync vs N
    sync_n = results["oscillator_synchronization"]["data"]["sync_vs_n"]
    ax_n = axes[1, 0]
    ax_n.semilogx(sync_n["n_oscillators"], sync_n["final_sync"], 's-',
                 color=COLORS['secondary'], linewidth=2, markersize=10)
    ax_n.axhline(0.9, linestyle='--', color='gray', alpha=0.5)
    ax_n.set_xlabel('Number of Oscillators N')
    ax_n.set_ylabel('Final Synchronization r')
    ax_n.set_title('C. Final Sync vs Network Size')
    ax_n.set_ylim(0, 1.05)
    
    # Time to lock
    ax_lock = axes[1, 1]
    ax_lock.bar(range(len(sync_coupling["coupling"])), sync_coupling["sync_time"],
               color=COLORS['tertiary'], edgecolor='black')
    ax_lock.set_xticks(range(len(sync_coupling["coupling"])))
    ax_lock.set_xticklabels([f'K={k}' for k in sync_coupling["coupling"]])
    ax_lock.set_xlabel('Coupling Strength')
    ax_lock.set_ylabel('Time to Synchronization (steps)')
    ax_lock.set_title('D. Synchronization Time')
    
    fig.suptitle('Kuramoto Oscillator Synchronization Dynamics', fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_dir / "oscillator_sync.png", dpi=300, bbox_inches='tight')
    fig.savefig(output_dir / "oscillator_sync.pdf", bbox_inches='tight')
    plt.close(fig)
    
    # 3. Reset dynamics figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    plot_reset_dynamics(results["reset_dynamics"], axes)
    fig.suptitle('Reset Dynamics and Error Dilution', fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_dir / "reset_dynamics.png", dpi=300, bbox_inches='tight')
    fig.savefig(output_dir / "reset_dynamics.pdf", bbox_inches='tight')
    plt.close(fig)
    
    # 4. Hierarchical figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    plot_hierarchical(results["hierarchical_coupling"], axes)
    fig.suptitle('Hierarchical Oscillatory Coupling Across Frequency Scales', fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_dir / "hierarchical_coupling.png", dpi=300, bbox_inches='tight')
    fig.savefig(output_dir / "hierarchical_coupling.pdf", bbox_inches='tight')
    plt.close(fig)
    
    print(f"Individual figures saved to: {output_dir}")


def main() -> None:
    """Generate all visualizations."""
    results_dir = Path("results/validation")
    figures_dir = Path("results/figures")
    
    print("Generating visualizations...")
    print()
    
    # Generate comprehensive panel figure
    print("1. Generating comprehensive panel figure...")
    generate_panel_figure(results_dir, figures_dir / "validation_panel.png")
    print()
    
    # Generate individual figures
    print("2. Generating individual experiment figures...")
    generate_individual_figures(results_dir, figures_dir / "individual")
    print()
    
    print("All visualizations complete!")


if __name__ == "__main__":
    main()

