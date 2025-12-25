"""
Advanced visualizations for praxagoras.

Creates:
1. Abstract Cell 3D visualization with supporting panels
2. Radar charts mapping hardware to cellular processes
3. Polar phase histograms and gauges for oscillator networks
"""

from __future__ import annotations

from pathlib import Path
import json
import math

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import cm
from matplotlib.patches import Circle, FancyArrowPatch, Wedge
from matplotlib.collections import PatchCollection
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.colors as mcolors

# Style configuration
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'figure.facecolor': 'white',
})

COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'tertiary': '#F18F01',
    'quaternary': '#C73E1D',
    'quinary': '#3B1F2B',
    'success': '#2E7D32',
    'cytoplasm': '#E8F5E9',
    'nucleus': '#1565C0',
    'membrane': '#FF8F00',
    'entropy_k': '#7B1FA2',
    'entropy_t': '#00897B',
    'entropy_e': '#D84315',
}


def create_abstract_cell_3d(ax: Axes3D, show_windows: bool = True) -> None:
    """
    Create 3D visualization of abstract cell as a volume in S-entropy space.
    
    The cell is represented as an abstract boundary - no physical membrane,
    just a categorical region in (S_k, S_t, S_e) space.
    """
    # Create spherical cell boundary
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 30)
    
    # Cell radius in S-entropy units
    r = 1.0
    
    # Center of cell in S-entropy space
    center = np.array([1.5, 1.5, 1.5])
    
    # Parametric sphere
    x = center[0] + r * np.outer(np.cos(u), np.sin(v))
    y = center[1] + r * np.outer(np.sin(u), np.sin(v))
    z = center[2] + r * np.outer(np.ones(np.size(u)), np.cos(v))
    
    # Plot semi-transparent cell boundary
    ax.plot_surface(x, y, z, alpha=0.15, color=COLORS['cytoplasm'], 
                   edgecolor='none', shade=True)
    
    # Add wireframe for structure
    ax.plot_wireframe(x, y, z, alpha=0.1, color='gray', linewidth=0.3,
                     rstride=5, cstride=5)
    
    # Show S-entropy coordinate axes through cell
    ax.quiver(0, center[1], center[2], 3, 0, 0, color=COLORS['entropy_k'], 
              arrow_length_ratio=0.1, linewidth=2, label='$S_k$ (Knowledge)')
    ax.quiver(center[0], 0, center[2], 0, 3, 0, color=COLORS['entropy_t'],
              arrow_length_ratio=0.1, linewidth=2, label='$S_t$ (Temporal)')
    ax.quiver(center[0], center[1], 0, 0, 0, 3, color=COLORS['entropy_e'],
              arrow_length_ratio=0.1, linewidth=2, label='$S_e$ (Evolution)')
    
    if show_windows:
        # Show sliding windows as planes
        n_windows = 5
        window_positions = np.linspace(0.7, 2.3, n_windows)
        
        for i, se in enumerate(window_positions):
            alpha = 0.1 + 0.05 * (i % 2)
            # Create a circular cross-section at each S_e position
            theta = np.linspace(0, 2 * np.pi, 30)
            r_slice = np.sqrt(max(0, r**2 - (se - center[2])**2))
            
            if r_slice > 0:
                x_slice = center[0] + r_slice * np.cos(theta)
                y_slice = center[1] + r_slice * np.sin(theta)
                z_slice = np.full_like(theta, se)
                
                # Fill the cross-section
                verts = [list(zip(x_slice, y_slice, z_slice))]
                poly = Poly3DCollection(verts, alpha=alpha, facecolor=COLORS['tertiary'],
                                       edgecolor=COLORS['quaternary'], linewidth=1)
                ax.add_collection3d(poly)
    
    # Add internal concentration points (oscillators)
    n_points = 200
    rng = np.random.default_rng(42)
    
    # Generate points inside sphere
    phi = rng.uniform(0, 2 * np.pi, n_points)
    costheta = rng.uniform(-1, 1, n_points)
    u_rand = rng.uniform(0, 1, n_points)
    
    theta = np.arccos(costheta)
    r_points = r * u_rand ** (1/3)
    
    x_points = center[0] + r_points * np.sin(theta) * np.cos(phi)
    y_points = center[1] + r_points * np.sin(theta) * np.sin(phi)
    z_points = center[2] + r_points * np.cos(theta)
    
    # Color by distance from center (concentration gradient)
    distances = np.sqrt((x_points - center[0])**2 + (y_points - center[1])**2 + 
                       (z_points - center[2])**2)
    colors = cm.viridis(1 - distances / r)
    
    ax.scatter(x_points, y_points, z_points, c=colors, s=5, alpha=0.6)
    
    # Labels
    ax.set_xlabel('$S_k$ (Knowledge Entropy)')
    ax.set_ylabel('$S_t$ (Temporal Entropy)')
    ax.set_zlabel('$S_e$ (Evolution Entropy)')
    ax.set_title('Abstract Cell in S-Entropy Space\n(No Physical Membrane)', fontweight='bold')
    
    # Set equal aspect ratio
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.set_zlim(0, 3)


def create_sliding_window_panel(ax: plt.Axes) -> None:
    """Create 2D visualization of sliding window mechanism."""
    # Cross-section (2D) that gets extended
    cross_section_y = np.linspace(0, 2, 100)
    cross_section_x = np.sin(cross_section_y * np.pi) * 0.5 + 0.5
    
    # Draw multiple windows sliding along S_e
    n_windows = 7
    window_positions = np.linspace(0, 3, n_windows)
    
    cmap = cm.plasma
    colors = [cmap(i / (n_windows - 1)) for i in range(n_windows)]
    
    for i, (se, color) in enumerate(zip(window_positions, colors)):
        # Offset cross-section for each window
        offset = se * 0.3
        ax.fill_betweenx(cross_section_y + offset, se - 0.1, 
                        se - 0.1 + cross_section_x * 0.3,
                        alpha=0.4, color=color, edgecolor='black', linewidth=0.5)
        
        if i < n_windows - 1:
            # Arrow to next window
            ax.annotate('', xy=(window_positions[i+1] - 0.15, 1 + offset + 0.15),
                       xytext=(se + 0.1, 1 + offset),
                       arrowprops=dict(arrowstyle='->', color='gray', lw=1))
    
    ax.set_xlabel('$S_e$ (Evolution Entropy)')
    ax.set_ylabel('$S_k$, $S_t$ Cross-Section')
    ax.set_title('B. S-Sliding Window Extension', fontweight='bold')
    ax.set_xlim(-0.5, 4)
    ax.set_ylim(-0.5, 4)
    
    # Add formula
    ax.text(0.5, 0.95, r'$S_{total} = S_{2D} + k_B \ln(n_{windows})$',
           transform=ax.transAxes, fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))


def create_concentration_heatmap(ax: plt.Axes) -> None:
    """Create heatmap showing concentration gradients as boundaries."""
    # Create concentration field
    x = np.linspace(0, 3, 100)
    y = np.linspace(0, 3, 100)
    X, Y = np.meshgrid(x, y)
    
    # Cell center
    cx, cy = 1.5, 1.5
    r = 1.0
    
    # Distance from center
    D = np.sqrt((X - cx)**2 + (Y - cy)**2)
    
    # Concentration: high inside, decays outside
    # No sharp boundary - just categorical gradient
    concentration = np.exp(-((D - 0.5) / 0.5)**2) * (D < r * 1.5)
    concentration += 0.3 * np.exp(-((D - r) / 0.2)**2)  # Boundary accumulation
    
    # Add internal structure (organelle-like regions)
    for ox, oy, or_ in [(1.2, 1.8, 0.2), (1.8, 1.3, 0.15), (1.5, 1.2, 0.25)]:
        d_org = np.sqrt((X - ox)**2 + (Y - oy)**2)
        concentration += 0.5 * np.exp(-(d_org / or_)**2)
    
    # Plot heatmap
    im = ax.imshow(concentration, extent=[0, 3, 0, 3], origin='lower',
                  cmap='YlOrRd', aspect='equal')
    
    # Add contour lines for categorical boundaries
    contours = ax.contour(X, Y, concentration, levels=[0.3, 0.5, 0.7, 0.9],
                         colors='black', linewidths=0.5, linestyles='--')
    ax.clabel(contours, inline=True, fontsize=7, fmt='%.1f')
    
    # Add abstract boundary circle (dashed, not physical)
    circle = Circle((cx, cy), r, fill=False, linestyle=':', 
                   color='white', linewidth=2)
    ax.add_patch(circle)
    
    ax.set_xlabel('$S_k$ (Knowledge Entropy)')
    ax.set_ylabel('$S_t$ (Temporal Entropy)')
    ax.set_title('C. Categorical Concentration Boundaries', fontweight='bold')
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Concentration (a.u.)')


def create_oscillator_field(ax: plt.Axes) -> None:
    """Create visualization of oscillator field inside cell."""
    # Generate oscillator positions
    rng = np.random.default_rng(42)
    n_oscillators = 100
    
    # Positions in 2D cross-section
    angles = rng.uniform(0, 2 * np.pi, n_oscillators)
    radii = np.sqrt(rng.uniform(0, 1, n_oscillators)) * 0.9
    
    x = 1.5 + radii * np.cos(angles)
    y = 1.5 + radii * np.sin(angles)
    
    # Phases of oscillators
    phases = rng.uniform(0, 2 * np.pi, n_oscillators)
    
    # Colors by phase
    colors = cm.hsv(phases / (2 * np.pi))
    
    # Plot oscillators as arrows showing phase
    for xi, yi, phi, c in zip(x, y, phases, colors):
        dx = 0.08 * np.cos(phi)
        dy = 0.08 * np.sin(phi)
        ax.arrow(xi, yi, dx, dy, head_width=0.03, head_length=0.02,
                fc=c, ec='black', linewidth=0.3)
    
    # Add cell boundary
    circle = Circle((1.5, 1.5), 1.0, fill=False, linestyle=':',
                   color='gray', linewidth=2)
    ax.add_patch(circle)
    
    # Show order parameter (mean direction)
    mean_phase = np.arctan2(np.mean(np.sin(phases)), np.mean(np.cos(phases)))
    r_order = np.abs(np.mean(np.exp(1j * phases)))
    
    ax.arrow(1.5, 1.5, r_order * 0.8 * np.cos(mean_phase), 
            r_order * 0.8 * np.sin(mean_phase),
            head_width=0.1, head_length=0.05, fc='red', ec='darkred',
            linewidth=3, label=f'Order r={r_order:.2f}')
    
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.set_xlabel('$S_k$')
    ax.set_ylabel('$S_t$')
    ax.set_title('D. Oscillator Phase Field', fontweight='bold')
    ax.legend(loc='upper right')
    ax.set_aspect('equal')


def create_entropy_flow(ax: plt.Axes) -> None:
    """Create visualization of entropy flow within cell."""
    # Create flow field
    x = np.linspace(0.2, 2.8, 15)
    y = np.linspace(0.2, 2.8, 15)
    X, Y = np.meshgrid(x, y)
    
    # Cell center
    cx, cy = 1.5, 1.5
    
    # Flow toward/around center (entropy dynamics)
    dx = -(X - cx) / ((X - cx)**2 + (Y - cy)**2 + 0.5)
    dy = -(Y - cy) / ((X - cx)**2 + (Y - cy)**2 + 0.5)
    
    # Add rotational component (oscillatory)
    dx += -0.3 * (Y - cy)
    dy += 0.3 * (X - cx)
    
    # Mask outside cell
    D = np.sqrt((X - cx)**2 + (Y - cy)**2)
    mask = D < 1.1
    
    # Plot streamlines
    ax.streamplot(X, Y, dx, dy, color=D, cmap='coolwarm', 
                 density=1.5, linewidth=1, arrowsize=1)
    
    # Cell boundary
    circle = Circle((cx, cy), 1.0, fill=False, linestyle=':',
                   color='black', linewidth=2)
    ax.add_patch(circle)
    
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.set_xlabel('$S_k$')
    ax.set_ylabel('$S_t$')
    ax.set_title('E. S-Entropy Flow Dynamics', fontweight='bold')
    ax.set_aspect('equal')


def generate_abstract_cell_figure(output_path: Path) -> None:
    """Generate complete abstract cell figure with all panels."""
    fig = plt.figure(figsize=(16, 12))
    
    # Create grid
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3,
                          height_ratios=[1.3, 1])
    
    # Panel A: 3D abstract cell (large)
    ax_3d = fig.add_subplot(gs[0, 0:2], projection='3d')
    create_abstract_cell_3d(ax_3d)
    ax_3d.view_init(elev=20, azim=45)
    
    # Panel B: Sliding window mechanism
    ax_window = fig.add_subplot(gs[0, 2])
    create_sliding_window_panel(ax_window)
    
    # Panel C: Concentration heatmap
    ax_heatmap = fig.add_subplot(gs[1, 0])
    create_concentration_heatmap(ax_heatmap)
    
    # Panel D: Oscillator field
    ax_oscillators = fig.add_subplot(gs[1, 1])
    create_oscillator_field(ax_oscillators)
    
    # Panel E: Entropy flow
    ax_flow = fig.add_subplot(gs[1, 2])
    create_entropy_flow(ax_flow)
    
    fig.suptitle('Abstract Cell Model: Membrane-less Representation in S-Entropy Space',
                fontsize=14, fontweight='bold', y=0.98)
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    print(f"Abstract cell figure saved to: {output_path}")


def create_radar_chart(ax: plt.Axes, categories: list[str], 
                       values: list[float], label: str, color: str) -> None:
    """Create a radar/spider chart."""
    n = len(categories)
    angles = [i / float(n) * 2 * np.pi for i in range(n)]
    angles += angles[:1]  # Complete the loop
    
    values = values + values[:1]  # Complete the loop
    
    ax.plot(angles, values, 'o-', linewidth=2, label=label, color=color)
    ax.fill(angles, values, alpha=0.25, color=color)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=8)
    ax.set_ylim(0, 1)


def generate_hardware_mapping_figure(output_path: Path) -> None:
    """Generate radar charts mapping hardware to cellular processes."""
    fig = plt.figure(figsize=(16, 10))
    
    # Hardware processes and their categorical cellular equivalents
    hardware_categories = [
        'CPU Clock',
        'Memory Access',
        'Cache Coherence',
        'Bus Arbitration',
        'Interrupt Handling',
        'Pipeline State',
        'Register File',
        'ALU Operations'
    ]
    
    cellular_categories = [
        'Oscillator Phase',
        'State Retrieval',
        'Phase Locking',
        'Resource Allocation',
        'Signal Response',
        'Reaction Cascade',
        'Configuration State',
        'Catalytic Transform'
    ]
    
    # Mapping strengths (how well hardware maps to cellular)
    rng = np.random.default_rng(42)
    
    # Different mapping scenarios
    mappings = {
        'Temporal Mapping': [0.95, 0.7, 0.85, 0.6, 0.75, 0.8, 0.65, 0.7],
        'Categorical Mapping': [0.8, 0.9, 0.75, 0.85, 0.6, 0.7, 0.95, 0.8],
        'Oscillatory Mapping': [0.9, 0.6, 0.95, 0.5, 0.85, 0.75, 0.6, 0.65],
    }
    
    colors = [COLORS['primary'], COLORS['secondary'], COLORS['tertiary']]
    
    # Create radar charts
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.3)
    
    # Panel A: Hardware processes radar
    ax1 = fig.add_subplot(gs[0, 0], projection='polar')
    for (name, values), color in zip(mappings.items(), colors):
        create_radar_chart(ax1, hardware_categories, values, name, color)
    ax1.set_title('A. Hardware Process Mapping', fontweight='bold', pad=20)
    ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    # Panel B: Cellular equivalents radar
    ax2 = fig.add_subplot(gs[0, 1], projection='polar')
    cellular_values = {
        'Quantum Scale': [0.95, 0.5, 0.9, 0.4, 0.7, 0.85, 0.6, 0.8],
        'Enzyme Scale': [0.6, 0.9, 0.7, 0.95, 0.8, 0.75, 0.85, 0.9],
        'Network Scale': [0.7, 0.75, 0.95, 0.8, 0.9, 0.6, 0.7, 0.65],
    }
    for (name, values), color in zip(cellular_values.items(), colors):
        create_radar_chart(ax2, cellular_categories, values, name, color)
    ax2.set_title('B. Cellular Process Equivalents', fontweight='bold', pad=20)
    ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    # Panel C: Combined mapping matrix heatmap
    ax3 = fig.add_subplot(gs[0, 2])
    
    # Create mapping matrix
    mapping_matrix = np.array([
        [0.95, 0.3, 0.7, 0.2, 0.4, 0.5, 0.3, 0.6],
        [0.4, 0.9, 0.5, 0.6, 0.3, 0.4, 0.8, 0.5],
        [0.8, 0.4, 0.95, 0.3, 0.6, 0.7, 0.4, 0.5],
        [0.3, 0.5, 0.4, 0.85, 0.5, 0.4, 0.6, 0.3],
        [0.5, 0.3, 0.6, 0.4, 0.9, 0.6, 0.3, 0.5],
        [0.6, 0.4, 0.7, 0.3, 0.5, 0.85, 0.5, 0.7],
        [0.3, 0.7, 0.4, 0.5, 0.3, 0.4, 0.9, 0.6],
        [0.5, 0.5, 0.5, 0.4, 0.4, 0.6, 0.5, 0.85],
    ])
    
    im = ax3.imshow(mapping_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    ax3.set_xticks(range(8))
    ax3.set_yticks(range(8))
    ax3.set_xticklabels([c[:8] for c in hardware_categories], rotation=45, ha='right', fontsize=7)
    ax3.set_yticklabels([c[:10] for c in cellular_categories], fontsize=7)
    ax3.set_title('C. Hardware-Cellular Mapping Matrix', fontweight='bold')
    plt.colorbar(im, ax=ax3, shrink=0.8, label='Mapping Strength')
    
    # Panel D: Frequency domain mapping
    ax4 = fig.add_subplot(gs[1, 0])
    
    hardware_freqs = [3e9, 1e9, 1e8, 1e7, 1e6, 1e5, 1e4, 1e3]  # Hz
    cellular_freqs = [1e15, 1e12, 1e9, 1e6, 1e3, 1e2, 1e-4, 1e-5]  # Hz
    
    x = np.arange(8)
    width = 0.35
    
    ax4.bar(x - width/2, np.log10(hardware_freqs), width, label='Hardware', color=COLORS['primary'])
    ax4.bar(x + width/2, np.log10(cellular_freqs), width, label='Cellular', color=COLORS['secondary'])
    
    ax4.set_xlabel('Process Index')
    ax4.set_ylabel('log₁₀(Frequency / Hz)')
    ax4.set_title('D. Frequency Domain Comparison', fontweight='bold')
    ax4.legend()
    ax4.set_xticks(x)
    
    # Panel E: Gear ratio mapping
    ax5 = fig.add_subplot(gs[1, 1])
    
    gear_ratios = np.array(cellular_freqs) / np.array(hardware_freqs)
    colors_gear = [COLORS['success'] if g > 1 else COLORS['quaternary'] for g in gear_ratios]
    
    ax5.barh(range(8), np.log10(gear_ratios + 1e-20), color=colors_gear)
    ax5.axvline(0, color='black', linestyle='-', linewidth=1)
    ax5.set_yticks(range(8))
    ax5.set_yticklabels([f'{h[:6]}→{c[:6]}' for h, c in 
                        zip(hardware_categories, cellular_categories)], fontsize=7)
    ax5.set_xlabel('log₁₀(Gear Ratio)')
    ax5.set_title('E. Hardware→Cellular Gear Ratios', fontweight='bold')
    
    # Panel F: Information flow diagram
    ax6 = fig.add_subplot(gs[1, 2])
    
    # Draw simplified flow diagram
    ax6.set_xlim(0, 10)
    ax6.set_ylim(0, 10)
    ax6.axis('off')
    
    # Hardware box
    hw_rect = plt.Rectangle((0.5, 6), 3, 3, fill=True, facecolor=COLORS['primary'],
                            alpha=0.3, edgecolor='black', linewidth=2)
    ax6.add_patch(hw_rect)
    ax6.text(2, 7.5, 'Hardware\nProcesses', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Categorical instrument box
    cat_rect = plt.Rectangle((3.5, 3), 3, 3, fill=True, facecolor=COLORS['tertiary'],
                             alpha=0.3, edgecolor='black', linewidth=2)
    ax6.add_patch(cat_rect)
    ax6.text(5, 4.5, 'Categorical\nInstrument', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Cellular box
    cell_rect = plt.Rectangle((6.5, 6), 3, 3, fill=True, facecolor=COLORS['secondary'],
                              alpha=0.3, edgecolor='black', linewidth=2)
    ax6.add_patch(cell_rect)
    ax6.text(8, 7.5, 'Cellular\nDynamics', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Arrows
    ax6.annotate('', xy=(3.5, 4.5), xytext=(3.5, 6),
                arrowprops=dict(arrowstyle='->', color='black', lw=2))
    ax6.annotate('', xy=(6.5, 6), xytext=(6.5, 4.5),
                arrowprops=dict(arrowstyle='->', color='black', lw=2))
    
    ax6.text(2, 5.2, 'Harvest', ha='center', fontsize=9)
    ax6.text(8, 5.2, 'Map', ha='center', fontsize=9)
    
    ax6.set_title('F. Hardware Harvesting Flow', fontweight='bold')
    
    fig.suptitle('Hardware Process to Cellular Dynamics Mapping',
                fontsize=14, fontweight='bold', y=0.98)
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    print(f"Hardware mapping figure saved to: {output_path}")


def generate_phase_diagrams_figure(output_path: Path) -> None:
    """Generate polar phase histograms and gauges for oscillator networks."""
    fig = plt.figure(figsize=(16, 12))
    
    rng = np.random.default_rng(42)
    
    # Generate sample phase data
    n_oscillators = 500
    
    # Different synchronization states
    phases_random = rng.uniform(0, 2 * np.pi, n_oscillators)
    phases_partial = rng.vonmises(np.pi, 1.0, n_oscillators)  # Partial sync
    phases_locked = rng.vonmises(np.pi/2, 5.0, n_oscillators)  # Phase locked
    
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)
    
    # Panel A: Random phases polar histogram
    ax1 = fig.add_subplot(gs[0, 0], projection='polar')
    n_bins = 36
    bins = np.linspace(0, 2 * np.pi, n_bins + 1)
    counts, _ = np.histogram(phases_random, bins=bins)
    width = 2 * np.pi / n_bins
    bars = ax1.bar(bins[:-1], counts, width=width, bottom=0, alpha=0.7, color=COLORS['primary'])
    
    # Order parameter arrow
    r_random = np.abs(np.mean(np.exp(1j * phases_random)))
    mean_phase = np.angle(np.mean(np.exp(1j * phases_random)))
    ax1.arrow(mean_phase, 0, 0, r_random * max(counts), head_width=0.2, 
             head_length=2, fc='red', ec='darkred', linewidth=2)
    
    ax1.set_title(f'A. Random Phases (r={r_random:.3f})', fontweight='bold', pad=15)
    
    # Panel B: Partial sync polar histogram
    ax2 = fig.add_subplot(gs[0, 1], projection='polar')
    counts, _ = np.histogram(phases_partial, bins=bins)
    bars = ax2.bar(bins[:-1], counts, width=width, bottom=0, alpha=0.7, color=COLORS['secondary'])
    
    r_partial = np.abs(np.mean(np.exp(1j * phases_partial)))
    mean_phase = np.angle(np.mean(np.exp(1j * phases_partial)))
    ax2.arrow(mean_phase, 0, 0, r_partial * max(counts), head_width=0.2,
             head_length=2, fc='red', ec='darkred', linewidth=2)
    
    ax2.set_title(f'B. Partial Sync (r={r_partial:.3f})', fontweight='bold', pad=15)
    
    # Panel C: Phase locked polar histogram
    ax3 = fig.add_subplot(gs[0, 2], projection='polar')
    counts, _ = np.histogram(phases_locked, bins=bins)
    bars = ax3.bar(bins[:-1], counts, width=width, bottom=0, alpha=0.7, color=COLORS['tertiary'])
    
    r_locked = np.abs(np.mean(np.exp(1j * phases_locked)))
    mean_phase = np.angle(np.mean(np.exp(1j * phases_locked)))
    ax3.arrow(mean_phase, 0, 0, r_locked * max(counts), head_width=0.2,
             head_length=2, fc='red', ec='darkred', linewidth=2)
    
    ax3.set_title(f'C. Phase Locked (r={r_locked:.3f})', fontweight='bold', pad=15)
    
    # Panel D: Synchronization gauge
    ax4 = fig.add_subplot(gs[1, 0])
    create_gauge(ax4, r_random, 'Random State', COLORS['primary'])
    
    # Panel E: Synchronization gauge
    ax5 = fig.add_subplot(gs[1, 1])
    create_gauge(ax5, r_partial, 'Partial Sync', COLORS['secondary'])
    
    # Panel F: Synchronization gauge
    ax6 = fig.add_subplot(gs[1, 2])
    create_gauge(ax6, r_locked, 'Phase Locked', COLORS['tertiary'])
    
    # Panel G: Phase difference distribution
    ax7 = fig.add_subplot(gs[2, 0])
    
    # Compute pairwise phase differences (sample)
    n_pairs = 1000
    idx1 = rng.integers(0, n_oscillators, n_pairs)
    idx2 = rng.integers(0, n_oscillators, n_pairs)
    
    for phases, label, color in [(phases_random, 'Random', COLORS['primary']),
                                  (phases_partial, 'Partial', COLORS['secondary']),
                                  (phases_locked, 'Locked', COLORS['tertiary'])]:
        diffs = np.mod(phases[idx1] - phases[idx2] + np.pi, 2 * np.pi) - np.pi
        ax7.hist(diffs, bins=50, alpha=0.5, label=label, color=color, density=True)
    
    ax7.set_xlabel('Phase Difference')
    ax7.set_ylabel('Density')
    ax7.set_title('G. Phase Difference Distributions', fontweight='bold')
    ax7.legend()
    ax7.set_xlim(-np.pi, np.pi)
    
    # Panel H: Network connectivity (simplified)
    ax8 = fig.add_subplot(gs[2, 1])
    
    # Draw network nodes and edges
    n_show = 20
    node_angles = np.linspace(0, 2 * np.pi, n_show, endpoint=False)
    node_x = np.cos(node_angles)
    node_y = np.sin(node_angles)
    
    # Node colors by phase
    node_phases = phases_locked[:n_show]
    node_colors = cm.hsv(node_phases / (2 * np.pi))
    
    # Draw edges (all-to-all with varying alpha)
    for i in range(n_show):
        for j in range(i + 1, n_show):
            phase_diff = np.abs(node_phases[i] - node_phases[j])
            if phase_diff > np.pi:
                phase_diff = 2 * np.pi - phase_diff
            alpha = 1 - phase_diff / np.pi
            if alpha > 0.3:
                ax8.plot([node_x[i], node_x[j]], [node_y[i], node_y[j]],
                        'k-', alpha=alpha * 0.3, linewidth=0.5)
    
    # Draw nodes
    ax8.scatter(node_x, node_y, c=node_colors, s=200, edgecolor='black', linewidth=1, zorder=5)
    
    ax8.set_xlim(-1.5, 1.5)
    ax8.set_ylim(-1.5, 1.5)
    ax8.set_aspect('equal')
    ax8.axis('off')
    ax8.set_title('H. Phase-Colored Network', fontweight='bold')
    
    # Panel I: Hierarchical phase relations
    ax9 = fig.add_subplot(gs[2, 2], projection='polar')
    
    # Different frequency levels with gear ratios
    levels = ['Quantum', 'Protein', 'Ion', 'Enzyme', 'Synaptic', 'Action', 'Circadian', 'Environment']
    level_phases = [0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi, 5*np.pi/4, 3*np.pi/2, 7*np.pi/4]
    level_radii = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
    
    colors_hier = cm.viridis(np.linspace(0, 1, 8))
    
    for phase, radius, color, name in zip(level_phases, level_radii, colors_hier, levels):
        ax9.scatter([phase], [radius], s=200, c=[color], edgecolor='black', linewidth=1, zorder=5)
        ax9.annotate(name, (phase, radius), textcoords='offset points',
                    xytext=(10, 0), fontsize=7, ha='left')
    
    # Connect adjacent levels
    for i in range(len(levels) - 1):
        ax9.plot([level_phases[i], level_phases[i+1]], 
                [level_radii[i], level_radii[i+1]], 
                'k-', alpha=0.5, linewidth=1)
    
    ax9.set_ylim(0, 1.2)
    ax9.set_title('I. Hierarchical Phase Relations', fontweight='bold', pad=15)
    
    fig.suptitle('Oscillator Phase Distributions and Network Relations',
                fontsize=14, fontweight='bold', y=0.98)
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    print(f"Phase diagrams figure saved to: {output_path}")


def create_gauge(ax: plt.Axes, value: float, label: str, color: str) -> None:
    """Create a semicircular gauge showing synchronization level."""
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-0.2, 1.3)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # Background arc
    theta = np.linspace(0, np.pi, 100)
    x_bg = np.cos(theta)
    y_bg = np.sin(theta)
    ax.plot(x_bg, y_bg, 'lightgray', linewidth=20, solid_capstyle='round')
    
    # Colored arc based on value
    theta_val = np.linspace(0, np.pi * value, 100)
    x_val = np.cos(theta_val)
    y_val = np.sin(theta_val)
    ax.plot(x_val, y_val, color=color, linewidth=20, solid_capstyle='round')
    
    # Needle
    needle_angle = np.pi * value
    ax.arrow(0, 0, 0.7 * np.cos(needle_angle), 0.7 * np.sin(needle_angle),
            head_width=0.1, head_length=0.05, fc='black', ec='black', linewidth=2)
    
    # Center dot
    ax.scatter([0], [0], s=100, c='black', zorder=10)
    
    # Labels
    ax.text(0, -0.15, f'{value:.2f}', ha='center', va='top', fontsize=16, fontweight='bold')
    ax.text(0, 1.15, label, ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Scale markers
    for v, txt in [(0, '0'), (0.5, '0.5'), (1, '1')]:
        angle = np.pi * v
        ax.text(1.15 * np.cos(angle), 1.15 * np.sin(angle), txt, 
               ha='center', va='center', fontsize=8)


def main() -> None:
    """Generate all advanced visualizations."""
    figures_dir = Path("results/figures/advanced")
    
    print("Generating advanced visualizations...")
    print()
    
    print("1. Generating abstract cell figure...")
    generate_abstract_cell_figure(figures_dir / "abstract_cell.png")
    print()
    
    print("2. Generating hardware mapping figure...")
    generate_hardware_mapping_figure(figures_dir / "hardware_mapping.png")
    print()
    
    print("3. Generating phase diagrams figure...")
    generate_phase_diagrams_figure(figures_dir / "phase_diagrams.png")
    print()
    
    print("All advanced visualizations complete!")


if __name__ == "__main__":
    main()

