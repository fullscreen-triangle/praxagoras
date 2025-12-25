"""
Command-line interface for praxagoras.

Provides commands for:
- Running simulations
- Validating theoretical predictions
- Demonstrating Peto's paradox resolution
"""

from __future__ import annotations

from typing import Annotated
import math

import typer
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from praxagoras.core.constants import TYPICAL_CELL_COUNTS
from praxagoras.cells.population import CellPopulation

app = typer.Typer(
    name="praxagoras",
    help="Disease-focused computational biology platform",
    no_args_is_help=True,
)
console = Console()


@app.command()
def peto(
    n_cells: Annotated[
        int | None,
        typer.Option("--cells", "-n", help="Number of cells (default: human)"),
    ] = None,
    attractor_log_size: Annotated[
        float,
        typer.Option("--attractor", "-a", help="Log size of pathological attractor"),
    ] = 10.0,
    compare_organisms: Annotated[
        bool,
        typer.Option("--compare", "-c", help="Compare across organisms"),
    ] = False,
) -> None:
    """
    Demonstrate Peto's paradox resolution.
    
    Shows how pathological probability decreases (not increases)
    with organism size due to configuration space explosion.
    """
    if compare_organisms:
        _compare_organisms(attractor_log_size)
    else:
        if n_cells is None:
            n_cells = int(TYPICAL_CELL_COUNTS["human"])
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Creating cell population...", total=None)
            pop = CellPopulation.create_organism(n_cells=n_cells, n_representative=50)
            progress.update(task, description="Computing probabilities...")
        
        prob = pop.pathological_probability(attractor_log_size)
        log_config = pop.log_configuration_space
        
        console.print()
        console.print(f"[bold]Peto's Paradox Analysis[/bold]")
        console.print(f"  Cell count: {n_cells:,.0f}")
        console.print(f"  Log configuration space: {log_config:.2e}")
        console.print(f"  Log attractor size: {attractor_log_size:.1f}")
        console.print(f"  Pathological probability: {prob:.2e}")
        console.print()
        console.print(
            "[dim]The configuration space (Ω^N) grows exponentially with cell count,[/dim]"
        )
        console.print(
            "[dim]diluting the probability of pathological trajectory convergence.[/dim]"
        )


def _compare_organisms(attractor_log_size: float) -> None:
    """Compare pathological probabilities across organisms."""
    table = Table(title="Peto's Paradox: Organism Comparison")
    table.add_column("Organism", style="cyan")
    table.add_column("Cell Count", justify="right")
    table.add_column("Log Config Space", justify="right")
    table.add_column("Path. Probability", justify="right", style="green")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        for name, n_cells in TYPICAL_CELL_COUNTS.items():
            task = progress.add_task(f"Analyzing {name}...", total=None)
            
            pop = CellPopulation.create_organism(n_cells=int(n_cells), n_representative=20)
            prob = pop.pathological_probability(attractor_log_size)
            log_config = pop.log_configuration_space
            
            table.add_row(
                name.capitalize(),
                f"{n_cells:.2e}",
                f"{log_config:.2e}",
                f"{prob:.2e}" if prob > 0 else "~0",
            )
            progress.remove_task(task)
    
    console.print()
    console.print(table)
    console.print()
    console.print(
        "[dim]Note: Probability does not increase with cell count - the paradox is resolved.[/dim]"
    )


@app.command()
def oscillators(
    n: Annotated[
        int,
        typer.Option("--count", "-n", help="Number of oscillators"),
    ] = 100,
    steps: Annotated[
        int,
        typer.Option("--steps", "-s", help="Simulation steps"),
    ] = 1000,
    coupling: Annotated[
        float,
        typer.Option("--coupling", "-k", help="Coupling strength"),
    ] = 1.0,
) -> None:
    """
    Run coupled oscillator network simulation.
    
    Demonstrates phase synchronization and configuration space evolution.
    """
    from praxagoras.oscillators.network import OscillatorNetwork
    import numpy as np
    
    console.print(f"[bold]Coupled Oscillator Network[/bold]")
    console.print(f"  Oscillators: {n}")
    console.print(f"  Coupling: {coupling}")
    console.print()
    
    rng = np.random.default_rng(42)
    network = OscillatorNetwork.create_uniform(
        n_oscillators=n,
        mean_frequency=2 * math.pi,
        frequency_spread=0.5 * math.pi,
        coupling_strength=coupling,
        rng=rng,
    )
    
    initial_sync = network.synchronization
    console.print(f"Initial synchronization: {initial_sync:.4f}")
    
    dt = 0.01
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Evolving network...", total=steps)
        for i, _ in enumerate(network.evolve(steps * dt, dt)):
            if i % 100 == 0:
                progress.update(task, advance=100)
    
    final_sync = network.synchronization
    console.print(f"Final synchronization: {final_sync:.4f}")
    console.print()
    
    if final_sync > initial_sync:
        console.print("[green]Network synchronized![/green]")
    else:
        console.print("[yellow]Network did not fully synchronize[/yellow]")


@app.command()
def hierarchy(
    levels: Annotated[
        int,
        typer.Option("--levels", "-l", help="Number of frequency levels"),
    ] = 4,
    oscillators_per_level: Annotated[
        int,
        typer.Option("--per-level", "-n", help="Oscillators per level"),
    ] = 50,
    duration: Annotated[
        float,
        typer.Option("--duration", "-d", help="Simulation duration (s)"),
    ] = 1.0,
) -> None:
    """
    Run hierarchical oscillator network simulation.
    
    Demonstrates multi-scale oscillatory coupling across frequency domains.
    """
    from praxagoras.oscillators.hierarchy import HierarchicalNetwork, FrequencyLevel
    import numpy as np
    
    console.print(f"[bold]Hierarchical Oscillator Network[/bold]")
    console.print(f"  Levels: {levels}")
    console.print(f"  Oscillators per level: {oscillators_per_level}")
    console.print()
    
    rng = np.random.default_rng(42)
    
    # Use middle frequency levels for reasonable simulation
    active_levels = [
        FrequencyLevel.ENZYME_CATALYSIS,
        FrequencyLevel.SYNAPTIC_TRANSMISSION,
        FrequencyLevel.ACTION_POTENTIALS,
        FrequencyLevel.CIRCADIAN_RHYTHMS,
    ][:levels]
    
    network = HierarchicalNetwork.create_cellular(
        n_cells=1,
        oscillators_per_cell=oscillators_per_level,
        levels_active=active_levels,
        rng=rng,
    )
    
    console.print("Initial synchronization by level:")
    for level, sync in network.level_synchronizations.items():
        console.print(f"  {level.name}: {sync:.4f}")
    
    console.print()
    console.print(f"Critical timescale τ_c: {network.critical_timescale():.4f}")
    console.print(f"Total oscillators: {network.total_oscillators}")


@app.command()
def info() -> None:
    """Display information about the praxagoras framework."""
    from praxagoras import __version__
    from praxagoras.core.constants import HIERARCHICAL_FREQUENCIES
    
    console.print()
    console.print(f"[bold]Praxagoras v{__version__}[/bold]")
    console.print()
    console.print("Disease-focused computational biology platform based on:")
    console.print("  • Oscillatory dynamics")
    console.print("  • Categorical completion (S = k_B M ln n)")
    console.print("  • S-entropy coordinate systems")
    console.print("  • Hardware harvesting (not simulation)")
    console.print()
    console.print("[bold]Hierarchical Frequency Levels:[/bold]")
    for name, freq in HIERARCHICAL_FREQUENCIES.items():
        console.print(f"  {name}: {freq:.0e} Hz")
    console.print()


if __name__ == "__main__":
    app()

