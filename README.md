# Praxagoras

A computational biology framework for modeling oscillatory dynamics and categorical completion mechanisms, with applications to fundamental problems in cancer biology and genome evolution.

## Overview

Praxagoras provides implementations of theoretical models addressing two longstanding problems in biology:

1. **Peto's Paradox**: The observation that cancer incidence does not scale with body size or cell count across mammalian species. Mice (~10^10 cells) and whales (~10^16 cells) exhibit comparable cancer rates despite a 10^6-fold difference in cellular targets.

2. **C-Value Paradox**: The lack of correlation between genome size and organismal complexity. Humans (3.5 pg) possess smaller genomes than lungfish (130 pg) and certain plants (150 pg), yet exhibit comparable or greater phenotypic complexity.

The framework introduces configuration space methods and hierarchical oscillator networks to provide quantitative resolutions to these paradoxes.

## Theoretical Framework

### Configuration Space Formalism

For a system of N coupled oscillators, each capable of Ω discrete states, the configuration space C has cardinality:

```
|C| = Ω^N
```

The probability of k coordinated oscillators converging to a pathological attractor subset A ⊂ C is:

```
P_k = (|A|/|C|)^k = (|A|/Ω^N)^k
```

This probability decreases exponentially with N, providing a mechanism for the observed cell count invariance of cancer rates.

### Partition Entropy

The central identity relating partition operations to entropy:

```
S = k_B M ln n
```

where M is the number of partition operations and n is the number of categories per partition. This connects discrete categorical choices to thermodynamic quantities.

### Hierarchical Scaling

Critical timescales separating error accumulation from error dilution regimes follow:

```
τ_c ∝ N^(-1/4)
```

Larger systems naturally operate in the error dilution regime, contributing to size-independent robustness.

## Installation

### Requirements

- Python 3.11 or later
- Rust 2021 edition (optional, for compiled modules)

### Setup

```bash
git clone https://github.com/kundai/praxagoras.git
cd praxagoras
pip install -e ".[dev]"
```

For Rust components:

```bash
cargo build --release
```

## Usage

### Command Line Interface

```bash
# Configuration space analysis across organisms
praxagoras peto --cells 3.7e13 --attractor 10.0
praxagoras peto --compare

# Oscillator network simulation
praxagoras oscillators --count 100 --steps 1000 --coupling 1.0

# Hierarchical network dynamics
praxagoras hierarchy --levels 4 --per-level 50 --duration 1.0
```

### Programmatic Interface

```python
from praxagoras.core.config_space import ConfigurationSpace
from praxagoras.oscillators.network import OscillatorNetwork
from praxagoras.cells.abstract_cell import AbstractCell
import numpy as np

# Configuration space analysis
space = ConfigurationSpace(n_oscillators=1000, states_per_oscillator=100)
print(f"Log cardinality: {space.log_cardinality:.2e}")

# Network simulation
network = OscillatorNetwork.create_uniform(
    n_oscillators=100,
    mean_frequency=2*np.pi,
    coupling_strength=1.0
)

for step, config in enumerate(network.evolve(duration=1.0, dt=0.01)):
    if step % 100 == 0:
        print(f"Synchronization: {network.synchronization:.3f}")
```

## Project Structure

```
praxagoras/
├── crates/                     # Rust implementations
│   ├── praxagoras-core/        # Fundamental types
│   ├── praxagoras-oscillators/ # Coupled oscillator networks
│   ├── praxagoras-categorical/ # Categorical completion
│   └── praxagoras-cells/       # Cell models
├── python/
│   └── praxagoras/
│       ├── core/               # Configuration space, entropy, partitions
│       ├── oscillators/        # Network dynamics
│       ├── cells/              # Abstract cell models
│       ├── categorical/        # Completion mechanisms
│       ├── genomics/           # DNA sequence analysis
│       ├── transport/          # Transport dynamics
│       └── validation/         # Experimental validation
├── publication/
│   ├── petos-paradox/          # Resolution paper
│   └── c-value-paradox/        # Genome paradox resolution
└── docs/                       # Extended documentation
```

### Core Modules

| Module | Description |
|--------|-------------|
| `core.config_space` | Configuration space C = S^N with cardinality Ω^N |
| `core.entropy` | S-entropy coordinates and partition entropy |
| `core.partition` | Partition coordinates (n, l, m, s) and operators |
| `oscillators.network` | Kuramoto-type coupled oscillator networks |
| `oscillators.hierarchy` | Multi-scale hierarchical coupling |
| `cells.abstract_cell` | Cell boundaries in S-entropy space |
| `categorical.completion` | Hierarchical categorical completion states |
| `genomics.cardinal` | DNA cardinal coordinate transformation |

## Testing

```bash
pytest python/tests -v
pytest --cov=python/praxagoras

# Type checking
mypy python/praxagoras --strict

# Linting
ruff check python/praxagoras
```

## Dependencies

### Python

- numpy >= 2.0
- scipy >= 1.14
- numba >= 0.60
- networkx >= 3.4
- polars >= 1.17
- matplotlib >= 3.9
- pydantic >= 2.10

### Rust

- ndarray, nalgebra
- num-complex
- rayon
- serde

## Publications

The theoretical foundations are documented in:

- `publication/petos-paradox/`: Resolution of Peto's paradox via configuration space methods
- `publication/c-value-paradox/`: Resolution of the C-value paradox via electrostatic field analysis

## Author

Kundai Farai Sachikonye

## License

MIT License
