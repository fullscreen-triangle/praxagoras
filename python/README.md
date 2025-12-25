# Praxagoras

Disease-focused computational biology platform based on oscillatory dynamics and categorical completion.

## Installation

```bash
# Install with pnpm (if using monorepo tooling)
pnpm install

# Or directly with pip
pip install -e ".[dev]"
```

## Development

```bash
# Run tests
pytest

# Type checking
mypy python/praxagoras

# Linting
ruff check python/praxagoras
ruff format python/praxagoras
```

## Architecture

The platform is organized around the core theoretical principles:

- **S-Entropy Coordinates**: Three-dimensional representation (S_k, S_t, S_e) compressing molecular complexity
- **Categorical Completion**: Partition-oscillation-category equivalence (S = k_B M ln n)
- **Oscillatory Networks**: Hierarchical coupled oscillators across eight frequency domains
- **Membrane-less Cells**: Abstract boundaries using S-entropy sliding windows
- **Categorical Instruments**: Hardware-harvesting measurement without physical medium

## Modules

- `praxagoras.core` - Core types: S-entropy, configuration space, partition coordinates
- `praxagoras.oscillators` - Coupled oscillator network dynamics
- `praxagoras.categorical` - Categorical completion and aperture selection
- `praxagoras.cells` - Membrane-less cell models
- `praxagoras.instruments` - Categorical instruments for measurement
- `praxagoras.transport` - Transport dynamics and partition extinction

