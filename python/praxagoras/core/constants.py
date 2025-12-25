"""Physical and biological constants for the praxagoras framework."""

from typing import Final

# Fundamental constants
BOLTZMANN_CONSTANT: Final[float] = 1.380649e-23  # J/K

# Oxygen categorical richness (25,110 quantum states)
OXYGEN_CATEGORICAL_STATES: Final[int] = 25_110

# Hierarchical frequency domains (Hz)
# From quantum membrane to allometric organism
HIERARCHICAL_FREQUENCIES: Final[dict[str, float]] = {
    "quantum_coherence": 1e15,      # 10^15 Hz (1 fs)
    "protein_conformational": 1e12,  # 10^12 Hz (1 ps)
    "ion_channel_gating": 1e9,       # 10^9 Hz (1 ns)
    "enzyme_catalysis": 1e6,         # 10^6 Hz (1 μs)
    "synaptic_transmission": 1e3,    # 10^3 Hz (1 ms)
    "action_potentials": 1e2,        # 10^2 Hz (10 ms)
    "circadian_rhythms": 1e-4,       # 10^-4 Hz (3 hrs)
    "environmental_coupling": 1e-5,  # 10^-5 Hz (1 day)
}

# Cellular oscillator count (~10^5 phase-locked oscillators per cell)
CELLULAR_OSCILLATOR_COUNT: Final[int] = 100_000

# Cellular state transition rate (~2.5 × 10^12 per second)
CELLULAR_STATE_TRANSITION_RATE: Final[float] = 2.5e12

# Consciousness confluence frequency (~2.5 Hz)
CONSCIOUSNESS_CONFLUENCE_FREQUENCY: Final[float] = 2.5

# H+ electric field substrate frequency (~10^13 Hz)
HYDROGEN_FIELD_FREQUENCY: Final[float] = 1e13

# BMD information catalysis enhancement (10^6 to 10^11)
BMD_ENHANCEMENT_RANGE: Final[tuple[float, float]] = (1e6, 1e11)

# Typical cell counts by organism size
TYPICAL_CELL_COUNTS: Final[dict[str, float]] = {
    "mouse": 1e10,
    "human": 3.7e13,
    "elephant": 1e15,
    "whale": 1e16,
}

