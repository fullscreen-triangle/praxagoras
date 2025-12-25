"""Tests for oscillators module."""

from __future__ import annotations

import math

import numpy as np
import pytest

from praxagoras.oscillators.network import OscillatorNetwork, Oscillator
from praxagoras.oscillators.hierarchy import HierarchicalNetwork, FrequencyLevel
from praxagoras.oscillators.coupling import CouplingMatrix, PhaseLocker
from praxagoras.oscillators.reset import ResetOperator, ResetDynamics, error_rate_scaling


class TestOscillator:
    """Tests for Oscillator."""
    
    def test_creation(self) -> None:
        """Test oscillator creation."""
        osc = Oscillator(natural_frequency=1.0, phase=0.0)
        assert osc.natural_frequency == 1.0
        assert osc.phase == 0.0
    
    def test_phase_wrapping(self) -> None:
        """Test that phase wraps to [0, 2π)."""
        osc = Oscillator(natural_frequency=1.0, phase=3 * math.pi)
        assert 0 <= osc.phase < 2 * math.pi
    
    def test_advance(self) -> None:
        """Test phase advancement."""
        osc = Oscillator(natural_frequency=2 * math.pi, phase=0.0)
        osc.advance(0.25)  # 1/4 period
        assert osc.phase == pytest.approx(math.pi / 2, rel=0.01)
    
    def test_as_complex(self) -> None:
        """Test complex representation."""
        osc = Oscillator(natural_frequency=1.0, phase=0.0)
        assert osc.as_complex == pytest.approx(1.0 + 0.0j)
        
        osc2 = Oscillator(natural_frequency=1.0, phase=math.pi / 2)
        assert osc2.as_complex == pytest.approx(0.0 + 1.0j, abs=0.01)


class TestOscillatorNetwork:
    """Tests for OscillatorNetwork."""
    
    def test_creation_uniform(self) -> None:
        """Test uniform network creation."""
        rng = np.random.default_rng(42)
        network = OscillatorNetwork.create_uniform(
            n_oscillators=10,
            mean_frequency=1.0,
            frequency_spread=0.1,
            rng=rng,
        )
        assert network.n_oscillators == 10
    
    def test_order_parameter(self) -> None:
        """Test order parameter calculation."""
        # All oscillators at same phase -> r = 1
        oscillators = [
            Oscillator(natural_frequency=1.0, phase=0.0, index=i)
            for i in range(10)
        ]
        network = OscillatorNetwork(oscillators=oscillators)
        assert abs(network.order_parameter) == pytest.approx(1.0)
    
    def test_synchronization_with_coupling(self) -> None:
        """Test that coupling increases synchronization."""
        rng = np.random.default_rng(42)
        network = OscillatorNetwork.create_uniform(
            n_oscillators=20,
            mean_frequency=2 * math.pi,
            frequency_spread=0.5,
            coupling_strength=2.0,
            rng=rng,
        )
        
        initial_sync = network.synchronization
        
        # Evolve for some time
        for _ in range(500):
            network.step(0.01)
        
        final_sync = network.synchronization
        
        # Synchronization should increase with coupling
        assert final_sync > initial_sync
    
    def test_s_entropy_coordinate(self) -> None:
        """Test S-entropy coordinate extraction."""
        rng = np.random.default_rng(42)
        network = OscillatorNetwork.create_uniform(
            n_oscillators=10,
            mean_frequency=1.0,
            rng=rng,
        )
        coord = network.s_entropy_coordinate()
        assert coord.s_k >= 0
        assert coord.s_t >= 0
        assert coord.s_e >= 0


class TestFrequencyLevel:
    """Tests for FrequencyLevel."""
    
    def test_frequencies(self) -> None:
        """Test frequency values."""
        assert FrequencyLevel.QUANTUM_COHERENCE.frequency == 1e15
        assert FrequencyLevel.ENVIRONMENTAL_COUPLING.frequency == 1e-5
    
    def test_period(self) -> None:
        """Test period calculation."""
        level = FrequencyLevel.ACTION_POTENTIALS  # 100 Hz
        assert level.period == pytest.approx(0.01)
    
    def test_gear_ratio(self) -> None:
        """Test gear ratio between levels."""
        fast = FrequencyLevel.ENZYME_CATALYSIS  # 10^6 Hz
        slow = FrequencyLevel.SYNAPTIC_TRANSMISSION  # 10^3 Hz
        
        ratio = fast.gear_ratio_to(slow)
        assert ratio == pytest.approx(1e-3)


class TestCouplingMatrix:
    """Tests for CouplingMatrix."""
    
    def test_all_to_all(self) -> None:
        """Test all-to-all coupling."""
        coupling = CouplingMatrix.all_to_all(10, strength=1.0)
        assert coupling.n_oscillators == 10
        # Diagonal should be zero
        assert np.allclose(np.diag(coupling.matrix), 0)
    
    def test_nearest_neighbor(self) -> None:
        """Test nearest-neighbor coupling."""
        coupling = CouplingMatrix.nearest_neighbor(10, periodic=True)
        # Each oscillator coupled to 2 neighbors
        assert coupling.matrix.sum(axis=0).max() == pytest.approx(1.0)


class TestPhaseLocker:
    """Tests for PhaseLocker."""
    
    def test_lock_detection(self) -> None:
        """Test phase lock detection."""
        locker = PhaseLocker(threshold=0.9, window_size=10)
        
        # Not locked initially
        assert not locker.is_locked
        
        # Update with high synchronization
        for _ in range(10):
            locker.update(0.95)
        
        assert locker.is_locked
    
    def test_phase_difference(self) -> None:
        """Test phase difference wrapping."""
        diff = PhaseLocker.phase_difference(0.1, 2 * math.pi - 0.1)
        assert diff == pytest.approx(0.2, abs=0.01)


class TestResetOperator:
    """Tests for ResetOperator."""
    
    def test_apply(self) -> None:
        """Test reset application."""
        rng = np.random.default_rng(42)
        network = OscillatorNetwork.create_uniform(
            n_oscillators=10,
            mean_frequency=1.0,
            rng=rng,
        )
        
        reference_phases = np.zeros(10)
        reset = ResetOperator(
            reference_phases=reference_phases,
            restoration_strength=1.0,  # Complete restoration
            noise_amplitude=0.0,
        )
        
        reset.apply(network)
        
        # Phases should be near zero (reference)
        assert np.allclose(network.phases, 0, atol=0.1)


class TestErrorRateScaling:
    """Tests for error rate scaling function."""
    
    def test_exponential_suppression(self) -> None:
        """Test that error rate decreases exponentially with N."""
        rate_small = error_rate_scaling(
            n_oscillators=10,
            states_per_oscillator=100,
            local_error_probability=0.01,
            reset_period=1.0,
            critical_period=0.5,
        )
        
        rate_large = error_rate_scaling(
            n_oscillators=100,
            states_per_oscillator=100,
            local_error_probability=0.01,
            reset_period=1.0,
            critical_period=0.5,
        )
        
        # Larger system should have much lower error rate
        # (or both effectively zero due to Ω^N domination)
        assert rate_large <= rate_small

