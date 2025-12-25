"""Tests for core module."""

from __future__ import annotations

import math

import numpy as np
import pytest

from praxagoras.core.entropy import SEntropy, SEntropyCoordinate
from praxagoras.core.config_space import ConfigurationSpace, Configuration, AttractorSubset
from praxagoras.core.partition import PartitionCoordinate, PartitionLag


class TestSEntropyCoordinate:
    """Tests for SEntropyCoordinate."""
    
    def test_creation(self) -> None:
        """Test coordinate creation."""
        coord = SEntropyCoordinate(s_k=1.0, s_t=2.0, s_e=3.0)
        assert coord.s_k == 1.0
        assert coord.s_t == 2.0
        assert coord.s_e == 3.0
    
    def test_negative_raises(self) -> None:
        """Test that negative coordinates raise."""
        with pytest.raises(ValueError):
            SEntropyCoordinate(s_k=-1.0, s_t=0.0, s_e=0.0)
    
    def test_total(self) -> None:
        """Test total entropy."""
        coord = SEntropyCoordinate(s_k=1.0, s_t=2.0, s_e=3.0)
        assert coord.total == 6.0
    
    def test_ground_state(self) -> None:
        """Test ground state."""
        ground = SEntropyCoordinate.ground_state()
        assert ground.total == 0.0
    
    def test_distance(self) -> None:
        """Test distance calculation."""
        c1 = SEntropyCoordinate(s_k=0.0, s_t=0.0, s_e=0.0)
        c2 = SEntropyCoordinate(s_k=3.0, s_t=4.0, s_e=0.0)
        assert c1.distance_to(c2) == 5.0
    
    def test_addition(self) -> None:
        """Test coordinate addition."""
        c1 = SEntropyCoordinate(s_k=1.0, s_t=2.0, s_e=3.0)
        c2 = SEntropyCoordinate(s_k=0.5, s_t=0.5, s_e=0.5)
        result = c1 + c2
        assert result.s_k == 1.5
        assert result.s_t == 2.5
        assert result.s_e == 3.5
    
    def test_scaling(self) -> None:
        """Test coordinate scaling."""
        coord = SEntropyCoordinate(s_k=1.0, s_t=2.0, s_e=3.0)
        scaled = coord * 2
        assert scaled.s_k == 2.0
        assert scaled.s_t == 4.0
        assert scaled.s_e == 6.0


class TestSEntropy:
    """Tests for SEntropy calculator."""
    
    def test_partition_entropy(self) -> None:
        """Test partition entropy calculation."""
        s = SEntropy(k_b=1.0)  # Natural units
        # S = M ln n
        assert s.partition_entropy(1, 2) == pytest.approx(math.log(2))
        assert s.partition_entropy(2, 2) == pytest.approx(2 * math.log(2))
    
    def test_single_category_zero_entropy(self) -> None:
        """Test that single category gives zero entropy."""
        s = SEntropy(k_b=1.0)
        assert s.partition_entropy(10, 1) == 0.0
    
    def test_configuration_space_entropy(self) -> None:
        """Test configuration space entropy."""
        s = SEntropy(k_b=1.0)
        # For N oscillators with Ω states: S = N ln Ω
        n, omega = 100, 10
        expected = n * math.log(omega)
        assert s.configuration_space_entropy(n, omega) == pytest.approx(expected)
    
    def test_trajectory_probability(self) -> None:
        """Test trajectory probability."""
        s = SEntropy(k_b=1.0)
        # P = (|A|/|C|)^k
        prob = s.trajectory_probability(
            attractor_size=10,
            config_space_size=1000,
            k_coordinated=1,
        )
        assert prob == pytest.approx(0.01)
        
        prob_k2 = s.trajectory_probability(
            attractor_size=10,
            config_space_size=1000,
            k_coordinated=2,
        )
        assert prob_k2 == pytest.approx(0.0001)


class TestConfigurationSpace:
    """Tests for ConfigurationSpace."""
    
    def test_creation(self) -> None:
        """Test space creation."""
        space = ConfigurationSpace(n_oscillators=100, states_per_oscillator=10)
        assert space.n_oscillators == 100
        assert space.states_per_oscillator == 10
    
    def test_log_cardinality(self) -> None:
        """Test log cardinality."""
        space = ConfigurationSpace(n_oscillators=100, states_per_oscillator=10)
        # ln(10^100) = 100 × ln(10)
        expected = 100 * math.log(10)
        assert space.log_cardinality == pytest.approx(expected)
    
    def test_pathological_probability_suppression(self) -> None:
        """Test that pathological probability is suppressed for large spaces."""
        small = ConfigurationSpace(n_oscillators=10, states_per_oscillator=10)
        large = ConfigurationSpace(n_oscillators=100, states_per_oscillator=10)
        
        log_attractor = 10  # Fixed attractor size
        
        prob_small = small.pathological_probability(log_attractor)
        prob_large = large.pathological_probability(log_attractor)
        
        # Larger space should have lower probability
        assert prob_large < prob_small


class TestConfiguration:
    """Tests for Configuration."""
    
    def test_hamming_distance(self) -> None:
        """Test Hamming distance."""
        c1 = Configuration(states=(0, 1, 2, 3))
        c2 = Configuration(states=(0, 1, 0, 0))
        assert c1.hamming_distance(c2) == 2
    
    def test_subsystem(self) -> None:
        """Test subsystem extraction."""
        config = Configuration(states=(0, 1, 2, 3, 4))
        sub = config.subsystem((1, 3))
        assert sub.states == (1, 3)


class TestPartitionCoordinate:
    """Tests for PartitionCoordinate."""
    
    def test_valid_coordinates(self) -> None:
        """Test valid coordinate creation."""
        coord = PartitionCoordinate(n=2, l=1, m=0, s=0.5)
        assert coord.n == 2
        assert coord.l == 1
    
    def test_shell_capacity(self) -> None:
        """Test shell capacity 2n²."""
        for n in range(1, 5):
            coord = PartitionCoordinate(n=n, l=0, m=0, s=0.5)
            assert coord.shell_capacity == 2 * n * n
    
    def test_enumerate_shell(self) -> None:
        """Test shell enumeration."""
        coords = PartitionCoordinate.enumerate_shell(2)
        # n=2: l=0 (2 states) + l=1 (6 states) = 8
        assert len(coords) == 8
    
    def test_invalid_l_raises(self) -> None:
        """Test that invalid l raises."""
        with pytest.raises(ValueError):
            PartitionCoordinate(n=2, l=2, m=0, s=0.5)
    
    def test_invalid_m_raises(self) -> None:
        """Test that invalid m raises."""
        with pytest.raises(ValueError):
            PartitionCoordinate(n=2, l=1, m=2, s=0.5)


class TestPartitionLag:
    """Tests for PartitionLag."""
    
    def test_minimum_lag(self) -> None:
        """Test minimum lag from uncertainty."""
        hbar = 1.054571817e-34
        delta_e = 1e-20
        lag = PartitionLag(lag_time=1e-10, energy_uncertainty=delta_e)
        expected_min = hbar / (2 * delta_e)
        assert lag.minimum_lag == pytest.approx(expected_min)
    
    def test_from_frequency(self) -> None:
        """Test creation from frequency."""
        lag = PartitionLag.from_frequency(1e12)
        assert lag.lag_time == pytest.approx(1e-12)

